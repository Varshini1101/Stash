
import hashlib

from . import config, embeddings, ingest
from .models import Chunk

_FP_FILE = config.INDEX_DIR / "fingerprint.txt"


def _fingerprint() -> str:
    h = hashlib.md5()

    def add(p):
        try:
            st = p.stat()
            h.update(f"{p}|{st.st_mtime_ns}|{st.st_size}".encode())
        except OSError:
            pass

    add(config.ITEMS_FILE)
    for d in (config.CORPUS_DIR, config.SCREENSHOTS_DIR):
        if d.exists():
            for p in sorted(d.rglob("*")):
                if p.is_file() and not p.name.startswith("."):
                    add(p)
    return h.hexdigest()


def index_is_stale() -> bool:
    """True when items/corpus/screenshots changed since the last build."""
    if not _FP_FILE.exists():
        return True
    try:
        return _FP_FILE.read_text(encoding="utf-8") != _fingerprint()
    except OSError:
        return True


def ensure_index(store, progress=None):
    """Rebuild only if something changed. Returns (n_items, n_chunks) when a
    rebuild ran, else None."""
    if index_is_stale():
        return rebuild_index(store, progress)
    return None


def chunk_text(text: str, size: int = config.CHUNK_SIZE,
               overlap: int = config.CHUNK_OVERLAP) -> list[str]:
    """Character chunking with overlap, breaking on whitespace when possible."""
    text = text.strip()
    if not text:
        return []
    if len(text) <= size:
        return [text]
    chunks, start = [], 0
    while start < len(text):
        end = min(start + size, len(text))
        if end < len(text):
            cut = text.rfind(" ", start + size // 2, end)
            if cut > start:
                end = cut
        piece = text[start:end].strip()
        if piece:
            chunks.append(piece)
        if end >= len(text):
            break
        start = max(end - overlap, start + 1)
    return chunks


def rebuild_index(store, progress=None) -> tuple[int, int]:
    """Re-scan everything, chunk, embed, and push to the vector store.

    `progress` is an optional callback: progress(fraction, label).
    Returns (n_items, n_chunks).
    """
    def report(frac: float, label: str) -> None:
        if progress:
            progress(min(frac, 1.0), label)

    report(0.02, "Scanning items…")
    items = {i.id: i for i in ingest.load_items()}
    known_thumbs = {i.thumbnail for i in items.values() if i.thumbnail}
    for shot in ingest.scan_screenshots(known_thumbnails=known_thumbs):
        items.setdefault(shot.id, shot)
    for doc in ingest.scan_corpus():
        items[doc.id] = doc  # corpus files always reflect the file on disk
    item_list = list(items.values())
    ingest.save_items(item_list)

    report(0.08, "Chunking…")
    chunks: list[Chunk] = []
    for it in item_list:
        body = it.text if it.title.lower() in it.text.lower() \
            else f"{it.title}\n{it.text}"
        for j, piece in enumerate(chunk_text(body)):
            chunks.append(Chunk(
                id=f"{it.id}::{j}", item_id=it.id,
                source_type=it.source_type, title=it.title, text=piece,
                timestamp=it.timestamp, original_ref=it.original_ref,
                thumbnail=it.thumbnail))

    if not chunks:
        store.clear()
        _FP_FILE.write_text(_fingerprint(), encoding="utf-8")
        report(1.0, "Nothing to index.")
        return 0, 0

    vectors = []
    batch = 32
    for i in range(0, len(chunks), batch):
        texts = [c.text for c in chunks[i:i + batch]]
        vectors.extend(embeddings.embed_texts(texts))
        frac = 0.1 + 0.8 * min((i + batch) / len(chunks), 1.0)
        report(frac, f"Embedding… {min(i + batch, len(chunks))}/{len(chunks)}")

    report(0.95, f"Pushing to {store.name}…")
    store.clear()
    store.upsert(chunks, vectors)
    _FP_FILE.write_text(_fingerprint(), encoding="utf-8")
    report(1.0, "Done.")
    return len(item_list), len(chunks)
