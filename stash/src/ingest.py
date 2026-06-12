
import datetime
import hashlib
import json
import re
from html.parser import HTMLParser

from . import config
from .models import SavedItem

IMG_EXTS = {".png", ".jpg", ".jpeg", ".webp"}


# ---------- persistence ----------
def load_items() -> list[SavedItem]:
    if not config.ITEMS_FILE.exists():
        return []
    return [SavedItem.from_dict(d)
            for d in json.loads(config.ITEMS_FILE.read_text(encoding="utf-8"))]


def save_items(items: list[SavedItem]) -> None:
    config.ITEMS_FILE.write_text(
        json.dumps([i.to_dict() for i in items], indent=1,
                   ensure_ascii=False), encoding="utf-8")


def make_id(prefix: str, seed: str) -> str:
    return f"{prefix}-{hashlib.md5(seed.encode()).hexdigest()[:10]}"


# ---------- notes ----------
def add_note(text: str, title: str = "") -> SavedItem:
    now = datetime.datetime.now()
    return SavedItem(
        id=make_id("note", text + now.isoformat()),
        source_type="note",
        title=title or text.splitlines()[0][:60],
        text=text,
        timestamp=now.date().isoformat())


# ---------- bookmarks (Netscape bookmarks.html export) ----------
class _BookmarkParser(HTMLParser):
    def __init__(self):
        super().__init__()
        self.links: list[dict] = []
        self._current: dict | None = None

    def handle_starttag(self, tag, attrs):
        if tag.lower() == "a":
            a = dict(attrs)
            self._current = {"href": a.get("href", ""),
                             "add_date": a.get("add_date", ""), "title": ""}

    def handle_data(self, data):
        if self._current is not None:
            self._current["title"] += data

    def handle_endtag(self, tag):
        if tag.lower() == "a" and self._current is not None:
            if self._current["href"].startswith("http"):
                self.links.append(self._current)
            self._current = None


def _fetch_article(url: str) -> str:
    """Best-effort full-text extraction. Returns '' if unavailable."""
    try:
        import trafilatura
        downloaded = trafilatura.fetch_url(url)
        return trafilatura.extract(downloaded) or "" if downloaded else ""
    except Exception:
        return ""


def ingest_bookmarks_html(html: str, fetch: bool = False) -> list[SavedItem]:
    parser = _BookmarkParser()
    parser.feed(html)
    items = []
    for link in parser.links:
        title = link["title"].strip() or link["href"]
        try:
            ts = datetime.date.fromtimestamp(
                int(link["add_date"])).isoformat()
        except (ValueError, OSError, OverflowError):
            ts = datetime.date.today().isoformat()
        text = title
        if fetch:
            body = _fetch_article(link["href"])
            if body:
                text = f"{title}\n\n{body[:8000]}"
        items.append(SavedItem(
            id=make_id("bm", link["href"]),
            source_type="bookmark",
            title=title[:120],
            text=text,
            timestamp=ts,
            original_ref=link["href"]))
    return items


# ---------- screenshots ----------
def ocr_status() -> tuple[bool, str]:
    """Report whether OCR can actually run.

    Returns (available, message). This distinguishes the three failure modes
    so the UI can give actionable guidance instead of silently dropping the
    text of every screenshot:
      - pytesseract / Pillow not pip-installed
      - the `tesseract` binary is missing from the system
      - everything is in place
    """
    try:
        import pytesseract  # noqa: F401
        from PIL import Image  # noqa: F401
    except Exception:
        return False, ("OCR is off: install the Python packages with "
                       "`pip install pytesseract pillow`.")
    try:
        import pytesseract
        pytesseract.get_tesseract_version()
    except Exception:
        return False, ("OCR is off: the `tesseract` program isn't installed. "
                       "macOS: `brew install tesseract`  •  "
                       "Ubuntu/Debian: `sudo apt-get install tesseract-ocr`  •  "
                       "Windows: install from the UB-Mannheim build.")
    return True, "OCR is ready."


def ocr_available() -> bool:
    return ocr_status()[0]


def _ocr(path) -> str:
    """Extract text from an image. Returns '' if OCR is unavailable or finds
    nothing — callers should check `ocr_available()` to tell those apart."""
    try:
        import pytesseract
        from PIL import Image
        return pytesseract.image_to_string(Image.open(path)) or ""
    except Exception:
        return ""


def _title_from_text(text: str, max_len: int = 80) -> str:
    """Pick the first line of extracted text that reads like a heading.

    Skips short OCR noise (stray UI glyphs like a back-arrow) and returns the
    first line with at least two words or a decent length. '' if none qualify.
    """
    for line in text.splitlines():
        line = line.strip(" \t-—:|")
        words = re.findall(r"[A-Za-z0-9]+", line)
        if len(line) >= 6 and (len(words) >= 2 or len(line) >= 12):
            return line[:max_len]
    return ""


def scan_screenshots(known_thumbnails: set[str] | None = None
                     ) -> list[SavedItem]:
    """Turn images in data/screenshots/ into items.

    Text comes from (in order): a sidecar `<image>.txt` description file,
    OCR via pytesseract if installed, or the cleaned-up filename.
    Files whose path is already a thumbnail of an existing item are skipped.
    """
    known = known_thumbnails or set()
    items = []
    for p in sorted(config.SCREENSHOTS_DIR.iterdir()):
        if p.suffix.lower() not in IMG_EXTS or str(p) in known:
            continue
        sidecar = p.with_suffix(p.suffix + ".txt")
        text = sidecar.read_text(encoding="utf-8", errors="replace").strip() \
            if sidecar.exists() else ""
        if not text:
            text = _ocr(p).strip()
        # Prefer a readable title from the extracted text (first line that looks
        # like a heading); fall back to the cleaned-up filename.
        title = _title_from_text(text) or \
            re.sub(r"[-_]+", " ", p.stem).strip().title()
        items.append(SavedItem(
            id=make_id("shot", p.name),
            source_type="screenshot",
            title=title or p.name,
            # Keep the extracted text exactly: an empty string here is the
            # honest signal that nothing readable was found (no OCR, no
            # sidecar). The indexer still includes the title, and the UI uses
            # this emptiness to warn that the screenshot isn't content-searchable.
            text=text,
            timestamp=datetime.date.fromtimestamp(
                p.stat().st_mtime).isoformat(),
            original_ref=str(p),
            thumbnail=str(p)))
    return items


CORPUS_EXTS = {".txt", ".md", ".markdown"}


def scan_corpus() -> list[SavedItem]:
    """Ingest plain-text / Markdown files dropped in data/corpus/ as documents.

    The first non-empty line (minus any leading '#') becomes the title.
    """
    items = []
    if not config.CORPUS_DIR.exists():
        return items
    for p in sorted(config.CORPUS_DIR.rglob("*")):
        if not p.is_file() or p.suffix.lower() not in CORPUS_EXTS:
            continue
        raw = p.read_text(encoding="utf-8", errors="replace").strip()
        if not raw:
            continue
        first = next((ln for ln in raw.splitlines() if ln.strip()), p.stem)
        title = first.lstrip("# ").strip()[:120] or p.stem
        items.append(SavedItem(
            id=make_id("doc", str(p.relative_to(config.CORPUS_DIR))),
            source_type="document",
            title=title,
            text=raw,
            timestamp=datetime.date.fromtimestamp(
                p.stat().st_mtime).isoformat(),
            original_ref=str(p)))
    return items
