
import json

import numpy as np

from . import config
from .models import Chunk

CHUNKS_FILE = config.INDEX_DIR / "chunks.json"
VECTORS_FILE = config.INDEX_DIR / "vectors.npy"


def save_chunks(chunks: list[Chunk]) -> None:
    CHUNKS_FILE.write_text(
        json.dumps([c.to_dict() for c in chunks], ensure_ascii=False),
        encoding="utf-8")


def load_chunks() -> list[Chunk]:
    if not CHUNKS_FILE.exists():
        return []
    return [Chunk.from_dict(d) for d in json.loads(CHUNKS_FILE.read_text(encoding="utf-8"))]


class LocalStore:
    name = "local (numpy)"

    def __init__(self):
        self.chunks: list[Chunk] = load_chunks()
        self.vectors = None
        if VECTORS_FILE.exists() and self.chunks:
            v = np.load(VECTORS_FILE)
            if len(v) == len(self.chunks):
                self.vectors = v

    def upsert(self, chunks: list[Chunk], vectors) -> None:
        self.chunks = list(chunks)
        self.vectors = np.asarray(vectors, dtype=np.float32)
        save_chunks(self.chunks)
        np.save(VECTORS_FILE, self.vectors)

    def query(self, qv, k: int = 5):
        """Return [(chunk_id, cosine_score, Chunk)] for the top k."""
        if self.vectors is None or not self.chunks:
            return []
        sims = self.vectors @ np.asarray(qv, dtype=np.float32)
        order = np.argsort(-sims)[:k]
        return [(self.chunks[i].id, float(sims[i]), self.chunks[i])
                for i in order]

    def clear(self) -> None:
        self.chunks, self.vectors = [], None
        for f in (CHUNKS_FILE, VECTORS_FILE):
            if f.exists():
                f.unlink()


class PineconeStore:
    def __init__(self):
        from pinecone import Pinecone, ServerlessSpec
        from . import embeddings
        self.pc = Pinecone(api_key=config.PINECONE_API_KEY)
        existing = [i.name for i in self.pc.list_indexes()]
        if config.PINECONE_INDEX_NAME not in existing:
            self.pc.create_index(
                name=config.PINECONE_INDEX_NAME,
                dimension=embeddings.dim(),
                metric="cosine",
                spec=ServerlessSpec(cloud="aws", region="us-east-1"))
        self.index = self.pc.Index(config.PINECONE_INDEX_NAME)
        self.name = f"Pinecone ({config.PINECONE_INDEX_NAME})"

    def upsert(self, chunks: list[Chunk], vectors) -> None:
        save_chunks(chunks)  # local mirror for keyword search
        vectors = np.asarray(vectors, dtype=np.float32).tolist()
        batch = []
        for c, v in zip(chunks, vectors):
            batch.append({"id": c.id, "values": v, "metadata": c.to_dict()})
            if len(batch) >= 100:
                self.index.upsert(vectors=batch)
                batch = []
        if batch:
            self.index.upsert(vectors=batch)

    def query(self, qv, k: int = 5):
        res = self.index.query(vector=np.asarray(qv, dtype=np.float32).tolist(),
                               top_k=k, include_metadata=True)
        matches = res["matches"] if isinstance(res, dict) else res.matches
        out = []
        for m in matches:
            mid = m["id"] if isinstance(m, dict) else m.id
            score = float(m["score"] if isinstance(m, dict) else m.score)
            md = m["metadata"] if isinstance(m, dict) else m.metadata
            out.append((mid, score, Chunk.from_dict(dict(md or {}))))
        return out

    def clear(self) -> None:
        try:
            self.index.delete(delete_all=True)
        except Exception:
            pass
        for f in (CHUNKS_FILE, VECTORS_FILE):
            if f.exists():
                f.unlink()


def get_store():
    """Pinecone if configured and reachable, else the local store."""
    if config.PINECONE_API_KEY:
        try:
            return PineconeStore()
        except Exception as e:  # missing package, bad key, network…
            print(f"[stash] Pinecone unavailable ({e}); using local store.")
    return LocalStore()
