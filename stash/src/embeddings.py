
import hashlib
import re

import numpy as np

from . import config

_model = None
_mode = None
_token_re = re.compile(r"[a-z0-9]+")


def _try_load() -> None:
    global _model, _mode
    if _mode is not None:
        return
    try:
        from sentence_transformers import SentenceTransformer
        _model = SentenceTransformer(config.EMBED_MODEL)
        _mode = "sentence-transformers"
    except Exception:
        _model = None
        _mode = "hashing"


def mode() -> str:
    """'sentence-transformers' or 'hashing'."""
    _try_load()
    return _mode


def dim() -> int:
    _try_load()
    if _model is not None:
        return _model.get_sentence_embedding_dimension()
    return config.EMBED_DIM_FALLBACK


def _hash_embed(text: str) -> np.ndarray:
    vec = np.zeros(config.EMBED_DIM_FALLBACK, dtype=np.float32)
    toks = _token_re.findall(text.lower())
    grams = toks + [f"{a} {b}" for a, b in zip(toks, toks[1:])]
    for g in grams:
        h = int(hashlib.md5(g.encode()).hexdigest(), 16)
        sign = 1.0 if (h >> 64) & 1 else -1.0
        vec[h % config.EMBED_DIM_FALLBACK] += sign
    n = float(np.linalg.norm(vec))
    return vec / n if n else vec


def embed_texts(texts: list[str]) -> np.ndarray:
    """Return a (len(texts), dim) float32 array of unit vectors."""
    _try_load()
    if _model is not None:
        return np.asarray(
            _model.encode(texts, normalize_embeddings=True), dtype=np.float32)
    return np.stack([_hash_embed(t) for t in texts])


def embed_query(text: str) -> np.ndarray:
    return embed_texts([text])[0]
