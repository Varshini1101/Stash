
import math
import re

from . import config, embeddings
from .vectorstore import load_chunks

_token_re = re.compile(r"[a-z0-9]+")


def _stem(tok: str) -> str:
    """Very light suffix stripping so 'parked'/'parking' match 'park'."""
    if len(tok) > 5 and tok.endswith("ing"):
        tok = tok[:-3]
    elif len(tok) > 4 and tok.endswith("ed"):
        tok = tok[:-2]
    if len(tok) > 3 and tok.endswith("s") and not tok.endswith("ss"):
        tok = tok[:-1]
    return tok


def _tokens(text: str) -> list[str]:
    return [_stem(t) for t in _token_re.findall(text.lower())]


def _bm25(query: str, chunks, k: int = 20, k1: float = 1.5, b: float = 0.75):
    """Plain BM25 over all chunks. Returns [(chunk_id, score, Chunk)]."""
    q_toks = _tokens(query)
    docs = [_tokens(c.title + " " + c.text) for c in chunks]
    n_docs = len(docs)
    if not n_docs or not q_toks:
        return []
    avgdl = sum(len(d) for d in docs) / n_docs
    df: dict[str, int] = {}
    for d in docs:
        for t in set(d):
            df[t] = df.get(t, 0) + 1
    scored = []
    for i, d in enumerate(docs):
        tf: dict[str, int] = {}
        for t in d:
            tf[t] = tf.get(t, 0) + 1
        score = 0.0
        for t in q_toks:
            if t not in tf:
                continue
            idf = math.log(1 + (n_docs - df[t] + 0.5) / (df[t] + 0.5))
            denom = tf[t] + k1 * (1 - b + b * len(d) / avgdl)
            score += idf * tf[t] * (k1 + 1) / denom
        if score > 0:
            scored.append((i, score))
    scored.sort(key=lambda x: -x[1])
    return [(chunks[i].id, s, chunks[i]) for i, s in scored[:k]]


def _passes(chunk, source_filter, date_from, date_to) -> bool:
    if source_filter and chunk.source_type not in source_filter:
        return False
    day = (chunk.timestamp or "")[:10]
    if date_from and day and day < date_from:
        return False
    if date_to and day and day > date_to:
        return False
    return True


def hybrid_search(store, query: str, k: int = config.TOP_K,
                  source_filter=None, date_from=None, date_to=None):
    """Return [(Chunk, fused_score, found_by)] where found_by is
    'semantic', 'keyword', or 'both'. Filters are applied post-fusion."""
    pool = max(k * 5, 25)
    semantic = store.query(embeddings.embed_query(query), k=pool)
    keyword = _bm25(query, load_chunks(), k=pool)

    fused: dict[str, float] = {}
    info: dict[str, list] = {}  # id -> [Chunk, set(found_by)]
    for rank, (cid, _score, chunk) in enumerate(semantic):
        fused[cid] = fused.get(cid, 0.0) + 1.0 / (60 + rank)
        info.setdefault(cid, [chunk, set()])[1].add("semantic")
    for rank, (cid, _score, chunk) in enumerate(keyword):
        fused[cid] = fused.get(cid, 0.0) + 1.0 / (60 + rank)
        info.setdefault(cid, [chunk, set()])[1].add("keyword")

    # A very strong hit from ONE retriever must not be drowned out by items
    # two retrievers agree weakly on — guarantee each list's top-2 a seat.
    guaranteed = {cid for cid, _s, _c in semantic[:2]} | \
                 {cid for cid, _s, _c in keyword[:2]}

    order = [cid for cid, _s in sorted(fused.items(), key=lambda x: -x[1])]
    results = []
    for cid in order:
        chunk, by = info[cid]
        if not _passes(chunk, source_filter, date_from, date_to):
            continue
        found_by = "both" if len(by) == 2 else next(iter(by))
        results.append((chunk, fused[cid], found_by))
        if len(results) >= k:
            break
    have = {c.id for c, _s, _b in results}
    for cid in order:
        if cid not in guaranteed or cid in have:
            continue
        chunk, by = info[cid]
        if not _passes(chunk, source_filter, date_from, date_to):
            continue
        if len(results) >= k:
            for j in range(len(results) - 1, -1, -1):
                if results[j][0].id not in guaranteed:
                    results.pop(j)
                    break
            else:
                continue
        found_by = "both" if len(by) == 2 else next(iter(by))
        results.append((chunk, fused[cid], found_by))
        have.add(cid)
    results.sort(key=lambda r: -r[1])
    return results
