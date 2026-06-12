"""Answer generation with citations.

Uses OpenAI chat completions when OPENAI_API_KEY is set; otherwise falls
back to extractive mode (quoting the best-matching sentences) so the app
never hard-crashes. Uses urllib, so no extra dependencies.
"""
import json
import re
import urllib.request

from . import config

SYSTEM = (
    "You answer questions using ONLY the user's personal saved items "
    "(screenshots, bookmarks, notes) provided as numbered sources. "
    "Rules you must follow:\n"
    "1. Use ONLY the information in the numbered sources. Never use outside "
    "or prior knowledge, even if you think you know the answer.\n"
    "2. Cite the source for every claim inline like [1] or [2].\n"
    "3. If the sources do not contain the answer, reply EXACTLY with: "
    "\"I don't have anything saved about that.\" and nothing else. Do not "
    "guess, infer beyond the text, or fill gaps.\n"
    "4. Quote exact details (names, passwords, codes, numbers) when asked.\n"
    "Be concise and concrete.")

_STOP = {"the", "a", "an", "is", "are", "was", "were", "what", "whats",
         "which", "did", "do", "does", "i", "my", "me", "we", "you", "at",
         "of", "in", "on", "to", "for", "that", "it", "and", "or", "find",
         "saved", "save", "about", "from", "with", "have", "has", "had",
         # question words / auxiliaries / near-empty verbs
         "how", "when", "where", "who", "whom", "why", "can", "could",
         "should", "would", "will", "shall", "may", "might", "must",
         "much", "many", "put", "get", "got", "use", "need", "want",
         "next", "be", "been", "being", "by", "as", "so", "if", "this",
         "these", "those", "there", "their", "they", "them", "your", "our",
         # words naming the TYPE of answer sought — content says 'Aug 22',
         # not the word 'date', so these mislead corpus-IDF weighting
         "date", "time", "day", "name", "place", "location", "info",
         "details", "thing", "stuff", "number", "code", "password",
         # contraction fragments ("what's" -> "what","s")
         "s", "t", "re", "ve", "ll", "d", "m", "dont", "im", "ive", "its"}

def resolve_provider():
    """Return ('openai', model) or (None, None) for extractive fallback."""
    if config.OPENAI_API_KEY:
        return "openai", config.OPENAI_MODEL
    return None, None


def _chat(provider: str, model: str, prompt: str) -> str:
    payload = {"model": model, "temperature": 0.2, "max_tokens": 700,
               "messages": [{"role": "system", "content": SYSTEM},
                            {"role": "user", "content": prompt}]}
    req = urllib.request.Request(
        "https://api.openai.com/v1/chat/completions",
        data=json.dumps(payload).encode(),
        headers={"Content-Type": "application/json",
                 "Authorization": f"Bearer {config.OPENAI_API_KEY}"})
    with urllib.request.urlopen(req, timeout=90) as resp:
        data = json.loads(resp.read())
    return data["choices"][0]["message"]["content"]


def _query_tokens(text: str) -> set[str]:
    from .retrieval import _tokens
    return {t for t in _tokens(text)} - _STOP


def _extractive(query: str, results):
    """No LLM: surface the most relevant grounded lines, with citations."""
    q_toks = _query_tokens(query)
    # IDF-style weights over the WHOLE corpus: 'amoxicillin' (one chunk)
    # matters far more than 'code' or 'park' (many chunks).
    from .vectorstore import load_chunks
    corpus = load_chunks() or [c for c, _s, _b in results]
    df = {t: sum(1 for c in corpus
                 if t in _query_tokens(c.title + " " + c.text)) or 1
          for t in q_toks}

    def score(text: str) -> float:
        return sum(1.0 / df[t] for t in q_toks & _query_tokens(text))

    def line_score(sentence: str, chunk) -> float:
        # sentence match + a 35% bonus for matches anywhere in the chunk, so
        # 'Parked at LAX...' inherits credit from its 'Airport parking' title.
        return score(sentence) + 0.35 * score(chunk.title + " " + chunk.text)

    lines = []
    for i, (chunk, _score, _by) in enumerate(results, start=1):
        clean = re.sub(r"^#{1,6}\s*", "", chunk.text, flags=re.M)
        sentences = [t.strip() for t in
                     re.split(r"(?<=[.!?])\s+|\n+", clean) if t.strip()]
        if not sentences:
            continue
        # prefer substantive sentences over a repeated title
        title = chunk.title.strip().lower()
        pool = [t for t in sentences if t.lower().strip(".!?") not in
                (title, title.strip(".!?"))] or sentences
        if len(clean) <= 320:
            # short item (screenshot caption, quick note): quote it whole
            best = " ".join(pool)
        else:
            best = max(pool, key=lambda t: (score(t), -len(t)))
            if len(best) < 50:  # short fragment → include the next one too
                j = sentences.index(best)
                best = " ".join(sentences[j:j + 2])
        lines.append((line_score(best, chunk), i,
                      f"- {best} — *{chunk.title}* [{i}]"))
    keep = [l for l in lines if l[0] > 0.34]
    if not keep:
        return config.ABSTAIN_MSG, []
    keep.sort(key=lambda l: (-l[0], l[1]))  # most relevant first
    keep = keep[:3]
    cited = [i for _o, i, _l in keep]
    body = [l for _o, _i, l in keep]
    text = ("Here's what I found in your stash:\n\n" + "\n".join(body) +
            "\n\n*Extractive mode — add OPENAI_API_KEY in `.env` "
            "for synthesized answers.*")
    return text, cited


def _grounded(query: str, results) -> bool:
    """Is the question plausibly answerable from what was retrieved?

    Grounded if: (a) >=2 query content-tokens appear in one chunk; or
    (b) the query has a single content-token and it matches; or (c) a
    matched token is a genuine distinctive entity — unique in the corpus
    (df == 1), reasonably long (>= 6 chars, so 'amoxicillin' yes but
    'blood'/'phone'/'march' no), and present in the chunk's TEXT, not just
    a filename-derived title. Lone weak overlaps abstain — never confabulate.
    """
    q_toks = _query_tokens(query)
    if not q_toks:
        return False
    best, candidates = 0, set()
    for chunk, _s, _b in results:
        matched = q_toks & _query_tokens(chunk.title + " " + chunk.text)
        best = max(best, len(matched))
        candidates |= {t for t in matched
                       if len(t) >= 6 and t in _query_tokens(chunk.text)}
    if best >= 2:
        return True
    if len(q_toks) == 1 and best == 1:
        return True
    if candidates:
        from .vectorstore import load_chunks
        corpus = load_chunks() or [c for c, _s, _b in results]
        for t in candidates:
            df = sum(1 for c in corpus
                     if t in _query_tokens(c.title + " " + c.text))
            if df <= 1:
                return True
    return False


def answer(query: str, results):
    """Return (answer_text, cited_source_indices, engine_used).

    Anti-hallucination, three layers:
      1. relevance gate — if nothing retrieved shares a meaningful token with
         the question, abstain before spending an LLM call;
      2. prompt — the model is told to answer only from sources and to abstain;
      3. citation gate — an LLM answer with no valid [n] citation is dropped.
    """
    # Layer 1: relevance gate
    if not results or not _grounded(query, results):
        return config.ABSTAIN_MSG, [], "none"

    provider, model = resolve_provider()
    if provider:
        context = "\n\n".join(
            f"[{i}] ({c.source_type}, saved {c.timestamp}) {c.title}\n"
            f"{c.text[:1500]}"
            for i, (c, _s, _b) in enumerate(results, start=1))
        prompt = (f"Sources from the user's stash:\n\n{context}\n\n"
                  f"Question: {query}\n\nAnswer using only the sources above, "
                  f"with inline citations like [1]. If the sources don't "
                  f"contain the answer, say you don't have anything saved "
                  f"about it.")
        try:
            text = _chat(provider, model, prompt)
            cited = sorted({int(n) for n in re.findall(r"\[(\d+)\]", text)
                            if 1 <= int(n) <= len(results)})
            # Layer 3: citation gate — an uncited answer isn't grounded
            said_no = "don't have anything saved" in text.lower()
            if config.REQUIRE_CITATION and not cited and not said_no:
                return config.ABSTAIN_MSG, [], provider
            if said_no and not cited:
                return config.ABSTAIN_MSG, [], provider
            return text, cited, provider
        except Exception as e:
            text, cited = _extractive(query, results)
            return (text + f"\n\n*(LLM call failed, fell back to extractive: "
                    f"{e})*", cited, "extractive")

    text, cited = _extractive(query, results)
    return text, cited, "extractive"
