"""Paths, .env loading, and tunables. Everything works with zero config."""
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = Path(os.getenv("STASH_DATA_DIR", str(ROOT / "data")))
SCREENSHOTS_DIR = DATA_DIR / "screenshots"
INDEX_DIR = DATA_DIR / "index"
ITEMS_FILE = DATA_DIR / "items.json"

for _d in (DATA_DIR, SCREENSHOTS_DIR, INDEX_DIR):
    _d.mkdir(parents=True, exist_ok=True)


def _load_dotenv() -> None:
    """Tiny .env loader so python-dotenv isn't a hard dependency."""
    env = ROOT / ".env"
    if not env.exists():
        return
    for line in env.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, _, val = line.partition("=")
        os.environ.setdefault(key.strip(), val.strip().strip('"').strip("'"))


_load_dotenv()

# ---- vector store ----
PINECONE_API_KEY = os.getenv("PINECONE_API_KEY", "")
PINECONE_INDEX_NAME = os.getenv("PINECONE_INDEX_NAME", "stash")

# ---- LLM ----
OPENAI_API_KEY = os.getenv("OPENAI_API_KEY", "")
OPENAI_MODEL = os.getenv("OPENAI_MODEL", "gpt-4o-mini")

# ---- embeddings ----
EMBED_MODEL = os.getenv("EMBED_MODEL", "sentence-transformers/all-MiniLM-L6-v2")
EMBED_DIM_FALLBACK = 384  # dim of the hashing fallback embedder

# ---- chunking / retrieval ----
CHUNK_SIZE = 900       # characters per chunk
CHUNK_OVERLAP = 150    # character overlap between chunks
TOP_K = 5              # results returned by hybrid search

# ---- grounding / anti-hallucination ----
# If the question shares no meaningful token with ANY retrieved chunk, abstain
# before calling the LLM. And require the model's answer to cite a source.
ABSTAIN_MSG = ("I don't have anything saved about that. Try adding it in "
               "**Add stuff**.")
REQUIRE_CITATION = True  # drop ungrounded (uncited) LLM answers

# ---- corpus ----
CORPUS_DIR = DATA_DIR / "corpus"   # drop .txt / .md files here to ingest them
CORPUS_DIR.mkdir(parents=True, exist_ok=True)
