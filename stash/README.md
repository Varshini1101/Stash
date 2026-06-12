# Stash

Ask questions across screenshots, bookmarks, notes, and local text files.

Stash is a small RAG app with hybrid retrieval, cited answers, a library
browser, screenshot OCR, and local fallbacks when API keys are not configured.

## Screenshots

![Ask view](docs/screenshots/ask.png)

![Add stuff view](docs/screenshots/add-stuff.png)

## Stack

- Streamlit for the app UI
- OpenAI for generated answers with citations
- Pinecone for cloud vector search, with a local index fallback
- sentence-transformers for free local embeddings
- Tesseract OCR for reading uploaded screenshots

## Quickstart

```bash
pip install -r requirements.txt
streamlit run app.py
```

For screenshot search, also install the Tesseract OCR engine. The Python
`pytesseract` package is only the wrapper.

```bash
# macOS
brew install tesseract

# Ubuntu / Debian
sudo apt-get install tesseract-ocr

# Windows
# Install the UB-Mannheim build, then ensure tesseract.exe is on PATH.
```

Without Tesseract, screenshots are only searchable by the description you add
when uploading them.

## Environment

Copy `.env.example` to `.env` and fill in any keys you want to use.

```bash
cp .env.example .env
```

Both cloud services are optional. If a key is missing, the app falls back to a
local vector index and extractive answers.

Required only for cloud answers:

- `OPENAI_API_KEY`
- `OPENAI_MODEL`

Required only for Pinecone vector storage:

- `PINECONE_API_KEY`
- `PINECONE_INDEX_NAME`

Embeddings run locally by default with
`sentence-transformers/all-MiniLM-L6-v2`.

## Adding Your Own Stuff

- Upload screenshots in **Add stuff**. OCR runs automatically when Tesseract is
  installed.
- Import a Chrome `bookmarks.html` export.
- Add notes directly in the app.
- Drop `.txt` or `.md` files into `data/corpus/`.

Indexing runs automatically when items change.

## How It Works

```text
items.json -> chunk -> embed -> vector store
                         |
question -> semantic top-k
         -> BM25 top-k -> RRF fusion -> LLM or extractive answer -> citations
```

Relevant files:

- `app.py` - Streamlit UI
- `src/ingest.py` - notes, bookmarks, screenshots, OCR, and corpus loading
- `src/pipeline.py` - chunking and index rebuilds
- `src/embeddings.py` - local embedding model and fallback
- `src/vectorstore.py` - Pinecone and local vector stores
- `src/retrieval.py` - hybrid retrieval with reciprocal rank fusion
- `src/generation.py` - OpenAI answers and extractive fallback

## Data Privacy

Runtime data is intentionally ignored by Git:

- `.env`
- `data/items.json`
- `data/corpus/`
- `data/screenshots/`
- `data/index/`
- generated caches

Create your own `.env` and add your own data locally after cloning.
