"""Rebuild the search index from the command line.

Run:  python scripts/index.py
"""
import sys
from pathlib import Path

if hasattr(sys.stdout, "reconfigure"):  # never crash on console encoding
    sys.stdout.reconfigure(errors="replace")

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from src.pipeline import rebuild_index
from src.vectorstore import get_store


def main() -> None:
    store = get_store()
    print(f"Vector store: {store.name}")
    n_items, n_chunks = rebuild_index(
        store, progress=lambda f, label: print(f"  {f:>4.0%}  {label}"))
    print(f"Indexed {n_items} items as {n_chunks} chunks.")


if __name__ == "__main__":
    main()
