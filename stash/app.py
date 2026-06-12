"""Stash — ask everything you ever saved.

Run:  streamlit run app.py
"""
import datetime
import sys
from pathlib import Path

import streamlit as st

sys.path.insert(0, str(Path(__file__).resolve().parent))
from src import config, embeddings
from src.generation import answer
from src.ingest import (add_note, ingest_bookmarks_html, load_items,
                        ocr_status, save_items)
from src.models import SavedItem
from src.pipeline import rebuild_index
from src.retrieval import hybrid_search
from src.vectorstore import get_store

st.set_page_config(page_title="Stash", page_icon="🗃️", layout="wide",
                   initial_sidebar_state="expanded")

# ---------- styling ----------
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Fraunces:opsz,wght@9..144,500;9..144,600&family=Inter:wght@400;500;600&display=swap');

html, body, [class*="css"] { font-family: 'Inter', sans-serif; }
.stApp { background: #FAF8F4; }
h1, h2, h3 { font-family: 'Fraunces', serif !important; color: #1F1E1B; }

section[data-testid="stSidebar"] {
  background: #1E2B27; border-right: none;
}
section[data-testid="stSidebar"] * { color: #E9E6DD !important; }
section[data-testid="stSidebar"] .stRadio label { font-size: 15px; }

.stash-wordmark {
  font-family: 'Fraunces', serif; font-size: 30px; font-weight: 600;
  color: #E9E6DD; letter-spacing: 0.5px; padding: 6px 0 0 2px;
}
.stash-tag { font-size: 12.5px; color: #9DB5AC !important; margin-top: -6px; }

.stChatMessage { background: #FFFFFF; border: 1px solid #E8E3D8;
  border-radius: 14px; }

.src-card {
  background: #FFFFFF; border: 1px solid #E8E3D8; border-radius: 12px;
  padding: 14px 16px; margin-bottom: 10px;
}
.src-card.cited { border: 1.5px solid #0F6E56; background: #F4FBF8; }
.src-title { font-weight: 600; font-size: 14.5px; color: #1F1E1B; }
.src-meta { font-size: 12px; color: #8A857A; margin-top: 2px; }
.badge {
  display: inline-block; font-size: 11px; font-weight: 600;
  padding: 2px 9px; border-radius: 99px; margin-right: 6px;
}
.badge-screenshot { background: #FAEEDA; color: #854F0B; }
.badge-bookmark   { background: #E6F1FB; color: #185FA5; }
.badge-note       { background: #EEEDFE; color: #534AB7; }
.badge-document   { background: #E3F3EC; color: #0F6E56; }
.badge-cited      { background: #0F6E56; color: #FFFFFF; }
.badge-found      { background: #F1EFE8; color: #5F5E5A; }

.stat-card {
  background: #FFFFFF; border: 1px solid #E8E3D8; border-radius: 12px;
  padding: 18px 20px; text-align: left;
}
.stat-num { font-family: 'Fraunces', serif; font-size: 30px;
  font-weight: 600; color: #0F6E56; }
.stat-label { font-size: 12.5px; color: #8A857A; }

div.stButton > button, div.stFormSubmitButton > button {
  background: #0F6E56; color: #fff; border: none; border-radius: 10px;
  font-weight: 600; padding: 8px 18px;
}
div.stButton > button:hover { background: #0B5743; color: #fff; }
.stTextInput input, .stTextArea textarea {
  background: #FFFFFF; border: 1px solid #E8E3D8; border-radius: 10px;
}
hr { border-color: #E8E3D8; }
#MainMenu, footer { visibility: hidden; }
</style>
""", unsafe_allow_html=True)


# ---------- cached resources ----------
@st.cache_resource(show_spinner=False)
def _store():
    return get_store()


def _refresh():
    st.cache_resource.clear()
    st.session_state.pop("items", None)


def _items():
    if "items" not in st.session_state:
        st.session_state["items"] = load_items()
    return st.session_state["items"]


def _sync(force=False):
    """Keep the index fresh automatically. Cheap no-op when nothing changed."""
    from src.pipeline import ensure_index, rebuild_index
    holder = st.empty()
    state = {"bar": None}

    def prog(f, label):
        if state["bar"] is None:
            state["bar"] = holder.progress(0.0, text="Indexing your stash…")
        state["bar"].progress(f, text=label)

    res = (rebuild_index(_store(), progress=prog) if force
           else ensure_index(_store(), progress=prog))
    if res is not None:
        holder.empty()
        _refresh()
        n_items, n_chunks = res
        if n_items:
            st.toast(f"Indexed {n_items} items ({n_chunks} chunks)", icon="✅")
    return res


def _load_demo():
    import subprocess
    root = Path(__file__).resolve().parent
    subprocess.run([sys.executable, str(root / "scripts" / "make_demo_data.py")],
                   cwd=root, capture_output=True)
    _refresh()


_sync()  # auto-index on every load: rebuilds only when files changed


BADGE = {"screenshot": "badge-screenshot", "bookmark": "badge-bookmark",
         "note": "badge-note", "document": "badge-document"}
ICON = {"screenshot": "📱", "bookmark": "🔗", "note": "📝", "document": "📄"}


def _img(src, **kw):
    """st.image that works across Streamlit versions.

    `use_container_width` was added in newer Streamlit; older builds only have
    the deprecated `use_column_width`. Fall back gracefully either way."""
    if kw.pop("full_width", False):
        try:
            return st.image(src, use_container_width=True, **kw)
        except TypeError:
            try:
                return st.image(src, use_column_width=True, **kw)
            except TypeError:
                return st.image(src, **kw)
    return st.image(src, **kw)


def source_card(i, chunk, found_by, cited):
    cls = "src-card cited" if cited else "src-card"
    cited_badge = '<span class="badge badge-cited">cited</span>' if cited else ""
    found = {"both": "semantic + keyword", "semantic": "semantic",
             "keyword": "keyword"}[found_by]
    link = ""
    if chunk.original_ref.startswith("http"):
        link = (f'&nbsp;·&nbsp;<a href="{chunk.original_ref}" '
                f'target="_blank">open original</a>')
    st.markdown(f"""
<div class="{cls}">
  <span class="badge {BADGE.get(chunk.source_type,'badge-note')}">
    {ICON.get(chunk.source_type,'')} {chunk.source_type}</span>
  {cited_badge}
  <span class="badge badge-found">found by {found}</span>
  <div class="src-title">[{i}] {chunk.title}</div>
  <div class="src-meta">saved {chunk.timestamp}{link}</div>
</div>""", unsafe_allow_html=True)
    if chunk.thumbnail and Path(chunk.thumbnail).exists():
        with st.expander("view screenshot", expanded=cited):
            _img(chunk.thumbnail, width=260)


# ---------- sidebar ----------
with st.sidebar:
    st.markdown('<div class="stash-wordmark">🗃️ Stash</div>'
                '<div class="stash-tag">ask everything you ever saved</div>',
                unsafe_allow_html=True)
    st.markdown("")
    page = st.radio("Navigate", ["💬 Ask", "📚 Library", "➕ Add stuff"],
                    label_visibility="collapsed")
    st.markdown("---")
    store = _store()
    from src.generation import resolve_provider
    prov, model = resolve_provider()
    engine = f"{prov} ({model})" if prov else "extractive (no API key)"
    st.caption(f"In your stash: **{len(_items())} items**")
    st.caption(f"Vector store: **{store.name}**")
    st.caption(f"Embedder: **{embeddings.mode()}**")
    st.caption(f"Answers: **{engine}**")
    _ocr_ok, _ = ocr_status()
    st.caption(f"Screenshot OCR: **{'on ✅' if _ocr_ok else 'off ⚠️'}**")

# ---------- Ask ----------
if page == "💬 Ask":
    st.title("Ask your saved stuff")
    st.caption("Screenshots, bookmarks, notes — everything you saved, "
               "searchable and cited.")

    if not _items():
        st.info("Your stash is empty. Add your own things in **Add stuff**, "
                "or load a ready-made demo stash:")
        if st.button("✨ Load demo data (50+ items)"):
            with st.spinner("Creating demo stash…"):
                _load_demo()
            _sync()
            st.rerun()

    with st.expander("Filters"):
        c1, c2, c3 = st.columns(3)
        src_filter = c1.multiselect("Source type",
                                    ["screenshot", "bookmark", "note"])
        d_from = c2.date_input("From", value=None)
        d_to = c3.date_input("To", value=None)

    if "chat" not in st.session_state:
        st.session_state["chat"] = []

    for turn in st.session_state["chat"]:
        with st.chat_message(turn["role"]):
            st.markdown(turn["text"])
            if turn.get("results"):
                st.markdown("**Sources**")
                for i, (c, _s, by) in enumerate(turn["results"], start=1):
                    source_card(i, c, by, i in turn.get("cited", []))

    examples = ["What restaurant did Sam recommend?",
                "What's the wifi password at the cabin?",
                "Find the workout plan I saved",
                "Is the Japan Rail Pass worth it?"]
    if not st.session_state["chat"]:
        cols = st.columns(len(examples))
        for col, ex in zip(cols, examples):
            if col.button(ex, use_container_width=True):
                st.session_state["pending"] = ex
                st.rerun()

    q = st.chat_input("Ask anything you've ever saved…")
    q = q or st.session_state.pop("pending", None)

    if q:
        st.session_state["chat"].append({"role": "user", "text": q})
        with st.chat_message("user"):
            st.markdown(q)
        with st.chat_message("assistant"):
            with st.spinner("Searching your stash…"):
                results = hybrid_search(
                    store, q,
                    source_filter=src_filter or None,
                    date_from=d_from.isoformat() if d_from else None,
                    date_to=d_to.isoformat() if d_to else None)
                text, cited, _engine = answer(q, results)
            st.markdown(text)
            if results:
                st.markdown("**Sources**")
                for i, (c, _s, by) in enumerate(results, start=1):
                    source_card(i, c, by, i in cited)
        st.session_state["chat"].append(
            {"role": "assistant", "text": text, "results": results,
             "cited": cited})

# ---------- Library ----------
elif page == "📚 Library":
    st.title("Library")
    items = _items()
    c1, c2 = st.columns([3, 1])
    search = c1.text_input("Search your stash", placeholder="filter by title or text…")
    kind = c2.selectbox("Type", ["all", "screenshot", "bookmark", "note"])

    shown = [i for i in items
             if (kind == "all" or i.source_type == kind)
             and (not search or search.lower() in (i.title + i.text).lower())]
    st.caption(f"{len(shown)} of {len(items)} items")

    cols = st.columns(3)
    for idx, it in enumerate(sorted(shown, key=lambda x: x.timestamp,
                                    reverse=True)):
        with cols[idx % 3]:
            st.markdown(f"""
<div class="src-card">
  <span class="badge {BADGE.get(it.source_type,'badge-note')}">
    {ICON.get(it.source_type,'')} {it.source_type}</span>
  <div class="src-title">{it.title}</div>
  <div class="src-meta">saved {it.timestamp}</div>
</div>""", unsafe_allow_html=True)
            if it.thumbnail and Path(it.thumbnail).exists():
                _img(it.thumbnail, full_width=True)
            elif len(it.text) > 60:
                st.caption(it.text[:150] + "…")

# ---------- Add stuff ----------
elif page == "➕ Add stuff":
    st.title("Add to your stash")

    tab1, tab2, tab3 = st.tabs(["📱 Screenshots", "🔗 Bookmarks export",
                                "📝 Note"])
    new_items = []

    with tab1:
        ocr_ok, ocr_msg = ocr_status()
        if ocr_ok:
            st.caption("Upload screenshots — they're OCR'd automatically so you "
                       "can search whatever text they contain.")
        else:
            st.warning(
                f"⚠️ {ocr_msg}\n\nUntil OCR is on, a screenshot is only "
                "searchable by the description you add below — otherwise it's "
                "indexed by filename alone and questions about its contents "
                "won't find it.")
        files = st.file_uploader("Screenshots", type=["png", "jpg", "jpeg", "webp"],
                                 accept_multiple_files=True)
        captions = {}
        if files:
            if not ocr_ok:
                st.markdown("**Describe each screenshot** (used as its searchable "
                            "text since OCR is off):")
                for f in files:
                    captions[f.name] = st.text_input(
                        f.name, key=f"cap_{f.name}",
                        placeholder="e.g. Places to visit in San Diego — "
                                    "La Jolla, Pines, Old Town, Little Italy")
            else:
                with st.expander("Add descriptions (optional — overrides OCR)"):
                    for f in files:
                        captions[f.name] = st.text_input(
                            f.name, key=f"cap_{f.name}")
        if files and st.button("Save screenshots"):
            for f in files:
                dest = config.SCREENSHOTS_DIR / f.name
                dest.write_bytes(f.getvalue())
                cap = captions.get(f.name, "").strip()
                if cap:
                    dest.with_suffix(dest.suffix + ".txt").write_text(
                        cap, encoding="utf-8")
            _sync(force=True)
            # Honest feedback: which ones are actually searchable by content?
            saved_names = {f.name for f in files}
            fresh = [i for i in load_items()
                     if i.source_type == "screenshot"
                     and Path(i.original_ref).name in saved_names]
            blind = [i for i in fresh if not i.text.strip()]
            if not blind:
                st.success(f"Saved and indexed {len(files)} screenshot(s) — "
                           "ready to ask about. ✅")
            else:
                names = ", ".join(Path(i.original_ref).name for i in blind)
                st.warning(
                    f"Saved {len(files)}, but {len(blind)} couldn't be read "
                    f"({names}). They're indexed by filename only and won't "
                    "match questions about their contents. Turn on OCR, or add "
                    "a description above and save again.")

    with tab2:
        st.caption("Chrome → Bookmark manager → ⋮ → Export bookmarks.")
        bm = st.file_uploader("bookmarks.html", type=["html"])
        fetch = st.checkbox("Fetch and extract full article text "
                            "(needs internet + trafilatura)", value=False)
        if bm and st.button("Import bookmarks"):
            with st.spinner("Importing…"):
                imported = ingest_bookmarks_html(bm.getvalue().decode("utf-8",
                                                 "ignore"), fetch=fetch)
            items = {i.id: i for i in load_items()}
            for it in imported:
                items[it.id] = it
            save_items(list(items.values()))
            _refresh()
            _sync()
            st.success(f"Imported and indexed {len(imported)} bookmark(s) — "
                       "ready to ask about.")

    with tab3:
        title = st.text_input("Title (optional)")
        body = st.text_area("Anything worth remembering…", height=140)
        if st.button("Save note") and body.strip():
            it = add_note(body.strip(), title.strip())
            items = load_items() + [it]
            save_items(items)
            _refresh()
            _sync()
            st.success("Saved and indexed — ready to ask about.")

    st.markdown("---")
    st.caption("Everything is indexed automatically the moment it's added — "
               "including any `.txt`/`.md` files you drop into "
               "`data/corpus/`. No rebuild step needed.")
