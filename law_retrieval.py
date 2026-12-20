"""
Retrieval core for the Qatar Labour Law assistant.

This module has no Streamlit or MCP dependency, so the same code serves:
  - app.py          (the Streamlit chat app)
  - mcp_server.py   (the MCP server that exposes these functions as tools)
  - run_evals.py    (the evaluation suite)

Topic search defaults to semantic (embedding) search, which scored best in
run_evals.py. Set SEARCH_MODE=hybrid or SEARCH_MODE=bm25 to switch. If the
embedding model can't load, search falls back to BM25, so the app and MCP
server keep working.
"""

import os
import re
from functools import lru_cache
from pathlib import Path

ROOT = Path(__file__).resolve().parent

PDF_CANDIDATES = [
    "Qatar_Labor_Law_As_of_2024_1728321402.pdf",
    "qatar_labour_law.pdf",
]
TEXT_FALLBACK = "law_text_2024.txt"  # the PDF's text, pre-extracted with PyMuPDF


# --- Article-based chunking ---
# A real heading is "Article (N)" ending its line, optionally followed by a footnote
# number, e.g. "Article (51)12\n". Cross-references such as "Article (51) of this Law"
# are not headings, so they don't split an Article in two.
HEADING_SPLIT = re.compile(r"(?=Article\s*\(\d+\)\d{0,2}[ \t]*\n)")


def chunk_by_article(text, max_words=600, step=500, window=550):
    chunks = []
    for part in HEADING_SPLIT.split(text):
        part = part.strip()
        if not part:
            continue
        words = part.split()
        if len(words) <= max_words:
            chunks.append(part)
        else:
            for i in range(0, len(words), step):
                chunks.append(" ".join(words[i:i + window]))
    return chunks


# --- BM25 keyword search ---
STOPWORDS = set("""a an the is are am do does did i my me we our you your can could should would
must have has had to of in on for at by with and or if what how when where which who whom
be been being it its this that these those there their they them from as before after
during about into than then so not no any each per get gets much many""".split())


def tokens(text):
    return [w for w in re.findall(r"[a-z]+", text.lower()) if w not in STOPWORDS]


_bm25_cache = {}


def _bm25_for(chunks):
    """Build the BM25 index once per chunk list and reuse it."""
    key = id(chunks)
    cached = _bm25_cache.get(key)
    if cached is None or cached[0] is not chunks:
        from rank_bm25 import BM25Okapi
        cached = (chunks, BM25Okapi([tokens(c) for c in chunks]))
        _bm25_cache[key] = cached
    return cached[1]


# --- Semantic search (embeddings in ChromaDB) ---
# Uses ChromaDB's default embedding model (all-MiniLM-L6-v2, ONNX, ~80 MB, downloaded
# once to ~/.cache/chroma). Matches on meaning, so "sack" finds the termination Articles.
_semantic_cache = {}
_embedding_function = None  # None = ChromaDB's default model; tests can swap in another


def set_embedding_function(fn):
    """Use a different ChromaDB embedding function (e.g. in tests). Clears the index cache."""
    global _embedding_function
    _embedding_function = fn
    _semantic_cache.clear()


def _semantic_for(chunks):
    """Embed the chunks into an in-memory ChromaDB collection once, and reuse it."""
    key = id(chunks)
    cached = _semantic_cache.get(key)
    if cached is None or cached[0] is not chunks:
        import chromadb
        from chromadb.config import Settings
        client = chromadb.EphemeralClient(Settings(anonymized_telemetry=False))
        kwargs = {"embedding_function": _embedding_function} if _embedding_function else {}
        name = f"law_chunks_{key}"
        try:
            client.delete_collection(name)
        except Exception:
            pass
        col = client.create_collection(name=name, **kwargs)
        col.add(documents=list(chunks), ids=[str(i) for i in range(len(chunks))])
        cached = (chunks, col)
        _semantic_cache[key] = cached
    return cached[1]


def semantic_search(query, chunks, n=5):
    """Return chunk indices ranked by embedding similarity to the query."""
    col = _semantic_for(chunks)
    res = col.query(query_texts=[query], n_results=min(n, len(chunks)))
    return [int(i) for i in res["ids"][0]]


def bm25_search(query, chunks, n=5):
    """Return chunk indices ranked by BM25 score (only chunks that match at least one word)."""
    query_tokens = tokens(query)
    if not query_tokens:
        return []
    scores = _bm25_for(chunks).get_scores(query_tokens)
    order = sorted(range(len(chunks)), key=lambda i: -scores[i])
    return [i for i in order[:n] if scores[i] > 0]


# --- Hybrid: reciprocal rank fusion ---
RRF_K = 60          # standard constant; damps the gap between rank 1 and rank 2
CANDIDATES = 20     # how deep each method's list goes before fusing

_semantic_failed = None  # reason semantic search is unavailable, if it failed once


def reciprocal_rank_fusion(rankings, k=RRF_K):
    """Merge several ranked lists of chunk indices. Each list gives 1/(k + rank) to
    every item it contains; items high in any list, or present in several, rise."""
    scores = {}
    for ranking in rankings:
        for rank, idx in enumerate(ranking, start=1):
            scores[idx] = scores.get(idx, 0.0) + 1.0 / (k + rank)
    return sorted(scores, key=lambda i: -scores[i])


def _note_semantic_failure(e):
    global _semantic_failed
    _semantic_failed = f"{type(e).__name__}: {e}"
    import logging
    logging.getLogger(__name__).warning(
        "Semantic search unavailable, using BM25 only (%s)", _semantic_failed)


def hybrid_search(query, chunks, n=5):
    """BM25 + semantic, fused with RRF. Falls back to BM25 if embeddings are unavailable."""
    keyword = bm25_search(query, chunks, CANDIDATES)
    if _semantic_failed is None:
        try:
            meaning = semantic_search(query, chunks, CANDIDATES)
            return reciprocal_rank_fusion([keyword, meaning])[:n]
        except Exception as e:  # model download blocked, library clash, etc.
            _note_semantic_failure(e)
    return keyword[:n]


MODES = ("semantic", "hybrid", "bm25")
SEARCH_MODE = os.environ.get("SEARCH_MODE", "semantic").lower()
if SEARCH_MODE not in MODES:
    SEARCH_MODE = "semantic"


def ranked_indices(query, chunks, n=5, mode=None):
    """Chunk indices for a query, using the given mode (default: SEARCH_MODE)."""
    mode = mode or SEARCH_MODE
    if mode == "bm25":
        return bm25_search(query, chunks, n)
    if mode == "hybrid":
        return hybrid_search(query, chunks, n)
    if _semantic_failed is None:
        try:
            return semantic_search(query, chunks, n)
        except Exception as e:
            _note_semantic_failure(e)
    return bm25_search(query, chunks, n)


def search_mode():
    """The mode actually in use: SEARCH_MODE, or 'bm25' if embeddings failed to load."""
    if SEARCH_MODE == "bm25" or _semantic_failed:
        return "bm25"
    return SEARCH_MODE


# --- Tool functions ---
def search_by_topic(query, chunks, n=5, mode=None):
    """Find the n sections most relevant to a topic (semantic search by default)."""
    return [chunks[i] for i in ranked_indices(query, chunks, n, mode)]


def get_article_by_number(article_num, chunks):
    """Return the chunk that STARTS with the Article heading, so a cross-reference
    such as 'see Article (51) of this Law' inside another Article is never returned."""
    head = re.compile(rf"^\s*Article\s*\({re.escape(str(article_num))}\)\d{{0,2}}\s")
    results = [c for c in chunks if head.match(c)]
    # Articles 1-4 appear twice (promulgating law, then the Labour Law); the last is the Labour Law's.
    return results[-1:] if results else [f"Article ({article_num}) was not found in the provided law document."]


def compare_articles(article_numbers, chunks):
    """Get multiple articles for comparison"""
    results = []
    for num in article_numbers:
        results.extend(get_article_by_number(num, chunks))
    return results


# --- Loading the law document ---
def load_law_text(root=ROOT):
    """Return (full_text, source_name).

    Reads the PDF with PyMuPDF. If PyMuPDF is missing or blocked, or no PDF is
    present, falls back to the pre-extracted text file.
    """
    root = Path(root)
    try:
        import fitz  # PyMuPDF
        for name in PDF_CANDIDATES:
            path = root / name
            if path.exists():
                doc = fitz.open(path)
                return "".join(page.get_text() for page in doc), name
    except (ImportError, OSError):
        pass

    path = root / TEXT_FALLBACK
    if path.exists():
        return path.read_text(encoding="utf-8"), TEXT_FALLBACK

    raise FileNotFoundError(
        f"No law document found in {root}. Expected one of {PDF_CANDIDATES} or {TEXT_FALLBACK}."
    )


def build_chunks(full_text):
    """Chunk by Article; fall back to fixed windows if the headings aren't found."""
    chunks = chunk_by_article(full_text)
    if len(chunks) < 10:
        words = full_text.split()
        chunks = []
        i = 0
        while i < len(words):
            chunks.append(" ".join(words[i:i+500]))
            i += 450
    return chunks


@lru_cache(maxsize=1)
def load_chunks(root=str(ROOT)):
    """Return (chunks, chunk_count, source_name). Cached for the process lifetime."""
    full_text, source = load_law_text(root)
    chunks = build_chunks(full_text)
    return chunks, len(chunks), source


def warm_up():
    """Load the law and build both indexes now, so the first question is fast.
    Downloads the embedding model on first run. Returns the search mode in use."""
    chunks, _, _ = load_chunks()
    ranked_indices("annual leave", chunks, 1)
    return search_mode()
