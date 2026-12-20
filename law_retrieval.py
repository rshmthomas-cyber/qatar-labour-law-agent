"""
Retrieval core for the Qatar Labour Law assistant.

This module has no Streamlit or MCP dependency, so the same code serves:
  - app.py          (the Streamlit chat app)
  - mcp_server.py   (the MCP server that exposes these functions as tools)
  - run_evals.py    (the evaluation suite)
"""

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
def chunk_by_article(text):
    pattern = r'(?=Article\s*\(\d+\))'
    parts = re.split(pattern, text, flags=re.IGNORECASE)
    chunks = []
    for part in parts:
        part = part.strip()
        if not part:
            continue
        words = part.split()
        if len(words) <= 600:
            chunks.append(part)
        else:
            for i in range(0, len(words), 500):
                sub = " ".join(words[i:i+550])
                if sub.strip():
                    chunks.append(sub)
    return chunks


# --- Tool functions ---
def search_by_topic(query, chunks, n=5):
    """Search chunks by keyword relevance"""
    query_words = set(query.lower().split())
    scored = []
    for chunk in chunks:
        chunk_words = set(chunk.lower().split())
        score = len(query_words & chunk_words)
        if score > 0:
            scored.append((score, chunk))
    scored.sort(reverse=True)
    return [c for _, c in scored[:n]]

def get_article_by_number(article_num, chunks):
    """Get specific article by number — direct text match"""
    pattern = f"Article ({article_num})"
    results = [c for c in chunks if pattern in c]
    return results[:2] if results else [f"Article ({article_num}) was not found in the provided law document."]

def compare_articles(article_numbers, chunks):
    """Get multiple articles for comparison"""
    results = []
    for num in article_numbers:
        articles = get_article_by_number(num, chunks)
        results.extend(articles)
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
