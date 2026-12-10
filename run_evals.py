"""
Evaluation suite for the Qatar Labour Law Agent (app.py).

Three evals:
  1. Article lookup accuracy - does get_article_by_number() return the full, real Article N?
  2. Topic retrieval quality - Hit@1, Recall@5 and MRR on a hand-labelled question set,
     comparing the app's current keyword search with BM25 and a fixed chunker.
  3. End-to-end answer quality (optional, needs ANTHROPIC_API_KEY) - runs the real agent
     loop headlessly and uses Claude as a judge for groundedness, correctness, citations
     and "says not covered" on out-of-scope questions.

Usage (from the repo root):
    pip install pymupdf rank_bm25 anthropic
    python evals/run_evals.py                 # evals 1 and 2, free, no API key
    python evals/run_evals.py --llm           # also eval 3 (costs API credits)
                                              # unscoped API key? also set ANTHROPIC_WORKSPACE_ID
    python evals/run_evals.py --semantic      # also semantic search via ChromaDB, if installed

The retrieval and tool functions are loaded straight from app.py, so the numbers
always describe the code that is actually deployed.
"""

import argparse
import json
import os
import re
import sys
import warnings
from pathlib import Path

warnings.filterwarnings("ignore")

HERE = Path(__file__).resolve().parent
# Works whether this file sits in the repo root (next to app.py) or in an evals/ subfolder.
ROOT = HERE if (HERE / "app.py").exists() else HERE.parent
GOLD = next((p for p in (HERE / "gold_set.json", ROOT / "evals" / "gold_set.json", ROOT / "gold_set.json") if p.exists()),
            HERE / "gold_set.json")
PDF_CANDIDATES = ["Qatar_Labor_Law_As_of_2024_1728321402.pdf", "qatar_labour_law.pdf"]
K = 5  # search_by_topic returns 5 chunks, so we score the top 5


# ----------------------------------------------------------------------------
# Load the real functions from app.py (everything between the chunking marker and
# the tool definitions), without running the Streamlit UI.
# ----------------------------------------------------------------------------
def load_app_functions():
    if not (ROOT / "app.py").exists():
        sys.exit(f"app.py not found. Put run_evals.py next to app.py or in an evals/ folder inside the repo. Looked in: {ROOT}")
    src = (ROOT / "app.py").read_text(encoding="utf-8")
    try:
        body = src.split("# --- Article-based chunking ---")[1].split("# --- Tool definitions")[0]
    except IndexError:
        sys.exit("Could not find the chunking/tool section markers in app.py.")
    ns = {"re": re}
    exec(body, ns)
    return ns


TEXT_FALLBACK = "law_text_2024.txt"  # the PDF's text, pre-extracted with PyMuPDF


def load_pdf_text():
    try:
        import fitz  # PyMuPDF
    except (ImportError, OSError) as e:
        # Some Windows machines block PyMuPDF's DLL (Smart App Control / Application Control).
        # Fall back to the same text, extracted with PyMuPDF on another machine.
        for p in (HERE / TEXT_FALLBACK, ROOT / TEXT_FALLBACK, ROOT / "evals" / TEXT_FALLBACK):
            if p.exists():
                print(f"PyMuPDF could not load here ({type(e).__name__}); using pre-extracted text {p.name}")
                return p.read_text(encoding="utf-8"), p.name
        sys.exit(f"PyMuPDF could not load ({e}) and {TEXT_FALLBACK} was not found next to run_evals.py.")
    for name in PDF_CANDIDATES:
        p = ROOT / name
        if p.exists():
            return "".join(page.get_text() for page in fitz.open(p)), name
    sys.exit("Law PDF not found in the repo root.")


def norm(s):
    return re.sub(r"\s+", " ", s).strip().lower()


# ----------------------------------------------------------------------------
# Ground truth: the real text of each Article.
# A real heading is "Article (N)" ending its line (optionally with a footnote number),
# e.g. "Article (51)12\n". Cross-references such as "Article (51) of this Law" are not.
# ----------------------------------------------------------------------------
HEADER = re.compile(r"Article\s*\((\d+)\)\d{0,2}[ \t]*\n")


def real_articles(text):
    matches = list(HEADER.finditer(text))
    articles = {}
    for i, m in enumerate(matches):
        end = matches[i + 1].start() if i + 1 < len(matches) else len(text)
        # Later occurrences win: Articles 1-4 appear first in the promulgating law,
        # then again in the Labour Law itself.
        articles[int(m.group(1))] = text[m.start():end]
    return articles


def fingerprints(article_text):
    """Two 50-character snippets from ~30% and ~60% into the body. A chunk counts as holding the
    article only if it contains one of them, so a chunk cut off early (e.g. at a cross-reference)
    does not count: that is the point, because the agent would then miss the rest of the rule."""
    body = norm(article_text)
    n = len(body)
    return [body[int(n * f):int(n * f) + 50] for f in (0.3, 0.6) if n > 120] or [body[-50:]]


def chunk_is_relevant(chunk, prints):
    c = norm(chunk)
    return any(p in c for p in prints)


# ----------------------------------------------------------------------------
# Alternative chunker and retrievers to compare against the deployed ones
# ----------------------------------------------------------------------------
def chunk_by_real_headings(text, max_words=600, step=500, window=550):
    parts = re.split(r"(?=Article\s*\(\d+\)\d{0,2}[ \t]*\n)", text)
    chunks = []
    for part in parts:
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


def get_article_by_heading(article_num, chunks):
    """Lookup that only accepts a chunk that STARTS with the heading, so a cross-reference
    like 'see Article (51) of this Law' inside another article can't be returned."""
    head = re.compile(rf"^\s*Article\s*\({re.escape(str(article_num))}\)\d{{0,2}}\s")
    results = [c for c in chunks if head.match(c)]
    return results[-1:] if results else [f"Article ({article_num}) was not found in the provided law document."]


STOPWORDS = set("""a an the is are am do does did i my me we our you your can could should would
must have has had to of in on for at by with and or if what how when where which who whom
be been being it its this that these those there their they them from as before after
during about into than then so not no any each per get gets much many""".split())


def tokens(s):
    return [w for w in re.findall(r"[a-z]+", s.lower()) if w not in STOPWORDS]


class BM25Retriever:
    def __init__(self, chunks):
        from rank_bm25 import BM25Okapi
        self.chunks = chunks
        self.bm25 = BM25Okapi([tokens(c) for c in chunks])

    def __call__(self, query, n=K):
        scores = self.bm25.get_scores(tokens(query))
        order = sorted(range(len(scores)), key=lambda i: -scores[i])
        return [self.chunks[i] for i in order[:n]]


class ChromaRetriever:
    def __init__(self, chunks):
        import chromadb
        client = chromadb.EphemeralClient()
        col = client.create_collection(name="eval_chunks")
        col.add(documents=chunks, ids=[f"c{i}" for i in range(len(chunks))])
        self.col = col

    def __call__(self, query, n=K):
        return self.col.query(query_texts=[query], n_results=n)["documents"][0]


# ----------------------------------------------------------------------------
# Eval 1: Article lookup
# ----------------------------------------------------------------------------
def eval_article_lookup(lookup, chunks, articles, label):
    total, correct_top1, any_correct, wrong = 0, 0, 0, []
    for num in range(5, 146):  # Articles 1-4 are ambiguous (promulgating law vs Labour Law)
        if num not in articles:
            continue
        total += 1
        prints = fingerprints(articles[num])
        results = lookup(str(num), chunks)
        hits = [chunk_is_relevant(r, prints) for r in results]
        if hits and hits[0]:
            correct_top1 += 1
        else:
            wrong.append(num)
        if any(hits):
            any_correct += 1
    print(f"  {label:<38} full Article as top result: {correct_top1}/{total} ({correct_top1 / total:.0%})"
          f"   in any result: {any_correct}/{total} ({any_correct / total:.0%})")
    if wrong:
        print(f"  {'':<38} incomplete/wrong for Articles: {wrong[:20]}{' ...' if len(wrong) > 20 else ''}")
    return correct_top1 / total


# ----------------------------------------------------------------------------
# Eval 2: Topic retrieval
# ----------------------------------------------------------------------------
def eval_retrieval(name, retrieve, questions, articles, verbose=False):
    hit1 = recall = mrr = 0.0
    misses = []
    for q in questions:
        prints = [fingerprints(articles[a]) for a in q["articles"]]
        results = retrieve(q["question"])[:K]
        ranks = [i for i, ch in enumerate(results) if any(chunk_is_relevant(ch, p) for p in prints)]
        found = {a for a, p in zip(q["articles"], prints) if any(chunk_is_relevant(ch, p) for ch in results)}
        hit1 += 1 if ranks and ranks[0] == 0 else 0
        recall += len(found) / len(q["articles"])
        mrr += 1 / (ranks[0] + 1) if ranks else 0
        if not ranks:
            misses.append(q["id"])
    n = len(questions)
    print(f"  {name:<38} Hit@1 {hit1 / n:5.0%}   Recall@{K} {recall / n:5.0%}   MRR {mrr / n:.2f}"
          f"   missed: {', '.join(misses) if misses else 'none'}")
    return {"hit@1": hit1 / n, f"recall@{K}": recall / n, "mrr": mrr / n, "missed": misses}


# ----------------------------------------------------------------------------
# Eval 3: End-to-end answers with an LLM judge
# ----------------------------------------------------------------------------
JUDGE_PROMPT = """You are grading an AI assistant's answer about Qatar Labour Law.

QUESTION: {question}

LAW TEXT THE ASSISTANT RETRIEVED (its only allowed source):
{context}

REFERENCE ARTICLE TEXT (the correct source{ref_note}):
{reference}

ASSISTANT'S ANSWER:
{answer}

Grade strictly. Reply with JSON only, no other text:
{{"grounded": true/false,      // every factual claim is supported by the retrieved law text
  "correct": true/false,       // the answer agrees with the reference article (for out-of-scope: says the law does not cover it)
  "cites_article": true/false, // it names the right Article number(s) (for out-of-scope: true if it cites nothing made up)
  "unsupported_claims": ["..."]}}"""


def run_agent_headless(app, tools, system, question, chunks, client, model, max_steps=6):
    """Same loop as run_agent() in app.py, minus Streamlit, plus a step limit."""
    messages = [{"role": "user", "content": question}]
    retrieved, calls = [], []
    for _ in range(max_steps):
        resp = client.messages.create(model=model, max_tokens=2000, system=system, tools=tools, messages=messages)
        if resp.stop_reason != "tool_use":
            return "".join(b.text for b in resp.content if hasattr(b, "text")), retrieved, calls
        messages.append({"role": "assistant", "content": resp.content})
        results = []
        for b in resp.content:
            if b.type != "tool_use":
                continue
            calls.append(f"{b.name}({json.dumps(b.input)})")
            if b.name == "search_by_topic":
                out = app["search_by_topic"](b.input["query"], chunks)
            elif b.name == "get_article_by_number":
                out = app["get_article_by_number"](b.input["article_number"], chunks)
            elif b.name == "compare_articles":
                out = app["compare_articles"](b.input["article_numbers"], chunks)
            else:
                out = ["Tool not found"]
            retrieved.extend(out)
            results.append({"type": "tool_result", "tool_use_id": b.id, "content": "\n\n---\n\n".join(out)})
        messages.append({"role": "user", "content": results})
    return "[stopped: step limit reached]", retrieved, calls


def eval_answers(app, chunks, articles, gold, model, judge_model):
    import anthropic
    src = (ROOT / "app.py").read_text(encoding="utf-8")
    tools_ns = {}
    exec("tools = " + src.split("tools = ", 1)[1].split("# --- Agentic loop")[0], tools_ns)
    system = re.search(r'system = """(.*?)"""', src, re.S).group(1)
    # A key created outside a workspace needs the workspace named on every request.
    ws = os.environ.get("ANTHROPIC_WORKSPACE_ID")
    client = anthropic.Anthropic(default_headers={"anthropic-workspace-id": ws}) if ws else anthropic.Anthropic()

    rows = []
    items = [(q, True) for q in gold["topic_questions"]] + [(q, False) for q in gold["out_of_scope_questions"]]
    for q, in_scope in items:
        answer, retrieved, calls = run_agent_headless(app, tools_ns["tools"], system, q["question"], chunks, client, model)
        reference = "\n\n".join(articles[a] for a in q["articles"]) if in_scope else "(none - the law does not cover this)"
        prompt = JUDGE_PROMPT.format(
            question=q["question"], context="\n\n---\n\n".join(retrieved)[:30000] or "(nothing retrieved)",
            reference=reference[:8000], answer=answer,
            ref_note=f": Article(s) {q['articles']}" if in_scope else ": out of scope")
        resp = client.messages.create(model=judge_model, max_tokens=4000,
                                      messages=[{"role": "user", "content": prompt}])
        # Newer models may return a thinking block before the text, so join only the text blocks.
        verdict = "".join(getattr(b, "text", "") for b in resp.content if getattr(b, "type", "") == "text")
        try:
            v = json.loads(re.search(r"\{.*\}", verdict, re.S).group(0))
        except Exception:
            v = {"grounded": None, "correct": None, "cites_article": None, "unsupported_claims": [verdict[:200]]}
        rows.append({"id": q["id"], "in_scope": in_scope, "question": q["question"], "tool_calls": calls,
                     "steps": len(calls), "answer": answer, **v})
        print(f"  {q['id']}  grounded={v.get('grounded')}  correct={v.get('correct')}  "
              f"cites={v.get('cites_article')}  tools={len(calls)}")

    def rate(key, subset):
        vals = [r[key] for r in subset if r[key] is not None]
        return sum(vals) / len(vals) if vals else 0

    ins = [r for r in rows if r["in_scope"]]
    oos = [r for r in rows if not r["in_scope"]]
    print(f"\n  In-scope ({len(ins)}):  grounded {rate('grounded', ins):.0%}   correct {rate('correct', ins):.0%}"
          f"   cites right Article {rate('cites_article', ins):.0%}")
    print(f"  Out-of-scope ({len(oos)}): correctly says not covered {rate('correct', oos):.0%}")
    out = HERE / "answer_eval_results.json"
    out.write_text(json.dumps(rows, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"  Full answers and verdicts saved to {out} - read them, don't just trust the judge.")


# ----------------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--llm", action="store_true", help="run the end-to-end answer eval (needs ANTHROPIC_API_KEY)")
    ap.add_argument("--semantic", action="store_true", help="also test ChromaDB semantic search")
    ap.add_argument("--model", default="claude-sonnet-5-5", help="model the agent uses (claude-sonnet-4-5 was retired on 2026-11-30)")
    ap.add_argument("--judge-model", default="claude-sonnet-5-5")
    args = ap.parse_args()

    app = load_app_functions()
    text, pdf = load_pdf_text()
    if not GOLD.exists():
        sys.exit(f"gold_set.json not found. Put it in the same folder as run_evals.py ({HERE}).")
    gold = json.loads(GOLD.read_text(encoding="utf-8"))
    articles = real_articles(text)
    questions = gold["topic_questions"]

    app_chunks = app["chunk_by_article"](text)
    fixed_chunks = chunk_by_real_headings(text)

    print(f"PDF: {pdf}")
    print(f"Real Articles found: {len(articles)}   chunks (app.py): {len(app_chunks)}   chunks (fixed headings): {len(fixed_chunks)}")
    oos_terms = {"passport": "passport", "housing allowance": "housing allowance", "working from home": "from home"}
    for label, term in oos_terms.items():
        if term in text.lower():
            print(f"  NOTE: '{term}' appears in the PDF - re-check whether out-of-scope label for '{label}' is right.")

    print("\n[1] Article lookup accuracy, Articles 5-145")
    eval_article_lookup(app["get_article_by_number"], app_chunks, articles, "app.py lookup + chunks (current)")
    eval_article_lookup(app["get_article_by_number"], fixed_chunks, articles, "app.py lookup, fixed chunks")
    eval_article_lookup(get_article_by_heading, fixed_chunks, articles, "heading-anchored lookup, fixed chunks")

    print(f"\n[2] Topic retrieval on {len(questions)} labelled questions (top {K})")
    eval_retrieval("keyword overlap, app.py chunks (current)", lambda q: app["search_by_topic"](q, app_chunks), questions, articles)
    eval_retrieval("keyword overlap, fixed chunks", lambda q: app["search_by_topic"](q, fixed_chunks), questions, articles)
    eval_retrieval("BM25 + stopwords, fixed chunks", BM25Retriever(fixed_chunks), questions, articles)
    if args.semantic:
        try:
            eval_retrieval("ChromaDB semantic, fixed chunks", ChromaRetriever(fixed_chunks), questions, articles)
        except Exception as e:
            print(f"  ChromaDB semantic search skipped: {e}")

    if args.llm:
        if not os.environ.get("ANTHROPIC_API_KEY"):
            sys.exit("\n[3] Set ANTHROPIC_API_KEY to run the answer eval.")
        print(f"\n[3] End-to-end answers, agent={args.model}, judge={args.judge_model}")
        eval_answers(app, app_chunks, articles, gold, args.model, args.judge_model)


if __name__ == "__main__":
    main()
