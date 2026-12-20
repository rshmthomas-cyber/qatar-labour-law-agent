# Qatar Labour Law AI Assistant

An agentic RAG legal assistant for Qatar Labour Law No. (14) of 2004 (as amended to 2024).
It answers natural-language questions with Article-level citations, and it is available two ways:

- **Streamlit chat app**: Claude decides which retrieval tools to call, then answers with citations.
- **MCP server**: the same retrieval tools exposed over the Model Context Protocol, so any MCP
  client (Claude Desktop, Claude Code, Cursor, an ADK or LangGraph agent) can use them.

## Tech Stack
Python | Claude API (tool use) | BM25 (rank_bm25) | Streamlit | MCP (Python SDK) | PyMuPDF | Docker

<img width="1920" height="1080" alt="Screenshot (98)" src="https://github.com/user-attachments/assets/6440b129-5f34-4258-8e2c-4701db6048c6" />

## Live Demo
hr-law-assistant.streamlit.app

## Project layout

| File | What it does |
|---|---|
| `law_retrieval.py` | Retrieval core: PDF loading, Article-heading chunking, BM25 search and the three tools. No UI code. |
| `app.py` | Streamlit chat app with the agentic tool-use loop. |
| `mcp_server.py` | MCP server exposing the tools (stdio or streamable HTTP). |
| `run_evals.py`, `gold_set.json` | Evaluation suite: Article lookup accuracy, retrieval Hit@1 / Recall@5 / MRR, optional LLM-judged answers. |
| `tests/` | End-to-end tests that start the MCP server and call every tool. |

`app.py`, `mcp_server.py` and `run_evals.py` all import `law_retrieval.py`, so the chat app,
the MCP server and the eval numbers always run the same code.

## MCP server

### Tools

| Tool | Input | Returns |
|---|---|---|
| `search_by_topic` | `query`, optional `max_results` (1–10) | The most relevant sections of the law |
| `get_article_by_number` | `article_number` (`"47"` or `"Article 47"`) | The text of that Article |
| `compare_articles` | `article_numbers` (up to 10) | Each Article, for side-by-side comparison |

It also provides a `law://info` resource (source document and index size) and an
`ask_labour_law` prompt that tells the model to look up Articles and cite them.

### Run locally

```bash
pip install -r requirements-mcp.txt
python mcp_server.py                                   # stdio
python mcp_server.py --transport streamable-http       # http://127.0.0.1:8000/mcp
```

Try it in the MCP Inspector:

```bash
npx @modelcontextprotocol/inspector python mcp_server.py
```

### Use it from Claude Desktop

Add this to `claude_desktop_config.json` (Settings → Developer → Edit Config), using the full
path to your clone, then restart Claude Desktop:

```json
{
  "mcpServers": {
    "qatar-labour-law": {
      "command": "python",
      "args": ["C:/path/to/qatar-labour-law-agent/mcp_server.py"]
    }
  }
}
```

### Use it from Claude Code

```bash
claude mcp add qatar-labour-law -- python /path/to/qatar-labour-law-agent/mcp_server.py
```

### Run with Docker

```bash
docker build -t qatar-labour-law-mcp .
docker run --rm -p 8000:8000 qatar-labour-law-mcp
# MCP endpoint: http://localhost:8000/mcp
```

### Tests

```bash
pip install -r requirements-mcp.txt pytest
pytest tests/
```

## Streamlit app

```bash
pip install -r requirements.txt
streamlit run app.py
```

Set these in `.streamlit/secrets.toml` (or the Streamlit Cloud secrets panel):

```toml
APP_PASSWORD = "choose-a-password"
ANTHROPIC_API_KEY = "sk-ant-..."
```

The app has no default password. If `APP_PASSWORD` is not set, login is refused.

## Retrieval

- **Chunking:** the law is split at real Article headings (`Article (N)` at the end of a line), so a
  cross-reference like "see Article (51) of this Law" never splits an Article in two.
- **Article lookup:** returns the section that *starts* with the requested heading.
- **Topic search:** BM25 with stopword removal. Rare, specific words (e.g. "gratuity") count more
  than common ones, and long sections don't win just by being long.

Measured with `run_evals.py` on 141 Articles and 24 hand-labelled questions:

| | Previous (keyword overlap) | Current (BM25 + heading chunks) |
|---|---|---|
| Article lookup, full Article returned | 93% | **100%** |
| Topic search, right Article ranked 1st (Hit@1) | 29% | **54%** |
| Topic search, right Article in top 5 (Recall@5) | 58% | **83%** |
| MRR | 0.38 | **0.66** |

## Evaluation

```bash
pip install pymupdf rank_bm25 anthropic
python run_evals.py          # Article lookup + retrieval metrics, no API key needed
python run_evals.py --llm    # also LLM-judged answer quality
```

## Disclaimer
For reference only. Does not constitute legal advice.
