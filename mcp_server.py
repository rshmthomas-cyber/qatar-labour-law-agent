"""
MCP server for the Qatar Labour Law RAG.

Exposes the same retrieval tools the Streamlit agent uses, so any MCP client
(Claude Desktop, Claude Code, Cursor, an ADK or LangGraph agent) can search
Law No. (14) of 2004 and cite Articles.

Run locally (stdio, for Claude Desktop / Claude Code):
    python mcp_server.py

Run over HTTP (for Docker or remote clients):
    python mcp_server.py --transport streamable-http --host 0.0.0.0 --port 8000
    # endpoint: http://localhost:8000/mcp
"""

import argparse
import os
import sys

from mcp.server.fastmcp import FastMCP

import law_retrieval

SEPARATOR = "\n\n---\n\n"
MAX_COMPARE = 10

mcp = FastMCP(
    name="qatar-labour-law",
    instructions=(
        "Tools for searching Qatar Labour Law No. (14) of 2004 and its amendments. "
        "Call a tool to get the legal text before answering, and cite Article numbers "
        "in the answer. If the text does not cover the question, say so. "
        "This is reference material, not legal advice."
    ),
)


def _chunks():
    chunks, _, _ = law_retrieval.load_chunks()
    return chunks


def _clean_article_number(value: str) -> str:
    """Accept '47', 'Article 47', 'art. (47)' and return '47'."""
    digits = "".join(ch for ch in str(value) if ch.isdigit())
    if not digits:
        raise ValueError(f"'{value}' is not an Article number. Pass a number such as '47'.")
    return str(int(digits))


@mcp.tool()
def search_by_topic(query: str, max_results: int = 5) -> str:
    """Search the Qatar Labour Law by topic, keyword or plain-language question.

    Use for general questions about rights, obligations, leave, salary,
    termination, working hours, gratuity and similar topics.

    Args:
        query: The topic to search for, e.g. 'overtime pay', 'annual leave',
            'termination notice', 'end of service gratuity'.
        max_results: How many law sections to return (1-10, default 5).
    """
    if not query.strip():
        raise ValueError("query must not be empty.")
    n = max(1, min(int(max_results), 10))
    results = law_retrieval.search_by_topic(query, _chunks(), n=n)
    if not results:
        return f"No sections of the law matched '{query}'. Try different keywords."
    return SEPARATOR.join(results)


@mcp.tool()
def get_article_by_number(article_number: str) -> str:
    """Get the text of one Article of the Qatar Labour Law by its number.

    Use when the user asks about a specific Article, e.g. 'what is Article 47'.

    Args:
        article_number: The Article number, e.g. '47', '73', '51'.
    """
    num = _clean_article_number(article_number)
    return SEPARATOR.join(law_retrieval.get_article_by_number(num, _chunks()))


@mcp.tool()
def compare_articles(article_numbers: list[str]) -> str:
    """Get several Articles of the Qatar Labour Law to compare side by side.

    Use when the user wants to compare provisions, e.g. resignation notice
    versus termination notice.

    Args:
        article_numbers: Article numbers to retrieve, e.g. ['47', '51', '54'].
            Up to 10.
    """
    if not article_numbers:
        raise ValueError("Pass at least one Article number.")
    if len(article_numbers) > MAX_COMPARE:
        raise ValueError(f"Pass at most {MAX_COMPARE} Article numbers.")
    nums = [_clean_article_number(a) for a in article_numbers]
    return SEPARATOR.join(law_retrieval.compare_articles(nums, _chunks()))


@mcp.resource("law://info")
def law_info() -> str:
    """Which document this server searches and how it is chunked."""
    _, count, source = law_retrieval.load_chunks()
    return (
        "Qatar Labour Law No. (14) of 2004 and the amendments thereof (as of 2024).\n"
        f"Source file: {source}\n"
        f"Sections indexed: {count} (chunked by Article heading)\n"
        f"Topic search: {law_retrieval.search_mode()} (BM25 + semantic, reciprocal rank fusion)\n"
        "For reference only. Not legal advice."
    )


@mcp.prompt()
def ask_labour_law(question: str) -> str:
    """A ready-made prompt for answering a Qatar Labour Law question with citations."""
    return (
        "Answer this question about Qatar Labour Law. First use the tools to find the "
        "relevant Articles. Cite Article numbers, show any formula for calculations "
        "(gratuity, leave pay), and say clearly if the law does not cover it.\n\n"
        f"Question: {question}"
    )


def main():
    parser = argparse.ArgumentParser(description="Qatar Labour Law MCP server")
    parser.add_argument(
        "--transport",
        choices=["stdio", "streamable-http", "sse"],
        default=os.environ.get("MCP_TRANSPORT", "stdio"),
    )
    parser.add_argument("--host", default=os.environ.get("MCP_HOST", "127.0.0.1"))
    parser.add_argument("--port", type=int, default=int(os.environ.get("MCP_PORT", "8000")))
    args = parser.parse_args()

    # Load the law and build the search indexes once at startup, so the first tool
    # call is fast. Logs to stderr (stdout is the MCP channel in stdio mode).
    mode = law_retrieval.warm_up()
    print(f"qatar-labour-law MCP server ready (search: {mode})", file=sys.stderr)

    if args.transport != "stdio":
        mcp.settings.host = args.host
        mcp.settings.port = args.port
    mcp.run(transport=args.transport)


if __name__ == "__main__":
    main()
