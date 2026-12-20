"""
End-to-end tests: start mcp_server.py over stdio with a real MCP client and call each tool.

    pip install -r requirements-mcp.txt pytest
    pytest tests/
"""

import asyncio
import sys
from pathlib import Path

import pytest
from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client

ROOT = Path(__file__).resolve().parent.parent
SERVER = StdioServerParameters(command=sys.executable, args=[str(ROOT / "mcp_server.py")], cwd=str(ROOT))


async def _with_session(fn):
    async with stdio_client(SERVER) as (read, write):
        async with ClientSession(read, write) as session:
            await session.initialize()
            return await fn(session)


def run(fn):
    return asyncio.run(_with_session(fn))


def text_of(result):
    return "".join(block.text for block in result.content if hasattr(block, "text"))


def test_lists_three_tools():
    async def go(s):
        return {t.name for t in (await s.list_tools()).tools}
    assert run(go) == {"search_by_topic", "get_article_by_number", "compare_articles"}


def test_get_article_by_number_returns_that_article():
    async def go(s):
        return await s.call_tool("get_article_by_number", {"article_number": "Article 47"})
    result = run(go)
    assert not result.isError
    assert "Article (47)" in text_of(result)


def test_unknown_article_says_not_found():
    async def go(s):
        return await s.call_tool("get_article_by_number", {"article_number": "999"})
    assert "was not found" in text_of(run(go))


def test_search_by_topic_finds_gratuity():
    async def go(s):
        return await s.call_tool("search_by_topic", {"query": "end of service gratuity", "max_results": 3})
    result = run(go)
    assert not result.isError
    body = text_of(result)
    assert "gratuity" in body.lower()
    assert body.count("\n\n---\n\n") <= 2  # at most 3 sections


def test_compare_articles_returns_each():
    async def go(s):
        return await s.call_tool("compare_articles", {"article_numbers": ["49", "61"]})
    body = text_of(run(go))
    assert "Article (49)" in body and "Article (61)" in body


def test_bad_input_is_a_tool_error():
    async def go(s):
        return await s.call_tool("get_article_by_number", {"article_number": "abc"})
    assert run(go).isError


def test_info_resource():
    async def go(s):
        return await s.read_resource("law://info")
    contents = run(go).contents[0].text
    assert "Law No. (14) of 2004" in contents
