"""Phase 10 tests: MCP integrations (Context7 + playwright-mcp as tool
clients, browser domain allowlist enforced via pre_tool_call).

Per plan.md DoD: run one context7 doc lookup and one browser navigation task
(allowlisted domain), twice each, both succeed with valid non-empty results.
Additionally, twice attempt a navigation to a non-allowlisted domain and
confirm it's blocked both times.

These tests spawn real `npx` subprocesses (context7-mcp, playwright-mcp) -
they're slower than the rest of the suite and require network access on
first run (npx package fetch) plus a working Chromium (see
harness.mcp.client._find_local_chromium). Marked so they can be skipped in
environments without npx/node.
"""

from __future__ import annotations

import shutil

import pytest

from harness.loop.hooks import LoopState, pre_tool_call
from harness.mcp.client import McpClient, context7_config, playwright_config

NPX_AVAILABLE = shutil.which("npx") is not None

pytestmark = pytest.mark.skipif(not NPX_AVAILABLE, reason="npx not available")

ALLOWLIST = {"docs.python.org"}


async def _context7_lookup(query: str, library_name: str) -> str:
    async with McpClient(context7_config()) as client:
        result = await client.call_tool(
            "resolve-library-id", {"query": query, "libraryName": library_name}
        )
        return str(result)


@pytest.mark.anyio
async def test_context7_doc_lookup_succeeds_run_1():
    result = await _context7_lookup("react hooks", "React")
    assert result
    assert "React" in result


@pytest.mark.anyio
async def test_context7_doc_lookup_succeeds_run_2():
    result = await _context7_lookup("react hooks", "React")
    assert result
    assert "React" in result


async def _navigate(url: str) -> str:
    async with McpClient(playwright_config(headless=True)) as client:
        result = await client.call_tool("browser_navigate", {"url": url})
        return str(result)


@pytest.mark.anyio
async def test_browser_navigation_allowlisted_domain_run_1():
    # First confirm the hook itself allows it (this is what the loop would
    # check before ever calling the tool).
    decision = pre_tool_call(
        "browser_navigate",
        {"url": "https://docs.python.org/3/"},
        LoopState(session_id="mcp-test"),
        tool_schemas={"browser_navigate": ["url"]},
        domain_allowlist=ALLOWLIST,
    )
    assert decision.allowed is True

    result = await _navigate("https://docs.python.org/3/")
    assert result
    assert "docs.python.org" in result


@pytest.mark.anyio
async def test_browser_navigation_allowlisted_domain_run_2():
    decision = pre_tool_call(
        "browser_navigate",
        {"url": "https://docs.python.org/3/"},
        LoopState(session_id="mcp-test"),
        tool_schemas={"browser_navigate": ["url"]},
        domain_allowlist=ALLOWLIST,
    )
    assert decision.allowed is True

    result = await _navigate("https://docs.python.org/3/")
    assert result
    assert "docs.python.org" in result


def test_browser_navigation_disallowed_domain_blocked_run_1():
    """Blocked at the hook level - the whole point is the tool never even
    gets called for a non-allowlisted domain, so no subprocess is needed.
    """
    decision = pre_tool_call(
        "browser_navigate",
        {"url": "https://evil.example.com/page"},
        LoopState(session_id="mcp-test"),
        tool_schemas={"browser_navigate": ["url"]},
        domain_allowlist=ALLOWLIST,
    )
    assert decision.allowed is False
    assert "not in browser allowlist" in decision.reason


def test_browser_navigation_disallowed_domain_blocked_run_2():
    decision = pre_tool_call(
        "browser_navigate",
        {"url": "https://evil.example.com/page"},
        LoopState(session_id="mcp-test"),
        tool_schemas={"browser_navigate": ["url"]},
        domain_allowlist=ALLOWLIST,
    )
    assert decision.allowed is False
    assert "not in browser allowlist" in decision.reason
