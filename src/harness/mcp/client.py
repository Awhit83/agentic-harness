"""Minimal MCP (Model Context Protocol) client wrapper.

Connects to any MCP server over stdio (both Context7 and playwright-mcp run
this way via `npx`) and exposes just enough surface area for the harness:
list available tools, and call one by name with arguments. Kept deliberately
thin - this is a client, not a framework; the guardrail/allowlist logic
stays in the hook registry (Phase 9), not here.
"""

from __future__ import annotations

from contextlib import AsyncExitStack
from dataclasses import dataclass
from pathlib import Path

from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client


@dataclass(frozen=True)
class McpServerConfig:
    """Launch config for an MCP server run as a subprocess over stdio."""

    name: str
    command: str
    args: list[str]
    env: dict[str, str] | None = None


class McpClient:
    """Async context manager around one MCP server connection.

    Usage:
        async with McpClient(config) as client:
            tools = await client.list_tools()
            result = await client.call_tool("resolve-library-id", {"libraryName": "react"})
    """

    def __init__(self, config: McpServerConfig) -> None:
        self.config = config
        self._exit_stack = AsyncExitStack()
        self._session: ClientSession | None = None

    async def __aenter__(self) -> "McpClient":
        params = StdioServerParameters(
            command=self.config.command, args=self.config.args, env=self.config.env
        )
        read_stream, write_stream = await self._exit_stack.enter_async_context(
            stdio_client(params)
        )
        session = await self._exit_stack.enter_async_context(
            ClientSession(read_stream, write_stream)
        )
        await session.initialize()
        self._session = session
        return self

    async def __aexit__(self, exc_type, exc, tb) -> None:
        await self._exit_stack.aclose()
        self._session = None

    async def list_tools(self) -> list[str]:
        assert self._session is not None, "McpClient must be used as an async context manager"
        result = await self._session.list_tools()
        return [tool.name for tool in result.tools]

    async def call_tool(self, tool_name: str, args: dict) -> object:
        assert self._session is not None, "McpClient must be used as an async context manager"
        result = await self._session.call_tool(tool_name, args)
        if result.isError:
            raise RuntimeError(f"MCP tool {tool_name!r} returned an error: {result.content}")
        return result.content


def context7_config(api_key: str | None = None) -> McpServerConfig:
    env = {"CONTEXT7_API_KEY": api_key} if api_key else None
    return McpServerConfig(
        name="context7",
        command="npx",
        args=["-y", "@upstash/context7-mcp"],
        env=env,
    )


def _find_local_chromium() -> str | None:
    """Locate a Playwright-managed Chromium binary installed via
    `npx playwright install chromium` (works without root, unlike the
    `chrome` channel which needs apt/root access on some systems).
    """
    candidates = sorted(Path.home().glob(".cache/ms-playwright/chromium-*/chrome-linux64/chrome"))
    return str(candidates[-1]) if candidates else None


def playwright_config(headless: bool = True) -> McpServerConfig:
    args = ["-y", "@playwright/mcp@latest"]
    if headless:
        args.append("--headless")
    chromium_path = _find_local_chromium()
    if chromium_path:
        args += ["--executable-path", chromium_path]
    return McpServerConfig(name="playwright", command="npx", args=args)
