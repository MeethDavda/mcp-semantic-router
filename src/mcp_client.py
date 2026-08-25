"""
Thin wrapper around the official MCP Python SDK: connect to a real MCP
server over stdio, list its tools, call one.

Not used by the current benchmark pipeline -- the tool set is fully
synthetic for now (see collect_tools.py). This exists so real MCP servers
(e.g. @modelcontextprotocol/server-filesystem) can be plugged in later
without rewriting the pipelines, since a real tool's `{name, description,
input_schema}` shape already matches what baseline/router pipelines expect.
"""

import asyncio
from contextlib import asynccontextmanager

from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client


@asynccontextmanager
async def connect(command: str, args: list[str]):
    """Starts an MCP server as a subprocess and yields a connected,
    initialized ClientSession. Example: connect("npx",
    ["-y", "@modelcontextprotocol/server-filesystem", "."]).
    """
    params = StdioServerParameters(command=command, args=args)
    async with stdio_client(params) as (read, write):
        async with ClientSession(read, write) as session:
            await session.initialize()
            yield session


async def list_tools(session: ClientSession) -> list[dict]:
    """Lists tools from a connected session, normalized to the same
    {name, description, input_schema} shape used in data/tools.json.
    """
    result = await session.list_tools()
    return [
        {
            "name": tool.name,
            "description": tool.description or "",
            "input_schema": tool.inputSchema,
        }
        for tool in result.tools
    ]


async def call_tool(session: ClientSession, name: str, arguments: dict) -> str:
    """Calls a tool by name with the given arguments, returns its text result."""
    result = await session.call_tool(name, arguments)
    return "\n".join(block.text for block in result.content if hasattr(block, "text"))


async def _demo():
    """Smoke test: connects to a local filesystem MCP server and lists its tools."""
    async with connect("npx", ["-y", "@modelcontextprotocol/server-filesystem", "."]) as session:
        tools = await list_tools(session)
        print(f"Connected. Found {len(tools)} tools:")
        for tool in tools:
            print(f"  - {tool['name']}: {tool['description']}")


if __name__ == "__main__":
    asyncio.run(_demo())
