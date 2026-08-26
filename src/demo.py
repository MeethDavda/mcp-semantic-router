"""
Simple CLI demo: takes a natural-language query, retrieves the top-k
relevant tools, lets the LLM pick one (with arguments), and "executes" it.

Every tool in this project is currently synthetic (see collect_tools.py) --
there's no live MCP server behind any of them yet, so execution is always
mocked here and clearly labeled as such. mcp_client.py exists so a real
tool call can be swapped in later without changing this flow.

Usage: python demo.py "send a message to a coworker"
"""

import json
import sys

from baseline_pipeline import format_tools_for_openai, MODEL
from build_index import build_client, embed_query, load_index, top_k
from router_pipeline import DEFAULT_K


def retrieve_and_pick(client, query: str, embeddings, tools: list[dict], k: int):
    """Retrieves top-k tools for the query, then asks the LLM to pick one
    and fill in its arguments. Returns (retrieved_tools, picked_name, picked_args).
    """
    query_embedding = embed_query(client, query)
    retrieved_tools = top_k(query_embedding, embeddings, tools, k)
    openai_tools = format_tools_for_openai(retrieved_tools)

    response = client.chat.completions.create(
        model=MODEL,
        messages=[{"role": "user", "content": query}],
        tools=openai_tools,
        tool_choice="required",
    )
    tool_call = response.choices[0].message.tool_calls[0]
    picked_args = json.loads(tool_call.function.arguments)
    return retrieved_tools, tool_call.function.name, picked_args


def mock_execute(tool_name: str, arguments: dict) -> str:
    """Fabricates a plausible result for a tool call, since no real MCP
    server is connected for any tool yet. Clearly labeled as a mock.
    """
    return f"[MOCK RESULT] '{tool_name}' called with {arguments} -> simulated success."


def main():
    query = " ".join(sys.argv[1:]) or input("Query: ")

    client = build_client()
    embeddings, tools = load_index()

    retrieved_tools, picked_name, picked_args = retrieve_and_pick(
        client, query, embeddings, tools, DEFAULT_K
    )

    print(f"\nQuery: {query}")
    print(f"\nRetrieved top-{DEFAULT_K} tools:")
    for tool in retrieved_tools:
        print(f"  - {tool['name']}")

    print(f"\nPicked tool: {picked_name}")
    print(f"Arguments: {picked_args}")
    print(f"\nResult: {mock_execute(picked_name, picked_args)}")


if __name__ == "__main__":
    main()
