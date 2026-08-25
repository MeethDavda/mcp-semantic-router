"""
Router pipeline: retrieves the top-k semantically closest tools for the
query, then runs the same function-calling call as the baseline but with
only those k tool schemas in context instead of all ~150-200.
"""

import time

from baseline_pipeline import compute_cost_usd, extract_picked_tool, format_tools_for_openai, MODEL
from build_index import build_client, embed_query, load_index, top_k

DEFAULT_K = 10


def run_router_query(client, query: str, embeddings, tools: list[dict], k: int = DEFAULT_K) -> dict:
    """Runs one query through the router pipeline (top-k retrieval, then LLM pick).

    Returns the same measurements as the baseline, plus the retrieved tool
    names and k, so the benchmark can later tell a "retrieval miss" (correct
    tool wasn't retrieved) apart from "LLM picked wrong despite retrieval".
    """
    query_embedding = embed_query(client, query)
    retrieved_tools = top_k(query_embedding, embeddings, tools, k)
    openai_tools = format_tools_for_openai(retrieved_tools)

    start = time.monotonic()
    response = client.chat.completions.create(
        model=MODEL,
        messages=[{"role": "user", "content": query}],
        tools=openai_tools,
        tool_choice="required",
    )
    latency_ms = (time.monotonic() - start) * 1000

    usage = response.usage
    return {
        "query": query,
        "k": k,
        "retrieved_tools": [t["name"] for t in retrieved_tools],
        "picked_tool": extract_picked_tool(response),
        "latency_ms": latency_ms,
        "prompt_tokens": usage.prompt_tokens,
        "completion_tokens": usage.completion_tokens,
        "cost_usd": compute_cost_usd(usage.prompt_tokens, usage.completion_tokens),
    }


def main():
    client = build_client()
    embeddings, tools = load_index()
    print(f"Loaded index of {len(tools)} tools")

    sample_query = "send a message to a coworker"
    result = run_router_query(client, sample_query, embeddings, tools, k=DEFAULT_K)
    print(f"\nQuery: {sample_query!r}")
    print(f"Retrieved (k={result['k']}): {result['retrieved_tools']}")
    print(f"Picked tool: {result['picked_tool']}")
    print(f"Latency: {result['latency_ms']:.0f}ms")
    print(f"Tokens: {result['prompt_tokens']} in / {result['completion_tokens']} out")
    print(f"Cost: ${result['cost_usd']:.5f}")


if __name__ == "__main__":
    main()
