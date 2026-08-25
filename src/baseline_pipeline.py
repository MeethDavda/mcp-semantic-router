"""
Naive baseline: every tool schema in data/tools.json is stuffed into the LLM
call's `tools` param, and the model picks one via function calling. This is
what most agents do by default, and what the router is benchmarked against.
"""

import time

from build_index import build_client, load_tools

MODEL = "gpt-4o-mini"

# Approximate gpt-4o-mini pricing (USD per 1M tokens) -- check OpenAI's
# pricing page for current rates before trusting cost numbers precisely.
INPUT_PRICE_PER_1M = 0.15
OUTPUT_PRICE_PER_1M = 0.60


def format_tools_for_openai(tools: list[dict]) -> list[dict]:
    """Converts our tool dicts (name/description/input_schema) into the
    {"type": "function", "function": {...}} shape the OpenAI API expects.
    """
    return [
        {
            "type": "function",
            "function": {
                "name": tool["name"],
                "description": tool["description"],
                "parameters": tool["input_schema"],
            },
        }
        for tool in tools
    ]


def extract_picked_tool(response) -> str | None:
    """Returns the tool name the model called, or None if it called nothing."""
    message = response.choices[0].message
    if not message.tool_calls:
        return None
    return message.tool_calls[0].function.name


def compute_cost_usd(prompt_tokens: int, completion_tokens: int) -> float:
    """Computes call cost from actual token usage, not an estimate."""
    return (
        prompt_tokens * INPUT_PRICE_PER_1M / 1_000_000
        + completion_tokens * OUTPUT_PRICE_PER_1M / 1_000_000
    )


def run_baseline_query(client, query: str, openai_tools: list[dict]) -> dict:
    """Runs one query through the baseline pipeline (all tools in context).

    Returns a dict with the picked tool and the measurements the benchmark needs:
    latency, prompt/completion tokens, and cost.
    """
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
        "picked_tool": extract_picked_tool(response),
        "latency_ms": latency_ms,
        "prompt_tokens": usage.prompt_tokens,
        "completion_tokens": usage.completion_tokens,
        "cost_usd": compute_cost_usd(usage.prompt_tokens, usage.completion_tokens),
    }


def main():
    client = build_client()
    tools = load_tools()
    openai_tools = format_tools_for_openai(tools)
    print(f"Loaded {len(tools)} tools into baseline context")

    sample_query = "send a message to a coworker"
    result = run_baseline_query(client, sample_query, openai_tools)
    print(f"\nQuery: {sample_query!r}")
    print(f"Picked tool: {result['picked_tool']}")
    print(f"Latency: {result['latency_ms']:.0f}ms")
    print(f"Tokens: {result['prompt_tokens']} in / {result['completion_tokens']} out")
    print(f"Cost: ${result['cost_usd']:.5f}")


if __name__ == "__main__":
    main()
