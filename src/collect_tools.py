"""
Generates the tool set for the benchmark: ~150-200 synthetic MCP-style tool
schemas, spread across diverse categories, produced via batched LLM calls.

Real MCP server integration (pulling live tool schemas from servers like
@modelcontextprotocol/server-filesystem) is a stretch goal, not implemented
here -- every tool in data/tools.json is currently LLM-generated.
"""

import json
import os
import random
from pathlib import Path

from dotenv import load_dotenv
from openai import OpenAI

load_dotenv()

MODEL = "gpt-4o-mini"
TOOLS_PER_CATEGORY = 15
TARGET_TOOL_COUNT = 120  # OpenAI's `tools` param hard-caps at 128 entries
REDUNDANT_VARIANT_COUNT = 20
VARIANT_BATCH_SIZE = 5
RANDOM_SEED = 42
OUTPUT_PATH = Path(__file__).parent.parent / "data" / "tools.json"

# Spread of domains so retrieval has to distinguish between genuinely
# different tool clusters, not near-duplicates.
CATEGORIES = [
    "file system operations (read/write/search files, directories)",
    "web search and browsing",
    "version control (git/GitHub-style repo operations)",
    "database querying and management",
    "calendar and scheduling",
    "email sending and inbox management",
    "project/task management (tickets, boards, issues)",
    "code execution and sandboxing",
    "weather and location data",
    "finance and stock market data",
    "team messaging and chat (Slack-style)",
    "image generation and editing",
    "translation and language tools",
    "maps and geolocation",
    "e-commerce and order management",
    "customer relationship management (CRM)",
    "analytics and reporting dashboards",
    "cloud infrastructure and DevOps monitoring",
    "human resources and payroll",
    "document and PDF processing",
]

SYSTEM_PROMPT = """You generate tool schemas for an MCP (Model Context Protocol) \
server, in the same format MCP servers expose via list_tools. Each tool must be \
realistic, have a distinct clear purpose, and follow this exact JSON shape:

{
  "name": "snake_case_tool_name",
  "description": "One or two sentences describing what the tool does and when to use it.",
  "input_schema": {
    "type": "object",
    "properties": {
      "param_name": {"type": "string", "description": "..."}
    },
    "required": ["param_name"]
  }
}

Return a JSON object: {"tools": [ ...list of tool objects... ]}. Do not repeat \
tool names. Keep descriptions specific enough that a semantic search system \
could distinguish this tool from similar ones in the same category.
"""

VARIANT_SYSTEM_PROMPT = """You generate "sibling" tools for an existing MCP tool \
registry, as if each sibling were exposed by a DIFFERENT vendor's MCP server with \
its own naming conventions -- similar to how GitHub and GitLab both expose \
similarly-scoped but differently-named repo tools. For each seed tool given, \
create ONE sibling that does essentially the same job as the seed -- genuinely \
confusable with it -- but with a different name and slightly different phrasing, \
scope, or parameter naming. Match this exact JSON shape:

{
  "name": "snake_case_tool_name",
  "description": "One or two sentences describing what the tool does and when to use it.",
  "input_schema": {
    "type": "object",
    "properties": {
      "param_name": {"type": "string", "description": "..."}
    },
    "required": ["param_name"]
  }
}

Return a JSON object: {"tools": [ ...one sibling per seed, same order... ]}.
"""


def build_client() -> OpenAI:
    """Reads OPENAI_API_KEY from the environment and returns an OpenAI client."""
    api_key = os.environ.get("OPENAI_API_KEY")
    if not api_key:
        raise RuntimeError("OPENAI_API_KEY not set (copy .env.example to .env and fill it in)")
    return OpenAI(api_key=api_key)


def generate_tools_for_category(client: OpenAI, category: str, count: int) -> list[dict]:
    """Calls the LLM once to generate `count` tool schemas for a given category.

    Returns the parsed list of tool dicts (unvalidated).
    """
    response = client.chat.completions.create(
        model=MODEL,
        response_format={"type": "json_object"},
        messages=[
            {"role": "system", "content": SYSTEM_PROMPT},
            {
                "role": "user",
                "content": f"Generate exactly {count} tools for category: {category}",
            },
        ],
    )
    parsed = json.loads(response.choices[0].message.content)
    return parsed.get("tools", [])


def is_valid_tool(tool: dict) -> bool:
    """Checks a tool dict has the minimum required MCP-style shape."""
    if not isinstance(tool, dict):
        return False
    if not all(key in tool for key in ("name", "description", "input_schema")):
        return False
    schema = tool["input_schema"]
    return (
        isinstance(schema, dict)
        and schema.get("type") == "object"
        and isinstance(schema.get("properties"), dict)
    )


def dedupe_by_name(tools: list[dict]) -> list[dict]:
    """Drops tools with a duplicate `name`, keeping the first occurrence."""
    seen = set()
    deduped = []
    for tool in tools:
        if tool["name"] in seen:
            continue
        seen.add(tool["name"])
        deduped.append(tool)
    return deduped


def collect_all_tools(client: OpenAI) -> list[dict]:
    """Generates tools for every category, validates and dedupes, returns the full list."""
    all_tools = []
    for category in CATEGORIES:
        raw_tools = generate_tools_for_category(client, category, TOOLS_PER_CATEGORY)
        valid_tools = [t for t in raw_tools if is_valid_tool(t)]
        print(f"  {category}: {len(valid_tools)}/{len(raw_tools)} valid")
        all_tools.extend(valid_tools)
    return dedupe_by_name(all_tools)


def select_variant_seeds(tools: list[dict], count: int) -> list[dict]:
    """Picks `count` tools (fixed seed, for reproducibility) to generate
    near-duplicate siblings for.
    """
    rng = random.Random(RANDOM_SEED)
    return rng.sample(tools, min(count, len(tools)))


def generate_variants_for_seeds(client: OpenAI, seeds: list[dict]) -> list[dict]:
    """Calls the LLM once to generate one sibling tool per seed in this batch.

    Returns the parsed list of sibling tool dicts (unvalidated).
    """
    seed_descriptions = "\n".join(f"- {s['name']}: {s['description']}" for s in seeds)
    response = client.chat.completions.create(
        model=MODEL,
        response_format={"type": "json_object"},
        messages=[
            {"role": "system", "content": VARIANT_SYSTEM_PROMPT},
            {"role": "user", "content": f"Seed tools:\n{seed_descriptions}"},
        ],
    )
    parsed = json.loads(response.choices[0].message.content)
    return parsed.get("tools", [])


def generate_redundant_variants(client: OpenAI, tools: list[dict], count: int) -> list[dict]:
    """Generates near-duplicate sibling tools for a sample of `tools`, to give
    retrieval genuine collisions to navigate (real MCP registries aggregated
    from multiple servers have this kind of redundancy; our category-based
    generation above was explicitly prompted to avoid it).
    """
    seeds = select_variant_seeds(tools, count)
    existing_names = {t["name"] for t in tools}

    variants = []
    for i in range(0, len(seeds), VARIANT_BATCH_SIZE):
        batch = seeds[i : i + VARIANT_BATCH_SIZE]
        raw_variants = generate_variants_for_seeds(client, batch)
        for variant in raw_variants:
            if is_valid_tool(variant) and variant["name"] not in existing_names:
                existing_names.add(variant["name"])
                variants.append(variant)
    return variants


def trim_to_target(tools: list[dict], target: int) -> list[dict]:
    """Randomly downsamples to `target` tools (fixed seed, for reproducibility)
    if there are more than that -- keeps the set within the ~150-200 scope
    from CLAUDE.md even when generation produces near-zero duplicates.
    """
    if len(tools) <= target:
        return tools
    rng = random.Random(RANDOM_SEED)
    return rng.sample(tools, target)


def main():
    client = build_client()
    print(f"Generating tools across {len(CATEGORIES)} categories...")
    diverse_tools = collect_all_tools(client)
    print(f"Total unique tools: {len(diverse_tools)}")

    print(f"Generating {REDUNDANT_VARIANT_COUNT} redundant sibling tools...")
    variants = generate_redundant_variants(client, diverse_tools, REDUNDANT_VARIANT_COUNT)
    print(f"Generated {len(variants)} valid siblings")

    # Siblings are guaranteed to survive trimming (not diluted away by random
    # sampling) since they're the whole point of this pass -- only the
    # diverse pool gets trimmed down to make room for them.
    tools = trim_to_target(diverse_tools, TARGET_TOOL_COUNT - len(variants)) + variants
    print(f"Final set: {len(tools)}")

    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    with open(OUTPUT_PATH, "w") as f:
        json.dump(tools, f, indent=2)
    print(f"Wrote {OUTPUT_PATH}")


if __name__ == "__main__":
    main()
