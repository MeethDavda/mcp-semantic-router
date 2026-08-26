# MCP Semantic Tool Router

A client-side optimization layer for AI agents that have access to a lot of tools.

## The problem

MCP (Model Context Protocol) lets an AI agent connect to many tool servers at once —
file systems, databases, calendars, ticketing systems, and so on. A real setup can
easily expose 100-200+ tools. The naive way to use them is to dump every tool's
schema into the LLM's context on every single call, so it can pick the right one.

That's expensive: more tokens, higher latency, higher cost — and it can actually
hurt the LLM's ability to pick correctly, since it now has to sift through a pile of
mostly-irrelevant options for every query.

## The idea

Instead of loading every tool, embed each tool's description ahead of time. When a
query comes in, embed the query too, retrieve only the top-k most semantically
relevant tools, and hand just those to the LLM. This project builds that router and
benchmarks it head-to-head against the naive "load everything" baseline, so the
tradeoff is measured, not assumed.

## Tech stack

- **`gpt-4o-mini`** (OpenAI) — picks a tool via native function calling, for both pipelines
- **`text-embedding-3-small`** (OpenAI) — embeds tool descriptions and queries
- **numpy** — plain cosine-similarity search over the embeddings (no vector DB — at
  ~120 tools, brute-force search is a single fast matrix multiply, so a vector index
  would just be extra complexity for no benefit)
- **matplotlib** — the accuracy-vs-k chart
- Plain Python scripts, no agent framework

## How it works

| File | What it does |
|---|---|
| `src/collect_tools.py` | Generates ~120 synthetic MCP-style tool schemas via batched LLM calls across 20 categories, plus 20 deliberately redundant "sibling" tools (e.g. `import_calendar` / `calendar_event_importer`) — mimicking how real MCP setups often have multiple servers exposing near-identical capabilities. |
| `src/build_index.py` | Embeds every tool's name + description, caches the vectors to disk, and does the cosine-similarity top-k retrieval. |
| `src/baseline_pipeline.py` | The naive path: every tool schema goes into the LLM call, it picks one via function calling. |
| `src/router_pipeline.py` | The router path: retrieves the top-k most relevant tools first, then does the same LLM pick with far fewer candidates. |
| `src/benchmark.py` | Runs both pipelines over 50 hand-labeled test queries, measuring accuracy, tokens, latency, and cost — and splits router errors into "retrieval miss" (right tool wasn't retrieved) vs. "LLM picked wrong despite retrieval" (it was there, the model still chose wrong), so the tradeoff is explainable, not just a number. |
| `src/mcp_client.py` | A thin wrapper around the real MCP SDK for connecting to a live MCP server. Not wired into the pipelines yet — the tool set here is fully synthetic — but ready to plug in real tools later. |
| `src/demo.py` | A small CLI: give it a query, it shows the retrieved tools, the LLM's pick, and a (currently mocked, since there's no live server) result. |

## Results

50 test queries, 120 tools (including 20 intentionally redundant/near-duplicate ones):

| Pipeline | Tools in context | Accuracy | Avg tokens/query | Avg latency | Avg cost/query |
|---|---|---|---|---|---|
| Baseline (all tools) | 120 | 96% | 6,417 | 1,254ms | $0.00098 |
| Router, k=3 | 3 | 100% | 196 | 883ms | $0.00005 |
| Router, k=5 | 5 | 96% | 304 | 1,031ms | $0.00006 |
| Router, k=10 | 10 | 98% | 577 | 901ms | $0.00010 |
| Router, k=15 | 15 | 100% | 850 | 841ms | $0.00014 |
| Router, k=20 | 20 | 98% | 1,124 | 899ms | $0.00019 |

The router uses **6-33x fewer tokens**, costs **5-21x less**, and is **~20-35% faster**
than the baseline — while matching or slightly beating it on accuracy.

![Accuracy vs k](results/accuracy_vs_k_chart.png)

## Honest findings

The efficiency numbers above are the real, structural result — they come directly
from tokens the API actually billed. The accuracy story is more interesting than
"router loses a little accuracy for a lot of savings," which is what you'd typically
expect and is the more common outcome in this kind of setup:

- **Retrieval never missed** — the correct tool was in the router's candidate list
  100% of the time, even at k=3 out of 120 tools. That's largely because the
  deliberately-redundant "sibling" tools cluster very close together in embedding
  space (cosine similarity 0.7-0.85 between siblings), so if one is relevant, its
  near-duplicate almost always gets retrieved right alongside it.
- All of the router's (small amount of) error came from the LLM confusing two
  near-identical tools once both were retrieved — not from retrieval failing to
  surface the right one.
- Worth noting for anyone digging deeper: the API calls don't pin `temperature`
  (defaults to 1.0), and with only 50 queries a few points of accuracy swing between
  runs is plausibly sampling noise rather than a systematic effect. The token/cost/
  latency numbers aren't affected by this, since those are deterministic given the
  tool counts involved.

## Running it

```bash
cd mcp-semantic-router
python3 -m venv venv && source venv/bin/activate
pip install -r requirements.txt
cp .env.example .env   # add your OPENAI_API_KEY

python src/collect_tools.py   # generates data/tools.json
python src/build_index.py     # embeds tools, builds the index
python src/benchmark.py       # runs the benchmark, writes results/
python src/demo.py "send a message to a coworker"
```

## Scope

This is a portfolio project, not production software: no auth hardening, no
fine-tuning, no agent framework, no real MCP servers wired in yet (the tool set is
fully synthetic, generated via LLM). One embedding model, one tool-picking model, a
plain numpy vector search — kept intentionally simple so every part of it is easy to
explain.