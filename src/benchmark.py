"""
Runs both pipelines over data/test_queries.json, computes accuracy/tokens/
latency/cost, and writes results/metrics.csv (+ results/accuracy_vs_k_chart.png
for the accuracy-vs-k stretch goal).

Router failures are split into two causes so the tradeoff can be explained
honestly: "retrieval_miss" (the correct tool wasn't even in the top-k) vs.
"llm_wrong_despite_retrieval" (it was retrieved, but the model still picked
something else).
"""

import csv
import json
from pathlib import Path

import matplotlib.pyplot as plt

from baseline_pipeline import format_tools_for_openai, run_baseline_query
from build_index import build_client, load_index, load_tools
from router_pipeline import run_router_query

DATA_DIR = Path(__file__).parent.parent / "data"
RESULTS_DIR = Path(__file__).parent.parent / "results"
QUERIES_PATH = DATA_DIR / "test_queries.json"
METRICS_PATH = RESULTS_DIR / "metrics.csv"
CHART_PATH = RESULTS_DIR / "accuracy_vs_k_chart.png"

K_VALUES = [3, 5, 10, 15, 20]


def load_test_queries() -> list[dict]:
    """Loads labeled queries: [{"query": ..., "ground_truth_tools": [...]}, ...]."""
    with open(QUERIES_PATH) as f:
        return json.load(f)


def is_correct(picked_tool: str | None, ground_truth_tools: list[str]) -> bool:
    """A pick is correct if it matches any one of the accepted ground-truth tools."""
    return picked_tool in ground_truth_tools


def classify_router_result(result: dict, ground_truth_tools: list[str]) -> str:
    """Labels a router result as "correct", "retrieval_miss", or
    "llm_wrong_despite_retrieval" for the error-split analysis.
    """
    if is_correct(result["picked_tool"], ground_truth_tools):
        return "correct"
    retrieved_correct = any(t in result["retrieved_tools"] for t in ground_truth_tools)
    return "llm_wrong_despite_retrieval" if retrieved_correct else "retrieval_miss"


def run_baseline_over_queries(client, tools: list[dict], queries: list[dict]) -> list[dict]:
    """Runs every test query through the baseline pipeline, tagging each
    result with whether it was correct.
    """
    openai_tools = format_tools_for_openai(tools)
    results = []
    for item in queries:
        result = run_baseline_query(client, item["query"], openai_tools)
        result["correct"] = is_correct(result["picked_tool"], item["ground_truth_tools"])
        results.append(result)
    return results


def run_router_over_queries(
    client, embeddings, tools: list[dict], queries: list[dict], k: int
) -> list[dict]:
    """Runs every test query through the router pipeline at a given k,
    tagging each result with correctness and failure classification.
    """
    results = []
    for item in queries:
        result = run_router_query(client, item["query"], embeddings, tools, k)
        result["correct"] = is_correct(result["picked_tool"], item["ground_truth_tools"])
        result["outcome"] = classify_router_result(result, item["ground_truth_tools"])
        results.append(result)
    return results


def summarize(results: list[dict], pipeline: str, k: int | None) -> dict:
    """Aggregates a list of per-query results into one metrics row."""
    n = len(results)
    row = {
        "pipeline": pipeline,
        "k": k if k is not None else "",
        "accuracy": sum(r["correct"] for r in results) / n,
        "avg_prompt_tokens": sum(r["prompt_tokens"] for r in results) / n,
        "avg_completion_tokens": sum(r["completion_tokens"] for r in results) / n,
        "avg_latency_ms": sum(r["latency_ms"] for r in results) / n,
        "avg_cost_usd": sum(r["cost_usd"] for r in results) / n,
        "retrieval_miss_rate": "",
        "llm_wrong_despite_retrieval_rate": "",
    }
    if pipeline == "router":
        row["retrieval_miss_rate"] = sum(r["outcome"] == "retrieval_miss" for r in results) / n
        row["llm_wrong_despite_retrieval_rate"] = (
            sum(r["outcome"] == "llm_wrong_despite_retrieval" for r in results) / n
        )
    return row


def write_metrics_csv(rows: list[dict]):
    """Writes one row per pipeline/k combination to results/metrics.csv."""
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    with open(METRICS_PATH, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)
    print(f"Wrote {METRICS_PATH}")


def plot_accuracy_vs_k(router_rows: list[dict], baseline_accuracy: float):
    """Saves a line chart of router accuracy across k, with the baseline
    accuracy drawn as a flat reference line for comparison.
    """
    ks = [row["k"] for row in router_rows]
    accuracies = [row["accuracy"] for row in router_rows]

    plt.figure(figsize=(7, 5))
    plt.plot(ks, accuracies, marker="o", label="Router")
    plt.axhline(baseline_accuracy, color="gray", linestyle="--", label="Baseline (all tools)")
    plt.xlabel("k (tools retrieved)")
    plt.ylabel("Accuracy")
    plt.title("Router accuracy vs. k")
    plt.ylim(0, 1)
    plt.legend()
    plt.tight_layout()
    plt.savefig(CHART_PATH)
    print(f"Wrote {CHART_PATH}")


def main():
    client = build_client()
    tools = load_tools()
    embeddings, _ = load_index()
    queries = load_test_queries()
    print(f"Running benchmark: {len(queries)} queries, {len(tools)} tools, k={K_VALUES}")

    print("Running baseline...")
    baseline_results = run_baseline_over_queries(client, tools, queries)
    baseline_row = summarize(baseline_results, "baseline", None)
    print(f"  baseline: accuracy={baseline_row['accuracy']:.2f}")

    router_rows = []
    for k in K_VALUES:
        print(f"Running router (k={k})...")
        router_results = run_router_over_queries(client, embeddings, tools, queries, k)
        router_rows.append(summarize(router_results, "router", k))
        print(f"  k={k}: accuracy={router_rows[-1]['accuracy']:.2f}")

    write_metrics_csv([baseline_row] + router_rows)
    plot_accuracy_vs_k(router_rows, baseline_row["accuracy"])


if __name__ == "__main__":
    main()
