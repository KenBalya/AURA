from __future__ import annotations

import asyncio
import json
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional

import pandas as pd
from tqdm import tqdm


# =============================================================================
# Project path setup
# =============================================================================

PROJECT_ROOT = Path(__file__).resolve().parents[1]
BASELINE_DIR = PROJECT_ROOT / "baseline"

sys.path.insert(0, str(PROJECT_ROOT))
sys.path.insert(0, str(BASELINE_DIR))


from aura.evals.llm_judge import LLMJudge
from baseline.dense_online_query import (
    EMBEDDING_MODEL,
    GENERATION_MODEL,
    TOP_K,
    run_online_query,
)

EMBEDDING_MODEL = "qwen/qwen3-embedding-4b"
GENERATION_MODEL = "qwen/qwen3.5-9b"
TOP_K = 10


# =============================================================================
# Hardcoded benchmark config
# =============================================================================

INPUT_CSV_PATH = PROJECT_ROOT / "datasets" / "inputs" / "input_queries.csv"

JUDGE_MODEL = "google/gemini-2.5-pro"
JUDGE_MAX_RETRIES = 3
JUDGE_TIMEOUT_SECONDS = 120.0

BASELINE_CONCURRENCY = 2
JUDGE_CONCURRENCY = 2

SAVE_CONTEXT = True
SAVE_RETRIEVED_RESULTS = True


def safe_filename(value: str) -> str:
    return (
        value.replace("/", "_")
        .replace(":", "_")
        .replace(" ", "_")
        .replace("\\", "_")
    )


SAFE_GENERATION_MODEL = safe_filename(GENERATION_MODEL)
SAFE_EMBEDDING_MODEL = safe_filename(EMBEDDING_MODEL)

OUTPUT_DIR = PROJECT_ROOT / "datasets" / "baseline_results"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

OUTPUT_CSV_PATH = (
    OUTPUT_DIR
    / f"benchmark_results_dense_gen-{SAFE_GENERATION_MODEL}_embed-{SAFE_EMBEDDING_MODEL}.csv"
)


# =============================================================================
# Validation
# =============================================================================

def validate_input_csv(df: pd.DataFrame) -> None:
    required_columns = {"query", "expected_output"}
    missing = required_columns - set(df.columns)

    if missing:
        raise ValueError(
            f"Input CSV must contain columns {sorted(required_columns)}. "
            f"Missing columns: {sorted(missing)}"
        )


def build_judge() -> LLMJudge:
    return LLMJudge(
        model=JUDGE_MODEL,
        temperature=0.0,
        max_retries=JUDGE_MAX_RETRIES,
        timeout_seconds=JUDGE_TIMEOUT_SECONDS,
    )


# =============================================================================
# Per-row evaluation
# =============================================================================

async def run_baseline_with_semaphore(
    query: str,
    baseline_semaphore: asyncio.Semaphore,
) -> Dict[str, Any]:
    async with baseline_semaphore:
        return await run_online_query(query=query, generation_model=GENERATION_MODEL, top_k=TOP_K, embedding_model=EMBEDDING_MODEL)


async def evaluate_one_row(
    index: int,
    row: pd.Series,
    judge: LLMJudge,
    baseline_semaphore: asyncio.Semaphore,
    judge_semaphore: asyncio.Semaphore,
) -> Dict[str, Any]:
    query = str(row["query"])
    expected_output = str(row["expected_output"])

    started_at = time.perf_counter()

    generated_response = ""
    baseline_result: Optional[Dict[str, Any]] = None
    baseline_error: Optional[str] = None
    judge_error: Optional[str] = None

    judge_dict: Dict[str, Any] = {
        "alignment": None,
        "completeness": None,
        "faithfulness": None,
        "usefulness": None,
        "final_score": None,
        "label": "Fail",
        "reason": "",
    }

    try:
        baseline_result = await run_baseline_with_semaphore(
            query=query,
            baseline_semaphore=baseline_semaphore,
        )

        generated_response = str(baseline_result.get("answer", ""))

    except Exception as e:
        baseline_error = f"{type(e).__name__}: {e}"
        generated_response = ""

    if baseline_error is None:
        try:
            async with judge_semaphore:
                judge_result = await judge.evaluate(
                    user_query=query,
                    expected_response=expected_output,
                    generated_response=generated_response,
                )
                judge_dict = judge_result.to_dict()

        except Exception as e:
            judge_error = f"{type(e).__name__}: {e}"
            judge_dict["reason"] = f"Judge failed: {judge_error}"

    elapsed_seconds = time.perf_counter() - started_at

    retrieved_results_json = None
    context_str = None

    if baseline_result is not None:
        if SAVE_RETRIEVED_RESULTS:
            retrieved_results_json = json.dumps(
                baseline_result.get("retrieved_results", []),
                ensure_ascii=False,
                default=str,
            )

        if SAVE_CONTEXT:
            context_str = baseline_result.get("context_str")

    return {
        "row_id": index,
        "query": query,
        "expected_output": expected_output,
        "generated_response": generated_response,

        "baseline_type": "dense_retrieval_faiss",
        "embedding_model": EMBEDDING_MODEL,
        "generation_model": GENERATION_MODEL,
        "judge_model": JUDGE_MODEL,
        "top_k": TOP_K,

        "alignment": judge_dict["alignment"],
        "completeness": judge_dict["completeness"],
        "faithfulness": judge_dict["faithfulness"],
        "usefulness": judge_dict["usefulness"],
        "final_score": judge_dict["final_score"],
        "label": judge_dict["label"],
        "reason": judge_dict["reason"],

        "baseline_error": baseline_error,
        "judge_error": judge_error,
        "elapsed_seconds": round(elapsed_seconds, 3),

        "retrieved_results_json": retrieved_results_json,
        "context_str": context_str,
    }


# =============================================================================
# Benchmark runner
# =============================================================================

async def run_benchmark() -> pd.DataFrame:
    print("=" * 100)
    print("Dense Retrieval Baseline RAG Judge Benchmark")
    print("=" * 100)
    print(f"Project root       : {PROJECT_ROOT}")
    print(f"Baseline dir       : {BASELINE_DIR}")
    print(f"Input CSV          : {INPUT_CSV_PATH}")
    print(f"Output CSV         : {OUTPUT_CSV_PATH}")
    print(f"Embedding model    : {EMBEDDING_MODEL}")
    print(f"Generation model   : {GENERATION_MODEL}")
    print(f"Judge model        : {JUDGE_MODEL}")
    print(f"Top-K              : {TOP_K}")
    print(f"Baseline concur.   : {BASELINE_CONCURRENCY}")
    print(f"Judge concur.      : {JUDGE_CONCURRENCY}")
    print("=" * 100)

    df = pd.read_csv(INPUT_CSV_PATH)
    validate_input_csv(df)

    print(f"Loaded {len(df)} benchmark rows.")

    judge = build_judge()

    baseline_semaphore = asyncio.Semaphore(BASELINE_CONCURRENCY)
    judge_semaphore = asyncio.Semaphore(JUDGE_CONCURRENCY)

    tasks = [
        evaluate_one_row(
            index=i,
            row=row,
            judge=judge,
            baseline_semaphore=baseline_semaphore,
            judge_semaphore=judge_semaphore,
        )
        for i, row in df.iterrows()
    ]

    results: List[Dict[str, Any]] = []

    for coro in tqdm(
        asyncio.as_completed(tasks),
        total=len(tasks),
        desc="Running dense baseline benchmark",
    ):
        result = await coro
        results.append(result)

        partial_df = pd.DataFrame(results).sort_values("row_id")
        partial_df.to_csv(OUTPUT_CSV_PATH, index=False)

    result_df = pd.DataFrame(results).sort_values("row_id")
    result_df.to_csv(OUTPUT_CSV_PATH, index=False)

    return result_df


def print_summary(result_df: pd.DataFrame) -> None:
    print("\n" + "=" * 100)
    print("Benchmark completed")
    print("=" * 100)
    print(f"Saved result to: {OUTPUT_CSV_PATH}")

    numeric_scores = pd.to_numeric(result_df["final_score"], errors="coerce")

    print(f"\nAverage final_score: {numeric_scores.mean():.4f}")
    print(f"Median final_score : {numeric_scores.median():.4f}")
    print(f"Min final_score    : {numeric_scores.min():.4f}")
    print(f"Max final_score    : {numeric_scores.max():.4f}")

    print("\nLabel distribution:")
    print(result_df["label"].value_counts(dropna=False).to_string())

    baseline_errors = result_df["baseline_error"].notna().sum()
    judge_errors = result_df["judge_error"].notna().sum()

    print(f"\nBaseline errors: {baseline_errors}")
    print(f"Judge errors   : {judge_errors}")

    print("\nGeneration model used:")
    print(result_df["generation_model"].value_counts(dropna=False).to_string())

    print("\nEmbedding model used:")
    print(result_df["embedding_model"].value_counts(dropna=False).to_string())

    print("=" * 100)


def main() -> None:
    result_df = asyncio.run(run_benchmark())
    print_summary(result_df)


if __name__ == "__main__":
    main()