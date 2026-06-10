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
sys.path.insert(0, str(PROJECT_ROOT))


from aura.core.config import AuraConfig, GraphConfig
from aura.evals.llm_judge import LLMJudge
from aura.generation.answer_generator import AnswerGenerator
from aura.llm.strategies.openrouter_chat import OpenRouterChatInvoker
from aura.pipelines.online_query_pipeline import OnlineQueryPipeline
from aura.retrieval.ir_resolver import IRResolver
from aura.retrieval.strategies.full_procedure_graph_retriever import (
    FullProcedureGraphRetrievalStrategy,
)
from aura.retrieval.strategies.llm_ir_resolver import LLMIRResolverStrategy
from aura.storage.repositories import ProcedureRepository
from aura.storage.strategies.neo4j_graph_store import Neo4jGraphStore


# =============================================================================
# Hardcoded benchmark config
# =============================================================================

INPUT_CSV_PATH = PROJECT_ROOT / "datasets" / "inputs" / "input_queries.csv"
USE_INTENT_CLASSIFIER = True

NEO4J_URI = "neo4j://127.0.0.1:7687"
NEO4J_USERNAME = "neo4j"
NEO4J_PASSWORD = "PASSWORD_LU"
NEO4J_DATABASE = "videodemo"

JUDGE_MODEL = "google/gemini-2.5-pro"

# INI MODEL GENERATION YANG MAU LU TEST
GENERATION_MODEL = "meta-llama/llama-4-maverick"

# Optional: kalau lu mau IR resolver juga hardcoded, set di sini.
# Kalau mau tetap dari .env/config, biarin None.
IR_RESOLVER_MODEL: Optional[str] = None
# IR_RESOLVER_MODEL = "openai/gpt-4o-mini"

JUDGE_MAX_RETRIES = 3
JUDGE_TIMEOUT_SECONDS = 120.0

DEBUG = False
LIMIT_FROM_ENTITIES = 50

# Pipeline objects + Neo4j kadang gak fully thread-safe.
# Kalau error aneh/concurrent chaos, turunin ke 1.
PIPELINE_CONCURRENCY = 2
JUDGE_CONCURRENCY = 2

SAVE_RAW_PIPELINE_RESULT = True


def safe_filename(value: str) -> str:
    return (
        value.replace("/", "_")
        .replace(":", "_")
        .replace(" ", "_")
        .replace("\\", "_")
    )


SAFE_GENERATION_MODEL = safe_filename(GENERATION_MODEL)

OUTPUT_DIR = PROJECT_ROOT / "datasets" / "ns_generation_benchmarks"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

OUTPUT_CSV_PATH = OUTPUT_DIR / f"benchmark_results_{SAFE_GENERATION_MODEL}.csv"


# =============================================================================
# Pipeline bootstrap
# =============================================================================

def build_pipeline() -> Dict[str, Any]:
    config = AuraConfig.from_env()

    effective_ir_resolver_model = (
        IR_RESOLVER_MODEL
        if IR_RESOLVER_MODEL is not None
        else config.models.ir_resolver_model
    )

    graph_config = GraphConfig(
        uri=NEO4J_URI,
        username=NEO4J_USERNAME,
        password=NEO4J_PASSWORD,
        database=NEO4J_DATABASE,
    )

    graph_store = Neo4jGraphStore(graph_config)
    repository = ProcedureRepository(graph_store)
    invoker = OpenRouterChatInvoker(config.openrouter)

    ir_resolver = IRResolver(
        repository=repository,
        strategy=LLMIRResolverStrategy(
            invoker=invoker,
            model=effective_ir_resolver_model,
        ),
    )

    retriever = FullProcedureGraphRetrievalStrategy(repository=repository)

    # IMPORTANT:
    # Generation model dipass ke AnswerGenerator pakai GENERATION_MODEL.
    answer_generator = AnswerGenerator(
        invoker=invoker,
        model=GENERATION_MODEL,
    )

    pipeline = OnlineQueryPipeline(
        ir_resolver=ir_resolver,
        retriever=retriever,
        answer_generator=answer_generator,
        repository=repository,
    )

    return {
        "config": config,
        "pipeline": pipeline,
        "graph_store": graph_store,
        "repository": repository,
        "generation_model": GENERATION_MODEL,
        "ir_resolver_model": effective_ir_resolver_model,
    }


def run_aura_query_sync(
    app: Dict[str, Any],
    query: str,
) -> Dict[str, Any]:
    pipeline = app["pipeline"]

    generation_model = app["generation_model"]
    ir_resolver_model = app["ir_resolver_model"]

    # IMPORTANT:
    # Jangan pakai config.models.generation_model di sini.
    # Ini titik yang sebelumnya bikin dia fallback ke default AURA config.
    return pipeline.run(
        query,
        generation_model=generation_model,
        ir_resolver_model=ir_resolver_model,
        debug=DEBUG,
        limit_from_entities=LIMIT_FROM_ENTITIES,
        use_intent_classifier=USE_INTENT_CLASSIFIER,
    )


async def run_aura_query_async(
    app: Dict[str, Any],
    query: str,
    pipeline_semaphore: asyncio.Semaphore,
) -> Dict[str, Any]:
    async with pipeline_semaphore:
        return await asyncio.to_thread(
            run_aura_query_sync,
            app,
            query,
        )


# =============================================================================
# Benchmark logic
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


async def evaluate_one_row(
    index: int,
    row: pd.Series,
    app: Dict[str, Any],
    judge: LLMJudge,
    pipeline_semaphore: asyncio.Semaphore,
    judge_semaphore: asyncio.Semaphore,
) -> Dict[str, Any]:
    query = str(row["query"])
    expected_output = str(row["expected_output"])

    started_at = time.perf_counter()

    generated_response = ""
    raw_pipeline_result: Optional[Dict[str, Any]] = None
    pipeline_error: Optional[str] = None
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
        raw_pipeline_result = await run_aura_query_async(
            app=app,
            query=query,
            pipeline_semaphore=pipeline_semaphore,
        )

        generated_response = str(raw_pipeline_result.get("answer", ""))

    except Exception as e:
        pipeline_error = f"{type(e).__name__}: {e}"
        generated_response = ""

    if pipeline_error is None:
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

    raw_pipeline_result_json = None
    if SAVE_RAW_PIPELINE_RESULT and raw_pipeline_result is not None:
        raw_pipeline_result_json = json.dumps(
            raw_pipeline_result,
            ensure_ascii=False,
            default=str,
        )

    return {
        "row_id": index,
        "query": query,
        "expected_output": expected_output,
        "generated_response": generated_response,

        # Metadata biar lu bisa audit result CSV-nya.
        "generation_model": app["generation_model"],
        "ir_resolver_model": app["ir_resolver_model"],
        "judge_model": JUDGE_MODEL,

        "alignment": judge_dict["alignment"],
        "completeness": judge_dict["completeness"],
        "faithfulness": judge_dict["faithfulness"],
        "usefulness": judge_dict["usefulness"],
        "final_score": judge_dict["final_score"],
        "label": judge_dict["label"],
        "reason": judge_dict["reason"],
        "pipeline_error": pipeline_error,
        "judge_error": judge_error,
        "elapsed_seconds": round(elapsed_seconds, 3),
        "raw_pipeline_result_json": raw_pipeline_result_json,
    }


async def run_benchmark() -> pd.DataFrame:
    print("=" * 80)
    print("AURA RAG Judge Benchmark")
    print("=" * 80)
    print(f"Input CSV          : {INPUT_CSV_PATH}")
    print(f"Output CSV         : {OUTPUT_CSV_PATH}")
    print(f"Neo4j database     : {NEO4J_DATABASE}")
    print(f"Generation model   : {GENERATION_MODEL}")
    print(f"Judge model        : {JUDGE_MODEL}")
    print(f"Pipeline concur.   : {PIPELINE_CONCURRENCY}")
    print(f"Judge concur.      : {JUDGE_CONCURRENCY}")
    print("=" * 80)

    df = pd.read_csv(INPUT_CSV_PATH)
    validate_input_csv(df)

    print(f"Loaded {len(df)} benchmark rows.")

    app = build_pipeline()

    print("=" * 80)
    print("Effective runtime models")
    print("=" * 80)
    print(f"Effective generation model : {app['generation_model']}")
    print(f"Effective IR resolver model: {app['ir_resolver_model']}")
    print(f"Effective judge model      : {JUDGE_MODEL}")
    print("=" * 80)

    judge = build_judge()

    pipeline_semaphore = asyncio.Semaphore(PIPELINE_CONCURRENCY)
    judge_semaphore = asyncio.Semaphore(JUDGE_CONCURRENCY)

    tasks = [
        evaluate_one_row(
            index=i,
            row=row,
            app=app,
            judge=judge,
            pipeline_semaphore=pipeline_semaphore,
            judge_semaphore=judge_semaphore,
        )
        for i, row in df.iterrows()
    ]

    results: List[Dict[str, Any]] = []

    for coro in tqdm(
        asyncio.as_completed(tasks),
        total=len(tasks),
        desc="Running benchmark",
    ):
        result = await coro
        results.append(result)

        partial_df = pd.DataFrame(results).sort_values("row_id")
        partial_df.to_csv(OUTPUT_CSV_PATH, index=False)

    result_df = pd.DataFrame(results).sort_values("row_id")
    result_df.to_csv(OUTPUT_CSV_PATH, index=False)

    return result_df


def print_summary(result_df: pd.DataFrame) -> None:
    print("\n" + "=" * 80)
    print("Benchmark completed")
    print("=" * 80)
    print(f"Saved result to: {OUTPUT_CSV_PATH}")

    if "final_score" in result_df.columns:
        numeric_scores = pd.to_numeric(result_df["final_score"], errors="coerce")

        print(f"\nAverage final_score: {numeric_scores.mean():.4f}")
        print(f"Median final_score : {numeric_scores.median():.4f}")
        print(f"Min final_score    : {numeric_scores.min():.4f}")
        print(f"Max final_score    : {numeric_scores.max():.4f}")

    if "label" in result_df.columns:
        print("\nLabel distribution:")
        print(result_df["label"].value_counts(dropna=False).to_string())

    pipeline_errors = result_df["pipeline_error"].notna().sum()
    judge_errors = result_df["judge_error"].notna().sum()

    print(f"\nPipeline errors: {pipeline_errors}")
    print(f"Judge errors   : {judge_errors}")

    if "generation_model" in result_df.columns:
        print("\nGeneration model used:")
        print(result_df["generation_model"].value_counts(dropna=False).to_string())

    print("=" * 80)


def main() -> None:
    result_df = asyncio.run(run_benchmark())
    print_summary(result_df)


if __name__ == "__main__":
    main()