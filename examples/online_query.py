from __future__ import annotations

import json
import os
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from aura.core.config import AuraConfig
from aura.generation.answer_generator import AnswerGenerator
from aura.llm.strategies.openrouter_chat import OpenRouterChatInvoker
from aura.pipelines.online_query_pipeline import OnlineQueryPipeline
from aura.retrieval.ir_resolver import IRResolver
from aura.retrieval.strategies.full_procedure_graph_retriever import FullProcedureGraphRetrievalStrategy
from aura.retrieval.strategies.llm_ir_resolver import LLMIRResolverStrategy
from aura.storage.repositories import ProcedureRepository
from aura.storage.strategies.neo4j_graph_store import Neo4jGraphStore



if __name__ == "__main__":
    config = AuraConfig.from_env()

    graph_store = Neo4jGraphStore(config.graph)
    repository = ProcedureRepository(graph_store)
    invoker = OpenRouterChatInvoker(config.openrouter)

    ir_resolver = IRResolver(
        repository=repository,
        strategy=LLMIRResolverStrategy(
            invoker=invoker,
            model=config.models.ir_resolver_model,
        ),
    )

    retriever = FullProcedureGraphRetrievalStrategy(repository=repository)
    answer_generator = AnswerGenerator(
        invoker=invoker,
        model=config.models.generation_model,
    )

    pipeline = OnlineQueryPipeline(
        ir_resolver=ir_resolver,
        retriever=retriever,
        answer_generator=answer_generator,
        repository=repository,
    )

    query = "Apa langkah selanjutnya setelah membersihkan lubang scanner ORIS? Berikan video apabila ada!"
    result = pipeline.run(
        query,
        generation_model=config.models.generation_model,
        ir_resolver_model=config.models.ir_resolver_model,
        debug=True,
        limit_from_entities=50,
        use_intent_classifier=False
    )

    print("\n" + "=" * 80)
    print("RESULT JSON")
    print("=" * 80)
    print(json.dumps(result, ensure_ascii=False, indent=2))

    graph_store.close()
