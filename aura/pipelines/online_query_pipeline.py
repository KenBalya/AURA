from __future__ import annotations

import json
from typing import Any, Dict, List, Optional

from aura.generation.answer_generator import AnswerGenerator, GENERATION_MODEL
from aura.retrieval.evidence_builder import EvidenceBuilder
from aura.retrieval.ir_resolver import IRResolver
from aura.retrieval.strategies.full_procedure_graph_retriever import FullProcedureGraphRetrievalStrategy
from aura.retrieval.strategies.llm_ir_resolver import IR_RESOLVER_MODEL
from aura.storage.repositories import ProcedureRepository


class OnlineQueryPipeline:
    def __init__(
        self,
        *,
        ir_resolver: Optional[IRResolver] = None,
        retriever: Optional[FullProcedureGraphRetrievalStrategy] = None,
        evidence_builder: Optional[EvidenceBuilder] = None,
        answer_generator: Optional[AnswerGenerator] = None,
        repository: Optional[ProcedureRepository] = None,
    ):
        repository = repository or ProcedureRepository()
        self.ir_resolver = ir_resolver or IRResolver(repository=repository)
        self.retriever = retriever or FullProcedureGraphRetrievalStrategy(repository=repository)
        self.evidence_builder = evidence_builder or EvidenceBuilder()
        self.answer_generator = answer_generator or AnswerGenerator()

    def run(
        self,
        query: str,
        *,
        generation_model: str = GENERATION_MODEL,
        ir_resolver_model: str = IR_RESOLVER_MODEL,
        debug: bool = True,
        limit_from_entities: int = 50,
        visual_perception_context: str = "{}",
        use_intent_classifier: bool = False,
    ) -> Dict[str, Any]:
        if debug:
            print("=" * 80)
            print("STEP 1: RESOLVE IR")

        ir = self.ir_resolver.solve(
            query=query,
            model=ir_resolver_model,
            debug=debug,
            visual_perception_context=visual_perception_context,
        )

        if debug:
            print("=" * 80)
            print("STEP 2: RETRIEVE FULL PROCEDURE CONTEXT")

        context_rows = self.retriever.retrieve(
            ir=ir,
            debug=debug,
            limit_from_entities=limit_from_entities,
        )

        if not context_rows:
            answer = "Saya tidak bisa menemukan evidence yang mendukung jawaban untuk query ini."
            return {
                "query": query,
                "ir": ir,
                "context_rows": [],
                "answer": answer,
            }

        if debug:
            print("=" * 80)
            print("STEP 3: GENERATE ANSWER")

        answer = self.answer_generator.generate(
            user_query=query,
            ir=ir,
            evidence_rows=context_rows,
            model=generation_model,
            use_intent_classifier=use_intent_classifier,
        )

        if debug:
            print("=" * 80)
            print("FINAL ANSWER")
            print(answer)

        return {
            "query": query,
            "ir": ir,
            "context_rows": context_rows,
            "answer": answer,
        }


def answer_query_end_to_end_v2(
    query: str,
    generation_model: str = GENERATION_MODEL,
    ir_resolver_model: str = IR_RESOLVER_MODEL,
    debug: bool = True,
    limit_from_entities: int = 50,
    image_path: str = None,
    query_embedding: List[float] = None,
) -> Dict[str, Any]:
    visual_perception_context = "{}"
    return OnlineQueryPipeline().run(
        query=query,
        generation_model=generation_model,
        ir_resolver_model=ir_resolver_model,
        debug=debug,
        limit_from_entities=limit_from_entities,
        visual_perception_context=visual_perception_context,
    )
