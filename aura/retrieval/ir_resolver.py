from __future__ import annotations

import json
from typing import Any, Dict, Optional

from aura.retrieval.ir_validator import IRValidator, parse_and_validate_ir_v2
from aura.retrieval.strategies.llm_ir_resolver import LLMIRResolverStrategy, IR_RESOLVER_MODEL
from aura.storage.repositories import ProcedureRepository


class IRResolver:
    def __init__(
        self,
        *,
        repository: Optional[ProcedureRepository] = None,
        strategy: Optional[LLMIRResolverStrategy] = None,
        validator: Optional[IRValidator] = None,
    ):
        self.repository = repository or ProcedureRepository()
        self.strategy = strategy or LLMIRResolverStrategy()
        self.validator = validator or IRValidator()

    @property
    def system_prompt(self) -> str:
        return self.strategy.system_prompt

    @system_prompt.setter
    def system_prompt(self, value: str) -> None:
        self.strategy.system_prompt = value

    @property
    def user_prompt(self) -> str:
        return self.strategy.user_prompt_template

    @user_prompt.setter
    def user_prompt(self, value: str) -> None:
        self.strategy.user_prompt_template = value

    def solve(
        self,
        query: str,
        *,
        model: str = IR_RESOLVER_MODEL,
        debug: bool = True,
        visual_perception_context: str = "{}",
    ) -> Dict[str, Any]:
        procedures = self.repository.load_procedures()
        entities = self.repository.load_entities()

        if debug:
            print(f"Loaded procedures: {len(procedures)}")
            print(f"Loaded entities: {len(entities)}")

        raw_ir = self.strategy.resolve(
            query=query,
            procedures=procedures,
            entities=entities,
            model=model,
            visual_perception_context=visual_perception_context,
        )
        ir = self.validator.validate(raw_ir, procedures=procedures, entities=entities)

        if debug:
            print("Resolved IR:")
            print(json.dumps(ir, ensure_ascii=False, indent=2))

        return ir


def resolve_query_to_ir_v2(
    query: str,
    model: str = IR_RESOLVER_MODEL,
    debug: bool = True,
    visual_perception_context: str = "{}",
) -> Dict[str, Any]:
    return IRResolver().solve(
        query=query,
        model=model,
        debug=debug,
        visual_perception_context=visual_perception_context,
    )
