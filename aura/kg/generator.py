from __future__ import annotations

from typing import Any, Dict, Optional

from aura.kg.strategies.llm_nested_kg_generator import (
    DEFAULT_MODEL,
    LLMNestedKGGenerationStrategy,
    build_system_prompt,
    build_user_prompt,
    call_kg_generation_llm,
)


class KGGenerator:
    def __init__(self, *, strategy: Optional[LLMNestedKGGenerationStrategy] = None):
        self.strategy = strategy or LLMNestedKGGenerationStrategy()

    def generate(
        self,
        video_metadata: Dict[str, Any],
        *,
        domain_hints: Optional[Dict[str, Any]] = None,
        model: Optional[str] = None,
        reasoning_enabled: Optional[bool] = None,
        temperature: Optional[float] = None,
        max_tokens: Optional[int] = None,
        kg_additional_details: Optional[str] = None,
    ) -> Dict[str, Any]:
        return self.strategy.generate(
            video_metadata,
            domain_hints=domain_hints,
            model=model,
            reasoning_enabled=reasoning_enabled,
            temperature=temperature,
            max_tokens=max_tokens,
            additional_details=kg_additional_details
        )
