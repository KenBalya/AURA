from __future__ import annotations

from typing import Any, Dict

from aura.kg.compiler import compile_nested_kg_to_flat_dto


class DeterministicNestedToFlatCompiler:
    def compile(self, nested_kg: Dict[str, Any]) -> Dict[str, Any]:
        return compile_nested_kg_to_flat_dto(nested_kg)
