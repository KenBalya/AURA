from __future__ import annotations

import json
from typing import Any, Dict, List, Set

VALID_INTENTS = {
    "HOW_TO",
    "TOOLS_MATERIALS",
    "NEXT_STEP",
    "PRECONDITION",
    "SHOW_EVIDENCE",
    "PARAMETER_CHECK",
    "FACT",
}
VALID_TARGET_TYPES = {"procedure", "entity"}
VALID_PROCEDURE_SCOPES = {"FULL", "LOCAL", "UNKNOWN"}
VALID_TIME_RELATIONS = {"NONE", "AFTER", "BEFORE", "AT"}
VALID_ANSWER_STYLES = {"NUMBERED_STEPS", "TOOL_LIST", "FACTUAL", "EVIDENCE_LIST"}
VALID_CONFIDENCE = {"HIGH", "MEDIUM", "LOW"}

def validate_ir_v2(
    ir: Dict[str, Any],
    procedures: List[Dict[str, Any]],
    entities: List[Dict[str, Any]],
) -> Dict[str, Any]:
    if not isinstance(ir, dict):
        raise ValueError("IR must be a JSON object")

    expected_keys = {"intent", "targets", "procedure_scope", "anchor", "constraints", "answer_style", "confidence"}
    if set(ir.keys()) != expected_keys:
        raise ValueError(f"IR keys must be exactly {expected_keys}, got {set(ir.keys())}")

    intent = ir.get("intent")
    if intent not in VALID_INTENTS:
        raise ValueError(f"Invalid intent: {intent}")

    procedure_scope = ir.get("procedure_scope")
    if procedure_scope not in VALID_PROCEDURE_SCOPES:
        raise ValueError(f"Invalid procedure_scope: {procedure_scope}")

    answer_style = ir.get("answer_style")
    if answer_style not in VALID_ANSWER_STYLES:
        raise ValueError(f"Invalid answer_style: {answer_style}")

    confidence = ir.get("confidence")
    if confidence not in VALID_CONFIDENCE:
        raise ValueError(f"Invalid confidence: {confidence}")

    anchor = ir.get("anchor")
    if not isinstance(anchor, dict):
        raise ValueError("anchor must be an object")
    if set(anchor.keys()) != {"step_hint", "time_relation"}:
        raise ValueError("anchor keys must be exactly {'step_hint', 'time_relation'}")
    if not isinstance(anchor.get("step_hint"), str):
        raise ValueError("anchor.step_hint must be a string")
    if anchor.get("time_relation") not in VALID_TIME_RELATIONS:
        raise ValueError(f"Invalid time_relation: {anchor.get('time_relation')}")

    constraints = ir.get("constraints")
    if not isinstance(constraints, dict):
        raise ValueError("constraints must be an object")
    expected_constraint_keys = {"tool_entities", "component_entities", "state_terms", "parameter_terms"}
    if set(constraints.keys()) != expected_constraint_keys:
        raise ValueError(f"constraints keys must be exactly {expected_constraint_keys}")

    for key in expected_constraint_keys:
        if not isinstance(constraints.get(key), list):
            raise ValueError(f"constraints.{key} must be a list")

    valid_procedure_titles = {row["title"] for row in procedures if row.get("title")}
    valid_entity_canonicals = {row["canonical"] for row in entities if row.get("canonical")}

    targets = ir.get("targets")
    if not isinstance(targets, list):
        raise ValueError("targets must be a list")

    clean_targets: List[Dict[str, str]] = []
    seen_targets: Set[Tuple[str, str]] = set()

    for tgt in targets:
        if not isinstance(tgt, dict):
            raise ValueError("each target must be an object")
        if set(tgt.keys()) != {"type", "value"}:
            raise ValueError("each target must have exactly keys {'type', 'value'}")

        ttype = tgt.get("type")
        value = tgt.get("value")

        if ttype not in VALID_TARGET_TYPES:
            raise ValueError(f"Invalid target type: {ttype}")
        if not isinstance(value, str):
            raise ValueError("target.value must be a string")

        if ttype == "procedure":
            if value not in valid_procedure_titles:
                raise ValueError(f"Procedure target not found in candidates: {value}")
        else:
            if value not in valid_entity_canonicals:
                raise ValueError(f"Entity target not found in candidates: {value}")

        pair = (ttype, value)
        if pair not in seen_targets:
            seen_targets.add(pair)
            clean_targets.append({"type": ttype, "value": value})

    def validate_canonical_list(values: List[Any], field_name: str) -> List[str]:
        clean: List[str] = []
        seen: Set[str] = set()
        for v in values:
            if not isinstance(v, str):
                raise ValueError(f"{field_name} must contain only strings")
            if v not in valid_entity_canonicals:
                raise ValueError(f"{field_name} contains unknown entity canonical: {v}")
            if v not in seen:
                seen.add(v)
                clean.append(v)
        return clean

    def validate_string_list(values: List[Any], field_name: str) -> List[str]:
        clean: List[str] = []
        for v in values:
            if not isinstance(v, str):
                raise ValueError(f"{field_name} must contain only strings")
            clean.append(v)
        return clean

    return {
        "intent": intent,
        "targets": clean_targets,
        "procedure_scope": procedure_scope,
        "anchor": {
            "step_hint": anchor["step_hint"],
            "time_relation": anchor["time_relation"],
        },
        "constraints": {
            "tool_entities": validate_canonical_list(constraints.get("tool_entities", []), "constraints.tool_entities"),
            "component_entities": validate_canonical_list(constraints.get("component_entities", []), "constraints.component_entities"),
            "state_terms": validate_string_list(constraints.get("state_terms", []), "constraints.state_terms"),
            "parameter_terms": validate_string_list(constraints.get("parameter_terms", []), "constraints.parameter_terms"),
        },
        "answer_style": answer_style,
        "confidence": confidence,
    }

def parse_and_validate_ir_v2(
    llm_output: str,
    procedures: List[Dict[str, Any]],
    entities: List[Dict[str, Any]],
) -> Dict[str, Any]:
    return validate_ir_v2(
        json.loads(extract_json_object(llm_output)),
        procedures,
        entities,
    )


class IRValidator:
    def validate(self, ir: Dict[str, Any], *, procedures: List[Dict[str, Any]], entities: List[Dict[str, Any]]) -> Dict[str, Any]:
        return validate_ir_v2(ir, procedures=procedures, entities=entities)
