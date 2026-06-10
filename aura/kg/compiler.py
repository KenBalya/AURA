from __future__ import annotations

import json
from copy import deepcopy
from pathlib import Path
from typing import Any, Dict, List, Optional, Set, Tuple


SCHEMA_VERSION = "0.2"

ALLOWED_NODE_TYPES = {
    "Cloud",
    "Procedure",
    "Segment",
    "Step",
    "Entity",
    "Action",
}

ALLOWED_EDGE_TYPES = {
    "CLOUD_HAS_PROCEDURE",
    "PROCEDURE_HAS_STEP",
    "STEP_GROUNDED_IN",
    "STEP_NEXT",
    "STEP_HAS_ACTION",
    "STEP_BINDS",
}


from aura.core.exceptions import KGCompileError


# ============================================================
# Basic validators
# ============================================================

def require_keys(obj: Dict[str, Any], keys: List[str], ctx: str) -> None:
    for key in keys:
        if key not in obj:
            raise KGCompileError(f"Missing key `{key}` in {ctx}: {obj}")


def require_type(value: Any, expected_type: type, ctx: str) -> None:
    if not isinstance(value, expected_type):
        raise KGCompileError(
            f"Invalid type in {ctx}. Expected {expected_type.__name__}, "
            f"got {type(value).__name__}: {value}"
        )


def require_prefix(value: str, prefix: str, ctx: str) -> None:
    if not value.startswith(prefix):
        raise KGCompileError(f"{ctx} must start with `{prefix}`, got `{value}`")


def validate_base_node(node: Dict[str, Any], ctx: str) -> None:
    require_keys(node, ["id", "type", "props"], ctx)

    require_type(node["id"], str, f"{ctx}.id")
    require_type(node["type"], str, f"{ctx}.type")
    require_type(node["props"], dict, f"{ctx}.props")

    if node["type"] not in ALLOWED_NODE_TYPES:
        raise KGCompileError(f"Illegal node type in {ctx}: {node['type']}")


def validate_cloud_node(node: Dict[str, Any], ctx: str) -> None:
    validate_base_node(node, ctx)

    if node["type"] != "Cloud":
        raise KGCompileError(f"{ctx} must have type `Cloud`, got `{node['type']}`")

    require_prefix(node["id"], "cloud:", f"{ctx}.id")
    require_keys(node["props"], ["name", "description"], f"{ctx}.props")

    require_type(node["props"]["name"], str, f"{ctx}.props.name")
    require_type(node["props"]["description"], str, f"{ctx}.props.description")


def validate_procedure_node(node: Dict[str, Any], ctx: str) -> None:
    validate_base_node(node, ctx)

    if node["type"] != "Procedure":
        raise KGCompileError(f"{ctx} must have type `Procedure`, got `{node['type']}`")

    require_prefix(node["id"], "proc:", f"{ctx}.id")
    require_keys(
        node["props"],
        ["title", "summary", "source_type", "video_index_in_file"],
        f"{ctx}.props",
    )

    require_type(node["props"]["title"], str, f"{ctx}.props.title")
    require_type(node["props"]["summary"], str, f"{ctx}.props.summary")
    require_type(node["props"]["source_type"], str, f"{ctx}.props.source_type")

    # video_index_in_file may be int or null
    if node["props"]["video_index_in_file"] is not None:
        require_type(
            node["props"]["video_index_in_file"],
            int,
            f"{ctx}.props.video_index_in_file",
        )


def validate_segment_node(
    node: Dict[str, Any],
    *,
    procedure_id: str,
    ctx: str,
) -> None:
    validate_base_node(node, ctx)

    if node["type"] != "Segment":
        raise KGCompileError(f"{ctx} must have type `Segment`, got `{node['type']}`")

    require_prefix(node["id"], f"seg:{procedure_id}:", f"{ctx}.id")
    require_keys(
        node["props"],
        ["start_time", "end_time", "segment_id_local", "caption", "speech"],
        f"{ctx}.props",
    )

    require_type(node["props"]["start_time"], str, f"{ctx}.props.start_time")
    require_type(node["props"]["end_time"], str, f"{ctx}.props.end_time")
    require_type(node["props"]["segment_id_local"], int, f"{ctx}.props.segment_id_local")
    require_type(node["props"]["caption"], str, f"{ctx}.props.caption")
    require_type(node["props"]["speech"], str, f"{ctx}.props.speech")


def validate_step_node(
    node: Dict[str, Any],
    *,
    procedure_id: str,
    ctx: str,
) -> None:
    validate_base_node(node, ctx)

    if node["type"] != "Step":
        raise KGCompileError(f"{ctx} must have type `Step`, got `{node['type']}`")

    require_prefix(node["id"], f"step:{procedure_id}:", f"{ctx}.id")
    require_keys(node["props"], ["idx", "label"], f"{ctx}.props")

    require_type(node["props"]["idx"], int, f"{ctx}.props.idx")
    require_type(node["props"]["label"], str, f"{ctx}.props.label")


def validate_action_node(action: Dict[str, Any], ctx: str) -> None:
    """
    Structural-only validation.
    No hardcoded action vocabulary.
    """
    validate_base_node(action, ctx)

    if action["type"] != "Action":
        raise KGCompileError(f"{ctx} must have type `Action`, got `{action['type']}`")

    require_prefix(action["id"], "act:", f"{ctx}.id")
    require_keys(action["props"], ["name"], f"{ctx}.props")
    require_type(action["props"]["name"], str, f"{ctx}.props.name")

    expected_id = "act:" + action["props"]["name"]
    if action["id"] != expected_id:
        raise KGCompileError(
            f"{ctx}.id must equal `act:` + props.name. "
            f"Expected `{expected_id}`, got `{action['id']}`"
        )


def validate_entity_node(entity: Dict[str, Any], ctx: str) -> None:
    """
    Structural-only validation.
    No hardcoded entity_class taxonomy.
    """
    validate_base_node(entity, ctx)

    if entity["type"] != "Entity":
        raise KGCompileError(f"{ctx} must have type `Entity`, got `{entity['type']}`")

    require_prefix(entity["id"], "ent:", f"{ctx}.id")
    require_keys(entity["props"], ["name", "canonical", "entity_class"], f"{ctx}.props")

    require_type(entity["props"]["name"], str, f"{ctx}.props.name")
    require_type(entity["props"]["canonical"], str, f"{ctx}.props.canonical")
    require_type(entity["props"]["entity_class"], str, f"{ctx}.props.entity_class")

    expected_id = "ent:" + entity["props"]["canonical"]
    if entity["id"] != expected_id:
        raise KGCompileError(
            f"{ctx}.id must equal `ent:` + props.canonical. "
            f"Expected `{expected_id}`, got `{entity['id']}`"
        )


def validate_action_binding(binding: Dict[str, Any], ctx: str) -> None:
    require_keys(binding, ["id", "edge_props"], ctx)
    require_type(binding["id"], str, f"{ctx}.id")
    require_type(binding["edge_props"], dict, f"{ctx}.edge_props")
    require_prefix(binding["id"], "act:", f"{ctx}.id")


def validate_entity_binding(binding: Dict[str, Any], ctx: str) -> None:
    require_keys(binding, ["id", "edge_props"], ctx)
    require_type(binding["id"], str, f"{ctx}.id")
    require_type(binding["edge_props"], dict, f"{ctx}.edge_props")
    require_prefix(binding["id"], "ent:", f"{ctx}.id")

    # role value bebas, tapi key role tetap structural contract STEP_BINDS
    require_keys(binding["edge_props"], ["role"], f"{ctx}.edge_props")
    require_type(binding["edge_props"]["role"], str, f"{ctx}.edge_props.role")


# ============================================================
# DTO helpers
# ============================================================

def flat_node_from_node(node: Dict[str, Any]) -> Dict[str, Any]:
    return {
        "id": node["id"],
        "type": node["type"],
        "props": deepcopy(node["props"]),
    }


def make_edge(
    src: str,
    edge_type: str,
    dst: str,
    props: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    if edge_type not in ALLOWED_EDGE_TYPES:
        raise KGCompileError(f"Illegal edge type: {edge_type}")

    return {
        "src": src,
        "type": edge_type,
        "dst": dst,
        "props": deepcopy(props or {}),
    }


def add_node(
    nodes: List[Dict[str, Any]],
    node_by_id: Dict[str, Dict[str, Any]],
    node: Dict[str, Any],
) -> None:
    node_id = node["id"]

    if node_id in node_by_id:
        existing = node_by_id[node_id]
        if existing != node:
            raise KGCompileError(
                "Node id collision with different content.\n"
                f"node_id: {node_id}\n"
                f"existing: {json.dumps(existing, ensure_ascii=False, indent=2)}\n"
                f"new: {json.dumps(node, ensure_ascii=False, indent=2)}"
            )
        return

    node_by_id[node_id] = node
    nodes.append(node)


def edge_key(edge: Dict[str, Any]) -> Tuple[str, str, str, str]:
    props_json = json.dumps(edge["props"], ensure_ascii=False, sort_keys=True)
    return edge["src"], edge["type"], edge["dst"], props_json


def add_edge(
    edges: List[Dict[str, Any]],
    edge_keys: Set[Tuple[str, str, str, str]],
    edge: Dict[str, Any],
) -> None:
    key = edge_key(edge)

    if key in edge_keys:
        return

    edge_keys.add(key)
    edges.append(edge)


# ============================================================
# Compact schema compiler
# ============================================================

def compile_nested_kg_to_flat_dto(nested_kg: Dict[str, Any]) -> Dict[str, Any]:
    """
    Compile Nested Compact KG into final flat compiled_videos_dto-style DTO.

    Input schema:
    root.clouds[].procedures[].actions
    root.clouds[].procedures[].entities
    root.clouds[].procedures[].timeline[].step.action_bindings
    root.clouds[].procedures[].timeline[].step.entity_bindings

    Output schema:
    {
      "schema_version": "0.2",
      "cloud_id": "...",
      "nodes": [{"id","type","props"}],
      "edges": [{"src","type","dst","props"}]
    }

    No semantic normalization.
    No action vocabulary.
    No entity_class taxonomy.
    No role taxonomy.
    """

    require_keys(nested_kg, ["schema_version", "cloud_id", "clouds"], "root")

    if nested_kg["schema_version"] != SCHEMA_VERSION:
        raise KGCompileError(
            f"Unsupported schema_version: {nested_kg['schema_version']}. "
            f"Expected {SCHEMA_VERSION}"
        )

    require_type(nested_kg["cloud_id"], str, "root.cloud_id")
    require_prefix(nested_kg["cloud_id"], "cloud:", "root.cloud_id")
    require_type(nested_kg["clouds"], list, "root.clouds")

    nodes: List[Dict[str, Any]] = []
    edges: List[Dict[str, Any]] = []

    node_by_id: Dict[str, Dict[str, Any]] = {}
    edge_keys: Set[Tuple[str, str, str, str]] = set()

    for cloud_idx, cloud in enumerate(nested_kg["clouds"]):
        cloud_ctx = f"clouds[{cloud_idx}]"

        validate_cloud_node(cloud, cloud_ctx)
        add_node(nodes, node_by_id, flat_node_from_node(cloud))

        require_keys(cloud, ["procedures"], cloud_ctx)
        require_type(cloud["procedures"], list, f"{cloud_ctx}.procedures")

        for proc_idx, procedure in enumerate(cloud["procedures"]):
            proc_ctx = f"{cloud_ctx}.procedures[{proc_idx}]"

            validate_procedure_node(procedure, proc_ctx)
            add_node(nodes, node_by_id, flat_node_from_node(procedure))

            add_edge(
                edges,
                edge_keys,
                make_edge(
                    src=cloud["id"],
                    edge_type="CLOUD_HAS_PROCEDURE",
                    dst=procedure["id"],
                    props={},
                ),
            )

            require_keys(procedure, ["actions", "entities", "timeline"], proc_ctx)
            require_type(procedure["actions"], list, f"{proc_ctx}.actions")
            require_type(procedure["entities"], list, f"{proc_ctx}.entities")
            require_type(procedure["timeline"], list, f"{proc_ctx}.timeline")

            action_registry: Dict[str, Dict[str, Any]] = {}
            entity_registry: Dict[str, Dict[str, Any]] = {}

            # Validate + add Action registry nodes
            for action_idx, action in enumerate(procedure["actions"]):
                action_ctx = f"{proc_ctx}.actions[{action_idx}]"
                validate_action_node(action, action_ctx)

                action_id = action["id"]
                if action_id in action_registry:
                    raise KGCompileError(f"Duplicate Action id in registry: {action_id}")

                action_registry[action_id] = action
                add_node(nodes, node_by_id, flat_node_from_node(action))

            # Validate + add Entity registry nodes
            for entity_idx, entity in enumerate(procedure["entities"]):
                entity_ctx = f"{proc_ctx}.entities[{entity_idx}]"
                validate_entity_node(entity, entity_ctx)

                entity_id = entity["id"]
                if entity_id in entity_registry:
                    raise KGCompileError(f"Duplicate Entity id in registry: {entity_id}")

                entity_registry[entity_id] = entity
                add_node(nodes, node_by_id, flat_node_from_node(entity))

            timeline_items: List[Dict[str, Any]] = []

            # Validate timeline items
            for item_idx, item in enumerate(procedure["timeline"]):
                item_ctx = f"{proc_ctx}.timeline[{item_idx}]"

                require_keys(item, ["segment", "step"], item_ctx)

                segment = item["segment"]
                step = item["step"]

                validate_segment_node(
                    segment,
                    procedure_id=procedure["id"],
                    ctx=f"{item_ctx}.segment",
                )

                validate_step_node(
                    step,
                    procedure_id=procedure["id"],
                    ctx=f"{item_ctx}.step",
                )

                require_keys(
                    step,
                    ["action_bindings", "entity_bindings"],
                    f"{item_ctx}.step",
                )

                require_type(
                    step["action_bindings"],
                    list,
                    f"{item_ctx}.step.action_bindings",
                )
                require_type(
                    step["entity_bindings"],
                    list,
                    f"{item_ctx}.step.entity_bindings",
                )

                for binding_idx, binding in enumerate(step["action_bindings"]):
                    binding_ctx = f"{item_ctx}.step.action_bindings[{binding_idx}]"
                    validate_action_binding(binding, binding_ctx)

                    action_id = binding["id"]
                    if action_id not in action_registry:
                        raise KGCompileError(
                            f"{binding_ctx} references undefined Action id: {action_id}"
                        )

                for binding_idx, binding in enumerate(step["entity_bindings"]):
                    binding_ctx = f"{item_ctx}.step.entity_bindings[{binding_idx}]"
                    validate_entity_binding(binding, binding_ctx)

                    entity_id = binding["id"]
                    if entity_id not in entity_registry:
                        raise KGCompileError(
                            f"{binding_ctx} references undefined Entity id: {entity_id}"
                        )

                timeline_items.append(item)

            # Deterministic order by Step.idx
            timeline_items.sort(key=lambda x: x["step"]["props"]["idx"])

            actual_idx = [x["step"]["props"]["idx"] for x in timeline_items]
            expected_idx = list(range(len(timeline_items)))

            if actual_idx != expected_idx:
                raise KGCompileError(
                    f"Step idx must be contiguous 0..n-1 for procedure {procedure['id']}.\n"
                    f"Expected: {expected_idx}\n"
                    f"Actual:   {actual_idx}"
                )

            previous_step_id: Optional[str] = None

            # Compile timeline into flat nodes/edges
            for item in timeline_items:
                segment = item["segment"]
                step = item["step"]

                add_node(nodes, node_by_id, flat_node_from_node(segment))
                add_node(nodes, node_by_id, flat_node_from_node(step))

                add_edge(
                    edges,
                    edge_keys,
                    make_edge(
                        src=procedure["id"],
                        edge_type="PROCEDURE_HAS_STEP",
                        dst=step["id"],
                        props={},
                    ),
                )

                add_edge(
                    edges,
                    edge_keys,
                    make_edge(
                        src=step["id"],
                        edge_type="STEP_GROUNDED_IN",
                        dst=segment["id"],
                        props={},
                    ),
                )

                if previous_step_id is not None:
                    add_edge(
                        edges,
                        edge_keys,
                        make_edge(
                            src=previous_step_id,
                            edge_type="STEP_NEXT",
                            dst=step["id"],
                            props={},
                        ),
                    )

                previous_step_id = step["id"]

                for binding in step["action_bindings"]:
                    add_edge(
                        edges,
                        edge_keys,
                        make_edge(
                            src=step["id"],
                            edge_type="STEP_HAS_ACTION",
                            dst=binding["id"],
                            props=binding["edge_props"],
                        ),
                    )

                for binding in step["entity_bindings"]:
                    add_edge(
                        edges,
                        edge_keys,
                        make_edge(
                            src=step["id"],
                            edge_type="STEP_BINDS",
                            dst=binding["id"],
                            props=binding["edge_props"],
                        ),
                    )

    return {
        "schema_version": nested_kg["schema_version"],
        "cloud_id": nested_kg["cloud_id"],
        "nodes": nodes,
        "edges": edges,
    }


# ============================================================
# File IO test helper
# ============================================================

def compile_file(
    input_path: str | Path,
    output_path: str | Path,
) -> Dict[str, Any]:
    input_path = Path(input_path)
    output_path = Path(output_path)

    with input_path.open("r", encoding="utf-8") as f:
        nested_kg = json.load(f)

    flat_dto = compile_nested_kg_to_flat_dto(nested_kg)

    with output_path.open("w", encoding="utf-8") as f:
        json.dump(flat_dto, f, ensure_ascii=False, indent=2)

    return flat_dto


if __name__ == "__main__":
    compile_file(
        input_path="nested_kg_output.json",
        output_path="compiled_dto_output.json",
    )

    print("Saved compiled flat DTO to: compiled_dto_output.json")