from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence

from aura.core.config import GraphConfig


class Neo4jDTOImportError(Exception):
    pass


class Neo4jGraphStore:
    NODE_LABELS = {
        "Cloud",
        "Procedure",
        "Segment",
        "Step",
        "Action",
        "Entity",
    }

    REL_TYPES = {
        "CLOUD_HAS_PROCEDURE",
        "PROCEDURE_HAS_STEP",
        "STEP_GROUNDED_IN",
        "STEP_NEXT",
        "STEP_HAS_ACTION",
        "STEP_BINDS",
    }

    NODE_MERGE_QUERIES = {
        "Cloud": """
        UNWIND $rows AS row
        MERGE (n:AuraNode:Cloud {id: row.id})
        SET n += row.props
        SET n.id = row.id,
            n.type = row.type,
            n.schema_version = $schema_version
        """,
        "Procedure": """
        UNWIND $rows AS row
        MERGE (n:AuraNode:Procedure {id: row.id})
        SET n += row.props
        SET n.id = row.id,
            n.type = row.type,
            n.schema_version = $schema_version
        """,
        "Segment": """
        UNWIND $rows AS row
        MERGE (n:AuraNode:Segment {id: row.id})
        SET n += row.props
        SET n.id = row.id,
            n.type = row.type,
            n.schema_version = $schema_version
        """,
        "Step": """
        UNWIND $rows AS row
        MERGE (n:AuraNode:Step {id: row.id})
        SET n += row.props
        SET n.id = row.id,
            n.type = row.type,
            n.schema_version = $schema_version
        """,
        "Action": """
        UNWIND $rows AS row
        MERGE (n:AuraNode:Action {id: row.id})
        SET n += row.props
        SET n.id = row.id,
            n.type = row.type,
            n.schema_version = $schema_version
        """,
        "Entity": """
        UNWIND $rows AS row
        MERGE (n:AuraNode:Entity {id: row.id})
        SET n += row.props
        SET n.id = row.id,
            n.type = row.type,
            n.schema_version = $schema_version
        """,
    }

    REL_MERGE_QUERIES = {
        "CLOUD_HAS_PROCEDURE": """
        UNWIND $rows AS row
        MATCH (src:AuraNode {id: row.src})
        MATCH (dst:AuraNode {id: row.dst})
        MERGE (src)-[r:CLOUD_HAS_PROCEDURE {id: row.id}]->(dst)
        SET r += row.props
        SET r.id = row.id,
            r.src = row.src,
            r.dst = row.dst,
            r.type = row.type,
            r.schema_version = $schema_version
        """,
        "PROCEDURE_HAS_STEP": """
        UNWIND $rows AS row
        MATCH (src:AuraNode {id: row.src})
        MATCH (dst:AuraNode {id: row.dst})
        MERGE (src)-[r:PROCEDURE_HAS_STEP {id: row.id}]->(dst)
        SET r += row.props
        SET r.id = row.id,
            r.src = row.src,
            r.dst = row.dst,
            r.type = row.type,
            r.schema_version = $schema_version
        """,
        "STEP_GROUNDED_IN": """
        UNWIND $rows AS row
        MATCH (src:AuraNode {id: row.src})
        MATCH (dst:AuraNode {id: row.dst})
        MERGE (src)-[r:STEP_GROUNDED_IN {id: row.id}]->(dst)
        SET r += row.props
        SET r.id = row.id,
            r.src = row.src,
            r.dst = row.dst,
            r.type = row.type,
            r.schema_version = $schema_version
        """,
        "STEP_NEXT": """
        UNWIND $rows AS row
        MATCH (src:AuraNode {id: row.src})
        MATCH (dst:AuraNode {id: row.dst})
        MERGE (src)-[r:STEP_NEXT {id: row.id}]->(dst)
        SET r += row.props
        SET r.id = row.id,
            r.src = row.src,
            r.dst = row.dst,
            r.type = row.type,
            r.schema_version = $schema_version
        """,
        "STEP_HAS_ACTION": """
        UNWIND $rows AS row
        MATCH (src:AuraNode {id: row.src})
        MATCH (dst:AuraNode {id: row.dst})
        MERGE (src)-[r:STEP_HAS_ACTION {id: row.id}]->(dst)
        SET r += row.props
        SET r.id = row.id,
            r.src = row.src,
            r.dst = row.dst,
            r.type = row.type,
            r.schema_version = $schema_version
        """,
        "STEP_BINDS": """
        UNWIND $rows AS row
        MATCH (src:AuraNode {id: row.src})
        MATCH (dst:AuraNode {id: row.dst})
        MERGE (src)-[r:STEP_BINDS {id: row.id}]->(dst)
        SET r += row.props
        SET r.id = row.id,
            r.src = row.src,
            r.dst = row.dst,
            r.type = row.type,
            r.schema_version = $schema_version
        """,
    }

    def __init__(self, config: Optional[GraphConfig] = None):
        self.config = config or GraphConfig.from_env()

        from neo4j import GraphDatabase

        self.driver = GraphDatabase.driver(
            self.config.uri,
            auth=(self.config.username, self.config.password),
        )

    def verify_connectivity(self) -> None:
        self.driver.verify_connectivity()

    def query(
        self,
        cypher: str,
        params: Optional[Dict[str, Any]] = None,
    ) -> List[Dict[str, Any]]:
        self.driver.verify_connectivity()

        with self.driver.session(database=self.config.database) as session:
            res = session.run(cypher, params or {})
            return [r.data() for r in res]

    def close(self) -> None:
        self.driver.close()

    def import_file(
        self,
        dto_path: str | Path,
        *,
        batch_size: int = 1000,
        create_constraints: bool = True,
    ) -> Dict[str, Any]:
        dto_path = Path(dto_path)

        with dto_path.open("r", encoding="utf-8") as f:
            dto = json.load(f)

        return self.import_dto(
            dto,
            batch_size=batch_size,
            create_constraints=create_constraints,
        )

    def import_dto(
        self,
        dto: Dict[str, Any],
        *,
        batch_size: int = 1000,
        create_constraints: bool = True,
    ) -> Dict[str, Any]:
        self._validate_dto(dto)

        schema_version = str(dto["schema_version"])
        nodes = self._prepare_nodes(dto["nodes"])
        edges = self._prepare_edges(dto["edges"])

        if create_constraints:
            self.create_constraints()

        node_count = 0
        edge_count = 0

        with self.driver.session(database=self.config.database) as session:
            for node_type in sorted(self.NODE_LABELS):
                rows = [node for node in nodes if node["type"] == node_type]
                if not rows:
                    continue

                query = self.NODE_MERGE_QUERIES[node_type]

                for batch in self._chunks(rows, batch_size):
                    session.execute_write(
                        self._run_write_query,
                        query,
                        {
                            "rows": batch,
                            "schema_version": schema_version,
                        },
                    )
                    node_count += len(batch)

            for rel_type in sorted(self.REL_TYPES):
                rows = [edge for edge in edges if edge["type"] == rel_type]
                if not rows:
                    continue

                query = self.REL_MERGE_QUERIES[rel_type]

                for batch in self._chunks(rows, batch_size):
                    session.execute_write(
                        self._run_write_query,
                        query,
                        {
                            "rows": batch,
                            "schema_version": schema_version,
                        },
                    )
                    edge_count += len(batch)

        return {
            "schema_version": schema_version,
            "nodes_imported": node_count,
            "edges_imported": edge_count,
            "database": self.config.database,
        }

    def create_constraints(self) -> None:
        queries = [
            """
            CREATE CONSTRAINT aura_node_id_unique IF NOT EXISTS
            FOR (n:AuraNode)
            REQUIRE n.id IS UNIQUE
            """,
            """
            CREATE CONSTRAINT aura_cloud_id_unique IF NOT EXISTS
            FOR (n:Cloud)
            REQUIRE n.id IS UNIQUE
            """,
            """
            CREATE CONSTRAINT aura_procedure_id_unique IF NOT EXISTS
            FOR (n:Procedure)
            REQUIRE n.id IS UNIQUE
            """,
            """
            CREATE CONSTRAINT aura_segment_id_unique IF NOT EXISTS
            FOR (n:Segment)
            REQUIRE n.id IS UNIQUE
            """,
            """
            CREATE CONSTRAINT aura_step_id_unique IF NOT EXISTS
            FOR (n:Step)
            REQUIRE n.id IS UNIQUE
            """,
            """
            CREATE CONSTRAINT aura_action_id_unique IF NOT EXISTS
            FOR (n:Action)
            REQUIRE n.id IS UNIQUE
            """,
            """
            CREATE CONSTRAINT aura_entity_id_unique IF NOT EXISTS
            FOR (n:Entity)
            REQUIRE n.id IS UNIQUE
            """,
        ]

        with self.driver.session(database=self.config.database) as session:
            for query in queries:
                session.execute_write(self._run_write_query, query, {})

    @staticmethod
    def _run_write_query(tx, query: str, parameters: Dict[str, Any]) -> None:
        tx.run(query, **parameters).consume()

    @classmethod
    def _validate_dto(cls, dto: Dict[str, Any]) -> None:
        if not isinstance(dto, dict):
            raise Neo4jDTOImportError("DTO must be a dict.")

        required_root_keys = {"schema_version", "nodes", "edges"}
        missing_root = required_root_keys - set(dto.keys())

        if missing_root:
            raise Neo4jDTOImportError(f"DTO missing root keys: {sorted(missing_root)}")

        if not isinstance(dto["nodes"], list):
            raise Neo4jDTOImportError("DTO `nodes` must be a list.")

        if not isinstance(dto["edges"], list):
            raise Neo4jDTOImportError("DTO `edges` must be a list.")

        node_ids = set()

        for idx, node in enumerate(dto["nodes"]):
            if not isinstance(node, dict):
                raise Neo4jDTOImportError(f"nodes[{idx}] must be dict.")

            for key in ["id", "type", "props"]:
                if key not in node:
                    raise Neo4jDTOImportError(f"nodes[{idx}] missing `{key}`.")

            if node["type"] not in cls.NODE_LABELS:
                raise Neo4jDTOImportError(
                    f"nodes[{idx}] has unsupported type `{node['type']}`."
                )

            if not isinstance(node["id"], str) or not node["id"]:
                raise Neo4jDTOImportError(f"nodes[{idx}].id must be non-empty string.")

            if not isinstance(node["props"], dict):
                raise Neo4jDTOImportError(f"nodes[{idx}].props must be dict.")

            if node["id"] in node_ids:
                raise Neo4jDTOImportError(f"Duplicate node id: {node['id']}")

            node_ids.add(node["id"])

        edge_keys = set()

        for idx, edge in enumerate(dto["edges"]):
            if not isinstance(edge, dict):
                raise Neo4jDTOImportError(f"edges[{idx}] must be dict.")

            for key in ["src", "type", "dst", "props"]:
                if key not in edge:
                    raise Neo4jDTOImportError(f"edges[{idx}] missing `{key}`.")

            if edge["type"] not in cls.REL_TYPES:
                raise Neo4jDTOImportError(
                    f"edges[{idx}] has unsupported type `{edge['type']}`."
                )

            if edge["src"] not in node_ids:
                raise Neo4jDTOImportError(
                    f"edges[{idx}].src references missing node: {edge['src']}"
                )

            if edge["dst"] not in node_ids:
                raise Neo4jDTOImportError(
                    f"edges[{idx}].dst references missing node: {edge['dst']}"
                )

            if not isinstance(edge["props"], dict):
                raise Neo4jDTOImportError(f"edges[{idx}].props must be dict.")

            edge_key = cls._edge_identity_key(edge)

            if edge_key in edge_keys:
                raise Neo4jDTOImportError(
                    f"Duplicate edge with same src/type/dst/props at edges[{idx}]."
                )

            edge_keys.add(edge_key)

    @classmethod
    def _prepare_nodes(cls, nodes: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        prepared = []

        for node in nodes:
            props = cls._clean_props(node.get("props") or {})

            prepared.append(
                {
                    "id": node["id"],
                    "type": node["type"],
                    "props": props,
                }
            )

        return prepared

    @classmethod
    def _prepare_edges(cls, edges: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        prepared = []

        for edge in edges:
            props = cls._clean_props(edge.get("props") or {})
            edge_id = cls._make_edge_id(
                edge["src"],
                edge["type"],
                edge["dst"],
                props,
            )

            prepared.append(
                {
                    "id": edge_id,
                    "src": edge["src"],
                    "type": edge["type"],
                    "dst": edge["dst"],
                    "props": props,
                }
            )

        return prepared

    @staticmethod
    def _clean_props(props: Dict[str, Any]) -> Dict[str, Any]:
        cleaned = {}

        for key, value in props.items():
            if value is None:
                continue

            if isinstance(value, (str, int, float, bool)):
                cleaned[key] = value
            elif isinstance(value, list):
                cleaned[key] = [
                    item
                    for item in value
                    if isinstance(item, (str, int, float, bool))
                ]
            else:
                cleaned[key] = json.dumps(value, ensure_ascii=False, sort_keys=True)

        return cleaned

    @classmethod
    def _make_edge_id(
        cls,
        src: str,
        rel_type: str,
        dst: str,
        props: Dict[str, Any],
    ) -> str:
        payload = {
            "src": src,
            "type": rel_type,
            "dst": dst,
            "props": props,
        }

        raw = json.dumps(payload, ensure_ascii=False, sort_keys=True)
        digest = hashlib.sha1(raw.encode("utf-8")).hexdigest()[:16]

        return f"rel:{rel_type.lower()}:{digest}"

    @staticmethod
    def _edge_identity_key(edge: Dict[str, Any]) -> str:
        payload = {
            "src": edge["src"],
            "type": edge["type"],
            "dst": edge["dst"],
            "props": edge["props"],
        }

        return json.dumps(payload, ensure_ascii=False, sort_keys=True)

    @staticmethod
    def _chunks(
        rows: Sequence[Dict[str, Any]],
        batch_size: int,
    ) -> Iterable[List[Dict[str, Any]]]:
        if batch_size < 1:
            raise ValueError("batch_size must be >= 1")

        for start in range(0, len(rows), batch_size):
            yield list(rows[start : start + batch_size])


def run_query(
    cypher: str,
    params: Optional[Dict[str, Any]] = None,
    config: Optional[GraphConfig] = None,
) -> List[Dict[str, Any]]:
    store = Neo4jGraphStore(config=config)
    try:
        return store.query(cypher, params)
    finally:
        store.close()