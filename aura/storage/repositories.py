from __future__ import annotations

from typing import Any, Dict, List, Optional

from aura.core.contracts import GraphStore
from aura.storage.strategies.neo4j_graph_store import Neo4jGraphStore


class ProcedureRepository:
    def __init__(self, graph_store: Optional[GraphStore] = None):
        self.graph_store = graph_store or Neo4jGraphStore()

    def run_query(self, cypher: str, params: Optional[Dict[str, Any]] = None) -> List[Dict[str, Any]]:
        return self.graph_store.query(cypher, params or {})

    def load_procedures(self) -> List[Dict[str, Any]]:
        cy = """
        MATCH (p:Procedure)
        RETURN p.id AS id, p.title AS title
        ORDER BY p.title ASC
        """
        return self.run_query(cy)

    def load_entities(self) -> List[Dict[str, Any]]:
        cy = """
        MATCH (e:Entity)
        RETURN e.id AS id, e.canonical AS canonical, e.name AS name, e.entity_class AS entity_class
        ORDER BY e.canonical ASC
        """
        return self.run_query(cy)

    def load_procedure_title_id_map(self) -> Dict[str, str]:
        rows = self.load_procedures()
        out: Dict[str, str] = {}
        for row in rows:
            pid = row.get("id")
            title = row.get("title")
            if pid and title:
                out[title] = pid
        return out

    def load_entity_canonical_id_map(self) -> Dict[str, str]:
        rows = self.load_entities()
        out: Dict[str, str] = {}
        for row in rows:
            eid = row.get("id")
            canonical = row.get("canonical")
            if eid and canonical:
                out[canonical] = eid
        return out

    def find_procedure_ids_by_entity_ids(self, entity_ids: List[str], limit: int = 50) -> List[str]:
        if not entity_ids:
            return []

        cy = """
        MATCH (p:Procedure)-[:PROCEDURE_HAS_STEP]->(s:Step)-[:STEP_BINDS]->(e:Entity)
        WHERE e.id IN $eids
        RETURN DISTINCT p.id AS pid, p.title AS title
        ORDER BY title ASC
        LIMIT $limit
        """
        rows = self.run_query(cy, {"eids": entity_ids, "limit": limit})
        return [r["pid"] for r in rows]

    def fetch_steps_for_procedure(self, pid: str) -> List[Dict[str, Any]]:
        cy = """
        MATCH (p:Procedure {id:$pid})-[:PROCEDURE_HAS_STEP]->(s:Step)-[:STEP_GROUNDED_IN]->(seg:Segment)
        OPTIONAL MATCH (s)-[:STEP_BINDS]->(e:Entity)
        RETURN
        p.title AS video,
        p.id AS procedure_id,
        p.summary AS procedure_summary,
        s.idx AS step_idx,
        s.label AS instruction,
        seg.start_time AS t0,
        seg.end_time AS t1,
        seg.caption AS caption,
        seg.speech AS speech,
        collect(DISTINCT {
            id: e.id,
            canonical: e.canonical,
            name: e.name,
            entity_class: e.entity_class
        }) AS bound_entities
        ORDER BY s.idx ASC
        """
        return self.run_query(cy, {"pid": pid})


_default_repository: Optional[ProcedureRepository] = None


def _repo() -> ProcedureRepository:
    global _default_repository
    if _default_repository is None:
        _default_repository = ProcedureRepository()
    return _default_repository


def load_procedures() -> List[Dict[str, Any]]:
    return _repo().load_procedures()


def load_entities() -> List[Dict[str, Any]]:
    return _repo().load_entities()


def load_procedure_title_id_map() -> Dict[str, str]:
    return _repo().load_procedure_title_id_map()


def load_entity_canonical_id_map() -> Dict[str, str]:
    return _repo().load_entity_canonical_id_map()


def find_procedure_ids_by_entity_ids(entity_ids: List[str], limit: int = 50) -> List[str]:
    return _repo().find_procedure_ids_by_entity_ids(entity_ids, limit=limit)


def fetch_steps_for_procedure(pid: str) -> List[Dict[str, Any]]:
    return _repo().fetch_steps_for_procedure(pid)
