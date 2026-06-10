from __future__ import annotations

from typing import Any, Dict, List, Optional, Set

from aura.storage.repositories import ProcedureRepository


def collect_procedure_ids_from_ir_v2(
    ir: Dict[str, Any],
    *,
    repository: Optional[ProcedureRepository] = None,
    limit_from_entities: int = 50,
) -> List[str]:
    repository = repository or ProcedureRepository()
    title_to_pid = repository.load_procedure_title_id_map()
    canonical_to_eid = repository.load_entity_canonical_id_map()

    procedure_ids: List[str] = []
    seen: Set[str] = set()
    entity_ids: List[str] = []

    for target in ir.get("targets", []):
        ttype = target.get("type")
        value = target.get("value")

        if ttype == "procedure":
            pid = title_to_pid.get(value)
            if pid and pid not in seen:
                seen.add(pid)
                procedure_ids.append(pid)

        elif ttype == "entity":
            eid = canonical_to_eid.get(value)
            if eid:
                entity_ids.append(eid)

    entity_based_pids = repository.find_procedure_ids_by_entity_ids(
        entity_ids,
        limit=limit_from_entities,
    )
    for pid in entity_based_pids:
        if pid not in seen:
            seen.add(pid)
            procedure_ids.append(pid)

    return procedure_ids


class FullProcedureGraphRetrievalStrategy:
    def __init__(self, repository: Optional[ProcedureRepository] = None):
        self.repository = repository or ProcedureRepository()

    def retrieve(
        self,
        ir: Dict[str, Any],
        *,
        debug: bool = True,
        limit_from_entities: int = 50,
    ) -> List[Dict[str, Any]]:
        pids = collect_procedure_ids_from_ir_v2(
            ir,
            repository=self.repository,
            limit_from_entities=limit_from_entities,
        )

        if debug:
            print("Procedure IDs selected:", pids)

        if not pids:
            return []

        rows: List[Dict[str, Any]] = []
        seen_step_keys = set()

        for pid in pids:
            proc_rows = self.repository.fetch_steps_for_procedure(pid)
            for row in proc_rows:
                key = (row.get("procedure_id"), row.get("step_idx"))
                if key in seen_step_keys:
                    continue
                seen_step_keys.add(key)
                rows.append(row)

        rows.sort(key=lambda r: (
            str(r.get("video", "")),
            int(r.get("step_idx", 0)),
        ))

        if debug:
            print(f"Retrieved evidence rows: {len(rows)}")

        return rows


def retrieve_context_rows_from_ir_v2(
    ir: Dict[str, Any],
    *,
    debug: bool = True,
    limit_from_entities: int = 50,
) -> List[Dict[str, Any]]:
    return FullProcedureGraphRetrievalStrategy().retrieve(
        ir,
        debug=debug,
        limit_from_entities=limit_from_entities,
    )
