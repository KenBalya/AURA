from __future__ import annotations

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
