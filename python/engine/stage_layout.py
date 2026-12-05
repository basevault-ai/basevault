"""Canonical stage directory layout (spec.md § Pipeline Stages).

Single source of truth for stage numbering; every stage-dir literal
in the engine resolves through here.

Fast Ingestion pipeline: 00-ingestion (vision / normalization /
splitter phases) -> 01-embeddings.
Full Ingestion pipeline: 02-timeprop -> 03-extraction -> 04-entities
-> 05-patterns -> 06-insights -> 07-actions -> 08-embeddings.
"""
from __future__ import annotations

from pathlib import Path

INGESTION = "00-ingestion"
FAST_EMBEDDINGS = "01-embeddings"
TIMEPROP = "02-timeprop"
EXTRACTION = "03-extraction"
ENTITIES = "04-entities"
PATTERNS = "05-patterns"
INSIGHTS = "06-insights"
ACTIONS = "07-actions"
EMBEDDINGS = "08-embeddings"

ALL_STAGE_DIRS = (
    INGESTION,
    FAST_EMBEDDINGS,
    TIMEPROP,
    EXTRACTION,
    ENTITIES,
    PATTERNS,
    INSIGHTS,
    ACTIONS,
    EMBEDDINGS,
)

# Layout in use before the timeprop renumbering. The app never reads it;
# the chat eval does, because its curated golden runs predate it.
LEGACY_STAGE_DIRS = {
    "00-ingestion": INGESTION,
    "01-extraction": EXTRACTION,
    "02-entities": ENTITIES,
    "03-patterns": PATTERNS,
    "04-insights": INSIGHTS,
    "05-actions": ACTIONS,
    "06-embeddings": EMBEDDINGS,
}


# Stages whose artifacts belong to a single file (everything before
# entity synthesis). Vault per-file publishing keys on this.
PRE_ENTITY_PREFIXES = ("00-", "01-", "02-", "03-")


def stages_root(run_dir: Path) -> Path:
    return run_dir / "stages"


def stage_dir(run_dir: Path, stage: str) -> Path:
    return stages_root(run_dir) / stage


def marker(run_dir: Path, stage: str, phase: int = 1) -> Path:
    return stage_dir(run_dir, stage) / f"phase_{phase}_marker.json"
