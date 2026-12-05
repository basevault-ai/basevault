//! Canonical stage-directory layout — the Rust mirror of
//! `python/engine/stage_layout.py`. Single source of truth for the
//! stage-dir names the shell reads off disk, so a renumbering touches
//! one file instead of the dozens of scattered string literals that
//! previously drifted (the `06`-vs-`08` embeddings class).
//!
//! Numbering (spec § Pipeline Stages): fast ingestion writes
//! `00-ingestion` -> `01-embeddings`; full ingestion writes
//! `02-timeprop` -> `03-extraction` -> `04-entities` -> `05-patterns`
//! -> `06-insights` -> `07-actions` -> `08-embeddings`. Only the names
//! the shell actually resolves live here; the Python module is the
//! full list (it also owns `02-timeprop`, which Rust never reads).

use std::path::{Path, PathBuf};

pub(crate) const STAGES: &str = "stages";

pub(crate) const INGESTION: &str = "00-ingestion";
pub(crate) const FAST_EMBEDDINGS: &str = "01-embeddings";
pub(crate) const EXTRACTION: &str = "03-extraction";
pub(crate) const ENTITIES: &str = "04-entities";
pub(crate) const PATTERNS: &str = "05-patterns";
pub(crate) const INSIGHTS: &str = "06-insights";
pub(crate) const ACTIONS: &str = "07-actions";
pub(crate) const EMBEDDINGS: &str = "08-embeddings";

pub(crate) fn stages_root(run_dir: &Path) -> PathBuf {
    run_dir.join(STAGES)
}

pub(crate) fn stage_dir(run_dir: &Path, stage: &str) -> PathBuf {
    stages_root(run_dir).join(stage)
}

/// Embeddings artifact path: the full store when it holds `name`, else
/// the fast store when that does, else the full store's path.
pub(crate) fn embeddings_artifact(run_dir: &Path, name: &str) -> PathBuf {
    // Precedence: full store (08) > fast store (01, spec § Stage 1 —
    // a fast run must be searchable IMMEDIATELY, before any full run
    // exists).
    for stage in [EMBEDDINGS, FAST_EMBEDDINGS] {
        let p = stage_dir(run_dir, stage).join(name);
        if p.exists() {
            return p;
        }
    }
    stage_dir(run_dir, EMBEDDINGS).join(name)
}
