"""Single source of truth for the ~/.basevault store roots.

Each root is the real store under ``~/.basevault`` unless an explicit
``BASEVAULT_{CHATS,JOBS}_ROOT`` override redirects it. The eval framework,
CLI sessions, and tests set the override to self-home into their own dirs; the
app and everything else share the real store. Run listing still separates app
runs from experiment runs by the ``BASEVAULT_AGENT`` marker stamped into each
run's config (a read-side filter), so a shared physical root needs no write-side
dev/prod split.

**Fail-loud fallback.** Only the app (``BASEVAULT_AGENT=app``) may fall back to
the real store with no explicit override. Any other process — tests, the eval
framework, scripts, ad-hoc CLI — that resolves a root without setting an
override is a bug: it would silently write the user's real ``~/.basevault``. So
``resolve_root`` raises instead of returning the prod default in that case. The
eval framework and CLI sessions self-home (they set the overrides); tests get
tmp overrides from the top-level ``python/conftest.py``. Collapsing the old
``agent=experiment → -dev`` split removed the write-side guard that used to keep
non-app writers out of prod; this restores it as an explicit error.
"""
from __future__ import annotations

import os
from pathlib import Path

_BASEVAULT = Path.home() / ".basevault"


class ProdStoreLeak(RuntimeError):
    """A non-app process tried to resolve a real ``~/.basevault`` store root
    with no explicit override — i.e. it was about to silently write prod."""


def agent() -> str:
    """``"app"`` (the Tauri shell / CLI set it explicitly) or ``"experiment"``
    (the default for scripts, smoke, sweeps, tests, ad-hoc CLI)."""
    val = os.environ.get("BASEVAULT_AGENT", "").strip()
    return val if val in ("app", "experiment") else "experiment"


def resolve_root(override_var: str, prod_default: Path) -> Path:
    """Resolve a store root: the ``override_var`` env path if set, else the real
    ``~/.basevault`` path — but ONLY for the app. A non-app process with no
    override raises ``ProdStoreLeak`` rather than silently writing prod.

    Shared by every ``~/.basevault`` store resolver (chats/jobs here, plus
    the vault dir and the job/file manifests) so the fail-loud rule holds
    uniformly across them."""
    override = os.environ.get(override_var)
    if override:
        return Path(override).expanduser()
    if agent() == "app":
        return prod_default
    raw = os.environ.get("BASEVAULT_AGENT", "").strip() or "(unset→experiment)"
    raise ProdStoreLeak(
        f"{override_var} is unset and BASEVAULT_AGENT={raw!r}: a non-app "
        f"process must not fall back to the real ~/.basevault store. Set "
        f"{override_var} to an explicit path (tests/eval/scripts self-home "
        f"into a tmp/run dir), or BASEVAULT_AGENT=app if this really is the app."
    )


# Every ~/.basevault store the engine writes, and the env override that
# redirects it — the full surface a non-app process must self-home. Chats/jobs
# resolve here; the vault dir, the two manifests, the per-process session dirs
# (common/session.py) and the diagnostics root (shareable.py) resolve in their
# own modules but through the same `resolve_root` guard, so they share this
# registry. The leaf is only where a self-homed (test) process puts the store;
# the diagnostics one is not named after its real folder because shareable.py
# is the one module that may name that folder.
_STORE_OVERRIDES = {
    "BASEVAULT_CHATS_ROOT": "chats",
    "BASEVAULT_JOBS_ROOT": "jobs",
    "BASEVAULT_VAULT_DIR": "vault",
    "BASEVAULT_JOBS_MANIFEST": "jobs-manifest.json",
    "BASEVAULT_FILES_MANIFEST": "files-manifest.json",
    "BASEVAULT_SESSIONS_ROOT": "sessions",
    "BASEVAULT_SHAREABLE_ROOT": "diagnostics",
}


def self_home_stores_into(base: Path) -> None:
    """Point every ~/.basevault store override at a subdir of ``base`` (via
    ``setdefault``, so an explicitly-set override still wins). The test conftests
    call this so a non-app suite self-homes instead of tripping the fail-loud
    guard or writing the developer's real store."""
    for var, leaf in _STORE_OVERRIDES.items():
        os.environ.setdefault(var, str(base / leaf))


def self_home_test_stores() -> None:
    """Self-home every store into a fresh throwaway tmp dir. The one-liner every
    pytest rootdir's conftest calls at import — each subtree with its own
    ``pytest.ini`` reroots pytest and so must arm this backstop itself, before
    any store-resolving import runs during collection."""
    import tempfile
    self_home_stores_into(Path(tempfile.mkdtemp(prefix="bv-test-stores-")))


def chats_root() -> Path:
    """Chat conversation data — ``~/.basevault/chats`` (user data, outside ``jobs/``)."""
    return resolve_root("BASEVAULT_CHATS_ROOT", _BASEVAULT / "chats")


def jobs_root() -> Path:
    """Every job's home — ``~/.basevault/jobs``: pipeline run dirs under
    ``<type>/<run-id>/`` (see ``PIPELINE_JOB_TYPES``) beside the small JSON
    records of ``attestation/`` and ``prewarm/``."""
    return resolve_root("BASEVAULT_JOBS_ROOT", _BASEVAULT / "jobs")


# The job types that run the pipeline and so own a run dir, each under its own
# ``jobs/<type>/`` folder. The folder name IS the type string the job records
# in its config, so no name map exists to drift. ``full-pipeline`` is the
# whole-pipeline job the eval sweeps and tests run; the app never starts one.
# The Rust shell keeps the same list (``store_roots.rs`` ``PIPELINE_JOB_TYPES``;
# a test there fails if the two differ).
PIPELINE_JOB_TYPES = ("ingestion-fast", "ingestion-full", "consolidation", "full-pipeline")


def is_leaf_name(name: str) -> bool:
    """Whether ``name`` is one plain path component: not empty, not ``.`` or
    ``..``, no separator. Only such a name is ever joined under
    ``jobs_root()``, so a run id can never resolve (or delete) anything
    outside its type folder."""
    return (bool(name) and name not in (".", "..")
            and not any(c in name for c in ("/", "\\", "\0")))


def run_dir_for(job_type: str, run_id: str) -> Path:
    """The run dir of a pipeline job: ``jobs/<job_type>/<run_id>``. A ledger
    row of a kind that has no run dir (or of a kind from an older app) yields
    a path that does not exist, which every caller already treats as "no run
    dir". The runner refuses to CREATE one outside ``PIPELINE_JOB_TYPES``.

    Raises ``ValueError`` when either part is not a plain name: every id the
    app mints is one, so anything else is corrupt input, never a path to
    follow."""
    if not (is_leaf_name(job_type) and is_leaf_name(run_id)):
        raise ValueError(f"not a run dir name: {job_type!r}/{run_id!r}")
    return jobs_root() / job_type / run_id


def all_run_dirs() -> list[Path]:
    """Every pipeline run dir, across all job type folders."""
    root = jobs_root()
    return [d for t in PIPELINE_JOB_TYPES if (root / t).is_dir()
            for d in (root / t).iterdir() if d.is_dir()]


def find_run_dir(run_id: str) -> Path | None:
    """The run dir of ``run_id`` under whichever pipeline type folder holds
    it, or None. For callers that know only the id; one that knows the type
    uses ``run_dir_for``. An id that is not a plain name finds nothing."""
    if not is_leaf_name(run_id):
        return None
    root = jobs_root()
    for job_type in PIPELINE_JOB_TYPES:
        d = root / job_type / run_id
        if d.is_dir():
            return d
    return None
