"""
The vault substrate, one module (see #618): the current state of the
user's files and sets, everything the app shows outside the per-job
logs.

Four concerns, four sections:

- SETS MEMBERSHIP — stored in app ``config.json`` (the OG registry)
  beside the file list (``FILE_LIST_KEY``), keyed by the same absolute
  paths.
  ``vault`` = the everything set (every file auto-joins), ``golden`` =
  the curated set (explicit user action only; empty until the
  curation surface exists). Consistency invariant: sets ⊆ file list by
  construction (write-time filter + reconcile).
- JOBS TRACKER — append-ordered registry of pipeline jobs
  (jobs-manifest.json): which jobs covered a file / consolidated a
  set, newest first, and which is current. Run dirs under
  ``jobs/<type>/`` stay the detailed per-job record.
- THE VAULT DIR — ``~/.basevault/vault/`` (env ``BASEVAULT_VAULT_DIR``;
  distinct from ``BASEVAULT_VAULT_ROOT``, the Obsidian export root):
  per-file (``file-<key>/``, found by a ``.source.json`` marker; the key
  is the file's name, `` (2)`` before the suffix for a different file with
  the same name, and every record of the file carries it as ``file_id``)
  and per-set (``set-<id>/``) most-recent
  state, stage artifacts in the job run format so the app loads them
  like a run. Jobs publish here at end of stages, replace-wholesale.
- LIVE PER-SET VECTOR DBS — ``<vault>/set-<id>/vectors.db``, derived
  retrieval indexes, rebuildable duplicates by design. Exclusive
  provenance per row: ``file_id`` XOR ``set_id``, enforced at write.

Concurrency: config.json is also written by the Rust shell — both
sides take an exclusive flock on ``config.json.lock`` around whole-
document read-merge-write (only the ``"sets"`` key mutates here;
every other key rides through byte-identical). The jobs tracker uses
the same discipline on its own lock file.

The legacy files manifest lives at ``engine.files_manifest`` — the
legacy pipeline's internal insertion-order log (prompt-cache
stability), deliberately NOT part of the substrate.
"""
from __future__ import annotations

import dataclasses
import json
import os
import re
import shutil

from engine import stage_layout
import threading
from pathlib import Path

from engine.common.fslock import lock_path_for, posix_file_lock
from engine.rag_vector_store import StoredRecord, VectorStore

# ═══ Sets membership (config.json ``"sets"`` key) ═══════════════════════════

# The everything set: every file auto-joins at ingest — a real set,
# first-class like any other (incl. set-wide consolidation).
VAULT = "vault"

# The curated set. NOTHING joins it by default — curation is an
# explicit user action (the add-to-golden surface comes later); until
# then it stays empty.
GOLDEN = "golden"

# The config key holding the user's loaded files (the registry). Not
# "inputs": releases before the single vault kept their own file list under
# that name, and the single-vault app neither reads nor writes it, so a
# folder left by such a release opens with an empty vault and its old list
# stays as it was. The Rust shell uses the same key (config.rs
# ``FILE_LIST_KEY``) and the page reads and writes it through the shell.
FILE_LIST_KEY = "vault_files"

_sets_lock = threading.Lock()


def _config_path() -> Path:
    override = os.environ.get("BASEVAULT_APP_CONFIG")
    if override:
        return Path(override).expanduser()
    return Path.home() / ".basevault" / "config.json"


def _read(p: Path) -> dict:
    if not p.exists():
        return {}
    try:
        data = json.loads(p.read_text(encoding="utf-8"))
        return data if isinstance(data, dict) else {}
    except (json.JSONDecodeError, ValueError, OSError):
        return {}


def set_exists(set_id: str, path: Path | None = None) -> bool:
    """Whether ``set_id`` is still registered in config.json's sets map.
    Distinct from ``files_in_set(...) == []`` — an EMPTY set exists; a
    DELETED one doesn't. A consolidation whose set was deleted while it
    sat paused/queued cancels itself outright on this check (the same
    rule as file deletion cancelling the file's jobs)."""
    return set_id in _sets_of(_read(path or _config_path()))


def _sets_of(cfg: dict) -> dict[str, list[str]]:
    raw = cfg.get("sets")
    if not isinstance(raw, dict):
        return {}
    out: dict[str, list[str]] = {}
    for k, v in raw.items():
        if isinstance(k, str) and isinstance(v, list):
            out[k] = [p for p in v if isinstance(p, str)]
    return out


def _mutate(fn, path: Path | None = None) -> None:
    """Read-merge-write of config.json mutating ONLY the "sets" key;
    every other key is preserved verbatim. Guarded by flock + atomic
    replace (see module docstring for the Rust-writer caveat)."""
    p = path or _config_path()
    with _sets_lock, posix_file_lock(lock_path_for(p)):
        cfg = _read(p)
        sets = _sets_of(cfg)
        new_sets, mutated = fn(sets)
        if not mutated:
            return
        # Consistency invariant: sets point at the SAME files as the
        # config file list (the registry). Enforced at every write — a
        # member not in the list is dropped, so sets ⊆ file list by
        # construction. Skipped when the config carries no file list
        # (standalone/test stores manage membership alone).
        if isinstance(cfg.get(FILE_LIST_KEY), list):
            registry = {x for x in cfg[FILE_LIST_KEY] if isinstance(x, str)}
            new_sets = {k: [m for m in v if m in registry]
                        for k, v in new_sets.items()}
        cfg["sets"] = {k: v for k, v in new_sets.items()}
        p.parent.mkdir(parents=True, exist_ok=True)
        tmp = p.with_suffix(p.suffix + ".tmp")
        tmp.write_text(json.dumps(cfg, indent=2), encoding="utf-8")
        os.replace(tmp, p)


def add_to_set(paths: list[str], set_id: str,
               path: Path | None = None) -> None:
    if not set_id:
        raise ValueError("set_id must be non-empty")

    def fn(sets: dict[str, list[str]]):
        members = sets.setdefault(set_id, [])
        known = set(members)
        mutated = False
        for fp in paths:
            if fp not in known:
                members.append(fp)
                known.add(fp)
                mutated = True
        return sets, mutated or set_id not in sets

    _mutate(fn, path)


def remove_from_set(paths: list[str], set_id: str,
                    path: Path | None = None) -> None:
    drop = set(paths)

    def fn(sets: dict[str, list[str]]):
        members = sets.get(set_id)
        if members is None:
            return sets, False
        kept = [p for p in members if p not in drop]
        if len(kept) == len(members):
            return sets, False
        sets[set_id] = kept
        return sets, True

    _mutate(fn, path)


def remove_everywhere(file_path: str, path: Path | None = None) -> list[str]:
    """Drop a file from every set (the deletion cascade's membership
    half). Returns the set ids it was removed from."""
    removed: list[str] = []

    def fn(sets: dict[str, list[str]]):
        mutated = False
        for sid, members in sets.items():
            if file_path in members:
                sets[sid] = [p for p in members if p != file_path]
                removed.append(sid)
                mutated = True
        return sets, mutated

    _mutate(fn, path)
    return removed


def reconcile_with_inputs(path: Path | None = None) -> list[str]:
    """Drop set members no longer present in the config file list
    (the registry) (a removal path that bypassed the delete cascade, a
    swallowed delete failure, a hand-edited config). Returns the
    orphaned paths dropped, so the caller can cascade their vector
    rows too. No-op when the config carries no file list."""
    orphans: list[str] = []

    def fn(sets: dict[str, list[str]]):
        # _mutate's write-time filter does the actual dropping; this
        # fn only detects whether anything WILL drop, and records it.
        cfg = _read(path or _config_path())
        if not isinstance(cfg.get(FILE_LIST_KEY), list):
            return sets, False
        registry = {x for x in cfg[FILE_LIST_KEY] if isinstance(x, str)}
        stale = {m for v in sets.values() for m in v if m not in registry}
        orphans.extend(sorted(stale))
        return sets, bool(stale)

    _mutate(fn, path)
    return orphans


def sets_for_file(file_path: str, path: Path | None = None) -> list[str]:
    sets = _sets_of(_read(path or _config_path()))
    return [sid for sid, members in sets.items() if file_path in members]


def files_in_set(set_id: str, path: Path | None = None) -> list[str]:
    return list(_sets_of(_read(path or _config_path())).get(set_id, []))


def all_sets(path: Path | None = None) -> dict[str, list[str]]:
    return _sets_of(_read(path or _config_path()))


def auto_assign_on_ingest(paths: list[str],
                          path: Path | None = None) -> list[str]:
    """Apply default membership for one ingest batch: every path NEW
    to `vault` joins it — and nothing else. `golden` (and any other
    curated set) is never touched here; membership there is an
    explicit user action. Known paths are untouched — re-ingest never
    undoes curation. Returns the paths that joined `vault`."""
    vault_before = files_in_set(VAULT, path)
    new = [p for p in paths if p not in set(vault_before)]
    if not new:
        return []
    add_to_set(new, VAULT, path)
    return list(new)


# ═══ The vault dir: layout + publish ═════════════════════════════════════════

_SOURCE_MARKER = ".source.json"

# Set ids become dir names and UI labels: constrain at the boundary
# rather than sanitize (a sanitized name that collides is worse than
# a rejected one).
_SET_ID_RE = re.compile(r"^[a-z0-9][a-z0-9_-]*$")


def vault_dir() -> Path:
    from engine.common.store_roots import resolve_root
    return resolve_root("BASEVAULT_VAULT_DIR", Path.home() / ".basevault" / "vault")


_FILE_DIR_PREFIX = "file-"


def _read_source(d: Path) -> str | None:
    try:
        return json.loads((d / _SOURCE_MARKER).read_text(
            encoding="utf-8")).get("source_path")
    except (OSError, ValueError):
        return None


def file_key(d: Path) -> str:
    """The key a loaded file's records carry as their ``file_id`` (vector
    rows, ``documents/<key>.md``, chunk ids, fact evidence), for its dir
    ``d``: the dir's name, so unique per file."""
    return d.name[len(_FILE_DIR_PREFIX):]


def holds(keys: set[str], key: str) -> bool:
    """Whether the document key ``key`` is one of ``keys`` or one a file
    keyed by one of them could derive (an archive member, a Day One year)."""
    from engine.replace import _claims
    return any(_claims(key, k, {k}) for k in keys)


def other_keys(d: Path) -> dict[str, str]:
    """The keys the loaded files other than the one in dir ``d`` hold, with
    each one's source: its key, and the keys its published state derives
    (archive members, Day One years). A file's bare name is not one of
    them: two same-name files loaded by an older release both published
    it, and the file it is the key of reloads onto it."""
    from engine.replace import _published_fids
    out: dict[str, str] = {}
    for x in vault_dir().glob(f"{_FILE_DIR_PREFIX}*"):
        if not x.is_dir() or x == d or not (src := _read_source(x)):
            continue
        out[file_key(x)] = src
        for name in ("stages", "stages-new"):
            if (x / name).is_dir():
                for f in _published_fids(x / name):
                    if f != Path(src).name:
                        out.setdefault(f, src)
    return out


def held_keys(but: Path | None = None) -> set[str]:
    """Every document key the loaded files hold, except the file in dir
    ``but``: each one's key and the keys its published state records."""
    from engine.replace import _published_fids
    out: set[str] = set()
    for d in vault_dir().glob(f"{_FILE_DIR_PREFIX}*"):
        if not d.is_dir() or d == but:
            continue
        out.add(file_key(d))
        for name in ("stages", "stages-new"):
            if (d / name).is_dir():
                out.update(_published_fids(d / name))
    return out


def _distinct(sql: str, arg: str) -> set[str]:
    out: set[str] = set()
    for p in sorted(vault_dir().glob("set-*/vectors.db")):
        with VectorStore(p) as store:
            out.update(r[0] for r in store.conn.execute(sql, (arg,)))
    return out


def row_sources(file_id: str) -> set[str]:
    """The sources of the live rows keyed ``file_id``, across every set db
    (rows that name no source, such as facts, aside)."""
    return _distinct("SELECT DISTINCT source_ref FROM records "
                     "WHERE file_id = ? AND source_ref != ''", file_id)


def source_file_ids(source_path: str) -> set[str]:
    """The keys of the live rows whose source is ``source_path``."""
    return _distinct("SELECT DISTINCT file_id FROM records "
                     "WHERE source_ref = ? AND file_id != ''", source_path)


def file_published(source_path: str) -> bool:
    """Whether the file has published ingestion output. Its dir alone says
    nothing: the dir is allocated when its first job starts, before the
    file is read."""
    d = file_state_dir(source_path, create=False)
    return d is not None and any(
        (d / name).is_dir() for name in ("stages", "stages-new"))


def _find_file_dir(root: Path, source_path: str) -> Path | None:
    for d in sorted(root.glob(f"{_FILE_DIR_PREFIX}*")):
        if d.is_dir() and _read_source(d) == source_path:
            return d
    return None


def file_state_dir(source_path: str, create: bool = True) -> Path | None:
    """The per-file dir for `source_path`, found by its ``.source.json``
    marker (stable across republishes). Allocated as ``file-<key>``: the
    first file with a name takes the name as its key, a DIFFERENT file with
    the same name ``<stem> (2)<suffix>``, then ``(3)``, … (the suffix stays
    last, so the keys derived from it keep their form). A key that could
    be, or derive, one another loaded file holds is skipped too. With
    ``create=False`` returns the existing dir or None."""
    source_path = str(Path(source_path).expanduser())
    root = vault_dir()
    d = _find_file_dir(root, source_path)
    if d is not None or not create:
        return d
    # Two same-name files added together allocate in parallel jobs: each
    # must get its own dir, and one file never two.
    with posix_file_lock(root / ".file-dirs.lock"):
        d = _find_file_dir(root, source_path)
        if d is not None:
            return d
        name = Path(source_path).name
        stem, suffix = Path(name).stem, Path(name).suffix
        held = held_keys()
        n = 1
        while True:
            key = name if n == 1 else f"{stem} ({n}){suffix}"
            if holds(held, key) or any(holds({key}, k) for k in held):
                n += 1
                continue
            d = root / f"{_FILE_DIR_PREFIX}{key}"
            try:
                d.mkdir(parents=True)
                break
            except FileExistsError:
                n += 1
        (d / _SOURCE_MARKER).write_text(
            json.dumps({"source_path": source_path}, indent=2),
            encoding="utf-8")
        return d


def set_state_dir(set_id: str) -> Path:
    if not _SET_ID_RE.match(set_id or ""):
        raise ValueError(
            f"invalid set id: {set_id!r} (want {_SET_ID_RE.pattern})")
    d = vault_dir() / f"set-{set_id}"
    d.mkdir(parents=True, exist_ok=True)
    return d


# A replaced file's state, carried into its successor's dir (engine.replace):
# the predecessor's canonical ``stages``, re-keyed. It is only ever read as
# the PREVIOUS version by the incremental lanes, until the successor's own
# full job completes and publishes its first canonical ``stages``.
PRIOR = ".prior"


def prior_state_dir(source_path: str) -> Path | None:
    """The dir whose ``stages/`` is ``source_path``'s previous version: its
    own state dir, or, before its first full job completes, the state a
    replace carried into it. None when the file has no state dir. Only the
    readers of the previous version use this; everything that shows or
    reuses a file's OWN output reads ``file_state_dir`` and never sees a
    carried state."""
    d = file_state_dir(source_path, create=False)
    if d is None:
        return None
    d = Path(d)
    if not (d / "stages").is_dir() and (d / PRIOR / "stages").is_dir():
        return d / PRIOR
    return d


def carried_prior(source_path: str) -> bool:
    """True while ``source_path``'s previous version is a carried state."""
    d = prior_state_dir(source_path)
    return d is not None and d.name == PRIOR


def remove_file_state(source_path: str) -> bool:
    """Delete cascade for a removed file. True if a dir was removed."""
    d = file_state_dir(source_path, create=False)
    if d is None:
        return False
    shutil.rmtree(d, ignore_errors=True)
    return True


def drop_set_state(set_id: str, path: Path | None = None) -> bool:
    """Remove a set's consolidated state: the ``set-<id>/`` vault dir (set-wide
    synthesis stages + the live set ``vectors.db``) and, when the set has no
    members left, its config entry.

    Called from the delete cascade when a set EMPTIES (0 members). With
    single-file consolidation a lone survivor keeps its set-wide layer (it
    re-consolidates over itself); only at 0 members does nothing remain, so
    the derived set-vault is stale and must not outlive its source. Deterministic
    (part of the explicit delete), never a surprise background destroy. Returns
    True if anything was removed."""
    if not _SET_ID_RE.match(set_id or ""):
        # Validate BEFORE building a path for rmtree — the same guard
        # set_state_dir enforces. A malformed id must never resolve to (and
        # destroy) something outside the intended `set-<id>` dir.
        raise ValueError(
            f"invalid set id: {set_id!r} (want {_SET_ID_RE.pattern})")
    removed = False
    d = vault_dir() / f"set-{set_id}"      # NOT set_state_dir (that mkdirs)
    if d.exists():
        shutil.rmtree(d, ignore_errors=True)
        removed = True
    # Drop the config entry only when it EXISTS and is now empty (0 members) —
    # a 1-member set keeps its entry (it still consolidates over the lone file).
    sets = all_sets(path)
    if set_id in sets and not sets[set_id]:
        def _fn(s: dict[str, list[str]]):
            if set_id in s and not s[set_id]:
                del s[set_id]
                return s, True
            return s, False
        _mutate(_fn, path)
        removed = True
    return removed


def _fact_line_is_for(line: str, file_ids: set[str]) -> bool:
    try:
        obj = json.loads(line)
    except ValueError:
        return False
    for ev in obj.get("evidence") or []:
        if isinstance(ev, dict) and ev.get("file_path") in file_ids:
            return True
    return False


def _publish_stages(src_stages: Path, dest: Path,
                    only_file_ids: set[str] | None,
                    include_synthesis: bool,
                    dest_name: str = "stages",
                    owns_synthesis: bool = False,
                    provenance_dirs=None) -> None:
    """Replace ``dest/<dest_name>`` with a filtered copy of ``src_stages``.
    The filtered copy is built into a temp dir and swapped in with two
    renames, so a concurrent reader (the live vault re-fetch on each
    job tick) only ever observes the PRIOR complete tree or the
    NEW one — never a half-built tree mid-copy. This matters for the
    incremental per-stage publish, which rebuilds the tree after
    every phase while the vault view is open. Still rebuilt wholesale
    by the next publish (same recovery model as the live set dbs).

    ``dest_name``: "stages" (the last SUCCESSFUL job's canonical state)
    or "stages-new" (the in-progress job's overlay — promoted into
    ``stages`` by the job's final publish, discarded on cancel).

    ``provenance_dirs`` limits which stage dirs record this run as their
    producer (default: every model-output stage)."""
    out = dest / f".{dest_name}.tmp"
    shutil.rmtree(out, ignore_errors=True)
    out.mkdir(parents=True, exist_ok=True)
    doc_names = ({f"{fid}.md" for fid in only_file_ids}
                 if only_file_ids is not None else None)
    for stage in sorted(p for p in src_stages.iterdir() if p.is_dir()):
        is_pre_entity = stage.name.startswith(stage_layout.PRE_ENTITY_PREFIXES)
        if only_file_ids is not None and not is_pre_entity \
                and not include_synthesis:
            continue
        for f in sorted(stage.rglob("*")):
            if not f.is_file() or f.name.startswith("."):
                continue
            if f.suffix == ".db":
                continue  # live dbs are state, not stage artifacts
            rel = f.relative_to(src_stages)
            if only_file_ids is not None:
                parts = rel.parts
                if parts[:2] == ("00-ingestion", "documents") \
                        and f.name not in doc_names:
                    continue
                if parts[:2] == ("03-extraction", "facts") \
                        and f.suffix == ".jsonl":
                    kept = [l for l in
                            f.read_text(encoding="utf-8").splitlines()
                            if l.strip()
                            and _fact_line_is_for(l, only_file_ids)]
                    if not kept:
                        continue
                    t = out / rel
                    t.parent.mkdir(parents=True, exist_ok=True)
                    t.write_text("".join(k + "\n" for k in kept),
                                 encoding="utf-8")
                    continue
            t = out / rel
            t.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(f, t)
    # Record which models produced each stage, so a later run can tell
    # whether its carry is still valid (engine.produced_by).
    from engine import produced_by
    produced_by.stamp(out, produced_by.run_producers(src_stages.parent),
                      provenance_dirs or tuple(produced_by.STAGES_IN_DIR))

    # The slow filtered copy above landed in the temp dir; swap it in
    # PER TOP-LEVEL STAGE (each an atomic rename pair), replacing only
    # the stages this run produced and leaving the rest standing. A
    # whole-tree swap here wiped the previous full job's extraction/
    # entities/patterns the moment a fast job (which only produces
    # 00-ingestion + 08-embeddings) completed — per spec, the last
    # successful records stay viewable until a NEWER run of that stage
    # replaces them. A concurrent live reader still only ever observes
    # each stage's prior complete tree or its new one.
    final = dest / dest_name
    final.mkdir(parents=True, exist_ok=True)
    prev = dest / f".{dest_name}.prev"
    shutil.rmtree(prev, ignore_errors=True)
    produced = {p.name for p in out.iterdir() if p.is_dir()}
    for stage_dir in sorted(p for p in out.iterdir() if p.is_dir()):
        cur = final / stage_dir.name
        if cur.exists():
            os.replace(cur, prev)
        os.replace(stage_dir, cur)
        shutil.rmtree(prev, ignore_errors=True)
    if owns_synthesis:
        # The full-ingest run owns the per-file synthesis layer. A synthesis
        # stage it did NOT produce — per_file_synthesis off, or a multi-file
        # batch that defers synthesis to consolidation — must not leave a
        # prior run's stage standing stale beside freshly-published facts.
        for syn in (stage_layout.PATTERNS, stage_layout.INSIGHTS,
                    stage_layout.ACTIONS):
            if syn not in produced:
                shutil.rmtree(final / syn, ignore_errors=True)
    shutil.rmtree(out, ignore_errors=True)


def publish_file_state(source_path: str, run_dir: Path,
                       file_ids: set[str],
                       single_file_job: bool,
                       final: bool = True,
                       owns_synthesis: bool = False) -> Path:
    """Publish hook for ingestion jobs: the file's dir gets the job's
    artifacts scoped to it. ``file_ids`` are the document/fact keys
    derived from this source (documents are ``<file_id>.md``; fact
    evidence carries the same key). ``single_file_job`` gates the
    synthesis stages (entities and beyond are batch-level).

    ``owns_synthesis`` (full-ingest runs) prunes stale per-file
    patterns/insights/actions this run didn't produce — so a
    synthesis-off re-ingest doesn't leave a prior run's synthesis
    standing beside fresh facts. A fast run leaves False: it never owns
    the synthesis layer and must not wipe the full job's.

    ``final=False`` (mid-job incremental publish) lands in the
    ``stages-new`` overlay — the last successful ``stages`` stays
    untouched, so a cancel reverts by simply discarding the overlay.
    ``final=True`` (the job completed) rebuilds ``stages`` and drops
    the overlay."""
    d = file_state_dir(source_path)
    _publish_stages(Path(run_dir) / "stages", d,
                    only_file_ids=set(file_ids),
                    include_synthesis=single_file_job,
                    dest_name="stages" if final else "stages-new",
                    owns_synthesis=owns_synthesis)
    if final:
        shutil.rmtree(d / "stages-new", ignore_errors=True)
        # The file now has its own previous version.
        shutil.rmtree(d / PRIOR, ignore_errors=True)
    return d


def publish_set_state(set_id: str, run_dir: Path,
                      final: bool = True) -> Path:
    """Publish hook for consolidation jobs: the set's dir gets the
    whole job output (pre-entity copies included). ``final`` as in
    :func:`publish_file_state` — mid-job publishes land in the
    ``stages-new`` overlay, the completion publish promotes."""
    from engine.produced_by import SYNTHESIS_DIRS
    d = set_state_dir(set_id)
    # The set's extraction is a copy of its members' facts, which this run
    # did not produce: only its synthesis records a producer.
    _publish_stages(Path(run_dir) / "stages", d,
                    only_file_ids=None, include_synthesis=True,
                    dest_name="stages" if final else "stages-new",
                    provenance_dirs=SYNTHESIS_DIRS)
    if final:
        shutil.rmtree(d / "stages-new", ignore_errors=True)
    return d


def discard_new_file_state(source_path: str) -> bool:
    """Cancel-revert for an ingestion job: drop the file's in-progress
    ``stages-new`` overlay — the last successful ``stages`` (untouched
    by mid-job publishes) IS the reverted state. True if removed."""
    d = file_state_dir(source_path, create=False)
    if d is None or not (d / "stages-new").exists():
        return False
    shutil.rmtree(d / "stages-new", ignore_errors=True)
    return True


def discard_new_set_state(set_id: str) -> bool:
    """Cancel-revert for a consolidation job: drop the set's in-progress
    ``stages-new`` overlay. True if removed."""
    d = vault_dir() / f"set-{set_id}"
    if not (d / "stages-new").exists():
        return False
    shutil.rmtree(d / "stages-new", ignore_errors=True)
    return True


# ═══ Live per-set vector DBs (<vault>/set-<id>/vectors.db) ═══════════════════
#
# Job-dir vector DBs stay the immutable per-job record; these are
# DUPLICATES BY DESIGN: rebuildable at any time (a set db is the union
# of its member files' current rows), never the source of truth.
# ``vault`` is a real set every file joins at import, so its db is the
# everything index — reuse lookups and drafts chat query it; no
# per-file dbs are needed.
#
# Propagation is deterministic row copying, no LLM: when a file's
# embeddings are (re)built, ``propagate_file`` replaces that file's
# rows in EVERY set db the file belongs to. Membership changes ride
# the same primitives (assign → replace-in, unassign → remove-from).
#
# Exclusive provenance is enforced here at write time: rows arriving
# through the per-file path must carry ``file_id`` and no ``set_id``;
# consolidation rows are set_id-only.


def set_db_path(set_id: str) -> Path:
    """``<vault>/set-<id>/vectors.db`` — the only set-db location."""
    return set_state_dir(set_id) / "vectors.db"


def replace_file_rows(
    set_id: str,
    file_id: str,
    records: list[StoredRecord],
    vectors: list[list[float]],
    dim: int,
) -> None:
    """Idempotently replace `file_id`'s rows in one set db: delete
    what's there, insert the current rows. Enforces exclusive
    provenance — every record must be file-derived (its file_id, no
    set_id)."""
    if not file_id:
        raise ValueError("file_id must be non-empty")
    for r in records:
        if r.file_id != file_id or r.set_id:
            raise ValueError(
                "per-file propagation requires file-derived rows: "
                f"got file_id={r.file_id!r} set_id={r.set_id!r} for "
                f"{r.kind}/{r.record_id} (expected file_id={file_id!r}, no set_id)"
            )
    # A set numbers its items on its own pages (``stamp_set_numbers`` at
    # each consolidation); the file's own number would be wrong here.
    records = [_without_number(r) for r in records]
    with VectorStore(set_db_path(set_id), dim=dim) as store:
        store.delete_file_rows(file_id)
        store.add(records, vectors)


def _without_number(r: StoredRecord) -> StoredRecord:
    if "number" not in r.extra and "numbers" not in r.extra:
        return r
    return dataclasses.replace(
        r, extra={k: v for k, v in r.extra.items() if k not in ("number", "numbers")})


def propagate_file(
    file_id: str,
    records: list[StoredRecord],
    vectors: list[list[float]],
    dim: int,
    set_ids: list[str] | None = None,
) -> list[str]:
    """Replace `file_id`'s rows in the given sets' dbs (the caller
    resolves membership — config-backed sets are keyed by source
    path, while rows are keyed by file_id, so the mapping lives where
    both are known). Always includes ``vault`` — every file joins the
    everything set. Returns the set ids written."""
    targets = set(set_ids or []) | {VAULT}
    for set_id in sorted(targets):
        replace_file_rows(set_id, file_id, records, vectors, dim)
    return sorted(targets)


def remove_file(
    file_id: str,
    set_id: str | None = None,
    dim: int | None = None,
) -> int:
    """Delete `file_id`'s rows from one set db (unassign) or from all
    set dbs on disk (file deletion cascade). Returns rows removed.
    Missing dbs are a no-op — derived indexes may not exist yet."""
    if set_id is not None:
        paths = [set_db_path(set_id)]
    else:
        paths = sorted(vault_dir().glob("set-*/vectors.db"))
    removed = 0
    for p in paths:
        if not p.exists():
            continue
        kwargs = {"dim": dim} if dim is not None else {}
        with VectorStore(p, **kwargs) as store:
            removed += store.delete_file_rows(file_id)
    return removed


def wipe_set_kind(set_id: str, kind: str, dim: int | None = None) -> int:
    """Delete every row of `kind` from one set db — the consolidation
    semantic: per-file entity rows are superseded wholesale by the
    set-wide entities. Missing db → 0 (nothing to wipe)."""
    p = set_db_path(set_id)
    if not p.exists():
        return 0
    kwargs = {"dim": dim} if dim is not None else {}
    with VectorStore(p, **kwargs) as store:
        rowids = [r for (r,) in store.conn.execute(
            "SELECT rowid FROM records WHERE kind = ?", (kind,),
        ).fetchall()]
        for rid in rowids:
            store.conn.execute("DELETE FROM vectors WHERE rowid = ?", (rid,))
        store.conn.execute("DELETE FROM records WHERE kind = ?", (kind,))
        store.conn.commit()
    return len(rowids)


def stamp_set_numbers(set_id: str, numbers: dict, dim: int | None = None) -> int:
    """Give every fact, pattern, insight and action row in one set db the
    number its item has on the set's pages now (``item_numbers``), and
    clear it from rows whose item isn't shown there. Rewrites row
    metadata only: vectors stay as they are. Returns rows changed."""
    from engine.item_numbers import ITEM_KINDS, fact_pages, record_number_key

    p = set_db_path(set_id)
    if not p.exists():
        return 0
    kwargs = {"dim": dim} if dim is not None else {}
    changed = 0
    pages = fact_pages(numbers)
    with VectorStore(p, **kwargs) as store:
        conn = store.conn
        # Take the write lock before reading, so no other writer can
        # replace a row (and hand its rowid to a new one) between the
        # read and the update. The update also changes only ``number``
        # (and a fact's ``numbers``, its number on each of its pages), and
        # only while the row still holds the item it was read as.
        conn.execute("BEGIN IMMEDIATE")
        try:
            marks = ",".join("?" * len(ITEM_KINDS))
            rows = conn.execute(
                f"SELECT rowid, kind, topic, extra_json FROM records "
                f"WHERE kind IN ({marks})", ITEM_KINDS,
            ).fetchall()
            for rowid, kind, topic, extra_json in rows:
                extra = json.loads(extra_json or "{}")
                key = record_number_key(
                    StoredRecord(kind=kind, record_id="", text="", topic=topic,
                                 extra=extra))
                n = numbers.get(key)
                m = pages.get(key[2]) if key and kind == "fact" else None
                if extra.get("number") == n and extra.get("numbers") == m:
                    continue
                expr = "json_remove(extra_json, '$.number', '$.numbers')"
                params: list = []
                if n is not None:
                    expr = f"json_set({expr}, '$.number', ?)"
                    params.append(n)
                if m:
                    expr = f"json_set({expr}, '$.numbers', json(?))"
                    params.append(json.dumps(m, ensure_ascii=False))
                cur = conn.execute(
                    f"UPDATE records SET extra_json = {expr} "
                    f"WHERE rowid = ? AND kind = ? "
                    f"AND json_extract(extra_json, '$.{kind}_id') IS ?",
                    params + [rowid, kind, key[2] if key else None])
                changed += cur.rowcount
            conn.commit()
        except BaseException:
            conn.rollback()
            raise
    return changed


def set_has_kind(set_id: str, kind: str) -> bool:
    """True if the set db holds any row of `kind`. Missing db → False."""
    p = set_db_path(set_id)
    if not p.exists():
        return False
    with VectorStore(p) as store:
        row = store.conn.execute(
            "SELECT 1 FROM records WHERE kind = ? LIMIT 1", (kind,),
        ).fetchone()
    return row is not None


def demote_set_keep_chats(set_id: str) -> bool:
    """Below-gate demotion that PRESERVES chat rows (#1181).

    The vault set holds three row classes: per-file rows, set-wide
    (consolidation) rows, and chat rows. Chat rows have no per-file source
    to rebuild from, so — unlike ``drop_set_state`` which ``rmtree``s the
    whole ``set-<id>/`` dir — this drops only the set-WIDE layer (the
    ``set_id``-tagged rows and the synthesis stage dirs) and KEEPS the
    set's ``vectors.db``. Remaining files' per-file rows and every
    conversation's chat rows survive, so the set stays queryable and
    sticks around for chats even at 0 files. The deleted file's own
    per-file rows are already gone (``remove_file`` ran first in the
    cascade). Returns True if the set state existed."""
    if not _SET_ID_RE.match(set_id or ""):
        raise ValueError(
            f"invalid set id: {set_id!r} (want {_SET_ID_RE.pattern})")
    d = vault_dir() / f"set-{set_id}"
    if not d.exists():
        return False
    # Drop the now-stale set-wide synthesis stages; keep the db beside them.
    stages = d / "stages"
    if stages.exists():
        shutil.rmtree(stages, ignore_errors=True)
    # Drop the set-wide (consolidation) rows; per-file + chat rows stay.
    wipe_set_provenance(set_id)
    return True


def wipe_set_provenance(set_id: str, dim: int | None = None) -> int:
    """Delete every SET-derived row (set_id-tagged; file rows stay)
    from one set db. Each consolidation regenerates the entire
    set-wide layer, so its predecessor's rows are stale wholesale —
    without this, set-wide patterns/insights/actions accumulate
    across consolidations. Missing db → 0."""
    p = set_db_path(set_id)
    if not p.exists():
        return 0
    kwargs = {"dim": dim} if dim is not None else {}
    with VectorStore(p, **kwargs) as store:
        rowids = [r for (r,) in store.conn.execute(
            "SELECT rowid FROM records WHERE set_id = ?", (set_id,),
        ).fetchall()]
        for rid in rowids:
            store.conn.execute("DELETE FROM vectors WHERE rowid = ?", (rid,))
        store.conn.execute("DELETE FROM records WHERE set_id = ?", (set_id,))
        store.conn.commit()
    return len(rowids)


def add_set_records(
    set_id: str,
    records: list[StoredRecord],
    vectors: list[list[float]],
    dim: int,
) -> None:
    """Insert set-derived rows into one set db. Exclusive provenance
    enforced: every record must carry this set_id and NO file_id."""
    for r in records:
        if r.set_id != set_id or r.file_id:
            raise ValueError(
                "set-derived rows require set_id and no file_id: got "
                f"set_id={r.set_id!r} file_id={r.file_id!r} for "
                f"{r.kind}/{r.record_id}"
            )
    with VectorStore(set_db_path(set_id), dim=dim) as store:
        store.add(records, vectors)
