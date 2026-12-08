"""Replace a loaded file A with a newer version of itself, B.

B is loaded as an ordinary new file whose previous version is A's last
completed state, re-keyed to B's names (``prepare``): A's canonical
``stages`` are copied, field by field by schema, into B's vault dir as
``vault.PRIOR``, which only the previous-version readers
(``vault.prior_state_dir``) see. B's own fast and full jobs then diff it
against that prior like an edit, so only what changed is extracted again.

A stays an ordinary loaded file, fully searchable, until B's full job has
completed; then ``finish`` gives B A's set memberships and removes A
through the existing delete cascade. Until then both files answer, and a
set holding both does not consolidate (``consolidation_held``).

A B named like A, or like any other loaded file, is refused.

A's source file is never touched; neither is anything outside the vault
dir.
"""
from __future__ import annotations

import json
import os
import shutil
import uuid
from pathlib import Path

# In B's vault dir while B replaces A: {"old": A}. Removed when A is
# removed; B's whole dir goes when B is.
MARKER = ".replacing.json"
# Attempts at a consistent copy of A's state before giving up.
_COPY_TRIES = 3


# ── re-key ─────────────────────────────────────────────────────────────────


def successor_file_ids(old_fids: list[str], old_name: str,
                       new_name: str) -> dict[str, str]:
    """Map each document key minted from ``old_name`` to the key the
    same document gets under ``new_name`` (each a file's key,
    ``vault.file_key``). Keys are minted by ingestion as the file's key,
    ``<key>::<inner path>`` (archives), or the per-year Day One form; any
    key not derivable from the old one is left out (its document then
    ingests as new — cost, never a wrong carry)."""
    from engine.phases.ingestion import _split_dayone_file_id
    out: dict[str, str] = {}
    for fid in old_fids:
        if fid == old_name:
            out[fid] = new_name
        elif fid.startswith(old_name + "::"):
            out[fid] = new_name + fid[len(old_name):]
        else:
            stem, dot, ext = old_name.rpartition(".")
            if dot and fid.startswith(stem + "-") and fid.endswith("." + ext):
                year = fid[len(stem) + 1:len(fid) - len(ext) - 1]
                if _split_dayone_file_id(old_name, year) == fid:
                    out[fid] = _split_dayone_file_id(new_name, year)
    return out


class _Rekey:
    """Maps identity values from A's to B's: document keys, ids derived
    from them (``<key>::split_NN`` …), and the source path. Values that
    are none of these pass through unchanged."""

    def __init__(self, fids: dict[str, str], old_src: str, new_src: str,
                 old_title: str, new_title: str):
        self.fids = fids
        self._by_len = sorted(fids, key=len, reverse=True)
        self.old_src, self.new_src = old_src, new_src
        self.old_title, self.new_title = old_title, new_title

    def id(self, v):
        if not isinstance(v, str):
            return v
        if v in self.fids:
            return self.fids[v]
        for k in self._by_len:
            if v.startswith(k + "::"):
                return self.fids[k] + v[len(k):]
        return v

    def chunk_id(self, v):
        """``<key>@<offset>`` record ids of chunk rows."""
        if not isinstance(v, str) or "@" not in v:
            return self.id(v)
        k, _, off = v.rpartition("@")
        return f"{self.id(k)}@{off}"

    def src(self, v):
        return self.new_src if v == self.old_src else v

    def title(self, v):
        return self.new_title if v == self.old_title else v


def _set(obj: dict, key: str, fn) -> None:
    if isinstance(obj, dict) and key in obj:
        obj[key] = fn(obj[key])


def _each(obj, key: str):
    v = obj.get(key) if isinstance(obj, dict) else None
    return [x for x in v if isinstance(x, dict)] if isinstance(v, list) else []


# Identity-bearing fields of each canonical stage artifact, by schema. Any
# artifact or field not listed is copied verbatim: document text, fact
# summaries and quotes never change, even when they mention the file's own
# name. An identity field missed here only costs re-extraction (the diff
# finds no prior for that key), never a wrong carry.
def _rk_ingestion_documents(d: dict, r: _Rekey) -> None:
    for doc in _each(d, "documents"):
        _set(doc, "id", r.id)
        _set(doc, "file_id", r.id)
        _set(doc, "source_path", r.src)
        _set(doc, "title", r.title)


def _rk_splitter(d: dict, r: _Rekey) -> None:
    for s in _each(d, "splits"):
        _set(s, "id", r.id)
        _set(s, "split_of", r.id)
        _set(s, "file_id", r.id)
        _set(s, "source_path", r.src)
    for s in _each(d, "report"):
        _set(s, "id", r.id)
    chunks = d.get("chunks")
    if isinstance(chunks, dict):
        d["chunks"] = {r.id(k): v for k, v in chunks.items()}
        for rows in d["chunks"].values():
            for c in rows if isinstance(rows, list) else []:
                _set(c, "split_id", r.id)
    for key in ("documents_diff", "splits_diff"):
        if isinstance(d.get(key), dict):
            d[key] = {r.id(k): v for k, v in d[key].items()}


def _rk_timeprop(d: dict, r: _Rekey) -> None:
    for s in _each(d, "splits"):
        _set(s, "split_id", r.id)


def _rk_extract_calls(d: dict, r: _Rekey) -> None:
    for c in _each(d, "calls"):
        _set(c, "source_file", r.id)
        _set(c, "split_id", r.id)
        for s in _each(c, "split_summaries"):
            _set(s, "id", r.id)


def _rk_fact(d: dict, r: _Rekey) -> None:
    for ev in _each(d, "evidence"):
        _set(ev, "file_path", r.id)
        _set(ev, "ref", r.id)


_JSON_SCHEMAS = {
    ("00-ingestion", "phase_1_marker.json"): _rk_ingestion_documents,
    ("00-ingestion", "phase_3_marker.json"): _rk_splitter,
    ("02-timeprop", "phase_1_marker.json"): _rk_timeprop,
    ("03-extraction", "phase_1_marker.json"): _rk_extract_calls,
}


def _rekey_tree(src: Path, dst: Path, r: _Rekey) -> None:
    """Copy one ``stages`` tree into ``dst`` with identity fields
    re-keyed. A vector store is copied as is: its vectors are reused by a
    content key, never by document key."""
    for f in sorted(src.rglob("*")):
        if not f.is_file():
            continue
        rel = f.relative_to(src)
        parts = rel.parts
        out = dst / rel
        if parts[1:2] == ("documents",) and f.suffix == ".md" \
                and len(parts) == 3:
            out = out.with_name(r.id(f.name[:-3]) + ".md")
        out.parent.mkdir(parents=True, exist_ok=True)
        schema = _JSON_SCHEMAS.get((parts[0], parts[-1])) \
            if len(parts) == 2 else None
        if schema is not None:
            data = json.loads(f.read_text(encoding="utf-8"))
            schema(data, r)
            out.write_text(json.dumps(data, indent=1), encoding="utf-8")
        elif parts[:2] == ("03-extraction", "facts") and f.suffix == ".jsonl":
            lines = []
            for line in f.read_text(encoding="utf-8").splitlines():
                if not line.strip():
                    continue
                obj = json.loads(line)
                _rk_fact(obj, r)
                lines.append(json.dumps(obj, ensure_ascii=False))
            out.write_text("".join(x + "\n" for x in lines), encoding="utf-8")
        else:
            shutil.copy2(f, out)


def _published_fids(stages: Path) -> list[str]:
    try:
        data = json.loads((stages / "00-ingestion" / "phase_1_marker.json")
                          .read_text(encoding="utf-8"))
        fids = [d.get("file_id") for d in data.get("documents") or []]
    except (OSError, ValueError):
        fids = []
    fids = [f for f in fids if isinstance(f, str) and f]
    if not fids:
        docs = stages / "00-ingestion" / "documents"
        fids = [p.name[:-3] for p in docs.glob("*.md")] if docs.is_dir() else []
    return sorted(set(fids))


# ── a consistent copy ──────────────────────────────────────────────────────

def _fingerprint(stages: Path) -> tuple:
    """Identity of each top-level stage dir. A publish replaces a stage
    dir by rename (``vault._publish_stages``), so any publish landing
    between two fingerprints changes this one."""
    out = []
    for p in sorted(stages.iterdir()):
        st = p.stat()
        out.append((p.name, st.st_ino, st.st_mtime_ns))
    return tuple(out)


def _carry(stages: Path, dst: Path, r: _Rekey) -> None:
    """Copy A's ``stages`` into ``dst/stages``, re-keyed, from ONE
    published version. The tree is swapped a stage dir at a time, so a
    copy that a late publish of A lands in could pair one version's
    splits with the next one's facts, and the carry would then place
    facts at offsets that do not hold their quotes. Such a copy is
    discarded and taken again."""
    for _ in range(_COPY_TRIES):
        shutil.rmtree(dst, ignore_errors=True)
        try:
            before = _fingerprint(stages)
            _rekey_tree(stages, dst / "stages", r)
            if _fingerprint(stages) == before:
                return
        except (OSError, ValueError):
            pass
    shutil.rmtree(dst, ignore_errors=True)
    raise Refused(f"{Path(r.old_src).name} is still loading; "
                  f"try again when it has finished")


# ── replace ────────────────────────────────────────────────────────────────

class Refused(ValueError):
    """The replacement was refused; nothing was written. ``code`` names a
    refusal after which B may still be loaded from scratch in A's place
    (B's own keys are free): "same_name" (B shares A's keys) or
    "not_finished" (A has no completed state to carry)."""

    def __init__(self, msg: str, code: str | None = None):
        super().__init__(msg)
        self.code = code


def _dirs_by_source() -> dict[str, Path]:
    """Each loaded file's vault dir, by source path, from one listing
    (``vault.file_state_dir`` lists the vault once per call)."""
    from engine import vault
    out: dict[str, Path] = {}
    for d in sorted(vault.vault_dir().glob("file-*")):
        src = vault._read_source(d) if d.is_dir() else None
        if src and src not in out:
            out[src] = d
    return out


def _occupied_keys(inputs, dirs: dict[str, Path]) -> set[str]:
    """Every document key a loaded file owns or will own: its name, and
    the keys its published state records (archive members, Day One
    years). A included: it stays loaded beside B, then is deleted by key."""
    out: set[str] = set()
    for src in inputs:
        out.add(Path(src).name)
        d = dirs.get(src)
        for name in ("stages", "stages-new"):
            if d is not None and (d / name).is_dir():
                out.update(_published_fids(d / name))
    return out


def _claims(key: str, b: str, claimed: set[str]) -> bool:
    """Whether the document key ``key`` is, or could become, one of B's:
    a key B carries, B's own name, an archive member of B, or, for a JSON
    export, a Day One year of B (``<stem>-<year>.json``; which years B
    will hold is unknown until it is read, so any is refused)."""
    if key in claimed or key.startswith(b + "::"):
        return True
    stem, dot, ext = b.rpartition(".")
    # The parser takes any case of ".json" and keeps it in the year key.
    if ext.lower() != "json" or not key.startswith(stem + "-") \
            or not key.endswith("." + ext):
        return False
    year = key[len(stem) + 1:len(key) - len(ext) - 1]
    return year.isdigit() or year == "undated"


def _marker(d: Path | None) -> dict | None:
    if d is None:
        return None
    try:
        m = json.loads((d / MARKER).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    return m if isinstance(m, dict) and isinstance(m.get("old"), str) else None


def pending() -> list[dict]:
    """Every replacement under way: ``{"old", "new", "done"}``. ``done``
    once B's own full job has completed (B has canonical ``stages``),
    when ``finish`` may run."""
    from engine import vault
    out = []
    for d in sorted(vault.vault_dir().glob("file-*")):
        m = _marker(d) if d.is_dir() else None
        src = vault._read_source(d) if m else None
        if m and src:
            out.append({"old": m["old"], "new": src,
                        "done": (d / "stages").is_dir()})
    return out


def consolidation_held(members) -> bool:
    """A set holding both A and its pending successor B would consolidate
    over both versions' facts; it waits until A is removed."""
    members = set(members)
    return any(p["old"] in members and p["new"] in members
               for p in pending())


def check(old: str, new: str, inputs: list[str],
          dirs: dict[str, Path] | None = None) -> Path:
    """Whether B could replace A, given the loaded files ``inputs``;
    writes nothing. Raises ``Refused`` as ``prepare`` would; otherwise
    returns A's completed ``stages``."""
    from engine import vault
    if dirs is None:
        dirs = _dirs_by_source()
    a, b = Path(old).name, Path(new).name
    if old not in inputs:
        raise Refused(f"{a} is not loaded")
    if new in inputs or new == old:
        raise Refused(f"{b} is already loaded")
    if not Path(new).is_file():
        raise Refused(f"{b} cannot be read")
    if any(p["old"] == old for p in pending()):
        raise Refused(f"{a} is already reloading from another file")
    # B is not offered as a successor when its name is one another loaded
    # file's documents use. Checked first: the two refusals below let the
    # caller load B from scratch in A's place instead.
    taken = "a loaded file already uses the name {} for its documents"
    if any(_claims(k, b, {b}) for k in _occupied_keys(
            [x for x in inputs if x != old], dirs)):
        raise Refused(taken.format(b))
    # Nor with A, which stays loaded beside B; and A's work can only be
    # carried once A has completed state.
    if a == b:
        raise Refused(f"{b} has the same name as {a}; remove {a} first, "
                      f"then add {b}", code="same_name")
    a_dir = dirs.get(old)
    stages = a_dir / "stages" if a_dir else None
    if stages is None or not stages.is_dir():
        raise Refused(f"{a} has not finished loading yet", code="not_finished")
    fids = successor_file_ids(_published_fids(stages), vault.file_key(a_dir), b)
    claimed = {b} | set(fids.values())
    if any(_claims(k, b, claimed) for k in _occupied_keys(inputs, dirs)):
        raise Refused(taken.format(b))
    return stages


def prepare(old: str, new: str) -> dict:
    """Carry A's last completed state into B's vault dir as B's previous
    version. The caller then loads B. Refuses, writing nothing, when A is
    not loaded or has no completed state, B is loaded already, A is already
    being replaced, or B's name is A's or another loaded file's
    (``check``)."""
    from engine import vault
    old = str(Path(old).expanduser())
    new = str(Path(new).expanduser())
    inputs = [x for x in vault._read(vault._config_path()).get(vault.FILE_LIST_KEY) or []
              if isinstance(x, str)]
    stages = check(old, new, inputs)
    # Any state B has is left over from an earlier attempt: B is not
    # loaded. B's dir is allocated first: its name is the key A's
    # documents are re-keyed to.
    stale = vault.file_state_dir(new, create=False)
    if stale is not None:
        shutil.rmtree(stale)
    b_dir = vault.file_state_dir(new)
    fids = successor_file_ids(_published_fids(stages),
                              vault.file_key(stages.parent),
                              vault.file_key(b_dir))
    r = _Rekey(fids, old, new, Path(old).stem, Path(new).stem)
    tmp = vault.vault_dir() / f".replace-{uuid.uuid4().hex}"
    try:
        _carry(stages, tmp, r)
        os.replace(tmp, b_dir / vault.PRIOR)
    except BaseException:
        shutil.rmtree(b_dir, ignore_errors=True)
        raise
    finally:
        shutil.rmtree(tmp, ignore_errors=True)
    m = b_dir / (MARKER + ".tmp")
    m.write_text(json.dumps({"old": old}), encoding="utf-8")
    os.replace(m, b_dir / MARKER)
    return {"stage": "done", "old": old, "new": new, "carried": len(fids)}


def forget_predecessor(old: str) -> None:
    """A was removed: whatever was replacing it is now an ordinary file."""
    from engine import vault
    for p in pending():
        if p["old"] == old:
            d = vault.file_state_dir(p["new"], create=False)
            if d is not None:
                (d / MARKER).unlink(missing_ok=True)


def finish(old: str, new: str) -> dict:
    """B's full job has completed: B joins every set A is in, then A is
    removed through the delete cascade (rows, membership, state). The
    caller cancels A's jobs first, drops A from the inputs list after,
    and runs the consolidation check last."""
    from engine import vault
    from engine.jobs.ingestion_fast_job_driver import delete_file
    d = vault.file_state_dir(new, create=False)
    m = _marker(d)
    if m is None or m["old"] != old:
        return {"stage": "done", "finished": False}
    if not (d / "stages").is_dir():
        raise Refused(f"{Path(new).name} has not finished loading")
    for sid in vault.sets_for_file(old):
        vault.add_to_set([new], sid)
    out = delete_file(old)
    return {"stage": "done", "finished": True, "deleted": out}


# ── detection: is an added file a newer version of a loaded one? ──────────
# Content decides, never the name, and no model is called. An added file B
# is parsed as its fast job would publish it and compared with each loaded
# file A's published text (the text Reload's own diff reads).

# A's text is cut into windows that must each reappear verbatim, in order,
# in B; one edit costs about one window. At 2,000 characters a journal
# edited in one entry of five kept only 67%; at 500 it keeps 92%.
_WINDOW = 500
# Ask only when at least this share of A is unchanged in B. Calibrated on
# the synthetic families in test_newer_version.py, where successors edited
# in up to one entry of five keep >= 0.92 and every pair that must not be
# asked about scores <= 0.63 or fails the direction rule. A wrong "Reload" drops A's entries that B lacks,
# so on doubt the file is added separately.
MIN_UNCHANGED = 0.85
# "Moves forward": at least as much of A is in B as of B in A, give or
# take this much, so a file with only corrections (equal both ways) is a
# newer version. Older snapshots and cut-off exports sit 0.1 or more on
# the other side, except ones barely shorter than A: see _adds_nothing.
_DIRECTION_SLACK = 0.02
# Below this A is too small to tell a successor from a file that shares a
# short header with it.
MIN_PREDECESSOR_CHARS = 2000
# The screen: B's lines are indexed once by their first characters; a
# loaded file is compared in full only when one of a few line starts
# sampled from its published text is among them. Lines shorter than
# _MIN_KEY_LINE (dates, list items) are too common to say anything.
_KEY_CHARS = 64
_MIN_KEY_LINE = 32
_SAMPLES = 3
_SAMPLE_BYTES = 4096


def _unchanged(old: str, new: str) -> int:
    """Characters of ``old`` found verbatim, in order and without
    overlap, in ``new`` (500-character windows)."""
    from engine.incremental import classify_prior_splits
    if not old or not new:
        return 0
    windows = [{"id": f"w{i}", "origin_char": i,
                "content_len": min(_WINDOW, len(old) - i)}
               for i in range(0, len(old), _WINDOW)]
    carried, _ = classify_prior_splits(windows, old, new)
    return sum(c["old_len"] for c in carried)


def _adds_nothing(old: str, new: str) -> bool:
    """Whether every line of ``new`` is a line of ``old``, in order: a B
    made only by removing from A (a cut-off export, entries dropped
    anywhere), never newer however close. Blank lines and edge spaces
    don't count; B's first and last lines may be cut mid-line (a B of
    one line, at both ends). This also
    passes over a newer version whose only change is deletions: a missed
    question, while offering one by mistake would drop A's entries."""
    olds = iter(ln.strip() for ln in old.split("\n") if ln.strip())
    news = [ln.strip() for ln in new.split("\n") if ln.strip()]
    if len(news) == 1:  # first and last at once: cut at both ends
        return any(news[0] in o for o in olds)
    last = len(news) - 1
    for i, line in enumerate(news):
        for o in olds:
            if (o == line or (i == 0 and o.endswith(line))
                    or (i == last and o.startswith(line))):
                break
        else:
            return False
    return True


def _line_keys(text: str) -> set[str]:
    return {ln[:_KEY_CHARS] for ln in text.split("\n")
            if len(ln) >= _MIN_KEY_LINE}


def _published_docs(d: Path | None) -> list[Path]:
    """A loaded file's last completed documents, in document-key order:
    empty while it has not finished loading."""
    docs = d / "stages" / "00-ingestion" / "documents" if d else None
    return sorted(docs.glob("*.md")) if docs and docs.is_dir() else []


def _sampled_keys(docs: list[Path], total: int) -> set[str]:
    """Line starts from a few places spread over A's published text,
    without reading all of it."""
    keys: set[str] = set()
    sizes = [(p, p.stat().st_size) for p in docs]
    for k in range(_SAMPLES):
        at = total * k // _SAMPLES
        for p, size in sizes:
            if at < size:
                with p.open("rb") as f:
                    f.seek(max(0, min(at, size - _SAMPLE_BYTES)))
                    chunk = f.read(_SAMPLE_BYTES).decode("utf-8", "ignore")
                # The first and last lines may be cut by the sample.
                keys |= _line_keys("\n".join(chunk.split("\n")[1:-1]))
                break
            at -= size
    return keys


def incoming_text(path: str) -> str:
    """The text an added file will publish: the same deterministic parse
    and per-document merge the fast job writes, in document-key order.
    Only text formats: a file that needs a model to read (images) or is
    not text (PDFs, archives) is never compared."""
    from engine.phases.ingestion import _TEXT_EXTS, _merge_documents, ingest
    if Path(path).suffix.lower() not in _TEXT_EXTS:
        return ""
    try:
        docs = ingest(path)
    except Exception:  # unreadable: nothing to compare, it is added
        return ""
    by_fid: dict[str, list] = {}
    for d in docs:
        by_fid.setdefault(d.file_id or d.id, []).append(d)
    return "".join(_merge_documents(by_fid[f]) for f in sorted(by_fid))


def newer_versions(paths: list[str], loaded: list[str]) -> dict:
    """For each added file, whether it is a loaded file again or a newer
    version of one: ``{path: {"same": A}}`` or ``{path: {"of": A,
    "unchanged": share}}``; files that are neither are left out.

    B is a newer version of A when at least ``MIN_UNCHANGED`` of A's text
    is unchanged in B, the match runs forward (B adds something A lacks,
    and about as much of A is in B as of B in A, so an older snapshot or a
    cut-off export is not offered), both have the same extension, and B
    could replace A once the rest of the batch is added (``check``). Of
    the loaded files that qualify, the one with the most text unchanged in
    B that B could replace is named. Only loaded files are candidates; two
    added files naming the same A are both left out. The same text again
    is "same" at any size."""
    loaded = [str(Path(p).expanduser()) for p in loaded]
    dirs = _dirs_by_source()
    docs = {a: _published_docs(dirs.get(a)) for a in loaded}
    sizes = {a: sum(p.stat().st_size for p in ds) for a, ds in docs.items()}
    texts: dict[str, str] = {}
    samples: dict[str, set[str]] = {}

    def sampled_of(a: str) -> set[str]:
        if a not in samples:
            samples[a] = _sampled_keys(docs[a], sizes[a])
        return samples[a]

    def text_of(a: str) -> str:
        if a not in texts:
            texts[a] = "".join(p.read_text(encoding="utf-8")
                               for p in docs[a])
        return texts[a]

    out: dict[str, dict] = {}
    for path in paths:
        new = incoming_text(path)
        if not new:
            continue
        keys, nbytes = _line_keys(new), len(new.encode("utf-8"))
        kind = Path(path).suffix.lower()
        # The rest of the batch is added at once, so it counts as loaded
        # for whether B's name is free when the person answers.
        after_add = loaded + [p for p in paths if p != path]
        same, found = None, []
        for a in loaded:
            if a == path or Path(a).suffix.lower() != kind or not sizes[a]:
                continue
            # The same text again, at any size: costs a read only when the
            # sizes agree.
            if sizes[a] == nbytes and text_of(a) == new:
                same = a
                break
            # Screen on what costs no reading of A's text: A's size (B
            # holding most of A is at least most of A's size; bytes, so
            # with some slack), then a few of A's line starts found in B.
            # A sample with no long lines can't screen: A is compared.
            if sizes[a] < MIN_PREDECESSOR_CHARS or nbytes < 0.8 * sizes[a]:
                continue
            sampled = sampled_of(a)
            if sampled and not keys & sampled:
                continue
            old = text_of(a)
            a_in_b = _unchanged(old, new)
            share = a_in_b / len(old)
            if share < MIN_UNCHANGED:
                continue
            b_in_a = _unchanged(new, old)
            if (share >= b_in_a / len(new) - _DIRECTION_SLACK
                    and not _adds_nothing(old, new)):
                found.append((a_in_b, share, a))
        if same:
            out[path] = {"same": same}
            continue
        # The most unchanged text first; the first that B could replace.
        for _, share, a in sorted(found, key=lambda f: -f[0]):
            try:
                check(a, path, after_add, dirs)
            except Refused:
                continue
            out[path] = {"of": a, "unchanged": share}
            break
    named = [v["of"] for v in out.values() if "of" in v]
    return {p: v for p, v in out.items()
            if "of" not in v or named.count(v["of"]) == 1}
