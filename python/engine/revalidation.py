"""Per-stage revalidation — the ONE mechanism every record stage shares
(spec § Per-stage revalidation).

Facts, entities, patterns, insights and actions all revalidate the same way,
so the churn-vs-stability differences between stages disappear: a record is
carried BYTE-FOR-BYTE unless the model explicitly edits it, and the model only
ever re-types the delta.

The model is handed, for its stage:
  - the INPUTS to generate from, each labeled NEW / UNCHANGED / ALTERED /
    DELETED (a record's *dependencies* are these inputs);
  - the PRIOR records, each with an id and its dependencies' states.

It returns a keep / edit / drop / new envelope (never a full re-listing):
  - keep  <id>                 → copy the prior record verbatim (no re-type)
  - edit  {id, <changed field>}→ FIELD DELTA; unnamed fields copied verbatim
  - drop  <id>                 → discard
  - new   {<fields>, deps}     → a new record (≥1 dep must be NEW/ALTERED)

Deterministic passes wrap the call so the LLM only makes judgment calls:
  1. auto-drop every prior record whose deps are ALL DELETED (no LLM needed);
  2. assemble keep/edit/drop/new against the prior set;
  3. default for the unmentioned: all-UNCHANGED-deps → kept verbatim; any
     ALTERED/DELETED dep → parse error → retry once → then keep;
  4. reconcile each surviving record's dep list (drop DELETED deps, keep
     ALTERED refs) — content is the LLM's, the dep graph is deterministic;
  5. cap the count (stage constraint) by rank, then stable-sort by rank.
"""
from __future__ import annotations

import json
from dataclasses import dataclass
from uuid import uuid4


def mint_id(prefix: str) -> str:
    """A stable record id, minted once and preserved across runs (same shape
    as fact_id). ``prefix`` e.g. 'pattern' / 'insight' / 'action'."""
    return f"{prefix}-{uuid4().hex[:12]}"

# Input states (a dependency IS an input, so a dep is one of the last three —
# NEW never labels a dependency, only a not-yet-attached input).
NEW = "NEW"
UNCHANGED = "UNCHANGED"
ALTERED = "ALTERED"
DELETED = "DELETED"

# A record must be explicitly adjudicated (can't be kept by silence) when any
# of its deps moved.
_MOVED = {ALTERED, DELETED}
# A NEW record must rest on at least one input that actually changed — a NEW or
# ALTERED dependency. (DELETED can't justify a new record; UNCHANGED alone would
# let the model mint churn/duplicates from a stable input set.)
_FRESH = {NEW, ALTERED}


def has_fresh_dep(dep_ids, state_by_id: dict[str, str]) -> bool:
    """True when at least one dependency is NEW or ALTERED — the spec's gate on
    minting a `new` record. A new record whose every dep is UNCHANGED/DELETED
    is not justified by any change and is rejected deterministically."""
    return any(state_by_id.get(d) in _FRESH for d in dep_ids or ())


def input_states_from_lineage(items_by_key, deleted_ids=None) -> dict[str, str]:
    """Build the ``{input_id: state}`` map a stage feeds to the revalidation
    core, from the upstream records' lineage/outcome.

    ``items_by_key`` is an iterable of records each exposing ``.fact_id``-style
    id and a ``.lineage`` ('new'/'same'/'altered') or a pre-mapped state.
    ``deleted_ids`` are ids present last run but gone now → DELETED. This is
    the SAME construction at every level (facts→patterns, patterns→insights,
    …); only the id/lineage accessors differ, handled by the caller passing
    ``(id, state)`` pairs."""
    _lin = {"new": NEW, "same": UNCHANGED, "altered": ALTERED}
    out: dict[str, str] = {}
    for rid, lineage in items_by_key:
        if rid:
            out[rid] = _lin.get(lineage, lineage if lineage in
                                (NEW, UNCHANGED, ALTERED) else NEW)
    for d in deleted_ids or ():
        out[d] = DELETED
    return out


def dep_states(dep_ids, state_by_id: dict[str, str]) -> list[str]:
    """The states of a record's dependencies. A dep id absent from the input
    labeling is treated as UNCHANGED (it neither moved nor vanished)."""
    return [state_by_id.get(d, UNCHANGED) for d in dep_ids or ()]


def auto_drop(states: list[str]) -> bool:
    """True when EVERY dependency is DELETED — the record is dropped with no
    LLM decision (spec). Empty dep set is never auto-dropped."""
    return bool(states) and all(s == DELETED for s in states)


def must_adjudicate(states: list[str]) -> bool:
    """True when a dep moved (ALTERED/DELETED): the record can't be kept by
    silence — the model must return a verdict or it's a parse error."""
    return any(s in _MOVED for s in states)


@dataclass
class Envelope:
    keep: list[str]
    drop: list[str]
    edit: list[dict]   # each has "id" + only the changed fields
    new: list[dict]    # full field sets, no id

    @property
    def mentioned(self) -> set[str]:
        ids = set(self.keep) | set(self.drop)
        ids |= {str(e.get("id")) for e in self.edit if e.get("id") is not None}
        return ids


def parse_envelope(text: str) -> Envelope | None:
    """Parse the keep/edit/drop/new envelope. None on unparseable JSON /
    wrong shape (the caller maps that to a parse-error retry)."""
    from engine.common.utils import strip_fences
    try:
        d = json.loads(strip_fences(text))
    except (json.JSONDecodeError, ValueError):
        return None
    if not isinstance(d, dict):
        return None

    def _ids(v):
        return [str(x) for x in v if x is not None] if isinstance(v, list) else []

    def _objs(v):
        return [o for o in v if isinstance(o, dict)] if isinstance(v, list) else []

    return Envelope(
        keep=_ids(d.get("keep")),
        drop=_ids(d.get("drop")),
        edit=_objs(d.get("edit")),
        new=_objs(d.get("new")),
    )


def looks_like_envelope(text: str) -> bool:
    """True when the payload is a JSON object carrying at least one envelope
    verb (keep/edit/drop/new) — used to tell an envelope response apart from a
    full-output response in a stage (patterns) that mixes reval and fresh calls
    in one run, where ``validate()`` can't route by phase state alone."""
    from engine.common.utils import strip_fences
    try:
        d = json.loads(strip_fences(text))
    except (json.JSONDecodeError, ValueError):
        return False
    return isinstance(d, dict) and any(
        k in d for k in ("keep", "edit", "drop", "new"))


def envelope_signal(text: str) -> str:
    """Classify a revalidation-envelope payload for a phase's ``validate()``.

    Returns ``"empty"`` (whitespace/None — nothing came back), ``"parse_error"``
    (non-empty but not a JSON object — a genuine malformed response), or
    ``"ok"`` (a parseable envelope, INCLUDING an all-empty one — that is a real
    verdict meaning "keep everything by silence", NOT emptiness). Phases in
    reval mode call this instead of validating the full-output shape, so a
    valid keep/edit/drop/new response is accepted on the FIRST try rather than
    read as empty and needlessly resampled by the kernel."""
    if not text or not str(text).strip():
        return "empty"
    return "ok" if parse_envelope(text) is not None else "parse_error"


@dataclass
class Assembled:
    records: list           # final record objects, in ranked order
    retry: bool             # a moved-dep record was left unmentioned
    dropped: list[str]      # ids removed (auto + model), for logging
    needs_verdict: list[str] = None  # ids of the unmentioned moved-dep records

    def __post_init__(self):
        if self.needs_verdict is None:
            self.needs_verdict = []


def retry_nudge(record_word: str, ids: list[str]) -> str:
    """The phase-level retry-once nudge (spec): a suffix appended to the
    original reval prompt on the SINGLE re-issue, naming the records whose
    dependencies moved but got no explicit verdict. Deterministic decoding
    (temp 0) returns the same omission for the same prompt, so the re-issue
    MUST point at what was missed to have any effect. If the second pass
    still omits them they are kept as-is — the phase never parse-errors a
    second time, it just terminates on the fail-safe keep."""
    listed = ", ".join(ids)
    return (
        f"\n\nYou did not return an explicit verdict for these {record_word}(s) "
        f"whose dependencies changed: {listed}. For EACH, add it to exactly one "
        f'of "keep" (still holds), "edit" (with only the changed fields), or '
        f'"drop" (no longer holds). Return the COMPLETE envelope again.')


def assemble(
    prior_by_id: dict,
    states_by_id: dict[str, list[str]],
    env: Envelope | None,
    *,
    apply_edit,          # (prior_record, fields:dict) -> edited record (id kept)
    build_new,           # (fields:dict) -> new record (or None to reject)
    reconcile_deps,      # (record, deleted_dep_ids:set) -> None  (in place)
    rank_of,             # (record) -> sort key (lower = more important)
    deleted_dep_ids: set[str],
    cap: int | None = None,
    input_states: dict[str, str] | None = None,  # {input_id: state} for `new`
    deps_of=None,        # (record) -> dep ids, to gate a `new` record's deps
) -> Assembled:
    """Deterministic assembly of the final record set from prior + envelope.

    `prior_by_id` / `states_by_id` cover the records that survived auto-drop
    (all-DELETED-deps records must already be excluded by the caller). `env`
    is None when the model output didn't parse → treated as "nothing
    mentioned" so the default rules + retry flag apply.

    `input_states` + `deps_of` enforce the spec's new-record gate: a `new`
    record is DROPPED unless at least one of its dependencies is NEW or ALTERED
    (the model can't mint churn from an all-UNCHANGED input set). Both must be
    supplied for the gate to run; omit them only where there is no dep notion."""
    env = env or Envelope([], [], [], [])
    mentioned = env.mentioned
    edits = {str(e["id"]): e for e in env.edit if e.get("id") is not None}
    drops = set(env.drop)
    out: list = []
    dropped: list[str] = list(drops)
    needs_verdict: list[str] = []

    for rid, rec in prior_by_id.items():
        if rid in drops:
            continue
        if rid in edits:
            fields = {k: v for k, v in edits[rid].items() if k != "id"}
            rec = apply_edit(rec, fields)
        elif rid in mentioned:            # explicit keep
            pass
        else:                             # unmentioned → default rule
            if must_adjudicate(states_by_id.get(rid, [])):
                needs_verdict.append(rid)  # can't keep a moved-dep record silently
            # else: all-UNCHANGED → kept as-is
        reconcile_deps(rec, deleted_dep_ids)
        out.append(rec)

    for fields in env.new:
        rec = build_new(fields)
        if rec is None:
            continue
        # Spec gate: a new record must cite ≥1 NEW/ALTERED dependency. Reject
        # deterministically when it rests only on unchanged (or deleted) inputs.
        if input_states is not None and deps_of is not None and not has_fresh_dep(
                deps_of(rec), input_states):
            dropped.append(f"new:no-fresh-dep:{deps_of(rec)}")
            continue
        out.append(rec)

    out.sort(key=rank_of)
    if cap is not None and len(out) > cap:
        dropped += [str(id(r)) for r in out[cap:]]   # placeholder ids for log
        out = out[:cap]
    return Assembled(records=out, retry=bool(needs_verdict), dropped=dropped,
                     needs_verdict=needs_verdict)


# ── The one prompt section, shared verbatim across every record stage ──────
def instruction(record_word: str, dep_word: str) -> str:
    """The uniform keep/edit/drop/new instruction. `record_word` e.g.
    'pattern', `dep_word` e.g. 'fact'."""
    return (
        f"REVALIDATE the prior {record_word}s below. Each is shown with an id "
        f"and the state of its {dep_word} dependencies "
        f"(UNCHANGED / ALTERED / DELETED). Return ONE verdict per {record_word} "
        f"whose dependencies moved; a {record_word} with only UNCHANGED "
        f"dependencies may be omitted and is kept as-is.\n"
        f"  keep — list the id. The {record_word} is copied VERBATIM; do NOT "
        f"re-type it. Use this whenever it still holds — an ALTERED or DELETED "
        f"dependency does NOT force a change if the {record_word} is still "
        f"accurate.\n"
        f"  edit — the id PLUS ONLY the fields that must change. Unnamed fields "
        f"are copied verbatim. Use ONLY for a SUBSTANTIAL change or a now-"
        f"untrue {record_word}; NEVER for wording, casing, or style.\n"
        f"  drop — list the id when the {record_word} no longer holds.\n"
        f"  new  — a full new {record_word}; at least one of its dependencies "
        f"must be NEW or ALTERED. Never mint one from only UNCHANGED "
        f"dependencies.\n"
        "Respond with a single JSON object: "
        '{"keep":[id,...],"drop":[id,...],'
        '"edit":[{"id":id,"<field>":...}],"new":[{...}]}'
    )
