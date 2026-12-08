"""Time Propagation phase (spec.md § Stage 2: Time Propagation).

Propagates across splits the date context needed for extracting fact
timestamps. Splits are batched in groups of ~5 (~40k tokens — larger
batches measurably degrade model diligence), annotated with
``<BASEVAULT SPLIT k>`` markers, and the model returns per marker the
governing date at that boundary. Batches run SEQUENTIALLY: each
batch's prompt is seeded with the previous batch's ``carry_out`` so a
year stated once can ride the whole document.

Consistency is paramount (a wobbling date would dirty downstream
clean splits on incremental runs), so the contract is the probe-
validated one: evidence quoted BEFORE the date (anti-latch forcing
function; the evidence is persisted as audit metadata only), strict
ISO grammar on the date itself, and range evidence resolved to its
later endpoint. Non-conforming dates are dropped to "" by the code
gate — code never interprets non-conforming output.
"""
from __future__ import annotations

import json
import re
from typing import override

from kernel.abstractions import Job, LlmCall, Phase, PhaseResult
from kernel.enums import LlmStatus, PhaseName
from kernel.execution_env import BoundExecutionEnv

from engine import stage_layout
from engine.common.utils import strip_fences as _strip_fences
from engine.llm_log import set_call_category
from engine.phases.stage_run import fire_stage_done
from engine.schema import Document

# Batch size: the measured diligence knee. Larger batches make the
# model stop reading per-marker and stamp carried values.
_SPLITS_PER_CALL = 5
# Spec § Stage 2: '~5 (~40k tokens; more than that results in
# performance degradation)' — the measured diligence cliff. Batches
# cap on BOTH count and tokens (a 25k-token split alone fills most of
# a batch).
_BATCH_TOKEN_CAP = 40_000
_MAX_TOKENS = 8_000
_MAX_BISECT_DEPTH = 5

_ISO_RE = re.compile(r"\d{4}(-\d{2}(-\d{2})?)?")

_SYSTEM = """You improve the splitation of a document portion and
propagate date context across its splits.

The portion contains numbered markers: each line <BASEVAULT SPLIT k>
is a split boundary. CONTEXT may carry date information from
earlier in the document.

Some portions also contain lines <BASEVAULT FILE>. Each marks the start
of a new, independent file bundled into this document (e.g. a zip's
inner files). A FILE line is NOT a split marker — never output an entry
for it. It RESETS date context: CONTEXT, and any date established BEFORE
it in this portion, do NOT apply to content at or after it. For a split
marker at or after a FILE line, derive its date only from evidence at or
after that FILE line ("" if none). A FILE line and any file-path header
beside it are boundaries, never dating evidence — never quote them.

For EVERY marker k, in order, output exactly:
- "id": k
- "evidence": the exact dating evidence — copied character-for-
  character from the text (a dated heading, an entry date, a
  section's own date stamp) or from CONTEXT — that determines the
  date of the content AFTER this marker. Re-derive it at EVERY
  marker: quote the evidence that actually governs this marker's
  content, wherever it appears at or before the marker. Never quote
  evidence that is not present. "" if no dating evidence exists.
- "date_tokens": the date the content after this marker belongs to,
  derived from your quoted evidence. Ignore incidental mentions of
  other dates (references to past or future events). If the evidence
  is a range, use the END of the range at the precision the evidence
  supports (the last day of a multi-day range; the later month or
  year of a spanning range). "" only if the split fully dates
  itself or no dating evidence exists. The value must be one of:
  YYYY, YYYY-MM, or YYYY-MM-DD.

A PRIOR DATES table may show the date a previous run assigned to some
markers. Derive each marker's date INDEPENDENTLY from the evidence first.
Then, for any marker that has a prior, double-check: reason about WHY the
previous run may have chosen that date, weigh it against your own, and
output whichever is MORE CORRECT given the current evidence — your new
date or the prior. Never quote the table as evidence.

Additionally, AFTER the last marker entry, output one top-level
field:
- "carry_out": the date context active at the very END of this
  portion — what the next portion of the document would need as
  CONTEXT (same format: YYYY, YYYY-MM, or YYYY-MM-DD; "" if none). If a
  FILE line follows the last dated evidence in this portion, carry_out
  is "" — the final bundled file established no date.

Output (CRITICAL): one JSON object, nothing else, exactly one entry
per marker, in order:
{"markers": [{"id": <k>, "evidence": "...", "date_tokens": "..."},
  ...],
 "carry_out": "..."}"""


def iso_gate(value: str | None) -> str:
    """Strict grammar gate: YYYY | YYYY-MM | YYYY-MM-DD, else ''."""
    v = (value or "").strip()
    return v if _ISO_RE.fullmatch(v) else ""


def prior_timeprop_dates(source_paths) -> dict[str, dict]:
    """Prior-run date marker per split id, read from each source's
    canonical ``02-timeprop`` marker. ``{split_id: {"date", "evidence"}}``;
    empty when a source was never dated (first run). Carried splits keep
    their ids across runs, so a split's prior date maps by id — feeding
    it back encourages stable dates when the evidence hasn't meaningfully
    changed (spec § Incremental Updates)."""
    from pathlib import Path

    from engine.vault import prior_state_dir

    out: dict[str, dict] = {}
    for src in sorted({s for s in source_paths if s}):
        fdir = prior_state_dir(src)
        if fdir is None:
            continue
        m = (Path(fdir) / "stages" / "02-timeprop" / "phase_1_marker.json")
        if not m.is_file():
            continue
        try:
            data = json.loads(m.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            continue
        for s in data.get("splits", []) or []:
            sid = s.get("split_id")
            if sid:
                out[sid] = {"date": s.get("date") or "",
                            "evidence": s.get("evidence") or ""}
    return out


def _parse(payload: str) -> dict | None:
    m = re.search(r"\{.*\}", _strip_fences(payload), re.DOTALL)
    if not m:
        return None
    try:
        data = json.loads(m.group(0))
    except ValueError:
        return None
    if not isinstance(data, dict) or not isinstance(data.get("markers"), list):
        return None
    return data


def _inner_file_starts(doc: Document) -> list[int]:
    """Offsets within ``doc.content`` where each bundled inner file begins,
    read straight off the field the ingestion/splitter stage recorded
    (``metadata["inner_file_starts"]``, persisted in the Stage-0 marker and
    rehydrated on load). Timeprop never re-derives these from content — the
    ingestion phase is the authority on where files start. Empty for ordinary
    (non-zip) splits."""
    pre = doc.metadata.get("inner_file_starts") or []
    out: list[int] = []
    for r in pre:
        try:
            out.append(int(r))
        except (TypeError, ValueError):
            continue
    return sorted(out)


def _mark_file_boundaries(doc: Document) -> str:
    """``doc.content`` with a ``<BASEVAULT FILE>`` reset marker spliced in at
    each bundled inner-file start (from the recorded ``inner_file_starts``). A
    timeprop-only construct: it is NOT persisted and does NOT alter stored
    split content — it exists solely to tell the model where date context must
    reset. Content is returned unchanged when the split bundles no inner-file
    starts."""
    starts = _inner_file_starts(doc)
    if not starts:
        return doc.content
    c = doc.content
    n = len(c)
    parts: list[str] = []
    prev = 0
    for rel in starts:
        if not 0 <= rel <= n:
            continue
        parts.append(c[prev:rel])
        # A rel>0 boundary always follows the inter-file "\n\n", so the
        # marker lands on its own line; rel==0 leads the split's content.
        parts.append("<BASEVAULT FILE>\n")
        prev = rel
    parts.append(c[prev:])
    return "".join(parts)


def _begins_new_file(doc: Document) -> bool:
    """True when this split opens at an inner-file boundary (its first content
    is the start of a bundled file) — so incoming date context must not carry
    into it."""
    return 0 in _inner_file_starts(doc)


def timeprop_batches(docs: list[Document]) -> list[list[Document]]:
    """The splits with text, in order, packed into one batch per timeprop
    call: a batch ends at `_SPLITS_PER_CALL` splits, at
    `_BATCH_TOKEN_CAP` tokens, or before a split that opens a bundled
    inner file (so batches don't straddle files where it's cheap to
    avoid; correctness still comes from the mid-batch reset marker, not
    from this alignment). The progress plan counts timeprop's calls
    with this same function."""
    from engine.tokens import count_tokens

    batches: list[list[Document]] = []
    cur: list[Document] = []
    cur_tokens = 0
    for d in docs:
        if not d.content:
            continue
        n = count_tokens(d.content)
        if cur and (len(cur) >= _SPLITS_PER_CALL
                    or cur_tokens + n > _BATCH_TOKEN_CAP
                    or _begins_new_file(d)):
            batches.append(cur)
            cur, cur_tokens = [], 0
        cur.append(d)
        cur_tokens += n
    if cur:
        batches.append(cur)
    return batches


def _batch_prompt(docs: list[Document], start: int, carry: str,
                  prior_dates: dict[str, dict] | None = None) -> str:
    from engine.incremental import payload_fence

    pd = prior_dates or {}
    body = "".join(
        f"\n<BASEVAULT SPLIT {start + j}>\n{_mark_file_boundaries(d)}"
        for j, d in enumerate(docs)
    )
    # Prior dates as an explicit marker-id → date table (same SPLIT k
    # labels as the markers below, so the mapping can't drift). Only
    # markers a previous run actually dated appear.
    priors = [
        f"  SPLIT {start + j} -> {(pd.get(d.id) or {}).get('date')}"
        for j, d in enumerate(docs)
        if (pd.get(d.id) or {}).get("date")
    ]
    prior_block = ""
    if priors:
        prior_block = (
            "PRIOR DATES — a previous run assigned these. Derive each date "
            "independently, then double-check against the prior (consider "
            "why it was chosen) and output whichever is more correct — "
            "yours or the prior:\n"
            + "\n".join(priors) + "\n\n"
        )
    return (
        f"CONTEXT: {carry or '(empty)'}\n\n"
        + prior_block
        + f"Document portion with markers {start}.."
        f"{start + len(docs) - 1} follows.\n"
        + payload_fence(body, f"MARKED DOCUMENT (markers {start}.."
                        f"{start + len(docs) - 1})")
    )


class TimePropPhase(Phase):
    """Sequential batched date-context propagation over splits."""

    def __init__(self, job: Job):
        super().__init__(job)
        self._state: dict = {}
        self._docs: list[Document] = []

    @override
    def name(self) -> PhaseName:
        return PhaseName.TIMEPROP

    @override
    def init_from_memory(self, input: PhaseResult) -> bool:
        self._state = dict(input.data)
        self._docs = list(input.data.get("docs", []))
        return True

    @override
    def init_from_disk(self) -> None:
        raise NotImplementedError("TimePropPhase always inits from memory")

    @override
    def validate(self, payload: str | list[float]) -> LlmStatus | None:
        """No kernel-side gate: the phase owns validation AND the retry
        ladder (sequential bisection in ``run_main``), because carry
        chaining is order-dependent — the kernel's concurrent HALVES
        would hand both children the same carry-in and return leaves in
        completion order, breaking the chain. Transport-level
        failures (timeouts, empty-on-wire) stay the kernel's."""
        return None

    @override
    def halve_llm_call(self, call: LlmCall) -> list[LlmCall]:
        """Never kernel-halved: bisection must run SEQUENTIALLY so the
        right half is seeded with the left half's carry-out. The phase
        does its own ladder in ``_run_batch``; ``[]`` = "division not
        possible" to the kernel."""
        return []

    @override
    def sample_llm_call(self, call: LlmCall) -> LlmCall | None:
        raise NotImplementedError("timeprop halves; it never samples")

    @override
    def checkpoint(self) -> None:
        pass

    def _run_batch(self, execution_env, docs: list, start: int,
                   carry: str, depth: int = 0,
                   prior_dates: dict | None = None) -> tuple[dict, str]:
        """Run one marker batch; on an unparseable response, bisect
        SEQUENTIALLY — left half first, right half seeded with the left
        half's carry-out — so intra-batch date propagation survives the
        retry ladder (order by MARKER, never by completion). Returns
        ``(rows_by_marker_id, carry_out)``; a leaf that still fails
        contributes no rows and passes the incoming carry through.

        A batch (or bisection half) whose first split OPENS a bundled inner
        file resets the incoming carry to "" before prompting — a date from a
        prior file may not seed a fresh one. Self-contained through the
        bisection ladder: each recursive call re-derives boundaries from its
        own ``docs`` slice."""
        if docs and _begins_new_file(docs[0]):
            carry = ""
        call = self.new_call(
            [
                {"role": "system", "content": _SYSTEM},
                {"role": "user",
                 "content": _batch_prompt(docs, start, carry, prior_dates)},
            ],
            _MAX_TOKENS,
            None,
            context={"docs": docs, "start": start, "carry": carry},
        )
        set_call_category(
            execution_env, call,
            f"timeprop:{start}-{start + len(docs) - 1}"
            + (f"/depth-{depth}" if depth else ""))
        responses = execution_env.run(call).result()
        data = None
        for response in responses:
            if isinstance(response.payload, str):
                data = _parse(response.payload)
                if data is not None:
                    break
        if data is None:
            if len(docs) < 2 or depth >= _MAX_BISECT_DEPTH:
                return {}, carry
            mid = len(docs) // 2
            left_rows, left_carry = self._run_batch(
                execution_env, docs[:mid], start, carry, depth + 1,
                prior_dates)
            right_rows, right_carry = self._run_batch(
                execution_env, docs[mid:], start + mid, left_carry,
                depth + 1, prior_dates)
            return {**left_rows, **right_rows}, right_carry

        rows: dict[int, dict] = {}
        for g in data.get("markers", []):
            try:
                rows[int(g.get("id"))] = g
            except (TypeError, ValueError):
                continue
        # Carry selection is deterministic by MARKER ORDER: explicit
        # carry_out first, else the batch's last dated marker, else the
        # incoming carry persists. A bundled inner-file boundary RESETS
        # carry: the code fallback only scans markers strictly governed by
        # the LAST inner file in this batch, and a batch containing any
        # boundary defaults to "" rather than the incoming carry when
        # nothing there is dated. Crucially, when that last file opens
        # MID-split (offset > 0), split j's single date belongs to earlier
        # content in that split — the last file has no marker of its own —
        # so the floor advances PAST j to its continuation splits; a lone
        # straddling split therefore contributes no carry. Opening at
        # offset 0 means split j IS that file, so its marker is valid.
        has_boundary = False
        floor = start
        for j, d in enumerate(docs):
            starts = _inner_file_starts(d)
            if starts:
                has_boundary = True
                floor = start + j + (1 if max(starts) > 0 else 0)
        batch_carry = iso_gate(data.get("carry_out"))
        if not batch_carry:
            for k in sorted(rows):
                if k < floor:
                    continue
                d = iso_gate((rows[k] or {}).get("date_tokens"))
                if d:
                    batch_carry = d
        return rows, batch_carry or ("" if has_boundary else carry)

    @override
    def run_main(self, execution_env: BoundExecutionEnv | None) -> PhaseResult:
        assert execution_env is not None
        docs = [d for d in self._docs if d.content]
        by_split: dict[str, dict] = {}
        carry = ""
        carry_outs: list[str] = []
        prior_dates = prior_timeprop_dates(
            [d.source_path for d in docs])
        # Split dirtiness the splitter handed us (before timeprop).
        splits_diff = self._state.get("splits_diff") or {}

        c0 = 0
        for batch in timeprop_batches(docs):
            rows, carry = self._run_batch(
                execution_env, batch, c0, carry, prior_dates=prior_dates)
            for j, doc in enumerate(batch):
                g = rows.get(c0 + j) or {}
                prior = prior_dates.get(doc.id) or {}
                new_date = iso_gate(g.get("date_tokens"))
                prior_date = prior.get("date") or ""
                # Dirtiness before timeprop (splitter) → after timeprop: a
                # CLEAN split whose date CHANGED becomes dirty (its facts
                # need re-dating); a dirty split stays dirty. Recorded to
                # make date-driven re-extraction easy to spot.
                before = splits_diff.get(doc.id, "dirty")
                date_changed = new_date != prior_date
                after = "dirty" if before == "dirty" or date_changed \
                    else "clean"
                by_split[doc.id] = {
                    "split_id": doc.id,
                    "date": new_date,
                    "evidence": (g.get("evidence") or "").strip(),
                    "prior_date": prior_date,
                    "prior_evidence": prior.get("evidence") or "",
                    "status_before": before,
                    "status_after": after,
                }
            carry_outs.append(carry)
            c0 += len(batch)

        out_state = {**self._state, "timeprop": by_split}
        self._dump_marker(by_split, carry_outs)
        fire_stage_done(self._state, PhaseName.TIMEPROP, out_state)
        return PhaseResult(out_state)

    def _dump_marker(self, by_split: dict, carry_outs: list[str]) -> None:
        run_dir = self._state.get("run_dir")
        if not run_dir:
            return
        from pathlib import Path

        path = stage_layout.marker(Path(run_dir), stage_layout.TIMEPROP)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps({
            "splits": list(by_split.values()),
            "carry_outs": carry_outs,
        }, indent=1), encoding="utf-8")
