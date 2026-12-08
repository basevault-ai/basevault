"""The number the app shows for each fact, pattern, insight and action.

Read from the same stage files the app's pages read, in the same order
the pages render them, so a record's number is the one on screen:

- facts: each topic page, newest ``occurred_at`` first, undated last,
  ties in file order; every line counts, because the page shows them;
- patterns: each topic page, in file order;
- insights: one count across cross-domain, then critical;
- actions: in file order.

The page's ordering lives in the app (``src/RunViews.jsx``);
``tests/fixtures/item_numbers`` holds the two to the same answer.
"""
from __future__ import annotations

import dataclasses
import json
import re
from pathlib import Path

from engine import stage_layout

# (kind, topic, item id) → number. Topic is "" for insights and actions.
NumberKey = tuple[str, str, str]

ITEM_KINDS = ("fact", "pattern", "insight", "action")


def number_key(kind: str, topic: str, item_id: str) -> NumberKey:
    return (kind, topic if kind in ("fact", "pattern") else "", item_id)


def record_number_key(rec) -> NumberKey | None:
    """The key of a stored record's item, or None when it has no id."""
    if rec.kind not in ITEM_KINDS:
        return None
    item_id = (rec.extra or {}).get(f"{rec.kind}_id")
    if not isinstance(item_id, str) or not item_id:
        return None
    return number_key(rec.kind, rec.topic, item_id)


def _date_key(fact) -> str | None:
    v = fact.get("occurred_at") if isinstance(fact, dict) else None
    return v.strip() if isinstance(v, str) and v.strip() else None


def fact_display_order(facts: list) -> list[int]:
    """Indices of ``facts`` in page order: newest first, undated last,
    ties in list order."""
    dated = [(i, k) for i, f in enumerate(facts) if (k := _date_key(f)) is not None]
    undated = [i for i, f in enumerate(facts) if _date_key(f) is None]
    # reverse=True still keeps equal dates in list order, as the page does.
    dated.sort(key=lambda ik: ik[1], reverse=True)
    return [i for i, _ in dated] + undated


def _reject_constant(name: str):
    raise ValueError(name)


def _jsonl(path: Path) -> list:
    """A facts file's rows as the app's reader sees them: lines split on
    "\n" only (a raw U+2028 inside a string is not a line break), blank
    and unparsable lines skipped, NaN/Infinity unparsable."""
    try:
        # Bytes, not read_text: universal newlines would split on a lone
        # "\r". A file that isn't UTF-8 reads as empty, as in the app.
        text = path.read_bytes().decode("utf-8")
    except (OSError, UnicodeDecodeError):
        return []
    out = []
    for line in text.split("\n"):
        if not line.strip():
            continue
        try:
            out.append(json.loads(line, parse_constant=_reject_constant))
        except ValueError:
            continue
    return out


def _json(path: Path):
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None


def _put(out: dict, kind: str, topic: str, item, n: int) -> None:
    item_id = item.get("id") if isinstance(item, dict) else None
    if isinstance(item_id, str) and item_id:
        # A repeated id keeps its first row's number: the page scrolls to
        # the first row carrying it.
        out.setdefault(number_key(kind, topic, item_id), n)


def item_numbers(stages: Path) -> dict[NumberKey, int]:
    """Every numbered item under one source's ``stages`` dir."""
    stages = Path(stages)
    out: dict[NumberKey, int] = {}
    facts_dir = stages / stage_layout.EXTRACTION / "facts"
    for path in sorted(facts_dir.glob("*.jsonl")):
        facts = _jsonl(path)
        for pos, i in enumerate(fact_display_order(facts)):
            _put(out, "fact", path.stem, facts[i], pos + 1)
    for path in sorted((stages / stage_layout.PATTERNS / "patterns").glob("*.json")):
        pats = _json(path)
        for i, pat in enumerate(pats if isinstance(pats, list) else []):
            _put(out, "pattern", path.stem, pat, i + 1)
    ins = _json(stages / stage_layout.INSIGHTS / "phase_1_marker.json")
    if isinstance(ins, dict):
        listed = list(ins.get("cross_domain") or []) + list(ins.get("critical") or [])
        for i, item in enumerate(listed):
            _put(out, "insight", "", item, i + 1)
    acts = _json(stages / stage_layout.ACTIONS / "phase_1_marker.json")
    if isinstance(acts, dict):
        for i, item in enumerate(acts.get("actions") or []):
            _put(out, "action", "", item, i + 1)
    return out


def fact_pages(numbers: dict) -> dict[str, dict[str, int]]:
    """Each fact id's number on every topic page it is on. A fact filed
    under several topics has one db row, under one of them; this map lets
    the row answer to its number on the others."""
    out: dict[str, dict[str, int]] = {}
    for (kind, topic, item_id), n in numbers.items():
        if kind == "fact":
            out.setdefault(item_id, {})[topic] = n
    return out


def title_case_slug(slug: str) -> str:
    """A topic slug as the app titles it: underscores become spaces,
    hyphens stay (``mental_health`` → "Mental Health", ``cross-domain``
    → "Cross-Domain"). Mirror of the app's ``titleCaseSlug``."""
    return " ".join(
        "-".join(w[:1].upper() + w[1:] for w in seg.split("-"))
        for seg in (slug or "").split("_")
    )


def item_label(kind: str, topic: str, number: int) -> str | None:
    """The label the app puts on an item: "Finance fact 12",
    "Work pattern 2", "Insight 5", "Action 3"."""
    if kind in ("fact", "pattern"):
        return f"{title_case_slug(topic)} {kind} {number}".strip()
    if kind in ("insight", "action"):
        return f"{kind.capitalize()} {number}"
    return None


# Set on a fact an ``item`` lookup found by a topic page's number
# (``matched_pages``): the page it was asked by, its own or another.
MATCHED_PAGE = "_matched_page"


def _is_number(n) -> bool:
    return isinstance(n, int) and not isinstance(n, bool)


def record_label(rec) -> str | None:
    """A stored record's app label, or None when it carries no number.
    A fact found by its number on another page is labelled as on that
    page."""
    extra = rec.extra or {}
    page = extra.get(MATCHED_PAGE)
    if rec.kind == "fact" and page and page != (rec.topic or "").lower():
        n = (extra.get("numbers") or {}).get(page)
        if _is_number(n):
            return item_label("fact", page, n)
    n = extra.get("number")
    if rec.kind not in ITEM_KINDS or not _is_number(n):
        return None
    return item_label(rec.kind, rec.topic, n)


def with_matched_page(kept, again):
    """``kept``, a record already found this turn, given the page a later
    ``item`` lookup found the same row by (``again``), if any: the row
    keeps its place, and its label names the page last asked by."""
    page = (again.extra or {}).get(MATCHED_PAGE)
    if not page or (kept.extra or {}).get(MATCHED_PAGE) == page:
        return kept
    return dataclasses.replace(kept, extra={**(kept.extra or {}), MATCHED_PAGE: page})


def matched_pages(records, refs):
    """The records an ``item`` lookup returned, each fact it asked for
    by a topic page's number tagged with that page, so its label names
    the page it was asked by. A fact asked for by its own page and
    another in one lookup takes its own."""
    out = []
    for rec in records:
        extra = rec.extra or {}
        page = None
        if rec.kind == "fact":
            for kinds, topic, n in refs:
                if "fact" not in kinds or not topic:
                    continue
                if (rec.topic or "").lower() == topic and extra.get("number") == n:
                    page = topic
                    break
                if page is None and (extra.get("numbers") or {}).get(topic) == n:
                    page = topic
        out.append(dataclasses.replace(rec, extra={**extra, MATCHED_PAGE: page}) if page else rec)
    return out


# A typed item reference resolved for lookup: the kinds it can name, the
# topic slug ("" for any topic), and the number.
ItemRef = tuple[tuple[str, ...], str, int]


def parse_item_ref(text: str) -> ItemRef | None:
    """Read a reference the way a user types one: "insight 5",
    "Action 3", "finance fact 12", "Mental Health pattern 2", or a topic
    and a number ("finance 12", a fact or a pattern there). None when
    it names no number."""
    words = str(text).strip().lower().replace("_", " ").split()
    if not words:
        return None
    last = words[-1].lstrip("#")
    # ASCII digits only, and a number a page could show.
    if not re.fullmatch(r"[0-9]{1,6}", last) or int(last) < 1:
        return None
    n, rest = int(last), words[:-1]
    kind = None
    if rest and rest[-1].rstrip("s") in ITEM_KINDS:
        kind, rest = rest[-1].rstrip("s"), rest[:-1]
    if kind in ("insight", "action"):
        return ((kind,), "", n)
    topic = "_".join(rest)
    if kind is None and not topic:
        return None
    return (((kind,) if kind else ("fact", "pattern")), topic, n)
