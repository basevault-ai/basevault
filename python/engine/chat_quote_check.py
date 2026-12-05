"""Inexact-quote check for a finished chat answer.

When the answer puts words in quotation marks and cites a source for
them, the user reads them as the source's own words. This module checks
that they are: a quoted span is exact when its words appear, in order
and unbroken, in the text of one of the records the model could cite in
this answer (this turn's lookups plus the records carried over from
earlier turns — the whole accumulator), as the model was shown it. Only
the words are compared: case, punctuation (including an apostrophe or
hyphen inside a word), quote marks, spacing and Unicode composition
never count as a difference, but separate words stay separate. A quote
that skips words, is cut short, or is a translation is inexact, and
saying so is correct, so there is deliberately no ellipsis or
translation handling.

Any record in the accumulator counts, not only the cited one: the mark
says the words are inexact, and a word-for-word quote under the wrong
number is a different fault that calling inexact would misstate. It also
keeps a quote followed by stacked citations (``[2][3]``) plain when only
one of them holds it.

Pure and deterministic: no model call. Web records are checked like any
other, against the title + snippet the model was given for them.
"""
from __future__ import annotations

import re
import unicodedata
from difflib import SequenceMatcher

# Shorter quoted spans are titles, terms or scare quotes, not quotations
# of the source, and would mark every "so-called" phrase.
MIN_QUOTE_WORDS = 4

# The nearest passage is the user's source text stored a second time in
# the transcript, so it stays a bounded window around the best match:
# a little context before it, the rest of the quote's length after it,
# never the record. The character ceiling holds when words are far apart.
_PASSAGE_CONTEXT_WORDS = 4
_PASSAGE_MAX_WORDS = 60
_PASSAGE_MAX_CHARS = 300

# A nearest passage anchored on fewer common words than this is noise
# (a lone "the"), so the tooltip says nothing rather than mislead.
_MIN_ANCHOR_WORDS = 2

# Citation token in the answer prose: integer brackets ``[1]..[N]``
# indexing into the per-turn CONTEXT block (shared with ``chatbot``).
# ASCII digits only, the same grammar the UI renders as a chip, so an
# occurrence count here addresses the same chip there. Negative
# lookbehind on the opening ``[`` keeps programming-syntax tokens like
# ``arr[1]`` out — citations in real prose are preceded by whitespace or
# punctuation, never by another letter. Callers still range-check the
# index against the turn's records.
CITATION_RE = re.compile(r"(?<![a-zA-Z])\[([0-9]+)\]")

# A word: word characters plus combining marks, so a decomposed accent
# stays inside its word, and an apostrophe or hyphen joining two parts
# (``don't``, ``well-being``) keeps them one word. The joiners are then
# dropped, so ``don't`` and ``dont`` compare equal; two separate words
# never merge (``black bird`` is not ``blackbird``).
_W = r"[\w\u0300-\u036f\u1ab0-\u1aff\u1dc0-\u1dff\u20d0-\u20ff\ufe20-\ufe2f]+"
_JOINERS = "'\u2019\u02bc\\-\u2010\u2011"
_WORD_RE = re.compile(rf"{_W}(?:[{_JOINERS}]{_W})*")
_JOINER_RE = re.compile(rf"[{_JOINERS}]")

# Inline quoted spans on one line, in one left-to-right scan so a
# style's closing mark is never read as another style's opening one:
# straight or curly double quotes, guillemets and low-high quotes
# (models use the target language's marks when they translate). Single
# quotes are left out: they collide with apostrophes.
_INLINE_QUOTE_RE = re.compile(
    r'"([^"\n]+)"|“([^”\n]+)”|«([^»\n]+)»|„([^“\n]+)“'
)
# A ``>`` block-quote line. Each line is its own span.
_BLOCK_QUOTE_RE = re.compile(r"^[ \t]*>[ \t]?(.+)$", re.MULTILINE)
# Citation tokens closing a span's own text (``> … go. [1]``), under the
# same grammar as ``CITATION_RE`` so ``arr[2]`` stays quoted text.
_TRAILING_CITES_RE = re.compile(
    r"(?:[\s,;]*(?<![a-zA-Z])\[[0-9]+\])+[\s.!?]*$"
)

# Where a sentence ends, for tying a quote to its citation. A ``.`` that
# is directly followed by a citation (``"…go". [3]``) does not end it.
_SENTENCE_END_RE = re.compile(r"[.!?](?=\s+(?![\s\[])|$)|\n")
# Between a quote's closing mark and its citation (``"…go". [3]``), only
# this: a citation after any other prose (``…, but as [1] puts it, "…"``)
# introduces the next quote instead.
_SUFFIX_GAP_RE = re.compile(r"[ \t,;:.!?]*")
# Between stacked citations (``[2][3]``, ``[2], [3]``) only this.
_STACK_GAP_RE = re.compile(r"[\s,;]*")


def _tokens(text: str) -> list[tuple[str, int, int]]:
    """``(folded_word, start, end)`` over the NFC form of ``text``."""
    return [
        (_JOINER_RE.sub("", m.group(0)).casefold(), m.start(), m.end())
        for m in _WORD_RE.finditer(unicodedata.normalize("NFC", text))
    ]


def _contains(haystack: str, quote: list[str]) -> bool:
    # Space-joined words: a match starts and ends on word boundaries, so
    # ``tarted`` never matches inside ``started``.
    return f" {' '.join(quote)} " in haystack


def _split_trailing_cites(
    text: str, offset: int, answer: str,
) -> tuple[str, list[re.Match]]:
    """Split a span's text into its quoted words and the citation tokens
    that close it (as matches against ``answer``)."""
    m = _TRAILING_CITES_RE.search(text)
    if not m:
        return text, []
    start = offset + m.start()
    cites = list(CITATION_RE.finditer(answer, start, offset + m.end()))
    return text[:m.start()], cites


def _quoted_spans(answer: str) -> list[tuple[int, int, str, int, bool]]:
    """``(start, end, text, text_offset, is_block)`` for every quoted
    span, in order. An inline quote inside a block-quote line is dropped:
    the line already covers its words."""
    found = []
    for m in _BLOCK_QUOTE_RE.finditer(answer):
        found.append((m.start(), m.end(), m.group(1), m.start(1), True))
    for m in _INLINE_QUOTE_RE.finditer(answer):
        g = next(i for i in range(1, 5) if m.group(i) is not None)
        found.append((m.start(), m.end(), m.group(g), m.start(g), False))
    found.sort()
    out = []
    for span in found:
        if out and span[0] < out[-1][1]:
            continue
        out.append(span)
    return out


def _sentence_start(answer: str, pos: int) -> int:
    start = 0
    for m in _SENTENCE_END_RE.finditer(answer, 0, pos):
        start = m.end()
    return start


def _following_citations(answer: str, end: int) -> list[re.Match]:
    """The citation directly after a quoted span's closing mark, with
    any stacked right after it. Prose in between means the citation is
    not this quote's; the quote is then left unverified rather than
    guessed at."""
    first = CITATION_RE.search(answer, end)
    if not first or not _SUFFIX_GAP_RE.fullmatch(answer, end, first.start()):
        return []
    stack = [first]
    for c in CITATION_RE.finditer(answer, first.end()):
        if not _STACK_GAP_RE.fullmatch(answer, stack[-1].end(), c.start()):
            break
        stack.append(c)
    return stack


def _preceding_citation(
    answer: str, start: int, claimed_to: int,
) -> list[re.Match]:
    """The last citation before a quoted span in the same sentence
    (``As [2] puts it, "…"``), never one an earlier quote already owns:
    the search starts after ``claimed_to``, the end of the previous
    quote and its citations."""
    head = max(_sentence_start(answer, start), claimed_to)
    return list(CITATION_RE.finditer(answer, head, start))[-1:]


def _citations_for(
    answer: str, span: tuple[int, int, str, int, bool], claimed_to: int,
) -> tuple[str, list[re.Match]]:
    """A span's quoted text and the citation tokens it belongs to.

    A block-quote line carries its citation at its own end. An inline
    quote belongs first to the citation directly after its closing mark,
    with every bracket inside kept as quoted text; failing that, to a
    citation closing its own text (``"… go [1]"``); failing that, to
    the one before it in the sentence."""
    start, end, text, text_at, is_block = span
    if is_block:
        return _split_trailing_cites(text, text_at, answer)
    after = _following_citations(answer, end)
    if after:
        return text, after
    quoted, cites = _split_trailing_cites(text, text_at, answer)
    if cites:
        return quoted, cites
    return text, _preceding_citation(answer, start, claimed_to)


def _nearest_passage(body: str, quote: list[str]) -> str:
    """A short window of ``body`` around where it best matches the
    quote, or ``""`` when nothing meaningful matches."""
    text = unicodedata.normalize("NFC", body)
    toks = _tokens(text)
    if not toks:
        return ""
    sm = SequenceMatcher(None, [t[0] for t in toks], quote, autojunk=False)
    m = sm.find_longest_match(0, len(toks), 0, len(quote))
    if m.size < _MIN_ANCHOR_WORDS:
        return ""
    # Context before the match, then the match and as many words as the
    # quote has left after it, so the reader sees what the source says
    # where the quote goes its own way.
    rest = len(quote) - (m.b + m.size)
    first = max(0, m.a - _PASSAGE_CONTEXT_WORDS)
    last = min(
        len(toks) - 1,
        m.a + m.size - 1 + rest + _PASSAGE_CONTEXT_WORDS,
        first + _PASSAGE_MAX_WORDS - 1,
    )
    lead = first > 0

    def window(a: int) -> str:
        return " ".join(text[toks[a][1]:toks[last][2]].split())

    out = window(first)
    trail = last < len(toks) - 1
    if len(out) + lead + trail > _PASSAGE_MAX_CHARS:
        # Long runs between words: start at the match itself and cut at
        # the ceiling, so the match stays in view.
        lead = m.a > 0
        out = window(m.a)
    if len(out) + lead + trail > _PASSAGE_MAX_CHARS:
        # The ceiling counts the ellipses too.
        out = out[:_PASSAGE_MAX_CHARS - lead - 1].rstrip()
        trail = True
    return ("…" if lead else "") + out + ("…" if trail else "")


def inexact_quotes(answer: str, bodies: list[str]) -> dict[int, list[dict]]:
    """Map each citation index ``N`` to the inexact quotes attached to
    its ``[N]`` tokens.

    ``bodies[i]`` is the text of record ``i + 1`` exactly as the model
    was shown it. Each entry is ``{"at": k, "source": passage}``: ``k``
    is which occurrence of ``[N]`` in the answer (0-based) carries the
    mark, ``passage`` the nearest passage of record ``N`` (may be
    ``""``). Exact quotes, short quotes and quotes with no in-range
    citation produce nothing; so does an answer with no records.
    """
    if not answer or not bodies:
        return {}
    spans = _quoted_spans(answer)
    if not spans:
        return {}
    haystacks = [f" {' '.join(t[0] for t in _tokens(b))} " for b in bodies]
    # Occurrence ordinal of each citation token, keyed by its offset —
    # the UI counts the same tokens in the same order to place the mark.
    ordinal: dict[int, int] = {}
    seen: dict[int, int] = {}
    for m in CITATION_RE.finditer(answer):
        n = int(m.group(1))
        ordinal[m.start()] = seen.get(n, 0)
        seen[n] = seen.get(n, 0) + 1

    out: dict[int, list[dict]] = {}
    claimed_to = 0
    for span in spans:
        quoted, cites = _citations_for(answer, span, claimed_to)
        claimed_to = max([span[1], *(c.end() for c in cites)])
        quote = [t[0] for t in _tokens(quoted)]
        if len(quote) < MIN_QUOTE_WORDS:
            continue
        cites = [c for c in cites if 1 <= int(c.group(1)) <= len(bodies)]
        if not cites:
            continue
        if any(_contains(h, quote) for h in haystacks):
            continue
        for c in cites:
            n = int(c.group(1))
            out.setdefault(n, []).append({
                "at": ordinal[c.start()],
                "source": _nearest_passage(bodies[n - 1], quote),
            })
    return out


__all__ = ["CITATION_RE", "MIN_QUOTE_WORDS", "inexact_quotes"]
