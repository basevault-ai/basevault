"""
Brave Search client for the chatbot's ``web_search`` tool.

The privacy contract lives here: the ONLY data that leaves the machine
is the validated ``query`` string and the API key that authenticates
the account — the dispatcher hands this module a query and a count,
nothing else. The query is normally a generic public search phrase;
when the user explicitly asks for a web search that needs specifics
from their data, the persona permits exactly those minimal specifics
(a title, an artist, a topic) in the query — user-directed disclosure —
and never names or verbatim private text (see the web protocol rules
in ``engine.chatbot``). File paths and session identifiers never ride
along. The HTTP round-trip itself is the kernel's
(``kernel.web_search`` — the kernel owns every network boundary, so
the engine tree carries no raw-HTTP import); this module
owns the policy around it: key resolution, query clamping, and parsing
the payload into result records. The call is a plain HTTPS request to
Brave, outside the attested enclave; the enclave boundary is unchanged
because raw vault content never travels this path.

Brave Search is used because it sanctions programmatic/agentic access —
it is a real API with an SLA, unlike scraping a search engine's
human-facing pages against its bot defenses. It requires an API key
(``BRAVE_SEARCH_API_KEY``, loaded from the app ``.env``); with no key
configured, or on any network/HTTP failure, ``search`` raises
``WebSearchError`` and the dispatcher fails soft — an empty result the
model handles conversationally, never a blocked turn.
"""
from __future__ import annotations

import html
import os
import re
from dataclasses import dataclass

from kernel.web_search import brave_web_search


# Env var holding the Brave Search API key. Loaded from the app .env by
# the ``engine.config`` import side effect; absent → the tool fails
# soft (never a crash, never a blocked turn).
BRAVE_KEY_ENV = "BRAVE_SEARCH_API_KEY"

# Brave rejects queries beyond 400 chars / 50 words; clamp rather than
# error — a too-long query is a soft preference, and its head carries
# the intent.
MAX_QUERY_CHARS = 400
MAX_QUERY_WORDS = 50


class WebSearchError(RuntimeError):
    """The web search could not produce results: no API key configured,
    a network/HTTP failure, or an unexpected response shape. Callers
    fail soft — the tool returns nothing and the model answers from the
    vault or says the web is unavailable.

    ``reason`` is a coarse, content-free code distinguishing the failure
    class so a fail-soft empty is legible on the job record (#1185): a
    missing/invalid key (``"missing_key"``) is a degraded-tool signal,
    NOT the same condition as a genuine empty result set — which a bare
    exception type name (identical for both) could not tell apart. It
    carries no message text, so nothing sensitive rides on it."""

    def __init__(self, *args, reason: str = "request_failed") -> None:
        super().__init__(*args)
        self.reason = reason


@dataclass(frozen=True)
class WebResult:
    """One search hit: page title, http(s) URL, and the result snippet
    (may be empty when the engine omits one)."""

    title: str
    url: str
    snippet: str


# Brave embeds match-highlight markup (<strong>…</strong>) and HTML
# entities in titles/descriptions; strip to plain text before anything
# reaches the model's CONTEXT or the UI preview.
_TAG_RE = re.compile(r"<[^>]+>")


def _plain(text: str) -> str:
    return html.unescape(_TAG_RE.sub("", text)).strip()


def parse_results(payload: dict) -> list[WebResult]:
    """Brave's web-search JSON → ``WebResult``s, skipping entries with
    no usable URL or title. Tolerant of missing sections (an
    answer-only response carries no ``web`` block → empty list)."""
    results = []
    web = payload.get("web") if isinstance(payload, dict) else None
    rows = web.get("results") if isinstance(web, dict) else None
    for row in rows or []:
        if not isinstance(row, dict):
            continue
        url = str(row.get("url") or "")
        title = _plain(str(row.get("title") or ""))
        if not url.startswith(("http://", "https://")) or not title:
            continue
        results.append(WebResult(
            title=title,
            url=url,
            snippet=_plain(str(row.get("description") or "")),
        ))
    return results


def search(query: str, *, count: int) -> list[WebResult]:
    """Top ``count`` Brave results for ``query``.

    The outbound request carries the query string, the account's API
    key, and static headers — nothing else. Raises ``WebSearchError``
    on any failure (missing key, HTTP status, malformed body); never
    raises anything a dispatcher would have to interpret."""
    if not os.environ.get(BRAVE_KEY_ENV, "").strip():
        raise WebSearchError(
            f"no {BRAVE_KEY_ENV} configured — web search needs a Brave "
            "Search API key in the app .env",
            reason="missing_key",
        )
    query = " ".join(query.split()[:MAX_QUERY_WORDS])[:MAX_QUERY_CHARS]
    try:
        payload = brave_web_search(query, max(1, min(20, count)))
    except Exception as exc:
        # Broad by design at this fail-soft boundary: the kernel lets
        # transport errors (httpx's, JSON decode) propagate raw, and
        # the engine may not import httpx to narrow the catch (trust
        # gate C). Every failure shape means the same thing here: no
        # web results this hop — but it's a real request failure, NOT a
        # config problem, so it reads distinctly from ``missing_key``.
        raise WebSearchError(str(exc), reason="request_failed") from exc
    return parse_results(payload)[:count]


__all__ = [
    "BRAVE_KEY_ENV",
    "WebResult",
    "WebSearchError",
    "parse_results",
    "search",
]
