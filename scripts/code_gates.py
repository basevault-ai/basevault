#!/usr/bin/env python3
"""Code-correctness gates: source-level tripwires for recurring bug shapes.

Run in the lint + test flow (lint.yml + the test_code_gates.py pytest); fails
the build (nonzero exit) printing the offending ``file:line``. These are
correctness tripwires, NOT the trust-surface boundary — that lives in
``trust_gates.py`` (which additionally gates the release flow).

  (a) A Tauri ``listen()`` subscription inside a React ``useEffect`` that
      lacks the ``cancelled`` guard. ``listen()`` is async; under StrictMode's
      mount->cleanup->remount the cleanup runs before the listen promise
      resolves, leaving the first subscription live alongside the remount's
      second one -> every event handled twice.

Escape hatch (precise, not a blanket ban): ``// ci-allow:listen-guard -
<reason>`` anywhere in the effect. Run with no args to scan from repo root.

  (c) A file-reading Tauri command served on the main thread. A non-async
      ``#[tauri::command]`` runs on the main thread, which also delivers every
      click and keystroke; the page re-issues the vault/run readers every
      250-500 ms while a job runs, and on a real-size vault that kept the main
      thread busy for minutes. The reader modules hold plain functions only.
      Every command in ``OFF_MAIN_READS`` is registered as
      ``read_cmds::<name>``, and its entry point in
      ``src-tauri/src/read_cmds.rs`` is an ``async fn`` whose whole body is
      ``off_main(...).await``.
"""

from __future__ import annotations

import os
import re
import subprocess
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent

# --- Gate (a): listen()-in-useEffect cancelled guard ------------------------

SRC_DIR = REPO_ROOT / "src"
LISTEN_CALL = re.compile(r"\blisten\s*\(")


def _effect_body_spans(text: str) -> list[tuple[int, int]]:
    """(start, end) char spans of every useEffect arrow-fn body, by
    brace-matching while skipping strings and comments so braces inside
    them don't throw the depth count off."""
    spans: list[tuple[int, int]] = []
    for m in re.finditer(r"\buseEffect\s*\(", text):
        j = text.find("{", m.end())
        if j == -1:
            continue
        depth = 0
        i = j
        n = len(text)
        while i < n:
            c = text[i]
            if c in "'\"`":
                quote = c
                i += 1
                while i < n and text[i] != quote:
                    if text[i] == "\\":
                        i += 1
                    i += 1
            elif c == "/" and i + 1 < n and text[i + 1] == "/":
                i = text.find("\n", i)
                if i == -1:
                    i = n
            elif c == "/" and i + 1 < n and text[i + 1] == "*":
                end = text.find("*/", i + 2)
                i = n if end == -1 else end + 1
            elif c == "{":
                depth += 1
            elif c == "}":
                depth -= 1
                if depth == 0:
                    spans.append((j, i))
                    break
            i += 1
    return spans


def _gate_a_violations() -> list[str]:
    out: list[str] = []
    for path in sorted(SRC_DIR.rglob("*.js")) + sorted(SRC_DIR.rglob("*.jsx")):
        name = path.name
        if name.endswith((".test.js", ".test.jsx")):
            continue
        text = path.read_text(encoding="utf-8")
        for start, end in _effect_body_spans(text):
            body = text[start:end]
            lm = LISTEN_CALL.search(body)
            if not lm:
                continue
            if "ci-allow:listen-guard" in body:
                continue
            # The canonical f30faca fix introduces a `cancelled` flag the
            # late-resolving .then() checks to tear its own sub down.
            if re.search(r"\bcancelled\b", body):
                continue
            line = text.count("\n", 0, start + lm.start()) + 1
            out.append(
                f"{path.relative_to(REPO_ROOT)}:{line}: listen() in a "
                f"useEffect with no `cancelled` guard (StrictMode "
                f"double-subscribe -> doubled events)"
            )
    return out


# --- Gate (b): no real names / PII in tracked source ------------------------
#
# Hard rule (STYLE.md § "No real names or PII in tracked code"). The
# forbidden-names list is NEVER tracked: it comes from the local-only
# data/leak_guard_names.txt, or the LEAK_GUARD_NAMES env (comma-separated) —
# the value CI feeds from a repo secret. Fail-closed IN CI: a run with no
# list is a misconfiguration, not a pass. Outside CI (fresh clone with no
# list) the gate is a no-op so it never blocks someone who lacks the names.
# Hits are reported as `file:line` only, never the name, so a public CI log
# can't leak the very string it guards (grep locally to find which).

_NAMES_FILE = REPO_ROOT / "data" / "leak_guard_names.txt"


def _forbidden_names() -> list[str]:
    """Configured names: the local data file (one per line, `#` comments ok),
    else the LEAK_GUARD_NAMES env var (comma-separated). Trimmed, empties out."""
    try:
        raw = [ln.split("#", 1)[0]
               for ln in _NAMES_FILE.read_text(encoding="utf-8").splitlines()]
    except OSError:
        raw = os.environ.get("LEAK_GUARD_NAMES", "").split(",")
    return [n.strip() for n in raw if n.strip()]


def _word_bounded(name: str) -> re.Pattern:
    # (?:^|[^a-z])<name>(?:[^a-z]|$), case-insensitive so the [^a-z] boundary
    # rejects A-Z too -> a short name never fires inside a longer word. Escaped
    # so a literal value stays literal.
    return re.compile(r"(?:^|[^a-z])" + re.escape(name) + r"(?:[^a-z]|$)", re.I)


def _name_leak_hits(names: list[str]) -> list[str]:
    """`file:line` (name REDACTED) for every tracked line matching a name.
    Skips binaries (NUL heuristic) and this file."""
    if not names:
        return []
    pats = [_word_bounded(n) for n in names]
    try:
        tracked = subprocess.run(
            ["git", "ls-files"], cwd=REPO_ROOT, check=True,
            capture_output=True, text=True,
        ).stdout.splitlines()
    except (OSError, subprocess.CalledProcessError):
        return []
    try:
        self_rel = str(Path(__file__).resolve().relative_to(REPO_ROOT))
    except ValueError:
        self_rel = None  # scanning a different root (tests) — nothing to skip
    out: list[str] = []
    for rel in tracked:
        if rel == self_rel:
            continue
        try:
            data = (REPO_ROOT / rel).read_bytes()
        except OSError:
            continue
        if b"\x00" in data[:8192]:
            continue
        for i, line in enumerate(data.decode("utf-8", "replace").splitlines(), 1):
            if any(p.search(line) for p in pats):
                out.append(f"{rel}:{i}: forbidden personal name (name-leak gate)")
    return out


def _in_ci() -> bool:
    return bool(os.environ.get("GITHUB_ACTIONS") or os.environ.get("CI"))


def _gate_b_violations() -> list[str]:
    names = _forbidden_names()
    if not names:
        if _in_ci():
            return ["(config): LEAK_GUARD_NAMES secret not set — the name-leak "
                    "gate cannot enforce (fail-closed; set it in repo secrets)"]
        return []  # no list locally / fresh clone: no-op
    return _name_leak_hits(names)


# --- Gate (c): file-reading commands stay off the main thread ---------------

RUST_SRC_DIR = REPO_ROOT / "src-tauri" / "src"
# Modules whose commands are all filesystem readers: no command lives there.
READER_MODULES = ("run_read.rs", "runs.rs", "jobs.rs", "inputs.rs")
READ_CMDS = "read_cmds.rs"
COMMAND_ATTR = re.compile(r"^\s*#\[tauri::command(\([^)]*\))?\]")
# The commands served off the main thread. Each must be registered as
# `read_cmds::<name>` and its entry point must only hand the read to
# off_main(). Moving a read command off the main thread = add it here.
OFF_MAIN_READS = frozenset("""
    list_jobs list_runs read_run_llm_stats chatbot_list_runs staged_files_needing_ingest
    expand_paths stat_paths estimate_work vault_export_source
    list_run_tree list_source_tree list_vault_inputs list_vault_input_sections
    read_run_preprocessed_inputs read_source_preprocessed_inputs read_run_file read_source_file
    read_run_facts read_source_facts read_run_facts_for_topic read_source_facts_for_topic
    read_run_facts_all read_source_facts_all read_run_entities read_source_entities
    read_run_entity read_source_entity read_run_patterns_for_topic read_source_patterns_for_topic
    read_run_patterns_all read_source_patterns_all read_run_insights read_source_insights
    read_run_actions read_source_actions
""".split())
# The whole body of an entry point: one off_main(...) call, awaited.
OFF_MAIN_BODY = re.compile(r"off_main\((?:[^;{}]|\{[^;{}]*\})*\)\.await\??")


def _strip_rust_comments(text: str) -> str:
    text = re.sub(r"/\*.*?\*/", " ", text, flags=re.S)
    return re.sub(r"//[^\n]*", "", text)


def _handler_registrations(lib_text: str) -> list[str]:
    code = _strip_rust_comments(lib_text)
    m = re.search(r"tauri::generate_handler!\[(.*?)\]", code, flags=re.S)
    if not m:
        return []
    return [t.strip() for t in m.group(1).split(",") if t.strip()]


def _entry_points(text: str) -> dict[str, tuple[int, str, str]]:
    """name -> (line, signature, body) for every #[tauri::command] fn."""
    out: dict[str, tuple[int, str, str]] = {}
    code = _strip_rust_comments(text)
    for m in re.finditer(r"#\[tauri::command(?:\([^)]*\))?\]\s*([^{;]*?\bfn\s+(\w+)\s*\([^{]*)\{", code):
        depth, i = 1, m.end()
        while i < len(code) and depth:
            depth += {"{": 1, "}": -1}.get(code[i], 0)
            i += 1
        line = code.count("\n", 0, m.start()) + 1
        out[m.group(2)] = (line, m.group(1), code[m.end():i - 1].strip())
    return out


def _gate_c_violations() -> list[str]:
    out: list[str] = []
    for name in READER_MODULES:
        path = RUST_SRC_DIR / name
        if not path.exists():
            continue
        for n, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
            if COMMAND_ATTR.match(line):
                out.append(
                    f"{path.relative_to(REPO_ROOT)}:{n}: #[tauri::command] in a reader module "
                    f"runs on the main thread; register an async entry point in "
                    f"src-tauri/src/{READ_CMDS} instead"
                )
    lib = RUST_SRC_DIR / "lib.rs"
    regs = _handler_registrations(lib.read_text(encoding="utf-8")) if lib.exists() else []
    by_name: dict[str, list[str]] = {}
    for tok in regs:
        by_name.setdefault(tok.rsplit("::", 1)[-1], []).append(tok)
    rel_lib = lib.relative_to(REPO_ROOT) if lib.exists() else "src-tauri/src/lib.rs"
    for name in sorted(OFF_MAIN_READS):
        toks = by_name.get(name, [])
        if toks != [f"read_cmds::{name}"]:
            out.append(
                f"{rel_lib}: `{name}` must be registered exactly as `read_cmds::{name}` "
                f"(found {toks or 'no registration'}) so it runs off the main thread"
            )
    path = RUST_SRC_DIR / READ_CMDS
    entries = _entry_points(path.read_text(encoding="utf-8")) if path.exists() else {}
    for name in sorted(OFF_MAIN_READS):
        rel = path.relative_to(REPO_ROOT) if path.exists() else f"src-tauri/src/{READ_CMDS}"
        if name not in entries:
            out.append(f"{rel}: no entry point for `{name}`")
            continue
        line, sig, body = entries[name]
        if not re.search(r"\basync\s+fn\b", sig) or not OFF_MAIN_BODY.fullmatch(body):
            out.append(
                f"{rel}:{line}: `{name}` must be an `async fn` whose whole body is "
                f"`off_main(...).await` (the read runs on the blocking pool, nothing inline)"
            )
    return out

def main() -> int:
    listen_violations = _gate_a_violations()
    name_leaks = _gate_b_violations()
    main_thread_reads = _gate_c_violations()
    if not listen_violations and not name_leaks and not main_thread_reads:
        print("code_gates: clean (gates a, b, c)")
        return 0
    print("code_gates: FAIL\n")
    for v in listen_violations:
        print(f"  {v}")
    for v in name_leaks:
        print(f"  {v}")
    for v in main_thread_reads:
        print(f"  {v}")
    if listen_violations:
        print(
            "\nGate (a): fix the listen() site, or add an inline "
            "`// ci-allow:listen-guard - <reason>` in the effect."
        )
    if name_leaks:
        print(
            "\nGate (b): remove the personal name (STYLE.md § No real names). "
            "The file:line is shown above with the name withheld — grep your "
            "local names list against it to find which."
        )
    if main_thread_reads:
        print(
            "\nGate (c): serve the reader from src-tauri/src/read_cmds.rs as an "
            "`async fn` that calls off_main(), so it never blocks the main thread."
        )
    return 1


if __name__ == "__main__":
    sys.exit(main())
