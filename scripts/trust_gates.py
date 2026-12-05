#!/usr/bin/env python3
"""Trust-surface / supply-chain gates: source-level invariants that keep the
production binary from routing user data to a non-attested provider, leaking a
secret, or pulling test scaffolding into shipped code.

Run in the lint flow (lint.yml) AND as an early step in the release flow
(release.yml), so a release can never be cut from a ref the gate never
inspected. Each check fails the build (nonzero exit) printing the offending
``file:line``.

  (a) The substring ``fireworks`` may not appear anywhere in the repo root
      outside ``testing/``. Fireworks is a third-party cloud LLM provider
      the eval harness (``python/testing/``) uses to score and compare
      model outputs — dev/evaluation infrastructure, never part of the
      shipped product. The production binary routes user data only through
      TEE or LOCAL, so a ``fireworks`` reference outside ``testing/`` means
      a cloud-provider path leaking into the product trust surface; even a
      stray mention is a smell, since the gate is the only structural
      defence against a future bug that wires the deleted provider path
      back in. (``python/testing/`` is withheld from the public mirror, so
      a public reader sees this gate but not the sanctioned eval usage it
      exempts.)

  (b) Production code (``engine/``, ``kernel/``, ``src/``, ``src-tauri/``,
      ``scripts/``) may never import from ``testing/``. The dependency arrow
      goes one way: testing -> production. Without this a test helper could
      be pulled into a pipeline file, re-introducing a forbidden reference
      transitively.

  (c) The pipeline (``python/engine``) may never import the TEE-reaching set
      — cloud/TEE SDKs (T1), raw HTTP (T2), or attestation crypto (T3). All
      network access goes through the kernel (the attested provider for the
      enclave; the sanctioned transport modules for anything else), so an
      un-attested or un-audited call from the engine is structurally
      impossible. No exemptions.

  (d) The substrings ``__import__`` and ``importlib`` may not appear in
      ``engine`` or ``kernel`` (case-insensitive). Dynamic imports name a
      module by an arbitrary expression, so a transport / ``testing`` import
      could hide from gates (b)/(c); banning the tokens keeps the import
      surface statically analyzable.

  (e) No dotenv may be tracked in git. ``.env`` files hold per-user / eval
      keys and are gitignored; once the repo is public a single ``git add
      -f`` would publish a live credential. Fails if git tracks any ``.env``.

  (f) Rust app code (``src-tauri/src``) and frontend code (``src``) may not
      use raw network primitives or hide embedded-interpreter fetches inside
      Rust string literals. Legitimate network is structural: updates go
      through ``tauri_plugin_updater`` and TEE access goes through the Python
      kernel's attested provider; frontend code talks to Rust over IPC.

  (g) Engine/kernel code may not patch Python builtins or interpreter globals.
      If a kernel import needs runtime names, fix the owning module; do not
      shim it through process-global names.

  (h) The dev UI driver (``src-tauri/src/ui_driver.rs``) — the debug-only
      remote-control path ``scripts/app-harness`` uses to click through the
      real app — can never ship. Its ``mod`` line and every call into it must
      carry exactly ``#[cfg(debug_assertions)]``; no Cargo profile may turn
      debug assertions on; the release flows (``release.yml``,
      ``manual-release.sh``) must run ``scripts/assert_no_ui_driver.sh`` on
      the built binary and never build with ``--debug``; the marker that
      script greps for must be the one compiled into the driver; and every
      command registered in lib.rs's ``generate_handler!`` must be
      classified in ``ui_driver::class_of`` (the harness write guard denies
      unclassified commands, so a new command must be classified in the PR
      that adds it).

Run with no arguments to scan the repo from its root. Exit 0 = clean.

No gate has a source-level escape hatch.

Correctness tripwires that are NOT trust-surface (e.g. the React ``listen()``
StrictMode guard) live in ``code_gates.py``.
"""

from __future__ import annotations

import ast
import re
import subprocess
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent

# --- Gate (a): no fireworks refs outside testing/ ---------------

APP_DIR = REPO_ROOT
TESTING_DIR = APP_DIR / "python" / "testing"
TRUST_GUT_TOKENS = re.compile(r"fireworks", re.IGNORECASE)

# This guard lives under scripts/ and must name the forbidden
# providers to forbid them — it's the one file outside testing/
# that legitimately contains the tokens. Exempt it from its own scan.
SELF_PATH = Path(__file__).resolve()

# File extensions worth scanning. Excluded: binary assets (.png, .icns, etc.)
# where a substring match would be noise from PNG metadata or similar.
GATE_A_EXTS = {
    ".py", ".rs", ".js", ".jsx", ".ts", ".tsx",
    ".sh", ".toml", ".json", ".md", ".yml", ".yaml", ".css", ".html",
}

# Vendored / build / venv trees walked from the repo root at dev time.
# None of them ship in the production binary; their contents (third-party
# wheels, Rust build artifacts, JS deps) are not the trust surface this
# gate defends. Skipping them keeps incidental string matches in
# upstream packages (e.g. `rich`'s emoji table contains "fireworks")
# from failing the build. `.git`/`.github` are skipped too: they are not
# the app trust surface, and the release workflow legitimately names the
# providers in comments.
GATE_A_SKIP_DIRS = {
    "target",       # Rust build (src-tauri/target/)
    "node_modules", # JS deps (node_modules/)
    ".venv",        # Python venv
    "binaries",     # Bundled python sidecar (src-tauri/binaries/)
    "__pycache__",
    ".git",         # version-control internals
    ".github",      # CI config (workflows name providers in comments)
}


def _under_skipped_dir(path: Path) -> bool:
    return any(part in GATE_A_SKIP_DIRS for part in path.parts)


def _gate_a_violations() -> list[str]:
    out: list[str] = []
    if not APP_DIR.exists():
        return out
    for path in sorted(APP_DIR.rglob("*")):
        if not path.is_file():
            continue
        if path.suffix not in GATE_A_EXTS:
            continue
        if path.resolve() == SELF_PATH:
            continue
        if _under_skipped_dir(path.relative_to(REPO_ROOT)):
            continue
        try:
            path.resolve().relative_to(TESTING_DIR.resolve())
            # Inside testing/ — skip (testing is the sanctioned home).
            continue
        except ValueError:
            pass
        try:
            text = path.read_text(encoding="utf-8", errors="replace")
        except OSError:
            continue
        for i, line in enumerate(text.splitlines(), 1):
            if TRUST_GUT_TOKENS.search(line):
                out.append(
                    f"{path.relative_to(REPO_ROOT)}:{i}: "
                    f"'fireworks' substring outside testing/ "
                    f"-- the production binary routes only through TEE or "
                    f"LOCAL. Do NOT fix this by renaming or paraphrasing "
                    f"the reference (that defeats the gate, not the leak): "
                    f"the substring is a SYMPTOM that eval-specific logic "
                    f"or rationale is living in the production tree. "
                    f"Remove the eval concept from this code entirely -- "
                    f"describe the mechanism by its engine-level semantics "
                    f"and move the eval-facing story into testing/."
                )
    return out


# --- Gate (b): no testing.* imports / cross-tree references from prod tree -

PRODUCTION_DIRS = (
    APP_DIR / "python" / "engine",
    APP_DIR / "python" / "kernel",
    APP_DIR / "src",
    APP_DIR / "src-tauri",
    APP_DIR / "scripts",
)
PRODUCTION_EXTS = {".py", ".rs", ".js", ".jsx", ".ts", ".tsx"}

# Patterns recognized as production-tree code reaching into testing.
# Each language gets its own matcher because the syntax differs and a
# single regex would either miss real cases or fire on prose / comments.
GATE_B_PATTERNS: dict[str, re.Pattern] = {
    # Python: `from testing.<X> import <names>` or `import testing.<X>` /
    # `import testing` (with or without `as`). The from-branch requires a
    # space after `import` (the imported names follow, unanchored) — an
    # end-of-line anchor there would wrongly require `from testing import`
    # with NOTHING after it and so miss every real `from testing.x import
    # y`. The import-branch stays end-anchored so `import testing_utils`
    # (a different package) can't trip it.
    ".py": re.compile(
        r"^\s*(?:from\s+testing(?:\.\S+)?\s+import\s|"
        r"import\s+testing(?:\.\S+)?(?:\s+as\s+\w+)?\s*(?:$|#))"
    ),
    # Rust: `use testing::...` or `use crate::testing::...`. The crate
    # form is what a production module would write when reaching across
    # to a sibling-module sub-tree.
    ".rs": re.compile(r"^\s*use\s+(?:crate::)?testing(?:::\w+)+\s*;"),
    # JS / TS: `import ... from "../testing/..."` or relative paths
    # ending in `/testing/...`. We match the segment defensively so a
    # variable named `testing` in code doesn't trigger.
    ".js":  re.compile(r"""(?:from|require\()\s*["'][^"']*?/testing/"""),
    ".jsx": re.compile(r"""(?:from|require\()\s*["'][^"']*?/testing/"""),
    ".ts":  re.compile(r"""(?:from|require\()\s*["'][^"']*?/testing/"""),
    ".tsx": re.compile(r"""(?:from|require\()\s*["'][^"']*?/testing/"""),
}


def _gate_b_violations() -> list[str]:
    out: list[str] = []
    for prod_dir in PRODUCTION_DIRS:
        if not prod_dir.exists():
            continue
        for path in sorted(prod_dir.rglob("*")):
            if not path.is_file():
                continue
            if _under_skipped_dir(path.relative_to(REPO_ROOT)):
                continue
            pattern = GATE_B_PATTERNS.get(path.suffix)
            if pattern is None:
                continue
            try:
                text = path.read_text(encoding="utf-8", errors="replace")
            except OSError:
                continue
            for i, line in enumerate(text.splitlines(), 1):
                if pattern.search(line):
                    out.append(
                        f"{path.relative_to(REPO_ROOT)}:{i}: "
                        f"production-tree file references `testing` -- "
                        f"the dependency arrow only goes one way "
                        f"(testing -> production); test infrastructure "
                        f"belongs under testing/."
                    )
    return out


# --- Gate (c): the pipeline (engine) never imports the TEE-reaching set -----
#
# The pipeline layer (python/engine — everything above job execution) may
# not import anything that reaches a model endpoint, does raw network I/O,
# or runs attestation/trust crypto. All of that goes through the kernel's
# attested provider, so an un-attested call is structurally impossible:
# no code above job execution can even import a transport that reaches the
# enclave. ENFORCING — a violation fails the build (#909).
#
# Scope is the engine, NOT scripts: scripts/ is dev/release tooling, not
# the user-data pipeline. The kernel is the sanctioned home for the
# transport set and is not scanned.
#
# The scan is AST-based (walks every Import / ImportFrom node, including
# imports nested inside functions) — a top-level `^import` grep would miss
# the lazy `from tinfoil import TinfoilAI` that llm.py / attestation.py do
# inside functions. The forbidden set is an explicit list on top of an
# otherwise-stdlib network surface. Local inference (ollama / mlx) is ALLOWED
# in the engine — local is in-process / localhost, nothing to attest — but
# engine code still may not import raw network primitives directly.

GATE_C_PIPELINE_DIRS = (
    REPO_ROOT / "python" / "engine",
)
# Sub-dirs skipped inside the pipeline: test trees (test code may stub a
# provider) and bytecode caches.
GATE_C_SKIP_DIRS = {"tests", "__pycache__"}

# Forbidden module dotted-prefix -> (tier, reason). A prefix matches an
# import of itself or any submodule (`tinfoil` matches `tinfoil.x`;
# `urllib.request` matches it exactly but NOT the stdlib-safe
# `urllib.parse`). Tiers mirror the #909 deny-list. Local inference
# (Tier 3: ollama / mlx) is intentionally NOT here — local is allowed in
# the engine.
GATE_C_FORBIDDEN: dict[str, tuple[str, str]] = {
    # T1 — cloud / TEE model SDKs (the un-attested-call vector). Importing
    # the RAW SDK is forbidden; going through the kernel (e.g.
    # `from kernel.tinfoil_provider import TinfoilProvider`) is ALLOWED —
    # the kernel is the sanctioned, attested transport boundary.
    "tinfoil":          ("T1", "TEE transport SDK"),
    "openai":           ("T1", "cloud model SDK (raw base_url)"),
    "anthropic":        ("T1", "cloud model SDK"),
    "fireworks":        ("T1", "cloud model SDK"),
    "fireworks_ai":     ("T1", "cloud model SDK"),
    # T2 — raw HTTP (the tier that makes the gate real).
    "httpx":            ("T2", "raw HTTP"),
    "httpcore":         ("T2", "raw HTTP"),
    "requests":         ("T2", "raw HTTP"),
    "aiohttp":          ("T2", "raw HTTP"),
    "urllib3":          ("T2", "raw HTTP"),
    "http.client":      ("T2", "raw HTTP (stdlib)"),
    "urllib.request":   ("T2", "raw HTTP (stdlib)"),
    "urllib.error":     ("T2", "raw HTTP (stdlib)"),
    # T3 — attestation / trust crypto (kernel-owned).
    "sigstore":         ("T3", "attestation trust crypto"),
    "rfc3161_client":   ("T3", "attestation trust crypto"),
    "tuf":              ("T3", "attestation trust crypto"),
    "securesystemslib": ("T3", "attestation trust crypto"),
    "cryptography":     ("T3", "crypto (judgment)"),
    "OpenSSL":          ("T3", "pyopenssl (judgment)"),
}


def _gate_c_imported_paths(node: ast.AST) -> list[str]:
    """Dotted module path(s) a single import node brings into scope.

    For ``from X import a, b`` both ``X`` and ``X.a`` / ``X.b`` are
    returned, so a forbidden submodule is caught whether it's the
    `from`-target or one of the names. Relative imports (``level > 0``)
    return nothing — they cannot reach a top-level transport package."""
    paths: list[str] = []
    if isinstance(node, ast.Import):
        for a in node.names:
            paths.append(a.name)
    elif isinstance(node, ast.ImportFrom):
        if node.level:
            return paths
        mod = node.module or ""
        if mod:
            paths.append(mod)
            for a in node.names:
                paths.append(f"{mod}.{a.name}")
    return paths


def _gate_c_match(dotted: str) -> tuple[str, str, str] | None:
    """Return ``(prefix, tier, reason)`` if ``dotted`` hits a forbidden
    prefix, else None."""
    for prefix, (tier, why) in GATE_C_FORBIDDEN.items():
        if dotted == prefix or dotted.startswith(prefix + "."):
            return prefix, tier, why
    return None


def _gate_c_violations() -> list[str]:
    # The engine reaches the enclave through NOTHING but the kernel's attested
    # provider — no exemptions.
    out: list[str] = []
    for base in GATE_C_PIPELINE_DIRS:
        if not base.exists():
            continue
        for path in sorted(base.rglob("*.py")):
            rel = path.relative_to(base)
            if set(rel.parts[:-1]) & GATE_C_SKIP_DIRS:
                continue
            try:
                src = path.read_text(encoding="utf-8", errors="replace")
            except OSError:
                continue
            try:
                tree = ast.parse(src, filename=str(path))
            except SyntaxError:
                continue
            for node in ast.walk(tree):
                if not isinstance(node, (ast.Import, ast.ImportFrom)):
                    continue
                seen: set[str] = set()
                for dotted in _gate_c_imported_paths(node):
                    hit = _gate_c_match(dotted)
                    if not hit or hit[0] in seen:
                        continue
                    prefix, tier, why = hit
                    seen.add(prefix)
                    rel_repo = str(path.relative_to(REPO_ROOT))
                    out.append(
                        f"{rel_repo}:{node.lineno}: "
                        f"[{tier}] pipeline imports `{dotted}` ({why}) -- "
                        f"the engine may not reach the enclave; route this "
                        f"through the kernel's attested provider."
                    )
    return out


# --- Gate (d): no dynamic-import tokens in engine or kernel -----------------
#
# The substrings ``__import__`` and ``importlib`` may not appear ANYWHERE in
# the engine or kernel trees (case-insensitive) — a hard token ban, exactly
# like gate (a)'s ``fireworks``, with no escape hatch. Both are dynamic-import
# mechanisms: ``__import__(name)`` / ``importlib.import_module(name)`` import a
# module named by an arbitrary expression, so a transport (or ``testing``)
# import can hide behind a variable / loop / env-var string that the static
# import gates (g, f) cannot resolve (e.g.
# ``for d in ("openai", "anthropic"): __import__(d)`` or
# ``importlib.import_module(os.environ["X"])``). Banning the tokens outright
# keeps the import surface of engine + kernel fully statically analyzable,
# which is the only thing that makes gates (g) and (f) sound. Tests under
# these trees are scanned too — there is no reason to spell an import that way.

GATE_D_DIRS = (
    REPO_ROOT / "python" / "engine",
    REPO_ROOT / "python" / "kernel",
)
GATE_D_SKIP_DIRS = {"__pycache__"}
GATE_D_TOKENS = re.compile(r"__import__|importlib", re.IGNORECASE)


def _gate_d_violations() -> list[str]:
    out: list[str] = []
    for base in GATE_D_DIRS:
        if not base.exists():
            continue
        for path in sorted(base.rglob("*.py")):
            rel = path.relative_to(base)
            if set(rel.parts[:-1]) & GATE_D_SKIP_DIRS:
                continue
            try:
                text = path.read_text(encoding="utf-8", errors="replace")
            except OSError:
                continue
            for i, line in enumerate(text.splitlines(), 1):
                m = GATE_D_TOKENS.search(line)
                if m:
                    out.append(
                        f"{path.relative_to(REPO_ROOT)}:{i}: "
                        f"'{m.group(0)}' is banned in engine/kernel -- dynamic "
                        f"imports hide the import surface from the trust gates; "
                        f"use a normal `import`."
                    )
    return out


# --- Gate (e): no tracked .env ----------------------------------------------

# Any tracked file whose basename ends in `.env` (covers `.env`, `oss/.env`,
# `foo.env`). `.env.example`-style templates end in `.example`, not `.env`.
GATE_E_DOTENV = re.compile(r"(?:^|/)[^/]*\.env$")


def _gate_e_violations() -> list[str]:
    try:
        tracked = subprocess.run(
            ["git", "ls-files"],
            cwd=REPO_ROOT,
            capture_output=True,
            text=True,
            check=True,
        ).stdout.splitlines()
    except (OSError, subprocess.CalledProcessError):
        # Not a git checkout (e.g. an unpacked release tarball) -> nothing
        # to assert about tracked files.
        return []
    return [
        f"{rel}: a dotenv is tracked -- `.env` files hold keys and must "
        f"stay gitignored. Remove with `git rm --cached`."
        for rel in tracked
        if GATE_E_DOTENV.search(rel)
    ]


# --- Gate (f): app code never uses raw network primitives --------------------

GATE_F_RUST_DIRS = (
    REPO_ROOT / "src-tauri" / "src",
)
GATE_F_FRONTEND_DIRS = (
    REPO_ROOT / "src",
)
GATE_F_SKIP_DIRS = {"target", "__pycache__"}
GATE_F_RAW_NET = re.compile(
    r"\b(?:reqwest|ureq|hyper|isahc|curl|TcpStream|socket)\b|std::net"
)
GATE_F_EMBEDDED_FETCH = re.compile(
    r"\b(?:urllib|urlopen|requests|httpx|socket)\b"
)
GATE_F_FRONTEND_EXTS = {".js", ".jsx", ".ts", ".tsx"}
GATE_F_FRONTEND_NET = re.compile(
    r"\b(?:fetch\s*\(|XMLHttpRequest\b|WebSocket\b|EventSource\b|axios\b)"
    r"|navigator\s*\.\s*sendBeacon\s*\("
)
GATE_F_FRONTEND_DYNAMIC_IMPORT_URL = re.compile(
    r"\bimport\s*\(\s*[\"'`]https?://"
)


def _strip_line_comment(line: str) -> str:
    quote: str | None = None
    escaped = False
    i = 0
    while i < len(line):
        c = line[i]
        if quote:
            if escaped:
                escaped = False
            elif c == "\\":
                escaped = True
            elif c == quote:
                quote = None
            i += 1
            continue
        if line.startswith("//", i):
            return line[:i]
        if c in {"'", '"', "`"}:
            quote = c
        i += 1
    return line


def _gate_f_violations() -> list[str]:
    out: list[str] = []
    for base in GATE_F_RUST_DIRS:
        if not base.exists():
            continue
        for path in sorted(base.rglob("*.rs")):
            rel = path.relative_to(base)
            if set(rel.parts[:-1]) & GATE_F_SKIP_DIRS:
                continue
            try:
                lines = path.read_text(encoding="utf-8", errors="replace").splitlines()
            except OSError:
                continue
            for i, line in enumerate(lines, 1):
                # Ignore line comments so rationale can name libraries without
                # tripping the gate. String literals are preserved.
                code = _strip_line_comment(line)
                raw = GATE_F_RAW_NET.search(code)
                embedded = GATE_F_EMBEDDED_FETCH.search(code)
                if not raw and not embedded:
                    continue
                token = (raw or embedded).group(0)
                reason = (
                    "raw Rust network primitive"
                    if raw else "embedded-interpreter fetch primitive"
                )
                out.append(
                    f"{path.relative_to(REPO_ROOT)}:{i}: "
                    f"Rust network gate found `{token}` ({reason}) -- "
                    f"Rust app code may not open raw network paths. Route TEE "
                    f"access through the Python kernel's attested provider; "
                    f"updates must stay inside tauri_plugin_updater."
                )
    for base in GATE_F_FRONTEND_DIRS:
        if not base.exists():
            continue
        for path in sorted(base.rglob("*")):
            rel = path.relative_to(base)
            if set(rel.parts[:-1]) & GATE_F_SKIP_DIRS:
                continue
            if path.suffix not in GATE_F_FRONTEND_EXTS:
                continue
            try:
                lines = path.read_text(encoding="utf-8", errors="replace").splitlines()
            except OSError:
                continue
            for i, line in enumerate(lines, 1):
                code = _strip_line_comment(line)
                primitive = GATE_F_FRONTEND_NET.search(code)
                dynamic_import = GATE_F_FRONTEND_DYNAMIC_IMPORT_URL.search(code)
                if not primitive and not dynamic_import:
                    continue
                token = (primitive or dynamic_import).group(0)
                reason = (
                    "frontend raw network primitive"
                    if primitive else "URL dynamic import"
                )
                out.append(
                    f"{path.relative_to(REPO_ROOT)}:{i}: "
                    f"frontend network gate found `{token}` ({reason}) -- "
                    f"frontend code must not open raw network paths; use the "
                    f"Rust IPC surface. Display-only URL literals are fine, "
                    f"but network primitives are not."
                )
    return out


# --- Gate (g): engine/kernel never patches Python interpreter globals --------

GATE_G_DIRS = (
    REPO_ROOT / "python" / "engine",
    REPO_ROOT / "python" / "kernel",
)
GATE_G_FILES = (
    REPO_ROOT / "python" / "conftest.py",
)
GATE_G_SKIP_DIRS = {"__pycache__"}


def _gate_g_hit(node: ast.AST) -> tuple[str, int] | None:
    if isinstance(node, ast.Import):
        for alias in node.names:
            if alias.name == "builtins":
                return "import builtins", node.lineno
    elif isinstance(node, ast.ImportFrom):
        if node.level == 0 and node.module == "builtins":
            return "from builtins import", node.lineno
    elif isinstance(node, ast.Attribute):
        if isinstance(node.value, ast.Name):
            if node.value.id == "builtins":
                return "builtins.<name>", node.lineno
            if node.value.id == "__builtins__":
                return "__builtins__.<name>", node.lineno
    elif isinstance(node, ast.Subscript):
        if isinstance(node.value, ast.Name) and node.value.id == "__builtins__":
            return "__builtins__[...]", node.lineno
    return None


def _gate_g_scan_paths() -> list[Path]:
    paths: list[Path] = []
    for base in GATE_G_DIRS:
        if not base.exists():
            continue
        for path in sorted(base.rglob("*.py")):
            rel = path.relative_to(base)
            if set(rel.parts[:-1]) & GATE_G_SKIP_DIRS:
                continue
            paths.append(path)
    for path in GATE_G_FILES:
        if path.exists() and path.is_file():
            paths.append(path)
    return paths


def _gate_g_violations() -> list[str]:
    out: list[str] = []
    for path in _gate_g_scan_paths():
        try:
            src = path.read_text(encoding="utf-8", errors="replace")
        except OSError:
            continue
        try:
            tree = ast.parse(src, filename=str(path))
        except SyntaxError:
            continue
        for node in ast.walk(tree):
            hit = _gate_g_hit(node)
            if not hit:
                continue
            token, lineno = hit
            out.append(
                f"{path.relative_to(REPO_ROOT)}:{lineno}: "
                f"code references `{token}` -- do not patch Python builtins "
                f"or interpreter globals from engine, kernel, or test "
                f"configuration. Fix the owning module instead."
            )
    return out


# --- Gate (h): the dev UI driver never ships -------------------------------

GATE_H_CFG = "#[cfg(debug_assertions)]"
GATE_H_REF = re.compile(r"\bui_driver\b")
GATE_H_MARKER_RS = re.compile(r'MARKER:\s*&str\s*=\s*"([^"]+)"')
GATE_H_MARKER_SH = re.compile(r'^MARKER="([^"]+)"', re.MULTILINE)
GATE_H_DEBUG_ASSERTIONS_ON = re.compile(r"^\s*debug-assertions\s*=\s*true\b")
GATE_H_ASSERT_SCRIPT = Path("scripts") / "assert_no_ui_driver.sh"
GATE_H_HANDLER = re.compile(r"generate_handler!\[(.*?)\]", re.DOTALL)
GATE_H_CLASS_FN = re.compile(r"fn class_of\(cmd: &str\)(.*?)\n\}\n", re.DOTALL)
# Each release flow must INVOKE the assert on its shipped binary, as a
# top-level command that fails the flow — a mere mention doesn't count.
GATE_H_RELEASE_FLOWS = {
    Path(".github") / "workflows" / "release.yml": re.compile(
        r'^\s+run:\s*(\./)?scripts/assert_no_ui_driver\.sh\s+"\$APP_PATH/Contents/MacOS/basevault"\s*$'),
    Path("scripts") / "manual-release.sh": re.compile(
        r'^"\$APP_DIR/scripts/assert_no_ui_driver\.sh"\s+"\$RELEASE_APP/Contents/MacOS/basevault"\s*$'),
}


def _gate_h_code_lines(path: Path, comment: str) -> list[tuple[int, str]]:
    out = []
    for n, line in enumerate(path.read_text(errors="replace").splitlines(), 1):
        if comment == "//":
            code = _strip_line_comment(line)
        else:  # shell / YAML / TOML: drop whole-line comments
            code = "" if line.lstrip().startswith("#") else line
        if code.strip():
            out.append((n, code))
    return out


def _gate_h_code(text: str) -> str:
    """`text` with Rust line and block comments removed."""
    text = re.sub(r"/\*.*?\*/", " ", text, flags=re.DOTALL)
    return "\n".join(_strip_line_comment(line) for line in text.splitlines()) + "\n"


def _gate_h_registrations(block: str) -> tuple[set[str], list[str]]:
    """Command names in a generate_handler! list (comma-separated, any
    layout; a path registers its last segment), plus unparseable entries."""
    names, bad = set(), []
    for tok in _gate_h_code(block).split(","):
        tok = tok.strip()
        if not tok:
            continue
        if re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]*(::[A-Za-z_][A-Za-z0-9_]*)*", tok):
            names.add(tok.rsplit("::", 1)[-1])
        else:
            bad.append(tok)
    return names, bad


def _gate_h_classified(body: str) -> set[str]:
    """Names class_of classifies: string literals in its match arms' patterns
    (comments removed; arm results are class names, never strings)."""
    names: set[str] = set()
    for arm in _gate_h_code(body).split("=>")[:-1]:
        pattern = arm.rsplit(",", 1)[-1] if "," in arm else arm
        names.update(re.findall(r'"([a-z_][a-z0-9_]*)"', pattern))
    return names


def _gate_h_violations() -> list[str]:
    src = REPO_ROOT / "src-tauri" / "src"
    driver = src / "ui_driver.rs"
    if not driver.exists():
        return []
    v: list[str] = []
    for path in sorted(src.rglob("*.rs")):
        if path == driver:
            continue
        rel = path.relative_to(REPO_ROOT)
        lines = _gate_h_code_lines(path, "//")
        for i, (n, code) in enumerate(lines):
            if not GATE_H_REF.search(code) or code.strip() == GATE_H_CFG:
                continue
            prev = lines[i - 1][1].strip() if i else ""
            if prev != GATE_H_CFG:
                v.append(f"{rel}:{n}: ui_driver reference must be directly under "
                         f"`{GATE_H_CFG}` (the driver may not exist in release builds)")
    lib = src / "lib.rs"
    # The ACTIVE invocation: comments removed first, and exactly one.
    handlers = list(GATE_H_HANDLER.finditer(_gate_h_code(lib.read_text()))) if lib.exists() else []
    handler = handlers[0] if len(handlers) == 1 else None
    if len(handlers) != 1:
        v.append(f"src-tauri/src/lib.rs: expected exactly one generate_handler! invocation, found {len(handlers)}; "
                 "gate (h) can't take the command inventory")
    class_fn = GATE_H_CLASS_FN.search(_gate_h_code(driver.read_text()))
    if handler:
        registered, bad = _gate_h_registrations(handler.group(1))
        for tok in bad:
            v.append(f"src-tauri/src/lib.rs: can't parse generate_handler! entry {tok!r}; "
                     "gate (h) refuses a partial command inventory")
        if not class_fn:
            v.append("src-tauri/src/ui_driver.rs: class_of not found; gate (h) can't check command classification")
        classified = _gate_h_classified(class_fn.group(1)) if class_fn else set()
        for name in sorted(registered - classified):
            v.append(f"src-tauri/src/lib.rs: command `{name}` is registered but not classified in "
                     "ui_driver::class_of (the harness write guard denies unclassified commands)")
    m_rs = GATE_H_MARKER_RS.search(driver.read_text())
    script = REPO_ROOT / GATE_H_ASSERT_SCRIPT
    m_sh = GATE_H_MARKER_SH.search(script.read_text()) if script.exists() else None
    if not m_rs or not m_sh or m_rs.group(1) != m_sh.group(1):
        v.append(f"{GATE_H_ASSERT_SCRIPT}: MARKER must equal ui_driver.rs MARKER "
                 f"(driver {m_rs and m_rs.group(1)!r}, script {m_sh and m_sh.group(1)!r})")
    cargo = REPO_ROOT / "src-tauri" / "Cargo.toml"
    if cargo.exists():
        for n, code in _gate_h_code_lines(cargo, "#"):
            if GATE_H_DEBUG_ASSERTIONS_ON.search(code):
                v.append(f"src-tauri/Cargo.toml:{n}: debug-assertions = true would compile the dev UI driver in")
    for rel, invocation in GATE_H_RELEASE_FLOWS.items():
        path = REPO_ROOT / rel
        if not path.exists():
            v.append(f"{rel}: release flow missing — gate (h) can't verify it runs {GATE_H_ASSERT_SCRIPT}")
            continue
        lines = _gate_h_code_lines(path, "#")
        hits = [i for i, (_n, code) in enumerate(lines) if invocation.search(code)]
        if not hits:
            v.append(f"{rel}: must invoke {GATE_H_ASSERT_SCRIPT} on the shipped binary "
                     f"(expected a line matching {invocation.pattern!r})")
        if rel.suffix == ".sh" and not any(re.match(r"^set -[a-z]*e", c) for _n, c in lines):
            v.append(f"{rel}: needs `set -e` so a failed assert stops the release")
        if rel.suffix == ".yml":
            for i in hits:  # the step's neighbourhood must not swallow failure
                near = " ".join(c for _n, c in lines[max(0, i - 3): i + 4])
                if "continue-on-error" in near:
                    v.append(f"{rel}:{lines[i][0]}: the assert step must not continue-on-error")
        for n, code in lines:
            if re.search(r"(^|\s)--debug\b", code):
                v.append(f"{rel}:{n}: release flow builds with --debug (would ship the dev UI driver)")
    return v


def main() -> int:
    violations = (
        _gate_a_violations() + _gate_b_violations() + _gate_c_violations()
        + _gate_d_violations() + _gate_e_violations() + _gate_f_violations()
        + _gate_g_violations() + _gate_h_violations()
    )
    if not violations:
        print("trust_gates: clean (gates a + b + c + d + e + f + g + h)")
        return 0
    print("trust_gates: FAIL\n")
    for v in violations:
        print(f"  {v}")
    print(
        "\nFix the site. The trust gates have no escape hatch: this "
        "trust-surface boundary is what keeps the production binary from "
        "routing user data to a non-attested provider or shipping a secret."
    )
    return 1


if __name__ == "__main__":
    sys.exit(main())
