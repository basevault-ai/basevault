"""Tests for scripts/trust_gates.py — the trust-surface / supply-chain gates.

Gates under test:
  (a) no banned cloud-provider token outside testing/
  (b) production tree (engine + kernel + ...) never imports testing/
  (c) the pipeline (engine) never imports the TEE-reaching set (#909)
  (d) no dynamic-import tokens in engine or kernel
  (e) no tracked .env
  (f) app code never uses raw network primitives
  (g) engine/kernel code never patches Python interpreter globals
  (h) the dev UI driver never ships in a release build

Each gate: a violating fixture trips it, a known-good fixture stays clean,
and the real-tree run is clean (gate c has no baseline exemptions — the
engine reaches the enclave only through the kernel's attested provider).

This file is under python/engine/tests, so gates (d) and (g) scan it: it must
never contain the literal banned token shapes. The guard module is loaded via
sys.path (not the dynamic-import API), and fixtures build forbidden spellings
by concatenation so those substrings never appear here.
"""

from __future__ import annotations

import ast
import subprocess
import sys

import pytest
from pathlib import Path

_REPO_ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(_REPO_ROOT / "scripts"))
import trust_gates as guards  # noqa: E402  (sys.path injected just above)


# --- Gate (a): no banned cloud-provider token outside testing/ --------------

def _run_gate_a(tmp_path, monkeypatch, contents: str, rel: str):
    """Write ``contents`` to ``tmp_path/<rel>`` and scan with gate (a)
    rooted at ``tmp_path``. ``rel`` may place the file under
    ``python/testing/`` to exercise the sanctioned-home exemption."""
    target = tmp_path / rel
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(contents, encoding="utf-8")
    monkeypatch.setattr(guards, "APP_DIR", tmp_path)
    monkeypatch.setattr(guards, "REPO_ROOT", tmp_path)
    monkeypatch.setattr(guards, "TESTING_DIR", tmp_path / "python" / "testing")
    # SELF_PATH must point outside the tmp tree so the fixture isn't
    # mistaken for the guard's own (legitimately token-bearing) source.
    monkeypatch.setattr(guards, "SELF_PATH", tmp_path / "__not_self__.py")
    return guards._gate_a_violations()


def test_gate_a_trips_on_banned_token_in_engine(tmp_path, monkeypatch):
    body = "PROVIDER = 'fire" + "works'\n"  # split so this test file stays clean
    assert _run_gate_a(tmp_path, monkeypatch, body, "python/engine/llm.py")


def test_gate_a_exempts_testing_tree(tmp_path, monkeypatch):
    body = "PROVIDER = 'fire" + "works'\n"
    assert _run_gate_a(
        tmp_path, monkeypatch, body, "python/testing/common/provider.py"
    ) == []


# --- Gate (b): production tree (engine + kernel) never imports testing/ ------

def _run_gate_b(tmp_path, monkeypatch, contents: str, rel: str):
    target = tmp_path / rel
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(contents, encoding="utf-8")
    monkeypatch.setattr(
        guards, "PRODUCTION_DIRS",
        (tmp_path / "python" / "engine", tmp_path / "python" / "kernel"),
    )
    monkeypatch.setattr(guards, "REPO_ROOT", tmp_path)
    return guards._gate_b_violations()


def test_gate_b_trips_on_testing_import_from_engine(tmp_path, monkeypatch):
    body = "from testing.common.eval_env import Env\n"
    assert _run_gate_b(tmp_path, monkeypatch, body, "python/engine/runner.py")


def test_gate_b_trips_on_testing_import_from_kernel(tmp_path, monkeypatch):
    # Human's requirement: nothing from testing/ in the kernel
    # either. `import testing` (with or without submodule) must trip.
    body = "import testing\n"
    assert _run_gate_b(tmp_path, monkeypatch, body, "python/kernel/thing.py")


def test_gate_b_clean_without_testing_import(tmp_path, monkeypatch):
    body = "from engine.llm_log import get_stat_records\nimport json\n"
    assert _run_gate_b(tmp_path, monkeypatch, body, "python/engine/runner.py") == []


# --- Gate (c): pipeline never imports the TEE-reaching set (#909) ------------

def _run_gate_c(tmp_path, monkeypatch, contents: str, rel: str = "provider.py"):
    engine = tmp_path / "engine"
    (engine / Path(rel).parent).mkdir(parents=True, exist_ok=True)
    (engine / rel).write_text(contents, encoding="utf-8")
    monkeypatch.setattr(guards, "GATE_C_PIPELINE_DIRS", (engine,))
    monkeypatch.setattr(guards, "REPO_ROOT", tmp_path)
    return guards._gate_c_violations()


def test_gate_c_trips_on_toplevel_tinfoil(tmp_path, monkeypatch):
    assert _run_gate_c(tmp_path, monkeypatch, "from tinfoil import TinfoilAI\n")


def test_gate_c_trips_on_lazy_in_function_import(tmp_path, monkeypatch):
    # The AST walk is the whole point: a grep for `^import` would miss this.
    body = "def get():\n    from tinfoil import TinfoilAI\n    return TinfoilAI()\n"
    assert _run_gate_c(tmp_path, monkeypatch, body)


def test_gate_c_trips_on_raw_http(tmp_path, monkeypatch):
    for mod in ("httpx", "requests", "urllib3", "aiohttp"):
        assert _run_gate_c(tmp_path, monkeypatch, f"import {mod}\n"), mod


def test_gate_c_trips_on_urllib_request_but_not_parse(tmp_path, monkeypatch):
    assert _run_gate_c(tmp_path, monkeypatch, "import urllib.request\n")
    assert _run_gate_c(tmp_path, monkeypatch, "import urllib.parse\n") == []


def test_gate_c_trips_on_from_urllib_import_request_and_error(tmp_path, monkeypatch):
    # `from urllib import request, error` — both forbidden names caught.
    v = _run_gate_c(tmp_path, monkeypatch, "from urllib import request, error\n")
    assert len(v) == 2


def test_gate_c_trips_on_attestation_crypto(tmp_path, monkeypatch):
    for mod in ("sigstore", "tuf", "securesystemslib", "cryptography"):
        assert _run_gate_c(tmp_path, monkeypatch, f"import {mod}\n"), mod


def test_gate_c_allows_local_inference(tmp_path, monkeypatch):
    # Human's call: local inference is OK in the engine. mlx / ollama
    # are NOT forbidden — local is in-process / localhost, nothing to attest.
    for mod in ("mlx", "mlx_vlm", "mlx_vlm.speculative", "mlx_vlm.prompt_utils", "ollama", "llama_cpp"):
        assert _run_gate_c(tmp_path, monkeypatch, f"import {mod}\n") == [], mod


def test_gate_c_skips_test_subdir(tmp_path, monkeypatch):
    assert _run_gate_c(
        tmp_path, monkeypatch, "import tinfoil\n", rel="tests/test_provider.py"
    ) == []


# --- Gate (c) matcher unit tests (prefix boundaries + path extraction) -------

def test_gate_c_match_prefix_boundary():
    assert guards._gate_c_match("tinfoil")[0] == "tinfoil"
    assert guards._gate_c_match("tinfoil.client")[0] == "tinfoil"
    # `tinfoilfoo` must NOT match `tinfoil` — it's a different package.
    assert guards._gate_c_match("tinfoilfoo") is None
    # bare `urllib` is stdlib-safe; only request/error submodules are denied.
    assert guards._gate_c_match("urllib") is None
    assert guards._gate_c_match("urllib.parse") is None
    assert guards._gate_c_match("urllib.request")[0] == "urllib.request"
    # `urllib3` is a distinct (forbidden) package, not a urllib submodule.
    assert guards._gate_c_match("urllib3")[0] == "urllib3"
    assert guards._gate_c_match("http")is None
    assert guards._gate_c_match("http.client")[0] == "http.client"


def test_gate_c_imported_paths_relative_import_skipped():
    node = ast.parse("from . import sibling\n").body[0]
    assert guards._gate_c_imported_paths(node) == []
    node2 = ast.parse("from .pkg import thing\n").body[0]
    assert guards._gate_c_imported_paths(node2) == []


def test_gate_c_imported_paths_from_yields_module_and_names():
    node = ast.parse("from urllib import request, error\n").body[0]
    paths = guards._gate_c_imported_paths(node)
    assert "urllib" in paths
    assert "urllib.request" in paths
    assert "urllib.error" in paths


# --- Gate (d): no dynamic-import tokens in engine or kernel ------------------

# The banned tokens, built by concatenation so the literal substrings never
# appear in this file (which gate h scans).
_DUNDER = "__imp" + "ort__"
_ILIB = "import" + "lib"


def _run_gate_d(tmp_path, monkeypatch, contents: str, rel: str = "engine/mod.py"):
    # rel is repo-relative under tmp_path so both engine/ and kernel/ trees
    # can be exercised; GATE_D_DIRS is pointed at both.
    target = tmp_path / rel
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(contents, encoding="utf-8")
    monkeypatch.setattr(
        guards, "GATE_D_DIRS", (tmp_path / "engine", tmp_path / "kernel")
    )
    monkeypatch.setattr(guards, "REPO_ROOT", tmp_path)
    return guards._gate_d_violations()


def test_gate_d_trips_on_dunder_import(tmp_path, monkeypatch):
    assert _run_gate_d(tmp_path, monkeypatch, f'm = {_DUNDER}("openai")\n')


def test_gate_d_trips_on_ilib_token(tmp_path, monkeypatch):
    assert _run_gate_d(tmp_path, monkeypatch, f"import {_ILIB}\n")


def test_gate_d_is_case_insensitive(tmp_path, monkeypatch):
    assert _run_gate_d(tmp_path, monkeypatch, f"# see {_ILIB.upper()}\n")


def test_gate_d_scans_kernel_too(tmp_path, monkeypatch):
    # Human's call: the ban covers the kernel as well as the engine.
    assert _run_gate_d(
        tmp_path, monkeypatch, f"x = {_DUNDER}('os')\n", rel="kernel/thing.py"
    )


def test_gate_d_scans_tests_under_those_trees(tmp_path, monkeypatch):
    assert _run_gate_d(
        tmp_path, monkeypatch, f'{_DUNDER}("json")\n', rel="engine/tests/test_x.py"
    )


def test_gate_d_clean_with_normal_import(tmp_path, monkeypatch):
    # A bare `import` (the word) is fine — only the two tokens are banned.
    assert _run_gate_d(tmp_path, monkeypatch, "import json\nimport openai\n") == []


# --- Gate (h): the dev UI driver never ships --------------------------------

_H_MARK = "basevault-" + "dev-ui-driver"
_H_LIB_GOOD = (
    "fn run() { builder.invoke_handler(tauri::generate_handler![\n"
    "    get_config,\n"
    "    // a comment line\n"
    "    update_config,\n"
    "]); }\n"
    "mod app;\n\n"
    "// Dev-only UI driver.\n"
    "#[cfg(debug_assertions)]\n"
    "mod ui_driver;\n\n"
    "fn setup() {\n"
    "    #[cfg(debug_assertions)]\n"
    "    ui_driver::start(app.handle());\n"
    "}\n"
)
_H_YML_GOOD = (
    "      - name: Release gate\n"
    "        run: scripts/assert_no_ui_driver.sh \"$APP_PATH/Contents/MacOS/basevault\"\n"
)
_H_SH_GOOD = (
    "set -euo pipefail\n"
    '"$APP_DIR/scripts/assert_no_ui_driver.sh" "$RELEASE_APP/Contents/MacOS/basevault"\n'
)


def _run_gate_h(tmp_path, monkeypatch, lib=_H_LIB_GOOD, cargo="[profile.release]\nlto = true\n",
                yml=_H_YML_GOOD, sh=_H_SH_GOOD, script_marker=_H_MARK, driver_marker=_H_MARK,
                classified='        "get_config" => Free,\n        "update_config" => Settings,\n'):
    src = tmp_path / "src-tauri" / "src"
    src.mkdir(parents=True)
    (src / "lib.rs").write_text(lib)
    (src / "ui_driver.rs").write_text(
        f'pub(crate) const MARKER: &str = "{driver_marker}";\n'
        "pub(crate) fn class_of(cmd: &str) -> Option<Class> {\n"
        f"    Some(match cmd {{\n{classified}        _ => return None,\n    }})\n}}\n")
    (tmp_path / "src-tauri" / "Cargo.toml").write_text(cargo)
    (tmp_path / ".github" / "workflows").mkdir(parents=True)
    if yml is not None:
        (tmp_path / ".github" / "workflows" / "release.yml").write_text(yml)
    (tmp_path / "scripts").mkdir()
    if sh is not None:
        (tmp_path / "scripts" / "manual-release.sh").write_text(sh)
    (tmp_path / "scripts" / "assert_no_ui_driver.sh").write_text(f'MARKER="{script_marker}"\n')
    monkeypatch.setattr(guards, "REPO_ROOT", tmp_path)
    return guards._gate_h_violations()


def test_gate_h_clean_on_good_tree(tmp_path, monkeypatch):
    assert _run_gate_h(tmp_path, monkeypatch) == []


def test_gate_h_trips_on_a_registered_command_the_guard_cant_classify(tmp_path, monkeypatch):
    out = _run_gate_h(tmp_path, monkeypatch, classified='        "get_config" => Free,\n')
    assert len(out) == 1 and "`update_config`" in out[0] and "class_of" in out[0]


def test_gate_h_sees_grouped_registrations(tmp_path, monkeypatch):
    lib = _H_LIB_GOOD.replace("    get_config,\n", "    get_config, extra_command,\n")
    out = _run_gate_h(tmp_path, monkeypatch, lib=lib)
    assert len(out) == 1 and "`extra_command`" in out[0]


def test_gate_h_does_not_count_a_name_mentioned_only_in_a_comment(tmp_path, monkeypatch):
    classified = '        // "update_config" still to do\n        "get_config" => Free,\n'
    out = _run_gate_h(tmp_path, monkeypatch, classified=classified)
    assert len(out) == 1 and "`update_config`" in out[0]


def test_gate_h_refuses_an_entry_it_cannot_parse(tmp_path, monkeypatch):
    lib = _H_LIB_GOOD.replace("    update_config,\n", "    update_config,\n    weird!(thing),\n")
    out = _run_gate_h(tmp_path, monkeypatch, lib=lib)
    assert any("can't parse" in v for v in out)


@pytest.mark.parametrize("lib", [
    "// tauri::generate_handler![get_config, update_config]\n#[cfg(debug_assertions)]\nmod ui_driver;\n",  # only in a comment
    "fn a() { tauri::generate_handler![get_config]; }\nfn b() { tauri::generate_handler![update_config]; }\n",
    "fn run() {}\n",  # no list at all
])
def test_gate_h_fails_when_it_cannot_identify_the_one_command_list(tmp_path, monkeypatch, lib):
    out = _run_gate_h(tmp_path, monkeypatch, lib=lib)
    assert any("exactly one generate_handler!" in v for v in out), out


def test_gate_h_trips_on_ungated_mod(tmp_path, monkeypatch):
    lib = _H_LIB_GOOD.replace("#[cfg(debug_assertions)]\nmod ui_driver;", "mod ui_driver;")
    out = _run_gate_h(tmp_path, monkeypatch, lib=lib)
    assert len(out) == 1 and "lib.rs:9" in out[0]


def test_gate_h_trips_on_widened_cfg(tmp_path, monkeypatch):
    lib = _H_LIB_GOOD.replace(
        "#[cfg(debug_assertions)]\nmod ui_driver;",
        '#[cfg(any(debug_assertions, feature = "x"))]\nmod ui_driver;',
    )
    assert _run_gate_h(tmp_path, monkeypatch, lib=lib)


def test_gate_h_trips_on_ungated_call(tmp_path, monkeypatch):
    lib = _H_LIB_GOOD.replace("    #[cfg(debug_assertions)]\n    ui_driver::start", "    ui_driver::start")
    assert _run_gate_h(tmp_path, monkeypatch, lib=lib)


def test_gate_h_trips_on_marker_mismatch(tmp_path, monkeypatch):
    out = _run_gate_h(tmp_path, monkeypatch, script_marker="something-else")
    assert len(out) == 1 and "MARKER" in out[0]


def test_gate_h_trips_on_release_profile_with_debug_assertions(tmp_path, monkeypatch):
    out = _run_gate_h(tmp_path, monkeypatch, cargo="[profile.release]\ndebug-assertions = true\n")
    assert len(out) == 1 and "debug-assertions" in out[0]


def test_gate_h_ignores_commented_debug_assertions(tmp_path, monkeypatch):
    assert _run_gate_h(tmp_path, monkeypatch, cargo="# debug-assertions = true\n") == []


def test_gate_h_trips_when_release_flow_drops_the_assert(tmp_path, monkeypatch):
    out = _run_gate_h(tmp_path, monkeypatch, yml="# assert_no_ui_driver.sh was here\n")
    assert len(out) == 1 and "release.yml" in out[0]


def test_gate_h_trips_on_debug_release_build(tmp_path, monkeypatch):
    out = _run_gate_h(tmp_path, monkeypatch, sh=_H_SH_GOOD + "npm run tauri build -- --debug\n")
    assert len(out) == 1 and "--debug" in out[0]


def test_gate_h_trips_when_a_release_flow_is_missing(tmp_path, monkeypatch):
    out = _run_gate_h(tmp_path, monkeypatch, sh=None)
    assert len(out) == 1 and "manual-release.sh" in out[0] and "missing" in out[0]


def test_gate_h_a_mention_is_not_an_invocation(tmp_path, monkeypatch):
    sh = "set -euo pipefail\necho 'see scripts/assert_no_ui_driver.sh'\n"
    out = _run_gate_h(tmp_path, monkeypatch, sh=sh)
    assert len(out) == 1 and "must invoke" in out[0]


def test_gate_h_trips_when_the_assert_step_continues_on_error(tmp_path, monkeypatch):
    yml = _H_YML_GOOD + "        continue-on-error: true\n"
    out = _run_gate_h(tmp_path, monkeypatch, yml=yml)
    assert len(out) == 1 and "continue-on-error" in out[0]


def test_gate_h_trips_when_manual_release_lacks_set_e(tmp_path, monkeypatch):
    sh = _H_SH_GOOD.replace("set -euo pipefail\n", "")
    out = _run_gate_h(tmp_path, monkeypatch, sh=sh)
    assert len(out) == 1 and "set -e" in out[0]


def test_gate_h_is_clean_on_real_tree():
    assert guards._gate_h_violations() == []


# The release assert itself, in both directions, plus the real binaries when
# they are on disk: a debug build must carry the driver (so the assert is not
# vacuous) and a release build must not.

_ASSERT_SCRIPT = _REPO_ROOT / "scripts" / "assert_no_ui_driver.sh"


def _assert_script(binary: Path) -> int:
    return subprocess.run([str(_ASSERT_SCRIPT), str(binary)], capture_output=True).returncode


def test_assert_script_fails_on_binary_with_driver(tmp_path):
    b = tmp_path / "basevault"
    b.write_bytes(b"\x00\x01prefix" + _H_MARK.encode() + b"suffix\x00")
    assert _assert_script(b) == 1


def test_assert_script_passes_on_binary_without_driver(tmp_path):
    b = tmp_path / "basevault"
    b.write_bytes(b"\x00\x01 basevault-dev-ui nothing here \x00")
    assert _assert_script(b) == 0


def test_assert_script_rejects_missing_binary(tmp_path):
    assert _assert_script(tmp_path / "nope") == 2


def test_assert_script_blocks_when_the_binary_cannot_be_scanned(tmp_path):
    b = tmp_path / "basevault"
    b.write_bytes(b"no marker here")
    b.chmod(0)
    try:
        assert _assert_script(b) == 2
    finally:
        b.chmod(0o600)


# Opt-in (they read whatever binary is on disk, which may be stale): build
# first — `cargo build` and/or `cargo build --release` in src-tauri — then
# `pytest -m integration -k real_`.
@pytest.mark.integration
def test_real_debug_binary_contains_driver():
    b = _REPO_ROOT / "src-tauri" / "target" / "debug" / "basevault"
    if not b.exists():
        pytest.skip("no debug build on disk")
    assert _assert_script(b) == 1, "debug build lacks the UI driver marker — the release assert would be vacuous"


@pytest.mark.integration
def test_real_release_binary_lacks_driver():
    b = _REPO_ROOT / "src-tauri" / "target" / "release" / "basevault"
    if not b.exists():
        pytest.skip("no release build on disk")
    assert _assert_script(b) == 0


# --- Integration: real tree --------------------------------------------------


# --- Gate (e): no tracked .env -----------------------------------------------

def test_gate_e_dotenv_regex_matches_env_files_not_examples():
    m = guards.GATE_E_DOTENV.search
    assert m(".env") and m("oss/.env") and m("foo.env")
    assert not m(".env.example") and not m("config.json")


def test_gate_e_trips_on_tracked_dotenv(tmp_path, monkeypatch):
    subprocess.run(["git", "init", "-q"], cwd=tmp_path, check=True)
    (tmp_path / ".env").write_text("KEY=secret\n", encoding="utf-8")
    subprocess.run(["git", "add", ".env"], cwd=tmp_path, check=True)
    monkeypatch.setattr(guards, "REPO_ROOT", tmp_path)
    assert guards._gate_e_violations()


def test_gate_e_clean_when_dotenv_untracked(tmp_path, monkeypatch):
    subprocess.run(["git", "init", "-q"], cwd=tmp_path, check=True)
    (tmp_path / ".env").write_text("KEY=secret\n", encoding="utf-8")
    (tmp_path / ".gitignore").write_text(".env\n", encoding="utf-8")
    monkeypatch.setattr(guards, "REPO_ROOT", tmp_path)
    assert guards._gate_e_violations() == []


# --- Gate (f): app code never uses raw network primitives ---------------------

def _run_gate_f(tmp_path, monkeypatch, contents: str, rel: str = "lib.rs"):
    src = tmp_path / "src-tauri" / "src"
    (src / Path(rel).parent).mkdir(parents=True, exist_ok=True)
    (src / rel).write_text(contents, encoding="utf-8")
    monkeypatch.setattr(guards, "GATE_F_RUST_DIRS", (src,))
    monkeypatch.setattr(guards, "GATE_F_FRONTEND_DIRS", (tmp_path / "src",))
    monkeypatch.setattr(guards, "REPO_ROOT", tmp_path)
    return guards._gate_f_violations()


def _run_gate_f_frontend(
    tmp_path, monkeypatch, contents: str, rel: str = "App.jsx"
):
    src = tmp_path / "src"
    (src / Path(rel).parent).mkdir(parents=True, exist_ok=True)
    (src / rel).write_text(contents, encoding="utf-8")
    monkeypatch.setattr(
        guards, "GATE_F_RUST_DIRS", (tmp_path / "src-tauri" / "src",)
    )
    monkeypatch.setattr(guards, "GATE_F_FRONTEND_DIRS", (src,))
    monkeypatch.setattr(guards, "REPO_ROOT", tmp_path)
    return guards._gate_f_violations()


def test_gate_f_trips_on_raw_rust_network_primitives(tmp_path, monkeypatch):
    for body in (
        "let _ = reqwest::Client::new();\n",
        "use std::net::TcpStream;\n",
        "let _ = curl::easy::Easy::new();\n",
        "let _ = socket;\n",
    ):
        assert _run_gate_f(tmp_path, monkeypatch, body), body


def test_gate_f_trips_on_embedded_interpreter_fetches(tmp_path, monkeypatch):
    body = 'let script = r#"\nimport urllib.request\nrequests.get("x")\n"#;\n'
    violations = _run_gate_f(tmp_path, monkeypatch, body)
    assert len(violations) == 2


def test_gate_f_allows_structural_updater_and_display_urls(tmp_path, monkeypatch):
    body = (
        "use tauri_plugin_updater::UpdaterExt;\n"
        'const ABOUT: &str = "https://github.com/basevault-ai/basevault";\n'
    )
    assert _run_gate_f(tmp_path, monkeypatch, body) == []


def test_gate_f_ignores_comments(tmp_path, monkeypatch):
    body = "// httpx appears in rationale only, not code\n"
    assert _run_gate_f(tmp_path, monkeypatch, body) == []


def test_gate_f_trips_on_frontend_network_primitives(tmp_path, monkeypatch):
    for body in (
        "fetch('/api')\n",
        "new XMLHttpRequest()\n",
        "new WebSocket('wss://example.invalid')\n",
        "new EventSource('/events')\n",
        "axios.get('/api')\n",
        "navigator.sendBeacon('/metrics', body)\n",
        "await import('https://example.invalid/mod.js')\n",
    ):
        assert _run_gate_f_frontend(tmp_path, monkeypatch, body), body


def test_gate_f_allows_frontend_display_urls_and_local_imports(tmp_path, monkeypatch):
    body = (
        'const docs = "https://basevault.ai/docs";\n'
        'const { confirm } = await import("@tauri-apps/plugin-dialog");\n'
    )
    assert _run_gate_f_frontend(tmp_path, monkeypatch, body) == []


# --- Gate (g): engine/kernel never patches interpreter globals ---------------

# Built by concatenation so gate (g)'s real-tree scan does not trip on this
# test file while still letting fixtures plant the exact bad shapes.
_BINS = "built" + "ins"
_DUNDER_BINS = "__built" + "ins__"


def _run_gate_g(tmp_path, monkeypatch, contents: str, rel: str = "engine/mod.py"):
    target = tmp_path / rel
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(contents, encoding="utf-8")
    monkeypatch.setattr(
        guards, "GATE_G_DIRS", (tmp_path / "engine", tmp_path / "kernel")
    )
    monkeypatch.setattr(guards, "GATE_G_FILES", (tmp_path / "conftest.py",))
    monkeypatch.setattr(guards, "REPO_ROOT", tmp_path)
    return guards._gate_g_violations()


def test_gate_g_trips_on_runtime_global_patch(tmp_path, monkeypatch):
    body = f"import {_BINS}\n{_BINS}.Phase = Phase\n"
    violations = _run_gate_g(tmp_path, monkeypatch, body)
    assert len(violations) == 2


def test_gate_g_trips_on_runtime_global_import_alias(tmp_path, monkeypatch):
    body = f"import {_BINS} as runtime_names\n"
    assert _run_gate_g(tmp_path, monkeypatch, body)


def test_gate_g_trips_on_from_runtime_global_import(tmp_path, monkeypatch):
    body = f"from {_BINS} import Phase\n"
    assert _run_gate_g(tmp_path, monkeypatch, body)


def test_gate_g_trips_on_dunder_runtime_globals(tmp_path, monkeypatch):
    body = f"{_DUNDER_BINS}['Phase'] = Phase\n"
    assert _run_gate_g(tmp_path, monkeypatch, body)


def test_gate_g_trips_on_dunder_runtime_global_attr(tmp_path, monkeypatch):
    body = f"{_DUNDER_BINS}.Phase = Phase\n"
    assert _run_gate_g(tmp_path, monkeypatch, body)


def test_gate_g_scans_kernel(tmp_path, monkeypatch):
    body = f"import {_BINS}\n"
    assert _run_gate_g(tmp_path, monkeypatch, body, rel="kernel/retry.py")


def test_gate_g_scans_python_conftest(tmp_path, monkeypatch):
    body = f"import {_BINS}\n"
    assert _run_gate_g(tmp_path, monkeypatch, body, rel="conftest.py")


def test_gate_g_allows_similar_local_names(tmp_path, monkeypatch):
    body = "builtins_value = {'Phase': Phase}\n"
    assert _run_gate_g(tmp_path, monkeypatch, body) == []


def test_gate_g_allows_strings_and_comments(tmp_path, monkeypatch):
    body = (
        f"# import {_BINS}\n"
        f"EXC = '{_BINS}.TimeoutError'\n"
        f"NOTE = '{_DUNDER_BINS}[\"Phase\"]'\n"
    )
    assert _run_gate_g(tmp_path, monkeypatch, body, rel="kernel/retry.py") == []


# --- Integration: real tree --------------------------------------------------

def test_real_tree_is_clean_for_a_b_d_e_g():
    # Gates a (banned-token), b (testing-imports), d (dynamic-imports),
    # e (no tracked .env), and g (runtime globals) are clean on the real tree.
    # Gate c is asserted clean directly below (no baseline exemptions).
    assert guards._gate_a_violations() == []
    assert guards._gate_b_violations() == []
    assert guards._gate_d_violations() == []
    assert guards._gate_e_violations() == []
    assert guards._gate_g_violations() == []


def test_gate_c_is_clean_on_real_tree():
    # The engine reaches the enclave through the kernel's attested provider
    # only — no engine module imports the TEE-reaching set. (The former
    # attestation.py exemption is gone: that module was deleted when
    # attestation became a kernel-backed visibility view.)
    assert guards._gate_c_violations() == []


def test_gate_c_flags_httpx_even_in_web_search_module(tmp_path, monkeypatch):
    # The web_search egress transport lives in the KERNEL; the engine
    # module holds only policy/parsing. There is no exemption: raw HTTP
    # anywhere in the engine — including engine/web_search.py — fails.
    engine = tmp_path / "python" / "engine"
    engine.mkdir(parents=True)
    (engine / "web_search.py").write_text("import httpx\n", encoding="utf-8")
    monkeypatch.setattr(guards, "GATE_C_PIPELINE_DIRS", (engine,))
    monkeypatch.setattr(guards, "REPO_ROOT", tmp_path)
    out = guards._gate_c_violations()
    assert len(out) == 1 and "httpx" in out[0]


def test_gate_f_is_clean_on_real_tree():
    assert guards._gate_f_violations() == []


def test_full_trust_gate_passes_on_real_tree():
    # The whole trust gate as a regular local test (so pytest enforces it
    # before a PR, not only in CI). GREEN and baseline-free: any NEW
    # engine->enclave import fails this immediately.
    violations = (
        guards._gate_a_violations() + guards._gate_b_violations()
        + guards._gate_c_violations() + guards._gate_d_violations()
        + guards._gate_e_violations() + guards._gate_f_violations()
        + guards._gate_g_violations() + guards._gate_h_violations()
    )
    assert violations == [], "trust_gates found violations:\n" + "\n".join(
        violations
    )
