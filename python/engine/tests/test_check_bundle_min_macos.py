"""Tests for scripts/check_bundle_min_macos.py.

Two tiny libraries are compiled here for different minimum macOS versions;
the check must pass the one at the limit and name the one above it.
"""

from __future__ import annotations

import shutil
import subprocess
import sys
from pathlib import Path

import pytest

_REPO_ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(_REPO_ROOT / "scripts"))
import check_bundle_min_macos as bundle_check  # noqa: E402  (sys.path injected just above)

pytestmark = pytest.mark.skipif(
    sys.platform != "darwin" or shutil.which("cc") is None or shutil.which("otool") is None,
    reason="needs macOS with a C compiler and otool",
)


def _build_lib(directory: Path, name: str, minimum: str) -> Path:
    source = directory / f"{name}.c"
    source.write_text("int answer(void) { return 42; }\n")
    lib = directory / f"lib{name}.dylib"
    subprocess.run(
        ["cc", "-dynamiclib", f"-mmacosx-version-min={minimum}", "-o", str(lib), str(source)],
        check=True, capture_output=True,
    )
    source.unlink()
    return lib


def test_passes_when_every_binary_is_at_or_below_the_minimum(tmp_path, capsys):
    _build_lib(tmp_path, "old", "13.0")
    _build_lib(tmp_path, "at_limit", "14.0")
    (tmp_path / "notes.txt").write_text("not a binary\n")

    assert bundle_check.main([str(tmp_path), "--min", "14.0"]) == 0
    assert "all 2 Mach-O files" in capsys.readouterr().out


def test_fails_and_names_the_binary_built_for_a_newer_macos(tmp_path, capsys):
    _build_lib(tmp_path, "at_limit", "14.0")
    newer = _build_lib(tmp_path, "newer", "15.0")

    assert bundle_check.main([str(tmp_path), "--min", "14.0"]) == 1
    err = capsys.readouterr().err
    assert "1 of 2 Mach-O files" in err
    assert str(newer) in err and "15.0" in err
    assert "libat_limit.dylib" not in err


def test_fails_on_a_universal_file_with_64_bit_offsets_beside_a_valid_one(tmp_path, capsys):
    _build_lib(tmp_path, "at_limit", "14.0")
    thin = _build_lib(tmp_path, "thin_newer", "15.0")
    fat = tmp_path / "libfat_newer.dylib"
    subprocess.run(
        ["lipo", str(thin), "-create", "-fat64", "-output", str(fat)],
        check=True, capture_output=True,
    )
    thin.unlink()
    assert fat.read_bytes()[:4] == bytes.fromhex("cafebabf")

    assert bundle_check.main([str(tmp_path), "--min", "14.0"]) == 1
    err = capsys.readouterr().err
    assert "1 of 2 Mach-O files" in err
    assert str(fat) in err and "15.0" in err


def test_fails_when_there_is_nothing_to_check(tmp_path, capsys):
    (tmp_path / "notes.txt").write_text("not a binary\n")

    assert bundle_check.main([str(tmp_path), "--min", "14.0"]) == 1
    assert "no Mach-O files" in capsys.readouterr().err


def test_default_minimum_is_the_app_configured_one():
    assert bundle_check.configured_minimum() == "14.0"
