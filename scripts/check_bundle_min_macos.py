#!/usr/bin/env python3
"""Fail if any binary under a path needs a newer macOS than the app's minimum.

The app declares its minimum macOS in src-tauri/tauri.conf.json
(bundle.macOS.minimumSystemVersion). The release build runs on a newer macOS
than that, so this checks the product rather than the build machine: every
Mach-O file under the given path (the app binary, the bundled Python, every
.dylib and .so) must declare a minimum macOS at or below the configured one.
A binary that declares a newer minimum may fail to load on the oldest
supported macOS.

The declared minimum is the LC_BUILD_VERSION `minos` field, or the
LC_VERSION_MIN_MACOSX `version` field in older binaries, read with
`otool -l`. A Mach-O file that declares neither is also reported, since
nothing says it loads on the minimum.

Usage:
    check_bundle_min_macos.py PATH [PATH ...] [--min 14.0]

Exit status 0 when every Mach-O file passes, 1 otherwise. Stdlib only.
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
TAURI_CONF = REPO_ROOT / "src-tauri" / "tauri.conf.json"

# Thin and universal Mach-O magic numbers, as the first four bytes on disk.
_MACHO_MAGICS = {
    bytes.fromhex("cffaedfe"),  # 64-bit, little-endian
    bytes.fromhex("feedfacf"),  # 64-bit, big-endian
    bytes.fromhex("cefaedfe"),  # 32-bit, little-endian
    bytes.fromhex("feedface"),  # 32-bit, big-endian
    bytes.fromhex("cafebabe"),  # universal
    bytes.fromhex("bebafeca"),  # universal, byte-swapped
    bytes.fromhex("cafebabf"),  # universal with 64-bit offsets
    bytes.fromhex("bfbafeca"),  # universal with 64-bit offsets, byte-swapped
}


def configured_minimum() -> str:
    conf = json.loads(TAURI_CONF.read_text(encoding="utf-8"))
    return conf["bundle"]["macOS"]["minimumSystemVersion"]


def _version_tuple(version: str) -> tuple[int, ...]:
    return tuple(int(part) for part in version.split("."))


def is_macho(path: Path) -> bool:
    try:
        with path.open("rb") as f:
            return f.read(4) in _MACHO_MAGICS
    except OSError:
        return False


def declared_minimums(path: Path) -> list[str]:
    """Every minimum macOS the file declares, one per architecture slice."""
    out = subprocess.run(
        ["otool", "-arch", "all", "-l", str(path)],
        check=True, capture_output=True, text=True,
    ).stdout
    found: list[str] = []
    command = None
    for line in out.splitlines():
        fields = line.split()
        if len(fields) < 2:
            continue
        if fields[0] == "cmd":
            command = fields[1]
        elif command == "LC_BUILD_VERSION" and fields[0] == "minos":
            found.append(fields[1])
        elif command == "LC_VERSION_MIN_MACOSX" and fields[0] == "version":
            found.append(fields[1])
    return found


def macho_files(root: Path):
    if root.is_file():
        if is_macho(root):
            yield root
        return
    for dirpath, _dirnames, filenames in os.walk(root):
        for name in filenames:
            path = Path(dirpath) / name
            if not path.is_symlink() and is_macho(path):
                yield path


def check(roots: list[Path], minimum: str) -> tuple[int, list[tuple[str, Path]]]:
    """Return (files checked, failures). A failure is (declared, path), where
    declared is the highest minimum the file declares, or "none"."""
    limit = _version_tuple(minimum)
    checked = 0
    failures: list[tuple[str, Path]] = []
    for root in roots:
        for path in macho_files(root):
            checked += 1
            versions = declared_minimums(path)
            if not versions:
                failures.append(("none", path))
                continue
            highest = max(versions, key=_version_tuple)
            if _version_tuple(highest) > limit:
                failures.append((highest, path))
    return checked, sorted(failures, key=lambda f: str(f[1]))


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("paths", nargs="+", type=Path)
    parser.add_argument(
        "--min", dest="minimum",
        help="minimum macOS to check against (default: tauri.conf.json's "
             "bundle.macOS.minimumSystemVersion)",
    )
    args = parser.parse_args(argv)
    minimum = args.minimum or configured_minimum()

    for root in args.paths:
        if not root.exists():
            print(f"error: {root} does not exist", file=sys.stderr)
            return 1

    checked, failures = check(args.paths, minimum)
    if checked == 0:
        print("error: no Mach-O files found under "
              + ", ".join(str(p) for p in args.paths), file=sys.stderr)
        return 1
    if failures:
        print(f"error: {len(failures)} of {checked} Mach-O files declare a "
              f"minimum macOS above {minimum}:", file=sys.stderr)
        for declared, path in failures:
            print(f"  {declared:>6}  {path}", file=sys.stderr)
        return 1
    print(f"ok: all {checked} Mach-O files declare a minimum macOS at or "
          f"below {minimum}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
