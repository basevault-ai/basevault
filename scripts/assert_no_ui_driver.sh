#!/usr/bin/env bash
# Release gate: fail if a built BaseVault binary contains the dev UI driver
# (src-tauri/src/ui_driver.rs), the debug-only remote-control path that
# the dev-test harness uses. Run by the release flows on the shipped binary.
#
#   scripts/assert_no_ui_driver.sh <path/to/Contents/MacOS/basevault>
#
# Exit 0 = clean, 1 = driver present, 2 = bad usage / missing binary.
set -uo pipefail

# Must match MARKER in src-tauri/src/ui_driver.rs (trust_gates.py gate h).
MARKER="basevault-dev-ui-driver"

bin="${1:-}"
if [[ -z "$bin" || ! -f "$bin" || ! -r "$bin" ]]; then
    echo "✗ assert_no_ui_driver: binary not found or unreadable: '${bin}'" >&2
    exit 2
fi
LC_ALL=C grep -q -a -F "$MARKER" "$bin"
rc=$?
# Only grep's "no match" (1) proves absence; a scan error must block release.
case $rc in
    1) echo "✓ no dev UI driver in $bin" ;;
    0)
        echo "✗ RELEASE GATE: $bin contains the dev UI driver ($MARKER)." >&2
        echo "  Release builds must never include it: check it was not built with" >&2
        echo "  --debug or a profile that enables debug-assertions." >&2
        exit 1 ;;
    *)
        echo "✗ RELEASE GATE: could not scan $bin (grep exit $rc); refusing to pass." >&2
        exit 2 ;;
esac
