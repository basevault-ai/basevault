#!/usr/bin/env bash
# Restart the BaseVault dev app.
# Kills any running instance, frees port 1420, restarts ollama,
# ensures node_modules are present, relaunches tauri dev.
#
# Run from anywhere; the script cd's into the app dir on its own.

set -uo pipefail

APP_DIR="$(cd "$(dirname "$0")/.." && pwd)"
cd "$APP_DIR"

# Wait (up to 5 s) until no process matches the pattern. Returns as soon as
# the old process is gone instead of sleeping a fixed second.
wait_gone() {
    local i
    for i in $(seq 1 50); do
        pgrep -f "$1" >/dev/null 2>&1 || return 0
        sleep 0.1
    done
    return 1
}

# ── 1. Pre-flight ─────────────────────────────────────────────────────
echo "── 1. Pre-flight ─────────────────────────────────────────────────"
echo "  app dir: $APP_DIR"

"$APP_DIR/scripts/dev-prereqs.sh"

# ── 2. Stop running instance ──────────────────────────────────────────
echo
echo "── 2. Stop running instance ──────────────────────────────────────"

if pgrep -f "target/debug/basevault" >/dev/null 2>&1; then
    echo "  killing dev build..."
    pkill -f "target/debug/basevault" 2>/dev/null || true
    if wait_gone "target/debug/basevault"; then
        echo "  ✓ killed"
    else
        echo "  ⚠ dev build still exiting after 5 s — continuing"
    fi
else
    echo "  ✓ no dev build running"
fi

PORT_PIDS="$(lsof -ti :1420 2>/dev/null || true)"
if [ -n "$PORT_PIDS" ]; then
    echo "  port 1420 held by pid(s): $PORT_PIDS — freeing..."
    echo "$PORT_PIDS" | xargs kill -9 2>/dev/null || true
    echo "  ✓ port 1420 freed"
else
    echo "  ✓ port 1420 already free"
fi

# ── 3. Ollama ─────────────────────────────────────────────────────────
echo
echo "── 3. Ollama ─────────────────────────────────────────────────────"

if pgrep -f ollama >/dev/null 2>&1; then
    echo "  restarting ollama..."
    pkill -f ollama 2>/dev/null || true
    wait_gone ollama || echo "  ⚠ ollama still exiting after 5 s — continuing"
fi

# Only relaunch if installed. Comment out if you never use local mode.
if command -v ollama >/dev/null 2>&1; then
    (ollama serve >/dev/null 2>&1 &)
    echo "  ✓ ollama serve started in background"
else
    echo "  ⚠ ollama not installed (skip — local mode unavailable)"
fi

# ── 4. Launch tauri dev ───────────────────────────────────────────────
echo
echo "── 4. Launch tauri dev ───────────────────────────────────────────"

LOG=/tmp/basevault-dev.log
VITE_LOG=/tmp/basevault-vite.log
# The frontend dev server is started here, not by the tauri CLI, so the
# app only launches once it is listening. Left to the CLI, the CLI checks
# the dev URL once while Vite is still starting, then sleeps 2 s before
# checking again. DEV_FRONTEND_CMD overrides the command (to exercise a
# slow or failing frontend start).
FRONTEND_CMD="${DEV_FRONTEND_CMD:-npm run dev}"
nohup bash -c "$FRONTEND_CMD" >"$VITE_LOG" 2>&1 &
VITE_PID=$!
disown
"$APP_DIR/scripts/wait-dev-frontend.sh" "$VITE_PID" "$VITE_LOG" || exit 1
echo "  ✓ frontend dev server listening on :1420"

# tauri.dev.conf.json: the CLI doesn't start a second dev server, and the
# dev build carries no bundle resources. Dev builds read the bundled
# Python runtime and the engine sources in place, so copying the 1 GB
# runtime into target/ (and rebuilding whenever an engine .py changes)
# only slowed every launch; release builds still bundle everything.
nohup npm run tauri dev -- --config src-tauri/tauri.dev.conf.json >"$LOG" 2>&1 &
PID=$!
disown
# The dev server outlives tauri dev otherwise (the CLI only stops servers
# it started): when this tauri dev exits, stop THIS launch's server (its
# process tree), never whatever listens on :1420 by then — a newer
# restart may already have started the next one.
nohup bash -c 'kill_tree() { local c; for c in $(pgrep -P "$1"); do kill_tree "$c"; done; kill "$1" 2>/dev/null; }
    while kill -0 "$1" 2>/dev/null; do sleep 1; done
    kill_tree "$2"' _ "$PID" "$VITE_PID" >/dev/null 2>&1 &
disown

echo "  ✓ tauri dev launched (pid $PID)"
echo "  logs:  $LOG (frontend: $VITE_LOG)"
echo "  tail:  tail -f $LOG"
