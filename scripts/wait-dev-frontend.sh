#!/usr/bin/env bash
# Wait until the frontend dev server started by restart.sh serves :1420.
#
#   wait-dev-frontend.sh <frontend-pid> <frontend-log>
#
# Ready means every listener on :1420 descends from <frontend-pid>: separate
# processes can listen on the port on different addresses (IPv4 and IPv6
# loopback), and either may answer http://localhost:1420. Fails (exit 1),
# stopping the frontend's process tree, when the frontend exits first,
# when any other process listens on :1420, or after 30 s.

set -uo pipefail
FRONTEND_PID=$1
FRONTEND_LOG=$2

listeners() { lsof -ti tcp:1420 -sTCP:LISTEN 2>/dev/null | sort -u; }
# True when pid $1 is $2 or one of its descendants.
descends_from() {
    local p=$1
    while [ -n "$p" ] && [ "$p" -gt 1 ]; do
        [ "$p" = "$2" ] && return 0
        p=$(ps -o ppid= -p "$p" 2>/dev/null | tr -d ' ')
    done
    return 1
}
kill_tree() {
    local c
    for c in $(pgrep -P "$1"); do kill_tree "$c"; done
    kill "$1" 2>/dev/null
}
fail() {
    kill_tree "$FRONTEND_PID"
    echo "  ✗ $1 — app not launched"
    tail -n 20 "$FRONTEND_LOG" 2>/dev/null | sed 's/^/    /'
    exit 1
}

deadline=$((SECONDS + 30))
while :; do
    owners=$(listeners)
    if [ -n "$owners" ]; then
        for owner in $owners; do
            descends_from "$owner" "$FRONTEND_PID" ||
                fail ":1420 is held by another process (pid $owner: $(ps -o command= -p "$owner" 2>/dev/null | cut -c1-80)), not only this launch's frontend"
        done
        exit 0
    fi
    kill -0 "$FRONTEND_PID" 2>/dev/null || fail "frontend dev server exited before listening on :1420"
    (( SECONDS >= deadline )) && fail "frontend dev server not listening on :1420 after 30 s; stopped it"
    sleep 0.1
done
