#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
export BACKEND_PORT="${BACKEND_PORT:-18765}"
export FRONTEND_PORT="${FRONTEND_PORT:-18766}"
export NEXT_PUBLIC_API_BASE_URL="${NEXT_PUBLIC_API_BASE_URL:-http://127.0.0.1:${BACKEND_PORT}}"
backend_pid=""
frontend_pid=""

cleanup() {
  trap - EXIT INT TERM
  [[ -n "$backend_pid" ]] && kill "$backend_pid" 2>/dev/null || true
  [[ -n "$frontend_pid" ]] && kill "$frontend_pid" 2>/dev/null || true
  wait "$backend_pid" 2>/dev/null || true
  wait "$frontend_pid" 2>/dev/null || true
}

trap cleanup EXIT
trap 'cleanup; exit 130' INT TERM

"$ROOT_DIR/start.backend.sh" &
backend_pid=$!
"$ROOT_DIR/start.frontend.sh" &
frontend_pid=$!

while :; do
  kill -0 "$backend_pid" 2>/dev/null || { wait "$backend_pid"; exit $?; }
  kill -0 "$frontend_pid" 2>/dev/null || { wait "$frontend_pid"; exit $?; }
  sleep 1
done
