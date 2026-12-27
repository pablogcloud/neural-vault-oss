#!/bin/sh
# Sequential boot: Brain API must bind :8100 before MCP starts.
# MCP is an HTTP client of the API (BRAIN_API=http://127.0.0.1:8100).
# Starting both at once races init_schema / sqlite and can leave :8100
# unbound forever while MCP looks healthy on :3334.
#
# Workers (link/embed/lint/…) run in a third process so spaCy/ONNX cannot
# hold the uvicorn GIL and 502 /health (2026-09-04).
set -eu
cd /app

uvicorn brain.main:app --host 0.0.0.0 --port 8100 &
uv_pid=$!
mcp_pid=""
workers_pid=""
trap 'kill "$uv_pid" ${mcp_pid:+$mcp_pid} ${workers_pid:+$workers_pid} 2>/dev/null || true' INT TERM

i=0
while [ "$i" -lt 45 ]; do
  if curl -sf http://127.0.0.1:8100/health >/dev/null 2>&1; then
    break
  fi
  if ! kill -0 "$uv_pid" 2>/dev/null; then
    echo "FATAL: uvicorn exited before /health" >&2
    exit 1
  fi
  i=$((i + 1))
  sleep 2
done

if ! curl -sf http://127.0.0.1:8100/health >/dev/null 2>&1; then
  echo "FATAL: /health not ready after wait" >&2
  kill "$uv_pid" 2>/dev/null || true
  exit 1
fi

python -m brain.mcp_server &
mcp_pid=$!

# Sibling scheduler is the default. BRAIN_INPROCESS_WORKERS=1 already
# starts the same loops on uvicorn — do not run both.
inprocess=0
case "$(printf '%s' "${BRAIN_INPROCESS_WORKERS-0}" | tr 'A-Z' 'a-z')" in
  1|true|yes|on) inprocess=1 ;;
esac
if [ "$inprocess" -eq 0 ]; then
  python -m brain.workers.scheduler &
  workers_pid=$!
fi

while kill -0 "$uv_pid" 2>/dev/null && kill -0 "$mcp_pid" 2>/dev/null; do
  if [ -n "$workers_pid" ] && ! kill -0 "$workers_pid" 2>/dev/null; then
    echo "FATAL: workers exited" >&2
    break
  fi
  sleep 2
done

echo "FATAL: api, mcp, or workers exited" >&2
kill "$uv_pid" "$mcp_pid" ${workers_pid:+$workers_pid} 2>/dev/null || true
wait || true
exit 1
