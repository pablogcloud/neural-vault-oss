#!/usr/bin/env bash
# Neural Vault health check for Linux. Set NEURAL_VAULT_RECOVERY_UNIT to
# opt in to restarting a systemd unit after two failures. RUN_ASSERTIONS=1
# adds a session and checks data health. By default only probe liveness.
set -uo pipefail

LOCK_FILE="${HEALTHCHECK_LOCK_FILE:-/run/lock/neural-vault-healthcheck.lock}"
# Serialize the whole invocation. A busy lock is healthy: the previous bounded
# run still owns recovery, so the overlapping cron tick exits successfully.
if [ "${HEALTHCHECK_LOCK_HELD:-0}" != "1" ]; then
  if ! command -v flock >/dev/null 2>&1; then
    printf 'healthcheck: GNU/Linux flock is required\n' >&2
    exit 1
  fi
  exec flock -n -E 0 "$LOCK_FILE" env HEALTHCHECK_LOCK_HELD=1 "$0" "$@"
fi

# Docker and systemd calls can hang even when their target service is dead.
# Keep every control-plane operation finite and reject unsafe overrides.
CONTROL_TIMEOUT_SECONDS="${HEALTHCHECK_CONTROL_TIMEOUT_SECONDS:-20}"
case "$CONTROL_TIMEOUT_SECONDS" in
  ''|*[!0-9]*) CONTROL_TIMEOUT_SECONDS=20 ;;
  *)
    if [ "${#CONTROL_TIMEOUT_SECONDS}" -gt 3 ] \
      || [ "$CONTROL_TIMEOUT_SECONDS" -lt 1 ] \
      || [ "$CONTROL_TIMEOUT_SECONDS" -gt 120 ]; then
      CONTROL_TIMEOUT_SECONDS=20
    fi
    ;;
esac
if ! command -v timeout >/dev/null 2>&1 \
  || ! timeout --version 2>/dev/null | grep -Eq 'timeout \((GNU|uutils) coreutils\)'; then
  printf 'healthcheck: GNU or uutils coreutils timeout is required\n' >&2
  exit 1
fi

run_control_plane() {
  timeout --signal=TERM --kill-after=5s "${CONTROL_TIMEOUT_SECONDS}s" "$@"
}

BRAIN_API="${BRAIN_API_URL:-http://localhost:8100}"
APP_LOCAL="${BRAIN_APP_LOCAL:-http://127.0.0.1:8100}"
MCP_LOCAL="${BRAIN_MCP_LOCAL:-http://127.0.0.1:3334}"
CONFIG="${NEURAL_VAULT_CONFIG:-$HOME/.config/neural-vault/config.env}"
BRIDGE_STATE="${CLAUDE_MEM_BRIDGE_STATE:-}"
SESSION_START_MAX_BYTES="${SESSION_START_MAX_BYTES:-5120}"   # 5KB
BRIDGE_MAX_AGE_HOURS="${BRIDGE_MAX_AGE_HOURS:-48}"
RECOVERY_LOG="${HEALTHCHECK_RECOVERY_LOG:-/var/log/neural-vault-healthcheck.log}"
APP_CONTAINER="${BRAIN_APP_CONTAINER:-neural-vault-brain}"
# Brain startup includes schema/embedding initialization and can exceed one cron
# interval. Five minutes is finite, configurable, and longer than observed boot.
APP_STARTUP_GRACE_SECONDS="${APP_STARTUP_GRACE_SECONDS:-300}"
case "$APP_STARTUP_GRACE_SECONDS" in
  ''|*[!0-9]*) APP_STARTUP_GRACE_SECONDS=300 ;;
esac

# ---------------------------------------------------------------------------
# SECTION A: liveness probe + auto-recovery (every run)
# ---------------------------------------------------------------------------
app_up() { curl -fsS --max-time 5 "$APP_LOCAL/health" >/dev/null 2>&1; }

container_start_age_seconds() {
  local state started_at
  state="$(run_control_plane docker inspect --format '{{.State.Running}} {{.State.StartedAt}}' \
    "$APP_CONTAINER" 2>/dev/null)" || return 1
  [ "${state%% *}" = "true" ] || return 1
  started_at="${state#* }"
  python3 - "$started_at" <<'PY'
import re
import sys
from datetime import datetime, timezone

try:
    match = re.fullmatch(
        r"(\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2})(?:\.\d{1,9})?(?:Z|\+00:00)",
        sys.argv[1],
    )
    if match is None:
        raise ValueError("StartedAt must be a UTC Docker timestamp")
    started = datetime.strptime(match.group(1), "%Y-%m-%dT%H:%M:%S").replace(
        tzinfo=timezone.utc
    )
    age = int((datetime.now(timezone.utc) - started).total_seconds())
    print(max(age, 0))
except (IndexError, TypeError, ValueError):
    raise SystemExit(1)
PY
}

within_startup_grace() {
  local age
  [ "$APP_STARTUP_GRACE_SECONDS" -gt 0 ] || return 1
  age="$(container_start_age_seconds)" || return 1
  [ "$age" -lt "$APP_STARTUP_GRACE_SECONDS" ]
}

recover() {
  if [ -z "${NEURAL_VAULT_RECOVERY_UNIT:-}" ]; then
    echo "Vault did not respond. Check the brain container logs." >&2
    exit 1
  fi
  run_control_plane systemctl restart -- "$NEURAL_VAULT_RECOVERY_UNIT" 2>>"$RECOVERY_LOG" || exit 1
}

restarted=0
startup_grace_active=0
if ! app_up; then
  sleep 3
  if ! app_up; then
    if within_startup_grace; then
      startup_grace_active=1
    else
      printf '%s RECOVERY: app /health down twice, restarting stack\n' \
        "$(date -u +%Y-%m-%dT%H:%M:%SZ)" >> "$RECOVERY_LOG" 2>/dev/null || true
      recover
      restarted=1
    fi
  fi
fi

# MCP task-group liveness (2026-08-12). A crashed StreamableHTTP session
# manager 500s every MCP request while /health stays 200, so the REST probe
# above cannot catch it. The probe deliberately carries a bogus session id:
# session-less requests allocate a transport, while a bogus id is rejected 4xx
# without allocation. A 4xx therefore means the manager is alive; 500, 000, or
# no response means it is dead. Two consecutive dead probes trigger recovery.
mcp_code=""
mcp_dead() {
  mcp_code="$(curl -s -o /dev/null -w '%{http_code}' --max-time 5 -X POST "$MCP_LOCAL/" \
    -H 'Content-Type: application/json' -H 'Accept: application/json, text/event-stream' \
    -H 'mcp-session-id: 00000000000000000000000000000000' \
    -d '{"jsonrpc":"2.0","id":0,"method":"ping"}' 2>/dev/null)"
  [ "$mcp_code" = "500" ] || [ "$mcp_code" = "000" ] || [ -z "$mcp_code" ]
}

# Do not let the MCP probe bypass an in-progress REST startup grace, and skip
# it after an in-invocation restart while the MCP port is legitimately down.
if [ "$restarted" -eq 0 ] && [ "$startup_grace_active" -eq 0 ] && mcp_dead; then
  first_code="$mcp_code"
  sleep 3
  if mcp_dead && ! within_startup_grace; then
    printf '%s RECOVERY: MCP probe dead twice (codes %s,%s), restarting stack\n' \
      "$(date -u +%Y-%m-%dT%H:%M:%SZ)" "${first_code:-none}" "${mcp_code:-none}" \
      >> "$RECOVERY_LOG" 2>/dev/null || true
    recover
  fi
fi

# ---------------------------------------------------------------------------
# SECTION B: optional checks. These create one session per invocation.
if [ "${RUN_ASSERTIONS:-0}" != "1" ]; then
  exit 0
fi

fail=0
pass() { printf 'PASS  %s\n' "$1"; }
bad()  { printf 'FAIL  %s\n' "$1"; fail=1; }
warn() { printf 'WARN  %s\n' "$1"; }

# Bearer token (Caddy validates it at the edge). Optional — the endpoints may be
# open depending on deploy; only used if present.
TOKEN="${NEURAL_VAULT_API_TOKEN:-${VAULT_API_TOKEN:-}}"
if [ -z "$TOKEN" ] && [ -f "$CONFIG" ]; then
  TOKEN="$(sed -n 's/^NEURAL_VAULT_API_TOKEN=//p' "$CONFIG" | tail -1 | tr -d '\r')"
fi
auth=()
[ -n "$TOKEN" ] && auth=(-H "Authorization: Bearer $TOKEN")

# 0. Public liveness (through Caddy — catches edge breakage the local probe misses)
if curl -fsS --max-time 15 ${auth[@]+"${auth[@]}"} "$BRAIN_API/health" >/dev/null 2>&1; then
  pass "server /health reachable"
else
  bad "server /health unreachable at $BRAIN_API"
fi

# 1. Limit the size of session_start responses.
body="$(curl -fsS --max-time 20 ${auth[@]+"${auth[@]}"} -H 'Content-Type: application/json' \
  -X POST "$APP_LOCAL/sessions/start" -d '{"source":"healthcheck"}' 2>/dev/null)"
if [ -z "$body" ]; then
  bad "session_start returned no body (could not measure payload size)"
else
  bytes="$(printf '%s' "$body" | wc -c | tr -d ' ')"
  if [ "$bytes" -le "$SESSION_START_MAX_BYTES" ]; then
    pass "session_start payload ${bytes}B <= ${SESSION_START_MAX_BYTES}B"
  else
    bad "session_start payload ${bytes}B EXCEEDS ${SESSION_START_MAX_BYTES}B (bloat regression)"
  fi
fi

# Optional bridge check. Only inspect a state file if configured.
if [ -z "$BRIDGE_STATE" ]; then
  :
elif [ ! -f "$BRIDGE_STATE" ]; then
  if [ "${REQUIRE_CLAUDE_MEM_BRIDGE:-0}" = "1" ]; then
    bad "required bridge state file missing"
  else
    warn "configured bridge state file not found"
  fi
else
  age_hours="$(python3 - "$BRIDGE_STATE" <<'PY'
import json, sys
from datetime import datetime, timezone
try:
    st = json.load(open(sys.argv[1]))
    lr = st.get("last_run")
    if not lr:
        print("-1"); sys.exit(0)
    dt = datetime.fromisoformat(lr)
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=timezone.utc)
    hours = (datetime.now(timezone.utc) - dt).total_seconds() / 3600.0
    print(f"{hours:.1f}")
except Exception:
    print("-1")
PY
)"
  if [ "$age_hours" = "-1" ]; then
    bad "bridge last_run unreadable in $BRIDGE_STATE"
  elif awk "BEGIN{exit !($age_hours <= $BRIDGE_MAX_AGE_HOURS)}"; then
    pass "claude-mem bridge last ran ${age_hours}h ago (<= ${BRIDGE_MAX_AGE_HOURS}h)"
  else
    bad "claude-mem bridge stale: last ran ${age_hours}h ago (> ${BRIDGE_MAX_AGE_HOURS}h)"
  fi
fi

# 3. Check the last 24 hours for categories outside the active taxonomy.
# Older workers can still assign legacy values after a schema migration.
VAULT_DB="${VAULT_DB:-/data/vault/brain.db}"
drift="$(python3 - "$VAULT_DB" <<'PY'
import sqlite3, sys
from datetime import datetime, timedelta, timezone
KINDS = {"solution","problem","finding","implementation","lesson","reference",
         "decision","plan","entity","tool","insight","cluster","artifact","unsorted"}
cutoff = (datetime.now(timezone.utc) - timedelta(hours=24)).isoformat()
try:
    db = sqlite3.connect(f"file:{sys.argv[1]}?mode=ro", uri=True)
    rows = db.execute(
        "SELECT category, COUNT(*) FROM notes WHERE created_at >= ? GROUP BY category",
        (cutoff,),
    ).fetchall()
    bad = {c: n for c, n in rows if c not in KINDS}
    if bad:
        print(f"{sum(bad.values())} {bad}")
    else:
        print("0")
except Exception as e:
    print(f"-1 {e}")
PY
)"
drift_count="${drift%% *}"
if [ "$drift_count" = "0" ]; then
  pass "taxonomy drift: 0 non-kind notes created in last 24h"
elif [ "$drift_count" = "-1" ]; then
  bad "taxonomy drift probe unreadable: ${drift#* }"
else
  bad "taxonomy DRIFT: ${drift_count} note(s) in last 24h outside the v2 kind set: ${drift#* } — an ingest lane is misclassifying (check ingest worker version + INGEST_CLASSIFY_BACKEND)"
fi

# Ingestion can stall even when the service still responds.
ingest_state="$(curl -fsS --max-time 10 "$APP_LOCAL/health" 2>/dev/null \
  | python3 -c 'import json,sys
try:
    d = json.load(sys.stdin)
    print(d.get("ingest", "absent"), round(float(d.get("oldest_pending_hours", 0)), 1))
except Exception:
    print("unreadable 0")' 2>/dev/null || echo "unreachable 0")"
case "${ingest_state%% *}" in
  ok)      pass "ingest live (oldest pending ${ingest_state##* }h)" ;;
  stalled) bad "INGEST STALLED (oldest pending ${ingest_state##* }h). Check the ingest worker logs." ;;
  unknown) bad  "ingest liveness probe errored inside /health (see brain logs)" ;;
  absent)  bad  "/health has no 'ingest' field — the liveness guard is not deployed" ;;
  *)       bad  "ingest liveness unreadable from /health" ;;
esac

echo "---"
if [ "$fail" -eq 0 ]; then
  echo "healthcheck: OK"
else
  echo "healthcheck: FAILURES DETECTED"
fi
exit "$fail"
