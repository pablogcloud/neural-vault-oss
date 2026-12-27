#!/usr/bin/env bash
# Hourly graph.json regeneration wrapper (host crontab entry).
#
# Why a wrapper and not `python3 regen_graph_canonical.py` directly:
#   * The regen must run INSIDE the brain container -- that is where numpy
#     (spaCy/thinc dep) lives and it matches the numpy version the in-container
#     link_worker uses, so cron- and worker-produced coordinates stay identical.
#   * public/graph.json may carry the immutable bit (chattr +i). The container
#     lacks CAP_LINUX_IMMUTABLE, so only the host can clear it. We clear it here
#     but deliberately do NOT re-set it: a host-set +i would make the container's
#     own link_worker regen writes fail.
#
# Success is chained to an Uptime Kuma push monitor. The push URL (which carries
# the monitor token) is passed via the KUMA_PUSH_URL env from the crontab line,
# so no secret is committed to the repo.
set -uo pipefail

GRAPH="${GRAPH_PATH:-/data/public/graph.json}"
CONTAINER="${BRAIN_CONTAINER:-neural-vault-brain}"
SCRIPT="${REGEN_SCRIPT:-/data/neural-vault/scripts/regen_graph_canonical.py}"

# Clear the immutable bit if present (no-op otherwise); ignore if unsupported.
chattr -i "$GRAPH" 2>/dev/null || true

docker exec "$CONTAINER" python3 "$SCRIPT"
rc=$?

if [ "$rc" -eq 0 ] && [ -n "${KUMA_PUSH_URL:-}" ]; then
    curl -fsS -m 10 --retry 3 "${KUMA_PUSH_URL}?status=up&msg=OK&ping=" >/dev/null 2>&1
fi

exit "$rc"
