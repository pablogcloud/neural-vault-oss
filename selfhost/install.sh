#!/bin/sh
# Neural Vault self-host installer (Linux, macOS, WSL).
# Safe to run again: it never replaces a secret that you already set.
#
# Usage: sh selfhost/install.sh [--dry-run] [--skip-docker-check]
#   --dry-run            show the actions. Change nothing. Docker not needed.
#   --skip-docker-check  write .env and the data folder without Docker (CI).
set -eu
umask 077

DRY_RUN=0
SKIP_DOCKER=0
for arg in "$@"; do
  case "$arg" in
    --dry-run) DRY_RUN=1 ;;
    --skip-docker-check) SKIP_DOCKER=1 ;;
    -h|--help) sed -n '2,8p' "$0"; exit 0 ;;
    *) echo "unknown option: $arg" >&2; exit 2 ;;
  esac
done

SCRIPT_DIR=$(CDPATH= cd -- "$(dirname -- "$0")" && pwd)
ENV_FILE="$SCRIPT_DIR/.env"
EXAMPLE_FILE="$SCRIPT_DIR/.env.example"
COMPOSE_FILE="$SCRIPT_DIR/docker-compose.selfhost.yml"
GENERATOR="$SCRIPT_DIR/router-bridge/generate-mcp-config.mjs"

say() { printf '%s\n' "$*"; }
die() { printf 'ERROR: %s\n' "$*" >&2; exit 1; }

[ -f "$EXAMPLE_FILE" ] || die "missing $EXAMPLE_FILE"

# Last value of KEY in an env file, without CR or surrounding quotes.
env_value() {
  sed -n "s/^$1=//p" "$2" | tail -n 1 | tr -d '\r' | sed 's/^"\(.*\)"$/\1/'
}

# 32 random bytes as 64 hex characters.
random_hex() {
  value=$(od -An -N32 -tx1 /dev/urandom | tr -d ' \n')
  [ "${#value}" -eq 64 ] || die "cannot read /dev/urandom"
  printf '%s' "$value"
}

# Give KEY a random value when it is missing, empty or a placeholder.
ensure_secret() {
  key=$1
  current=$(env_value "$key" "$ENV_FILE")
  case "$current" in
    ""|CHANGE_ME*) ;;
    *) say "keep: $key is already set"; return 0 ;;
  esac
  secret=$(random_hex)
  tmp="$ENV_FILE.tmp"
  # The secret goes through the environment, not the process list.
  NV_KEY="$key" NV_SECRET="$secret" awk '
    index($0, ENVIRON["NV_KEY"] "=") == 1 {
      print ENVIRON["NV_KEY"] "=" ENVIRON["NV_SECRET"]; done = 1; next
    }
    { print }
    END { if (!done) print ENVIRON["NV_KEY"] "=" ENVIRON["NV_SECRET"] }
  ' "$ENV_FILE" > "$tmp"
  mv "$tmp" "$ENV_FILE"
  say "set: $key (random value)"
}

# --- 1. Docker ---------------------------------------------------------------
if [ "$DRY_RUN" -eq 1 ]; then
  say "dry-run: skip the Docker check"
elif [ "$SKIP_DOCKER" -eq 1 ]; then
  say "skip the Docker check"
else
  command -v docker >/dev/null 2>&1 || die "Docker is not installed. See https://docs.docker.com/get-docker/"
  docker compose version >/dev/null 2>&1 || die "Docker Compose v2 is not available ('docker compose')"
  docker info >/dev/null 2>&1 || die "Docker is installed but the daemon does not answer. Start Docker."
  say "ok: Docker and Compose are available"
fi

# --- 2. Settings and secrets -------------------------------------------------
if [ "$DRY_RUN" -eq 1 ]; then
  if [ -f "$ENV_FILE" ]; then
    say "dry-run: keep the existing $ENV_FILE and fill missing secrets"
    SOURCE_ENV="$ENV_FILE"
  else
    say "dry-run: copy .env.example to $ENV_FILE and create random secrets"
    SOURCE_ENV="$EXAMPLE_FILE"
  fi
else
  if [ ! -f "$ENV_FILE" ]; then
    tr -d '\r' < "$EXAMPLE_FILE" > "$ENV_FILE"
    say "created: $ENV_FILE"
  fi
  ensure_secret NEURAL_VAULT_API_TOKEN
  ensure_secret NEURAL_VAULT_MCP_PATH_SECRET
  chmod 600 "$ENV_FILE" 2>/dev/null || true
  SOURCE_ENV="$ENV_FILE"
fi

# --- 3. Data folder ----------------------------------------------------------
# The shell environment wins over .env, the same as in Docker Compose.
DATA_DIR=${NEURAL_VAULT_DATA_DIR:-$(env_value NEURAL_VAULT_DATA_DIR "$SOURCE_ENV")}
DATA_DIR=${DATA_DIR:-./data}
case "$DATA_DIR" in
  /*) DATA_PATH=$DATA_DIR ;;
  "~/"*) DATA_PATH="$HOME/${DATA_DIR#??}" ;;
  .*) DATA_PATH="$SCRIPT_DIR/$DATA_DIR" ;;
  [A-Za-z]:*) DATA_PATH=$DATA_DIR ;;
  vault-data) DATA_PATH="" ;;
  *) die "NEURAL_VAULT_DATA_DIR must be 'vault-data' or a path that starts with '/', './' or '~/'" ;;
esac
if [ -z "$DATA_PATH" ]; then
  say "data: Docker volume vault-data"
elif [ "$DRY_RUN" -eq 1 ]; then
  say "dry-run: create the data folder $DATA_PATH"
else
  mkdir -p "$DATA_PATH"
  say "data: $DATA_PATH"
fi

# --- 4. Next steps -----------------------------------------------------------
API_PORT=$(env_value NEURAL_VAULT_API_PORT "$SOURCE_ENV")
MCP_PORT=$(env_value NEURAL_VAULT_MCP_PORT "$SOURCE_ENV")
API_PORT=${API_PORT:-8100}
MCP_PORT=${MCP_PORT:-3334}

say ""
say "Next steps"
say "  1. Start the vault:"
say "     docker compose --env-file \"$ENV_FILE\" -f \"$COMPOSE_FILE\" up -d --build"
say "  2. Check it (the first start can take two minutes):"
say "     curl -fsS http://127.0.0.1:$API_PORT/health"
say "  3. Print the MCP client config (claude, codex, cursor, gemini, opencode or t3):"
say "     node \"$GENERATOR\" --client claude --url http://localhost:$MCP_PORT/ --no-token"
say ""
say "HTTPS access from other machines"
say "  Set NEURAL_VAULT_DOMAIN in $ENV_FILE, then start with the tls profile:"
say "     docker compose --env-file \"$ENV_FILE\" -f \"$COMPOSE_FILE\" --profile tls up -d --build"
say "  Generate an MCP client entry that references the token by name:"
say "     node \"$GENERATOR\" --client codex --url https://YOUR_DOMAIN/mcp --token-env NEURAL_VAULT_API_TOKEN"
