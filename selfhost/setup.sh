#!/bin/sh
# Run the platform installer, then the shared setup and agent wizard.
set -eu
umask 077
here=$(CDPATH= cd -- "$(dirname -- "$0")" && pwd)
skip=""
profile=""
for arg in "$@"; do
  case "$arg" in
    --skip-docker-check|--no-start) skip="--skip-docker-check" ;;
    --viewer|--tls|--core)
      if [ -n "$profile" ] && [ "$profile" != "$arg" ]; then
        echo "Choose only one of --core, --tls and --viewer." >&2
        exit 2
      fi
      profile=$arg ;;
    --non-interactive|--review-mode|--seed|--skip-agents|--hourly-learning|--no-hourly-learning) ;;
    --help|-h) exec python3 "$here/../scripts/setup_vault.py" --help ;;
    *) echo "Unknown option: $arg" >&2; exit 2 ;;
  esac
done
command -v python3 >/dev/null 2>&1 || { echo "Install Python 3.10+ for guided setup." >&2; exit 1; }
sh "$here/install.sh" $skip
exec python3 "$here/../scripts/setup_vault.py" "$@"
