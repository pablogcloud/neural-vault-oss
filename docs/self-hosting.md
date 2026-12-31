# Self-hosting Neural Vault

Start with the [VPS and spare-PC walkthrough](../README.md#choose-a-host). This guide covers manual operation, settings and recovery. Run commands from the root of your own clean copy. Use Python 3.10+ for the CLI and Docker with the Compose plugin for the server. The optional Node.js bridge needs Node.js 18+.

## What runs where

| Component | Listener or storage | Access |
| --- | --- | --- |
| REST and local embedding workers | `127.0.0.1:8100`, SQLite under `/data/vault` | Personal API token. Health, discovery and the login flow have separate rules. |
| MCP | `127.0.0.1:3334/` | Local, trusted clients only. For personal mode the process uses the server's own token to call REST. |
| Caddy | HTTP 80 and HTTPS 443 | Enable exactly one proxy profile. Both use persistent volumes for certificates and configuration. |
| CLI and model selection | On the agent workstation | The CLI uses `config.env`. Link and cost data live in `routing.json`. Both files default to `~/.config/neural-vault/`. |

Use a disk that supports SQLite locking. Keep one writer service per data directory. Avoid sync folders and shared network drives. On a spare PC, check sleep, restart and disk settings. On a VPS, confirm control of DNS, firewall rules and a separate backup destination.

## Guided setup and unattended operation

| POSIX option | PowerShell option | Purpose |
| --- | --- | --- |
| `--core` | `-Core` | Local API and MCP. No proxy. |
| `--tls` | `-Tls` | HTTPS for remote agents. |
| `--viewer` | `-Viewer` | HTTPS, browser login and review panel. |
| `--review-mode` | `-ReviewMode` | Queue proposed notes. A repeat run keeps an existing review setting. |
| `--seed` | `-Seed` | Seed starter engineering principles (`vault seed --pack engineering-principles`) after healthcheck passes. |
| `--hourly-learning` | `-HourlyLearning` | Audit closed personal sessions and feedback on the Vault host every hour. |
| `--no-hourly-learning` | `-NoHourlyLearning` | Turn off scheduled audits and keep previous decisions. |
| `--no-start` | `-NoStart` | Prepare files without starting Docker. `--skip-docker-check` and `-SkipDockerCheck` also select offline setup. |
| `--skip-agents` | `-SkipAgents` | Defer workstation subscription setup. |
| `--non-interactive` | `-NonInteractive` | No questions or client enrollment. Existing CLI configuration stays intact. |

The installers create `selfhost/.env` from [the example](../selfhost/.env.example), fill missing or placeholder secrets and prepare storage. They do not replace configured tokens. Without a profile option, the wizard asks about the viewer. An unattended installation defaults to core. For a remote host set the domain before running the wizard.

```sh
sh selfhost/setup.sh --core --no-start --non-interactive
docker compose --env-file selfhost/.env -f selfhost/docker-compose.selfhost.yml config --quiet
sh selfhost/setup.sh --core --non-interactive
python3 bin/vault doctor --json
```

```powershell
.\selfhost\setup.ps1 -Core -NoStart -NonInteractive
docker compose --env-file selfhost/.env -f selfhost/docker-compose.selfhost.yml config --quiet
.\selfhost\setup.ps1 -Core -NonInteractive
python bin/vault doctor --json
```

If the CLI already targets another Vault, use `NEURAL_VAULT_CONFIG` to select a separate file before setup. The wizard tests the local server even if the saved CLI connection stays unchanged. When installing on an unattended host, run `python3 bin/vault config setup` later on each agent computer.

### Manual Compose operation

```sh
sh selfhost/install.sh
# Edit selfhost/.env now.
docker compose --env-file selfhost/.env -f selfhost/docker-compose.selfhost.yml up -d --build
python3 bin/vault init --url http://127.0.0.1:8100
python3 bin/vault doctor
```

On Windows use `.\selfhost\install.ps1` and `python`. Paste the token at the prompt. The file-only installer also supports `--dry-run` or `-DryRun`. Use `docker compose ... config --quiet` to check syntax without printing resolved settings. For HTTPS add `--profile tls` or `--profile viewer` before `up`. To switch profiles, stop the current proxy with the old profile before starting the new one. Do not run both proxies on the same ports.

## Browser login and review

For an interactive viewer install, use `sh selfhost/setup.sh --viewer --review-mode`. The wizard prompts for the initial password. Use at least 12 characters. To enable optional TOTP or prepare for unattended startup, run this on a private terminal.

```sh
python3 scripts/vault_auth_setup.py --username owner --totp --format env
```

Omit `--totp` for password-only login. Put the output settings in `selfhost/.env`. Keep the single quotes around the password hash so Compose preserves dollar signs. Store the authenticator secret and recovery copy separately. Do not put generated settings, QR content or secrets in logs, issues or a repository. Restart with `--profile viewer up -d` to apply changes. Changing the session secret invalidates previous browser sessions.

The viewer uses `/login` and `/viewer/`. Review mode holds new agent notes until approval. Select **Review** to approve, promote or reject. Set `VAULT_APPROVAL_MODE=auto` and recreate the service to turn off review for future writes.

### Local browser certificate

For `NEURAL_VAULT_DOMAIN=localhost` the Caddy container uses a local certificate authority. Only trust it if you control this installation. For the viewer profile, copy the **public root certificate** from your own container.

```sh
docker compose --env-file selfhost/.env -f selfhost/docker-compose.selfhost.yml --profile viewer cp caddy-viewer:/data/caddy/pki/authorities/local/root.crt ./vault-local-root.crt
curl --cacert ./vault-local-root.crt https://localhost/health
```

Follow the [Caddy local HTTPS guidance](https://caddyserver.com/docs/automatic-https#local-https) to trust that certificate in your browser or OS. Never export the private key. If you only need agents, use core with local MCP or a tunnel. On public DNS, Caddy normally uses a publicly trusted certificate.

## Remote access

| Path | Access |
| --- | --- |
| `/health` | Public status. It can contain operational counts. |
| `/.well-known/mcp.json` | Discovery. Send a bearer token through the `tls` profile. |
| `/mcp` | MCP with `Authorization: Bearer` and the API token. |
| `/mcp-<path secret>/` | Compatibility for clients without headers. Prefer the header since URLs can enter logs. |
| `/login`, `/viewer/`, `/viewer-review/*` | Viewer profile only. Browser session and origin checks apply. |
| Other REST paths | API bearer token. |

Keep local ports closed to the network. Use a current Docker Engine and check the [Docker firewall notes](https://docs.docker.com/engine/install/ubuntu/#firewall-limitations). To test, run `curl -fsS https://vault.example.com/health` and `python3 bin/vault doctor` from a configured workstation. Use `https://vault.example.com/mcp` as the server URL for remote MCP clients. Never put a password or agent token in that URL.

## Environment reference

Set these variables in `selfhost/.env`. Exported shell variables take precedence. Start from the example and recreate affected services after edits. A shell variable on the host only reaches a container if the Compose file passes it through.

| Variable | Default or purpose |
| --- | --- |
| `NEURAL_VAULT_API_TOKEN` | Generated bearer token. Compose supplies it to the API and ingest service. |
| `NEURAL_VAULT_MCP_PATH_SECRET` | Separate generated secret for path-based MCP access. Use a unique value for each secret, at least 32 characters from `A-Z a-z 0-9 _ -`. |
| `NEURAL_VAULT_BIND_ADDR` | `127.0.0.1` for the raw API and MCP ports. |
| `NEURAL_VAULT_API_PORT` and `NEURAL_VAULT_MCP_PORT` | Host ports `8100` and `3334`. Update clients if you change them. |
| `NEURAL_VAULT_HTTP_PORT` and `NEURAL_VAULT_HTTPS_PORT` | `80` and `443`. Public certificate validation needs the appropriate external ports to reach Caddy. |
| `NEURAL_VAULT_DOMAIN` | `localhost` for local tests. Use the DNS name for a VPS. |
| `NEURAL_VAULT_DATA_DIR` | `./data` relative to `selfhost/`, an absolute directory, or `vault-data` for a Docker volume. |
| `VAULT_APPROVAL_MODE` | `auto` activates new notes immediately. `review` requires approval. |
| `VAULT_AUTH_USERNAME`, `VAULT_AUTH_PASSWORD_HASH` and `VAULT_AUTH_SESSION_SECRET` | Viewer login. Use the helper above. |
| `VAULT_AUTH_TOTP_SECRET` and `VAULT_AUTH_SESSION_TTL_SECONDS` | Optional second factor and session lifetime in seconds. The normal lifetime is seven days. |
| `TIER_WORKER_DRY_RUN` | `1` counts potential demotions. `0` applies them. |
| `VAULT_LEARNING_ENABLED` | Defaults to `0`. Set `1` for [hourly learning](learning.md) in personal mode. The same worker handles spare PCs and servers. Check `python3 bin/vault learning status` after startup. |
| `SEARCH_MIN_VEC_SIM` and `SEARCH_MIN_BM25_SCORE` | Retrieval thresholds. Leave unset to use application defaults. |
| `INGEST_LOOP_ENABLED` | New installer files use `1`. The bundled worker processes queued memories. Existing files with `0` or a missing setting need a separate consumer. Use one worker per database. |
| `INGEST_CLASSIFY_BACKEND` | `rules` for the self-host stack. Other options include `openai-compat`, `anthropic`, `command` and CLI backends. A client on the host is not automatically present in the image. |
| `VAULT_LLM_BACKEND` and `VAULT_LLM_FALLBACKS` | Optional explicit backend and ordered alternatives. The stack defaults to `none` for fallbacks. |
| `VAULT_LLM_BASE_URL`, `VAULT_LLM_MODEL` and `VAULT_LLM_API_KEY` | Endpoint, model ID and optional key for the server's own inference. Container loopback refers to the container. |
| `VAULT_LLM_TIMEOUT_SECONDS` and `VAULT_LLM_COMMAND_JSON` | Inference timeout and optional command argument array for the `command` backend. |
| `OPENROUTER_BASE_URL` and `OPENROUTER_API_KEY` | Optional override and key for OpenRouter. |
| `CATEGORIZATION_ENABLED` and `CATEGORIZATION_BACKEND` | Additional categorization. Off by default in Compose. |
| `JEV_REMOTE_ENABLED` and `JEV_API_KEY` | Optional remote categorization settings. Leave unset unless you chose that service. |

Server-side inference and workstation subscription routing have separate settings. Enabling remote inference can send note content to that provider. Read [organization mode](organization-mode.md) for separate deployment requirements. A personal token is not a multi-user permission system.

## Day-1 bootstrap and cognitive loop

After the stack is healthy, you can seed starter principles, extract local transcripts offline, and install the cognitive-loop skills and repo-scoped session hooks:

```sh
sh selfhost/setup.sh --viewer --seed
# or directly:
python3 bin/vault seed --pack engineering-principles
python3 bin/vault ruminate <transcripts-dir> <batches-dir>
node selfhost/router-bridge/generate-mcp-config.mjs --install-skills ~/.claude/skills
node selfhost/router-bridge/generate-mcp-config.mjs --install-hooks /path/to/your-repo
python3 bin/vault graduate <note_id> --enforced-by <ref>
python3 bin/vault export --obsidian <dir>
```

## Backup and restore

Back up the database before an upgrade and on a schedule that fits the amount of data you can afford to lose. [SQLite's online backup API](https://www.sqlite.org/backup.html) takes a consistent snapshot while the service runs. Copying only the active `brain.db` can omit recent writes in its WAL.

The commands below work with the bind mount and the named volume. Run them in a private terminal. Keep the destination outside the repository. On Windows, use the same Docker commands from PowerShell and change the destination to a private directory.

```sh
docker compose --env-file selfhost/.env -f selfhost/docker-compose.selfhost.yml exec -T brain python -c "import sqlite3, pathlib; d=pathlib.Path('/data/vault/backups'); d.mkdir(mode=0o700, exist_ok=True); s=sqlite3.connect('file:/data/vault/brain.db?mode=ro', uri=True); t=sqlite3.connect(d/'snapshot.db'); s.backup(t); print(t.execute('PRAGMA quick_check').fetchone()[0]); t.close(); s.close()"
docker compose --env-file selfhost/.env -f selfhost/docker-compose.selfhost.yml cp brain:/data/vault/backups/snapshot.db ../vault-snapshot.db
```

Expect `ok` before copying. Give each off-host copy a unique dated name. Keep the previous known-good copy. Protect the database, any separate notes or attachments, `selfhost/.env` and any custom files. Keep secret material separate from database copies. The CLI and routing files belong to each workstation. The snapshot contains the database only.

**Restore without overwriting your old data**

1. Test readability first. From the repository root run `python3 -c "import sqlite3; db=sqlite3.connect('file:../vault-snapshot.db?mode=ro', uri=True); print(db.execute('PRAGMA quick_check').fetchone()[0], db.execute('SELECT count(*) FROM notes').fetchone()[0])"`. Expect `ok` and a plausible note count.
2. Record the current data directory and installed version. Stop the stack with the same profile you used. For example, `docker compose --env-file selfhost/.env -f selfhost/docker-compose.selfhost.yml --profile viewer stop`.
3. Create a new, empty private directory outside the source tree. Copy the verified snapshot into it as `brain.db`. Restore any separate files you need. Do not bring old `-wal` or `-shm` files into this directory.
4. In `selfhost/.env` set `NEURAL_VAULT_DATA_DIR` to the absolute path of that directory. Check for a shell override. Keep the original folder or volume intact.
5. Start the same version and profile with `up -d`. Run `python3 bin/vault doctor` and search for a known note. To roll back, stop the stack, restore the old setting and restart with the previous version.

## Share a clean copy

Keep local account data, client settings, backups, volume contents and environment files outside the shared tree. For a source distribution, archive only the reviewed Git tree. Do not compress your running server's working directory. A Git clone also includes history and commit authors.

For an extra check, set `VAULT_RELEASE_DENY` locally to a comma-separated list of organization names, hostnames and identifiers to exclude. Keep the list out of source control. Run the following command from a clean source checkout with Python 3.11+ and the `pytest` and `PyYAML` packages installed.

```sh
python3 -m pytest -q tests/test_oss_privacy.py tests/test_selfhost_packaging.py::test_selfhost_package_has_no_private_data
```

Review the actual archive and inspect screenshots manually. The checks detect common patterns and embedded image metadata. They cannot identify every sensitive fact.

## Troubleshooting

- **Permission denied by Docker**. Check `docker info` and the [Linux post-install guide](https://docs.docker.com/engine/install/linux-postinstall/). Docker group membership grants extensive host access.
- **Startup fails**. Run `docker compose --env-file selfhost/.env -f selfhost/docker-compose.selfhost.yml logs --tail 80 brain`. Check available storage, downloads and permissions on the mount. Check that the API and MCP ports are free.
- **Proxy does not start**. Check that only one proxy profile runs, the domain resolves to the host, 80 and 443 are available and the generated secrets are unchanged. Use `--profile viewer logs --tail 80 caddy-viewer` or `--profile tls logs --tail 80 caddy` in the Compose command.
- **401 or discovery failed**. Check `NEURAL_VAULT_URL` and `NEURAL_VAULT_API_TOKEN` in the client's environment and CLI file. A stale environment variable overrides the file. Reinitialize the client after rotating a token.
- **Viewer unavailable**. Confirm the password hash is single-quoted, the session secret is set and the server uses the viewer profile. Use the HTTPS hostname configured in Caddy.
- **Subscription report empty**. Run [the workstation wizard](agent-router-bundle.md#local-model-selection) on the machine used to run the agents. The server does not enroll clients.

[Architecture](architecture.md) · [Organization mode](organization-mode.md) · [Routing](agent-router-bundle.md) · [Evaluation](../eval/benchmarks/README.md)
