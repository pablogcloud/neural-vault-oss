# ![Neural Vault · Shared memory for coding agents](docs/assets/neural-vault.svg)

**Save a fix with one agent and find it with another.** Neural Vault stores notes, playbooks and feedback in SQLite on your own computer or server.

The optional [model router](#link-subscriptions-and-choose-models) weighs quality, cost, quota resets and discounts across your plans, APIs and local models. The Vault works without a subscription.

[Spare PC](#run-on-a-spare-pc) · [VPS](#run-on-a-vps) · [Agents](#connect-your-agents) · [Learning](#record-lessons-and-review-sessions) · [Subscriptions](#link-subscriptions-and-choose-models) · [Backup](#back-up-and-update) · [Troubleshooting](#troubleshooting) · [Architecture](#how-neural-vault-works) · [Support](#support)

![The viewer shows a saved Caddy fix, the problem it solved and the agents that recalled it.](docs/assets/note-provenance.png)

*The demo viewer shows who saved a fix, who used it and whether it helped.* [View full size](docs/assets/note-provenance.png)

## Choose a host

| Where the Vault runs | How agents reach it | Setup |
| --- | --- | --- |
| Spare PC, laptop or workstation | Same machine or an SSH tunnel | `--core` |
| Linux VPS or a server with public DNS | HTTPS with a bearer token | `--tls` |
| Server with the browser graph and review queue | HTTPS with separate browser login and agent token | `--viewer --review-mode` |

Run one Vault server. Run subscription setup separately on each computer where your agents sign in. A remote VPS cannot see the models on your laptop. A personal Vault shares all its content with everyone who holds the agent token. For separate user identities, read [organization mode](docs/organization-mode.md) before connecting a team.

![Plan details stay on the workstation. An agent reaches the Vault through loopback, an SSH tunnel or HTTPS.](docs/assets/deployment.svg)

### Before you start

1. On the GitHub repository page, select **Code → Download ZIP** and extract the archive, or clone the repository. Open a terminal **in the directory that contains `selfhost`, `brain` and `bin`**. Run all commands here.
2. Install Python 3.10 or later for the wizard and CLI. Install [Docker Engine on Linux](https://docs.docker.com/engine/install/) with the [Compose plugin](https://docs.docker.com/compose/install/linux/), or Docker Desktop for [Windows](https://docs.docker.com/desktop/setup/install/windows-install/) or [macOS](https://docs.docker.com/desktop/setup/install/mac-install/). Use Linux containers. Node.js 18 or later is optional for generating client settings and using the Node bridge.
3. Check `docker info`, `docker compose version` and `python3 --version`. On Windows use `python --version` and `python` in place of `python3` below. Start Docker if the daemon does not respond.
4. Use a local disk for the SQLite directory. Allow space for the image, build cache, model, notes and backups. The first build needs Internet access for Python packages, the language model for text processing and the embedding model. A GPU is optional.

## Run on a spare PC

Keep the machine awake while agents use it. Enable Docker at startup. The default data directory is `selfhost/data`. To use a named volume on Docker Desktop, run the file-only installer first (`sh selfhost/install.sh` or `.\selfhost\install.ps1`), then set `NEURAL_VAULT_DATA_DIR=vault-data` in `selfhost/.env` before the first start.

**Linux or macOS**

```sh
sh selfhost/setup.sh --core
python3 bin/vault doctor
```

**Windows PowerShell**

```powershell
.\selfhost\setup.ps1 -Core
python bin/vault doctor
```

Setup generates two random secrets, prepares the storage directory, initializes the local CLI, builds the image, starts the server and waits for the API. It then offers to link subscriptions. Keep `selfhost/.env` private. A repeat run keeps the secrets and asks before replacing an existing CLI connection.

On the same machine use `http://127.0.0.1:8100` for REST and `http://127.0.0.1:3334/` for MCP. The local MCP listener trusts processes that can reach it. Keep both ports bound to loopback. Use a current Docker Engine. [Docker documents how loopback publishing works](https://docs.docker.com/engine/network/port-publishing/).

For a second computer, use a private SSH tunnel from the agent computer to a host with SSH enabled. Replace `user@vault-host` with your SSH destination. Leave the terminal open.

```sh
ssh -N -L 8100:127.0.0.1:8100 -L 3334:127.0.0.1:3334 user@vault-host
```

Use the same loopback URLs on the agent computer. The REST API still needs its token. For a local browser viewer, run `sh selfhost/setup.sh --viewer --review-mode` or `.\selfhost\setup.ps1 -Viewer -ReviewMode` instead. Open `https://localhost/viewer/` after [trusting the local Caddy CA](docs/self-hosting.md#local-browser-certificate). The HTTPS profiles also publish ports 80 and 443. Choose core for a loopback-only host.

## Run on a VPS

These steps use Ubuntu and a DNS name. Replace `vault.example.com` everywhere. A private server can use the spare-PC instructions with SSH instead.

1. Use an SSH account authorized to run Docker. Install the [Docker packages for Ubuntu](https://docs.docker.com/engine/install/ubuntu/) and Python 3. After configuring Docker's official package repository, the packages are `docker-ce docker-ce-cli containerd.io docker-buildx-plugin docker-compose-plugin`. Use `docker info` to verify access.
2. Point the domain's A record to the VPS. Add AAAA only if IPv6 reaches that server. Allow inbound TCP 80 and 443 to Caddy, and restrict SSH to trusted sources. Keep 8100 and 3334 private. Check that no other service owns 80 or 443. [Caddy HTTPS requirements](https://caddyserver.com/docs/automatic-https).
3. Put a clean copy of this source tree on the VPS. Run the installer and edit the generated file **before starting HTTPS**.

```sh
sh selfhost/install.sh
nano selfhost/.env
```

Set `NEURAL_VAULT_DOMAIN=vault.example.com` without a scheme or path. Keep `NEURAL_VAULT_BIND_ADDR=127.0.0.1`. Keep both generated secrets. Choose one of the following commands. Both HTTPS profiles use the same ports.

```sh
# HTTPS for REST and MCP only
sh selfhost/setup.sh --tls --skip-agents

# Or HTTPS with a viewer and a queue for proposed memories
sh selfhost/setup.sh --viewer --review-mode --skip-agents
```

For the viewer, set the browser password when prompted. The default username is `owner`. Open `https://vault.example.com/viewer/` and sign in. Agent clients use the API token. The browser password is separate. See [the hosting guide](docs/self-hosting.md) for two-factor authentication and unattended installation.

Check the deployment from the VPS, then check HTTPS from the agent computer.

```sh
docker compose --env-file selfhost/.env -f selfhost/docker-compose.selfhost.yml ps
python3 bin/vault doctor
curl -fsS https://vault.example.com/health
```

Look for a healthy `brain` service, passing CLI checks and JSON from `/health`. A fresh database can have zero notes. The public health check alone does not verify agent access.

## Connect your agents

On each agent computer, use a copy of this source tree. If the server runs elsewhere, get **only** `NEURAL_VAULT_API_TOKEN` from `selfhost/.env` through a secure channel. Run the following command and enter the token at the hidden prompt. For an SSH tunnel, use `http://127.0.0.1:8100` as the URL.

```sh
python3 bin/vault init --url https://vault.example.com
python3 bin/vault doctor
```

The CLI reads `~/.config/neural-vault/config.env`. A separate MCP client needs its own configuration. Merge the generated entry into the file shown by the generator. Preserve any other servers.

```sh
# Same computer or SSH tunnel
node selfhost/router-bridge/generate-mcp-config.mjs --client codex --url http://127.0.0.1:3334/ --no-token

# HTTPS. This writes a variable reference to stdout, with no token value.
node selfhost/router-bridge/generate-mcp-config.mjs --client codex --url https://vault.example.com/mcp --token-env NEURAL_VAULT_API_TOKEN
```

For HTTPS, make that environment variable available to the process that starts the agent. Use your secret manager. The local CLI config is not an environment export. Supported clients include `codex`, `claude`, `cursor`, `gemini` and `opencode`. For T3, configure the MCP URL and the `Authorization` bearer header in its client settings. [Client notes and migration](docs/agent-router-bundle.md).

Restart the client. Ask it to list Vault tools, start a session, search for a harmless example and close the session. A working first search can return no matches. With review mode enabled, approve your first test note in the viewer before testing recall from a second agent.

### Check the first memory

The following commands write a sample note. Run them only in a Vault where you want this test data.

```sh
python3 bin/vault session start --source demo-client
python3 bin/vault session insight "The example atlas uses teal markers for rivers and lakes." --title "Teal atlas markers" --kind lesson
python3 bin/vault session end --summary "Checked memory capture"
```

Allow the worker a few seconds to consume the queue. If review is on, approve the proposed note. Then run `python3 bin/vault search "teal atlas markers"`. You should see the title. New installations run the built-in worker with `INGEST_CLASSIFY_BACKEND=rules`. This requires no model provider. For an upgrade, check `INGEST_LOOP_ENABLED` in `selfhost/.env`. If you use no separate consumer, set it to `1`, select `rules` and recreate the service with the same profile.

## Record lessons and review sessions

In a personal Vault, an agent can save a rule with the problem it solves and the evidence behind it. The recorder saves the complete lesson on the device first. It confirms delivery against the stored Vault record. After an interruption, run `python3 bin/vault learning retry` on the same device.

**Hourly learning is optional.** Accept the prompt in setup, add `--hourly-learning` to the setup command on Linux or macOS, or use `-HourlyLearning` in PowerShell. The Vault worker runs the audit on the host. It needs no external scheduler, model account or access to another repository.

| Step | What happens |
| --- | --- |
| Record | Use `record_verified_lesson` in MCP or `vault learning record` with JSON on standard input. Use `--local-only` in the CLI to keep a rule on one device. |
| Review | The worker checks closed sessions and pairs ratings with actual search results. Missing feedback stays unrated. An operator can approve a supported rule or dismiss a case. |
| Recall | Use `learning_digest` in MCP or `vault learning digest` in the CLI. Helpful sessions raise a rule in the digest. A negative rating removes it from the digest for review. |

```sh
python3 bin/vault learning status
python3 bin/vault learning run
python3 bin/vault learning reviews
python3 bin/vault learning digest
```

The manual run retries pending uploads from this device and audits the server once. It leaves the schedule unchanged. See [the recording example, privacy controls and review workflow](docs/learning.md) before adding real session data.

## Cognitive loop and starter principles

Install the portable workflow skills (`vault-reflect`, `vault-ruminate`, `vault-meditate`, `vault-plan`, `vault-review`) and optional repo-scoped session hooks:

```sh
node selfhost/router-bridge/generate-mcp-config.mjs --install-skills ~/.claude/skills
node selfhost/router-bridge/generate-mcp-config.mjs --install-hooks /path/to/your-repo
```

Seed starter engineering principles during setup (`--seed` / `-Seed`) or afterward, mine local transcripts offline, graduate enforced rules, and export readable notes to Obsidian-compatible markdown:

```sh
python3 bin/vault seed --pack engineering-principles
python3 bin/vault ruminate <transcripts-dir> <batches-dir>
python3 bin/vault graduate <note_id> --enforced-by <ref>
python3 bin/vault export --obsidian ./vault-export
```

## Link subscriptions and choose models

Interactive setup and `vault init` offer this step. Skip it on a server that does not run your agents. You can return at any time.

```sh
python3 bin/vault config setup
python3 bin/vault config report
python3 bin/vault config route --task complex
printf '%s\n' 'Review the checkout change' | python3 bin/vault config route --stdin --json
```

1. Sign in to your providers using their own clients. Confirm which local caches and client status commands the wizard may read. It can read T3 catalogs, Codex account and model metadata, Claude sign-in metadata, OpenCode model lists and local Ollama models. Enter any other plan manually. Installation by itself is never proof of access.
2. Select the models your plan includes. Add each plan once with a unique local ID. Confirm the monthly fee and usual task volume or enter the metered price. If a premium model consumes three credits per standard task, give it a multiplier of 3. Add missing quotas, reset times and promotion dates.
3. Use your own scores or a local agent-config catalog. Optionally download complete public benchmark and price tables from [LLMBenchmark.ai](https://llmbenchmark.ai/api) and [Examenos](https://examenos.com/open-data/). The lookup sends no account list, model choices or task text. A plan price hint needs your confirmation.
4. Review the suggestions for bulk work, routine coding, complex changes, independent review, planning and research. Each candidate shows its estimated cost, value or reason for exclusion. Missing evidence stays visible. No eligible model means no recommendation. Your client or orchestrator decides whether to dispatch.

Run `python3 bin/vault config refresh` to recheck linked clients. Add `--public-catalog` to update public scores and prices. Run `python3 bin/vault config unlink PLAN_ID` to remove a link. This leaves the provider account and billing untouched.

Settings stay in `~/.config/neural-vault/routing.json` on the agent computer. The router does not copy your policies, upload the file into shared memory, store provider passwords or change client settings. See [agent-config imports, scoring, promotions and automation](docs/agent-router-bundle.md#local-model-selection) for the exact formula and a complete example.

### Why a different task can change the model

The router first removes unavailable models and checks that the remaining ones meet the task’s quality requirements. It then compares quality per dollar after adjusting the estimated cost for quota pressure and active discounts. A subscription cost is a share of a prepaid fee. Your provider sets the actual bill.

![In the sample inventory, Standard offers the best value for routine coding. Only Deep clears the higher quality threshold for a migration.](docs/assets/routing-example.svg)

The bars show quality out of 100. The dashed line marks the minimum score for each task.

- **Routine coding** requires 70% of the best eligible score. Standard clears the line and offers the best value at an estimated $0.024 per task.
- **Database migration** requires 93% of the best eligible score. Only Deep qualifies, at an estimated $0.300 per task.

To reproduce the chart, remove the optional dates, quota windows and promotion from the [sample inventory](docs/agent-router-bundle.md#import-a-confirmed-inventory).

A plan at 100% use is blocked until reset. Refresh after the reset to confirm the new balance. When offers overlap, only the largest active discount applies. The router never purchases a plan or sends a task to a model.

## Back up and update

Use the [backup and restore procedure](docs/self-hosting.md#backup-and-restore) before changing versions. Keep a verified off-host copy of the data and a separate protected copy of `selfhost/.env`. Back up workstation settings separately.

Update the source while preserving the host's environment and data. From the same directory and Compose project, repeat the original profile. For example, for a viewer installation run these commands.

```sh
docker compose --env-file selfhost/.env -f selfhost/docker-compose.selfhost.yml --profile viewer up -d --build
python3 bin/vault doctor
```

For `tls`, replace `viewer` with `tls`. For core, omit `--profile viewer`. To pause service, use the same Compose command with `stop` in place of `up -d --build`. Avoid `down -v` because it can remove named volumes.

## Troubleshooting

| Symptom | First check |
| --- | --- |
| Docker cannot connect | Start Docker and check `docker info` under the user that runs setup. |
| Startup stalls | Run `docker compose --env-file selfhost/.env -f selfhost/docker-compose.selfhost.yml logs --tail 80 brain`. Check disk space and build downloads. |
| HTTPS certificate fails | Check DNS, firewalls, ports and the logs for `caddy` or `caddy-viewer`. |
| Agent gets 401 | Check the server token, the client's environment and the HTTPS `/mcp` path. Run `doctor` from the agent machine. |
| No model qualifies | Run `config report`. Check for missing measurements, a name mismatch or an exhausted window. Confirm new models with `config setup`. |
| Notes do not appear | Check the review queue, the server URL and whether both clients use this Vault. |

## How Neural Vault works

An agent saves a note through MCP or REST. With review enabled, the note stays hidden until you approve it. For example, one agent can record a fix for a stale build cache. Another can find that fix by describing the symptom.

![Agent A saves a note to include the lockfile hash in the cache key. Agent B retrieves it and reports that the build passed.](docs/assets/memory-flow.svg)

### How search ranks notes

SQLite FTS5 finds matching words and a local embedding model finds related ideas. The server checks visibility before ranking results. If every match is weak, strict search can return an empty list. Four signals make up the base score.

![Search combines keyword and vector matches. The base score gives 40% to match, 25% to strength, 20% to recency and 15% to links.](docs/assets/retrieval.svg)

An agent can report whether a result helped or hurt. That feedback affects later ranking. A replacement note can point readers away from an obsolete instruction. See the [system diagram](docs/assets/architecture.svg), [memory lifecycle](docs/assets/closed-loop-lifecycle.svg) and [architecture guide](docs/architecture.md).

### Viewer and review queue

The viewer shows related notes, who saved them and which agents used them. The queue lets you approve a proposed memory, promote it to a skill or reject it. These screenshots use demonstration data. Your Vault starts empty.

| Memory graph | Proposed memories |
| :---: | :---: |
| ![Graph of demo notes](docs/assets/galaxy-dither.png) | ![Review queue](docs/assets/review-queue.png) |
| **Agent activity** | **Browser sign-in** |
| ![Agent activity](docs/assets/agent-activity.png) | ![Browser sign-in](docs/assets/login-dither.png) |

[See the review controls on a phone](docs/assets/mobile-drawer.png)

### Evaluation

The [benchmark suite](eval/benchmarks/README.md) measures retrieval, token use, feedback and scale. On the public 72-skill fixture the first result matched all 45 in-domain prompts and the system abstained on five of five unrelated prompts. The closed-loop fixture delivered 20 of 20 linked solutions. Results depend on your notes and queries. See [the scorecard and artifact hash](eval/benchmarks/RESULTS.md).

## Documentation

| Guide | What it covers |
| --- | --- |
| [Architecture](docs/architecture.md) | Search ranking, links between notes, review visibility and the graph viewer |
| [Hosting](docs/self-hosting.md) | Docker profiles, HTTPS, environment variables, backup and recovery |
| [Team access](docs/organization-mode.md) | Separate identities, organization units and access rules |
| [Model routing](docs/agent-router-bundle.md) | Plan setup, agent-config imports, score calculations and the Node adapter |
| [Benchmarks](eval/benchmarks/RESULTS.md) | Results, artifact hashes and steps to reproduce the measurements |

---

## License

**Personal and internal business use are allowed. You cannot sell or monetize Neural Vault or a modified version.** See the [Neural Vault Share-Alike License 1.1 (No Monetization, No Claude)](LICENSE) (`LicenseRef-Neural-Vault-Share-Alike-1.1`).

- **Paid client work.** A business can use the Vault internally and charge for an independent result, such as a report or design. Delivering that result alone does not require publishing your changes.
- **Sharing and hosting.** You can keep edits private until you share a copy or let someone else use a hosted version, including a coworker on an internal server. Then publish the complete source for that exact version under the same license. Give users a public link that works without a login or fee. For an unchanged release, you can link to its exact public source. Keep the notices and license, and describe and date your changes.
- **Binaries and containers.** When distributing copies without the complete source inside, include the source in the same delivery. A companion archive works.
- **Private data.** Keep notes, credentials, account details and databases private. Use placeholders for any secrets needed to run the code.
- **No monetization.** You need separate permission to sell copies, charge for hosting, API access or features, include the Vault in a paid bundle, or earn ad revenue from access. Publishing the source, changing the name or making a donation does not grant that permission.
- **No Claude.** Section 2 excludes Anthropic and the parties and systems it defines. Independent users retain the choice of tools for their own permitted purposes. That choice gives Anthropic no rights to the work.

## Support

If Neural Vault helped you solve a problem, you can support its development with a donation.

[![Donate on Ko-fi](docs/assets/donate.svg)](https://ko-fi.com/pablogv)
