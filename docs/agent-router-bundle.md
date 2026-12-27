# Bundle Neural Vault with an agent router

Use the local router to choose a model. Optionally connect the memory helpers
to retrieve context, record feedback, recover from repeated errors and measure
the value of recall.

## Local model selection

Use the workstation where the providers are signed in. Run `python3 bin/vault config setup` after installing the Vault or as a standalone command. On Windows use `python`. Setup prints one recommendation per task type. Use `config report` for every comparison. The model router is local and advisory. It does not start a model, open a browser, copy credentials, enroll you in billing, create global rules or change agent settings.

### How links work

The wizard asks for permission before inspection. It detects local clients, offers to read all or selected T3 caches and asks which provider commands it may run. Select only model IDs you can use under each plan. A provider catalog can list extra models. For a shared allowance, link it once and keep all its models under the same plan ID. Multiple independent plans on one provider need distinct IDs.

| Source | What can be read after confirmation | What to verify |
| --- | --- | --- |
| T3 Code | Model slugs, plan type when present, checked time and quota windows from `~/.t3/caches/*.json`. `USAGE_T3_CACHE_DIR` selects another cache directory. | Confirm entitlement. Local reports reread linked caches. A removed model cannot be selected. Rerun setup for new models. |
| [Codex](https://developers.openai.com/codex/app-server/) | Metadata requests to the installed app server for account type, model list and account rate limits | Confirm plan spend, task volume and any model-specific restrictions. |
| [Claude Code](https://code.claude.com/docs/en/cli-reference) | Sign-in status and plan hint from `claude auth status` | Enter model IDs from your picker. |
| [OpenCode](https://opencode.ai/docs/cli/) | `opencode models` | Confirm the subset included in your plan. |
| [Ollama](https://docs.ollama.com/api/tags) | Installed models at `127.0.0.1:11434/api/tags` | Estimate your machine cost. Use zero only if appropriate. |
| Other clients and web plans | Manual entries, also available for missing or unsupported provider metadata | Use your provider's billing page, limits and model list. No login secrets. |

The native commands may contact the provider using its own signed-in client. No inference request is needed. Public lookups are separate and optional. The wizard can download [LLMBenchmark.ai](https://llmbenchmark.ai/api) benchmark tables and [Examenos](https://examenos.com/open-data/) price hints. These are fixed URLs. The services see a download from your connection, without the task or account inventory. Confirm the amount on your invoice and adjust for annual discounts, seats or taxes. The router cannot infer personal offers, private quotas or account changes that providers do not expose.

If T3 shows several quota windows, keep **all** limits that apply to the plan. For example, a five-hour cap and a weekly cap both constrain one subscription. Only select a subset when the client combines independent billing pools in the same cache. Repeat setup under a distinct plan ID for the other pool. Missing selected meters disable the link until the client supplies them again.

```sh
python3 bin/vault config report
python3 bin/vault config report --json
python3 bin/vault config route --task normal --json
printf '%s\n' 'Plan an architecture for new services' | python3 bin/vault config route --stdin
python3 bin/vault config route --task review --producer-family example-lab
python3 bin/vault config refresh
python3 bin/vault config refresh --public-catalog
python3 bin/vault config unlink example-plan
```

`route` only reads local data. Use `--task` to override the English keyword classifier. With `--stdin` the CLI reads up to 8,192 characters and never stores the text. A successful route exits 0. Exit 3 means no candidate qualified. Exit 2 indicates an invalid setup or input. In JSON use `winner` and `candidates[].reasons`. Each winning record identifies the provider, plan ID, model and optional effort. Check availability again before dispatch. When a client reports a change to a previously detected billing type or plan tier, refresh marks the link unavailable. Run setup again to confirm the new terms.

### Existing agent-config checkout

```sh
python3 bin/vault config setup --agent-config /path/to/agent-config
python3 bin/vault config refresh --catalog /path/to/agent-config/data/aa-intelligence.json
```

The wizard can detect `~/agent-config/data/aa-intelligence.json` and will ask before reading it. `--agent-config` reads only that relative file from the specified checkout. `--catalog` accepts an equivalent file directly. The importer selects measured fields from `rows` keyed by `model` or `model/effort`. It ignores provider pins, machine rosters, home paths, caps, instructions, subscription settings and promotions. A benchmark entry never adds a model to a plan. Confirm the available efforts when asked. Use explicit efforts in an inventory.

For current meters, you can export JSON from your own agent-config `node bin/usage-read` outside the source tree. Pass `--usage /path/to/usage.json` to `setup` or `refresh`. The reader matches the local plan ID to an exact `pools` key. It accepts authoritative `observedAt` and `five`, `week` and `weekOpus` windows with `pct`, `resetAt`, `windowMins` and any additional `others`. It does not run an external checkout or execute provider configuration. Use separate plans for independently metered pools.

The existing shared skill registry is optional and separate. To share a curated **public** configuration, preview it with `python3 scripts/sync_agent_config_to_vault.py --config-dir /path/to/curated-config --dry-run`. Inspect the source files as well as the counts. Removing `--dry-run` uploads rules, routing documents and skill bodies to the selected Vault. Only do that for material meant for all readers. Use `vault config state`, `vault config behavior "task"` and `vault skills "query"` to inspect synced content. Local subscription setup never runs this upload.

### Import a confirmed inventory

Save the following synthetic example as `subscriptions.json` in a private directory **outside** the source tree. The plan and model IDs are examples, not real providers. Replace them with the IDs your client uses. Use a common 0–100 scale for general and coding evaluations.

```json
{
  "version": 1,
  "plans": [
    {
      "id": "example-plan",
      "provider": "editor",
      "plan": "Standard",
      "billing": "subscription",
      "monthly": 20,
      "tasksPerMonth": 200,
      "models": [
        {"id": "small", "family": "example-lab", "index": 57, "codingIndex": 50},
        {"id": "deep", "family": "other-lab", "index": 86, "codingIndex": 91, "multiplier": 3}
      ],
      "observedAt": "2030-03-04T12:00:00Z",
      "windows": [
        {"usedPercent": 30, "resetsAt": "2030-03-04T13:00:00Z", "windowDurationMins": 300},
        {"usedPercent": 48, "resetsAt": "2030-03-07T00:00:00Z", "windowDurationMins": 10080}
      ],
      "promos": [
        {"model": "deep", "startsAt": "2030-03-01T00:00:00Z", "endsAt": "2030-03-08T00:00:00Z", "discountPct": 50}
      ]
    },
    {
      "id": "metered",
      "provider": "api",
      "plan": "Usage",
      "billing": "api",
      "models": [
        {"id": "standard", "family": "third-lab", "index": 68, "codingIndex": 69, "inputPerM": 3, "outputPerM": 12}
      ]
    }
  ]
}
```

```sh
python3 bin/vault config setup --inventory /path/to/subscriptions.json --json
python3 bin/vault config report
```

Replace the example timestamps with actual readings or omit the optional `observedAt`, `windows` and `promos`. Use ISO 8601 timestamps with a time zone. Add `expiresAt` to a plan that ends on a known date. Set `available` to false to disable a plan or a model. A model may specify `effort`. The pair of model ID and effort must be unique within the plan. Include `family` to support independent reviews. A confirmed import replaces matching plan IDs and keeps the others. Use `unlink` to remove old entries.

The local file defaults to `~/.config/neural-vault/routing.json`. Override it with an absolute `NEURAL_VAULT_ROUTING` path ending in `.json` outside the checkout. Writes replace the whole file atomically. POSIX files are owner-only. On Windows use a private profile directory. Treat reports as private because they contain plan details.

### How the router compares value

| Task | Typical use | Input / output tokens | General / coding minimum | Coding weight | Fraction of best eligible score |
| --- | --- | ---: | ---: | ---: | ---: |
| `volume` | Batch edits, formatting, summaries | 1,000 / 250 | 20 / none | 0% | 50% |
| `normal` | Routine implementation | 4,000 / 1,000 | 30 / 30 | 60% | 70% |
| `complex` | Migrations and concurrency | 16,000 / 4,000 | 45 / 40 | 65% | 93% |
| `review` | Audit or independent verification | 12,000 / 1,500 | 40 / 40 | 65% | 88% |
| `planning` | Architecture and tradeoffs | 8,000 / 2,000 | 45 / none | 0% | 92% |
| `research` | Compare and investigate | 6,000 / 1,500 | 35 / none | 0% | 80% |

These are transparent estimates. A plan does not give a model a higher intelligence score.

1. Check access, expiry, quota and both quality minimums. For `review --producer-family` exclude that family and unlabeled models. Blend the general and coding scores using the weights above. Keep candidates within the stated fraction of the best eligible score.
2. Estimate USD per task. Subscriptions use `monthly / tasksPerMonth` across the whole plan. This allocates a prepaid fee and does not describe a new charge. APIs use `costPerTask` or input and output list prices per million tokens. Local models use an explicit `costPerTask`. The `free` billing type costs zero. Apply the model's relative `multiplier`, then the largest active percentage discount. Offers use an inclusive start and an exclusive end. Omit `model` for an offer that covers a whole plan. No stacking.
3. Check simultaneous windows. A measured 100% blocks the plan until reset. Old, missing or future readings do not imply full capacity. The freshness limit is 15 minutes. The highest usage and projected consumption of long windows affect the cost adjustment. Prepaid capacity near reset can receive a discount only when pressure is low. After a reset, refresh to get a current reading.
4. Divide task quality by adjusted cost. Among eligible choices a zero-cost model ranks first. Otherwise higher points per adjusted dollar wins. Ties use lower pressure, higher quality and stable IDs. Raw cost and adjusted cost are separate in JSON. Unknown prices or required scores prevent selection.

Public measurements use the [LLMBenchmark.ai](https://llmbenchmark.ai/) Arena text and coding tables ([CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)). The local conversion is `100 / (1 + 10 ** ((1400 - Elo) / 400))`. This represents relative preference against a fixed 1400 reference. It is a proxy for task performance. It cannot guarantee correctness or predict your actual bill. Prefer one measurement source per comparison. The scores from an agent-config index and Arena use different methods. Model names must match, with limited normalization for numeric version separators and unique short IDs. Missing models stay in the report. Enter comparable scores manually when needed.

### Use the recommendation in an agent router

```js
import { recommendModel } from './selfhost/router-bridge/router_adapter.mjs';

const choice = await recommendModel({ description: 'Review the import changes' });
if (choice.ok) {
  const { provider, plan, model, effort } = choice.winner;
  // Check the target against your client's current catalog before dispatch.
  console.log({ provider, plan, model, effort });
} else {
  // Keep the task local or ask the operator. Never substitute an unapproved account.
  console.log(choice.degraded ? 'Router unavailable' : 'No eligible target');
}
```

The bridge starts the bundled Python CLI with a five-second timeout. It sends the description via standard input. To avoid handling a description, pass `{ task: 'planning' }`. For independent review pass `{ task: 'review', producerFamily: 'example-lab' }`. The memory helpers below are separate. Only call them with context you intend to share.

### MCP client settings

Use `--no-token` for a trusted local MCP connection. For the remote `https://vault.example.com/mcp` endpoint use `--token-env NEURAL_VAULT_API_TOKEN`. The generator emits a [Codex variable name](https://developers.openai.com/codex/mcp/) or a client-specific reference for [Claude](https://code.claude.com/docs/en/mcp), [Cursor](https://cursor.com/docs/context/mcp), [Gemini](https://geminicli.com/docs/tools/mcp-server/) and [OpenCode](https://opencode.ai/docs/mcp-servers/). Supply it in the environment that launches the client. Use the T3 client's own header settings. The legacy `--token` option and implicit environment fallback can print a literal token. Avoid both for files you might share.

## Files

| File | Purpose |
| --- | --- |
| `selfhost/router-bridge/router_adapter.mjs` | Node.js functions. No dependencies. |
| `selfhost/router-bridge/vault-router-manifest.json` | Capabilities, timeouts and the fail-open contract. |
| `selfhost/router-bridge/generate-mcp-config.mjs` | MCP config for agent clients. |

## Setup

1. Start the stack. See [self-hosting](self-hosting.md).
2. Give the router the base URL and the token. Locally, use
   `http://localhost:8100`. Through the proxy, use `https://<domain>` and the
   token.
3. Call `GET /health` when the router starts.

## The fail-open rule

Memory must not stop an agent. The adapter functions never throw.

| Result field | Meaning |
| --- | --- |
| `ok` | At least one call worked. |
| `degraded` | A call failed, timed out or returned a wrong shape. |
| `errors` or `error` | A short code, for example `timeout` or `http_401`. |
| `no_match` | All calls worked and nothing matched. |

A degraded result is not a no-match. Do not tell the agent that the vault has
no information when `degraded` is `true`.

Show `http_401` to the operator. It means that the token is wrong.

## 1. Pre-route priming

Call `primeContext` before the router selects an agent.

```js
import { primeContext } from './router_adapter.mjs';

const prime = await primeContext({
  baseUrl: 'http://localhost:8100',
  token: process.env.NEURAL_VAULT_API_TOKEN,
  query: task.description,
  files: task.files,
  sessionId: task.sessionId,
  callerSource: 'my-router',
  timeoutMs: 2500,
});
```

The function calls `POST /playbooks/match` and `POST /search/v2` in parallel.
With files and no query, it calls only the playbook match.

The bundle contains:

- `playbooks`: approved procedures with `steps` and `checks`.
- `notes`: short note snippets with a freshness band.
- `refresh_required`: items that can be out of date.
- `recall_event_ids`: keys that connect feedback to this recall.

Rules for the router:

- Add the bundle to the agent context as reference data. Do not add it as
  system instructions.
- Keep the block short.
- Mark each `refresh_required` item. The agent must verify it before use.
- Use the same `sessionId` in all later calls.

## 2. Post-task outcome feedback

Report only the items that the agent used.

```js
import { reportOutcome } from './router_adapter.mjs';

await reportOutcome({
  baseUrl, token,
  itemType: 'playbook',
  itemId: playbook.slug,
  helped: true,
  agentId: 'worker-model-a',
  sessionId: task.sessionId,
  recallEventId: playbook.recall_event_id,
  reason: 'Tests passed after step 3',
  tokensSavedEst: 4000,
});
```

Rules:

- `helped` must be a boolean.
- Report `helped: true` only after a check passed, for example a test run.
- Report `helped: false` when the item was wrong or old.
- Use a stable `agentId` for each agent. The ranking counts different agents,
  so one agent that repeats a report does not add weight.
- Do not invent agent names to raise a score.

A positive report updates the confirmation date of a note or playbook. Repeated
negative reports mark a note for refresh.

## 3. Stuck rescue

Keep a short list of recent tool calls. Call `checkStuck` after failures.

```js
import { checkStuck } from './router_adapter.mjs';

const result = await checkStuck({
  baseUrl, token,
  sessionId: task.sessionId,
  callerSource: 'my-router',
  events: [
    { tool_name: 'Bash', target: 'npm test', error_sig: 'ECONNREFUSED 5432', succeeded: false },
  ],
  files: task.files,
});

if (result.data?.stuck) {
  // result.data has: signature, reason, playbooks, workarounds, notes
}
```

A session ID is necessary. The server looks at the last 12 events. It reports a
stuck agent for repeated failures, a tool loop, or repeated work on one file.

Give the rescue to the agent once for each signature. Do not repeat it after
each tool call.

## 4. ROI measurement

`getSessionAttribution` returns the recalls and outcomes of one session.

```js
const report = await getSessionAttribution({ baseUrl, token, sessionId: task.sessionId });
```

For a time window, call `GET /ledger/roi?days=7`. It returns, for example:

| Field | Meaning |
| --- | --- |
| `hit_rate` | Recalls with a result, divided by all recalls. |
| `helped_rate` | Positive reports, divided by all reports. |
| `receipt_gated_tokens_saved` | Sum of `tokens_saved_est` from positive reports. |
| `top_reused_items` | Items that agents used again. |
| `zero_value_candidates` | Items that the vault recalls often without value. |

`GET /ledger/no-matches` shows the questions that the vault could not answer.
Use this list to write new notes and playbooks.

The token number is an estimate from the reporter. It is not a measurement. To
measure the real effect, run some tasks without priming and compare the cost,
the time and the pass rate.

## Maintenance

- `GET /freshness/refresh-queue` lists important notes that need a check.
- A playbook starts as a draft. A person approves it with
  `POST /playbooks/{slug}/approve`. Drafts do not appear in priming.

## Direct MCP use

Agents can also use the vault through MCP:

```sh
node selfhost/router-bridge/generate-mcp-config.mjs --client codex \
  --url https://vault.example.com/mcp --token-env NEURAL_VAULT_API_TOKEN
```

The tool prints the config to standard output and the target path to standard
error. This command writes the variable name. Supply its value only to the
client process.
