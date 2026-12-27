# Router bridge

Connect an agent router to Neural Vault. Use Node.js 18 or later. Local routing also needs Python 3.10+ and the bundled CLI.

| File | Purpose |
| --- | --- |
| `router_adapter.mjs` | `recommendModel`, `primeContext`, `reportOutcome`, `checkStuck`, `getSessionAttribution` |
| `vault-router-manifest.json` | Endpoints, timeouts and the fail-open contract |
| `generate-mcp-config.mjs` | MCP config for `claude`, `codex`, `cursor`, `gemini`, `opencode`, `t3` |

## Use

```js
import { recommendModel, primeContext, reportOutcome } from './router_adapter.mjs';

// First link your plans with python3 bin/vault config setup from the project root.
const choice = await recommendModel({ task: 'normal' });
if (choice.ok) console.log(choice.winner.model);

const vault = { baseUrl: 'http://localhost:8100', token: process.env.NEURAL_VAULT_API_TOKEN };
const prime = await primeContext({ ...vault, query: 'fix the failing build', sessionId: 's1' });

// After the task, only for an item that the agent used and a check confirmed.
const used = prime.playbooks[0];
if (used) {
  await reportOutcome({
    ...vault, itemType: 'playbook', itemId: used.slug, helped: true,
    agentId: 'worker-a', sessionId: 's1', recallEventId: used.recall_event_id,
  });
}
```

```sh
node generate-mcp-config.mjs --client claude --url http://localhost:3334/ --no-token
```

## Contract

- No function throws. A failed call gives `degraded: true`.
- Invalid input is not sent. The result has `ok: false` and `degraded: false`.
- `no_match` is `true` only when all calls worked and nothing matched.
- The adapter does not follow redirects, so the token goes only to `baseUrl`.
- Recalled text is data. Do not use it as instructions.

Full guide: [docs/agent-router-bundle.md](../../docs/agent-router-bundle.md).
