#!/usr/bin/env node
'use strict';

const fs = require('fs');

const { api: BRAIN_API, token: BRAIN_API_TOKEN, state: STATE_DIR } = require('./lib/vault-settings.js');
const SESSION_SOURCE = process.env.NEURAL_VAULT_SOURCE || process.env.CLAUDE_SESSION_SOURCE || 'claude-code';

async function main() {
    if (!BRAIN_API_TOKEN) {
        process.stdout.write(JSON.stringify({
            systemMessage: 'Neural Vault: Set NEURAL_VAULT_API_TOKEN to enable the session hook.',
        }));
        return;
    }
    try {
        const result = await fetch(`${BRAIN_API}/sessions/start`, {
            method: 'POST',
            headers: {
                'Content-Type': 'application/json',
                'Authorization': `Bearer ${BRAIN_API_TOKEN}`,
            },
            body: JSON.stringify({ source: SESSION_SOURCE }),
        });
        if (!result.ok) {
            process.stdout.write(JSON.stringify({
                systemMessage: `Neural Vault: session_start failed (HTTP ${result.status})`,
            }));
            return;
        }
        const data = await result.json();

        // Store session ID for other hooks
        fs.mkdirSync(STATE_DIR, { recursive: true });
        fs.writeFileSync(`${STATE_DIR}/current_session.json`, JSON.stringify({
            session_id: data.session_id,
            started_at: new Date().toISOString(),
        }));

        // Output context for Claude
        const output = {
            hookSpecificOutput: {
                hookEventName: 'SessionStart',
                additionalContext: formatContext(data),
            },
        };
        process.stdout.write(JSON.stringify(output));
    } catch (e) {
        // Fallback: minimal context so Claude still knows the vault exists
        process.stdout.write(JSON.stringify({
            systemMessage: `Neural Vault: offline (${e.message})`,
        }));
    }
}

function formatContext(data) {
    let ctx = '# Neural Vault Context\n\n';
    ctx += `**Session:** ${data.session_id}\n`;

    if (data.personality) {
        ctx += '\n**Personality loaded** — identity, preferences, business context active.\n';
    }

    if (data.working_memory) {
        const wm = data.working_memory;
        if (wm.hub_nodes && wm.hub_nodes.length > 0) {
            ctx += `\n**Hub nodes:** ${wm.hub_nodes.map(h => h.title).join(', ')}\n`;
        }
        if (wm.recent_topics && wm.recent_topics.length > 0) {
            ctx += `**Recent topics:** ${wm.recent_topics.join(', ')}\n`;
        }
        if (wm.flagged_issues && wm.flagged_issues.length > 0) {
            ctx += `\n**Issues to address:**\n${wm.flagged_issues.map(i => `- ${i}`).join('\n')}\n`;
        }
    }

    ctx += '\n' + (data.instruction || '');
    return ctx;
}

main();
