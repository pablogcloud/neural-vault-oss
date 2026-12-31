#!/usr/bin/env node
'use strict';

const fs = require('fs');
const path = require('path');

const vaultSettings = require('./lib/vault-settings.js');
const SESSION_SOURCE = process.env.NEURAL_VAULT_SOURCE || process.env.CLAUDE_SESSION_SOURCE || 'claude-code';

function resolveApiUrl(env = process.env) {
    return env.NEURAL_VAULT_URL || env.VAULT_API_URL || env.BRAIN_API_URL || 'http://localhost:8100';
}

function resolveApiToken(env = process.env) {
    return env.NEURAL_VAULT_API_TOKEN || env.VAULT_API_TOKEN || env.BRAIN_API_TOKEN || '';
}

function normalizeScopeName(dirPath) {
    if (!dirPath || typeof dirPath !== 'string') return null;
    const trimmed = dirPath.trim().replace(/[\\/]+$/, '');
    if (!trimmed || /^[A-Za-z]:$/.test(trimmed)) return null;
    const base = path.basename(trimmed.replace(/\\/g, '/'));
    if (!base || /^[A-Za-z]:$/.test(base)) return null;
    const normalized = base.toLowerCase().trim().replace(/[^a-z0-9._-]+/g, '-').replace(/^-+|-+$/g, '');
    return normalized || null;
}

function isNestedUnder(childPath, parentPath) {
    if (!childPath || !parentPath) return false;
    const normChild = childPath.trim().replace(/\\/g, '/').replace(/\/+$/, '');
    const normParent = parentPath.trim().replace(/\\/g, '/').replace(/\/+$/, '');
    if (!normChild || !normParent || /^[A-Za-z]:$/.test(normParent)) return false;
    const cmpChild = /^[A-Za-z]:/.test(normChild) ? normChild.toLowerCase() : normChild;
    const cmpParent = /^[A-Za-z]:/.test(normParent) ? normParent.toLowerCase() : normParent;
    if (cmpChild === cmpParent) return true;
    return cmpChild.startsWith(cmpParent + '/');
}

function findGitRoot(startDir) {
    if (!startDir || typeof startDir !== 'string') return null;
    const trimmed = startDir.trim();
    if (!trimmed || /^[A-Za-z]:[\\/]?$/.test(trimmed)) return null;
    try {
        if (!fs.existsSync(trimmed)) return null;
        let current = path.resolve(trimmed);
        while (true) {
            if (fs.existsSync(path.join(current, '.git'))) {
                return current;
            }
            const parent = path.dirname(current);
            if (!parent || parent === current) break;
            current = parent;
        }
    } catch {
        return null;
    }
    return null;
}

function inferScope(cwd, env = process.env) {
    const envProjectDir = env && typeof env.CLAUDE_PROJECT_DIR === 'string'
        ? env.CLAUDE_PROJECT_DIR.trim()
        : '';
    const raw = cwd === undefined ? (envProjectDir || process.cwd()) : cwd;
    if (!raw || typeof raw !== 'string') return null;
    const trimmed = raw.trim().replace(/[\\/]+$/, '');
    if (!trimmed || /^[A-Za-z]:$/.test(trimmed)) return null;

    const gitRoot = findGitRoot(trimmed);
    if (gitRoot) {
        return normalizeScopeName(gitRoot);
    }

    if (envProjectDir && isNestedUnder(trimmed, envProjectDir)) {
        return normalizeScopeName(envProjectDir);
    }

    return normalizeScopeName(trimmed);
}

async function main() {
    const apiUrl = resolveApiUrl() || vaultSettings.api;
    const apiToken = resolveApiToken() || vaultSettings.token || '';
    const stateDir = vaultSettings.state;

    if (!apiToken) {
        process.stdout.write(JSON.stringify({
            systemMessage: 'Neural Vault: Set NEURAL_VAULT_API_TOKEN to enable the session hook.',
        }));
        return;
    }
    try {
        const scope = inferScope();
        const body = { source: SESSION_SOURCE, ...(scope ? { scope } : {}) };
        const result = await fetch(`${apiUrl.replace(/\/+$/, '')}/sessions/start`, {
            method: 'POST',
            headers: {
                'Content-Type': 'application/json',
                'Authorization': `Bearer ${apiToken}`,
            },
            body: JSON.stringify(body),
        });
        if (!result.ok) {
            process.stdout.write(JSON.stringify({
                systemMessage: `Neural Vault: session_start failed (HTTP ${result.status})`,
            }));
            return;
        }
        const data = await result.json();

        // Store session ID for other hooks
        fs.mkdirSync(stateDir, { recursive: true });
        fs.writeFileSync(path.join(stateDir, 'current_session.json'), JSON.stringify({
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

    if (data.scoped_index && typeof data.scoped_index === 'object') {
        const si = data.scoped_index;
        const formatBucket = (label, items) => {
            if (!Array.isArray(items) || items.length === 0) return '';
            const lines = items.map(item => `- ${item.title || item.slug || item.id}`).join('\n');
            return `**${label}:**\n${lines}\n`;
        };
        const sections = [
            formatBucket('Principles', si.principles),
            formatBucket('Playbooks', si.playbooks),
            formatBucket('Gotchas', si.gotchas),
            formatBucket('Skills', si.skills),
        ].filter(Boolean);
        if (sections.length > 0) {
            const heading = si.scope ? `## Scoped Index (${si.scope})` : '## Scoped Index';
            ctx += `\n${heading}\n${sections.join('\n')}`;
        }
    }

    ctx += '\n' + (data.instruction || '');
    return ctx;
}

if (require.main === module) {
    main();
}

module.exports = { formatContext, inferScope, resolveApiToken, resolveApiUrl, main };
