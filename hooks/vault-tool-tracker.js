#!/usr/bin/env node
'use strict';

const fs = require('fs');
const path = require('path');

const SESSIONS_DIR = path.join(require('./lib/vault-settings.js').state, 'sessions');

function today() {
  const d = new Date();
  return d.toISOString().slice(0, 10);
}

// Recognize a vault tool call across BOTH current namespaces and the legacy
// ones. The old check keyed on the literal 'neural-vault' substring, which does
// not appear in the current primary namespace mcp__claude_ai_Neural_Vault__*
// (that carries 'Neural_Vault'), so live vault calls were silently skipped.
// Lower-casing and unifying separators makes one substring test cover them all.
function isVaultTool(name) {
  const n = (name || '').toLowerCase().replace(/_/g, '-');
  return (
    n.includes('neural-vault') ||   // mcp__claude_ai_Neural_Vault__*, mcp__neural-vault__*
    n.includes('vault-search') ||   // legacy vault-search__*
    n.includes('path-manager')      // legacy neural-vault-paths / path_manager
  );
}

function readStdin() {
  return new Promise((resolve) => {
    let data = '';
    process.stdin.setEncoding('utf8');
    process.stdin.on('data', (chunk) => { data += chunk; });
    process.stdin.on('end', () => resolve(data));
    // Timeout fallback — don't hang if no stdin
    setTimeout(() => resolve(data), 2000);
  });
}

async function main() {
  const raw = await readStdin();
  if (!raw.trim()) return;

  let input;
  try {
    input = JSON.parse(raw);
  } catch {
    return; // Not valid JSON, skip
  }

  const toolName = input.tool_name || '';
  if (!isVaultTool(toolName)) {
    return; // Not a vault-related tool call
  }

  // Ensure sessions directory exists
  fs.mkdirSync(SESSIONS_DIR, { recursive: true });

  const toolInput = input.tool_input || {};
  const toolOutput = typeof input.tool_output === 'string' ? input.tool_output : JSON.stringify(input.tool_output || '');

  const event = {
    timestamp: new Date().toISOString(),
    event: 'tool_use',
    tool: toolName,
    input_summary: {
      query: toolInput.query || null,
      path_name: toolInput.path_name || toolInput.name || null,
      note_ids: toolInput.note_ids || null,
    },
    output_length: toolOutput.length,
  };

  const logFile = path.join(SESSIONS_DIR, `${today()}.jsonl`);
  fs.appendFileSync(logFile, JSON.stringify(event) + '\n');
}

main().catch(() => {});
