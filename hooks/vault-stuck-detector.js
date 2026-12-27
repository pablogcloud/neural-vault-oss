#!/usr/bin/env node
'use strict';

const fs = require('fs');
const os = require('os');
const path = require('path');
const { createHash } = require('crypto');
const { setTimeout: delay } = require('timers/promises');

const WINDOW = 12;
const digest = value => createHash('sha256').update(value).digest('hex').slice(0, 24);

// Keep the same thresholds as brain/api/stuck.py. Do this before any HTTP.
function isStuck(events) {
  const failures = events.filter(e => e.succeeded === false);
  const errors = failures.map(e => e.error_sig).filter(Boolean);
  if (failures.length >= 3 || new Set(errors).size < errors.length) return true;
  const last = events[events.length - 1];
  if (events.length >= 4 && events.slice(-4).every(
    e => e.tool_name === last.tool_name && e.target === last.target
  )) return true;
  for (const target of new Set(events.map(e => e.target).filter(Boolean))) {
    const tools = events.filter(e => e.target === target).map(e => e.tool_name);
    if (tools.length >= 4 && (failures.length || new Set(tools).size * 2 <= tools.length)) return true;
  }
  return false;
}

function eventFrom(input) {
  const args = input.tool_input || {};
  const output = input.tool_response ?? input.tool_output ?? {};
  const code = output.exit_code ?? output.exitCode ?? input.exit_code;
  const error = input.error_sig || output.error_sig || input.error || output.error;
  const textFailure = typeof output === 'string' && /^\s*(?:error:|fatal:|exit code [1-9])/i.test(output);
  const failed = input.hook_event_name === 'PostToolUseFailure' || input.is_error ||
    input.succeeded === false || output.succeeded === false || output.success === false ||
    output.is_error || output.isError || (code != null && Number(code) !== 0) ||
    (input.succeeded !== true && output.success !== true && output.succeeded !== true && (error || textFailure));
  const message = [error, output.stderr, output.message, output].find(v => typeof v === 'string' && v.trim());
  // Never persist shell arguments, stdout, or the entire response.
  const command = typeof args.command === 'string' ? args.command.trim() : '';
  const executable = command.match(/^[\w.-]+(?=\s|$)/)?.[0] || 'shell';
  const target = input.target || args.file_path || args.path || args.target ||
    (command ? 'command-' + executable + '-' + digest(command) : '');
  const sig = failed && message ? message.trim().split(/[\r\n]/, 1)[0]
    .replace(/https?:\/\/[^/\s:@]+:[^/\s@]+@/gi, 'https://[redacted]@')
    .replace(/(?:^|[^a-z0-9])([a-z0-9_]*(?:bearer|password|passwd|pwd|secret|token|api[_-]?key))\s*[:=\s]+\S+/gi, (m, k) => m.slice(0, m.indexOf(k)) + k + '=[redacted]')
    .replace(/\b(?:ghp|gho|ghu|ghs|ghr|xoxb|xoxp|sk|cvk|AIza)[-_A-Za-z0-9]{8,}\b/g, '[redacted]')
    .replace(/\beyJ[A-Za-z0-9_-]{8,}\.[A-Za-z0-9_-]{8,}\.[A-Za-z0-9_-]{8,}\b/g, '[redacted]')
    .slice(0, 512) : '';
  return {
    tool_name: input.tool_name.slice(0, 256),
    target: String(target).slice(0, 1024),
    error_sig: sig || null,
    succeeded: !failed,
  };
}

async function appendEvent(session, event) {
  const dir = process.env.NEURAL_VAULT_STUCK_STATE_DIR ||
    path.join(os.homedir(), '.cache', 'neural-vault');
  fs.mkdirSync(dir, { recursive: true, mode: 0o700 });
  const key = /^[a-zA-Z0-9_-]{1,128}$/.test(session) ? session : digest(session);
  const file = path.join(dir, 'stuck-window-' + key + '.json');
  // Parallel tools can finish together. Hold the lock only for local state.
  const lock = file + '.lock';
  for (let i = 0; ; i++) {
    try {
      fs.mkdirSync(lock);
      break;
    } catch (err) {
      if (err.code !== 'EEXIST' || i >= 10) throw err;
      const held = fs.statSync(lock, { throwIfNoEntry: false });
      if (held && Date.now() - held.mtimeMs > 10000) fs.rmdirSync(lock);
      await delay(10);
    }
  }
  try {
    let events = [];
    try {
      const previous = JSON.parse(fs.readFileSync(file, 'utf8'));
      if (Array.isArray(previous)) events = previous.filter(e => typeof e?.tool_name === 'string').slice(1 - WINDOW);
    } catch { /* Missing or corrupt window. */ }
    events.push(event);
    fs.writeFileSync(file, JSON.stringify(events), { mode: 0o600 });
    return events;
  } finally {
    fs.rmdirSync(lock);
  }
}

const DEFAULT_VAULT_URL = process.env.NEURAL_VAULT_URL || 'http://localhost:8100';
const DEFAULT_TIMEOUT_MS = 5000;

function stuckTimeoutMs() {
  const raw = (process.env.NEURAL_VAULT_STUCK_TIMEOUT_MS || '').trim();
  if (!/^\d+$/.test(raw)) return DEFAULT_TIMEOUT_MS;
  const override = Number(raw);
  if (!Number.isSafeInteger(override) || override <= 0) return DEFAULT_TIMEOUT_MS;
  return Math.min(15000, Math.max(100, override));
}

function isTrustedSecretsTarget(apiUrl) {
  if (process.env.NEURAL_VAULT_SECRETS_FILE) return true;
  try {
    const parsed = new URL(apiUrl);
    return parsed.origin === DEFAULT_VAULT_URL ||
      parsed.hostname === '127.0.0.1' ||
      parsed.hostname === 'localhost';
  } catch {
    return false;
  }
}

function readClassifyEnvToken(apiUrl) {
  const envToken = process.env.NEURAL_VAULT_API_TOKEN || process.env.VAULT_API_TOKEN || process.env.BRAIN_API_TOKEN;
  if (envToken) return envToken;
  if (!isTrustedSecretsTarget(apiUrl)) return '';
  const file = process.env.NEURAL_VAULT_SECRETS_FILE ||
    process.env.NEURAL_VAULT_CONFIG || path.join(os.homedir(), '.config', 'neural-vault', 'config.env');
  try {
    const text = fs.readFileSync(file, 'utf8');
    for (const line of text.split(/\r?\n/)) {
      const trimmed = line.trim();
      if (!trimmed || trimmed.startsWith('#')) continue;
      const eq = trimmed.indexOf('=');
      if (eq === -1) continue;
      if (!['NEURAL_VAULT_API_TOKEN', 'VAULT_API_TOKEN'].includes(trimmed.slice(0, eq).trim())) continue;
      let value = trimmed.slice(eq + 1).trim();
      if (value.length >= 2 &&
        ((value.startsWith('"') && value.endsWith('"')) ||
         (value.startsWith("'") && value.endsWith("'")))) {
        value = value.slice(1, -1);
      } else {
        value = value.replace(/\s+#.*$/, '').trim();
      }
      return value;
    }
  } catch { /* Missing or unreadable secrets file. */ }
  return '';
}

async function main() {
  const claudeFlag = process.argv.includes('--claude');
  const raw = fs.readFileSync(0, 'utf8');
  const input = JSON.parse(raw);
  const session = input.session_id;
  if (!session || typeof session !== 'string' || !input.tool_name) return;
  const events = await appendEvent(session, eventFrom(input));
  if (!isStuck(events)) return;

  const api = process.env.VAULT_API_URL || process.env.BRAIN_API_URL ||
    ((claudeFlag || process.env.NEURAL_VAULT_ENABLE_DEFAULT_URL === '1')
      ? DEFAULT_VAULT_URL : '');
  if (!api) return;
  const headers = { 'Content-Type': 'application/json' };
  const token = readClassifyEnvToken(api);
  if (token) headers.Authorization = 'Bearer ' + token;
  const response = await fetch(api.replace(/\/+$/, '') + '/stuck/check', {
    method: 'POST', headers, signal: AbortSignal.timeout(stuckTimeoutMs()), redirect: 'error',
    body: JSON.stringify({
      session_id: session, caller_source: input.caller_source || process.env.CLAUDE_SESSION_SOURCE || 'claude-code',
      events, files: [...new Set(events.map(e => e.target).filter(t => t && !t.startsWith('command-')))],
    }),
  });
  if (!response.ok) return;
  const result = await response.json();
  if (result.stuck !== true || result.no_match !== false) return;
  const book = result.playbooks?.[0];
  const tool = result.workarounds?.[0];
  const note = result.notes?.[0];
  const skill = result.skills?.[0] || result.rescue?.skills?.[0];
  const skillId = skill?.note_id || skill?.id;
  const skillHint = skill ? [skillId ? `read_note("${skillId}")` : '', skill.title].filter(Boolean).join(' - ') : '';
  const hint = book ? [book.title, book.slug, book.refresh_required ? 'refresh first' : book.steps?.[0]].filter(Boolean).join(' - ')
    : (typeof tool === 'string' ? tool : tool?.workarounds?.[0] || tool?.name) || note?.title || skillHint;
  if (typeof hint === 'string' && hint.trim()) {
    const clean = 'Vault rescue: ' + hint.replace(/[\x00-\x1f\x7f]+/g, ' ').slice(0, 240);
    if (claudeFlag || (process.env.NEURAL_VAULT_HOOK_FORMAT || '').toLowerCase() === 'claude') {
      const eventName = input.hook_event_name === 'PostToolUseFailure' ? 'PostToolUseFailure' : 'PostToolUse';
      process.stdout.write(JSON.stringify({
        hookSpecificOutput: { hookEventName: eventName, additionalContext: clean },
      }) + '\n');
    } else {
      process.stdout.write(clean + '\n');
    }
  }
}

main().catch(() => {});
