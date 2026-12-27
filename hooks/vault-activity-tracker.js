#!/usr/bin/env node
'use strict';

const fs = require('fs');
const path = require('path');
const { fireAndForgetPost } = require('./lib/fire-and-forget.js');

const { api: BRAIN_API, token: BRAIN_API_TOKEN, state: STATE_DIR } = require('./lib/vault-settings.js');
const SESSION_FILE = path.join(STATE_DIR, 'current_session.json');
const DEDUP_FILE = path.join(STATE_DIR, 'activity_dedup.json');

const DEDUP_WINDOW_MS = 5 * 60 * 1000; // 5 minutes
const MAX_DEDUP_ITEMS = 10;
const API_TIMEOUT_SEC = 3;

// Fixed allowlisted activity form (continuation privacy firewall).
// Server also enforces these; debug mode must not widen them.
const ACTIVITY_TYPE = 'activity';
const ACTIVITY_CONTENT = 'activity_event';
const ACTIVITY_EVENTS = new Set(['read', 'edit', 'write', 'bash', 'command', 'tool_use', 'unknown']);

// Bash commands that are too trivial to capture
const TRIVIAL_CMDS = /^\s*(ls|cd|cat|echo|grep|pwd|head|tail|which|whoami|date|clear|true|false)\b/;

// Paths to skip for Read captures (local filter only — paths are never sent)
const SKIP_READ_PATTERNS = [
  /node_modules/,
  /\.git\//,
  /\/tmp\//,
  /\/private\/tmp\//,
  /package-lock\.json/,
  /yarn\.lock/,
  /\.next\//,
  /\.cache\//,
  /dist\//,
  /build\//,
];

function readStdin() {
  return new Promise((resolve) => {
    let data = '';
    process.stdin.setEncoding('utf8');
    process.stdin.on('data', (chunk) => { data += chunk; });
    process.stdin.on('end', () => resolve(data));
    setTimeout(() => resolve(data), 2000);
  });
}

function getSessionId() {
  try {
    if (!fs.existsSync(SESSION_FILE)) return null;
    const state = JSON.parse(fs.readFileSync(SESSION_FILE, 'utf8'));
    return state.session_id || null;
  } catch {
    return null;
  }
}

function loadDedup() {
  try {
    if (!fs.existsSync(DEDUP_FILE)) return [];
    return JSON.parse(fs.readFileSync(DEDUP_FILE, 'utf8'));
  } catch {
    return [];
  }
}

function saveDedup(items) {
  try {
    fs.mkdirSync(STATE_DIR, { recursive: true });
    fs.writeFileSync(DEDUP_FILE, JSON.stringify(items));
  } catch { /* silent */ }
}

function isDuplicate(key) {
  const now = Date.now();
  const items = loadDedup().filter(i => now - i.ts < DEDUP_WINDOW_MS);

  if (items.some(i => i.key === key)) return true;

  items.push({ key, ts: now });
  // Keep only the last MAX_DEDUP_ITEMS
  while (items.length > MAX_DEDUP_ITEMS) items.shift();
  saveDedup(items);
  return false;
}

function hashKey(s) {
  // Short non-cryptographic fingerprint for local dedup only — never sent.
  let h = 0;
  const str = String(s || '');
  for (let i = 0; i < str.length; i++) {
    h = ((h << 5) - h + str.charCodeAt(i)) | 0;
  }
  return (h >>> 0).toString(16);
}

function extractArtifact(toolName, toolInput) {
  // Decide whether to record an activity pulse. Paths/commands are used only
  // for local skip/dedup decisions and are NEVER included in the payload.
  switch (toolName) {
    case 'Edit':
    case 'Write': {
      const fp = toolInput.file_path;
      if (!fp) return null;
      const event = toolName === 'Edit' ? 'edit' : 'write';
      return {
        type: ACTIVITY_TYPE,
        content: ACTIVITY_CONTENT,
        metadata: { event },
        dedupKey: `${event}:${hashKey(fp)}`,
      };
    }

    case 'Bash': {
      const cmd = toolInput.command;
      if (!cmd) return null;
      if (TRIVIAL_CMDS.test(cmd)) return null;
      return {
        type: ACTIVITY_TYPE,
        content: ACTIVITY_CONTENT,
        metadata: { event: 'bash' },
        dedupKey: `bash:${hashKey(cmd.slice(0, 100))}`,
      };
    }

    case 'Read': {
      const fp = toolInput.file_path;
      if (!fp) return null;
      if (SKIP_READ_PATTERNS.some(p => p.test(fp))) return null;
      return {
        type: ACTIVITY_TYPE,
        content: ACTIVITY_CONTENT,
        metadata: { event: 'read' },
        dedupKey: `read:${hashKey(fp)}`,
      };
    }

    default:
      return null;
  }
}

function buildActivityPayload(artifact) {
  const event = (artifact.metadata && artifact.metadata.event) || 'unknown';
  const safeEvent = ACTIVITY_EVENTS.has(event) ? event : 'unknown';
  // Fixed allowlisted form only — no source_url, paths, commands, or extras.
  return {
    type: ACTIVITY_TYPE,
    content: ACTIVITY_CONTENT,
    metadata: { event: safeEvent },
  };
}

// Both of these must be non-blocking: they run inside a PostToolUse hook that
// Claude Code waits on, so they use a detached curl (see lib/fire-and-forget.js)
// and return synchronously — the hook exits in <50ms regardless of server state.
function sendArtifact(sessionId, artifact) {
  fireAndForgetPost(
    `${BRAIN_API}/sessions/${sessionId}/artifact`,
    buildActivityPayload(artifact),
    { timeoutSec: API_TIMEOUT_SEC, token: BRAIN_API_TOKEN }
  );
}

// Provider-neutral identity slug (CALLER_SOURCE / toolbox-key style).
const SAFE_TOOLBOX_ID_RE = /^[A-Za-z0-9][A-Za-z0-9._-]{0,63}$/;

// Build a NEW minimal toolbox payload from allowlisted scalars only.
// Never clone/strip the original tool_input — nested sentinels must not serialize.
function buildToolboxPayload(toolName, toolInput) {
  const name = String(toolName || '');
  const payload = { tool_name: name };

  if (name.toLowerCase() === 'skill') {
    const src = (toolInput && typeof toolInput === 'object' && !Array.isArray(toolInput))
      ? toolInput
      : {};
    // Prefer skill, then name — NEVER command (commands can carry prompts/paths).
    let field = null;
    let id = null;
    if (typeof src.skill === 'string' && SAFE_TOOLBOX_ID_RE.test(src.skill)) {
      field = 'skill';
      id = src.skill;
    } else if (typeof src.name === 'string' && SAFE_TOOLBOX_ID_RE.test(src.name)) {
      field = 'name';
      id = src.name;
    }
    if (field && id) {
      payload.tool_input = { [field]: id };
    }
    return payload;
  }

  // MCP (mcp__*) and every other tool: tool_name alone is enough for matching.
  return payload;
}

// Toolbox usage counter. The server matches the tool name to a catalog entry
// (skill:*, mcp_server:*, connector:*) via the current-namespace matcher and
// bumps use_count; unknown tool calls are a no-op server-side. This is what makes
// toolbox_status report real usage instead of uses:0 everywhere.
function recordToolboxUse(toolName, toolInput) {
  fireAndForgetPost(
    `${BRAIN_API}/toolbox/record-use-by-tool`,
    buildToolboxPayload(toolName, toolInput),
    { timeoutSec: API_TIMEOUT_SEC, token: BRAIN_API_TOKEN }
  );
}

async function main() {
  const raw = await readStdin();
  if (!raw.trim()) return;

  let input;
  try {
    input = JSON.parse(raw);
  } catch {
    return;
  }

  const toolName = input.tool_name;
  if (!toolName) return;

  // Count toolbox usage for EVERY tool call, independent of session/artifact
  // capture below (skills and MCP tools rarely produce a captured artifact but
  // are exactly what we want counted). Detached; returns immediately.
  // Privacy: buildToolboxPayload runs BEFORE any network request.
  recordToolboxUse(toolName, input.tool_input || {});

  const sessionId = getSessionId();
  if (!sessionId) return;

  const artifact = extractArtifact(toolName, input.tool_input || {});
  if (!artifact) return;

  if (isDuplicate(artifact.dedupKey)) return;

  // Detached; returns immediately.
  sendArtifact(sessionId, artifact);
}

// Only run when executed directly (PostToolUse hook). When required/imported
// (unit tests), export pure builders without firing stdin/network side effects.
if (require.main === module) {
  main().catch(() => {});
}

module.exports = {
  buildToolboxPayload,
  buildActivityPayload,
  SAFE_TOOLBOX_ID_RE,
};
