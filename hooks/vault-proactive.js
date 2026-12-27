#!/usr/bin/env node
'use strict';

const fs = require('fs');
const path = require('path');
const crypto = require('crypto');
const { execFileSync } = require('child_process');

const DEBOUNCE_FILE = path.join(require('./lib/vault-settings.js').state, 'proactive_debounce.json');
const VAULT_SEARCH = path.join(__dirname, '..', 'bin', 'vault');
const DEBOUNCE_TTL = 60000;   // 60 seconds
const CLEANUP_TTL = 300000;   // 5 minutes

// Segments to skip when building search queries from file paths
const SKIP_SEGMENTS = new Set([
  'src', 'app', 'lib', 'Users', 'home', 'Projects', 'components', 'utils',
  'node_modules', 'dist', 'build', '.next', 'public', 'pages', 'styles'
]);

// Bash commands that should trigger vault search
const TRIGGER_COMMANDS = /^(ssh|docker|rsync|deploy|prisma|nginx|caddy|curl|scp|pm2|systemctl|certbot|ufw)\b/;

// Bash commands to skip (common/simple)
const SKIP_COMMANDS = /^(ls|cd|pwd|git\s|npm\s+(install|run|test|ci|start)|echo|cat|head|tail|sed|awk|grep|rg|find|mkdir|cp|mv|rm|touch|chmod|chown|wc|sort|uniq|diff|test|true|false|exit|export|source|which|type|node\s|python3?\s+-c|pip|brew|code|open)\b/;

function readStdin() {
  try {
    return fs.readFileSync(0, 'utf8');
  } catch {
    return '';
  }
}

function extractQueryFromPath(filePath) {
  if (!filePath) return null;
  const segments = filePath.split('/').filter(s => s && !s.startsWith('.'));
  const meaningful = segments.filter(s => !SKIP_SEGMENTS.has(s));
  // Take last 2-3 meaningful segments (excluding file extension from last)
  const last = meaningful.slice(-3);
  if (last.length === 0) return null;
  // Remove extension from last segment
  last[last.length - 1] = last[last.length - 1].replace(/\.[^.]+$/, '');
  return last.join(' ');
}

function extractQueryFromBash(command) {
  if (!command) return null;
  const trimmed = command.trim();
  // Skip simple commands
  if (SKIP_COMMANDS.test(trimmed)) return null;
  // Only trigger on specific commands
  if (!TRIGGER_COMMANDS.test(trimmed)) return null;
  // Extract domain keywords: command name + notable args
  const words = trimmed.split(/\s+/).filter(w =>
    w.length > 2 &&
    !w.startsWith('-') &&
    !w.startsWith('/') &&
    !w.includes('=') &&
    !/^\d+$/.test(w)
  );
  return words.slice(0, 4).join(' ') || null;
}

function hashQuery(query) {
  return crypto.createHash('md5').update(query).digest('hex').slice(0, 12);
}

function isDebounced(queryHash) {
  try {
    const data = JSON.parse(fs.readFileSync(DEBOUNCE_FILE, 'utf8'));
    const now = Date.now();
    const ts = data[queryHash];
    return ts && (now - ts) < DEBOUNCE_TTL;
  } catch {
    return false;
  }
}

function recordDebounce(queryHash) {
  let data = {};
  try {
    data = JSON.parse(fs.readFileSync(DEBOUNCE_FILE, 'utf8'));
  } catch { /* fresh */ }

  const now = Date.now();
  // Clean old entries
  for (const [k, v] of Object.entries(data)) {
    if (now - v > CLEANUP_TTL) delete data[k];
  }
  data[queryHash] = now;

  try {
    fs.writeFileSync(DEBOUNCE_FILE, JSON.stringify(data), 'utf8');
  } catch { /* non-fatal */ }
}

function searchVault(query) {
  try {
    const result = execFileSync(
      process.platform === 'win32' ? 'python' : 'python3',
      [VAULT_SEARCH, 'search', '--limit', '3', '--json', '--', query],
      { timeout: 3000, windowsHide: true, stdio: ['pipe', 'pipe', 'pipe'] }
    );
    const parsed = JSON.parse(result.toString().trim());
    return parsed.results || parsed;
  } catch {
    return [];
  }
}

function formatResults(results) {
  if (!results || !Array.isArray(results) || results.length === 0) return null;
  const lines = [`[vault] ${results.length} related notes:`];
  for (const r of results) {
    const noteId = r.note_id || path.basename(r.path || r.file || '', '.md');
    const title = r.title || noteId;
    const score = r.score != null ? `(${Math.round(r.score * 100)}%)` : '';
    lines.push(`  ${title} ${score} -> read_note("${noteId}")`);
  }
  return lines.join('\n');
}

// Main
function main() {
  const raw = readStdin();
  if (!raw) return;

  let input;
  try {
    input = JSON.parse(raw);
  } catch {
    return;
  }

  const toolName = input.tool_name;
  const toolInput = input.tool_input || {};
  let query = null;

  if (toolName === 'Edit' || toolName === 'Write') {
    query = extractQueryFromPath(toolInput.file_path);
  } else if (toolName === 'Bash') {
    query = extractQueryFromBash(toolInput.command);
  } else {
    return;
  }

  if (!query) return;

  const qHash = hashQuery(query);
  if (isDebounced(qHash)) return;

  const results = searchVault(query);
  recordDebounce(qHash);

  const output = formatResults(results);
  if (output) {
    process.stdout.write(output + '\n');
  }
}

main();
