#!/usr/bin/env node
'use strict';

const fs = require('fs');
const path = require('path');

const WM_FILE = path.join(require('./lib/vault-settings.js').state, 'working_memory.json');
const STATE_DIR = path.dirname(WM_FILE);
const MAX_KEYWORDS = 30;

// Path segments to skip when extracting keywords from file paths
const SKIP_SEGMENTS = new Set([
  'src', 'app', 'lib', 'users', 'home', 'projects', 'node_modules',
  'dist', 'build', 'out', 'tmp', 'var', 'etc', 'usr', 'bin', 'opt',
  'homebrew', 'volumes', 'private', 'home', 'components', 'pages',
  'public', 'assets', 'utils', 'hooks', 'types', 'styles', 'config',
]);

// Domain patterns to detect in bash commands
const DOMAIN_PATTERNS = (process.env.NEURAL_VAULT_TOPICS || 'neural-vault')
  .split(',').map((s) => s.trim().toLowerCase()).filter(Boolean);

function loadWM() {
  try {
    if (fs.existsSync(WM_FILE)) {
      return JSON.parse(fs.readFileSync(WM_FILE, 'utf8'));
    }
  } catch { /* corrupt file */ }
  return { keywords: [], keyword_counts: {}, active_notes: [], last_updated: null, topic_shift_count: 0 };
}

function saveWM(wm) {
  fs.mkdirSync(STATE_DIR, { recursive: true });
  wm.last_updated = new Date().toISOString();
  fs.writeFileSync(WM_FILE, JSON.stringify(wm, null, 2));
}

function extractFromFilePath(filePath) {
  if (!filePath) return [];
  const segments = filePath.split(/[\/\\]/).filter(Boolean);
  const keywords = [];
  for (const seg of segments) {
    // Strip extension
    const clean = seg.replace(/\.[^.]+$/, '').toLowerCase();
    if (clean.length < 3) continue;
    if (SKIP_SEGMENTS.has(clean)) continue;
    keywords.push(clean);
  }
  return keywords;
}

function extractFromBashCommand(command) {
  if (!command) return [];
  const keywords = [];
  // Detect Projects/X pattern
  const projMatch = command.match(/Projects\/([a-zA-Z0-9_-]+)/g);
  if (projMatch) {
    for (const m of projMatch) {
      const name = m.split('/')[1].toLowerCase();
      if (name && name.length >= 3) keywords.push(name);
    }
  }
  // Detect domain patterns
  const cmdLower = command.toLowerCase();
  for (const pattern of DOMAIN_PATTERNS) {
    if (cmdLower.includes(pattern)) {
      keywords.push(pattern);
    }
  }
  return keywords;
}

function extractFromQuery(query) {
  if (!query) return [];
  // Split on whitespace and common separators
  const parts = query.split(/[\s\/\\_\-.,;:!?'"()\[\]{}|]+/);
  return parts
    .map(p => p.toLowerCase())
    .filter(p => p.length > 3);
}

function addKeywords(wm, newKeywords) {
  for (const kw of newKeywords) {
    if (!kw) continue;
    const idx = wm.keywords.indexOf(kw);
    if (idx >= 0) {
      // Boost count for repeated keyword, move to end (most recent)
      wm.keywords.splice(idx, 1);
      wm.keywords.push(kw);
      wm.keyword_counts[kw] = (wm.keyword_counts[kw] || 0) + 1;
    } else {
      wm.keywords.push(kw);
      wm.keyword_counts[kw] = 1;
    }
  }

  // Rolling window: drop oldest when exceeding max
  while (wm.keywords.length > MAX_KEYWORDS) {
    const dropped = wm.keywords.shift();
    delete wm.keyword_counts[dropped];
  }
}

function readStdin() {
  return new Promise((resolve) => {
    let data = '';
    process.stdin.setEncoding('utf8');
    process.stdin.on('data', (chunk) => { data += chunk; });
    process.stdin.on('end', () => resolve(data));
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
    return;
  }

  const toolInput = input.tool_input || {};
  const keywords = [];

  // Extract from file_path (Edit, Write, Read)
  if (toolInput.file_path) {
    keywords.push(...extractFromFilePath(toolInput.file_path));
  }

  // Extract from bash command
  if (toolInput.command) {
    keywords.push(...extractFromBashCommand(toolInput.command));
    // Also extract file paths from bash commands
    const pathMatches = toolInput.command.match(/\/[^\s'"]+/g);
    if (pathMatches) {
      for (const p of pathMatches) {
        keywords.push(...extractFromFilePath(p));
      }
    }
  }

  // Extract from search queries (Grep pattern/query, Glob pattern)
  if (toolInput.query) {
    keywords.push(...extractFromQuery(toolInput.query));
  }
  if (toolInput.pattern) {
    keywords.push(...extractFromQuery(toolInput.pattern));
  }

  // Extract from path (Grep/Glob path parameter)
  if (toolInput.path) {
    keywords.push(...extractFromFilePath(toolInput.path));
  }

  if (keywords.length === 0) return;

  const wm = loadWM();
  addKeywords(wm, keywords);
  saveWM(wm);
}

main().catch(() => {});
