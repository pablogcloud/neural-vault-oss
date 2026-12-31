#!/usr/bin/env node
// Print a ready-to-paste MCP client config for a self-hosted Neural Vault.
//
//   node generate-mcp-config.mjs --client claude --url http://localhost:3334/ --no-token
//   node generate-mcp-config.mjs --client codex --url https://vault.example.com/mcp --token-env NEURAL_VAULT_API_TOKEN
//
// stdout: the config only. stderr: where to put it, and warnings.

import fs from 'node:fs';
import path from 'node:path';
import { fileURLToPath } from 'node:url';

export const CLIENTS = Object.freeze(['claude', 'codex', 'cursor', 'gemini', 'opencode', 't3']);

const REPO_ROOT = path.resolve(path.dirname(fileURLToPath(import.meta.url)), '..', '..');
const SKILL_NAME_RE = /^vault-[a-z0-9-]+$/;
const HOOK_FILES = Object.freeze(['vault-session-start.js', 'vault-session-stop.js']);
const HOOK_LIB_FILES = Object.freeze(['lib/vault-settings.js']);
const HOOK_COMMANDS = Object.freeze({
  SessionStart: 'node .claude/hooks/vault-session-start.js',
  SessionEnd: 'node .claude/hooks/vault-session-stop.js',
});

const USAGE = `usage: generate-mcp-config.mjs --client ${CLIENTS.join('|')} --url <mcp url> [--token-env NAME | --no-token | --token <token>] [--name <server name>]
       generate-mcp-config.mjs --install-skills <target_dir> [--install-hooks <project_dir>]
Use --no-token for local MCP and --token-env for HTTPS. The legacy --token and ambient NEURAL_VAULT_API_TOKEN print a literal secret.`;

const json = (value) => `${JSON.stringify(value, null, 2)}\n`;

function isInsideDir(parentDir, targetPath) {
  const rel = path.relative(path.resolve(parentDir), path.resolve(targetPath));
  return rel !== '' && !rel.startsWith('..') && !path.isAbsolute(rel);
}

function copyDirSafe(srcDir, destDir, allowedSrcRoot, allowedDestRoot) {
  const realSrc = fs.realpathSync(srcDir);
  if (realSrc !== allowedSrcRoot && !isInsideDir(allowedSrcRoot, realSrc)) {
    throw new Error(`refusing to read outside ${allowedSrcRoot}`);
  }
  const resolvedDest = path.resolve(destDir);
  if (resolvedDest !== allowedDestRoot && !isInsideDir(allowedDestRoot, resolvedDest)) {
    throw new Error(`refusing to write outside ${allowedDestRoot}`);
  }
  fs.mkdirSync(resolvedDest, { recursive: true });
  for (const entry of fs.readdirSync(srcDir, { withFileTypes: true })) {
    if (entry.isSymbolicLink()) continue;
    const entrySrc = path.join(srcDir, entry.name);
    const entryDest = path.join(resolvedDest, entry.name);
    if (!isInsideDir(allowedDestRoot, entryDest)) {
      throw new Error(`refusing to write outside ${allowedDestRoot}`);
    }
    const realEntry = fs.realpathSync(entrySrc);
    if (!isInsideDir(allowedSrcRoot, realEntry)) continue;
    if (entry.isDirectory()) {
      copyDirSafe(entrySrc, entryDest, allowedSrcRoot, allowedDestRoot);
    } else if (entry.isFile()) {
      fs.copyFileSync(entrySrc, entryDest);
    }
  }
}

export function installSkills(targetDir, { repoRoot = REPO_ROOT } = {}) {
  if (!targetDir || typeof targetDir !== 'string' || !targetDir.trim()) {
    throw new Error('--install-skills needs a target directory');
  }
  const resolvedTarget = path.resolve(targetDir);
  const skillsSrc = path.join(path.resolve(repoRoot), 'skills');
  if (!fs.existsSync(skillsSrc) || !fs.statSync(skillsSrc).isDirectory()) {
    return { installed: [], targetDir: resolvedTarget, warning: `No skills directory found at ${skillsSrc}` };
  }
  const realSkillsRoot = fs.realpathSync(skillsSrc);
  const skillNames = [];
  for (const entry of fs.readdirSync(skillsSrc, { withFileTypes: true })) {
    if (!entry.isDirectory() || entry.isSymbolicLink()) continue;
    if (!SKILL_NAME_RE.test(entry.name)) continue;
    const candidate = path.join(skillsSrc, entry.name);
    let realCandidate;
    try {
      realCandidate = fs.realpathSync(candidate);
    } catch {
      continue;
    }
    if (!isInsideDir(realSkillsRoot, realCandidate)) continue;
    skillNames.push(entry.name);
  }
  skillNames.sort();
  if (skillNames.length === 0) {
    return { installed: [], targetDir: resolvedTarget, warning: `No vault-* skills found in ${skillsSrc}` };
  }
  fs.mkdirSync(resolvedTarget, { recursive: true });
  for (const name of skillNames) {
    const src = path.join(skillsSrc, name);
    const dest = path.join(resolvedTarget, name);
    if (!isInsideDir(resolvedTarget, dest)) {
      throw new Error(`refusing to install skill outside ${resolvedTarget}: ${name}`);
    }
    copyDirSafe(src, dest, realSkillsRoot, resolvedTarget);
  }
  return { installed: skillNames, targetDir: resolvedTarget };
}

function ensureHookEntry(hookList, command) {
  const list = Array.isArray(hookList) ? [...hookList] : [];
  const exists = list.some((entry) => {
    if (!entry || typeof entry !== 'object') return false;
    if (entry.command === command) return true;
    if (Array.isArray(entry.hooks)) {
      return entry.hooks.some((h) => h && typeof h === 'object' && h.command === command);
    }
    return false;
  });
  if (!exists) {
    list.push({ hooks: [{ type: 'command', command }] });
  }
  return list;
}

function assertNotSymlink(targetPath) {
  let stat;
  try {
    stat = fs.lstatSync(targetPath);
  } catch (err) {
    if (err && err.code === 'ENOENT') return;
    throw err;
  }
  if (stat.isSymbolicLink()) {
    throw new Error(`Refusing to write through symlink: ${targetPath}`);
  }
}

export function installHooks(projectDir, { repoRoot = REPO_ROOT } = {}) {
  if (!projectDir || typeof projectDir !== 'string' || !projectDir.trim()) {
    throw new Error('--install-hooks needs a project directory');
  }
  const resolvedProject = path.resolve(projectDir);
  const hooksSrcDir = path.join(path.resolve(repoRoot), 'hooks');
  for (const file of HOOK_FILES) {
    const src = path.join(hooksSrcDir, file);
    if (!fs.existsSync(src) || !fs.statSync(src).isFile()) {
      throw new Error(`Missing hook source file: ${src}`);
    }
  }
  const claudeDir = path.join(resolvedProject, '.claude');
  const hooksDir = path.join(claudeDir, 'hooks');
  const hooksLibDir = path.join(hooksDir, 'lib');
  const hooksPkgPath = path.join(hooksDir, 'package.json');
  const settingsPath = path.join(claudeDir, 'settings.json');

  assertNotSymlink(claudeDir);
  assertNotSymlink(hooksDir);
  assertNotSymlink(hooksLibDir);
  assertNotSymlink(hooksPkgPath);
  assertNotSymlink(settingsPath);
  for (const file of HOOK_FILES) {
    assertNotSymlink(path.join(hooksDir, file));
  }
  for (const relLib of HOOK_LIB_FILES) {
    assertNotSymlink(path.join(hooksDir, relLib));
  }

  let settings = {};
  if (fs.existsSync(settingsPath)) {
    const raw = fs.readFileSync(settingsPath, 'utf8');
    let parsed;
    try {
      parsed = JSON.parse(raw);
    } catch (err) {
      throw new Error(`Invalid JSON in ${settingsPath}: ${err.message}`);
    }
    if (!parsed || typeof parsed !== 'object' || Array.isArray(parsed)) {
      throw new Error(`Invalid JSON in ${settingsPath}: top-level value must be an object`);
    }
    settings = parsed;
  }
  if (
    settings.hooks !== undefined &&
    (!settings.hooks || typeof settings.hooks !== 'object' || Array.isArray(settings.hooks))
  ) {
    throw new Error(`Invalid "hooks" field in ${settingsPath}: expected an object`);
  }

  const existingHooks = settings.hooks || {};
  const mergedSettings = {
    ...settings,
    hooks: {
      ...existingHooks,
      SessionStart: ensureHookEntry(existingHooks.SessionStart, HOOK_COMMANDS.SessionStart),
      SessionEnd: ensureHookEntry(existingHooks.SessionEnd, HOOK_COMMANDS.SessionEnd),
    },
  };

  fs.mkdirSync(hooksDir, { recursive: true });
  fs.writeFileSync(hooksPkgPath, '{"type": "commonjs"}\n', 'utf8');
  for (const file of HOOK_FILES) {
    fs.copyFileSync(path.join(hooksSrcDir, file), path.join(hooksDir, file));
  }
  const copiedLibs = [];
  for (const relLib of HOOK_LIB_FILES) {
    const src = path.join(hooksSrcDir, relLib);
    if (fs.existsSync(src) && fs.statSync(src).isFile()) {
      const dest = path.join(hooksDir, relLib);
      fs.mkdirSync(path.dirname(dest), { recursive: true });
      fs.copyFileSync(src, dest);
      copiedLibs.push(relLib);
    }
  }
  fs.writeFileSync(settingsPath, json(mergedSettings), 'utf8');

  return {
    hooksDir,
    settingsPath,
    copied: [...HOOK_FILES],
    copiedLibs,
    settings: mergedSettings,
  };
}

const BUILDERS = {
  claude: (name, url, headers) => ({
    target: '.mcp.json in your project root',
    content: json({ mcpServers: { [name]: { type: 'http', url, ...headers } } }),
  }),
  codex: (name, url, { headers }, ref) => {
    const lines = [`[mcp_servers.${name}]`, `url = ${JSON.stringify(url)}`];
    if (ref) lines.push(`bearer_token_env_var = ${JSON.stringify(ref)}`);
    else if (headers) lines.push(`http_headers = { Authorization = ${JSON.stringify(headers.Authorization)} }`);
    return { target: '~/.codex/config.toml', content: `${lines.join('\n')}\n` };
  },
  cursor: (name, url, headers) => ({
    target: '~/.cursor/mcp.json',
    content: json({ mcpServers: { [name]: { url, ...headers } } }),
  }),
  gemini: (name, url, headers, ref, noToken) => ({
    target: '~/.gemini/settings.json',
    content: json({ mcpServers: { [name]: ref || noToken ? { httpUrl: url, ...headers } : { type: 'http', url, ...headers } } }),
  }),
  opencode: (name, url, headers) => ({
    target: 'opencode.jsonc (OpenCode 2.x format)',
    content: json({
      $schema: 'https://opencode.ai/config.json',
      mcp: { servers: { [name]: { type: 'remote', url, oauth: false, ...headers } } },
    }),
  }),
  t3: (name, url, headers) => ({
    target: 'T3 Code MCP server settings (name, URL and headers)',
    content: json({ name, server: { url, ...headers } }),
  }),
};

export function generateConfig({ client, url, token, tokenEnv, noToken, name = 'neural-vault' } = {}) {
  if (!Object.hasOwn(BUILDERS, client)) throw new Error(`--client must be one of: ${CLIENTS.join(', ')}`);
  if (!/^[A-Za-z0-9_-]+$/.test(name)) throw new Error('--name can use letters, digits, "-" and "_" only');
  let parsed;
  try {
    parsed = new URL(url);
  } catch {
    throw new Error('--url must be a full http:// or https:// URL');
  }
  if (parsed.protocol !== 'http:' && parsed.protocol !== 'https:') {
    throw new Error('--url must be a full http:// or https:// URL');
  }
  if (parsed.username || parsed.password) throw new Error('Do not embed credentials in the URL');
  if ([token != null, tokenEnv != null, Boolean(noToken)].filter(Boolean).length > 1) {
    throw new Error('Choose one token option');
  }
  if (tokenEnv != null && !/^[A-Za-z_][A-Za-z0-9_]*$/.test(tokenEnv)) throw new Error('Invalid variable name');
  if (tokenEnv && client === 't3') throw new Error('Configure the header in the T3 client instead');
  if (tokenEnv && (parsed.protocol !== 'https:' || parsed.search || parsed.hash || !/^\/mcp\/?$/.test(parsed.pathname))) {
    throw new Error('Use the HTTPS /mcp endpoint with --token-env');
  }
  const reference = client === 'cursor' ? '${env:' + tokenEnv + '}' :
    client === 'opencode' ? '{env:' + tokenEnv + '}' : '${' + tokenEnv + '}';
  const secret = tokenEnv ? reference : token ? String(token).trim() : '';
  if (/\s/.test(secret)) throw new Error('--token must not contain spaces or line breaks');
  const headers = secret ? { headers: { Authorization: `Bearer ${secret}` } } : {};
  const warnings = [];
  if (tokenEnv) warnings.push(`Export ${tokenEnv} in the environment that starts your client.`);
  else if (secret) warnings.push('The output contains your token. Do not commit it or share it.');
  if (secret && parsed.protocol === 'http:' && !['localhost', '127.0.0.1', '[::1]'].includes(parsed.hostname)) {
    warnings.push('This URL uses plain HTTP to another machine. The token travels without encryption.');
  }
  return { ...BUILDERS[client](name, url, headers, tokenEnv, noToken), warnings };
}

function parseArgs(argv) {
  const options = {};
  for (let i = 0; i < argv.length; i += 1) {
    const flag = argv[i];
    if (flag === '--help' || flag === '-h') return { help: true };
    if (flag === '--no-token') { options.noToken = true; continue; }
    const match = /^--(client|url|token|token-env|name|install-skills|install-hooks)(?:=(.*))?$/.exec(flag);
    if (!match) throw new Error(`unknown argument number ${i + 1}`);
    const value = match[2] ?? argv[++i];
    if (value === undefined || value.startsWith('--')) throw new Error(`--${match[1]} needs a value`);
    options[match[1] === 'token-env' ? 'tokenEnv' : match[1]] = value;
  }
  return options;
}

function main(argv) {
  const options = parseArgs(argv);
  if (options.help) {
    console.log(USAGE);
    return;
  }
  const hasConfig = (
    options.client !== undefined ||
    options.url !== undefined ||
    options.token !== undefined ||
    options.tokenEnv !== undefined ||
    options.noToken !== undefined ||
    options.name !== undefined
  );
  const hasInstall = (
    options['install-skills'] !== undefined ||
    options['install-hooks'] !== undefined
  );
  if (hasConfig || !hasInstall) {
    if (!options.noToken && options.tokenEnv == null) options.token ??= process.env.NEURAL_VAULT_API_TOKEN;
    const result = generateConfig(options);
    console.error(`Put this in: ${result.target}`);
    for (const warning of result.warnings) console.error(`WARNING: ${warning}`);
    process.stdout.write(result.content);
  }
  if (options['install-skills'] !== undefined) {
    const result = installSkills(options['install-skills']);
    if (result.warning) {
      console.error(`WARNING: ${result.warning}`);
    } else {
      console.error(`Installed ${result.installed.length} skill(s) into ${result.targetDir}: ${result.installed.join(', ')}`);
    }
  }
  if (options['install-hooks'] !== undefined) {
    const result = installHooks(options['install-hooks']);
    console.error(`Installed hooks into ${result.hooksDir}: ${result.copied.join(', ')}`);
    console.error(`Updated settings: ${result.settingsPath}`);
  }
}

if (process.argv[1] && path.resolve(process.argv[1]) === fileURLToPath(import.meta.url)) {
  try {
    main(process.argv.slice(2));
  } catch (err) {
    console.error(`ERROR: ${err.message}\n${USAGE}`);
    process.exitCode = 2;
  }
}
