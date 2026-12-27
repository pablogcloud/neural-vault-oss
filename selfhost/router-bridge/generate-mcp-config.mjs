#!/usr/bin/env node
// Print a ready-to-paste MCP client config for a self-hosted Neural Vault.
//
//   node generate-mcp-config.mjs --client claude --url http://localhost:3334/ --no-token
//   node generate-mcp-config.mjs --client codex --url https://vault.example.com/mcp --token-env NEURAL_VAULT_API_TOKEN
//
// stdout: the config only. stderr: where to put it, and warnings.

import path from 'node:path';
import { fileURLToPath } from 'node:url';

export const CLIENTS = Object.freeze(['claude', 'codex', 'cursor', 'gemini', 'opencode', 't3']);

const USAGE = `usage: generate-mcp-config.mjs --client ${CLIENTS.join('|')} --url <mcp url> [--token-env NAME | --no-token | --token <token>] [--name <server name>]
Use --no-token for local MCP and --token-env for HTTPS. The legacy --token and ambient NEURAL_VAULT_API_TOKEN print a literal secret.`;

const json = (value) => `${JSON.stringify(value, null, 2)}\n`;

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
    const match = /^--(client|url|token|token-env|name)(?:=(.*))?$/.exec(flag);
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
  if (!options.noToken && options.tokenEnv == null) options.token ??= process.env.NEURAL_VAULT_API_TOKEN;
  const result = generateConfig(options);
  console.error(`Put this in: ${result.target}`);
  for (const warning of result.warnings) console.error(`WARNING: ${warning}`);
  process.stdout.write(result.content);
}

if (process.argv[1] && path.resolve(process.argv[1]) === fileURLToPath(import.meta.url)) {
  try {
    main(process.argv.slice(2));
  } catch (err) {
    console.error(`ERROR: ${err.message}\n${USAGE}`);
    process.exitCode = 2;
  }
}
