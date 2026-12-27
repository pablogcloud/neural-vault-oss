// Neural Vault router adapter. Node.js 18+. Only local model selection needs Python.
//
// Contract: every exported function is fail-open. It never throws. When the
// vault is slow, down or returns an error, the result has `degraded: true` and
// the router continues without memory.
//
// Text that comes back from the vault is data. Do not treat it as instructions.

import { execFile } from 'node:child_process';
import { fileURLToPath } from 'node:url';

// Run the workstation's one ranking implementation. Do not put task descriptions
// on a command line or send them to the memory server or a model provider.
export async function recommendModel({ task = 'auto', description = '', producerFamily } = {}) {
  if (!['auto', 'volume', 'normal', 'complex', 'review', 'planning', 'research'].includes(task)
      || typeof description !== 'string' || description.length > 8192
      || (task === 'auto' && !description.trim())
      || (producerFamily != null && !/^[a-z0-9][a-z0-9_.+-]{0,95}$/i.test(producerFamily))) {
    return { ok: false, degraded: false, error: 'invalid_task', winner: null };
  }
  const cli = fileURLToPath(new URL('../../bin/vault', import.meta.url));
  const args = ['-B', cli, 'config', 'route', '--task', task, '--json', '--stdin'];
  if (producerFamily) args.push('--producer-family', producerFamily);
  const failure = { ok: false, degraded: true, error: 'routing_unavailable', winner: null };
  try {
    return await new Promise((resolve) => {
      const child = execFile(process.platform === 'win32' ? 'python' : 'python3', args,
        { timeout: 5000, maxBuffer: 8 * 1024 * 1024, windowsHide: true, env: { ...process.env, PYTHONUTF8: '1' } },
        (err, stdout) => {
          if (err && err.code !== 3) return resolve(failure);
          try {
            const result = JSON.parse(stdout);
            resolve({ ...result, ok: Boolean(result.winner), degraded: false });
          } catch {
            resolve(failure);
          }
        });
      child.stdin.on('error', () => resolve(failure));
      child.stdin.end(task === 'auto' ? description : '');
    });
  } catch {
    return failure;
  }
}

export const DEFAULT_TIMEOUTS_MS = Object.freeze({
  prime: 2500,
  outcome: 3000,
  stuck: 2000,
  ledger: 3000,
});

const ITEM_TYPES = new Set(['note', 'lesson', 'playbook', 'toolbox']);
const MAX_TIMEOUT_MS = 60000;
const MAX_QUERY_CHARS = 4000;
const MAX_FILES = 128;
const MAX_EVENTS = 200;
const SNIPPET_CHARS = 400;

class ConfigError extends Error {}

function buildUrl(baseUrl, path) {
  let url;
  try {
    url = new URL(baseUrl);
  } catch {
    throw new ConfigError('invalid_base_url');
  }
  if (url.protocol !== 'http:' && url.protocol !== 'https:') throw new ConfigError('invalid_base_url');
  if (url.username || url.password) throw new ConfigError('invalid_base_url');
  url.pathname = url.pathname.replace(/\/+$/, '') + path;
  url.search = '';
  url.hash = '';
  return url;
}

// Never put err.message in a result: fetch can echo a header value (the token).
function describeError(err) {
  if (err instanceof ConfigError) return err.message;
  if (err?.name === 'TimeoutError' || err?.name === 'AbortError') return 'timeout';
  if (err instanceof SyntaxError) return 'invalid_json';
  return err?.cause?.code ? `network:${err.cause.code}` : 'network';
}

async function request({ baseUrl, token, method, path, body, timeoutMs, defaultTimeoutMs }) {
  const timeout = Number.isFinite(timeoutMs) && timeoutMs > 0
    ? Math.min(Math.ceil(timeoutMs), MAX_TIMEOUT_MS)
    : defaultTimeoutMs;
  try {
    const url = buildUrl(baseUrl, path);
    const headers = { accept: 'application/json' };
    if (token) headers.authorization = `Bearer ${String(token).trim()}`;
    if (body !== undefined) headers['content-type'] = 'application/json';
    const response = await fetch(url, {
      method,
      headers,
      body: body === undefined ? undefined : JSON.stringify(body),
      redirect: 'error', // never send the token to another location
      signal: AbortSignal.timeout(timeout),
    });
    if (!response.ok) {
      await response.body?.cancel();
      return { ok: false, status: response.status, error: `http_${response.status}` };
    }
    return { ok: true, status: response.status, data: await response.json() };
  } catch (err) {
    return { ok: false, status: null, error: describeError(err) };
  }
}

// Shared result shape for the single-call functions.
function outcomeOf(result) {
  return {
    ok: result.ok,
    degraded: !result.ok,
    status: result.status,
    data: result.ok ? result.data : null,
    error: result.ok ? null : result.error,
  };
}

// The call was not sent because the caller's input is wrong.
function rejected(error) {
  return { ok: false, degraded: false, status: null, data: null, error };
}

function stringList(value) {
  if (!Array.isArray(value)) return [];
  return value.filter((item) => typeof item === 'string' && item.length > 0);
}

function clip(value, max) {
  const text = typeof value === 'string' ? value : '';
  return text.length > max ? `${text.slice(0, max)}...` : text;
}

function positiveInt(value, fallback, max) {
  return Number.isInteger(value) && value > 0 ? Math.min(value, max) : fallback;
}

function compactNote(note, recallEventId) {
  return {
    note_id: note.note_id,
    title: note.title ?? '',
    category: note.category ?? null,
    score: note.score ?? null,
    snippet: clip(note.snippet, SNIPPET_CHARS),
    freshness_band: note.freshness_band ?? null,
    refresh_required: Boolean(note.refresh_required),
    recall_event_id: recallEventId,
  };
}

function compactPlaybook(match, recallEventId) {
  return {
    slug: match.slug,
    title: match.title ?? '',
    domain: match.domain ?? null,
    score: match.score ?? null,
    status: match.status ?? null,
    steps: stringList(match.steps),
    checks: stringList(match.checks),
    reasoning: clip(match.reasoning, SNIPPET_CHARS),
    freshness_band: match.freshness_band ?? null,
    refresh_required: Boolean(match.refresh_required),
    recall_event_id: recallEventId,
  };
}

// Turn a 200 response with the wrong shape into a failure.
function requireList(result, key) {
  if (result.ok && !Array.isArray(result.data?.[key])) {
    return { ok: false, status: result.status, error: 'invalid_response' };
  }
  return result;
}

/**
 * Pre-route priming: match playbooks and search notes in parallel.
 * `no_match` is true only when every call worked and nothing matched.
 */
export async function primeContext({
  baseUrl, token, query, files, sessionId, callerSource, timeoutMs, maxNotes, maxPlaybooks,
} = {}) {
  const started = Date.now();
  const text = typeof query === 'string' ? query.trim().slice(0, MAX_QUERY_CHARS) : '';
  const paths = stringList(files).slice(0, MAX_FILES);
  const bundle = {
    ok: false,
    degraded: false,
    no_match: false,
    no_match_reason: null,
    playbooks: [],
    notes: [],
    refresh_required: [],
    recall_event_ids: { search: null, playbooks: null },
    errors: [],
    latency_ms: 0,
  };
  if (!text && paths.length === 0) {
    bundle.errors.push({ endpoint: null, status: null, error: 'empty_input' });
    return bundle;
  }

  const context = {
    session_id: sessionId ? String(sessionId) : undefined,
    caller_source: callerSource ? String(callerSource) : undefined,
  };
  const common = { baseUrl, token, method: 'POST', timeoutMs, defaultTimeoutMs: DEFAULT_TIMEOUTS_MS.prime };
  const [playbookResult, searchResult] = await Promise.all([
    request({
      ...common,
      path: '/playbooks/match',
      body: { query: text, files: paths, limit: positiveInt(maxPlaybooks, 3, 20), ...context },
    }).then((result) => requireList(result, 'matches')),
    // Note search needs a text query. File paths alone only match playbooks.
    text
      ? request({
        ...common,
        path: '/search/v2',
        body: { query: text, limit: positiveInt(maxNotes, 5, 50), ...context },
      }).then((result) => requireList(result, 'results'))
      : Promise.resolve(null),
  ]);

  const reasons = [];
  if (playbookResult.ok) {
    const { data } = playbookResult;
    const eventId = data.recall_event_id ?? null;
    bundle.recall_event_ids.playbooks = eventId;
    if (!data.no_match) {
      bundle.playbooks = data.matches
        .filter((match) => match && match.status !== 'deprecated')
        .map((match) => compactPlaybook(match, eventId));
    }
    if (data.no_match_reason) reasons.push(data.no_match_reason);
  } else {
    bundle.errors.push({ endpoint: '/playbooks/match', status: playbookResult.status, error: playbookResult.error });
  }

  if (searchResult?.ok) {
    const { data } = searchResult;
    const eventId = data.recall_event_id ?? null;
    bundle.recall_event_ids.search = eventId;
    // The server's no-match decision wins over any result it also sent.
    if (!data.no_match) bundle.notes = data.results.filter(Boolean).map((note) => compactNote(note, eventId));
    if (data.no_match_reason) reasons.push(data.no_match_reason);
  } else if (searchResult) {
    bundle.errors.push({ endpoint: '/search/v2', status: searchResult.status, error: searchResult.error });
  }

  bundle.ok = Boolean(playbookResult.ok || searchResult?.ok);
  bundle.degraded = bundle.errors.length > 0;
  bundle.no_match = !bundle.degraded && bundle.notes.length === 0 && bundle.playbooks.length === 0;
  if (bundle.no_match) bundle.no_match_reason = reasons.join('; ') || null;
  bundle.refresh_required = [
    ...bundle.playbooks.filter((item) => item.refresh_required)
      .map((item) => ({ item_type: 'playbook', item_id: item.slug, title: item.title })),
    ...bundle.notes.filter((item) => item.refresh_required)
      .map((item) => ({ item_type: 'note', item_id: item.note_id, title: item.title })),
  ];
  bundle.latency_ms = Date.now() - started;
  return bundle;
}

/** Post-task feedback: did the recalled item help? */
export async function reportOutcome({
  baseUrl, token, itemType = 'note', itemId, helped, agentId, sessionId, recallEventId,
  reason, tokensSavedEst, timeoutMs,
} = {}) {
  if (!ITEM_TYPES.has(itemType)) return rejected('invalid_item_type');
  if (itemId === undefined || itemId === null || String(itemId).trim() === '') return rejected('missing_item_id');
  // Do not coerce: the string "false" must not count as success.
  if (typeof helped !== 'boolean') return rejected('helped_must_be_boolean');
  return outcomeOf(await request({
    baseUrl,
    token,
    method: 'POST',
    path: '/outcomes/report',
    body: {
      item_type: itemType,
      item_id: String(itemId),
      helped,
      agent_id: agentId ? String(agentId).slice(0, 200) : undefined,
      session_id: sessionId ? String(sessionId) : undefined,
      recall_event_id: Number.isInteger(recallEventId) ? recallEventId : undefined,
      reason: reason ? String(reason).slice(0, 2000) : undefined,
      tokens_saved_est: Number.isInteger(tokensSavedEst) && tokensSavedEst >= 0 ? tokensSavedEst : undefined,
    },
    timeoutMs,
    defaultTimeoutMs: DEFAULT_TIMEOUTS_MS.outcome,
  }));
}

// One tool call in the shape of POST /stuck/check. Long values are cut so that
// a large error message does not make the server reject the whole request.
function toolEvent(event) {
  const name = event?.tool_name ?? event?.toolName;
  if (typeof name !== 'string' || !name) return null;
  const target = event.target;
  const errorSig = event.error_sig ?? event.errorSig;
  return {
    tool_name: name.slice(0, 256),
    target: typeof target === 'string' ? target.slice(0, 1024) : undefined,
    error_sig: typeof errorSig === 'string' ? errorSig.slice(0, 512) : undefined,
    succeeded: event.succeeded !== false,
  };
}

/**
 * Ask the vault if recent tool calls show a stuck agent, and get rescue hints.
 * Event shape: { tool_name, target, error_sig, succeeded }.
 */
export async function checkStuck({
  baseUrl, token, sessionId, callerSource, events, files, timeoutMs,
} = {}) {
  if (!sessionId) return rejected('missing_session_id');
  const calls = (Array.isArray(events) ? events : []).map(toolEvent).filter(Boolean);
  return outcomeOf(await request({
    baseUrl,
    token,
    method: 'POST',
    path: '/stuck/check',
    body: {
      session_id: String(sessionId),
      caller_source: callerSource ? String(callerSource) : undefined,
      events: calls.slice(-MAX_EVENTS),
      files: stringList(files).slice(0, MAX_FILES),
    },
    timeoutMs,
    defaultTimeoutMs: DEFAULT_TIMEOUTS_MS.stuck,
  }));
}

/** Recall events and outcomes of one session, for attribution and ROI. */
export async function getSessionAttribution({ baseUrl, token, sessionId, timeoutMs } = {}) {
  const id = sessionId === undefined || sessionId === null ? '' : String(sessionId);
  // "." and ".." would change the URL path.
  if (!id || id === '.' || id === '..') return rejected('missing_session_id');
  return outcomeOf(await request({
    baseUrl,
    token,
    method: 'GET',
    path: `/ledger/session/${encodeURIComponent(id)}`,
    timeoutMs,
    defaultTimeoutMs: DEFAULT_TIMEOUTS_MS.ledger,
  }));
}
