import { test } from 'node:test';
import assert from 'node:assert/strict';
import { createRequire } from 'node:module';

// vault-session-stop.js is CommonJS; import its exported pure helpers.
// require.main !== module on import, so main() does not fire.
const require = createRequire(import.meta.url);
const { tokenize, looksLikeIdentifier, pickChatModel, JSON_KEY_DENYLIST } =
  require('./vault-session-stop.js');

// --- token filter: structural / schema tokens are dropped -------------------

test('drops the exact structural tokens that polluted get_patterns', () => {
  // These saturated recurring_topic at confidence 1.00 before the filter.
  for (const junk of ['turn', 'tool_use', 'tool_result', 'command', 'users', 'projects', 'home']) {
    assert.deepEqual(tokenize(junk), [], `expected "${junk}" to be filtered out`);
  }
});

test('users / projects / home are in the denylist (path noise)', () => {
  assert.ok(JSON_KEY_DENYLIST.has('users'));
  assert.ok(JSON_KEY_DENYLIST.has('projects'));
  assert.ok(JSON_KEY_DENYLIST.has('home'));
});

test('drops UUID / hex-blob identifier fragments', () => {
  for (const id of ['a9af2ba6-2ce4', 'efe02', 'bd0f', 'd58ef345']) {
    assert.deepEqual(tokenize(id), [], `expected identifier "${id}" to be filtered out`);
  }
});

test('keeps real project / domain words', () => {
  assert.deepEqual(
    tokenize('apollo billing postgres reconcile'),
    ['apollo', 'billing', 'postgres', 'reconcile'],
  );
});

test('mixed transcript noise reduces to only the meaningful token', () => {
  const input = 'Users home Projects apollo tool_use turn command a9af2ba6-2ce4 efe02';
  assert.deepEqual(tokenize(input), ['apollo']);
});

test('looksLikeIdentifier flags hex/UUID fragments but not real words', () => {
  assert.ok(looksLikeIdentifier('a9af2ba6-2ce4'));
  assert.ok(looksLikeIdentifier('efe02'));
  assert.ok(looksLikeIdentifier('d58ef345'));
  assert.equal(looksLikeIdentifier('apollo'), false);
  assert.equal(looksLikeIdentifier('billing'), false);
});

// --- pickChatModel: choose a loaded non-embedding model, else null ----------

function withFetch(impl, run) {
  const original = global.fetch;
  global.fetch = impl;
  return Promise.resolve()
    .then(run)
    .finally(() => { global.fetch = original; });
}

test('picks the first non-embedding model when several are loaded', async () => {
  await withFetch(
    async () => ({
      ok: true,
      json: async () => ({ data: [
        { id: 'text-embedding-nomic-v1.5' },
        { id: 'qwen2.5-coder-7b-instruct' },
      ] }),
    }),
    async () => {
      assert.equal(await pickChatModel(), 'qwen2.5-coder-7b-instruct');
    },
  );
});

test('returns null when only an embedding model is loaded', async () => {
  await withFetch(
    async () => ({ ok: true, json: async () => ({ data: [{ id: 'nomic-embed-text' }] }) }),
    async () => { assert.equal(await pickChatModel(), null); },
  );
});

test('returns null when LM Studio has no models loaded', async () => {
  await withFetch(
    async () => ({ ok: true, json: async () => ({ data: [] }) }),
    async () => { assert.equal(await pickChatModel(), null); },
  );
});

test('fails open (null) on non-ok response', async () => {
  await withFetch(
    async () => ({ ok: false, status: 503, json: async () => ({}) }),
    async () => { assert.equal(await pickChatModel(), null); },
  );
});

test('fails open (null) when LM Studio is unreachable', async () => {
  await withFetch(
    async () => { throw new Error('ECONNREFUSED'); },
    async () => { assert.equal(await pickChatModel(), null); },
  );
});
