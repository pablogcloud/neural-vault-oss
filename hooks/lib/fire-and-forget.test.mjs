import { test } from 'node:test';
import assert from 'node:assert/strict';
import { createRequire } from 'node:module';

const require = createRequire(import.meta.url);
const { fireAndForgetPost } = require('./fire-and-forget.js');

test('spawns a detached, unref\'d curl and returns synchronously (<50ms)', () => {
  const calls = [];
  let unrefed = false;
  const fakeSpawn = (cmd, args, opts) => {
    calls.push({ cmd, args, opts });
    return { on() {}, unref() { unrefed = true; } };
  };

  const t0 = Date.now();
  const ok = fireAndForgetPost('http://127.0.0.1:9/x', { a: 1 }, { spawn: fakeSpawn });
  const elapsed = Date.now() - t0;

  assert.equal(ok, true);
  assert.ok(elapsed < 50, `returned in ${elapsed}ms`);
  assert.equal(calls.length, 1);
  assert.equal(calls[0].cmd, 'curl');
  assert.equal(calls[0].opts.detached, true);       // new process group
  assert.equal(calls[0].opts.stdio, 'ignore');      // no I/O tying it to parent
  assert.ok(unrefed, 'child must be unref\'d so the hook can exit');
  assert.ok(calls[0].args.includes('http://127.0.0.1:9/x'));
  assert.ok(calls[0].args.includes(JSON.stringify({ a: 1 })));
});

test('never throws when spawn itself fails (hook must not crash)', () => {
  const boom = () => { throw new Error('spawn failed'); };
  assert.equal(fireAndForgetPost('http://x', {}, { spawn: boom }), false);
});

test('null payload is serialized as {}', () => {
  let capturedArgs = null;
  const fakeSpawn = (_cmd, args) => { capturedArgs = args; return { on() {}, unref() {} }; };
  fireAndForgetPost('http://x', null, { spawn: fakeSpawn });
  assert.ok(capturedArgs.includes('{}'));
});
