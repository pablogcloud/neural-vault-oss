import { test } from 'node:test';
import assert from 'node:assert/strict';
import { toContrastItem } from './contrast.mjs';

test('builds a contrast pattern from won vs lost attempt', () => {
  const item = toContrastItem({
    won: 'added precondition check before dispatch',
    lost: 'dispatched without checking preconditions, race condition',
    verdict: 'won passed gate, lost failed typecheck',
    topics: ['orchestration'],
  });
  assert.equal(item.kind, 'pattern');
  assert.match(item.rationale, /precondition/i);
  assert.ok(item.title.length <= 80);
});
