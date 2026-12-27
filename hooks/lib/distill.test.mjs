import { test } from 'node:test';
import assert from 'node:assert/strict';
import { shouldDistill, toMemoryItem } from './distill.mjs';

test('gate opens when session had commits', () => {
  assert.equal(shouldDistill({ commits: 2, negations: 0 }), true);
});
test('gate opens when failures/negations detected', () => {
  assert.equal(shouldDistill({ commits: 0, negations: 3 }), true);
});
test('gate stays closed for trivial sessions', () => {
  assert.equal(shouldDistill({ commits: 0, negations: 0 }), false);
});

test('success judgment maps to a pattern item', () => {
  const item = toMemoryItem({ outcome: 'success', what_worked: 'verified schema before write', what_failed: '' }, { topics: ['ingest'] });
  assert.equal(item.kind, 'pattern');
  assert.ok(item.title && item.description && item.rationale);
});
test('failure judgment maps to a guardrail lesson', () => {
  const item = toMemoryItem({ outcome: 'failure', what_worked: '', what_failed: 'edited file before reading it' }, { topics: ['hooks'] });
  assert.equal(item.kind, 'lesson');
  assert.ok(item.tags.includes('guardrail'));
  assert.match(item.rationale, /before/i);
});
