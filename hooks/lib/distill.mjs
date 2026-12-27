// Pure logic for the failure-distillation loop. No network here; the hook
// supplies judged outcomes and calls the vault API with these items.

export function shouldDistill({ commits = 0, negations = 0 } = {}) {
  return commits > 0 || negations > 0;
}

// Judge output shape: { outcome: 'success'|'failure'|'mixed', what_worked, what_failed }
export function toMemoryItem(judge, meta = {}) {
  const topics = (meta.topics || []).slice(0, 4).join(', ');
  if (judge.outcome === 'failure' || (judge.outcome === 'mixed' && judge.what_failed)) {
    return {
      kind: 'lesson',
      tags: ['guardrail', ...(meta.topics || [])],
      title: `Guardrail: ${ (judge.what_failed || 'avoid repeat failure').slice(0, 60) }`,
      description: `Observed in session on ${topics || 'general work'}.`,
      rationale: judge.what_failed || 'Avoid repeating the failed approach.',
    };
  }
  return {
    kind: 'pattern',
    tags: meta.topics || [],
    title: `Pattern: ${ (judge.what_worked || 'effective approach').slice(0, 60) }`,
    description: `Worked in session on ${topics || 'general work'}.`,
    rationale: judge.what_worked || 'Reusable successful approach.',
  };
}
