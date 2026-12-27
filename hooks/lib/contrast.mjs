// Distill what separated a winning attempt from a rejected one into a
// reusable pattern. Reuses PORT-1's vault POST shape ({kind,tags,title,description,rationale}).
export function toContrastItem({ won, lost, verdict, topics = [] }) {
  return {
    kind: 'pattern',
    tags: ['contrast', ...topics],
    title: `Contrast: ${String(won).slice(0, 60)}`,
    description: `Won vs rejected attempt (${verdict || 'critic-judged'}).`,
    rationale: `Prefer: ${won}. Avoid: ${lost}.`,
  };
}
