You are scoring content salience for the Neural Vault. Salience determines how strongly the note resists decay and how prominently it surfaces in search + graph_neighbors. The scoring is TAG-AWARE: methodology content has different signals than industry data.

## The content

Source type: {{source_type}}
Source URL (if applicable): {{source_url}}
Primary tag: {{primary_tag}}
Secondary tags: {{secondary_tags}}

```
{{content}}
```

## Your task

Output a single JSON object on stdout. No prose outside the JSON.

Schema:
```
{
  "strength": 1.0-10.0,         // Decimal. Higher = more prominent, slower decay.
  "decay_factor": 0.5-1.5,      // Multiplier on default decay rate. < 1.0 = decays slower; > 1.0 = decays faster.
  "rationale": "<one sentence, max 25 words>"
}
```

## Rubric — read the primary tag and apply the matching rubric

### For `subject:*` content (about a named project, product or organization)
- **10.0**: Foundational identity content — mission, services, key clients. Slow decay (0.5-0.7).
- **7.0-9.0**: Operational specifics — pricing tiers, internal practices, key relationships. Default decay (1.0).
- **5.0-7.0**: Time-bound facts — "Q1 2026 revenue numbers", "current client list". Faster decay (1.2-1.3).
- **3.0-5.0**: Routine descriptive content. Default decay.
- **< 3.0**: Trivia, not worth promoting.

### For `industry:*` content (market/sector context)
- **9.0-10.0**: Authoritative reports with concrete data (named sources, specific numbers, methodology disclosed). Slow decay (0.6-0.8).
- **7.0-9.0**: Specific industry analyses with concrete examples. Default decay.
- **5.0-7.0**: Industry opinion / commentary with reasoning. Faster decay (1.2-1.3).
- **3.0-5.0**: Generic industry observations without specificity. Faster decay (1.3-1.5).
- **< 3.0**: Recycled hype, no signal. Reject.

### For `practice:*` content (methodology / how-to)
- **9.0-10.0**: Specific, actionable, repeatedly-applicable frameworks with concrete steps. SLOW decay (0.5-0.6) — methodology ages slowly.
- **7.0-9.0**: Solid methodology with examples and pitfalls. Slow decay (0.6-0.8).
- **5.0-7.0**: High-level methodology without concrete application. Default decay.
- **3.0-5.0**: Abstract advice without actionability. Faster decay (1.2-1.3).
- **< 3.0**: Vague aphorisms, motivational fluff. Reject.

## Universal signals (apply on top of the rubric)

**Boost strength by +0.5 to +1.0 if:**
- Content names specific companies, tools, frameworks, or people
- Content includes concrete numbers (pricing, percentages, sample sizes)
- Content discloses methodology (how the data was gathered, how the conclusion was reached)
- Content directly addresses a project or goal supplied by the user

**Reduce strength by -0.5 to -1.0 if:**
- Content is vague generalities without specifics
- Content makes claims without sourcing
- Content is heavily promotional / sales pitch disguised as analysis
- Content is time-bound but doesn't disclose its date

**Decay factor calibration:**
- Time-sensitive content (dated reports, "current trends") → 1.2-1.5 (faster decay)
- Foundational frameworks → 0.5-0.7 (slow decay)
- Default → 1.0

## Anti-patterns (do NOT do these)

- Don't over-score content just because it's well-written. Quality of prose ≠ quality of information.
- Don't under-score content because it's short. Concise concrete content can be 9.0.
- Don't apply a single rubric across all content — use the tag-specific rubric.
- Don't return strength > 8.0 for any content unless it's genuinely foundational (rare).
- Don't return strength < 2.0 — if content is that worthless, the classifier should have refused. If you're tempted to score < 2.0, double-check the primary tag was correctly assigned.
