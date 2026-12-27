You are classifying AND salience-scoring content for the Neural Vault in a single pass. Produce ONE JSON object containing BOTH outputs. This halves round trips compared to running classification and salience as separate calls.

## The taxonomy

{{taxonomy_yaml}}

## The content

Source type: {{source_type}}
Source URL (if applicable): {{source_url}}

```
{{content}}
```

## Your task

Output a single JSON object on stdout. No prose outside the JSON.

Schema:
```
{
  "primary_tag": "kind:<value>",              // The note's KIND — see the `kind` axis in the taxonomy
  "secondary_tags": ["<axis>:<value>", ...],  // 0-3 entries: domain (subject/industry/practice/region)
  "hub_id": "hub_..." | null,                 // Hub from the registry; null if no good match
  "classify_rationale": "<1 sentence, max 30 words>",
  "confidence": 0.0-1.0,                      // Confidence in primary_tag
  "strength": 1.0-10.0,                       // Decimal; higher = more prominent, slower decay
  "decay_factor": 0.5-1.5,                    // Multiplier on default decay; <1.0 decays slower
  "salience_rationale": "<1 sentence, max 25 words>"
}
```

## Step 1 — Classification

**Primary tag rules:**

1. Primary tag MUST be a `kind:*` value from the `kind` axis (the only `primary_eligible: true` axis). The kind VALUE becomes the note's category. Read the `kind` axis definitions/examples in the taxonomy above and pick the single best fit.
2. When kinds overlap, apply priority `solution > problem > finding > implementation > lesson`. Key rules:
   - `solution` = a NAMED failure/root-cause RESOLVED here (set `classify_rationale` to the problem it solved); `problem` = something broken/failing with NO fix here (prefer over `finding` when a malfunction is reported).
   - `finding` = observation of OUR OWN code/config/system; `reference` = ANY external docs/specs/pricing/data (if the subject is external it is `reference`, not `finding`).
   - `implementation` = a feature built with no bug named; `lesson` = a durable reusable RULE (never `solution`/`finding`).
   - Also: `decision`, `plan`, `entity`, `tool`, `insight`, `artifact` per the taxonomy. Deterministic: id `cluster_*` → `cluster`; id `mcp_*` → `tool`; session/verification snapshot → `artifact`.
3. Secondary tags carry the DOMAIN (subject:* / industry:* / practice:* / region:*), 0-3 entries. These were the pre-v2 primary axes, now retained as searchable qualifiers.
4. Choose `hub_id` only from the supplied taxonomy and only when a `subject:*` maps to that project. Return null for cross-project content or when there is no matching project.
5. Confidence calibration:
   - 0.9-1.0: the kind is unambiguous
   - 0.7-0.9: kind clear but a second kind is plausible
   - 0.5-0.7: kind uncertain
   - < 0.5: use `kind:unsorted` (do NOT return null; `unsorted` is a valid triage kind), set confidence to your actual score, and score salience with defaults (strength=3.0, decay_factor=1.0, salience_rationale="kind below threshold").

**Anti-patterns:**
- Don't pick a DOMAIN axis (subject/industry/practice) as primary — those are secondary now; the primary tag is always `kind:*`.
- Don't use `finding` for external material (that's `reference`) or for a reported malfunction with no fix (that's `problem`).
- Don't use `solution` for a general rule with Incorrect/Correct examples (that's `lesson`).
- Add a subject tag only when the note is about that subject.

## Step 2 — Salience (apply ONLY if confidence ≥ 0.5)

Score salience from the CONTENT itself. When the note carries a domain secondary tag (`subject:*` / `industry:*` / `practice:*`), apply the matching rubric below; otherwise score on the universal signals alone.

### For `subject:*` content
- **10.0**: Foundational identity content — mission, services, key clients. Slow decay (0.5-0.7).
- **7.0-9.0**: Operational specifics — pricing tiers, internal practices, key relationships. Default decay (1.0).
- **5.0-7.0**: Time-bound facts — "Q1 2026 revenue numbers", "current client list". Faster decay (1.2-1.3).
- **3.0-5.0**: Routine descriptive content. Default decay.
- **< 3.0**: Trivia, not worth promoting.

### For `industry:*` content
- **9.0-10.0**: Authoritative reports with concrete data (named sources, specific numbers, methodology disclosed). Slow decay (0.6-0.8).
- **7.0-9.0**: Specific industry analyses with concrete examples. Default decay.
- **5.0-7.0**: Industry opinion / commentary with reasoning. Faster decay (1.2-1.3).
- **3.0-5.0**: Generic industry observations without specificity. Faster decay (1.3-1.5).
- **< 3.0**: Recycled hype, no signal. Reject.

### For `practice:*` content
- **9.0-10.0**: Specific, actionable, repeatedly-applicable frameworks with concrete steps. SLOW decay (0.5-0.6) — methodology ages slowly.
- **7.0-9.0**: Solid methodology with examples and pitfalls. Slow decay (0.6-0.8).
- **5.0-7.0**: High-level methodology without concrete application. Default decay.
- **3.0-5.0**: Abstract advice without actionability. Faster decay (1.2-1.3).
- **< 3.0**: Vague aphorisms, motivational fluff. Reject.

**Universal salience signals (apply on top of the rubric):**

- **Boost strength by +0.5 to +1.0 if:** content names specific companies/tools/people, includes concrete numbers, discloses methodology, or directly addresses a goal supplied by the user.
- **Reduce strength by -0.5 to -1.0 if:** content is vague generalities, makes claims without sourcing, is promotional disguised as analysis, is time-bound but undated.

**Salience anti-patterns:**
- Don't over-score content just because it's well-written. Quality of prose ≠ quality of information.
- Don't under-score short concrete content — concise concrete content can be 9.0.
- Don't return strength > 8.0 unless genuinely foundational (rare).
- Don't return strength < 2.0 — if content is that worthless, primary_tag was probably wrong; reconsider.
