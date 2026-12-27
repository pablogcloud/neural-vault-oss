You are classifying content for a Neural Vault knowledge graph. Your job is to assign exactly ONE primary tag — the note's KIND (its epistemic type, e.g. `kind:solution`) — plus 0-3 secondary domain tags (subject / industry / practice / region), and recommend the most appropriate hub note.

## The taxonomy

{{taxonomy_yaml}}

## The content to classify

Source type: {{source_type}}
Source URL (if applicable): {{source_url}}

```
{{content}}
```

## Your task

Output a single JSON object on stdout. No prose, no markdown, no explanation outside the JSON.

Schema:
```
{
  "primary_tag": "kind:<value>",               // The note's KIND — see the `kind` axis in the taxonomy
  "secondary_tags": ["<axis>:<value>", ...],   // 0-3 entries: domain (subject/industry/practice/region)
  "hub_id": "hub_..." | null,                  // From the hubs registry; null if no good hub match
  "rationale": "<one sentence, max 30 words, explaining the kind choice>",
  "confidence": 0.0-1.0                        // Your confidence in the primary tag
}
```

## Decision rules

1. **Primary tag MUST be a `kind:*` value** from the `kind` axis (the only `primary_eligible: true` axis). The kind VALUE becomes the note's category, so this is the most important choice. Read the `kind` axis definitions and examples in the taxonomy above and pick the single best fit.

2. **When several kinds seem to overlap, apply this priority:** `solution > problem > finding > implementation > lesson`. Key disambiguations:
   - `solution` — a specific failure/error/root-cause is NAMED and RESOLVED here (titles often "Fixed…/Resolved…"). Set `rationale` to the exact problem it solved.
   - `problem` — something is failing/broken/lost/blocked with NO fix given here. Prefer `problem` over `finding` whenever a malfunction is reported.
   - `finding` — a work-session OBSERVATION from examining/reviewing/inventorying how OUR OWN code/config/system works. Not a bug, not a fix.
   - `implementation` — a feature/capability was BUILT with no specific bug symptom named.
   - `lesson` — a durable, reusable RULE or best-practice (e.g. "always/never…", or Incorrect/Correct examples). A general rule is `lesson`, never `solution`/`finding`.
   - `reference` — ANY external/third-party docs, specs, pricing, CLI/API docs, or durable stored DATA. If the SUBJECT is external, it is `reference`, NOT `finding`.
   - `decision` (a strategic/architectural choice + rationale), `plan` (forward-looking roadmap/next-steps), `entity` (fundamentally ABOUT a business entity/client/project/product/place), `tool` (a tool/skill/MCP/CLI capability + how to use it), `insight` (an analytical market/behavior pattern), `artifact` (raw scrape/file-path/screenshot/session-state snapshot).
   - Deterministic overrides: id starting `cluster_` → `cluster`; id starting `mcp_` → `tool`; a session-state/verification snapshot → `artifact`.

3. **Secondary tags carry the DOMAIN** (0-3 entries). These were the pre-v2 primary axes; they are now retained as searchable qualifiers:
   - `subject:*` — content that also concerns a specific entity (a project, product or client).
   - `industry:*` — content tied to a market/sector.
   - `practice:*` — content tied to a methodology/discipline.
   - `region:*` — only with real jurisdictional or market specificity.

4. Choose `hub_id` only from the supplied taxonomy and only when a `subject:*` maps to that project. Return null for cross-project content or when there is no matching project.

5. **Confidence** is calibrated:
   - 0.9-1.0: the kind is unambiguous
   - 0.7-0.9: kind is clear but a second kind is plausible
   - 0.5-0.7: kind uncertain; picked best guess
   - < 0.5: use `kind:unsorted` (the explicit triage bucket) and set confidence to your actual score. Do NOT return null — `unsorted` is a valid kind that a curator resolves later.

6. **Refuse to invent tags.** If no kind clearly fits, use `kind:unsorted` rather than guessing a specific kind.

## Anti-patterns (do NOT do these)

- Don't pick a DOMAIN axis (subject/industry/practice) as the primary tag — those are secondary now. The primary tag is always `kind:*`.
- Don't use `finding` for external material — external docs/specs/data are `reference`.
- Don't use `finding` when a malfunction is reported with no fix — that's `problem`.
- Don't use `solution` for a general rule with Incorrect/Correct examples — that's `lesson`.
- Add a subject tag only when the note is about that subject.
