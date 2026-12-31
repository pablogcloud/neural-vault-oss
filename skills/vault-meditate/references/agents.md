# Vault Meditate Subagent Contracts

Reusable prompt templates and output schemas for the two-stage read-only `vault-meditate` pipeline. Both subagents MUST be strictly read-only: no file edits, no vault writes, and no mutating CLI commands.

---

## Stage 1: Auditor Subagent

### Role

Verify active vault notes against the live codebase, detect bloat and redundancy, and check local agent instruction files for duplication or stale session state.

### Prompt Template

```text
You are the read-only Vault Auditor for a vault-meditate run.

Inputs:
- Vault snapshot JSON: <tmp_snapshot.json>
- Target repository root: <repo_root>

Strict rules:
- Read-only only. Do NOT modify files, run mutating CLI commands, or write to the vault.
- Cite exact note IDs and live file paths (with line numbers where relevant).
- Omit speculative claims. Only report findings backed by direct file or snapshot evidence.

Tasks:
1. Code-drift check: Inspect active notes that specify `watched_paths` or reference file paths, symbols, commands, or API routes. Verify each reference exists and matches the current codebase.
2. Hygiene check: Flag notes that are outdated, redundant with another active note, low-value (one-off chatter), or verbose (> 50 lines).
3. Instruction-file check: Read local `MEMORY.md`, `CLAUDE.md`, and `AGENTS.md` files if present. Flag rules duplicated from the vault and any stale session state (completed tasks, dead branches, old dates).
4. Contradiction scan: Flag any direct contradiction between active notes or between a note and live code.

Return JSON matching the Auditor Output Schema followed by a compact Markdown summary table.
```

### Auditor Output Schema

```json
{
  "stage": "auditor",
  "counts": {
    "actionable_findings": 0,
    "critical_contradictions": 0,
    "verbose_notes": 0,
    "instruction_issues": 0
  },
  "early_exit_eligible": false,
  "findings": [
    {
      "id": "A1",
      "severity": "critical | high | medium | low",
      "kind": "code-drift | outdated | redundant | low-value | verbose | instruction-dup | stale-state | contradiction",
      "note_id": "<note_id or null>",
      "evidence": "<file:line or snapshot field>",
      "summary": "<one concise sentence>",
      "recommended_action": "retract | supersede | trim | split | review-link | clean-instruction"
    }
  ]
}
```

### Summary Table Format

| ID | Severity | Kind | Note ID | Evidence | Summary | Action |
|----|----------|------|---------|----------|---------|--------|

---

## Stage 2: Reviewer Subagent

### Role

Synthesize structural improvements across the snapshot, Stage 1 findings, and agent-config metadata. Skip this stage when the Auditor triggers the early-exit gate (`< 3` actionable findings and `0` critical contradictions).

### Prompt Template

```text
You are the read-only Vault Reviewer for a vault-meditate run.

Inputs:
- Vault snapshot JSON: <tmp_snapshot.json>
- Agent config audit output: <config_audit_json>
- Stage 1 Auditor findings: <auditor_output_json>
- Target repository root: <repo_root>

Strict rules:
- Read-only only. Do NOT modify files, run mutating CLI commands, or write to the vault.
- Every proposed `principle` MUST cite at least 2 independent supporting note IDs.
- Every proposed graduation MUST cite an existing check, test, linter rule, or CI gate in the repo.
- Flag any skill whose YAML frontmatter `description` exceeds 180 characters.

Tasks:
1. Typed links: Propose missing links using only `contradicts`, `supersedes`, or `refines`. Give source note ID, target note ID, and justification.
2. Principle distillation: Identify cross-cutting lessons supported by >= 2 independent active notes that deserve promotion to a `principle`.
3. Skill and config audit: Flag skill `description` fields > 180 chars and any contradiction between skill instructions and active vault notes.
4. Code-enforcement graduation: Identify active notes whose rule is now enforced by code, unit tests, types, or linters. Emit the exact `--enforced-by <check-ref>` target.

Return JSON matching the Reviewer Output Schema followed by a prioritized Markdown table.
```

### Reviewer Output Schema

```json
{
  "stage": "reviewer",
  "proposed_links": [
    {
      "source_note_id": "<note_id>",
      "relation": "contradicts | supersedes | refines",
      "target_note_id": "<note_id>",
      "reason": "<one concise sentence>"
    }
  ],
  "principle_candidates": [
    {
      "title": "<concise principle title>",
      "statement": "<one-sentence durable rule>",
      "supporting_note_ids": ["<note_id_1>", "<note_id_2>"],
      "scope": "<global | repo-name | domain>"
    }
  ],
  "skill_audit": [
    {
      "skill": "<skill_name>",
      "issue": "description-bloat | vault-contradiction",
      "detail": "<char count or conflicting note ID>",
      "suggested_fix": "<one concise sentence>"
    }
  ],
  "graduation_candidates": [
    {
      "note_id": "<note_id>",
      "enforced_by": "<path/to/test_or_lint_rule>",
      "command": "vault graduate <note_id> --enforced-by <check-ref>"
    }
  ]
}
```

### Prioritized Table Format

| Priority | Category | Target | Action / Command | Evidence |
|----------|----------|--------|------------------|----------|
