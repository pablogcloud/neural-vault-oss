---
name: vault-meditate
description: Audit and consolidate vault notes with a read-only Auditor and Reviewer pipeline. Proposes links, principles, graduations, and retractions for approval.
---

# Vault Meditate

Run semantic hygiene and structural consolidation across the vault. Use a two-stage read-only pipeline so findings are verified before any mutation occurs.

## When to Use

- On a scheduled cadence (weekly or monthly) to prevent vault drift.
- After major refactors, migrations, or skill restructures.
- When search results feel noisy, stale, or contradictory.

## Workflow

### Step 1: Collect Snapshot and Config State

Fetch the vault snapshot in one call and save it to a temporary file:

```bash
vault snapshot --out <tmp_snapshot.json>
```

(API equivalent: `GET /lint/snapshot`.)

Also collect skill and agent-config metadata:

```bash
vault config state
```

(API equivalent: `GET /agent-config/audit`.)

Do not run dozens of ad-hoc searches when the snapshot already contains active notes, links, and metadata.

### Step 2: Two-Stage Read-Only Pipeline

Load the reusable prompts and output schemas from [references/agents.md](references/agents.md). Keep both stages strictly read-only.

#### Stage 1: Auditor

Dispatch the read-only Auditor subagent with `<tmp_snapshot.json>` and repository access. The Auditor checks:

- Active notes with `watched_paths` or code references against the live codebase.
- Outdated, redundant, low-value, or verbose (`> 50` lines) notes.
- Local `MEMORY.md`, `CLAUDE.md`, and `AGENTS.md` files for vault duplication and stale session state.

#### Early-Exit Gate

Inspect the Auditor output before launching Stage 2:

- If Stage 1 finds **`< 3` actionable findings** AND **no critical contradictions**, stop here.
- Output a concise clean-bill summary, remove `<tmp_snapshot.json>`, and skip Stage 2.

#### Stage 2: Reviewer

When the early-exit gate does not trigger, dispatch the read-only Reviewer subagent with `<tmp_snapshot.json>`, config audit metadata, and Stage 1 findings. The Reviewer:

- Proposes missing typed links: `contradicts`, `supersedes`, and `refines`.
- Distills independent cross-cutting `principle` candidates (each requires `>= 2` supporting notes).
- Audits skill `description` bloat (`> 180` chars) and skill-vs-vault contradictions.
- Flags notes now enforced by code, tests, or linters as candidates for:
  ```bash
  vault graduate <note_id> --enforced-by <check-ref>
  ```

### Step 3: Prioritized Action Plan (Approval Gate)

Merge both stages into one prioritized action plan ordered by risk and impact:

1. **Critical contradictions / stale safety guidance** (retract or supersede immediately upon approval).
2. **Code-enforced graduations** (`vault graduate <note_id> --enforced-by <check-ref>`).
3. **Typed links and deduplication** (`contradicts`, `supersedes`, `refines`).
4. **Principle promotions** (only candidates with `>= 2` independent supporting notes).
5. **Skill / instruction cleanup** (`description > 180` chars, vault duplication, verbose notes `> 50` lines).

Present the plan clearly with note IDs, evidence paths, and exact proposed actions. Wait for explicit human approval before executing any vault mutation (`retract`, `supersede`, `link`, `graduate`, or `promote`).

### Step 4: Cleanup

Delete `<tmp_snapshot.json>` when finished so temporary snapshots do not remain in the workspace.

## Guardrails

- Both Auditor and Reviewer stages are strictly read-only.
- Never promote a `principle` from a single note. Require `>= 2` independent supporting notes.
- Never mutate notes, links, or skills without explicit approval of the action plan.
- Cite exact note IDs and live file paths for every finding. Do not speculate.
