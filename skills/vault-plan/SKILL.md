---
name: vault-plan
description: Build a principle-grounded phased implementation plan from vault briefs and read-only code exploration. Planning only; never edits or creates project files.
---

# Vault Plan

Produce an actionable, phased implementation plan grounded in live codebase facts and relevant vault principles.

## Hard Boundary

**Planning only.** Never edit project files, apply patches, write implementation code, or run mutating commands during `/vault-plan`.

## When to Use

- Multi-file features, refactors, migrations, or cross-module changes.
- Work with architectural tradeoffs, data-schema changes, or operational risk.
- Tasks that benefit from explicit verification gates before editing begins.

## Workflow

### Step 1: Load Vault Context

Fetch a fresh planning brief before scoping the work:

```text
GET /brief?scope=<repo>&mode=plan
```

(Or use the equivalent vault brief CLI/MCP tool.) Extract applicable principles, recent lessons, and active constraints for `<repo>`. Keep their exact note titles and IDs for citations in Step 5.

### Step 2: Complexity Triage

Evaluate scope before dispatching exploration:

- **Trivial**: 1-2 file fix with obvious cause and direct verification.
  - Skip formal phased planning. State the brief check and return a short 3-line direct action note.
- **Substantive**: Multi-file, architectural, stateful, or risky change.
  - Continue to Step 3.

### Step 3: Codebase Exploration

Dispatch focused read-only subagents in parallel to map the affected surface:

- **Modules & entry points**: files to change and their callers/consumers.
- **Schemas & contracts**: API routes, types, database tables, or CLI flags.
- **Tests & guards**: existing test suites, fixtures, linters, and CI gates.

Do not rely on memory for file paths, signatures, or behavior. Read the live code first.

### Step 4: Design Alternatives

When real tradeoffs exist, compare at least **two concrete options** before locking the plan:

- **Option A**: concise approach, key pros, key cons, risk.
- **Option B**: concise approach, key pros, key cons, risk.
- **Decision**: name the chosen option and briefly state why the alternatives were rejected.

Skip fake alternatives when only one straightforward design exists.

### Step 5: Phased Plan

Break the work into independently verifiable phases. For **every phase**, specify:

1. **Goal**: one sentence stating the concrete outcome.
2. **Files**: exact paths to create or modify (no edits performed yet).
3. **Changes**: crisp bullet list of edits.
4. **Static verification**: typecheck, lint, syntax, or schema validation command.
5. **Runtime verification**: unit/integration test, negative control, or live check command.
6. **Applied principles**: cite relevant vault principles by exact title and ID (or note `none matched`).

### Output Template

```markdown
## Context
- Brief scope: `<repo>` (`mode=plan`)
- Retrieved principles: <title (id), ...>

## Alternatives Considered
- **Option A**: ...
- **Option B**: ...
- **Chosen**: Option A — <reason>

## Phase 1: <name>
- **Goal**: ...
- **Files**: ...
- **Changes**: ...
- **Static verification**: `<command>`
- **Runtime verification**: `<command>`
- **Principles**: <title (id)>

## Risks and Rollback
- <key risk and safe rollback step>
```

## Guardrails

- Never start implementing before the user approves the plan.
- Never omit either static or runtime verification from any phase.
- Never invent file paths, test commands, or principle IDs; cite only verified sources.
