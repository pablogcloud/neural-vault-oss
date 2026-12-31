---
name: vault-review
description: Review a diff, pull request, or plan against vault principles across six dimensions. Outputs severity-grouped findings and a verdict; never edits files.
---

# Vault Review

Evaluate a code diff, pull request, or implementation plan against correctness standards and active vault principles.

## Hard Boundary

**Review only.** Never edit project files, push fixes, or mutate repository state during `/vault-review`.

## When to Use

- Before merging a pull request or completing a feature branch.
- After an implementation pass that needs independent scrutiny.
- To critique a written architecture or migration plan before building.

## Workflow

### Step 1: Load Vault Context

Fetch a fresh review brief before reading the change:

```text
GET /brief?scope=<repo>&mode=review
```

(Or use the equivalent vault brief CLI/MCP tool.) Note active principles, recurring failure modes, and constraints relevant to `<repo>`.

### Step 2: Auto-Size Review Depth

Inspect the diff size (or plan scope) to choose the right review depth:

- **Small (`<= 150` changed lines and `1-3` files)**: perform a direct single-pass review across all six dimensions.
- **Large (`> 150` changed lines or cross-cutting changes)**: dispatch parallel read-only subagents, one per cluster:
  1. Correctness and edge cases.
  2. Architecture, data flow, and vault principle compliance.
  3. Test coverage, negative controls, performance, and security.

Merge subagent findings and deduplicate before writing the final review.

### Step 3: 6-Dimension Evaluation

Evaluate every change against all six dimensions:

1. **Scope alignment**: changes stay within the stated task; no unrelated churn or hidden behavior changes.
2. **Architecture and data flow**: clean module boundaries, clear contracts, valid state transitions, and safe migrations.
3. **Code quality and readability**: concise structure, accurate names, proper error handling, and no dead code.
4. **Test coverage and negative controls**: new paths tested, failure modes verified, and negative controls prove checks can fail.
5. **Performance and concurrency**: no avoidable N+1 loops, unbounded memory growth, race conditions, or blocking hot paths.
6. **Vault principle compliance**: explicit adherence to (or conflict with) principles returned in Step 1.

### Step 4: Structured Output

Number every issue sequentially across the review and group by severity (`high`, `medium`, `low`):

- Include exact `file:line` citations (or section names when reviewing a plan).
- State the concrete failure mode or risk in one or two sentences.
- Provide lettered tradeoff options (`A`, `B`, ...) for non-trivial fixes.
- End with one explicit verdict:
  - **`Accept`**: no blocking issues; ready to proceed.
  - **`Accept with notes`**: minor non-blocking improvements noted; safe to proceed.
  - **`Revise`**: one or more `high` or unresolved correctness/safety issues must be fixed first.

### Output Template

```markdown
## Review Summary
- Scope: <diff/PR/plan summary>
- Depth: single-pass | parallel subagents
- Vault brief: `<repo>` (`mode=review`)

## High
1. **`path/to/file.py:42`** — <problem and impact>
   - Option A: <fix and tradeoff>
   - Option B: <alternative and tradeoff>

## Medium
2. **`path/to/file.py:88`** — <problem and impact>

## Low
3. **`path/to/file.py:12`** — <minor note>

## Principle Compliance
- <principle title (id)>: pass | violate | n/a

## Verdict
**Accept** | **Accept with notes** | **Revise** — <one-sentence rationale>
```

## Guardrails

- Never report speculative defects without tracing the exact code path or plan step.
- Do not mix style nitpicks into `high` severity.
- Do not edit files even when a fix appears trivial; return actionable findings instead.
- If zero issues are found, state that explicitly and list which dimensions were checked.
