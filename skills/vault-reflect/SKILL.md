---
name: vault-reflect
description: Capture durable lessons at session end or after a user correction. Checks duplicates and routes each finding to a code check, skill update, vault note, or backlog.
---

# Vault Reflect

Capture durable lessons after a session finishes or after a user corrects your work. Keep only knowledge that will help in a different future task.

## When to Use

- At the end of a substantive work session, before closing the session.
- Immediately after a user corrects an approach, assumption, or output.
- After discovering a non-obvious root cause or repeatable procedure.

Do NOT use this skill to log routine status updates, raw transcripts, or one-off task chatter.

## Workflow

### Step 1: Durability Test

Ask one question for each candidate lesson:

> "Would this help in a different future task?"

- **No**: Discard it. Do not write a note.
- **Yes**: Continue to Step 2.

Examples that fail the test: typos, transient network blips, temporary branch names, or one-time formatting tweaks.

### Step 2: Duplicate Check

Search the vault before you write anything. Use the MCP `search` tool or the CLI:

```bash
vault search "<topic or error phrase>"
```

Compare existing hits carefully:

- **Already covered and accurate**: Skip writing. Optionally cite the existing note.
- **Outdated or partially wrong**: Plan to update or supersede the existing note instead of creating a duplicate.
- **Missing**: Continue to Step 3.

### Step 3: 4-Way Routing

Route each durable finding to exactly one destination, evaluated in order:

1. **Structural check (preferred)**
   - If the lesson can be enforced by a linter rule, unit test, type constraint, CI gate, or pre-commit hook, add the check in code and skip writing a prose note.
   - If an existing vault note is now enforced by code, graduate it:
     ```bash
     vault graduate <note_id> --enforced-by <check-ref>
     ```
2. **Skill or playbook update**
   - If the lesson modifies an existing procedure, skill, or runbook, edit that document directly.
   - Do not create a separate vault note that duplicates or contradicts the procedure.
3. **Atomic vault note**
   - If the lesson cannot be enforced in code and does not belong in an existing skill, write one atomic note with MCP `session_insight` or the CLI:
     ```bash
     vault session insight "<summary>" --tags <tag1,tag2>
     ```
   - Follow these format rules:
     - One concept per note.
     - Bullet format, `<= 50` lines total.
     - When triggered by a user correction, include the **verbatim user correction quote**.
     - Attach typed links when relevant: `--resolves`, `--supersedes`, `--contradicts`, or `--applies-to`.
4. **Backlog todo**
   - If the finding is deferred work rather than durable knowledge, file it in the issue tracker or project backlog. Do not store todos in the vault.

## Output Format

Report a short summary after routing:

- **Kept**: destination, title or check ref, and any typed link added.
- **Graduated**: note IDs moved to `--enforced-by` references.
- **Discarded**: count and brief reason (failed durability test or duplicate).

## Guardrails and Anti-Patterns

- Never write a note to patch a defect that a test or linter can prevent permanently.
- Never paraphrase away a user correction; preserve the exact quote.
- Never bundle unrelated lessons into one long note. Split them into atomic items.
- Never create a competing note when `--supersedes` or an in-place skill edit is appropriate.
- Never write credentials, tokens, private paths, or raw customer data into notes.
