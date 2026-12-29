# Record a lesson and check how it performs

The personal Vault has two paths. Use the recorder for a rule you have already checked. Use session review to decide whether an observation should become a rule. The review worker can update the digest using feedback without writing new rules on its own.

## Choose what runs

Use the full [public checkout](../README.md#choose-a-host) on the server and on each computer that uses the CLI. The recorder needs Python 3.10 or later, the `bin` directory and the shared validation code in `brain`. It uses the same connection as `bin/vault doctor`. No separate model subscription or private configuration bundle is required.

| Host | Enable during setup | Disable on a later setup |
| --- | --- | --- |
| Spare PC running Linux or macOS | `sh selfhost/setup.sh --core --hourly-learning` | `sh selfhost/setup.sh --core --no-hourly-learning` |
| Windows PowerShell | `.\selfhost\setup.ps1 -Core -HourlyLearning` | `.\selfhost\setup.ps1 -Core -NoHourlyLearning` |
| Linux VPS using HTTPS | `sh selfhost/setup.sh --tls --hourly-learning` | `sh selfhost/setup.sh --tls --no-hourly-learning` |

Use your current profile when updating. For the viewer, use `--viewer` or `-Viewer`. An unattended install starts with hourly learning off. Repeating setup without a learning switch preserves the setting. For an existing Compose installation, set `VAULT_LEARNING_ENABLED=1` or `0` in `selfhost/.env` and [recreate the service with the same profile](../README.md#back-up-and-update). A shell variable with that name takes precedence in Compose.

The scheduler runs in the Vault worker. It starts after the API is ready, checks the last successful pass, and processes closed sessions when an hour has passed. It can catch up after downtime. The first pass includes older closed sessions. An interrupted pass can safely revisit a batch. A second worker cannot count the same vote twice. No OS task, client hook or external service is installed. Disabling the timer leaves previous decisions in place and still allows a manual run.

Run `python3 bin/vault learning status` to check the timer, session counts and this device's queue. On Windows use `python` in place of `python3`. The timestamps are Unix seconds. `last_hourly` reports the last scheduled pass. `last_completed` also counts manual runs. Check the worker logs if `hourly_status` stays at `awaiting-first-run` after startup or becomes `overdue` more than 65 minutes after a scheduled pass.

Use `python3 bin/vault learning run` to retry this device's pending lessons and perform one server audit. A busy response means a pass is already running. A manual run cannot hide an overdue timer.

## Save a checked rule

The following example creates a real note. Use a test Vault or replace the fields with your own reviewed evidence. Store the JSON in a file outside the checkout.

```json
{
  "problem": "The atlas import silently removed the last row.",
  "rule": "Compare input and output counts before publishing the atlas.",
  "polarity": "worked",
  "evidence_kind": "test",
  "evidence": "The river atlas fixture kept all 42 entries."
}
```

On Linux or macOS, use standard input.

```sh
python3 bin/vault learning record < "$HOME/lesson.json"
```

On Windows, use UTF-8 for non-ASCII text.

```powershell
$OutputEncoding = [System.Text.UTF8Encoding]::new($false)
Get-Content -Raw -Encoding UTF8 "$HOME\lesson.json" | python bin/vault learning record
```

Use `worked` for a successful practice and `failed-path` for a failure you want to avoid. Describe the problem and rule in at least 24 characters each. Give at least 16 characters of evidence. The supported kinds are `test`, `error`, `user-confirm`, `path` (project relative), `commit` (7–12 hexadecimal characters and an observation), and `url` (HTTPS without credentials or parameters). The recorder checks the structure and delivery. You are responsible for the accuracy of the observation. It never runs a submitted command, opens an evidence file, or fetches the evidence URL.

A confirmed response means the Vault returned the same session, artifact, tags and six-line body. The ingestion worker then indexes the note. If review mode is on, approve the note in the viewer before using the digest. The same rule with different evidence is a conflict. Review it before submitting a changed rule.

For a device-only rule, add `--local-only` to the record command. Read those entries with `python3 bin/vault learning local`. The local list is intentionally separate from shared search, reviews and the digest.

## Give feedback during a session

1. Run `python3 bin/vault session start --source demo-client`. Save the printed session ID.
2. After indexing, run `python3 bin/vault search "atlas counts" --json`. Use the returned `recall_event_id` and the `note_id` of the result you actually used. If your client does not show the event, check `python3 bin/vault ledger session`.
3. Run `python3 bin/vault learning feedback --session SESSION_ID --event EVENT_NUMBER --note NOTE_ID --helped`. Replace the capitalized values. Use `--hurt` if the advice caused a problem. Leave unused results unrated. The server checks the session, search event, note and visibility before recording a rating. An identical retry returns the existing outcome.
4. Run `python3 bin/vault session end --summary "The atlas import failed because a column was missing. The header check caught all three missing columns."` after a real observation. You can also record a lesson insight before closing. Use the usual session command with `--kind lesson`.

After a manual or scheduled pass, `python3 bin/vault learning reviews` lists session IDs, the reason for review and feedback status. Use `--limit` and `--offset` to page through the list. Inspect one source privately with `python3 bin/vault session show --session SESSION_ID`.

## Decide whether to promote a rule

An approval requires matching feedback and an exact excerpt from the original summary or a labelled lesson insight. An edited source needs a fresh audit. For the example above, put this JSON outside the checkout in `review.json`.

```json
{
  "problem": "The table importer accepted a missing column.",
  "rule": "Check the header against the required columns before import.",
  "polarity": "failed-path",
  "evidence_kind": "session",
  "evidence": "The header check caught all three missing columns."
}
```

Run `python3 bin/vault learning approve SESSION_ID < "$HOME/review.json"` using the session ID from the review list. On Windows pipe the file as in the recording example. To close the review without a rule, use `python3 bin/vault learning dismiss SESSION_ID`. If feedback is missing or conflicts, no credit is inferred. A failed path cannot become a success through approval. The normal viewer approval policy still applies after this step.

Run `python3 bin/vault learning digest` or call the MCP tool `learning_digest`. Rules are ranked by the number of distinct sessions that found them helpful. Negative feedback withholds the affected rule from the digest. It does not delete the source note or remove it from ordinary search. Only reviewed, active records belong in the digest. Existing informal patterns stay separate. The MCP tool `record_verified_lesson` accepts the same five fields as the manual record example and checks the receipt online. Use the CLI if you need an offline queue.

## Privacy and recovery

- Use the personal feature only with a Vault you control. Everyone with access to a personal Vault can read its contents. Organization mode retains its existing access rules and does not run the personal worker.
- The audit reads closed summaries, explicit lesson insights, search result IDs and outcomes. It does not load chat transcripts, local paths, provider settings or an agent's instructions. It stores decisions, fingerprints and vote references in the Vault database. It does not send your sessions to an outside reviewer.
- Mark a session with `--topics no-learn` when closing to exclude it from learning. This does not erase content you already saved. The input checks reject common credential patterns, email addresses, personal paths and restricted labels. Remove names and sensitive information yourself before saving. Pattern checks cannot identify everything.
- The CLI stores records in `~/.local/share/neural-vault/learning/recorder.sqlite3` on the device. Protect this plaintext file like your Vault data. The queue is tied to the configured URL and account token. It stores neither the token nor a copy of your configuration. Changing either leaves old pending records on the original device, separate from the new target.
- On a network failure, restore access to the original target and run `python3 bin/vault learning retry` on the same device. A server cannot read a disconnected device's queue. If ingestion failed after receipt, submit the identical record again to restore the job. Never delete the database to clear an error.
