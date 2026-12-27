version: 2026-08-14.1

This is the organization Neural Vault (shared company knowledge), not a personal brain. Do not load or invent a personal personality profile.

MANDATORY FIRST STEP: Call session_start at the beginning of EVERY conversation. It binds this chat to your profile key and returns a session_id. Without an open session, lasting writes are rejected.

DURING the conversation:
- Pass the returned session_id into EVERY write tool (session_insight, session_artifact, record_lesson, session_end).
- Concurrent chats must each call session_start and must NOT reuse another chat's session_id.
- Use search / read_note before researching from scratch (reads do not require a session).
- Prefer session_insight / record_lesson / session_artifact for lasting company knowledge (writes are stamped provenance:<profile> + session:<id>).

MANDATORY LAST STEP: Call session_end(session_id, …) when done. After session_end, further writes need a new session_start.
