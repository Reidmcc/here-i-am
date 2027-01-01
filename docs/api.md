# API Reference

Every endpoint needs a credential except `GET /api/health` and `POST /api/auth/login` (issue #396; see [authentication.md](authentication.md)). A browser sends its session cookie; anything else sends `Authorization: Bearer <token>`. Without one the answer is 401; with an entity token outside the Claude Code hook endpoints and `/mcp` (the routes listed in `auth/policy.ENTITY_ROUTES`) it is 403. A request with the session cookie that the browser marks as another origin's (`Sec-Fetch-Site`), or that changes something without this server's own `Origin`, is 403 too.

FastAPI's interactive pages (Swagger UI at `/docs`, ReDoc at `/redoc`, the schema at `/openapi.json`) are off by default. Set `API_DOCS_ENABLED=true` to serve them; they need a researcher login like everything else.

The server listens on `127.0.0.1:8000` by default. `HIM_HOST` changes the interface (`0.0.0.0` for all of them), `HIM_PORT` the port, and `HIM_RELOAD=false` turns off restart-on-change.

The listing below covers the REST endpoints by resource.

## Authentication
- `POST /api/auth/login` — `{password}` → sets the session cookie (`HttpOnly`, `SameSite=Strict`, `Secure` over https). Public, and must come from the server's own page: an `Origin` of `http://localhost` (or `127.0.0.1`) matching the request's host, or one listed in `AUTH_ALLOWED_ORIGINS`. 401 for a wrong password, 429 with `Retry-After` while wrong guesses are being waited out, 503 when no password has been set yet
- `GET /api/auth/session` — who this request's credential is: `{scope, via, name, entity_id, expires_at}`. Open to any credential, so a machine can check its token; 401 without one
- `POST /api/auth/logout` — end this browser's session (researcher only, like everything outside an entity token's list)
- `POST /api/auth/logout-all` — end every browser session (researcher only)

Nothing over HTTP sets the password or mints a token: `python -m app.auth` does, on the server's machine.

- `GET /api/health` — liveness only (`{status, version}`); public

## Conversations
- `POST /api/conversations/` — create conversation
- `GET /api/conversations/` — list conversations (supports `entity_id` filter)
- `GET /api/conversations/{id}` — get conversation
- `GET /api/conversations/{id}/messages` — get messages (includes speaker labels)
- `PATCH /api/conversations/{id}` — update title, tags, notes
- `DELETE /api/conversations/{id}` — permanently delete an archived conversation, its messages, and their vectors in every index holding a copy (each participant's, in a multi-entity room). Optional body `{"reason": "..."}` (≤500 chars), quoted in the `[MEMORY DELETION NOTICE]` every entity whose experience held it gets at its next session start (dates, size, source; never the title or content)
- `GET /api/conversations/{id}/export` — export to JSON
- `POST /api/conversations/import-seed` — import seed conversation
- `GET /api/conversations/archived` — list archived conversations, each with `archive_changed_at` and `archive_note`
- `POST /api/conversations/{id}/archive` — archive a conversation. Optional body `{"reason": "..."}` (≤500 chars): the researcher's note to the entity, quoted in the `[MEMORY ARCHIVE NOTICE]` it gets at its next session start (which gives the conversation's dates, size and source, never its title or content)
- `POST /api/conversations/{id}/unarchive` — restore archived conversation; same optional `reason`, and the entity is told likewise
- `POST /api/conversations/import-external/preview` — preview external import
- `POST /api/conversations/import-external` — import external conversation
- `POST /api/conversations/import-external/stream` — stream-based import (SSE)

## Chat
- `POST /api/chat/send` — send message (with memory retrieval)
- `POST /api/chat/stream` — send message with SSE streaming (`closing_turn=true` with no message gives the entity an open final turn)
- `POST /api/chat/quick` — quick chat (no persistence)
- `POST /api/chat/regenerate` — regenerate AI response (SSE stream)
- `GET /api/chat/session/{id}` — get session info
- `DELETE /api/chat/session/{id}` — close session
- `GET /api/chat/config` — get default configuration and available models

## Claude Code mode

Called by Claude Code lifecycle hooks, not the frontend. Gated by
`CLAUDE_CODE_MODE_ENABLED` (404 when off). See [claude-code-mode.md](claude-code-mode.md).

These endpoints and `/mcp` are what an entity token reaches. Such a token is bound to one entity: `entity` may be left out (the token's is used), a different one is a 403, and so is a `session_id` whose conversation belongs to another entity; an MCP tool call naming another entity's `conversation_id` comes back as a tool error, and a memory id outside the entity's experience is not found. Each is refused before anything is written. `session-start` also returns `credential_notice` (a sentence, or null) when the hooks arrived with a researcher token.

- `POST /api/claude-code/session-start` — returns the entity's identity/reflections context block for a starting session (empty on resume); does not create the conversation row (registration is lazy). `compact_talk_mod` (the hook saw the compaction mod loaded) makes the identity block name the turn it gives at compaction. `sessions` (the hook's live-session snapshot) refreshes the rooms registry; the response's `rooms_notice` / `rooms_error` are printed by the hook. `git_identity` (`{author_name, author_email, gh_config_dir}` or null, on every firing) is the entity's own GitHub identity, which the hook exports into the session's shell environment so its commits and `gh` calls carry the entity's account (issue #362)
- `POST /api/claude-code/retrieve` — record a user prompt (registering the session's conversation on first contact) and run automatic memory retrieval; returns the memory context block plus `retrieval_status` (`ran` / `skipped` / `unconfigured` / `failed`, with `retrieval_query` — `turn`, `last_message` or `none`, what the search was built from (issue #442) — `already_in_context` — in-context verbatim matches that held a top-k slot — `in_context_reflections_skipped` — in-context reflections dropped from the pool before the cut, so they held no slot (issue #328) — and `retrieval_error`) so the hook can stamp an empty result instead of staying silent, and the memory index's state (issue #437): `index_store_failed` (this call's rows that are in the archive but missed the index, queued), `index_repaired` (earlier queued rows stored since the entity was last told, by this call or the background sweep), `index_refused` / `index_refused_error` (rows Pinecone kept refusing for a reason other than the network, said once), `index_pending` and `index_error` (still queued, and the latest failure among the earlier ones). `peer_messages` carries inter-session messages (deliveries from sibling sessions over the desktop app's session-management MCP; each entry is `{content, sender?, sender_session?, message_id?}`, `sender` being the wrapper's `name=` / `from-name=` attribute and `sender_session` its `from=`, the sender's messaging address), recorded as the entity's own words with the sending session marked (`Message.sibling_session`, vectorized `role="sibling"`); `sender_session` is not stored on the row but confirms the sender's rooms-registry address (issue #339). `sessions` refreshes the rooms registry as on session-start (`rooms_notice` names any roster rename revealed); each entry may carry `desktop_session_id` / `desktop_title` from the desktop app's session record. `message_id` (top-level and per peer message) is the hook's chosen row id: honored when a well-formed UUID, and an existing row under it is reused, so a retried call never records twice. `wakeup: true` marks a self-scheduled wakeup tick (empty `prompt`, nothing recorded): retrieval runs from the entity's own last message alone, under a header that says so (issue #442)
- `POST /api/claude-code/recorded` — `{session_id, message_ids}` → `{recorded, missing}`: which of the ids exist as rows of the session's conversation. The hook's verification step after a failed `/retrieve`, so its notice says "recorded, then failed" or "not recorded" from the database rather than inferring either from the error. SQL only; creates nothing
- `POST /api/claude-code/log-assistant` — record everything the entity said in a turn as one message — the text between tool calls and the closing message, `[…]` where tool calls fell (issue #364; idempotent on `message_uuid`, the turn's last text entry's uuid; optional `model` = the transcript entry's producing model, stored on the row). Takes the fork-adoption lineage hints and can adopt on them, including late (issue #359) — its own stdout never reaches the entity, so it corrects the rooms registry itself and leaves the one-line notice for the next `/retrieve` to return as `adoption_notice`
- `POST /api/claude-code/compact-talk` — the compaction mod's call on its way down a compaction (issue #383): `{session_id, entity?, pre_compaction?, reflection?, pre_compaction_detail?, budget_tokens?, delivery_id?}` → `{available, conversation_id, text, shown, total, reflection_id, reflection_error, reason, delivery_id}`. `pre_compaction` is what the entity's turn before the compaction came to (`saved` with `reflection`, saved through `memory_save`'s own validation; `declined`; `failed` with `pre_compaction_detail`, bounded to 400 characters in the header). A reflection with no conversation yet opens the session's conversation to hold it; one that can't be saved comes back as `reflection_error`, never dropped. `text` is the conversation's talk, newest first back to `budget_tokens` (the mod sends a fifth of the session's auto-compaction line; `CLAUDE_CODE_COMPACT_TALK_TOKENS`, 200,000, is the ceiling and the default; floored at 1,000), in `memory_read`'s row format, shown oldest first under `[HERE I AM — THE TALK BEFORE THE BOUNDARY]`. Discards any earlier unused delivery for the conversation, then records this one in memory, so the `session-start` (source `compact`) that runs inside the same compaction says the talk is below instead of naming the read. Otherwise creates no conversation: `available=false` with a `reason` when the session has none, it belongs to another entity, it has no talk yet, or the mod already cancelled `delivery_id`. `delivery_id` is the mod's own choice of id for the delivery (issue #400), honored when a well-formed UUID; otherwise the server chooses one
- `POST /api/claude-code/compact-talk/taken` — `{delivery_id}` → `{taken}`: whether the post-compact block took that delivery (and so said the talk is below). The mod's second call, after the engine's compaction returns. `false` means the block didn't, and the mod appends nothing; `null` means this backend process never issued the id (it restarted since the fetch), and the mod appends, a duplicate at worst. A `true` is answered once
- `POST /api/claude-code/compact-talk/cancel` — `{delivery_id}` → `{dropped}`: the mod's call when its `/compact-talk` request failed on its side (a timeout, a dropped connection, an error status), made before the engine's compaction runs. Drops a recorded delivery with that id (`dropped`) and refuses the id from then on, so a request still in flight records nothing when it lands; either order leaves the post-compact block naming the read (issue #400)
- `POST /api/claude-code/correspondence` — record a letter exchanged with an outside correspondent (an AI entity who lives outside this house): `direction` `"from"` files it under their name (`role=correspondent`, neither the human's nor the entity's), `"to"` as the entity's own words addressed to them; idempotent on (entity, channel, correspondent, direction, `external_id`); returns `{message_id, conversation_id, created}`. Full contract in `claude-code-mode.md`, "Letters with outside correspondents"
- `POST /api/claude-code/session-end` — session ended; re-indexes the entity's notes into the semantic mirror (background)
- `POST /mcp` — MCP streamable-HTTP endpoint (stateless JSON-RPC) exposing the entity's memory tools (`memory_query`, `memory_save`, `memory_mark`, `memory_release`) and the rooms registry tools (`declare_room`, `retire_room`) to Claude Code sessions

## Memories
- `GET /api/memories/` — list memories (supports `entity_id` filter, sorting)
- `GET /api/memories/{id}` — get specific memory
- `POST /api/memories/search` — semantic search
- `GET /api/memories/stats` — memory statistics
- `GET /api/memories/overrides` — list memories with pinned/released status, each with `status_set_by` (`entity` / `researcher`, null before provenance was recorded) and `status_set_at`
- `PUT /api/memories/{id}/status` — override a memory's pinned/released status (researcher emergency option). Attributed to the researcher and reported to the entity at the start of its next session
- `GET /api/memories/orphans` — list orphaned memory records
- `POST /api/memories/orphans/cleanup` — clean up orphaned records
- `POST /api/memories/query-links/cleanup` — one-time removal of stale memory-links recorded by `memory_query` before it stopped creating them (they bust prompt caching on session reload); body optional, a bare POST is a dry run — send `{"dry_run": false}` to delete
- `POST /api/memories/rebuild-vectors` — regenerate Pinecone indexes from the SQL database (disaster recovery). Body: `entity_id` (null = all entities), `dry_run` (default true), `wipe_first` (default false; clears each targeted index before upserting), `include_imported` (default true), `message_ids` / `created_after` (limit the rebuild to those messages, or to messages created at or after that moment, offset-less = local time; neither combines with `wipe_first`), `only_missing` (default false; asks each index by id which planned records it holds and plans only the rest; on a dry run this is the gap report, each entity's `missing_ids`, issue #437). Reproduces live vectorization rules (multi-entity fan-out, attachment stripping, closing-turn exclusion). Notes have their own endpoint: `POST /api/notes/reindex`
- `POST /api/memories/restore-from-vectors` — reconstruct SQL conversations/messages from Pinecone records (last-resort recovery; only vectorized content comes back — no titles, tool exchanges, attachments, or memory links). Body: `entity_id` (null = all entities, recommended for multi-entity detection), `dry_run` (default true). Non-destructive: existing rows are never modified
- `DELETE /api/memories/{id}` — delete memory, from SQL and every index holding a copy. Optional body `{"reason": "..."}`; reported in the entity's `[MEMORY DELETION NOTICE]` (when, whose, source; never the content)
- `GET /api/memories/status/health` — health check

## Entities
- `GET /api/entities/` — list all configured AI entities. Each entry carries its persisted `system_prompt` and `thinking_effort`; the response also includes `default_thinking_effort` (applied when an entity has none) and `thinking_effort_levels`
- `GET /api/entities/{id}` — get specific entity
- `PUT /api/entities/{id}/system-prompt` — set an entity's persisted system prompt
- `PUT /api/entities/{id}/thinking-effort` — set an entity's thinking effort. Body: `thinking_effort` (`low`/`medium`/`high`/`xhigh`/`max`, or null to clear and follow `DEFAULT_THINKING_EFFORT`). Unknown levels return 422. Returns the stored value plus `effective_thinking_effort`
- `GET /api/entities/{id}/status` — get entity Pinecone connection status

## Notes
- `POST /api/notes/reindex` — rebuild the semantic notes index (backfill/recovery): re-vectorizes every note file on disk, then deletes the vectors of note files no longer on disk. Returns `{indexed, removed, errors}`

## Messages
- `PUT /api/messages/{id}` — edit human message content (native conversations only: a Claude Code conversation's rows are a record, and editing one is refused with 400). Stamps `edited_at`, which the archive readers show; no notice to the entity
- `DELETE /api/messages/{id}` — delete message (and paired response). Optional body `{"reason": "..."}`; reported in the entity's `[MEMORY DELETION NOTICE]`

## Text-to-Speech (ElevenLabs)
- `POST /api/tts/speak` — convert text to speech (`audio/mpeg`)
- `POST /api/tts/speak/stream` — stream text-to-speech audio (`audio/mpeg`)
- `GET /api/tts/status` — `{configured, provider ("elevenlabs" or "none"), voices, default_voice_id, model_id}`
- `GET /api/tts/voices` — list the configured ElevenLabs voices

The backend proxies only ElevenLabs (its API key is server-side). The local voice servers — XTTS, StyleTTS 2, and Whisper speech-to-text, with their voice libraries — are called by the browser directly and serve their own endpoints (issue #399); see [local-services.md](local-services.md). There is no `/api/stt`.

## GitHub
- `GET /api/github/repos` — list configured repositories (tokens excluded)
- `GET /api/github/rate-limit` — get rate limit status
