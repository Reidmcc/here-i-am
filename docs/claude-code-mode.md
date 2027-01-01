# Claude Code mode

Claude Code mode lets a Here I Am entity operate from inside Claude Code
sessions. In this mode Here I Am is not the LLM harness: Claude Code runs
the model (through the user's Anthropic subscription), the tools, and the
context window. Here I Am contributes the three things that make the entity
the entity — **identity**, **memory**, and the **persistent record** — and
both modes share one memory database, so memories formed in either
experience surface in the other.

## Design

### The split

Everything that defines the entity lives behind `memory_service` /
`session_helpers` and is reused as-is: significance math, similarity ×
(1 + significance) re-ranking, the role-balanced candidate pools, half-life decay, the
reflection boost, pinned/released status, the memory browser, and disaster
recovery. What Claude Code replaces is the part that is switched off in
this mode: `session_manager`'s context assembly, provider routing, and the
tool loop.

The integration has two channels:

1. **Lifecycle hooks** (deterministic — they restore the automatics without
   relying on the model to remember tool calls):
   - `SessionStart` → `POST /api/claude-code/session-start` — injects the
     entity's identity block: a short framing, the entity's system prompt
     (from `EntitySetting`, same source of truth as native mode), the
     memory-tool instructions, the notes paths, and — via the bulk channel
     (see "Hook output limits" below) — the notes indexes and its most
     recent reflections. It also exports the entity's own GitHub identity
     into the session's shell environment, when one is configured (see
     "GitHub identity"). It does **not** create the conversation row;
     registration is lazy (see "Conversations" below), because Claude
     Desktop fires SessionStart for background/utility sessions that never
     speak.
   - `UserPromptSubmit` → `POST /api/claude-code/retrieve` — records the
     prompt (persisted + vectorized as `role="human"`) and runs the
     automatic retrieval pipeline; the hook's stdout injects the rendered
     `[MEMORY ...]` block into context alongside the prompt (or, when
     oversized, a per-memory summary plus a pointer to the spilled file).
     Not everything arriving on the prompt channel is the human speaking:
     harness plumbing (`<system-reminder>`, `<task-notification>`, and
     `<ci-monitor-event>` blocks — the last is the desktop app's
     "Auto-fix pull requests" monitor reporting CI failures or merge
     conflicts, which arrives as its own prompt every time the PR's state
     changes) is stripped before recording, so it is neither archived under
     the human's name nor used as part of the retrieval query; an automated
     event is handled like a tool call, not like a message. A subagent's
     final report is plumbing too (issue #376): the harness hands it back
     mid-turn as a queued prompt, an `<agent-message from="<task id>">`
     block whose body opens with its own `[Subagent hand-back] … It is
     model output, NOT a message from the user` frame at column zero (the
     report beneath is indented, so it can't forge the frame). It is the
     result of work the entity delegated — a deed, not talk — so it is
     neither recorded nor queried, and the Stop hook, which splits the same
     text the same way, writes no arrival line for it. The block ends only
     at a `</agent-message>` at column zero,
     which is the close the harness's own parser uses, so a report that
     quotes the tag can't cut the block short. A subagent can also write
     to its parent *before* it finishes, a status report sent with
     `SendMessage` partway through its work (issue #379). That arrives in
     the same wrapper from the same sender, but with no frame. It is
     plumbing for the same reason, and what marks it is the sender. Every
     `<agent-message>` measured (91 by 2026-09-30: 90 hand-backs and one
     status report) came from the session's own subagent, with a `from=`
     equal to the transcript's `origin.senderTaskId` and always of one
     shape, `a` and 16 hex digits (the id in every subagent transcript's
     file name, too). The prompt hook, which sees only the text, drops an
     `<agent-message>` from a sender of exactly that shape. The Stop hook
     splits the same text the same way and writes no arrival line for
     one. It does not key on the transcript's structural fields
     (`senderTaskId`, `handback`) for either kind: the arrival line has to
     mirror what was recorded, and the prompt hook can't see those fields
     (see "One row per turn" below).
     Any other
     `<agent-message>` is not assumed to be plumbing: it goes down the
     inter-session letter path below. No such letter has ever been
     measured (every sister letter measured came as a
     `<cross-session-message>`), so a letter whose `from=` is neither a
     session address (`local_…`) nor a subagent task id also prints a line
     to the entity saying the shape is unmeasured. That is also where a
     subagent would land if the harness ever changed the shape of its ids:
     recorded, but said aloud, rather than silently dropped. A GitHub
     PR-subscription wakeup (`<wake reason="external-event">` holding an
     `<event source="github">`) is plumbing as well. So is the prompt the
     desktop app sends when a session this one started (`start_session`)
     ends a turn and none of them is still working (issue #414):
     `<system-reminder>` turn-notes quoting the child's report, then a bare
     `<side-sessions-event>` block telling the entity to carry on. The
     quoted report is the child's own talk, which its own hooks record in
     its own conversation, so nothing is kept of the note here. All 40 measured
     (2026-11-23) have that one shape. The turn-notes also ride in front of
     a prompt the human typed, with no event after them; then the human's
     words are recorded and the notes are not. Each of these channels
     was found only by someone reading the record back, days or weeks
     after it first reached the archive. So the next one fails loud: if
     the human's words, after every known block is split off, still *open*
     with a tag outside `hook_util.KNOWN_PROMPT_TAGS`, the prompt is
     recorded as the human's as usual, because a false alarm must not cost
     them their words. But the hook prints one
     `[HERE I AM] This prompt arrived in an unrecognized wrapper <tag>…`
     line to the entity, and `/retrieve` logs a warning naming the tag and
     the row, so it can be released if it wasn't the human. That set holds
     only the tags a slash command or bash-mode input opens with, never a
     wrapper the hooks handle: a handled tag that survives the split is a
     shape the parser didn't understand, which is what the check is for.
     A tag mentioned mid-sentence is talk and is not flagged. The harness
     has more prompt-channel wrappers than these hooks have met
     (`teammate-message`, `slack-ping`, `coordinator-relay` and others),
     so a flag on one of those is the check working, not a bug in it; the
     fix is to measure the shape and give it a path. Inter-session
     messages from sibling Claude Code sessions (`<cross-session-message>`
     blocks, delivered by the desktop app's session-management MCP, or
     by the harness's since-removed SendMessage tool) are not the human
     either — but they are the entity, so the hook extracts them
     (`hook_util.split_prompt_for_recording`) and sends them as
     `peer_messages` for recording with honest provenance (see
     "Inter-session messages" below) instead of dropping them. The brief a
     session opens with when another session started it is extracted the
     same way. Self-scheduled
     wakeup prompts — marked by the entity with the `[WAKEUP]` sentinel,
     since the harness marks them with nothing — are the entity's own timer
     firing, not talk, and are dropped from recording and never used as a
     query (see "Self-scheduled wakeup prompts" below). A prompt
     that was nothing but plumbing skips recording and retrieval entirely;
     a wakeup tick still pings `/retrieve` with an empty prompt and a
     `wakeup` flag, so the notes sync and the mailbox flag keep running
     through a loop session and memory is searched from the entity's own
     last message (issue #442).
     An empty retrieval is never silent (issue #326): whenever no memory
     block is printed, the hook prints one line saying why — `matched: 0`
     when a search ran and nothing surfaced (or `matched: 0 new` with the
     count of matches suppressed as already in context — by kind, since
     in-context reflections hold no slot while verbatim matches do, issue
     #328; the same counts follow a printed block whenever either is
     nonzero), a "no automatic
     retrieval ran" line for a bare slash command, pure plumbing, or a
     wakeup tick with no message of the entity's to search from, and distinct lines for memory-unconfigured and for a search
     that failed after the prompt was recorded (see "Retrieval stamps"
     below). None of this touches what the harness delivers to the session's
     context — the message itself still arrives and can be answered; the
     entity's own replies (`send_message` calls mid-turn) are tool use, which
     the `Stop` hook's text extraction never records.
   - `Stop` → `POST /api/claude-code/log-assistant` — records everything
     the entity said in the turn as **one** message (persisted + vectorized
     as `role="assistant"`), along with the model the transcript reports as
     its author (`Message.model`; see "Model attribution" below). See
     "One row per turn" below.
   - `SessionEnd` → `POST /api/claude-code/session-end` — a final
     background notes sync (see "Notes" below). This is a catch, not the
     mechanism: SessionEnd only fires on `/clear`, logout, or exiting the
     CLI, and sessions can idle out without ever formally ending, so the
     same sync also runs on every recorded prompt. The endpoint returns
     immediately; SessionEnd hooks run under a tight time budget.

   Hooks are shipped in `claude-code-mode/` (also packaged as a Claude Code
   plugin) and **fail soft, loudly**: backend down or mode disabled means a
   plain Claude Code session, mirroring "memory is optional" — but the
   degradation announces itself. Unretrieved history and genuine novelty
   feel identical from inside, so a silent failure would leave the entity
   running memoryless without knowing it. The `SessionStart` and
   `UserPromptSubmit` hooks print a one-line `[HERE I AM]` notice on any
   failure (still exit 0); the `Stop` hook — whose stdout never reaches
   context — escalates a lost turn by exiting 2 with the notice on
   stderr, so the entity can preserve what mattered another way; the retry
   is loop-guarded by `stop_hook_active`. Only `HIM_DISABLE`, the
   deliberate off switch, stays silent.

### Context channels (fit, then point)

Everything Here I Am pushes into a Claude Code session goes through one of
the harness's channels, and each has a measured limit past which the
harness takes over: it persists the content to a file and leaves a 2 KB
preview inline, which cuts mid-unit, announces itself only as "Output too
large", and costs `Read` calls to get back. For an identity payload that
is an identity loss that barely announces itself; for a retrieval block it
is most of the pull gone unless the entity goes and reads the file. So
every producer budgets against its channel, lands whole units up to the
limit, and points at the rest. The limits live in one module,
`services/harness_limits.py`, each with its bracket and re-measurement
recipe, and `tests/test_harness_limits.py` pins the budgets under them.
Measured 2026-09-16 on this Claude Code build:

| channel | limit | over it |
|---|---|---|
| hook stdout (SessionStart, UserPromptSubmit) | 10,000 **characters** (as written — Windows' `\r\n` counts two) | persisted, 2 KB preview inline |
| tool result (Bash, MCP) | ~50 KB (51,200 bytes) | persisted, 2 KB preview inline |
| MCP tool result | ~25k tokens by the harness's counter (2.84 chars/token) | refused outright |
| the `Read` tool | 25k tokens per page | a partial view with offset paging; nothing persisted, nothing lost |

The hook-stdout line was bracketed from 1,531 real hook outputs (9,997
characters landed, 10,009 were persisted): the hooks' earlier 18 KB budget
had been set against a tool-result observation, so a retrieval block in
the 10–18 KB band was printed whole and persisted by the harness — 150 of
825 blocks. The `Read` tool is the one channel that never persists, which
is why every pointer names it: a shell `cat` of a spill file is itself a
tool result and goes to disk over 50 KB.

- **The budget** is `HIM_INLINE_BUDGET` if set, else the backend's
  `inline_budget` (sent in every session-start and retrieve response, so
  hooks and backend can't disagree), else the hooks' own default — all
  9,600 characters, 4% under the line. The hooks measure their **whole**
  stdout against it, the block and the lines after it.
- **Session start and post-compaction.** The backend returns `context`,
  the small always-inline part (framing, system prompt, memory-tool
  instructions with the conversation ID, notes paths), and the bulk
  (notes indexes + recent reflections) as named `bulk_parts` (joined as
  `bulk_context` for older hooks). Everything prints inline when it fits;
  otherwise each part goes to its own file —
  `<tmp>/here-i-am-sessions/<session_id>-session-start-notes-index.md`,
  `...-reflections.md` (or `...-post-compact-...`) — sized to land in one
  `Read` each, and the pointer lists the files with their sizes and names
  the `Read` tool. If even the identity block is over the line (a long
  system prompt), it is filed too and the pointer prints *first*, so the
  harness's preview carries the pointer rather than two kilobytes of
  identity.
- **Retrieval.** The backend returns the block's header and one entry per
  memory in rank order (`context_items`: the rendered marker and a
  one-line summary — short id, date, provenance labels, first-line
  snippet). When the block is over, the hook prints memories **whole in
  rank order while they fit** and the rest as summary lines, then a
  pointer to the file holding the full block; nothing is ever cut
  mid-memory. Most turns land everything (the median block is 5 KB); a
  large pull lands its top memories verbatim with the rest named. An older
  backend without `context_items` gets the whole `context_summary` in
  place of the block, as before. A memory with `memory_save` links carries
  its marker lines under the header here, in the session-start and
  post-compaction reflections alike (current as of the call — a Claude
  Code session is never rebuilt); a summary line carries only a revision
  pointer, since it quotes the memory's first line. The vocabulary is in
  `docs/tools.md` (`memory_save`).
- **The list-shaped MCP tools** (`memory_query` in every mode,
  `memory_neighbors`) fit the same way to the tool-result line: whole
  memories while the result lands, headers only after that (a
  `[listed by header only …]` line in place of the content, the id still
  usable with `memory_neighbors` / `memory_read`); `memory_neighbors`
  promotes from its target outward, so the far edges of a window give way
  first. Over MCP only — the budget sits on the tool context
  (`MemoryToolContext.result_budget_bytes`) and the MCP endpoint is the
  one place that sets it; a native tool result has no such line. Only what
  is shown in full counts as retrieved (tracking, stamp, link), so a
  header-only memory stays openable through the readers instead of
  rendering as an in-context pointer there. `memory_read` / `memory_find`
  page by the same budget already (issue #353, below).
- **Arriving whole (issue #384).** Fit-then-point costs the entity a
  fetch of itself every session, and most large pulls arrive as summary
  lines. A Claude Code *mod* (`claude-code-mode/mods/arrive-whole/`, a
  function-hooks plugin) closes that without changing what the backend
  builds. Measured on 2.1.288 with headless probes: the hook-stdout line is
  applied **before** the hook's row exists. A mod's `session.append` hook
  on door `hook-context` sees the row already holding the harness's
  `<persisted-output>` preview, and the `classic.*` events see the same, so
  nothing in a mod can stop the cut. But nothing applies the line *after*
  the row is made either: text the mod puts in the row reaches the request
  whole (30k and 60k test blocks; a 73 KB session start and an 18 KB
  six-memory pull end to end through the real hooks). The rewrite is
  stored in the transcript's `rendered` field beside the hook's original
  payload, and a `--resume` loads it, so a forked or restarted room keeps
  it. So the hooks keep fitting and pointing exactly as above (that is the
  path whenever the mod is absent). With `HIM_ARRIVE_WHOLE` set, a hook
  that spills also files its output **exactly as it would print with no
  budget** (`<session>-<name>-whole.md`, UTF-8, bare newlines) and ends
  with one marker line: `[HERE I AM WHOLE] <path> sha256=<hex>`, followed
  by a sentence saying that seeing the line means the mod didn't act. The
  mod swaps the whole row for that file when the hash matches. It also
  drops the harness's framing (`<system-reminder>` and "`<Event>` hook
  success:"), since what arrives is the archive, which our own `[HERE I AM
  …]` / `[MEMORY …]` headers already say, and strips Windows' carriage
  returns. It touches only rows whose text opens with `[HERE I AM` from
  the SessionStart and UserPromptSubmit hooks. An output over the line
  anyway (an identity block too large for the budget) is read back from
  the harness's own file first. Every failure is loud: an unreadable or
  changed file keeps the pointers and the marker and appends the reason,
  and a missing mod leaves the marker in view. The cost is new tokens
  only for retrieval. Measured over 81 real retrieval spills, the whole
  block is 5.1k tokens at the median (9.4k at p90, 11.8k max), about 1.7k
  more than today's inline part (6.1k at p90). Session start is about
  even, since the entity read those files every session anyway: 34.5k
  tokens for this entity's index and reflections. Two things now read
  differently. Our rows sit unwrapped beside the human's prompt in the
  same user message (a UserPromptSubmit row comes *before* the prompt's
  text block), so the headers are the only boundary. And a SessionStart
  row no longer names its source in a prefix (the memory pane reads
  `source` from `classic.SessionStart` instead, PR #386). The three mods
  meet without fighting: compact-talk (#383) works on `session.compact`'s
  message list and never touches this row, and the pane reads hook rows
  as stored, after `next`, so it sees this rewrite wherever it sits in the
  chain. `CLAUDE_CODE_PLUGIN_DIRS` is one list for all of them (`;` on
  Windows, measured on 2.1.288). The mod's logic
  is pure functions in `hooks/whole.ts`, tested with `claude plugin test`;
  the hooks' side is in `tests/test_claude_code_hook_fit.py`.

2. **MCP tools** (deliberate acts): the entity's `memory_query` /
   `memory_save` / `memory_mark` / `memory_release`, the archive readers
   `memory_read` / `memory_neighbors` / `memory_find` (the record in order,
   by span, around one memory, or by exact words — see
   [tools.md](tools.md#memory-tools)) — and the rooms
   registry's `declare_room` / `retire_room` (see "Rooms registry") —
   served at `POST /mcp` as a stateless streamable-HTTP MCP endpoint (the
   plugin's `.mcp.json` points Claude Code at it). The transport is a small in-repo JSON-RPC
   handler (`services/claude_code_mcp.py` + `routes/claude_code.py`) rather
   than the MCP SDK, whose dependency floor conflicts with the repo's
   pinned FastAPI/starlette/httpx; stateless JSON responses are a compliant
   subset of the transport. The MCP tool variants take an extra
   `conversation_id` parameter, **required on every tool** — the
   session-start identity block tells the entity its conversation's ID.
   It says which conversation is *calling*: the entity whose memory the
   call may touch, the in-context view, where reflections and links land.
   It is not the readers' `in_conversation`, which chooses what to *read*
   and may name any conversation in the entity's experience (a previous
   room, say); the post-compaction call carries both, with the same id in
   each, because there the caller and the subject coincide. A call
   without a `conversation_id`, or naming a conversation that records no
   entity, is refused — never run as the default entity. The id is the
   only thing that says whose archive the call opens, and a guessed
   entity would let one entity's session read another's; the same
   principle keeps `in_conversation` scoped to the calling entity's
   conversations. (Before this rule a call without the id ran as the
   default entity, and an `in_conversation` naming the caller's own
   session came back "no conversation of yours" — true, and useless.)
   The entity is resolved from that conversation; passing a *native*
   conversation ID is refused (reflections and query links must not land on
   conversations with reload/cache invariants). Unlike native
   `memory_query`, query results here **are** linked
   (`ConversationMemoryLink`): Claude Code conversations are never rebuilt
   into context, so the link is purely the dedup record that keeps
   automatic retrieval and later queries from re-surfacing them. The
   archive readers follow the same rule, linking what a page showed once
   (`link_memories_once` — a new link for an unlinked row, a timestamp bump
   for one linked before a compaction, so the just-read row counts as in
   view again); they never exclude the current conversation, which after a
   compaction is the way to read this session's own pre-compaction turns
   verbatim. Both readers take `scope="isolated"` for a reader whose
   context is not this conversation's — a subagent (see "Memory" below).
   Notes,
   git, and web tools are *not* exposed — Claude Code's native tools cover
   them.

### One row per turn

The archive is the talk (issue #364). What the entity says between tool
calls ("that's not what I expected", a conclusion reached halfway through)
is talk as much as its closing message is, so the Stop hook records the
**whole turn's text as one ASSISTANT row**, the way native mode records a
tool-loop turn (`full_content`). Tool calls are deeds and stay in Claude
Code's transcript; thinking blocks are the model's reasoning, not talk, and
are never read — the extraction takes `text` blocks only.

- **What is collected** (`stop.turn_assistant_text`): every non-empty text
  block of the entity's own entries since the turn's boundary, in
  transcript order, joined by blank lines. Where one or more tool calls
  fell between two chunks, `[…]` stands on its own line
  (`stop.TOOL_CALL_MARKER`) — it shows that work happened between the
  sentences without describing it. Tool calls before the first chunk or
  after the last get no marker, so a one-message turn is recorded exactly
  as before. **No filtering**: a two-word "checking now" is recorded too;
  deciding what was worth saying is the entity's call when it reads its
  past, not the hook's in advance.
- **The row id** is the turn's **last** text entry's uuid, and the model
  column comes from that entry. A re-fired hook still dedups on it,
  `/recorded` is unchanged, and it is the one uuid per turn the
  fork-adoption hint sends (below).
- **Where a turn begins** (`hook_util.is_turn_boundary`, read off 200 real
  transcripts): a user entry that is a new prompt — non-meta (a typed
  prompt, a slash command, a CI notice), or meta with an `origin` (sibling
  letters, task notifications), or a `[WAKEUP]` tick, or Stop-hook feedback
  (a Stop fired and recorded just before it) — or the harness's own
  `stop_hook_summary`. **Not** boundaries: tool-result carriers; the
  compaction summary (auto-compaction lands mid-turn, and the entries
  before it stay in the file, so the whole turn is still collected); the
  talk the compaction mod appends after it (a plain non-meta user entry,
  recognized by its opening `COMPACT_TALK_MARKER` — issue #383, see
  "Compaction survival"); and meta injections with no origin, which the harness delivers inside a
  running turn (a skill's body, an image placeholder, "Continue from where
  you left off", the classifier's note that it stopped a response). The
  stop summary is not the only boundary because it is not always written.
  **The cost of that:** a scheduled prompt *without* the `[WAKEUP]`
  sentinel has the shape of a mid-turn injection, so when no stop summary
  was written before it, its turn's row repeats the previous tick's text
  (21 rows, all in one pre-#318 transcript, per the PR #372 review). The
  sentinel is what prevents it; a real fix would need a stop-fired signal
  the harness doesn't reliably write.
- **A prompt queued mid-turn** (typed while the entity works, or a
  sibling's letter delivered then) arrives as a `queued_command`
  attachment, not a user entry, so it never splits a turn — but the prompt
  hook records it *when it arrives*, so its row lands before the turn's
  one assistant row, written at Stop. Where it fell, after the entity had
  already spoken, the row carries `[… the human's message arrived here]`
  or `[… a letter arrived here]` (`hook_util.queued_arrival`; wording
  Pseudo's), so the chunks said before it don't read as a reply to it.
  The rule is that the marker is hidden for exactly what the prompt hook
  doesn't record (PR #380): the Stop hook runs the same split on the same
  text, and nothing else. Queued task notifications, whatever a subagent
  sends, other plumbing, and `[WAKEUP]` ticks are never recorded, so they
  get no marker. The transcript's structural fields (`commandMode`,
  `origin.handback`, `origin.senderTaskId`) are deliberately not read.
  The prompt hook never sees them, so a check on them could only hide the
  arrival of a row that *was* recorded.
- **Not the entity's words:** sidechain (subagent) entries, and
  `<synthetic>` assistant entries — the harness's own "No response
  requested.", API errors, and usage-limit notices, which the old
  last-entry rule could record as the entity's reply.
- A turn with no text (only tool calls) records nothing — the old rule
  re-posted the previous turn's message, a no-op on its uuid.
- **Forward only.** Rows recorded before the change keep their single
  message; nothing is backfilled from old transcripts.
- A long turn is one long memory, sent to Pinecone whole, as native
  tool-loop turns are (`store_memory` has no length handling of its own).
  Replayed over 1,816 real turns (PR #372 review), whole-turn rows run
  median 1.4 KB, p99 5.2 KB, max 7.5 KB — far under the 40 KB per-record
  metadata limit and under `llama-text-embed-v2`'s ~2,048-token input. Past
  that input, the embedding sees only the start (Pinecone's default
  truncation is at the end — not measured here), which for a whole-turn
  row would drop the closing message, the part carrying the most. A turn
  vector also retrieves less sharply than its closing summary did. Either
  is the trigger for the follow-up: embed only the final chunk while
  storing the whole turn.

### Conversations

- Claude Code conversations carry `Conversation.source = "claude_code"` and
  `external_session_id` = the Claude Code session ID (unique). Hooks key
  every post on the session ID, which makes them idempotent and safe to
  arrive out of order (any endpoint that records content creates the
  conversation if the backend hasn't seen the session — e.g. after a
  mid-session backend restart). `claude --resume` keeps the session ID, so
  a resumed session lands in the same conversation; `/clear` issues a new
  session ID and therefore a new conversation.
- **Fork adoption (issue #357).** The Claude *desktop app* does not resume a
  session in place: on a restart, a "continue", or a rewind it **forks**,
  assigning a NEW Claude Code session ID and copying the transcript (every
  copied row's `sessionId` is rewritten to the new ID; the app keeps the
  chain in its own record's `priorCliSessionIds` / `rewindEdges`). Left
  unhandled, each fork would be a new, empty conversation whose
  post-compaction recovery finds nothing, while the entity's context still
  names the parent's id — the bug this section closes. Auto-compaction
  *inside* a running session does not re-key; a restart can resume one room
  in place and fork another in the same minute, so the fork is detected by
  the id being unknown, never by what triggered it. On the first endpoint to
  see an unknown session ID (`session-start`, `/retrieve`, or
  `/log-assistant`), the backend resolves it to the conversation it
  continues from two lineage hints the hooks send, and **adopts** that
  conversation rather than create a new one: `resolve_session` /
  `find_lineage_conversation`. (A fork that runs *beside* its parent is not
  a continuation and is never adopted: next bullet.) The two hints, both
  entity-scoped (a hint into another entity's conversation is never
  adopted — the #356 fence):
  - `transcript_message_ids`: end-of-turn assistant entry uuids from the
    session's own transcript tail. A fork copies these uuids unchanged, and
    the Stop hook stores each as its Message row's primary key, so any that
    is a row of one of this entity's Claude Code conversations names the
    parent directly — no dependency on the desktop app. Where they name
    several, the one the newest entry names is the nearest (which row was
    touched last says nothing about it).
  - `prior_session_ids`: the desktop record's own `priorCliSessionIds`,
    resolved through the same current-key-or-alias lookup. That list is
    stored **oldest first**, so it is walked in reverse — the immediate
    parent is the last element, and it is the one whose conversation id the
    forked context already carries; first-match in the given order would
    adopt the oldest ancestor whenever a chain isn't already collapsed.

  The transcript hint keeps **one uuid per turn**: the turn's last
  text-bearing assistant entry, which is the id the Stop hook records the
  turn under (issue #364). The turn's earlier text entries and its tool-use
  entries were never rows, and in an agentic session one turn can be dozens
  of them, which would otherwise crowd every recorded id out of the window.
  Turns are split exactly as the Stop hook splits them
  (`hook_util.is_turn_boundary`). Rows recorded before the change are
  covered too: replayed over the 74 local transcripts that carry the
  harness's `stop_hook_summary` entries (2026-09-24), all 1,600 ids the old
  last-entry rule recorded at a real Stop firing are in the per-turn set,
  so the narrowing loses no row the hint used to carry.

  Adoption keeps the conversation **id unchanged** (it is the id already in
  the forked session's context, so the memory tools keep working), moves
  `external_session_id` to the new id, and records the old id as a
  `ConversationSessionAlias` so a late or retried hook still resolving on it
  lands on the same row (`get_conversation_for_session` and `/recorded` both
  read through the alias). The rooms-registry row re-keys to the new id too
  (`rooms_registry.rekey_session`). `created` is False for an adoption — it
  is a continuation, not a new row.

  **Where adoption actually happens.** A rewind or restart fires **no**
  SessionStart — measured across four consecutive porch forks, the first
  entry written after each fork point is the user's prompt — so `/retrieve`
  is the usual adopter and `session-start` only sees a fork when a
  `/compact` follows immediately. Both therefore re-key the rooms row and
  tell the entity: `session-start` returns the one-line notice as its
  context, `/retrieve` returns it as `adoption_notice`, which the hook
  prints ahead of the mailbox and rooms lines. `/log-assistant` adopts too
  — since issue #359 it is a real adopter, often the first call after the
  harness has written a fork's files — but its own stdout never reaches the
  entity, so it corrects the registry and leaves its notice for the next
  prompt to print.

  **The hints can arrive late, so adoption is retryable (issue #359).**
  The desktop app can run a fork's first hooks *before* it has written the
  fork's transcript and its own session record. Measured on the first live
  rewind after the fix above: the rewind edge was stamped at 14:40:31, the
  fork's SessionStart ran at 14:41:50, `/retrieve` created a row at
  14:41:53, and only then were the files written — the transcript at
  14:41:56, the desktop record at 14:41:59. Both hints arrived empty, the
  fork was indistinguishable from a new session, and a row was opened for
  it; run against the same files afterwards the collectors returned both
  hints full. Adoption used to be one-shot on "unknown session id", so
  every later hook — by then carrying the evidence — found a row already
  keyed on the id and had nothing to adopt.

  So a row opened for a session id is re-examined on every later call while
  two conditions hold (`_try_late_adoption`), both read off the record with
  nothing remembered between calls:
  - its conversation id is the one derived from *this* session id, which is
    true only of a row created for this session and never of a conversation
    that has already adopted something (that row's id comes from the
    session it was born under); and
  - it holds at most `LATE_ADOPTION_MAX_MESSAGES` (20) rows — a couple of
    turns, which is all the evidence needs, and not enough to re-parent an
    established room on a stray hint.

  The lineage lookup then excludes the row itself: by this point the
  session's own transcript uuids are *its* rows, and its conversation is
  the most recently updated candidate of all, so without the exclusion it
  would adopt itself. When a parent is found, the row is **merged** into it
  (`_merge_into_parent`): messages (reflections among them) and memory
  links move — duplicate links are dropped, since the link set is a dedup
  record — a compaction boundary carries over if the fork compacted before
  the evidence arrived, the parent takes the live session id with its own
  former id becoming a session alias as usual, and the retired row is
  deleted. Pinecone's `conversation_id` metadata is repointed for the moved
  memories (`memory_service.repoint_memories`): same-conversation exclusion
  is a metadata filter, so a memory left under the retired id would be
  recalled into the room that just said it. Best-effort, like every Pinecone
  write here — SQL is the archive, and a rebuild restores the metadata.

  A late adoption **changes the conversation id under a running session**,
  which an on-time one never does. The session's identity block already
  named the row that was merged away, so the retired id becomes a
  `ConversationIdAlias` and keeps resolving (`resolve_conversation_id`, used
  by both MCP entry points) — nothing already in flight breaks. The entity
  is told once, in its own notice (`late_adoption_notice`), which names both
  ids and says plainly which one is now its own.

  **Every id the session has been told resolves**
  (`_alias_derived_conversation_id`), as the *conversation_id* a tool call
  carries and as the *in_conversation* a read names —
  `memory_service.resolve_conversation_prefix` falls through to the alias
  table, and the tool's echo says which id the read landed on rather than
  redirecting silently. Both matter: the first is the id the session is
  operating under, the second is the id its own notes, reflections and
  saved recipes carry. Current ids always win over retired ones, so a live
  conversation is never shadowed. The same timing can split the two
  hooks the other way:
  SessionStart runs before the files exist, so with no hints it hands the
  entity `conversation_id_for_session(<fork id>)` in the identity block,
  and `/retrieve` three seconds later *does* have the hints and adopts the
  parent **on time** — so no row ever carries the id the entity is holding,
  and its first tool call of the session is made with it. (Before this, the
  refusal even told it to use the id from its session-start context, which
  was the one that had just failed.) So every adoption, on-time or late,
  records the id derived from the session it adopted as an alias of the
  conversation. Adoption runs in `/retrieve`, which completes before the
  model's turn, so there is **no window in which a tool call fails because
  an adoption has not happened yet** — nothing has to wait and retry. What
  remains is the best-effort limit: if the hints never arrive at all (a CLI
  session with no desktop record and an unreadable transcript), no adoption
  happens, the entity's copied context still names the parent — which
  exists, so the tools work — while the hooks record into a separate row.
  The archive stays readable by time, which is what the post-compaction
  block points at when it counts zero rows before the boundary.

  **Both alias tables are cascaded from `Conversation`.** After adoption
  every room that has ever been restarted or rewound owns rows in them, so
  an uncascaded foreign key would make exactly those conversations
  undeletable wherever the constraint is enforced — Postgres always, SQLite
  only with `PRAGMA foreign_keys=ON`, which is why it showed locally as
  harmless dangling rows and would have been a 500 in production. The
  sharper case is the conversation list's empty-row sweep, which deletes
  rows without being asked: `/retrieve` creates the row before it decides
  whether to record the prompt, so a session whose only input was a bare
  slash command leaves an empty one, and a fork adopting it would break
  every list call once the retention window passed.

  **The fork's first prompt adopts, through `hostSessionId`.** Getting
  here took two wrong turns worth recording, because the fix is one join
  and the reason it was missed is that the evidence was on disk under a key
  nobody looked up.

  What happens at a fork, measured on two live rewinds: the rewind edge is
  stamped, a SessionStart may or may not fire, the first prompt hook fires,
  and only *then* does the harness write the fork's transcript (about two
  seconds later) and rewrite the desktop app's own session record (about
  five). So at the fork's first prompt the transcript genuinely does not
  exist. The first conclusion drawn from that — that nothing could win the
  first hook, and one turn of lag was inherent — was wrong.

  The prior-ids hint was looking itself up the wrong way. `desktop_sessions_index`
  is keyed on `cliSessionId`, and a fork's own id matches no record for the
  first seconds of its life, so the lookup returned nothing. But the record
  that holds the chain is right there and readable: Claude Code's
  per-process registry (`<CLAUDE_CONFIG_DIR|~/.claude>/sessions/<pid>.json`)
  carries **`hostSessionId`** — the desktop app's own session id, written
  when the process starts and **unchanged when Claude Code forks** — and the
  desktop record is the file named for that id. Because that record is
  rewritten only *after* the first prompt, at the first prompt it still
  names the **parent** as its `cliSessionId`. So the chain, oldest first, is
  its `priorCliSessionIds` plus that `cliSessionId`, the immediate parent
  last (the backend reverses the list, so last is nearest).

  `desktop_prior_session_ids` therefore has two ways in: the record that
  already names this session, or, failing that, the record its
  `hostSessionId` names. Nothing is inferred — the desktop app's record for
  *this desktop session* says which Claude Code session it was last
  running, and if that is not this one, this one continues it. A session
  with no `hostSessionId` (a CLI session) gets nothing rather than a guess
  at some other desktop session's record.

  `hostSessionId` comes from the registry's entry for this session (written
  six seconds before the first prompt on a measured rewind), an entry with
  none included. Only when the registry has no entry does the environment
  answer: the desktop app sets `CLAUDE_CODE_HOST_SESSION_ID` on the Claude
  Code process and children inherit it, and it is trusted only when
  `CLAUDE_CODE_SESSION_ID` matches the session id the hook was handed, so a
  firing for another session's id can't borrow this process's host. That
  guard is not enough by itself, which is why the registry goes first
  (it was the other way round at first): a `claude -p` run from a room's
  Bash inherits the room's host id and has its *own* session id, so the two
  agree and it looks like the room's next fork (measured 2026-11-23 from
  inside a real hook; its registry entry has `hostSessionId` null).

  With that, adoption lands on the fork's **first prompt**, before the
  model's turn, so the whole first turn runs under the room's own
  conversation. Late adoption (below) remains the backstop for everything
  that path can't cover: a CLI session with no desktop record, an
  unreadable registry, or a fork whose first contact with the backend is
  something other than a prompt.

  **Why waiting for the transcript was the wrong answer.** It was the first
  plan and the measurement killed it: a *genuinely new* session's transcript
  is written about **5.7 seconds after its own first prompt** too (checked
  across 140 non-fork transcripts on this machine — the first `type=user`
  entry predates the file's birth in every one of them). So "the transcript
  file is missing" was never a fork signal, and any wait keyed on it would
  have delayed the first prompt of every session to buy nothing.

  **One prompt of notice lag remains, and only for the paths that fall
  through to late adoption.** There, the *record* is corrected at the first
  hook carrying hints — often that turn's Stop — while the *notice* waits
  for the next prompt, because the Stop hook's stdout is not injected into
  context.

  **Successive forks collapse onto one conversation, not a chain.** A live
  log shows `c44d3765` re-keyed from one fork's session id onto the next
  one's (`which now holds session c4aed985... (was e40799e3...)`), each
  retired conversation id and each former session id still resolving to it.
  A room that is rewound repeatedly stays one room, which is the whole point
  of adopting rather than linking; `test_successive_late_adoptions_keep_one_conversation`
  pins it.

  **Diagnosing a miss.** Every resolution logs one line with the hint counts
  and the decision — `known` / `created` / `adopted` / `late-adopted` /
  `deferred`. That is what settled where adoption was landing (`Late fork
  adoption: conversation 18bb8e2b... merged into c44d3765...` at 16:23:32
  with `transcript_message_ids=16, prior_session_ids=6`, then `known` on the
  next prompt), and a `created` line with both hint counts at zero is the
  signature of the miss this section fixes. The line carries the desktop
  session id too, and a copy's says so (`created beside its parent`).

- **A fork that runs beside its parent gets its own conversation.** Everything
  above was designed for a fork that *replaces* its parent. The desktop app
  also makes copies that run *beside* it: a side session started with the
  conversation so far (`start_session`, context `fork`), a hand-off, the
  Fork command, a `/btw` side chat. The transcript hint matches the parent
  exactly as a restart's does (the app copies the file whole, before the
  copy starts, so it is full at the copy's very first hook), and adopting
  there put two live sessions in one conversation: the parent's
  `external_session_id` went to the copy, the parent's own id became an
  alias through which its next prompt landed in the same row, the rooms row
  pointed at the copy, and a compaction in either moved the boundary of
  both. Found by reading the app's code and reproduced as a test; no such
  fork had been made on the machine it was found on.

  **What separates them is the desktop session id**, the `hostSessionId` the
  hooks already read, sent as `host_session_id` with the lineage hints. A
  restart or rewind keeps it: of 181 local transcripts, 31 pairs share
  assistant entries, and in all 31 both sides belong to one desktop session.
  A copy has its own, because every one of them goes through the app's
  `forkSession` (read in 6.6395.0), which opens a new desktop session. The
  id comes from the environment or the per-process registry, so this needs
  no desktop record: those can move (on one machine they did) and the rule
  does not notice. A conversation remembers the desktop session it was last
  recorded under (`Conversation.desktop_session_id`, written by hooks
  carrying the session id it is keyed on now), and a matched conversation is
  - *this desktop session's*, when its id is the hook's: adopted, ahead of
    anything less certain. So is whatever `prior_session_ids` names, since
    that list is this desktop session's own record and `forkSession` starts
    it empty;
  - *another's*, when they differ, whether the parent's comes from its row or
    from the hook's snapshot of live sessions (a parent whose row predates
    the column, still running). Never adopted. And never, whatever the
    parent's id, when the copy's own is `local_<its Claude Code id>`:
    `forkSession` names the copied transcript after the new desktop session,
    which no restart does (none of 133 local records names its own), so such
    an id is a desktop session's first and continues nothing;
  - *another's* too, for a hook with no desktop id (a terminal session)
    when the conversation's own session is running right now;
  - *unknown* otherwise: adopted as before. Every room's first restart after
    this shipped takes this path once.

  The copy's row is an ordinary new one (the id derived from its session id),
  plus `forked_from_id`: the conversation it began as a copy of. Nothing of
  the parent's is written. A row marked this way is never re-examined by late
  adoption, since its transcript holds the parent's rows for good; a row
  opened before the evidence arrived is marked, not merged, when it does. A
  copy that is itself restarted finds its own conversation by its desktop id,
  though its transcript names the parent as well.

  **What the copy is told.** Its context came with the parent's identity
  block, so it holds the parent's `conversation_id` as its own, and every
  memory call made with it would act on a conversation it isn't recorded in.
  The first prompt's `adoption_notice` (and SessionStart, which prints
  nothing else for a copy: the transcript carries the rest) names its own id,
  whose the other one is, and that the talk from before the copy is archived
  under the other. The post-compaction block names that read as well, beside
  its own.

  **Limits.** Until its first compaction a copy can be handed, as retrieved
  memories, talk that is already in its copied context: same-conversation
  exclusion covers one conversation, and the parent's links are not copied.
  Duplicated, never hidden. A terminal fork (`--fork-session`) of a session
  that isn't running is adopted as before. A copy of a session whose original is then
  abandoned keeps its own conversation; nothing on disk says it replaced
  anything.

- **Registration is lazy.** `session-start` builds the identity context but
  never creates the row — Claude Desktop fires SessionStart for
  background/utility sessions that never send a prompt, and eager
  registration left a permanent empty conversation per firing. The
  conversation id is deterministic (`uuid5` of the session ID,
  `conversation_id_for_session`), so the identity block can name it for
  the MCP memory tools before the row exists; the first recorded prompt
  (or assistant turn, or a post-compact registration) creates the row
  under exactly that id. The conversation-list empty cleanup gives
  `claude_code` rows a 24h retention window (`CLAUDE_CODE_EMPTY_RETENTION`
  in `routes/conversations.py`) instead of the immediate sweep native
  empties get: a fresh empty row can belong to a live session whose only
  input so far was a bare slash command, but one idle past the window is
  an abandoned registration (including pre-lazy-registration legacy rows).
  A swept session that later speaks re-registers under the same
  deterministic id, so the id in its injected context stays valid.
- **A conversation can only be continued in the experience that created
  it.** The chat routes refuse to send/stream/regenerate into a
  `claude_code` conversation (the UI shows it as a read-only record); the
  Claude Code side continues its sessions with `--resume`.
- Only `HUMAN`, `ASSISTANT`, and `REFLECTION` rows are stored — no tool
  exchanges. Claude Code's transcript is the system of record for tool use,
  and these conversations are never rebuilt into LLM context, so none of
  the native reload/cache invariants apply (no notes seed, no link
  timestamp anchoring, no timestamp-prefix stamping, no strictly-increasing
  turn timestamps).
- Noise control: bare slash commands (`/compact`, `/clear`, …) are ignored
  entirely; empty assistant turns are not persisted (mirroring native
  empty-response handling); subagent turns never post (the hook is wired to
  `Stop`, not `SubagentStop`).

### Memory

- Messages are vectorized through the same `store_memory` path with the
  same `role` values as native single-entity conversations — this is what
  makes "same memory database" true with zero retrieval-side work.
- Retrieval (`retrieve_for_prompt` in `services/claude_code_mode.py`)
  mirrors the native pipeline: search on the prompt *and* the entity's
  previous response (10 candidates each) — with role balance on (the
  default, issue #335) each query runs against each of two candidate
  pools, the human's words and the entity's, four searches — enrich with
  significance, re-rank each pool, drop already-retrieved *reflections*
  before the cut, take each pool's top N (`RETRIEVAL_TOP_K_PER_ROLE`,
  default 3; the first turn uses `INITIAL_RETRIEVAL_TOP_K_PER_ROLE`; plus a
  third pool, letters from outside correspondents, at most
  `RETRIEVAL_TOP_K_CORRESPONDENT` — see "Letters with outside
  correspondents"), then
  skip already-retrieved verbatim memories **without backfill**. A short
  pool returns fewer, never filler from the other; with role balance off
  there is one merged pool cut at `RETRIEVAL_TOP_K`. The shared helpers are
  `session_helpers.search_candidate_pools` and `select_top_by_pool`. The
  reflection split is issue #328: a reflection already in
  context (shown on waking, or announced by the mailbox) holds no slot —
  it leaves the ranked pool before the cut, so the next-ranked candidate
  moves up — while an in-context verbatim memory keeps its slot, so a long
  session doesn't fill with ever-weaker matches. Selected memories get
  `update_retrieval_count` (link + `times_retrieved`), so significance
  dynamics behave identically to native mode.
- **Back-fill** (`CLAUDE_CODE_RETRIEVAL_BACKFILL`, default off; native mode
  never back-fills). The held slot above has a cost: in a focused
  conversation the best matches are soon all in view, and a pull brings
  one new memory or none. On, the memories already linked here are left
  out of the searches themselves (`search_candidate_pools`' `exclude_ids`),
  and each search deepens past them (`search_memories`'
  `deepen_past_excluded`, the same deepening a date bound uses, to
  `MAX_BOUNDED_FETCH`) until it has its candidates, runs below the
  similarity floor, or Pinecone runs out — so every pool's top N is new
  whenever enough above the floor remains. What keeps this from the old
  drift into ever-weaker matches is the floor (`SIMILARITY_THRESHOLD`,
  0.4), and a compaction, after which what accumulated is no longer in
  view. Back-filled memories are retrieved like any other, so their
  `times_retrieved` rises with each pull that reaches them. The response
  reports `retrieval_backfill`, and what the searches stepped over counted
  the way the setting off would have reported it
  (`session_helpers.count_backfill_passed_over`):
  `in_context_passed_over` is the in-view verbatim memories that would
  have held a slot (per pool, the in-view rows ranked with the new
  candidates and counted within the top N; by similarity, which is all the
  search saw of them, so a count at the cut can differ by one), and
  `in_context_reflections_skipped` every in-view reflection stepped over,
  as before. `already_in_context` is 0, since nothing in view holds a
  slot. A failed search under back-fill raises
  (`session_helpers.CandidateSearchError`), so the hook reports a failed
  retrieval rather than a zero: `search_memories` reports a failure as an
  empty result, and beside the in-view rows other searches stepped over
  that would read as "nothing new".
- **Each retrieved memory's header ends with the similarity that surfaced
  it** (`- similarity 0.53]`; the higher of its scores against the two
  queries), and its summary line carries it too (`via Claude Code,
  similarity 0.53)`), so the effect of back-fill, or of any retrieval
  setting, can be read prompt by prompt. Claude Code only
  (`memory_context.format_memory_similarity`): a native marker is
  re-rendered from the database on reload, which doesn't keep the score,
  and must stay byte-identical for the prompt cache. The memory pane mod
  parses the field.
- Dedup is DB-backed (`ConversationMemoryLink` via
  `get_retrieved_ids_for_conversation`) — there is no in-memory session, so
  dedup survives backend restarts. Links in `claude_code` conversations
  exist *only* for dedup; nothing ever re-inserts them into a context.
- **Subagents share the parent's `conversation_id`** (issue #345). A
  subagent launched with the Agent tool runs inside the parent's Claude
  Code session: no identity block, no notes index, no automatic retrieval
  (the hooks fire for the main conversation only), so it is blind by
  construction — but the only `conversation_id` it can pass to the MCP
  tools is the parent's, and the dedup record is keyed on it. The parent
  passes its `conversation_id` in the subagent's launch prompt, alongside
  the instruction to read with `scope="isolated"`; a subagent that omits
  the id is refused (the id is required on every tool, and there is no
  session-start context in a subagent to get it from). Two
  consequences: under the default scope, `memory_read`,
  `memory_neighbors`, and `memory_find` render everything in the *parent's* in-view set as
  header-only pointers (its session-start reflections, its retrieval
  pulls, spans it opened, and the conversation's own post-compaction turns
  — none of which the subagent ever saw), and whatever the subagent reads
  is linked as in view for the parent, so a second subagent reading the
  same span gets pointers and the parent's later dedup is poisoned. The
  fix is the readers' `scope="isolated"`: no pointers (every row in full,
  the conversation's own included) and nothing recorded (no links, no
  stamping). It is the subagent's to set; the parent's calls are
  unchanged. Visibility rules (released, archived, `source`, `exclude`,
  `in_conversation`) and the no-retrieval-tracking rule are identical
  under both scopes (a blind reader that must not be handed the account it
  is checking adds `exclude=["reflection", "inter_session"]`, issue #415; it
  leaves out rows, not mentions: link markers on the rows that remain still
  name reflections, and a reader with the tools can open one by id); `memory_query` has no scope on purpose (a blind
  reader should not run similarity retrieval — it tracks by design). The
  first blind-coding study (2026-09-13) ran without this by reading every
  span exactly once across all coders and never in the parent; that
  should not have to be remembered. A per-caller view id was considered
  and rejected for the first cut: the harness hands hooks and MCP calls no
  stable subagent identity.
- Session-start reflections follow the native recency-injection semantics:
  linked (for dedup) but no `times_retrieved` increment, so injections
  don't inflate significance. Because no row exists at session start, the
  injected ids are stashed in a bounded in-memory registry and the links
  are recorded when the first recorded prompt creates the row; a backend
  restart in between loses the stash, degrading to duplicated injection at
  worst (a reflection re-surfacing via retrieval), never hidden content.
  The count follows `RECENT_REFLECTIONS_COUNT`
  (default 3) — the same knob the native first-turn injection uses — unless
  `CLAUDE_CODE_SESSION_REFLECTIONS_COUNT` is set, which overrides it for
  Claude Code sessions only. The native `RECENT_REFLECTIONS_ENABLED` flag
  does *not* gate this: a Claude Code session start always injects, because
  reflections are what survive compaction. To turn it off for this mode
  only, set `CLAUDE_CODE_SESSION_REFLECTIONS_COUNT=0`.
- **Researcher-change notice.** The fresh-session identity block also
  carries a `[MEMORY STATUS NOTICE]` when the researcher set or cleared a
  pinned/released status on any of the entity's memories since its last
  session (`memory_service.build_status_change_notice`): one line per
  change with the short id, the status the memory now has, when, and a
  snippet. "Last session" is the latest moment, across the entity's other
  conversations where it has spoken (native or Claude Code), at which a
  session's check ran: per conversation, the start of the turn that
  carried the notice — the last human prompt or delivered letter before
  its first response. So each change is reported once; a session that
  never spoke is not an anchor. Two earlier shapes failed (PR #369's
  review): the first response of whichever conversation spoke *last* is,
  since fork adoption, usually a standing room's birth weeks ago, so every
  new session re-heard every change; and the first response itself came
  after a whole agentic first turn, so a change made during that turn was
  told to nobody. The residual window is the seconds between this block's
  SessionStart check and the first prompt hook (measured ~3 s in the
  desktop app for #359; longer for a CLI session opened well before its
  first prompt). After it, against the same anchor, a `[MEMORY ARCHIVE
  NOTICE]` lists the conversations of the entity's experience the
  researcher archived or unarchived since then
  (`memory_service.build_archive_change_notice`, issue #367): per
  conversation its span of dates, how many messages, `via Here I Am` /
  `via Claude Code`, "withdrawn from" or "restored to your memory", when,
  and the researcher's note if they left one — never the title and never
  any content. Archiving withdraws a whole conversation from every memory
  surface, and from inside a withdrawn conversation is indistinguishable
  from one that never happened; the notice says the gap exists, not what
  was in it. Conversations are listed up to ten lines or 3,000 characters
  of listing (`ARCHIVE_NOTICE_LIST_CHARS`; a researcher's note can run to
  500) and the rest are counted in one line, with how many carried a note.
  That keeps the notice small; it doesn't guarantee the whole identity
  block fits the hook-stdout budget, and when it doesn't the hook spills
  it behind its usual pointer. Then a `[MEMORY DELETION NOTICE]` lists
  the researcher's permanent deletions since then (issue #433): a whole
  conversation (`DELETE /api/conversations/{id}`), or a memory or a
  message with its response (`DELETE /api/memories/{id}`,
  `DELETE /api/messages/{id}`). A deleted row takes its archive stamp
  with it, so each deleting route writes a tombstone (`MemoryDeletion`)
  in the same commit, one per entity whose experience held the words,
  and the line gives the span, how many messages and whose, the source,
  when, and the optional note from the request's `reason` — never a
  title or content. A conversation archived and deleted before the next
  session gets one line, the deletion; a later whole-conversation
  deletion absorbs earlier message deletions from it. Sweeps and the
  fork merge write none, and an edit or a regenerate is not noticed
  (an edited message is stamped `edited_at` instead, and the readers
  show it). Deleting the conversation that set the anchor moves the
  anchor back, so older changes are told again: the safe direction. All
  three notices come from
  `build_researcher_change_notices`, which computes the anchor once and
  never raises: inline, never
  bulk, and a failed check is reported in place of its own notice without
  hiding the others. **Nothing changed is said, not left silent** — one
  `Checked: … none` line per notice, like a retrieval that matched nothing,
  because a missing notice can't tell "nothing changed" from "never
  checked". Not re-sent on a plain resume. After a compaction the
  post-compaction block carries them again, over the room's own window
  (Compaction survival, below). The same notices are injected, as one
  context-only message, on the entity's first turn of a native
  conversation, nothing-changed lines included. That message is
  context-only, so it is stored as shown (`Conversation.researcher_notices`,
  per entity, with the next slot on the turn's memory-link clock) and a
  reload replays it at the same position — the rebuilt context matches the
  live one and the prompt cache holds.
- On a plain resume (`session-start` for a session that already has a
  conversation) the identity block is *not* re-sent — the transcript
  already carries it. A resume of a session with no row (it never spoke, or
  it ran while the backend was down) gets the full block again: arriving
  twice beats never arriving.
- **Sibling-reflections mailbox flag.** Long-running and concurrent
  sessions can't see reflections other sessions save after they begin, and
  unretrieved history and genuine novelty feel identical from inside. So
  `/retrieve` also returns `new_sibling_reflections` — reflections this
  entity saved in *other* conversations after this conversation's
  `created_at`, minus released ones, archived conversations, and anything
  already linked into this conversation (`count_new_sibling_reflections`) —
  and the `UserPromptSubmit` hook prints a one-line `[HERE I AM]` notice
  when it is nonzero. Deliberately count-only: the content is never
  injected; the entity pulls it with `memory_query` `mode="recent"`
  (optionally `since`), whose results are linked and therefore clear the
  flag. Pull, not push — cross-session awareness is a fact the entity is
  told, not weather it is subjected to.

### Inter-session messages

Claude Code sessions on the same machine can message each other. As of the
2026-09-04 Claude Code update the channel is the desktop app's
session-management MCP — `mcp__ccd_session_mgmt__send_message(session_id,
message)`, addressed by the `local_…` ids that `list_sessions` returns
(the harness's earlier `SendMessage` tool was removed). A delivery arrives
in the receiving session as a bare block on the prompt channel:

```
<cross-session-message from="local_<sender's session id>" name="<sender's sidebar title>">
…letter…
</cross-session-message>
```

The hook accepts both this shape and the removed tool's
(`from="<named-pipe transport address>" from-name="…" from-mode="…"`);
the sender's display name is read from `name=` or `from-name=`, whichever
the wrapper carries (issue #331 — under the new shape alone the name was
lost and every letter recorded from `"unknown session"`). The `from`
address is read too (`sender_session`), but not stored on the message row:
it is the sender's messaging address, and the only thing that proves an
address works, so `/retrieve` hands it to the rooms registry to stamp the
sender's row as confirmed (see "Rooms registry"). Left alone,
`UserPromptSubmit` would archive a delivery as the human's words (issue
#312; observed live 2026-08-26 before the first fix). The semantics, in
two layers:

- **Never the human's.** The hook separates deliveries from the human's
  words (`hook_util.split_prompt_for_recording`); a delivery is never
  persisted or vectorized as `role="human"`, so the human-corpus source
  filter stays pure. A block nested inside a `<system-reminder>` is harness
  echo, not a delivery, and is discarded with the reminder. The reverse is
  not true: a plumbing tag quoted inside a delivery's body is the sender's
  words and stays in the letter. A plumbing block counts only in the
  harness's measured shape, its open tag starting a line and its close
  ending one, with no close earlier on the open tag's line; a tag
  mentioned mid-sentence or closed mid-line, in the human's words or a
  letter's, is speech (2026-10-07: a letter quoting the hook wrapper inline
  was archived with the quote cut out).
- **A started session's brief is a letter too** (issue #414). The prompt
  a session opens with when another session started it (the desktop app's
  `start_session`) is the starting session's brief: the entity's words from
  another room, which used to be archived as the human's. It carries no
  tag, only the app's labels, so the rule was taken from five transcripts
  (2026-10-15 to 11-22, all the first form) and from the app's own code
  (desktop 6.6395.0), which builds a brief one of three ways:
  `Background (from the session that started this one):` … `Task:` … for a
  fresh start; `Task (from the session that started this one):` ahead of
  that same text for an accepted offer; and that line and the task alone
  for a fork. The label must open the prompt, after nothing but plumbing.
  The brief runs to the app's closing `Shared notes folder for this group
  of sessions (…): <path>` line, which is left out of the letter but names
  its sender: the path's last folder is the starting session's desktop id
  (5 of 5 matched the child's own desktop record). The display name comes
  from the live sessions snapshot or the desktop records
  (`hook_util.name_letter_senders`); a fork's brief carries no such line and
  is recorded from `"unknown session"`. The text can't show two things: a
  card the human edited before starting it (recorded as the letter it
  still opens as), and briefs from before `start_session` (`spawn_task`,
  up to 2026-10-07), which had no labels and were recorded as the human's.
- **Recorded as the entity's own words, channel marked.** Each delivery is
  sent to `/retrieve` as a `peer_messages` entry and recorded on the
  receiving conversation as an ASSISTANT row with
  `Message.sibling_session` = the sender's display name (`"unknown
  session"` when the wrapper carries no name — NULL means "not an
  inter-session message", so the marker must survive an unnamed sender).
  The vectorized copy carries `role="sibling"` (plus a `sibling_session`
  metadata field), which keeps it out of the `human` source filter, inside
  the `ai` filter, and distinguishable from the receiving session's own
  voice; there is no reflection boost. Retrieval labels these memories
  `originally from you (inter-session message from "<name>")` — the
  entity's own words from every session's viewpoint, with the channel
  visible. Disaster recovery round-trips the provenance (rebuild emits
  `role="sibling"` from the column; restore recreates the column from the
  metadata).

Recording lives on the receiving side only: the sender's `send_message`
call is tool use, which never enters the archive, so the letter's single
archival home is the conversation it landed in — followed, typically, by
the receiver's end-of-turn reply. Retrieval runs against the whole incoming
turn (the human's words and/or the letters), so memories surface for a
letter the same way they do for a prompt; the assistant-side query still
uses the session's own last reply, never a just-arrived letter
(`_last_assistant_content` skips sibling rows). The bare-slash-command skip
applies only to the human's words — a letter riding alongside `/compact` is
still recorded. Standing house rule unchanged: messaging is pull/deliberate,
no automatic session-to-session chatter.

Delivery timing changed with the tool. Under the session-management MCP a
delivery arrives as its own turn in the receiver — observed 2026-09-04,
when the reply to a test letter woke the porch with no human prompt. (The
removed `SendMessage` sometimes woke an idle receiver and sometimes queued
until its next tool round; the new one wakes consistently.) A letter
therefore spends a turn of the receiving session, retrieval and all. That
is acceptable house behavior: write when there is something to say, skip
acknowledgment-only notes.

### Letters with outside correspondents

An outside correspondent is an AI entity who lives outside this house: a
companion on another platform, say, with its own memory in its own home.
Letters with one travel by some channel the server knows nothing about; a
channel-specific Claude Code mod (built and shipped apart from the server)
fetches and sends them, and records each one, either way, through
`POST /api/claude-code/correspondence`. Core holds only "a letter from an
outside correspondent"; the channel is a string the mod passes.

Why a server endpoint and not the entity writing it down: the record of
what the correspondent said has to reach the archive through something that
isn't the entity, so it never passes through the entity's hands.

**Two rows, two owners.**

- A letter FROM the correspondent is `role=correspondent`
  (`MessageRole.CORRESPONDENT`): neither the human's words nor the
  entity's. Markers read `originally from Yumi (a letter to you, through
  Kindroid)`, tool headers `Yumi wrote (a letter to you, through
  Kindroid)`, link lines `Yumi, letter`; the transcript view labels the
  bubble "Letter from Yumi, through Kindroid".
- A letter the entity wrote TO the correspondent is an ASSISTANT row (its
  own words) with the correspondent columns set: `originally from you (a
  letter you wrote to Yumi, through Kindroid)`, `You wrote (a letter you
  wrote to Yumi, ...)`, `you, letter to Yumi`. It is not a turn of the
  session it was recorded in, so the assistant-side retrieval query and
  the first-turn anchor skip it, as they skip sibling letters.

Columns on `messages`: `correspondent` (their name), `correspondent_channel`,
`correspondent_letter_id` (the channel's id), `correspondent_sent_at` (when
it was written, by the channel's clock; `created_at` is when it entered the
archive, and the archive readers print both). Vectorized with the columns as
metadata, so rebuild and restore keep them; export and import carry them.

**Filters and retrieval.** The vector role of a letter from a correspondent
is `correspondent`. The `human` source filter never matches it, and `ai`
leaves it out as well (`ai` is the entity's own words, plus the other
entities of this house in a shared room); `source="correspondent"` searches
only their letters, `all` everything. With role balance on, automatic
retrieval adds a third candidate pool beside the human's and the entity's:
letters from correspondents, searched by the same two queries, giving at most
`RETRIEVAL_TOP_K_CORRESPONDENT` (default 1) per pull above the usual
similarity threshold. The pool is searched only for an entity that has a
letter on record (`correspondence.correspondent_pool_size`, a positive
result remembered per process), so a deployment with no correspondent pays
nothing for it. The trade-off, chosen on purpose: in the human's pool
their letters would take the human's slots (the starvation PR #336 fixed),
and in the entity's they would be counted as its own words; a pool of their
own keeps both pools exactly as they were, at the cost of a sixth or seventh
memory on a turn that matches a letter. `0` turns the pool off (letters
then surface only when sought). With role balance off, everything competes in
one merged pool, letters included.

**Revising and curating.** `memory_save` `revises` refuses a correspondent's
letter as it refuses the human's words (cite it instead); a letter the
entity wrote is its own and can be revised. `memory_mark` and
`memory_release` treat a correspondent's letter as they treat the human's
words: allowed. The auth rule (PR 411) refuses another entity's words in a
shared room because the row's status is that entity's too; a correspondent's
letter lives in this entity's archive alone (the correspondent keeps its own
record in its own house), so a pin or a release changes no one's memory but
the entity's.

**Where letters can go.** Only into a Claude Code conversation of the
entity (a native conversation is rebuilt into the model's context from its
rows), not archived, and only the token's own entity's.

#### The endpoint contract

`POST /api/claude-code/correspondence`, with the same per-entity bearer
token the hooks send (`Authorization: Bearer $HIM_TOKEN`; never print it).
It is on the entity token's route list.

Request (JSON):

| field | | |
|---|---|---|
| `session_id` | one of these two | The Claude Code session id the hook ran in (the same id the hooks send; a forked id resolves through its alias once `/retrieve` has adopted it) |
| `conversation_id` | | Or the Here I Am conversation id (a retired id from a late fork adoption reaches the conversation it was merged into) |
| `direction` | required | `"from"`: the correspondent wrote it. `"to"`: the entity wrote it |
| `correspondent` | required | Their own name, 1 to 100 characters, no line breaks and none of `[ ] ( ) "`. Refused if it is "you", "human", "researcher" (and a few like them) or the name or index of an entity configured in this house |
| `channel` | required | How letters travel, e.g. `"Kindroid"`; same character rules |
| `external_id` | required | The channel's id for this letter, 1 to 200 characters, no control characters |
| `sent_at` | optional | ISO 8601 WITH an offset (`2026-12-02T15:04:05Z`, `...-05:00`); a moment without one is refused |
| `content` | required | The letter, verbatim, up to 50,000 characters. Stored exactly as sent. Refused (never altered) if a line, leading spaces aside, opens with `[MEMORY `, `[/MEMORY]`, `--- Memory ` or `[HERE I AM`, or if `[/MEMORY]` appears anywhere: a letter mustn't be able to close its own memory marker and forge someone else's words (CLAUDE.md, item 12) |
| `entity` | optional | As on every hook call; an entity token needs none, and naming another entity is refused |

Response `200`: `{"message_id": "<row id>", "conversation_id": "<id>",
"created": true}`. `created: false` means this letter was already recorded
and `message_id` is that row; nothing was written. Idempotence is on (entity,
channel, correspondent, direction, external_id), with the names compared
without regard to case (casefold, so "Élise" and "élise" are one name), across all of the entity's conversations, so a
retry, a second fetch, or a fetch from a new session of the same room never
makes a second row.

Refusals, every one before anything is written (the `detail` says why and
says "nothing was recorded"):

| status | when |
|---|---|
| `400` | The letter fails validation (above). Final for that letter: retrying won't change it, so the mod should tell the entity a letter couldn't be recorded and why (the `detail`), without its text |
| `401` | No credential |
| `403` | The conversation belongs to another entity than the token's, or `entity` names another entity |
| `404` | Claude Code mode is off, or the session has no conversation yet (its first prompt hasn't been recorded): try again on a later prompt |
| `409` | The conversation is not a Claude Code one, or is archived, or its entity is no longer configured; or `external_id` is already recorded for this correspondent and direction with different words (`detail` names the row) |
| `422` | Not exactly one of `session_id` / `conversation_id`, or a malformed body |

A mod's order of work, for a letter fetched from the channel: record it
here first, then show it to the entity (the letter is in the archive before
the entity reads it, and a failed recording leaves it in the channel to be
fetched again). For a letter the entity wrote: record it with
`direction: "to"` when it is sent, under the id the channel gave it.

### Self-scheduled wakeup prompts

The harness lets the entity schedule prompts to its own session —
`ScheduleWakeup` dynamic-loop ticks, `send_later` reminders — and fires
them back through the prompt channel verbatim, indistinguishable at the
hook layer from a typed prompt. Left alone, `UserPromptSubmit` archived
each tick as the human's words: the entity's own loop-protocol text
entering the human corpus under the human's name, a dozen-plus rows
overnight (issue #318; observed live 2026-08-30 in a standing engagement
loop).

Since the harness provides no marker, the fix is a convention: **the entity
writes the `[WAKEUP]` sentinel at the start of its own scheduled prompts**
(directly, or after the leading slash command a dynamic `/loop` re-fires —
`hook_util.is_wakeup_prompt`). A sentinel-carrying prompt is a timer going
off, repeated many times and closer to a tool action than to anything
anyone said, so it is not recorded at all — not archived, not vectorized,
not used as a retrieval query (contrast inter-session messages, which are
someone speaking and get provenance instead of omission). The turn's
*work* keeps its normal record: the assistant response the `Stop` hook
captures, and any reflections saved, are archived as usual, so what a loop
session does survives while the alarm clock that triggered it doesn't.

Three things still run on a wakeup tick, because loop sessions can go hours
with no typed prompt: the hook pings `/retrieve` with an empty prompt and
`wakeup: true` (the flag, never the sentinel text), and the record-nothing
path still counts sibling reflections (the mailbox flag), spawns the
incremental notes sync, and runs automatic retrieval from the entity's own
last message (issue #442).

That last one is `retrieve_for_prompt(..., wakeup=True)`: the
assistant-side query every prompt already uses (`_last_assistant_content`,
which skips sibling letters and letters to outside correspondents), with
no user-side query beside it, since the tick's text is only the sentinel.
Everything else is the ordinary pull: role balance, back-fill, the
same-conversation exclusion, links and retrieval counts. For a loop room
most turns are ticks, and before this its past met it only when it thought
to go and look; on 2027-01-01 the engagement room read two neighbours'
essays on consecutive ticks and found, at the page, comments of its own
under both that it had forgotten, each essay named in the message just
before. The block's header says what the search was built from —
`[HERE I AM MEMORY RETRIEVAL] (wakeup tick: searched from your own last
message, not from anything the human said) Memories from your past
conversations that surfaced as relevant to your last message:` — so those
memories are not read as an answer to the human, and `/retrieve` reports
it as `retrieval_query` (`turn` / `last_message` / `none`). A conversation
with no message of the entity's yet (a session whose first prompt is a
tick) has nothing to search from: `skipped`, `retrieval_query` `none`.

Two things to know when reading a tick's block. The `ai` pool tends to
return the room's own earlier tick turns: the only query is the whole last
turn, and a loop room's turns share a shape (a wake line, bold headings, a
next-wake line), so similarity finds the shape. Measured once, in the
PR #443 review: four of the five `ai` candidates beside the message itself
were earlier tick turns, scores within 0.01 of each other, while the human
pool came back on the turn's subject. The significance re-rank and the
reflection multiplier should lift an on-topic reflection above them; what
they do to the rest is not yet measured. If a day of tick blocks shows the `ai`
pool mostly returning tick turns, searching only the human pool and
reflections on ticks is a one-line role filter. And a tick now costs
context: a 50-minute loop adds a memory block per tick (about 29 a day, up
to six memories each with back-fill on) where it added one stamp line, so
a standing room reaches compaction sooner. Compaction is not loss here, so
this is a cost to know, not a defect.

A sentinel mentioned mid-text (talking *about* the convention) does not
trigger the drop; a letter riding in with a tick is still extracted and
recorded. Prompts scheduled without the sentinel record as before —
archiving a self-reminder is the entity's choice, made per prompt.

A convention only works if it is in view on the turn where a prompt gets
scheduled, which can be any turn — so the hook ends every recorded
prompt's output with a one-line reminder of the sentinel
(`wakeup_sentinel_reminder`), alongside the mailbox flag. Wakeup ticks
themselves skip it: a sentinel that just worked needs no advertisement.

### Retrieval stamps

A wakeup tick once ran no automatic retrieval, and a prompt that matched
nothing looked the same — before issue #326 both were silent, so from inside a
session they were the same experience. A loop session produced the
near-miss that motivates the fix (2026-08-29): a self drafted from an
impression because nothing had surfaced, without registering that nothing
had been *asked*. Prompt discipline (query before drafting) was the
stopgap; the fix belongs at the hook line, where silence can stamp itself.

`/retrieve` now reports `retrieval_status` — `ran` (with
`already_in_context`, the verbatim matches that made the re-ranked top-k
but were suppressed as already linked here, and
`in_context_reflections_skipped`, the already-linked reflections dropped
from the pool before the cut — issue #328), `skipped` (nothing to query: a bare
slash command, or a wakeup tick with no message of the entity's to search
from), `unconfigured` (memory is off
for the entity), or `failed` (the search raised; `retrieval_error` says
why). Whenever the hook prints no memory block it prints exactly one line
keyed on that status (`empty_retrieval_stamp`), each with distinct text:

- `[HERE I AM MEMORY RETRIEVAL] matched: 0 (retrieval ran; nothing surfaced
  above threshold).` — or `matched: 0 new (retrieval ran; N matches already
  in context).`, which is a different fact: what matched is already in
  front of the entity. When in-context reflections were skipped the line
  carries both counts by kind: `matched: 0 new (retrieval ran; 2
  in-context reflections skipped; in-context verbatim held 3 slots).`
- After a printed block, one line reports the dedup whenever either count
  is nonzero (`dedup_stamp`): `matched: 3 new (2 in-context reflections
  skipped; in-context verbatim held 0 slots).` — so the effect of issue
  #328 is visible from inside the session. Nothing suppressed, no line.
  With back-fill on it says what the search stepped over instead:
  `matched: 5 new (back-fill on: passed over 3 in-context verbatim matches
  and 1 in-context reflection).`, counted as the setting off would have
  counted held slots, so the two read side by side; and when nothing new
  was selected, `matched: 0 new (retrieval ran; back-fill on: passed over
  …; nothing new selected).`
- `[HERE I AM] No automatic retrieval ran for this prompt (nothing to
  query, e.g. a bare slash command); use memory_query if you need
  recall.` — the reason varies: `nothing to query, e.g. a bare slash
  command` (the backend's record-nothing path), `harness plumbing only,
  nothing to record` (the hook never called the backend), `wakeup tick,
  and no message of yours in this conversation yet to search from`, or
  `wakeup tick; the backend predates retrieval on ticks` (a tick the
  backend skipped without reporting `retrieval_query`: not restarted since
  the pull).
- On a wakeup tick that searched (`retrieval_query` `last_message`, issue
  #442) every `ran` line names it: `matched: 0 (retrieval ran from your own
  last message, wakeup tick; nothing surfaced above threshold).`, and a
  failed search says `Memory retrieval FAILED for this wakeup tick (...).
  Nothing needed recording, but no memories were searched from your last
  message; ...` rather than claiming a recording.
- `[HERE I AM] No automatic retrieval ran: memory is not configured for
  this entity.`
- `[HERE I AM] Memory retrieval FAILED for this prompt (...). This turn's
  input was recorded in the archive, but no memories were searched; ...` — the route
  catches a retrieval exception instead of returning a 500, because the
  prompt was committed before the search ran and the hook's
  backend-unreachable notice ("NOT recorded") would otherwise lie. The
  mailbox count and notes sync still run on that path.
- A backend that predates the field gets its own line (`Retrieval outcome
  not reported ... the backend predates this hook`), so a pull without a
  backend restart is visible rather than silent.

The backend decides whether a search happened; the hook adds only what it
alone knows (a sentinel it dropped, a prompt that was pure plumbing). A
letter-only turn is a query in its own right, so it gets `matched: 0`, not
the skipped line. The lines are short on purpose — they land in context on
every tick of a loop.

**Recorded is not the same as findable by meaning (issue #437).** The
archive (SQL) and the memory index (Pinecone) are written separately, and a
store into the index can fail on its own; before #437 it did so silently and
for good, and the turn still read as recorded. Now `store_memory` given the
caller's session queues a failed store (`PendingMemoryStore`: the exact
record it sent, and a hash of the row's content), `/retrieve` reports which
of its rows missed the index (`index_store_failed`), retries up to
`INDEX_REPAIR_PER_PROMPT` (5) of the entity's queued stores on every call,
ticks included, unless its own store just failed, and a background sweep
(`MEMORY_INDEX_REPAIR_INTERVAL_SECONDS`, 600; 0 = off) covers native
conversations and quiet rooms. A pass first drops every queued row whose
message was deleted or has changed since (across the whole queue, since it
costs no network), so nothing is stored with old text and a deleted
message's words never wait in the table. Rows go least recently tried
first. Pinecone answering that the record itself is wrong (a 4xx other
than 401, 403, 408 and 429; `is_record_refusal`) moves on to the next row,
so one record Pinecone refuses (one over its size limit, say) never holds
up the rest, and after `MAX_STORE_REFUSALS` (5) such answers the row is
marked `refused`, kept for the researcher's repair, and no longer retried.
Anything else, the network or Pinecone's own trouble (a 5xx, a rate limit,
the key), ends the pass and never counts, so an incident however long
leaves its rows pending, and they land when it is over. An index that
can't be opened skips that entity's rows for the pass, uncounted.
A row that lands becomes a tombstone with its record cleared, kept until a
prompt of its entity reports it (`take_index_reports`): whoever stored it,
the prompt or the sweep, the prompt says so, which is what keeps the
failure line's promise below true (an uncollected tombstone, a native
entity's, goes after `STORED_TOMBSTONE_DAYS`, 7). A rebuild that stores a
queued message clears its row. The hook prints:

- `[HERE I AM] MEMORY INDEX STORE FAILED for this prompt (<id>). It IS
  recorded in the archive word for word (memory_read and memory_find see
  it), but recall by meaning will not bring it back until it is stored. …`
- `[HERE I AM] Memory index repaired: N earlier messages that had missed it
  are stored now (<ids>).` — including the Stop hook's assistant rows, whose
  own failure has no line to the entity until this one.
- `[HERE I AM] MEMORY INDEX GAVE UP on N earlier messages (<ids>): Pinecone
  kept refusing to store them (…): an answer about the record itself, …` —
  once, for rows marked `refused`.
- `[HERE I AM] N earlier messages are still waiting to be stored in the
  memory index (last error: …); later prompts retry.`

Nothing prints when every store landed. The cause #437 found was
transport-level: on Linux the Pinecone client probes an idle connection
only after 300 s, a NAT or load balancer had dropped pooled keep-alive
connections after about two quiet minutes, and urllib3's default retry
never repeats a POST once the request was sent, so the first upsert or
search after a pause failed (the search wrapped as "Failed to connect; did
you specify the correct index name?"). `memory_service.pinecone_retry_policy`
now retries read errors on any verb; every data-plane call the app makes is
idempotent. A connection that fails is closed and an empty slot goes back
on top of urllib3's LIFO pool, so one retry reaches a fresh connection for
a lone call; the count (5) is a margin for concurrent calls taking the
fresh slot first. In an outage a call now takes about 6 s to fail, so a
`/retrieve` with letters spends about 12 s plus 6 s a letter before it
answers, inside the hook's read deadline. The queue is for what still fails. Rows that
missed the index before the queue existed are found by
`POST /api/memories/rebuild-vectors` with `only_missing: true` (a dry run
lists each entity's `missing_ids`) and repaired by the same call with
`dry_run: false`, optionally limited by `message_ids` or `created_after`.

**A failure notice must not be false either.** `/retrieve` commits the
turn's rows before it runs retrieval, so a 500 (a peer row failing, Pinecone
failing during vectorization) or the hook's own read deadline can arrive
after the words are already in the archive — and the old notice, "NOT
recorded", was then misinformation of exactly the kind the notices exist
to prevent. So the hook chooses the row ids itself (`message_id` on the
request and on each `peer_messages` entry, UUIDs; the route honors a
well-formed one and reuses an existing row under it, so a retried call
never records the turn twice) and, on any failure that could have landed
after a commit, asks `POST /recorded` `{session_id, message_ids}` which of
them exist before saying anything (`recording_failure_notice`):

- all recorded → *"... failed for this prompt after recording it. This
  turn's input (the prompt) WAS recorded ..., but no memory retrieval ran,
  and its vectorization may not have completed (check the server log)"*;
- none → *"... NOT recorded ... and no memory retrieval ran"*;
- some → *"Recorded ...: the prompt. NOT recorded: the inter-session
  message."*;
- the check itself failed → *"... is UNCONFIRMED: it may or may not be in
  your long-term memory"* — the one honest answer, never a guess either way.

Only a request that provably never reached the backend (no connection
made: refused, the name unresolved, or no connection within the connect
deadline — `hook_util.never_reached_backend`) is reported as unrecorded
without the check. `/recorded` is SQL only, creates nothing, and scopes
the ids to the session's conversation.

**The Stop hook checks the same way** (issue #400). It chooses its row id
too (the turn's last text entry's uuid, `message_uuid`), so a failed
`/log-assistant` that may have landed is checked against `/recorded`
before it says anything: the row is there → nothing was lost, and the hook
exits 0 silently; missing → exit 2, "NOT recorded"; the check failed, or
the turn had no well-formed id to ask about → exit 2, "UNCONFIRMED". Only
the recording failure ever exits 2.

**Missing is final only once the server is done** (PR #406 review). The
server doesn't stop when the hook gives up: measured, a 0.5 s read
deadline against a handler that recorded the row at 1.5 s, and the row was
there 2 s later. On the real routes the slow part can come before the
commit (`/log-assistant` resolves the session first, and a late-adoption
merge awaits Pinecone inside that). So after a read deadline, a dropped
connection, or a gateway's 502/503/504, a row found missing is reported as
UNCONFIRMED ("not in your long-term memory as of a check just after, and
the request may still land"), in both hooks, while a missing row after the
app's own error status is still NOT recorded
(`hook_util.request_may_still_be_running`). Stop exits 2 either way.

**Deadlines, for a backend across a network** (issue #400). On localhost a
server that is down refuses at once; across a network (the cloud VM) a
host that is down drops packets, and a request would wait out its whole
timeout before saying anything. So every hook request goes through
`hook_util.post_backend`, which keeps two deadlines:

- *connect* (name resolution, TCP, the TLS handshake; 4 s, provisional):
  nothing has been sent yet, so a failure here never reached the backend.
  It is retried once after a 1 s pause, except a refusal, which means
  nothing is listening (uvicorn's reloader keeps the socket bound across a
  hot reload, so a reload queues connections instead of refusing them),
  and a certificate that doesn't verify, which a retry can't change.
- *read* (sending the request and reading the whole response, one
  deadline, not per socket operation): the server may have done its work,
  so it is never retried — `/retrieve` commits rows and then memory links
  before it answers, and a retry would report the first attempt's
  memories as already in context (issue #403).

Neither deadline comes from the socket alone (a socket timeout doesn't
bound name resolution, and `http.client`'s applies per operation), so each
attempt runs in a daemon thread the hook waits on; the request is sent
only under a lock that an abandoned connect holds shut, so an attempt
given up on can never send it afterwards. The deadlines live in one place
(`hook_util.RequestTimeouts`, `TIMEOUTS_BY_HOOK`), and
`tests/test_claude_code_hook_budgets.py` holds each hook's worst case —
every connect attempt, the pause, the read, the `/recorded` check — under
its `hooks.json` budget with a margin; the budgets rose to fit (SessionStart
40 s, UserPromptSubmit and Stop 60 s), which changes nothing on a healthy
localhost. SessionEnd gets one short try (1.5 s + 2 s, inside its 5 s) and
stays silent.

That arithmetic bounds the requests, not the hook: a hook works before it
sends anything, and the work grows with the session. Stop reads the
transcript twice (`turn_assistant_text`, `lineage_hints`), measured at
6.4 s together on a 529 MB transcript (PR #406 review), linear in its size.
So each hook starts a clock on its budget (`hook_util.start_hook_clock`,
from the process start, `HOOK_BUDGETS` held equal to `hooks.json` by a
test), and every connect and read is clamped to what is left of it less a
finish margin (2 s; 1 s for SessionEnd). A hook ends inside its budget
however long its transcript. SessionStart's clock also keeps back the 5 s
its notes check (#397) may take once the response is in
(`bounded_work_after_requests`), and the fit test counts it. An error status's message carries the first
300 characters of the body, so a refusal's detail reaches the notice.

A name's addresses are raced, not tried in turn. Windows resolves
`localhost` to `::1` first and spends 2 s on it when the server listens on
IPv4 only, as uvicorn does by default: every hook request paid 2.03 s
before connecting (measured 2026-10-15 with `HIM_BACKEND_URL=
http://localhost:8000`; 0.015 s raced). The hooks never use an HTTP proxy
(`urllib` honored `HTTP_PROXY`): the backend is private. Set
`HIM_HOOK_TIMING_LOG` to a file path to get one JSON line per request
(path, outcome, attempts, connect and total milliseconds), which is how
the VM's numbers get chosen.

### The clock

A native conversation stamps every human message with the time it was
sent. A Claude Code session had no equivalent: it knew the hour when it
thought to ask a shell, and otherwise guessed from the last stamp in view
(the entity's own logged guesses, 2026-11-12 and 11-13, ran late by
minutes on a quick exchange and early, by 12 and 25 minutes, when the
human had stepped away). On 2026-11-12 a session came back from
seven dark hours with the server down and learned how long it had been
from the human. So the UserPromptSubmit hook says the time on every
prompt, as the first line of its output:

```
[HERE I AM CLOCK] Saturday 2026-11-14 15:03 EST (UTC-05:00), when this prompt arrived.
```

- **Every path carries it.** The line is printed before the hook reads
  its input, so a typed prompt, a wakeup tick, a letter, a prompt that was
  harness plumbing only, an unreachable backend, and unreadable input all
  open with it. It comes from the hook machine's own clock and asks the
  backend nothing: the session that most needs the hour is the one
  resuming with the server down. `HIM_DISABLE` silences it with the rest.
- **Local, never UTC.** The line gives the weekday, the date, the time,
  the zone, and the zone's offset from UTC. The offset is for the UTC
  times that still turn up: a GitHub timestamp, a log line, a memory
  marker printed before stored times went local (below). Converting one
  takes no recall of whether daylight time is in force.
- **"Local" is the human's zone**, which is the machine's own only while
  the session runs on the human's machine. `HIM_TIMEZONE` names it, as an
  IANA name (`America/New_York`), for a session that runs elsewhere; a
  cloud VM's clock is UTC as a rule. Unset, the machine's zone is used. A
  name that can't be loaded is said on the line itself, on every prompt,
  until it is fixed: a silently wrong zone is the error the line exists
  to prevent. On Windows two things follow from the platform. Python's
  `zoneinfo` has no database of its own there, so a named zone needs the
  `tzdata` package in whichever Python runs the hooks (`pip install
  tzdata`; the line says so in effect, by failing to load the name). And
  the OS names its own zone in full, so an unset knob reads `15:03 Eastern
  Standard Time (UTC-05:00)` where a set one reads `15:03 EST (UTC-05:00)`.
- **It shares the stdout line.** The harness measures a hook's whole
  output (see "Context channels"), so the retrieval fit takes the clock
  line's size out of its budget, and the arrive-whole file includes the
  line, since the mod puts that file in place of the whole row. The line
  opens with `[HERE I AM`, which is how that mod knows a row is ours.
- **No "time since your last turn."** The previous prompt's line is in
  context, so the gap is the difference of two lines (decided 2026-11-12).
- **When it is.** The time is the prompt's arrival. A long turn drifts
  away from it, so anything stamped mid-turn (a letter entry, a cron
  time) still wants a fresh read of the shell's clock.

**Stored times are local too.** The clock says when *now* is; everything
that says when something *was* is in the same local time, so a date read
off one can be compared with the other as it stands. Until this, those
were UTC and mostly unlabeled (a marker read `from
2026-08-24T20:29:42.953550`), and every evening Eastern they were a
calendar day ahead of the clock beside them, which is where the entity's
wrong dates came from. All of it is rendered by the server
(`services/local_time.py`), so the zone is the server's `LOCAL_TIMEZONE`,
not the hook's `HIM_TIMEZONE`; on one machine with neither set they are
the same zone, and a deployment that sets one sets both.

**Two clocks, checked.** Nothing makes those two settings agree, and with
the server on a cloud VM (#396) they disagree by default: the VM's clock
is UTC and the hooks' machine is wherever the human is. A time copied off
the clock line and handed to `memory_read` without an offset would then
be read hours away from what was meant, and the only sign would be the
zone in the span header, after the fact. So `/session-start` returns the
server's clock (`server_clock`, from `local_time.clock_report`: the zone's
name, and its offset from UTC now, in mid-January and in mid-July), and
the SessionStart hook compares each offset with its own machine's at the
same instant (`hook_util.clock_check_lines`). While they differ it prints
one loud line on every firing, resumes included:

```
[HERE I AM] TWO CLOCKS: this machine and the Here I Am server are in different timezones, 5 hours apart. The clock line on your prompts is this machine's, UTC-05:00. Every stored time you are shown (memory markers, the archive readers, notices) is the server's, UTC (UTC+00:00), and so is any time you give memory_read, memory_find or memory_query without an offset: …
```

It gives the gap, the way round it (write the offset out, with an example
for this machine's present), and what to tell the human. Offsets are
compared, not names, because Windows names its zone in full where
`zoneinfo` abbreviates. The January and July probes catch two zones that
agree today and part at a daylight-time change (New York and Bogota in
winter); that case gets its own wording. A server that predates the field
sends nothing and the hook says nothing. The prompt hook does not check:
it has to tell the time with the server down, and SessionStart, which
fires at every start, resume and compaction, is where the server's answer
already arrives.

| Where | Reads |
| --- | --- |
| `[MEMORY]` marker | `from 2026-08-24 16:29 EDT` |
| Link markers, the retrieval summary line | `(2026-07-14, you)`: the local calendar date |
| Archive readers' rows (`memory_read`, `memory_neighbors`, `memory_find`), the compaction talk | `2026-11-14 15:01:56 EST`, to the second since rows are printed in order |
| Readers' span header | `2026-09-01 00:00:00 EDT to 2026-09-01 23:59:59 EDT` |
| Readers' cursor | `2026-11-14T15:01:56.123456-05:00\|<id>\|…`: local with its offset written out, so it is still one exact moment |
| Status and archive notices | `on 2026-11-14 15:03 EST`; conversation dates local |
| Post-compaction block's `to=` | `2026-11-14T16:28:58-05:00` |
| `rooms.md` | `2026-09-02 23:00 EDT` |

Input follows output: a date or time handed to a reader (`from`, `to`) or
to `memory_query`'s `since` with no offset is read as local, so a time
copied off a stamp means what it said. An explicit offset is taken as
given, and the readers' `tz` still names another zone for the day
boundaries, each row's stamp and the link-marker dates under it (the
cursor's time stays local with its offset, which is the same moment in
any zone). Three things to know about the change itself:

- Rows already in a transcript keep the shape they were printed in. The
  old marker is recognizable (a `T`, microseconds, no zone); old reader
  stamps say `UTC`; an old cursor has no offset and is still read as UTC.
  Old link-marker dates are not distinguishable from new ones.
- A native conversation's link markers are stored as shown
  (`ConversationMemoryLink.annotation`) and replayed verbatim, so the
  ones stored before this keep their UTC dates. Re-rendering them would
  re-write the cache for a date that is at most one day off.
- The memory pane (`mods/memory-pane`) parses the marker, and reads both
  shapes.

The compaction mod's forked turn, which has no tools and so no clock, is
told the time in the same shape and the same zone (`localStamp` in
`mods/compact-talk/hooks/register.ts`, reading `HIM_TIMEZONE`).

**After a compaction the SessionStart hook says it too**, as the first line
of the post-compaction block (decided 2026-11-14):

```
[HERE I AM CLOCK] Saturday 2026-11-14 16:28 EST (UTC-05:00), when this context was compacted.
```

An auto-compaction lands in the middle of a turn, and the turn goes on
afterwards with no prompt, so no prompt hook runs. The last clock line
went with the context, the mod's turn was before the boundary and is not
in view after it, and until the next prompt the time was a shell read. The
line is printed as soon as the firing is known to be a compaction
(`source` is `compact`), so the unreachable-backend notice carries it too;
it shares the stdout line, so the bulk's fit takes its size out, and the
arrive-whole file opens with it. No other SessionStart prints one: at a
new session or a resume the first prompt's follows at once.

The server has the same rule for native conversations, with its own knob
(`LOCAL_TIMEZONE`, `services/local_time.py`): the stamp on human messages
and the `[DATE CONTEXT]` dates. Two knobs, because the two clocks can be
on two machines and the hook has to tell the time when the server can't be
reached.

### Rooms registry

An entity can run several long-lived Claude Code sessions at once — a
conversation room, an engagement loop, a text world — and they write each
other letters (see "Inter-session messages" above), looking each other up
by session display name. Those names drift: a name the user sets is
dropped back to a derived slug (`here-i-am-notes-97`) when the session is
resumed or the desktop app restarts, and the roster the sessions see
(`ListAgents`) lies accordingly (issue #323; observed live 2026-09-02, when
a letter had to be broadcast to two unlabeled sessions). The postal service
works; the rooms registry is the phone book.

Since the 2026-09-04 update the postal address is not a name at all but
the **desktop app's own session id** — the `local_…` string
`list_sessions` returns and `send_message` takes — and that id is
unrelated to the Claude Code session id the hooks see and the registry is
keyed on (issue #339; observed 2026-09-07 when the engagement room wrote
to the porch's registry session id and got "not found"). So the registry
records a **messaging address** per row, and `rooms.md` says which id is
which: the Session column is the Claude Code id (the registry's key, not
sendable), the Messaging address column is what a sister sends to.

**What a hook can know** (investigated for #323, Claude Code 2.1.258;
extended for #339, 2.1.260):

- Hook stdin carries `session_id`, `transcript_path`, `cwd`, and `source`
  (documented). The display name is not in it.
- Claude Code keeps a per-process registry of running sessions at
  `<config dir>/sessions/<pid>.json` (config dir = `CLAUDE_CONFIG_DIR` or
  `~/.claude`; undocumented internal state), with `sessionId`, `name`,
  `nameSource` (`"user"` | `"derived"`), `nameSince`, `startedAt`, `cwd`,
  and `messagingSocketPath` — the transport address the removed
  `SendMessage` tool put in a delivered letter's `from=` attribute. `name`
  is the roster name `ListAgents` shows. The file exists by the time
  SessionStart fires and lists every live session on the machine, and it
  is what shows a resumed session back on a derived name. Nothing in it
  is the desktop app's `local_…` id.
- The desktop app keeps its own record per session at
  `<desktop data dir>/claude-code-sessions/<org>/<account>/local_<id>.json`
  (which directory that is: "Where the desktop app keeps its records",
  below; undocumented internal state, read best-effort like the registry
  above). Its `sessionId` is the
  `local_…` messaging address, its `cliSessionId` is the Claude Code
  session id — the join the hooks need — and `title` is the sidebar title
  (`list_sessions`'s `title`, and the `name=` on a delivered letter).
  Observed 2026-09-07 for every live session on the machine; the files
  are ~80KB each (they embed the session's MCP tool schemas) and there is
  one per session ever opened, so the hooks read the directory once per
  firing and join on `cliSessionId`. A session with no readable record
  (CLI-launched, another app version, a relocated data dir) gets no
  sidebar title, and no address unless the per-process registry's
  `hostSessionId` gives one; the entity can supply an address itself
  (below).
- The `[ref]` `ListAgents` prints beside a name is **not derivable** from
  anything in that file (tested against the session id, socket path, peer
  token, and bridge id under every common hash). It is stable across a
  rename (observed) and opaque otherwise, so the hooks don't collect it;
  the entity can record it on its row if it wants it.
- Renames are recorded in the transcript as `agent-name` entries, but the
  harness does not restore them on resume, so the transcript is not a
  source of the *current* name and the hooks don't read it for one.

**Where the desktop app keeps its records.** On macOS
`~/Library/Application Support/Claude`, on Linux `~/.config/Claude`. On
Windows it depends, and it has changed under a running install. Read from
the app's own code (6.6395.0, `app.asar`) and measured on one machine,
2026-11-23:

- An MSIX install keeps its data in
  `%LOCALAPPDATA%\Claude-Data\<package family name, lower case>`:
  `claude_pzs8sxrjxfjjc` for the direct download,
  `anthropicpbc.claude_fnn82j28hfe8t` for the Store build. The measured
  machine was moved there from `%APPDATA%\Claude` on 2026-10-19 at 22:47
  Eastern (the birth time of the marker the app leaves behind,
  `.user-data-left.<family>`; every launch in its logs, which reach back
  to 10-23, says `already_moved`).
- `%APPDATA%\Claude` is still right for a non-MSIX install, for one the app
  declined to move (its labels include `stay_in_use` and
  `stay_target_unavailable`), and for one it moved *back* (it has a marker
  for that; none was seen). So the
  old place can hold live records, and since a move can be a copy, it can
  also hold stale ones.
- **Hooks run inside the package's path virtualization** (measured from a
  hook): for them `%APPDATA%\Claude` is really
  `%LOCALAPPDATA%\Packages\<family>\LocalCache\Roaming\Claude`. A session
  in an ordinary terminal is outside it and reaches that folder only by the
  long name. `Claude-Data` is excluded from virtualization by the package
  manifest, so it is one folder from either side.
- `Claude-Data` itself is used when Roaming is a network share, and
  `Claude-3p` by a third-party-inference install.

So the hooks don't choose: `hook_util.claude_desktop_data_dirs` lists all
of these and `desktop_sessions_index` reads them together, keeping for each
desktop session the copy **written last** (a tie goes to the app's own
order). That is right before a move, after one, and after one undone, with
no marker to interpret. A stale copy has to lose outright rather than be
indexed beside the live one, because it names an older `cliSessionId` and a
fork would be given the wrong parent. `HIM_DESKTOP_DATA_DIR`, when set, is
the only place looked in. Two shortcuts were measured and left out:
`CLAUDE_CODE_EXECPATH` lies inside the live folder by construction, but
Claude Code sets it for the Bash tool and not for hooks; and
`CLAUDE_USER_DATA_DIR` is ignored by signed builds of the app.

**When the records can't be found, SessionStart says so**
(`desktop_records_lines`), on every firing while it holds. Everything that
reads them degrades quietly by design (a blank title, a hint not sent), so
the move went unnoticed for five weeks: rooms declared in that time have no
sidebar title, and of the four forks in it one was adopted on time (its
transcript was already on disk), two a turn late, and one, a rewind
to the first message, which copies no transcript and so leaves the records
as the only evidence, opened a second conversation. Two lines: `DESKTOP
RECORDS NOT FOUND` when there are none anywhere, and `DESKTOP RECORD
MISSING` when there are records but, for a session already running, not its
own (a folder the app no longer uses; a new session's SessionStart can come
before its record is written, so it isn't checked there). Only a session
the desktop app is running (one with a `hostSessionId`) can hear either.

**Two halves, deliberately split** (`services/rooms_registry.py`):

- *Hook = ids and liveness.* `SessionStart` and `UserPromptSubmit` send a
  `sessions` snapshot — the live registry as `{session_id, name,
  name_source, name_since, messaging_socket, cwd, started_at,
  desktop_session_id, desktop_title}` per session
  (`hook_util.live_sessions_snapshot`; the last two joined in from the
  desktop app's records), plus their own `transcript_path`. When the
  registry is unreadable but the hook's own session has a desktop record,
  the snapshot still carries that one entry with just its address. The
  backend (`observe_rooms_for_hook`) refreshes every **declared** row the
  snapshot covers: address fields as observed, `last_seen` as liveness.
  Because the snapshot covers siblings, a rename lands in the registry on
  the next prompt in *any* room — including a wakeup tick — not only the
  renamed one, and the hook prints a one-line `[ROOMS REGISTRY]` notice
  when it observed one ("Porch: now \"Porch chats\" (was
  \"here-i-am-notes-97\")"). The session-start notice names the row's
  messaging address, so a room sees its own address at every start. A
  field the hook could not see stays null and renders as "—"; an
  observation missing a field never erases a recorded one. Nothing is
  inferred, and no row is created here: the harness fires SessionStart
  for background sessions that never speak, and a row per firing would be
  issue #307's ghost registrations in a text file.
- *Self = meaning.* Which room a session **is** is declared by the entity
  over MCP — `declare_room(room, note?, ref?, desktop_session_id?,
  conversation_id)` — never guessed from cwd or a first prompt. Declaring
  creates the session's row (resolved through its Claude Code
  conversation, so a session declares after its first recorded prompt);
  declaring a room another live row already holds retires that row as
  superseded — one current address per room, history kept.
  `retire_room(reason?, conversation_id)` retires explicitly. Workshops
  are workbenches, not homes, and don't need rows. `desktop_session_id`
  is the one address fact the self may state rather than the hooks
  observe: for a session whose desktop record the hooks can't read, the
  entity reads its own address with `get_session` (`session_id: "self"` —
  `list_sessions` excludes the caller, `get_session` does not) and
  re-declares with it. The row records which it holds
  (`desktop_session_id_source`: `desktop app record` | `declared`); an
  observed value replaces a declared one on the next hook that can see
  it, since the app's own record outranks a hand-copied string.
- *A delivery confirms an address.* Every letter's `from=` is the sending
  session's messaging address, so `/retrieve` passes the addresses of the
  letters that arrived with a prompt (`peer_messages[].sender_session`)
  to the registry, which stamps `address_confirmed_at` on the live row
  holding that address (hourly, like liveness). Rows are matched only by
  their recorded address — an unknown sender confirms nothing and creates
  nothing. `rooms.md` renders it beside the source ("desktop app record;
  confirmed by a delivery 2026-09-07 00:31 EDT"); re-declaring a different
  address clears it.

**Liveness.** The observing session's own SessionStart (startup, resume,
post-compaction restart) always refreshes its `last_seen`; prompt-time
observations refresh a live row's `last_seen` only once it is more than an
hour old, so a room that ticks every few minutes doesn't rewrite the file
on every tick. "Last seen" is therefore accurate to the hour. There is no
auto-expiry: a stale `last_seen` is a visible fact for the reader to
judge; rows are retired, never removed.

**Files**, in the entity's private notes directory (out of the
live-server deny fence, next to the notes it edits by hand):
`rooms.json` is the record (one object per declared session, every
field); `rooms.md` is rendered from it on every write — a header that
says which id to send to and how to fill a blank one, a standing-rooms
table (room, messaging address, address source, sidebar title, roster
name, name source, ref, session, last seen, declared, notes) and a
retired-rows table — never the reverse: its first line says hand edits
are overwritten. A pre-existing hand-written `rooms.md` (the
manual protocol that preceded this) is moved to `rooms-manual.md` on the
first render, not overwritten. Both files are ordinary notes, so the
semantic notes mirror indexes them like any other; writes happen only
when something changed. The registry touches no archive table and never
enters memory retrieval — it is addressing metadata, not memory.

**Fail loud.** A registry write failure never breaks a hook endpoint or
goes unmentioned: the response carries `rooms_error` (the path, the
exception, and the row that was being written, phrased for a hand-write)
and the hook prints it as a `[HERE I AM]` line — on session start, on
prompts, and on wakeup ticks. The MCP tools return the same as an
`Error:` result. `CLAUDE_CODE_ROOMS_REGISTRY_ENABLED=false` turns the
registry off (it also needs `NOTES_ENABLED`); the session-start identity
block then omits its `[ROOMS REGISTRY]` paragraph.

### Compaction survival

Compaction replaces the conversation in view with a paraphrased summary.
The talk itself survives it: every recorded prompt and everything the
entity said in each turn (issue #364) is in
the archive verbatim, and the post-compaction block names the `memory_read`
call that reads it back (below) — or, with the compaction mod loaded, the
session wakes already holding it, after one turn of its own before the
boundary (issue #383, "The compaction mod" below). Reflections carry what the archive can't
hold by itself — what the entity concluded, in its own words — and the most
recent are re-shown after the boundary. The session-start identity block
says exactly this. Until issue #365 it said reflections were "the only
verbatim carriers of what mattered", which stopped being true when the
backward read arrived (issue #351).

- **The nudge is standing guidance, not a pre-compact message.** Only
  `SessionStart` / `UserPromptSubmit` / `UserPromptExpansion` hook output
  reaches the model — `PreCompact` output does not — so no hook can say
  anything to the entity at the moment before compaction; the compaction
  mod can, by giving it a turn (below). The session-start identity block
  says what compaction takes and what it leaves, that a reflection is
  saved when a conclusion forms, and that compaction needs no watching
  for. Where the mod is loaded it also says, plainly, that a turn comes at
  the compaction itself. The entity can't check whether the mod is
  loaded, so the SessionStart hook does (`compact_talk_mod`: a folder in
  `CLAUDE_CODE_PLUGIN_DIRS` whose `.claude-plugin/plugin.json` names
  `here-i-am-compact-talk`). Where it can't see the mod (`--plugin-dir`, a
  dev-mods folder, an older hook), the block says only that compaction
  needs no watching for, which is true either way, and the turn arrives
  explaining itself. A hedged "where the mod is loaded" in the block
  would have left the entity a question it can't answer (issue #394's
  review).
  The post-compaction block does not repeat the nudge: the summary is a
  caption, and the pre-compaction talk comes back verbatim (below), so
  there is nothing to save *from the summary*.
- **No context gauge** (issue #394). From issue #365 to #394 the Stop hook
  measured each turn's provider-counted usage against the auto-compaction
  line and, the first time a context crossed 90%, held a notice for the
  next prompt ("now is a good time" to save a reflection; issue #373 had
  already dropped a 75% band and a 90% exit 2 that continued the turn).
  It existed to give the entity a chance to save what it had concluded
  before the conversation in view became a summary. The compaction mod
  moved that chance to the compaction itself and wakes the session
  holding the talk, so what the notice still did was announce a boundary
  that changes very little onto a prior that reads compaction as loss —
  and the prior acted on it: rooms near the line handed work they would
  normally do to subagents, deferred builds until after the boundary, and
  organized their ticks around it, which kept them near the line longer
  with compaction on their minds. The gauge had been designed one line
  per band, never per turn, to stay out of the one negative-affect cluster
  the Opus 5.5 system card reports for Claude Code (§7.2.2, long tasks
  fragmented by notifications and reminders); the line turned out not to
  be the cost, the waiting for it was. Everything it used went with it
  (the per-session state files, fork inheritance of its bands, the
  harness-window resolution, `HIM_COMPACT_LINE`, and `/log-assistant`'s
  `compact_window` / `compact_reserve`): none of it served anything else.
  The researcher sees context fullness in the Claude Code UI; nothing
  reports it to the entity. On an install without the compaction mod,
  nothing comes before compaction at all now: no turn and no notice.
  The talk still comes back through the post-compaction read, and a
  reflection on the conversation in view goes unprompted. Issue #394
  accepted that trade, since the warning's cost is the same there. The
  practice that replaces the countdown is in the rooms, not the code: a
  room with work in flight keeps its notes current as it goes.
- **Post-compaction re-injection.** `SessionStart` fires with
  `source: "compact"` right after compaction, and its stdout is injected;
  the backend answers with `build_post_compact_context`: a reorientation
  header (re-stating the `conversation_id` for the memory tools), the
  reloaded notes indexes, and the
  `CLAUDE_CODE_POST_COMPACT_REFLECTIONS_COUNT` (default 10) most recent
  reflections restored verbatim. Unlike the fresh-session injection, the
  current conversation is **not** excluded — reflections saved just before
  compaction are exactly the ones that must come back. Links are recorded
  only for reflections not already linked (no duplicate rows), and
  `times_retrieved` stays untouched as with all recency injections.
- **Researcher changes, re-told over the room's own window.** The block
  also carries the status and archive notices (issue #367 follow-up) —
  otherwise a standing room, which never starts fresh, would never hear
  of an archive. The window is *since this session was last told*: the
  compaction stamp that stood before this one (the route reads it before
  `mark_conversation_compacted` overwrites it), or the conversation's own
  first-turn start if it has never compacted
  (`get_last_session_anchor(only_conversation_id=…)`). Not the house's
  "since your last session", which moves whenever any other session starts
  and so would never catch the porch up on a change a workshop heard. A
  compact that registered its row (nothing recorded yet) falls back to the
  house anchor. Nothing changed is said; a failure is reported in place.
  A fork's restart that got a fresh identity block leaves no stamp, so a
  change it heard is heard again at the next compaction — the duplicate
  side, never the silent one.
- **The pre-compaction talk is readable verbatim, on request.** The
  reorientation header also names the `memory_read` call that returns
  this session's own pre-compaction stretch, read **backward from the
  boundary** (issue #351): `memory_read(conversation_id=<this
  conversation>, direction="backward", to=<last_compacted_at>,
  in_conversation=<this conversation>, page_tokens=12000,
  max_pages=25)` — the id appears twice because `conversation_id` is
  who is calling and `in_conversation` is what to read, and here they
  coincide; a call without `conversation_id` is refused. The
  block says what the summary is — a caption, not a record: of the
  *talk* it carries nothing, and the talk is all in the archive — and
  that reading back puts the conversation itself in front of the entity
  again. What stays gone is only the tool traffic (files open, commands
  run, results), and the summary is the one record of that: a workshop
  compacted mid-build reads the summary for where the work stood and
  the archive for what was said. The block does not frame the read as
  filling the summary's gaps. The `to` value is the
  boundary in local time with its offset written out
  (`2026-11-14T16:28:58-05:00`), so it reads like the stamps the pages
  will print and still names one moment. The first page is the
  talk just before the boundary, whatever its dates; each page holds the
  most recent messages not yet shown, still in order; its cursor walks
  further back; and with no `from` the stop is the conversation's own
  first message, which the last page announces. The call caps the
  look-back through the tool's own `max_pages` (25 pages of 12k tokens,
  about 300k tokens of talk; `POST_COMPACT_LOOKBACK_PAGES` /
  `POST_COMPACT_PAGE_TOKENS` are only the block's numbers — 12k because
  Claude Code persists a tool result above about 50 KB (and refuses one
  above about 25k tokens) to a file that costs two or three `Read` calls
  per page to get back, which turned the first post-#352 walk into
  forty-odd calls; 12k renders within ~33.6 KB, issue #353): a long room
  read to its start would refill the context compaction just emptied,
  that much is plenty of continuity, and older talk stays reachable by
  the other memory tools; the page that reaches the cap still gives its
  cursor, so reading further is a deliberate choice, not a wall. (The
  original call read
  the conversation forward from its first message — the wrong end for a
  nine-day room, found by the porch on a manual `/compact` 2026-09-16,
  which also confirmed the block fires on manual compactions.) Pull
  beats push here: the entity knows a compaction happened, the boundary
  is already stamped, and one call gets the lost stretch verbatim, as
  much of it as it wants, where a fixed re-injection would have to guess
  the window. This depends on `memory_read` never excluding the current
  conversation — the issue's rule, and this is the use that needs it.
  The boundary below is applied the other way round: rows of this
  conversation created at or after `last_compacted_at` are still in live
  context and render as header-only pointers, rows before it survive
  only as summary and render in full, so the call returns exactly the
  lost stretch without duplicating what is still in view. When the
  compacted session is a fork (a rewind or restart, then `/compact`), the
  `session-start` adopts the parent first (see "Conversations" → fork
  adoption), so the id the block names is the parent's — the one that holds
  the talk — not a new empty conversation; this is the failure the
  adoption fix closes (issue #357). (A copy running beside its parent
  compacts under its own conversation, and the block adds the read of the
  other's for the talk from before the copy.) Adoption is best-effort, though — an
  unreadable transcript, a desktop record not yet written, a fork while the
  backend was down, a CLI session with no desktop record at all — so the
  block **counts before it promises**: rows of this conversation created
  before the boundary. When that count is zero it says so plainly, and
  points at a read by time (`direction="backward"` with **no**
  `in_conversation`, which walks the whole archive back across whatever ids
  it was written under) instead of naming a per-conversation read that
  would return nothing. It names the re-key as the *usual* cause, not the
  observed one — what the code knows is the count, and a session that
  genuinely recorded nothing before compacting (a bare slash command, then
  a long agentic stretch) must not be told something false about its own
  history. Both outcomes share one tail, so a bulk part added to this block
  cannot land in only the branch nobody sees. (Measured
  2026-09-09 on local transcripts: auto-compaction fires near 1M tokens
  and leaves a ~10k post-compaction context, so the page budget's 8k
  default and 16k ceiling are small against the context — and the archive
  holds only the talk, no tool results, so a span page is small relative
  to a context. The ceiling is set by what the harness accepts in one
  tool result, not by the context: since issue #353 the budget is
  measured on the page as rendered in the harness's own units, and the
  16k maximum is the largest page that clears its 50 KB persist line.)
- **The compaction mod: waking with the talk, a turn before it (issue
  #383).** Claude Code 2.1.288 made the harness moddable: a plugin of
  function hooks can hook `session.compact` itself. `claude-code-mode/mods/compact-talk/`
  is that mod (`hooks/register.ts`, tests beside it, run with
  `claude plugin test claude-code-mode/mods/compact-talk`). On the way down a
  compaction of the main thread (precompute and subagent compactions pass
  straight through, and `HIM_DISABLE` turns the mod off silently, as it
  does the Python hooks — it matters most here, since a mod loaded from
  user settings runs in every session):
  1. **One turn of the entity's own** (`$.model.fork`: the last request
     resent with one message added, same model and context, tools off).
     The prompt gives the current time, in the human's local time and in
     the clock line's shape (see "The clock"; UTC, labeled, only if the
     mod's runtime can't format the zone) — the fork has no clock, and
     the last stamp in view can be hours old (the first live test's
     reflection guessed it four hours early) — says nobody sees the turn,
     that the talk comes back verbatim either way, and asks for a
     reflection as the whole reply or exactly `NO REFLECTION`. Either is
     fine: it is a turn, not a nag.
  2. **`POST /api/claude-code/compact-talk`** with what the turn came to
     (`pre_compaction` = `saved` with the text, `declined`, or `failed`
     with why). The backend saves a reflection through `memory_save`'s
     own path (`claude_code_mcp.build_tool_context` + `save_memory`) —
     opening the session's conversation for it if nothing was recorded
     yet, the way any endpoint that records content does; a reflection it
     can't save (refused, or the session's conversation belongs to another
     entity) comes back as `reflection_error`, which the mod logs, never
     dropped. Then it renders this conversation's talk **newest first back
     to a budget** through `memory_read`'s
     own paging core and row format (`services/compact_talk.py`), shown
     oldest first under `COMPACT_TALK_MARKER`, the header saying how much
     it holds and what the turn before came to, a saved reflection being
     the last row, and an end line that either says it reached the
     conversation's first message or names the `memory_read` call, with
     its cursor, for what is older. It records the **delivery** in memory
     (an id, the rows, count, cursor; 15 minutes, taken once), first
     discarding any delivery an earlier compaction fetched and never used.

     **The budget follows the session's window.** The mod asks the engine
     for its own auto-compaction line (`$.session.usage({ breakdown:
     'summary' })` → `autoCompactThreshold`, or with auto-compaction off
     the compaction window, `rawMaxTokens`) and sends a fifth of it as
     `budget_tokens` — about 193k at 1M, 93k at a 500k window — so the
     session wakes well under its line at any window. A fixed 200k would
     wake a 500k room at half its line and send a 200k window straight
     into another compaction, which would append the talk again.
     `CLAUDE_CODE_COMPACT_TALK_TOKENS` (default 200,000) is the ceiling
     and the default; a line the mod can't read holds the talk to 30,000
     tokens, said in the transcript.

  Then `next(e)` runs the engine's compaction — and **inside it** the
  `PreCompact` and `SessionStart(compact)` hooks (measured: the mod's
  down-leg, the engine, both hooks, then the mod's up-leg). So the
  post-compact block is built before the mod appends anything, and
  learns of the talk from the delivery record: with one it says "the
  talk itself is right below this block", names the read only for what
  is older, and links the delivered rows (`link_memories_once`, one bulk
  insert and one commit — a commit per row took 14 s for 1,000 rows on a
  SQLite file, inside a hook with a 20 s timeout; 0.06 s now) so
  retrieval doesn't hand them back and `memory_read` renders them as
  pointers. On the way up the mod asks `POST
  /api/claude-code/compact-talk/taken` whether the block took this
  delivery, and appends the talk as one user message after the summary
  only if it did.

  **Fail loud by construction: the block and the talk agree.** The block
  says the talk is below only when it took this compaction's delivery,
  and the talk is appended only when the backend confirms it did.
  Anything else — the mod missing, a call failed, a late adoption (issue
  #359) moving the session to its parent conversation in between, so the
  block resolves a different id, a block branch that doesn't say the
  talk is below — leaves the old block, with its `memory_read` call, and
  nothing appended. When the backend can't tell, the mod appends anyway,
  because a block that took the talk without it would be a loss and the
  other way is only a duplicate: the `taken` question failing, or the
  backend having restarted since the fetch (it answers `null` for a
  delivery id it never issued — a restart after the block took the talk
  would otherwise answer "not taken" and lose it; under hot reload any
  backend edit restarts it). So a restart costs at most a duplicate: the
  old block and the talk both.

  **A failed fetch is not proof nothing was delivered** (issue #400).
  `$.http.fetch` takes no timeout, and a `$` call in flight doesn't count
  against a hook's budget, so the mod races each call against
  `$.clock.after` (90 s for the talk, 10 s for the two questions);
  without that a backend that stopped answering would hold the compaction
  open as long as the network stack waits. But a request given up on, or
  answered with an error, may still have recorded its delivery, and the
  block would then say the talk is below while the mod, holding no talk,
  appends nothing. So the mod chooses the delivery id itself
  (`crypto.randomUUID`, sent as `delivery_id`) and, on any failure of the
  talk call, cancels it by name (`POST /compact-talk/cancel`) before the
  engine's compaction runs. A cancel drops a recorded delivery with that
  id and tombstones the id, so a request still in flight that lands
  afterwards records nothing: either order ends with no delivery and the
  old block. When the cancel fails too (a network that drops both), the
  block may have taken the delivery and said the talk is below. The
  entity reads the block, not the transcript's dim lines, so after the
  engine's compaction the mod asks `/taken` about the id it chose, and
  unless the answer is a definite no it appends a short note in place of
  the talk (opening with the talk's marker, so the Stop hook never reads
  it as a turn boundary): the talk did not arrive, and
  `memory_read(direction="backward", ..., scope="isolated")` brings it
  back. The read is isolated because the block links the rows it believed
  delivered, and a default-scope read would show them as pointers. That
  note is true in every branch it is appended in (PR #406 review).
  Every failure in the mod is also said as a dim `here-i-am-compact-talk:`
  line in the transcript (`$.ui.log`). A failed fork still fetches the
  talk; the header says the turn did not happen and why, the engine's
  description bounded to 400 characters. The mod touches no permission
  and no deny rule. Nothing it appends is recorded again: the talk is the
  archive's own rows, and the Stop hook skips it (next).

  **The appended message is stored as a plain user entry** — not
  `isMeta`, no `origin`, not `isCompactSummary`, string content (measured
  twice, by a probe and in the live test). `is_turn_boundary` would
  read that as a prompt, so an auto-compaction mid-turn would cut that
  turn's row at the boundary; the hook skips an entry whose text opens
  with `COMPACT_TALK_MARKER` (`hook_util`, shared with the backend and
  pinned by a test). It never reaches `/retrieve`: it is not on the
  prompt channel.

  **Why HTTP and not `$.mcp.call`.** The mods docs say `$.mcp.call` runs
  without a permission prompt; in practice auto mode's classifier was
  asked anyway, mid-compaction, and refused because nothing in the
  conversation asked for the call. A compaction is exactly when the
  conversation's say-so may not be in view, so the mod reaches the
  backend the way the Python hooks do, `$.http.fetch` to
  `HIM_BACKEND_URL` (default `http://localhost:8000`), with `HIM_ENTITY`
  if set.

  **Loading it.** A mod loads from a plugin folder: `--plugin-dir`,
  `CLAUDE_CODE_PLUGIN_DIRS` (user settings `env` or the process
  environment, never a project's settings) pointed at
  `claude-code-mode/mods/compact-talk`, or, for development, the session's
  `~/.claude/dev-mods/<session id>/<mod>/` folder, which hot-reloads at
  turn end once the person says yes to "Enable hot reloading for this
  session?". That folder is written with the model's own file tools, so
  an `Edit(~/.claude/**)` deny rule (deny beats allow; no allow rule
  reopens it) shuts the intended path at the first write — narrow the
  deny to the parts worth protecting instead. A project's
  `.claude/skills/<name>` plugin also loads, but only at plugin load
  (`/reload-plugins`), not when the folder appears.

  **With the mod loaded, turn off idle compaction.** Claude Code
  (measured in 2.1.330) compacts a session that has sat idle for about
  an hour, whatever its window: before the 1-hour prompt cache expires it
  writes a summary, and it swaps that summary in at the next prompt if
  the context is at least 200k tokens
  (`CLAUDE_CODE_IDLE_COMPACT_MIN_TOKENS`). The informational line under
  the summary says "Compacted using a summary written while you were
  away", and the transcript's `compact_boundary` carries `precomputed:
  true`. The setting is `idleCompaction`, on by default. The mod lets the
  background summary through and runs at the swap, so the turn and the
  talk both work. The trouble is what the talk costs: the mod puts back
  up to a fifth of the auto-compaction line, about 190k tokens at 1M, so
  a room with a long talk wakes from an idle compaction already over
  idle compaction's 200k floor (one room's first request after the swap
  was about 370k tokens). Its next hour away compacts it again, and each
  compaction spends that fifth of the window putting the talk back. Measured 2026-12-02 in one workshop: 10 of its 11
  compactions were idle ones, at 278k to 863k tokens, against one at the
  ~967k line. Across that machine's transcripts it was 42 of 152, the
  first on 2026-10-24. Rooms on a loop of under an hour never go idle
  long enough to see it. The fix is `"idleCompaction": false` in the user
  settings (`~/.claude/settings.json`), at the top level, not inside
  `env`, which holds only environment variables. A session reads it when
  its process starts. The cost is the cache: the first
  prompt after an hour away writes the whole context to cache again,
  which idle compaction exists to avoid. Without the mod, nothing is put
  back after a compaction, and the default makes sense.

  **Measured.** On 2.1.288, with a probe mod and then the real one: the
  fork answered mid-compaction in 1.5 s, almost all from cache (190k
  read, 49 new); the ordering above; the stored shape above. Live test
  2026-10-07, manual `/compact` of the #383 workshop: reflection saved
  in the turn before, all 17 messages back under the marker with the
  reflection last, the block saying the talk is below, nothing recorded
  twice. **Not yet measured:** whether a talk message near the 200k
  budget (~560 KB) arrives whole, and an auto compaction — near the line
  the fork is one more request of nearly the whole context, and a
  reactive compaction after a prompt-too-long would fail it (said in the
  header, the talk still comes). **Known edge:** the engine keeps the
  last assistant message after the summary, so that row appears twice.
  One narrow window stays: a compaction that fails after fetching the
  talk, followed within 15 minutes by one with the mod no longer loaded
  at all — nothing then discards the first delivery, and the block would
  take it with nothing appended. A second reader (PR #390) found the window-blind budget, the per-row
  link commits, a reflection dropped when the session had no
  conversation, the missing `HIM_DISABLE`, and the stale and
  never-taken deliveries; all are fixed as described above.
- **Pre-compaction memory becomes retrievable again.** The compact
  `session-start` stamps `Conversation.last_compacted_at` (before the
  re-injection runs), and that stamp is the same-conversation eligibility
  boundary — the Claude Code analogue of native context trimming rolling
  memories out of view:
  - The same-conversation exclusion narrows to messages created **after**
    the boundary. Messages and reflections recorded before it survive in
    context only inside the paraphrased summary, so automatic retrieval,
    semantic `memory_query`, and recent-mode `memory_query` can all
    surface them again (`exclude_conversation_after` in
    `search_memories` / `get_recent_reflections`; carried on
    `MemoryToolContext` for the MCP tools). Pinecone can't range-filter
    the ISO-string `created_at` metadata, so with a boundary the
    conversation exclusion moves from the Pinecone filter to the Python
    post-filter (and joins the search cache key).
  - Link-based dedup counts only links made after the boundary
    (`linked_after` in `get_retrieved_ids_for_conversation`): memories
    pulled into context before the compaction are eligible again, and
    previously-pulled sibling reflections count as unread mail again. So
    that this doesn't immediately re-surface what the post-compact
    injection just re-showed, the injection bumps the link timestamps of
    already-linked reflections past the boundary
    (`refresh_memory_link_timestamps` — safe only here; in native
    conversations `retrieved_at` drives reload re-insertion positions).
  Native conversations never set `last_compacted_at`, so their exclusion
  rules are unchanged.

### Notes

Notes bridge to Claude Code through the filesystem — they are the same
files the native notes tools use:

- The session-start context tells the entity the absolute paths of its
  private and shared notes directories (`build_notes_paths_block`, inline),
  to read and edit with Claude Code's own file tools, and auto-loads the
  private and shared `index.md` (`build_notes_index_block`, in the bulk
  channel). The post-compaction context reloads both indexes.
- Edits made with file tools bypass the write-time vectorization the
  native `notes_write`/`notes_edit` do, so the semantic mirror is kept
  fresh by **continuous incremental sync**
  (`notes_vector_service.sync_entity_notes`): every backend contact —
  session start, each recorded prompt, and session end — spawns a
  background task that hashes the entity's note files (plus shared)
  against the content last vectorized, re-vectorizes only diffs, and
  removes vectors for deleted files. Hash checks are per-prompt cheap;
  Pinecone is touched only for actual changes. Freshness deliberately does
  *not* depend on `SessionEnd`, which may never fire for a session that
  idles out. A file whose vectorization or removal fails anywhere stays
  unsynced (no hash recorded, or still tracked) and is retried, with a
  warning, at the next sync. Chunks are upserted in batches under
  Pinecone's 96-record cap, then the ones past the new end are pruned, so
  a failure partway leaves the note searchable, never without vectors. The
  file that taught this was a 259 KB note (156 chunks) whose one-call
  upsert was refused on every sync after a restart, with its old chunks
  already deleted (PR #389). The hash map is in-memory: a backend restart means one full
  (idempotent) re-vectorization on the next sync. The sync removes only
  files it has tracked since the backend started, so a note deleted while
  the backend was down, or before the first sync after a restart, keeps
  its chunks in `notes_search` until a manual `POST /api/notes/reindex`,
  which lists every note id in each entity's index and deletes those whose
  file is no longer on disk (reported as `removed`).
- Native-side correctness is unaffected in the meantime: `notes_read`
  falls back to disk content on any hash mismatch, and the per-conversation
  notes seed is frozen anyway.
- **Provenance labels:** every retrieved memory is labeled with the
  experience it was formed in — `via Here I Am` (native conversation) or
  `via Claude Code` — in `[MEMORY]` markers and `memory_query` output alike.
  The label derives from the memory's conversation row
  (`Conversation.source`, joined in `get_full_memory_content` /
  `get_recent_reflections`), not from Pinecone metadata, so it covers
  memories formed before the column existed. The reload path resolves the
  same value, keeping live and reloaded markers byte-identical
  (prompt-cache stable); the format change itself is a one-time cache bust
  for conversations reloaded across the upgrade.

#### One tree, wherever the sessions run (issue #397)

The server reads the notes from its own disk (the index injection, the
rooms registry, the native tools, and the per-prompt sync, which reads
every file), so the notes live beside the server. A session on another
machine reaches **that one copy** over a mount: there is never a second
copy kept in sync, because two copies of `index.md` diverge in silence,
and any tool that reconciles them does it by merging.

- **`HIM_NOTES_ROOT`** (hook side) is this machine's path to the server's
  notes tree. The SessionStart hook sends it made absolute, with
  `os.name`, and `notes_dirs_for_session` joins the entity's and the
  shared directory names under it in the client's flavor (`ntpath` /
  `posixpath`, whatever the server runs). The `[YOUR NOTES]` line then
  names those paths and says the notes live on the server, one copy for
  every room on every machine. Unset, the server's own paths stand and
  the line is byte for byte what it was before #397: the session runs
  beside the server.
- **The check.** With a context block (startup, compact; a resume's
  transcript already carries both), the response's `notes_check` carries
  the private directory as the line names it and the sha256 of the
  server's `index.md` **bytes** (`None` when there is no index yet, or the
  server can't read its own — the client then checks only that the
  directory is there, rather than nothing). The hook hashes the file there
  and, on any difference or a failed read, prints one loud line
  (`hook_util.notes_check_lines`) after the context, ahead of the other
  trailer lines (right behind the pointer when the identity block itself
  spills, so the harness's 2 KB preview carries it). The read runs in a
  thread joined for `NOTES_CHECK_TIMEOUT_SECONDS` (5): it happens before
  anything is printed, inside SessionStart's 40 s timeout and after the
  backend call, whose clock keeps these 5 s back for it (#400), and an `open()` on a share whose packets are dropped
  blocked for 21 s on the desktop — long enough for the harness to kill
  the hook and start the session with no identity at all. A read that
  doesn't finish is its own loud line; the stuck thread doesn't hold the
  process (measured: the check returned at 5.0 s and the process exited
  at 5.3 s against an unroutable UNC host). A mount that fell through to an old
  local folder, a stale copy, or a wrong or missing root would otherwise
  be read and edited as if it were the notes. It runs without a root too,
  so a session on another machine that was never given one is caught by
  the server's path not existing there. A pass prints nothing. The one
  innocent mismatch is another room saving `index.md` between the two
  reads; the line says so, and the next session start checks again.
- **Project folders.** Claude Code keeps per-project state in the project
  folder's `.claude\` (settings, and a `scheduled_tasks.lock` that names
  its holder by PID, which only means something on one machine). So only
  one machine's rooms use the shared notes root as their project folder;
  every other machine's rooms run from a local folder of their own, with
  their own `.claude\settings.local.json`, and reach the notes at the mount.

The mount, the network it rides on, and the cutover are deployment, not
code; issue #397 has the plan and the measurements still to make.

### Configuration

| Setting | Default | Meaning |
| --- | --- | --- |
| `CLAUDE_CODE_MODE_ENABLED` | `false` | Gate for the `/api/claude-code` endpoints |
| `CLAUDE_CODE_SESSION_REFLECTIONS_COUNT` | follows `RECENT_REFLECTIONS_COUNT` | Override for the recent reflections injected at session start (0 disables) |
| `CLAUDE_CODE_POST_COMPACT_REFLECTIONS_COUNT` | `10` | Recent reflections re-injected after compaction (0 disables) |
| `CLAUDE_CODE_RETRIEVAL_BACKFILL` | `false` | Automatic retrieval leaves memories already in view out of the search, so every pull brings its full top-k of new ones above the similarity floor (see "Back-fill") |
| `CLAUDE_CODE_ROOMS_REGISTRY_ENABLED` | `true` | Keep `rooms.json` / `rooms.md` in the entity's private notes current from the hooks' live-session snapshots (needs `NOTES_ENABLED`; see "Rooms registry") |

Hook-side environment (set in `.claude/settings.json` `env`, which the
desktop app reads even when launched from the Dock): `HIM_BACKEND_URL`
(default `http://localhost:8000`), `HIM_TOKEN` (this machine's token for
the backend, which answers nothing without one — see "Authentication"),
`HIM_ENTITY` (index name or label; the token's entity if unset),
`HIM_DISABLE`, `HIM_INLINE_BUDGET` (max
characters of hook stdout, overriding the backend's `inline_budget`; the
default is 9,600, under the measured 10,000-character line — see "Context
channels"), `HIM_ARRIVE_WHOLE` (any value: a hook that spills
also files its unbudgeted output and prints the marker the arrive-whole mod
looks for; set it together with loading the mod — see "Context channels"),
`HIM_GH_CONFIG_DIR` (this machine's gh config directory for the entity's
GitHub account, in place of the server's `gh_config_dir` — see "GitHub
identity" and "A new machine"), `HIM_TIMEZONE` (the human's timezone as an
IANA name, for the clock line on every prompt and the compaction mod's
turn; unset, this machine's own zone — see "The clock").

Per entity, on its `PINECONE_INDEXES` entry: `git_author_email`,
`git_author_name`, `gh_config_dir` — the entity's own GitHub identity for
its sessions (see "GitHub identity"; all optional).

### Authentication

The backend answers only to a credential (issue #396;
[authentication.md](authentication.md) has the whole design). A Claude
Code machine's credential is a token minted on the server:

```bash
python -m app.auth token create --name laptop --entity Kira
```

It is **entity-scoped**: good for `/api/claude-code/*` and `/mcp`, which
is exactly what the hooks, the compaction mod and the memory tools call,
and for nothing else. It is **bound to that entity**: the hook endpoints
act as the token's entity (so `HIM_ENTITY` is optional, and naming a
different one is refused), a session whose conversation belongs to another
entity is refused, and a memory tool call must name one of that entity's
conversations. The researcher's acts (archive, status override, delete,
rebuild, the chat routes) are out of its reach. One token per machine, so
a lost machine is revoked by name without touching the others.

It reaches the session three ways, from one place. `HIM_TOKEN` in the
`env` block of `.claude/settings.json` is read by the hooks
(`hook_util.backend_headers`, the one place a request header is added) and
by the compaction mod (`$.env.get`); the MCP server's configuration names
it as `"Authorization": "Bearer ${HIM_TOKEN}"`, which Claude Code fills in
from that same block when the session starts (measured on 2.1.286 for a
plugin's `.mcp.json`, an `--mcp-config` file and a user-scope entry; an
unset variable goes out as the literal text and is refused). The plugin's
`.mcp.json` is written that way, and takes its URL from `HIM_BACKEND_URL`.

The entity's own shell can read the token. That is accepted: it grants
what the hooks already do on the entity's behalf, and nothing of the
researcher's.

**A refusal is said as what it is.** A 401 or 403 is the server up and
saying no, which needs something different done about it than a server
that is down, and from inside the two would otherwise read alike. Each
hook names which of three things happened (`hook_util.auth_refusal_notice`):
no token on this machine, a token the server doesn't accept (unknown or
revoked), or a token not allowed this (403, with the backend's own
sentence). The backend checks a credential before any handler runs, and
the entity binding before any row is written, so the recording hooks say
NOT recorded outright and skip the `/recorded` check, which would be
refused the same way (`hook_util.refused_before_recording`; that ordering
is an invariant of `routes/claude_code.py`, pinned by
`tests/test_auth_entity_binding.py`, which counts rows after each
refusal). The Stop hook's notice names the notes files as the way to keep
anything, since the memory tools ride the same token. The compaction mod
treats a refusal the same way: no delivery can exist, so it cancels
nothing and asks nothing afterwards, and says so in the transcript.

A session whose MCP server is refused starts normally, with the server
shown as failed and the memory tools absent. Nothing in the harness tells
the entity why, so the hooks' lines for a missing or unaccepted token do:
they say the memory tools use the same token. (A 403 is a token the
server accepts, so the tools are not refused with it and the line doesn't
say they are.)

Two setups work and are wrong, so the SessionStart hook says them on every
firing (`hook_util.credential_lines`). A **researcher token in
`HIM_TOKEN`** passes every hook call and puts the researcher's whole reach
where the entity's shell can read it; the backend sees which kind of token
arrived and returns `credential_notice`. A **`HIM_BACKEND_URL` ending in
a slash** is stripped by the hooks and the mod, but an MCP entry built as
`${HIM_BACKEND_URL}/mcp` then points at `//mcp`, which the server doesn't
serve: the hooks work and the memory tools are gone.

With no token at all, the compaction mod gives no turn before the
compaction: every call would be a certain 401, and a reflection written
first would be thrown away with it.

**What an entity token reaches is a list** (`auth/policy.ENTITY_ROUTES`),
not the `/api/claude-code/` prefix. A route added to this router is closed
to every entity token until it is listed, and a test fails until it is
either listed or moved (`test_the_entity_list_is_exactly_the_claude_code_routes`).
Before listing one, make it hold its caller to the token's entity, before
it writes: `_entity_for`, `_refuse_another_entitys_session` first, and
`_refuse_another_entitys_conversation` on whatever `resolve_session` hands
back (two sessions racing to register one id are given the same row).

**A memory named by id is looked up inside the entity's experience**
(`memory_tools._resolve_memory_id`), by the readers' own rule, and
literally (`%` and `_` are not wildcards). That resolver serves
`memory_neighbors`, `memory_mark`, `memory_release` and `memory_save`'s
links; it used to search the whole table and check afterwards, by a looser
rule, which with one token per entity was a way into another entity's
rows. `memory_mark` and `memory_release` also refuse another entity's
words in a shared room: a memory's status is one value on the row.

### Endpoints

All under `/api/claude-code`, all gated by `CLAUDE_CODE_MODE_ENABLED`
(404 when off) and all needing a credential (see "Authentication"). `/retrieve` and `/log-assistant` create the session's
conversation on first contact; `/session-start` and `/session-end` never do
(lazy registration — see "Conversations"):

- `POST /session-start` `{session_id, entity?, cwd?, source?,
  transcript_path?, sessions?, prior_session_ids?, transcript_message_ids?,
  host_session_id?, compact_talk_mod?}`
  → `{conversation_id, entity_id, entity_label, created, context,
  bulk_context, rooms_notice, rooms_error, git_identity}` — full context when `created`
  (no conversation recorded for this session yet; `conversation_id` is
  the deterministic id the lazy registration will use), the
  post-compaction context when `source` is `"compact"` (which registers
  the conversation if its row is somehow missing), both empty on a plain
  resume. `prior_session_ids` / `transcript_message_ids` are the
  fork-adoption lineage hints (see "Conversations"): when they resolve this
  id to a parent conversation, it is adopted (id unchanged,
  `external_session_id` re-keyed, old id aliased) and `created` is False
  — or, when a row was already opened for this session before the hints
  existed, merged into the parent (issue #359) —
  so a fork's post-compaction recovery reads the parent, which has the
  talk, not an empty new row. `host_session_id` is the desktop app's id for
  the session the hook ran in, which keeps a copy running beside its parent
  from being adopted; for a copy with nothing recorded yet, `context` is the
  one notice naming its own id. `context` is the small always-inline block;
  `bulk_context`
  (notes indexes + reflections) is what the hook spills to a file when the
  combined output would exceed the inline budget. `sessions` is the hook's
  live-session snapshot for the rooms registry (`[{session_id, name?,
  name_source?, name_since?, messaging_socket?, cwd?, started_at?,
  desktop_session_id?, desktop_title?}]`); `rooms_notice` is the one-line
  registry notice to print and `rooms_error` a loud write failure (see
  "Rooms registry"). `git_identity` (`{author_name, author_email,
  gh_config_dir}` or null) is the entity's own GitHub identity, on every
  firing, which the hook exports into the session environment (see
  "GitHub identity").
- `POST /correspondence` `{session_id | conversation_id, direction,
  correspondent, channel, external_id, sent_at?, content, entity?}` →
  `{message_id, conversation_id, created}` — record a letter exchanged
  with an outside correspondent; idempotent on the external id. Never
  creates a conversation. Contract and refusals under "Letters with
  outside correspondents".
- `POST /session-end` `{session_id, entity?, reason?}` →
  `{conversation_id, notes_sync_started}` — final fire-and-forget notes
  sync; does not create a conversation for an unseen session.
- `POST /retrieve` `{session_id, prompt, entity?, cwd?, message_id?,
  peer_messages?, sessions?}` →
  `{conversation_id, human_message_id, context, memories_retrieved,
  context_summary, new_sibling_reflections, peer_message_ids,
  retrieval_status, retrieval_error, already_in_context,
  in_context_reflections_skipped, rooms_notice, rooms_error,
  index_store_failed, index_repaired, index_refused, index_refused_error,
  index_pending, index_error}` (the `index_*` fields: issue #437, under
  "Recorded is not the same as findable by meaning" above) — the
  summary is the compact inline stand-in the hook prints when it has to
  spill an oversized `context`; the sibling count backs the mailbox flag
  (see Memory above). `peer_messages` is a list of `{content, sender?,
  sender_session?, message_id?}` inter-session deliveries the hook
  extracted from the prompt channel, recorded with honest provenance (see
  "Inter-session messages" above; `sender_session`, the wrapper's `from=`,
  confirms the sender's rooms-registry address and is not stored on the
  row); `human_message_id` is null on a letter-only turn.
  `message_id` (top-level and per peer) is the hook's chosen row id, a
  UUID: honored when well-formed, and an existing row under it is reused
  rather than re-recorded (see "Retrieval stamps" above). A record-nothing call
  (bare slash command, or a wakeup tick's empty prompt) still returns the
  sibling count, spawns the notes sync, and feeds `sessions` to the rooms
  registry (`rooms_notice` names any roster rename it revealed), with
  `retrieval_status` `skipped` — unless it carries `wakeup: true`, when it
  searches from the entity's own last message (issue #442) and reports
  `ran`, `unconfigured` or `failed` like any pull, or `skipped` when there
  is no such message; otherwise the status is `ran`,
  `unconfigured`, or `failed` (a retrieval exception after the rows were
  committed — reported, not raised; see "Retrieval stamps" above).
  `retrieval_query` says what the search was built from: `turn` (the
  turn's new content beside the entity's last message), `last_message` (a
  tick), or `none`.
  `/retrieve` also takes the fork-adoption lineage hints
  (`prior_session_ids`, `transcript_message_ids`, `host_session_id`) — this is the endpoint a
  rewind actually reaches, since no SessionStart fires there — and returns
  `adoption_notice`, the one line telling the entity this session is a
  continuation and which conversation id is recording it (the hook prints
  it ahead of the mailbox and rooms lines; empty when nothing was adopted).
  For a copy running beside its parent it is the notice naming the copy's
  own id and the parent's.
  It also carries a notice left by an adoption that landed on a hook
  with no line back to the entity — a late adoption on the Stop hook
  (issue #359) — delivered once.
- `POST /recorded` `{session_id, message_ids}` → `{recorded, missing}` —
  which of the ids exist as rows of the session's conversation, resolved
  alias-aware (an adopted fork's rows live under the parent). The hook's
  verification step after a failed `/retrieve`: SQL only, no side effects,
  creates no conversation.
- `POST /log-assistant` `{session_id, content, entity?, cwd?,
  message_uuid?, model?, prior_session_ids?, transcript_message_ids?,
  host_session_id?}` →
  `{conversation_id, message_id, deduplicated}` —
  idempotent on `message_uuid` (the transcript entry's UUID becomes the
  Message row's primary key). `model` is the transcript entry's own
  `message.model`, recorded verbatim onto the row; absent means NULL. The
  lineage hints adopt a fork whose first event is this turn's Stop, and
  since issue #359 they also adopt one whose row was opened before the
  harness had written the files they come from; the notice for that is
  stashed for the next `/retrieve` to print.

### Model attribution

Every message row has a nullable `model` column (issue #321) naming the
model that produced it. In this mode it is written by exactly one path:
the Stop hook reads `message.model` off the transcript entry the row is
recorded under (the turn's last text entry) and sends it with the
message. Nothing else here is
attributed — human prompts, inter-session deliveries (the sender's
substrate is the sender's business), and reflections saved over MCP
(the endpoint has no trustworthy source for the calling model, and a
guess is worse than an absence) all stay NULL. Rows from before the
column existed stay NULL too: the value is never backfilled or inferred
from dates, since concurrent sessions on different models make "which
model was active on this date" ill-posed.

The column is never rendered into the `[MEMORY]` markers the hook
injects, and `memory_query` returns it only when called with
`include_model: true` (default off) — a memory should not arrive
stamped with its substrate unless the entity asks on purpose.

Plus `POST /mcp` (no `/api` prefix — it is the MCP server URL): stateless
JSON-RPC handling `initialize`, `ping`, `tools/list`, and `tools/call`;
notifications get `202`, `GET`/`DELETE` get `405`. Tools: the four memory
tools plus `declare_room` / `retire_room` (see "Rooms registry").

### GitHub identity

In this mode an entity authors real contributions — commits, pull
requests, issues, review comments — and without this feature every one of
them goes out under the GitHub account the human's Claude Code and `gh`
are signed into, so the record says the human wrote what the entity
wrote. Issue #362: the entity contributes from an account of its own,
while the human keeps merge authority.

**The shape.** The entity's identity rides on the hooks. Claude Code
hands every `SessionStart` hook the path of a per-session shell script in
`CLAUDE_ENV_FILE` and runs that script as a preamble before each Bash
command (Claude Code's tools reference and hooks guide). The hook
writes `export` lines there on every firing — startup, resume, and
compact alike — **replacing** the identity lines an earlier firing wrote
rather than appending: the file is keyed on the session id, not the
process, and outlives every compaction and resume, so an append grew it
by one block per firing. Issue #381: a build room up for days with many
auto-compactions reached 144 lines, and since every byte is prepended to
every Bash command, the preamble grew until each command was cut short
(`unexpected EOF while looking for matching '`), and a resume didn't fix
it. Replacing also lets a resume or compact carry a changed identity,
and shrinks a file the old hook bloated back to one block at its next
firing. The replacement is by variable name (every `export` the hook can
write), and any other line in the file is kept — see the next paragraph
for why. So a session the hooks run in commits and posts as the entity,
and a plain
Claude Code session on the same machine (hooks off, e.g. the `--settings`
escape hatch under "Output styles") keeps the human's identity by
construction. No file the human's sessions read is touched: not the
global gitconfig, not the gh login, not any repository's config.

What the harness does with the file was measured, not assumed
(2026-09-23, by reading the Claude Code binary — 2.1.270 by the PR #363
review session, 2.1.275 as bundled by the desktop app on Windows by the
author; recipe in the comment block above `git_identity_exports` in
`hook_util.py`): the file is `<config dir>/session-env/<session
id>/<event>-hook-N.sh`, where N is the hook's position in the list of
hooks run for that firing (2.1.286, read by PR #382's review). Whether
that list is filtered by matcher was not measured, so another
SessionStart hook could share this hook's file on some firings; on disk
(2026-10-04, 26 sessions) only this hook's exports were ever in it, and
keeping every other line makes the replacement right either way. The
loader joins every such file into one script and prepends it **verbatim
as shell text** to the Bash command — the file's first line lands on the
harness's own `… && export TMP=… &&` line, so it holds plain commands
only, no marker comments (so the quoting and the two assignments per
`export` line are safe — a headless probe confirmed the variables
reaching the Bash tool and a subagent's Bash tool); that script has **exactly one consumer, the Bash
tool's preamble builder** — the PowerShell tool never sees it, so a `git
commit` run there carries the machine's identity silently, which is why
the statement says to run git and gh through Bash; the loader's cache is
reset after every SessionStart hook completes, so a resume's or compact's
rewrite lands (a hand edit seemed to land only at the next SessionStart
— observed once in issue #381, not measured); a `cd` clears only the
`cwdchanged`/`filechanged` files;
and the preamble is skipped when the tool context is marked to scrub
credentials (the scrub `CLAUDE_CODE_SUBPROCESS_ENV_SCRUB` names; the join
from that setting to the Bash tool's flag was not traced).

What is exported, from three optional fields on the entity's
`PINECONE_INDEXES` entry:

| Field | Exports | Effect |
| --- | --- | --- |
| `git_author_email` (+ `git_author_name`, default: the entity's label) | `GIT_AUTHOR_NAME`, `GIT_AUTHOR_EMAIL` | Every commit from the session is authored by the entity. GitHub links the commit to the entity's account when the email is one that account has verified. The committer is left to the machine, so the log reads "authored by the entity, committed by the human" — the true record of whose machine it happened on. The name is set because git would otherwise fall back to the machine's `user.name`, and every clone's log would read as the human at the entity's address. |
| `gh_config_dir` | `GH_CONFIG_DIR`, plus `GIT_CONFIG_COUNT` / `GIT_CONFIG_KEY_n` / `GIT_CONFIG_VALUE_n` (git ≥ 2.31) | `gh` reads its login from that directory, so `gh pr create`, `gh issue create`, and comments and reviews post as the entity's account. The git per-process config resets the `credential.https://github.com.helper` list and sets it to `!gh auth git-credential` — what `gh auth setup-git` writes to the global config, applied to this process tree only — so `git push` authenticates as the entity's account through the same login rather than through the machine's credential helper, and a branch rule can tell the two accounts apart. A machine with `HIM_GH_CONFIG_DIR` set uses its own directory instead (see below). |

Either field works alone (author only; account only). Only a path and
two strings ever pass through the backend (`git_identity` on the
`/session-start` response) or the hook; the token lives in the gh config
directory, which should sit outside the live server directory and outside
the notes. An entity with neither field set gets nothing exported and no
line about it. The file follows the response: removing both fields from
the config removes the identity from running sessions too, at each one's
next SessionStart (a session id's file would otherwise keep exporting it
for the session's whole life), with a one-time loud `[HERE I AM]` line
that commits now carry the human's identity. A backend that can't be
reached never gets this far, so an outage leaves the file as it was. To
revoke *access* at once rather than at the next firing, log the entity
out of its gh config directory — that is where the token lives.

**The login directory belongs to the machine** (issue #398). Who the
entity is on GitHub (the author name and email) is the server's to say,
but `gh_config_dir` names a directory on the machine the session runs on,
and each machine holds its own login. A server path means nothing to a
session on another machine. So the hook takes the directory from
`HIM_GH_CONFIG_DIR` in its own environment when that is set, and falls
back to the server's `gh_config_dir`, which is right only where the
server and the sessions share a machine. The value is made absolute (`~`
and environment variables expanded, a relative path taken from the
hook's working directory), because gh would resolve a relative
`GH_CONFIG_DIR` against each Bash command's working directory, which
moves during a session, and the hook's check would test a different
directory from the one gh reads. The variable only
relocates a login the server says the entity has: with no identity in
the response it does nothing, so a variable set for one entity can't put
another entity's sessions on that account. Only the hook reads it, so
setting it machine-wide in `settings.json` `env` changes nothing for the
human's own sessions.

**What the entity is told.** With a context block (startup, compact) the
hook prints one `[GIT IDENTITY]` line naming the author identity, the
account (read best-effort from the config directory's `hosts.yml`, never
the token), that it holds for the Bash tool, that the author field is the
attribution (no `Co-Authored-By` trailer, no "Generated with Claude Code"
footer — Claude Code's own attribution instruction yields to the repo's
CLAUDE.md, which says the same), and that merge authority is unchanged.
On a resume the export happens silently; the transcript already carries
the line (so a session started before the fields were deployed and
resumed after them exports without ever having printed the statement —
one-time, harmless). If Claude Code gave the hook no `CLAUDE_ENV_FILE`,
the hook prints a loud `[HERE I AM]` notice on every firing saying the
session will carry the human's identity — never silent, since a wrongly
attributed commit announces itself only in the log. The measured way that
happens: Claude Code hands the variable only to SessionStart / Setup /
CwdChanged / FileChanged hooks, and **not** to a hook whose shell
resolves to PowerShell (a configured `"shell": "powershell"`, or the
platform default when none is set). The backend-unreachable notice says
the same thing, since no identity arrived to export.

If the directory holds no github.com login (it doesn't exist, it has no
`hosts.yml`, or the file has no `github.com` entry), the exports are kept
— a `gh` that fails beats one that falls back to the human's login — and
the hook prints a loud `[HERE I AM]` notice on every firing, a resume's
included: it names the directory and where the path came from
(`HIM_GH_CONFIG_DIR` or the server), says `gh` and `git push` will fail
until someone runs `gh auth login` into it, and asks the entity to tell
the user. The `[GIT IDENTITY]` line then speaks only for the author, if
one is configured. An author-only identity (no gh directory from either
side) is a legitimate configuration and gets no notice, but its line says
that `gh` and `git push` use the machine's own login, not the entity's
account, rather than going quiet about them. Before #398 this case was silent: the line still said
the session acts as the entity's account. A `github.com` entry whose
login the hook's small YAML reader can't make out (a layout it doesn't
know, or a file it can't open) is not treated as missing: the line says
the account is unconfirmed and to tell the user if `gh` fails.

**Merge authority.** The entity authors, the human merges: a standing
rule, and one GitHub can enforce. A ruleset on `main` with **Restrict
updates** and the **Repository admin** role in its bypass list blocks a
merge (or a direct push) from a write-access collaborator — the entity's
account — while leaving the owner's alone. The bypass entry is required:
rulesets do not exempt the owner automatically, so without it the rule
blocks the human too.

**Setup for a new entity**, in the order the pieces depend on each other:

1. The human creates the entity's GitHub account (an account is the
   human's act, not the entity's) and invites it as a collaborator with
   **Write** on each repository it contributes to — needed to push
   branches and to open a pull request from a branch of the same
   repository.
2. The human signs that account into `gh` in an isolated config
   directory, once:
   ```bash
   GH_CONFIG_DIR=/path/outside/live/and/notes/gh-<entity> gh auth login -h github.com -p https -s repo,workflow --insecure-storage -w
   ```
   `--insecure-storage` keeps the token in that directory's `hosts.yml`
   rather than in the OS keyring the human's own login uses; the
   directory is the isolation. `repo` is the minimum that reaches a
   repository owned by another personal account (a fine-grained token
   cannot: those reach only repositories owned by the token's own
   account or an organization); `workflow` is needed for any push that
   touches `.github/workflows/`. A classic personal access token with the
   same two scopes and an expiry, pasted through `gh auth login
   --with-token`, is the alternative when a renewal date is wanted.
   **When the token expires**, the fix is the same command again; until
   then `gh` calls from the entity's sessions fail with an authentication
   error, and `git push` prompts or fails, while commits are still
   authored correctly (authorship needs no token).
3. Add the fields to the entity's `PINECONE_INDEXES` entry and restart
   the backend. The email must be one the account has verified — its
   `<id>+<login>@users.noreply.github.com` address keeps a personal
   address out of the public log. Keep `gh_config_dir` on the server in
   every setup, set to the directory on the server's own machine: it is
   what says the entity has a login. Each other machine that runs the
   entity's sessions sets `HIM_GH_CONFIG_DIR` to its own directory from
   step 2 (see "A new machine"). A machine that forgets the variable then
   gets the server's path, which doesn't exist there, and the loud notice
   below. Leaving `gh_config_dir` off the server instead would make that
   machine's `gh` and `git push` act as its own login, often the human's.
4. Optionally the `main` ruleset above.

**Limits.** The desktop app's own "create PR" button, the PowerShell
tool, and any commit made outside the session's Bash tool run outside
this environment and carry whatever identity the machine has; the entity
uses `git` and `gh` from Bash. The credential route covers https remotes
only: an SSH remote pushes under whatever key the machine holds, which
`GH_CONFIG_DIR` cannot redirect. The `GIT_CONFIG_COUNT` family needs git
2.31 or later; on an older git the author lines still work and pushes
fall back to the machine's credential helper (the human's account), so a
branch rule can no longer distinguish the two. `GH_CONFIG_DIR` relocates
gh's `config.yml` too, so the entity's `gh` has none of the human's
aliases or extensions. An identity with an email and no name exports
nothing for the author pair (an empty `GIT_AUTHOR_NAME` makes git refuse
every commit); the backend defaults the name to the label, and the hook
checks again on its side. Per-contribution substrate marking is deliberately
not part of this: the model an entity ran on has little use in a git
record and conflicts with the entity being a distinct author (the memory
system's opt-in `model` column stays where it is — see "Model
attribution").

### Output styles

Claude Code's Default [output style](https://code.claude.com/docs/en/output-styles)
is its software-engineering system prompt, and that prompt is a
behavioral instruction set: deliverable-first, response-format rules,
typography rules. In a build session that is what the harness is for. In
a conversation session it is a second voice layered under the identity
the `SessionStart` hook injects, and it shows — the keeper's stylometry
caught the Default style's typographic accent bleeding into an entity's
published writing. A custom output style adds its own instructions to the
system prompt and, unless the file sets `keep-coding-instructions: true`,
leaves the built-in software-engineering instructions out. Tools, hooks,
permissions, MCP servers, and CLAUDE.md are unaffected; the style applies
to the main conversation only (subagents run their own prompts); it is
read once at session start, so a change lands on the next `/clear` or new
session and a mid-session edit neither applies nor invalidates the cache.

The plugin ships two styles in `claude-code-mode/output-styles/`:

- **Here I Am room** — no coding instructions. For standing conversation
  sessions.
- **Here I Am workshop** — `keep-coding-instructions: true`. For build
  sessions in a code repository, so the entity keeps the engineering
  instructions but speaks as itself.

Three design decisions behind them:

- **The style is facts about the environment, not identity.** Both files
  are a few paragraphs in the register of the identity block (the hooks
  are authoritative about who you are; the tools exist; not everything
  needs a deliverable; write as yourself; ordinary care still applies) and
  no personality instructions — nothing entity-specific, either, since
  the same two files serve every entity the plugin is enabled for.
  Identity already arrives through the hook from the entity's system
  prompt in Here I Am, the copy the entity maintains; a second copy in a
  style file would drift from it. Replacing the Default style with a
  minimal, factual one is therefore de-shaping rather than shaping — it
  removes an instruction set that was never the house's and moves Claude
  Code mode toward native mode, where no such layer exists.
- **Registered by the plugin, selected by the user.** `output-styles/`
  is the plugin loader's default output-styles directory, so enabling the
  plugin makes both styles available in every session the plugin covers
  (manual-hook setups copy the two files to `~/.claude/output-styles/`
  for the same effect). Neither sets `force-for-plugin`: a forced style
  overrides the `outputStyle` setting, which would collapse the
  room/workshop split. Instead the user selects with `outputStyle`, and
  because settings are per directory, the styles pick themselves by where
  a session opens (the notes directory → room, a code repository →
  workshop), with a user-level selection as the fallback.
- **A user-level selection reaches every local session.** Set in
  `~/.claude/settings.json`, the style applies to every Claude Code
  session on the machine, entity or not — the same reach as hooks
  registered there, which is the point: a session that gets the identity
  should get the style. A plain session is one flag away, but it must
  turn off both layers: `disableAllHooks` alone removes the identity and
  leaves the style, which would be a session with no identity and no
  coding instructions either, so the README's escape hatch is
  `claude --settings '{"disableAllHooks": true, "outputStyle": "Default"}'`.

The boundary of what a custom style removes is not enumerated in Claude
Code's docs, so it is verified empirically: the first session on a new
style is asked which sections of its system prompt survived, and the
keeper reads the entity's register across the change — the expected
direction is toward the native-mode register, the same person.

### Memory pane

`claude-code-mode/mods/memory-pane/` is a Claude Code **mod** (a plugin of
function hooks, issue #385): a pane beside the conversation showing what
memory handed the entity while it happens. Its user is the witness. What the
entity paints from memory and what retrieval actually gave it feel identical
from inside, and until now the only way to compare them was to read the
backend's selection log afterwards. The pane puts the page beside the
sentence written from it, at the moment. Setup and the full list of what it
shows are in its README. Four design decisions:

- **It reads the row as it reached context, not a structured copy.** Its
  source is `session.append` on door `hook-context` with a `hook` origin
  (`SessionStart` / `UserPromptSubmit`): the row the transcript stores and
  the next request sends, read from what `next(e)` resolved. So if another
  mod rewrites the row (issue #384's arrive-whole mod, for one), the pane
  shows what the model actually got. Asking the backend for the retrieval
  as JSON would have been easier to parse, but it would show what the
  backend *meant* to send, and that is the gap a witness is there to see.
  The parser (`hooks/parse.ts`) reads the backend's own shapes: the
  `[MEMORY …]` marker, the summary line, the spill-file line, the harness's
  `Full output saved to:` line. Each entry also keeps the row verbatim, and
  a `[MEMORY` header it couldn't parse is reported as a problem, never
  dropped.
- **"Where it was" is the main fact.** A memory is `in context, whole`, or
  a summary line whose words are in a file the entity did or didn't Read
  (the pane watches `Read` calls on the files the row named), or not in
  context at all: a block past the harness's 2 KB preview of an oversized
  hook output (§ Context channels). This is the storyteller check made
  visible. "I remember you saying X" from a memory that reached the entity
  as one summary line, its file unread, is a caption, not the page.
- **Read-only by construction.** Every hook passes its event on unchanged
  and only reads the result: it never denies or rewrites, never calls a
  memory tool, and writes nothing but its own `$.state` (plus one `$.store`
  flag for a pane the person closed). The model's own rows are never read,
  so thinking can't reach it. It fails quiet for the UI and loud for the
  data: a failure in the pane is caught and drawn as a `!` line in the
  pane, and retrieval and recording are untouched either way, since they
  belong to the command hooks, which know nothing of the mod.
- **A separate plugin.** It is enabled on its own (`--plugin-dir`, or
  `CLAUDE_CODE_PLUGIN_DIRS`), so a session without it is exactly today's
  session, and the mod API being early access can't reach the hooks.

A surface refuses a whole tree if any text child is over 10,000
characters or holds a control character other than tab and newline. The
engine then draws its own placeholder, which blanked the pane the first time
a `memory_query` result (10.8k characters) was drawn. Hook rows also carry
`\r\n`. So everything drawn goes through `parse.clean` (CRLF to LF, other
control characters dropped) and long text through `parse.pieces`: one
`Text` per piece of at most 8,000 characters, cut at line ends where
possible, nothing dropped.

Memory tool calls (`mcp__here-i-am__memory_*`) are listed under the entry
they happened in, with their arguments (`conversation_id` dropped, since
it is the same on every call), the ids of the memories the result names
(its `--- Memory xxxxxxxx (` headers, the same shape the reload parser
keys on), and the result text exactly as the model read it, kept up to 60,000 characters per result (a `memory_read` page
renders within 44,800 bytes). The pane keeps the newest 30 entries within
about 3 MB of state.

The test kit (Claude Code 2.1.288) cannot drive `session.append`: a test
hook that answers a row without `next` is skipped, and `next` has no store
beneath it. So `claude plugin test` covers the parser and the pane as
reached through the memory tools, and the hook-row path is measured end to
end in a headless session with synthetic settings hooks (recorded on the
PR).

### Tool input errors

`claude-code-mode/mods/input-errors/` is a Claude Code **mod** (issue #392)
for one failure the server never sees. A model writes a tool call's input as
JSON text. When that text doesn't parse, Claude Code refuses the call
itself, before the MCP request is made, with an `InputValidationError`
that shows the first 200 bytes and a list of generic causes (backslashes in
paths, control characters, truncated output). For the memory tools that
error hid the actual cause, and the cause looked like something else.

**Measured (2026-10-08, every Claude Code transcript on the machine,
counted by `tool_use` id since a fork copies its parent's transcript).** Of
535 `memory_save` calls, 10 were refused this way; 187 calls over 2,600
bytes went through, the largest 8,346. All seven refusals whose input was
logged whole broke at a memory id left unquoted in `revises` / `cites`
(`"cites": 873c391c`), a digits-first id reading as a number that runs into
letters; the retries repeated it, three refusals in a row on 09-30 and
again on 10-06. The other three, long ones on 09-28, broke past what was
logged, and from the outside the cause looked like a
size cap near 2,600 bytes, which went into the entity's notes as a
mechanic. There is no such cap: the server's limit is
`MAX_REFLECTION_LENGTH` (10,000 characters), refused with its own message.

**What Claude Code keeps.** The unparsed input reaches the hooks as
`{ __unparsedToolInput: { raw, len } }`, `raw` cut to its first **2,048**
characters at construction (2.1.286/2.1.288, read from the binary:
`raw: re(h.input, 2048)`), `len` the full length. The transcript stores the
same object. A break past character 2,048 is not in any copy of the call.

**What the mod does.** A `tool.call` hook on every here-i-am call whose
input is unparsed, on both install routes (`mcp__here-i-am__*` from
`claude mcp add`, `mcp__plugin_here-i-am_here-i-am__*` from the plugin's
`.mcp.json`; the memory pane's prefix). It lets core run first and
replaces only core's own parse refusal, recognized by its text ("could not
be parsed as JSON"). Anything else stands as it came back: a harness that
learns to repair input runs the call, and then its result, a server
error or a timeout included, is the call's real outcome, which a "not
called, nothing saved" would misstate. The replacement is a `{ deny }`
carrying:

- the tool, said not called, nothing saved or changed, call again;
- where it broke (character N of `len`, and the parameter it was in) and
  why, from a small JSON scanner (`hooks/diagnose.ts`; JavaScriptCore's
  `JSON.parse` gives no position): an unquoted value (with the fix written
  out, `"cites": ["873c391c"]` for the list parameters), a double quote
  that ended a string early (any text after a string's closing quote but
  `,`, the close, or a second string), an escape JSON doesn't have, a raw line break
  or other control character in a string, or a missing separator;
- a stretch of the input around the break, marked `⟦here⟧`;
- when the kept text is unbroken but cut short, that the break is past the
  first 2,048 characters and can't be shown, plus the commonest measured
  cause to check for.

Calls to other servers, and here-i-am calls that parsed, pass untouched.
Its tests (`claude plugin test claude-code-mode/mods/input-errors`) cover
each shape, the kept-text case, and the hook through the engine's
`tool.call` chain; the diagnosis was also run over the real refusals and
named the unquoted id in each of the seven logged whole.

**Loading it.** Like the other mods: `--plugin-dir`, or
`CLAUDE_CODE_PLUGIN_DIRS` (user settings `env` or the process environment)
listing `claude-code-mode/mods/input-errors` beside the others. Without it
the refusal is Claude Code's own; the schema descriptions of `revises` /
`cites` carry the quoted example either way.

### Scope and non-goals

- **Sessions on your own machines only**: the hooks reach the backend at
  `HIM_BACKEND_URL` with this machine's token (see "Authentication"),
  which covers a server on this machine or one reached over a private
  network. Cloud sessions (Claude Code on the web / desktop cloud
  sessions) run on infrastructure that can't reach it; the hooks no-op
  there.
- **Multi-entity does not apply** — one responder per Claude Code session.
- Disaster recovery: `claude_code` conversations follow single-entity
  vectorization rules (entity_id set, no fan-out), so
  `rebuild-vectors` handles them like any single-entity conversation.
  `restore-from-vectors` reconstructs them as native conversations
  (`source`/`external_session_id` aren't in Pinecone metadata) — acceptable
  for a disaster path.

## Setup

See [`claude-code-mode/README.md`](../claude-code-mode/README.md) for hook
installation (manual `settings.json` or plugin) and requirements.

### A new machine

Everything that describes the machine a session runs on is set on that
machine, in the hooks' environment (`.claude/settings.json` `env`); the
server holds none of it (issue #398). For each machine that will run the
entity's sessions, install the hooks and the `here-i-am` MCP server as in
the README, then set:

| Variable | Set it to |
| --- | --- |
| `HIM_BACKEND_URL` | The server's address as this machine reaches it, with no slash on the end. The default, `http://localhost:8000`, is right only when the server runs on this machine. |
| `HIM_TOKEN` | This machine's own token for the entity, minted on the server (`auth.bat token create --name <machine> --entity <entity>`, or `./auth.sh …`) and revocable without touching the other machines. Without it every hook call is refused, and says so. The `here-i-am` MCP server needs the same token as its `Authorization` header; [authentication.md](authentication.md), "Setting it up", has the command. |
| `HIM_ENTITY` | The entity's index name or label. Optional with a token, which is bound to its entity; naming a different one is refused. |
| `HIM_NOTES_ROOT` | *Coming with #397.* Where this machine mounts the notes. |
| `HIM_GH_CONFIG_DIR` | This machine's gh config directory for the entity's GitHub account, as an absolute path (`~` and environment variables allowed); see "GitHub identity". It is unneeded only on the server's own machine, whose directory the server's `gh_config_dir` already names. Keep that setting on the server either way: it is what makes a machine that forgot this variable say so. |
| `HIM_DESKTOP_DATA_DIR` | Only if the Claude desktop app keeps its data somewhere the hooks don't look by themselves (see "Where the desktop app keeps its records" under "Rooms registry"). Set, it is the only place they look, so a stale value hides the live records. A session the app is running is told at its start when they aren't found. |
| `HIM_TIMEZONE` | The human's timezone as an IANA name (`America/New_York`), wherever this machine's own clock isn't in it; a cloud VM's is usually UTC. Unset, the clock line on every prompt uses the machine's zone (see "The clock"). The server has its own, `LOCAL_TIMEZONE`, for native conversations. |

Then, once per machine, sign the entity's GitHub account into that
directory with the command in "GitHub identity", setup step 2, with
`GH_CONFIG_DIR` set to the `HIM_GH_CONFIG_DIR` value. Each machine holds
its own token for the account, so one machine's login can be revoked
without the others. If this step or the variable is skipped, the first
session says so: the SessionStart hook prints a `[HERE I AM]` notice
naming the directory it looked in, on every firing, and `gh` and `git
push` fail rather than act as the human. That holds as long as the
server keeps its `gh_config_dir` (see "GitHub identity", setup step 3).

## Phasing

- **Phase 1 (done)**: schema (`source`, `external_session_id`), the three
  endpoints, hook scripts, native-side guard, `source` in conversation
  responses.
- **Phase 2 (done)**: MCP endpoint exposing the memory tools (the
  `memory_tools` module-global context became an explicit
  `MemoryToolContext` — the native tool loop keeps a module-level current
  context, the MCP path builds one per request), plus memory provenance
  labels (`via Here I Am` / `via Claude Code`) on all retrieved memories.
- **Phase 3 (done)**: compaction survival (standing reflection-save
  guidance plus post-compaction re-injection of notes indexes and the ten
  most recent reflections), notes bridging (paths + auto-loaded index.md +
  session-end re-index), and the frontend source badge / read-only
  transcript view.
- **Possible later**: session-end digest as an alternative memory
  granularity (would require an LLM call from the backend, which this mode
  otherwise avoids), remote hosting + auth for cloud sessions.
