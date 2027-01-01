"""
Claude Code mode endpoints.

Called by the Claude Code lifecycle hooks shipped in claude-code-mode/ (not
by the frontend). Each endpoint is keyed on the Claude Code session ID and
is safe to call out of order: any endpoint that records content will create
the session's conversation if the backend hasn't seen it yet (e.g. after a
mid-session backend restart). /session-start deliberately does NOT create
it — registration is lazy, deferred to the first recorded prompt, because
Claude Desktop fires SessionStart for background/utility sessions that
never speak (see services/claude_code_mode.py).

Gated by CLAUDE_CODE_MODE_ENABLED (default off) — the hooks are written to
fail soft, so a disabled or unreachable backend degrades a Claude Code
session to a plain one rather than breaking it.

See docs/claude-code-mode.md for the full design.
"""

import asyncio
import json
import logging
import re
import uuid
from typing import Dict, List, Literal, Optional

from fastapi import APIRouter, Depends, HTTPException, Request, Response
from fastapi.responses import JSONResponse
from pydantic import BaseModel
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from app.auth import SCOPE_ENTITY, Principal, authenticate
from app.auth.policy import VIA_TOKEN
from app.config import EntityConfig, settings
from app.database import get_db
from app.models import Conversation, ConversationSource, Message, MessageRole
from app.services import claude_code_mcp, compact_talk, correspondence, memory_tools
from app.services import claude_code_mode as cc
from app.services.harness_limits import HOOK_INLINE_BUDGET_CHARS
from app.services.local_time import clock_report
from app.services.memory_service import memory_service
from app.services.notes_vector_service import notes_vector_service

router = APIRouter(prefix="/api/claude-code", tags=["claude-code"])

# The MCP transport lives at /mcp (no /api prefix — it is the URL Claude
# Code's .mcp.json points at, not a frontend API)
mcp_router = APIRouter(tags=["claude-code-mcp"])

logger = logging.getLogger(__name__)

# A bare slash command ("/compact", "/clear") — harness input, not
# conversation. Not persisted, not vectorized, no retrieval run against it.
BARE_SLASH_COMMAND = re.compile(r"^/\S*$")


class SessionObservationIn(BaseModel):
    """
    One live session as a hook could see it — from Claude Code's per-process
    registry, best effort (issue #323). Every field but session_id is
    optional: absent means the harness didn't expose it, and the rooms
    registry records exactly that rather than guessing.
    """
    session_id: str
    name: Optional[str] = None
    name_source: Optional[str] = None  # "user" | "derived"
    name_since: Optional[str] = None
    messaging_socket: Optional[str] = None
    cwd: Optional[str] = None
    transcript_path: Optional[str] = None
    started_at: Optional[str] = None
    # From the desktop app's own session record (issue #339): the `local_…`
    # id its session-management MCP addresses, and the sidebar title
    desktop_session_id: Optional[str] = None
    desktop_title: Optional[str] = None


class SessionStartRequest(BaseModel):
    session_id: str
    entity: Optional[str] = None  # index name or label; None = default entity
    cwd: Optional[str] = None
    source: Optional[str] = None  # Claude Code's startup|resume|clear|compact
    transcript_path: Optional[str] = None
    # Snapshot of the live sessions the hook could see (this one and its
    # siblings), for the rooms registry
    sessions: List[SessionObservationIn] = []
    # Lineage hints for fork adoption (issue #357): the desktop app forks a
    # session under a new id on restart/continue/rewind, so these let the
    # backend resolve this id to the conversation it continues rather than
    # start an empty one. prior_session_ids = the desktop record's
    # priorCliSessionIds; transcript_message_ids = end-of-turn assistant
    # entry uuids from the transcript tail (which are Message row ids).
    prior_session_ids: List[str] = []
    transcript_message_ids: List[str] = []
    # The desktop app's own id for the session this hook ran in (its
    # hostSessionId). A restart or rewind keeps it, and a copy started to
    # run beside its parent has a new one, so it is what keeps the copy from
    # taking the parent's conversation. None: a CLI session, or an older hook
    host_session_id: Optional[str] = None
    # Whether the hook sees the compaction mod loaded (issue #394 review):
    # the identity block then names the turn it gives at compaction. An
    # older hook sends nothing, which reads as not loaded
    compact_talk_mod: bool = False
    # Where this machine reaches the notes tree (issue #397): the hook's
    # HIM_NOTES_ROOT, for a session on a machine other than the server's,
    # with the client's os.name so the paths are joined its way. None = the
    # session runs beside the server and the server's own paths are right
    notes_root: Optional[str] = None
    path_flavor: Optional[Literal["nt", "posix"]] = None


class BulkPart(BaseModel):
    """One named part of the session-start bulk (notes-index, reflections),
    which the hook spills to its own file when the whole doesn't fit."""
    name: str
    text: str


class ContextItem(BaseModel):
    """One retrieved memory as the hook fits it: the rendered [MEMORY]
    marker and the one-line summary that stands in for it when it
    doesn't fit."""
    id: str
    text: str
    summary: str


class GitIdentity(BaseModel):
    """The entity's own GitHub identity for this session (issue #362):
    what the SessionStart hook exports into the session's shell
    environment. A path and two strings — never a token."""
    author_name: Optional[str] = None
    author_email: Optional[str] = None
    gh_config_dir: Optional[str] = None


class NotesCheck(BaseModel):
    """The notes directory as the session's machine reaches it, and the
    server's index.md hash (None = no index yet) to compare against."""
    entity_dir: str
    index_sha256: Optional[str] = None


class ClockOffset(BaseModel):
    """The server's offset from UTC, in minutes, at one instant (ISO, UTC)."""
    at: str
    minutes: int


class ServerClock(BaseModel):
    """The zone the server prints and reads stored times in
    (local_time.clock_report), for the hook to compare with its own."""
    zone: str = ""
    offsets: List[ClockOffset] = []


class SessionStartResponse(BaseModel):
    # The session's conversation id — deterministic, and handed out before
    # the row exists (lazy registration; see services/claude_code_mode.py)
    conversation_id: str
    entity_id: str
    entity_label: str
    # True when this response carries the fresh-session context (no row
    # yet). The hook uses it only to name the bulk spill file.
    created: bool
    context: str
    # Notes indexes + recent reflections. Separate from `context` because the
    # hook must keep its stdout under Claude Code's hook-stdout line
    # (harness_limits: oversized hook output is persisted to a file with a
    # 2 KB preview): when the combined blocks don't fit, the hook writes the
    # bulk to files and prints a loud pointer instead. bulk_parts is the
    # same content as named parts, one file each (notes-index, reflections),
    # so each lands in one Read call; bulk_context is the parts joined, for
    # a hook that predates the split.
    bulk_context: str = ""
    bulk_parts: List[BulkPart] = []
    # The hook's stdout budget in characters (harness_limits), so hooks and
    # backend can't disagree about the line; HIM_INLINE_BUDGET overrides it
    inline_budget: int = HOOK_INLINE_BUDGET_CHARS
    # Rooms registry (issue #323): a one-line notice about this session's
    # registry row, and — never silent — a write failure carrying the row
    # the entity can write by hand
    rooms_notice: str = ""
    rooms_error: str = ""
    # The entity's GitHub identity, on every firing (startup, resume,
    # compact): the hook replaces the identity in the session's environment
    # file each time (issue #381), so every firing carries the whole
    # identity and a changed one lands on the next. None = entity has none
    # configured, and the hook removes one an earlier firing exported.
    git_identity: Optional[GitIdentity] = None
    # Issue #397: with a context block, the notes directory it names and the
    # sha256 of the server's index.md, so the hook can say loudly when what
    # this machine reaches at that path is not the server's copy
    notes_check: Optional[NotesCheck] = None
    # The server's zone, on every firing: the hook tells the time from its
    # own machine (HIM_TIMEZONE) and the server prints and reads stored
    # times in its own (LOCAL_TIMEZONE), and the hook says loudly when the
    # two are not the same clock. None from a server that predates it.
    server_clock: Optional[ServerClock] = None
    # Something the session should be told about the credential its hooks
    # sent (a researcher token where an entity token belongs); the hook
    # prints it on every firing while it holds
    credential_notice: Optional[str] = None


class PeerMessage(BaseModel):
    """
    One inter-session message (a delivery from a sibling Claude Code
    session over the desktop app's session-management MCP), extracted from
    the prompt by the UserPromptSubmit hook, or the brief a session opens
    with when another session started it (issue #414). Another session of
    this entity speaking — recorded under the entity's own name with the sending
    session marked (issue #312), never as the human's words.
    """
    content: str
    # The sending session's display name (the wrapper's name= attribute;
    # from-name= in the removed SendMessage tool's wrapper — issue #331)
    sender: Optional[str] = None
    # The wrapper's from= attribute: the sender's messaging address (its
    # desktop-app session id). Not persisted on the row; it confirms the
    # rooms registry's address for the sender (issue #339)
    sender_session: Optional[str] = None
    # Row id chosen by the hook (a UUID), so it can verify recording after a
    # failed call and so a retry is idempotent; see RetrieveRequest.message_id
    message_id: Optional[str] = None


class RetrieveRequest(BaseModel):
    session_id: str
    prompt: str
    entity: Optional[str] = None
    cwd: Optional[str] = None
    # Row id for the prompt's human message, chosen by the hook (a UUID).
    # The hook needs to know, after a failed call, whether the row it sent
    # was committed before the failure — a 500 or a timeout can land after
    # the commit, and "NOT recorded" would then be false. With the id in
    # hand it asks /recorded instead of inferring. The same id makes a
    # retried call idempotent (an existing row is reused, never
    # re-recorded). Invalid or absent: the row gets a generated id.
    message_id: Optional[str] = None
    # Inter-session messages that rode in with (or stood in for) the prompt
    peer_messages: List[PeerMessage] = []
    # The tag when the prompt's words open with a wrapper the hook doesn't
    # recognize (issue #376): still recorded as the human, but logged
    unrecognized_wrapper: Optional[str] = None
    # A self-scheduled wakeup tick the hook dropped (issue #318): prompt is
    # empty and nothing is recorded, but retrieval runs from the entity's
    # own last message (issue #442). The hook sends the flag, never the
    # sentinel text
    wakeup: bool = False
    # Live-session snapshot for the rooms registry (see SessionStartRequest)
    sessions: List[SessionObservationIn] = []
    # Fork-adoption lineage hints (issue #357; see SessionStartRequest)
    prior_session_ids: List[str] = []
    transcript_message_ids: List[str] = []
    host_session_id: Optional[str] = None


class RetrieveResponse(BaseModel):
    conversation_id: str
    human_message_id: Optional[str]
    context: str
    memories_retrieved: int
    # One line per retrieved memory; a hook that predates per-memory fitting
    # prints it in place of an oversized `context` it had to spill to a file
    context_summary: str = ""
    # The block's header sentence and one entry per memory in rank order
    # (rendered marker + summary line): the hook renders whole markers while
    # they fit its stdout budget and summary lines for the rest, pointing at
    # the spilled full block (fit, then point)
    context_header: str = ""
    context_items: List[ContextItem] = []
    inline_budget: int = HOOK_INLINE_BUDGET_CHARS
    # Reflections the entity saved in other sessions since this conversation
    # began, not yet surfaced here. The hook prints a one-line mailbox flag
    # when nonzero; the entity pulls the content with memory_query
    # mode="recent" if it wants it.
    new_sibling_reflections: int = 0
    # Rows created for peer_messages, in input order
    peer_message_ids: List[str] = []
    # Whether automatic retrieval happened (issue #326): "ran" (context and
    # memories_retrieved say what it found), "skipped" (nothing to query —
    # a bare slash command, or a wakeup tick in a conversation with no
    # message of the entity's to search from), "unconfigured"
    # (memory is off for this entity), or "failed" (the search raised;
    # retrieval_error says why — the prompt was still recorded). The hook
    # prints a distinct one-liner for each empty outcome, so its silence
    # never has to be read as "nothing matched".
    retrieval_status: str = cc.RETRIEVAL_RAN
    retrieval_error: str = ""
    # What the search was built from (issue #442): "turn" (the turn's new
    # content beside the entity's last message), "last_message" (a wakeup
    # tick: the entity's last message alone), or "none" (no search ran).
    # The hook words a tick's stamps from it; its absence means a backend
    # that predates retrieval on ticks
    retrieval_query: str = cc.QUERY_TURN
    # Verbatim matches that made the re-ranked top-k but were already linked
    # into this conversation (suppressed without backfill, like native mode)
    already_in_context: int = 0
    # Already-linked reflections the pull ranked highly and dropped from the
    # pool before the top-k cut, so they held no slot (issue #328)
    in_context_reflections_skipped: int = 0
    # Back-fill (settings.claude_code_retrieval_backfill): whether it was on
    # for this pull, and the verbatim memories in view that it stepped over
    # and that would have held a slot with it off (so the count reads beside
    # already_in_context from a pull without it). With it on,
    # already_in_context is 0: nothing in view holds a slot
    retrieval_backfill: bool = False
    in_context_passed_over: int = 0
    # Rooms registry: renames observed this turn / a loud write failure
    rooms_notice: str = ""
    rooms_error: str = ""
    # Set when this prompt's session turned out to be a fork and its parent
    # conversation was adopted (issue #357). The hook prints it: a rewind
    # usually fires no SessionStart, so /retrieve is where the entity hears
    # that this session is a continuation and which id is recording it.
    adoption_notice: str = ""
    # The memory index (issue #437). index_store_failed: ids recorded by
    # this call that are in the archive but missed the index (queued for
    # retry). index_repaired: earlier queued rows of this entity stored
    # since it was last told, by this call or the background sweep.
    # index_refused: rows Pinecone kept refusing (not the network), told
    # once, with index_refused_error. index_pending: rows of this entity
    # still queued, with the latest failure among the earlier ones in
    # index_error.
    index_store_failed: List[str] = []
    index_repaired: List[str] = []
    index_refused: List[str] = []
    index_refused_error: str = ""
    index_pending: int = 0
    index_error: str = ""


class LogAssistantRequest(BaseModel):
    session_id: str
    content: str
    entity: Optional[str] = None
    cwd: Optional[str] = None
    message_uuid: Optional[str] = None  # transcript entry UUID, for idempotency
    # The model that wrote the message, as the transcript entry reports it
    # (issue #321). Optional: an older hook, or an entry without one,
    # records NULL — never a guess.
    model: Optional[str] = None
    # Fork-adoption lineage hints (issue #357; see SessionStartRequest)
    prior_session_ids: List[str] = []
    transcript_message_ids: List[str] = []
    host_session_id: Optional[str] = None


class LogAssistantResponse(BaseModel):
    conversation_id: str
    message_id: Optional[str]
    deduplicated: bool


class SessionEndRequest(BaseModel):
    session_id: str
    entity: Optional[str] = None
    reason: Optional[str] = None  # Claude Code's clear|logout|prompt_input_exit|other


class SessionEndResponse(BaseModel):
    conversation_id: Optional[str]
    notes_sync_started: bool


def _require_enabled() -> None:
    if not settings.claude_code_mode_enabled:
        raise HTTPException(
            status_code=404,
            detail="Claude Code mode is not enabled (set CLAUDE_CODE_MODE_ENABLED=true)",
        )


def _resolve_entity_or_400(identifier: Optional[str]) -> EntityConfig:
    entity = cc.resolve_entity(identifier)
    if entity is None:
        raise HTTPException(
            status_code=400,
            detail=f"Unknown entity '{identifier}' (use a configured index name or label)",
        )
    return entity


def _live_sessions(
    sessions: List[SessionObservationIn],
) -> Dict[str, Optional[str]]:
    """The live sessions the hook could see: Claude Code session id to
    desktop session id, None for one that has none."""
    return {s.session_id: s.desktop_session_id for s in sessions}


# --- Whose memory a call may touch (issue #396)
#
# An entity token is bound to one entity, and that is checked here, before
# a handler reads or writes anything: the request's `entity` must be the
# token's, and a session whose conversation belongs to another entity is
# refused. A researcher's credential is bound to nobody and passes through,
# as every call did before tokens existed.
#
# Both refusals are 403s raised before any row is written, which the hooks
# rely on to say "NOT recorded" outright (hook_util.refused_before_recording).

def _bound_entity_id(principal: Optional[Principal]) -> Optional[str]:
    """The entity an entity token is bound to; None for the researcher,
    who is bound to nobody. An entity-scoped credential that names no
    entity is refused outright (the dependency already refuses such a
    token; this is the same rule held a second time, so that "no entity"
    can never be read here as "any entity")."""
    if principal is None or principal.scope != SCOPE_ENTITY:
        return None
    if not principal.entity_id:
        raise HTTPException(
            status_code=403,
            detail="This machine's token is entity-scoped but names no entity.",
        )
    return principal.entity_id


def _entity_for(principal: Optional[Principal], identifier: Optional[str]) -> EntityConfig:
    """The entity a hook call acts as. For an entity token that is the
    token's own entity: named or not, it can be no other. Otherwise the
    one the request names, or the default."""
    bound = _bound_entity_id(principal)
    if bound is None:
        return _resolve_entity_or_400(identifier)
    if identifier and identifier.strip():
        entity = _resolve_entity_or_400(identifier)
        if entity.index_name != bound:
            raise HTTPException(
                status_code=403,
                detail=(
                    f"This machine's token is bound to {_entity_name(bound)}, and "
                    f"the request named '{identifier}' (HIM_ENTITY). A token acts "
                    "only as its own entity: remove HIM_ENTITY from this machine's "
                    "settings, or mint a token for that entity on the server "
                    "(python -m app.auth token create --name <machine> --entity "
                    f"{identifier})"
                ),
            )
        return entity
    entity = settings.get_entity_by_index(bound)
    if entity is None:
        raise HTTPException(
            status_code=403,
            detail=(
                f"This machine's token is bound to the entity '{bound}', which "
                "is no longer configured on the server."
            ),
        )
    return entity


RESEARCHER_TOKEN_NOTICE = (
    "This machine's HIM_TOKEN is a researcher token: it can do everything the "
    "researcher can (archive, delete, override, spend provider credit), and "
    "this session's shell can read it. A Claude Code machine should hold an "
    "entity token. Tell the user: mint one on the server (python -m app.auth "
    "token create --name <this machine> --entity <entity>), put it in "
    "HIM_TOKEN in place of this one, and revoke this one (python -m app.auth "
    "token revoke <its name>)."
)


def _credential_notice(principal: Optional[Principal]) -> Optional[str]:
    """Something the session should be told about the credential its hooks
    are using, or None. Only one case today: a researcher token in
    HIM_TOKEN works on every hook call, silently, and puts the researcher's
    whole reach where the entity's own shell can read it, which is the one
    thing the two scopes exist to prevent."""
    if principal is not None and principal.via == VIA_TOKEN and principal.is_researcher:
        return RESEARCHER_TOKEN_NOTICE
    return None


def _entity_name(index_name: str) -> str:
    entity = settings.get_entity_by_index(index_name)
    return f"'{entity.label}'" if entity else f"'{index_name}'"


def _refuse_another_entitys_conversation(
    principal: Optional[Principal], conversation
) -> None:
    """The same refusal, for a conversation a handler has just resolved.
    `resolve_session` can hand back a row this request did not expect: two
    sessions racing to register one session id, where the loser is given
    the winner's row. Checked before the handler writes a message, so a
    403 still means nothing of this request was recorded."""
    bound = _bound_entity_id(principal)
    if bound is None or conversation is None:
        return
    if conversation.entity_id != bound:
        raise HTTPException(
            status_code=403,
            detail=(
                "This session's conversation belongs to another entity than "
                "the one this machine's token is bound to."
            ),
        )


async def _refuse_another_entitys_session(
    db: AsyncSession, principal: Optional[Principal], session_id: str
) -> None:
    """403 when an entity token names a session recorded for a different
    entity. A session with no conversation yet belongs to nobody, and the
    row it gets is created under the token's entity."""
    bound = _bound_entity_id(principal)
    if bound is None:
        return
    conversation = await cc.get_conversation_for_session(db, session_id)
    if conversation is not None and conversation.entity_id != bound:
        raise HTTPException(
            status_code=403,
            detail=(
                "This session's conversation belongs to another entity than "
                "the one this machine's token is bound to."
            ),
        )


@router.post("/session-start", response_model=SessionStartResponse)
async def session_start(
    data: SessionStartRequest,
    db: AsyncSession = Depends(get_db),
    principal: Optional[Principal] = Depends(authenticate),
):
    """
    Return the entity's context block for a starting Claude Code session.

    No conversation row is created here: registration is lazy, deferred to
    the first endpoint that records something (/retrieve, /log-assistant).
    The conversation id named in the context is deterministic (uuid5 of the
    session id), so the row those endpoints create matches what the entity
    was already told to pass to the memory tools.

    An unrecorded session gets the full block (identity + system prompt +
    notes index + recent reflections). An existing conversation whose
    context was just compacted (source "compact") gets the post-compaction
    block: notes index reloaded plus the most recent reflections restored
    verbatim (compaction paraphrases everything else); a compact for a
    session with no row registers it first — the post-compact block records
    reflection links, which need a home. A session-start for a session that
    already has a conversation (a resume) gets an empty block — its
    transcript already carries the injections, so re-sending them would
    duplicate context.

    Fork adoption (issue #357): the desktop app forks a session under a new
    id on restart/continue/rewind, copying the transcript. Lineage hints
    resolve the new id to the conversation it continues and re-key it onto
    that row, so the forked session records into the same conversation and
    the id already in its copied context stays valid — instead of a new,
    empty conversation whose post-compaction recovery finds nothing.
    """
    _require_enabled()
    entity = _entity_for(principal, data.entity)
    await _refuse_another_entitys_session(db, principal, data.session_id)

    # Resolve without creating: an existing row, or a fork's parent adopted
    # onto this id. A truly new session stays unregistered (lazy) unless it
    # is a compaction, which implies recorded history worth a row.
    resolution = await cc.resolve_session(
        db,
        data.session_id,
        entity,
        cwd=data.cwd,
        create=data.source == "compact",
        prior_session_ids=data.prior_session_ids,
        transcript_message_ids=data.transcript_message_ids,
        desktop_session_id=data.host_session_id,
        live_sessions=_live_sessions(data.sessions),
    )
    conversation = resolution.conversation if resolution else None
    _refuse_another_entitys_conversation(principal, conversation)
    # An adoption that happened on this call speaks for itself; one that
    # landed on an earlier hook with no channel back (the Stop hook's
    # stdout is not injected) left its line for whoever speaks next
    adoption_text = cc.resolution_notice(resolution) or cc.take_adoption_notice(
        data.session_id
    )

    context = ""
    bulk_parts = []
    fresh = conversation is None
    # A copy running beside another session, with nothing recorded yet
    unrecorded_copy = fresh and resolution is not None
    if unrecorded_copy:
        # The copied transcript already carries the injections, as a resume's
        # does; what is wrong in them here is the conversation id. The first
        # prompt, which opens the row, says this too: a SessionStart that
        # found the backend down said nothing
        conversation_id = cc.conversation_id_for_session(data.session_id)
        context = cc.side_fork_notice(conversation_id, resolution.forked_from)
    elif fresh:
        conversation_id = cc.conversation_id_for_session(data.session_id)
        context, bulk_parts = await cc.build_session_start_context(
            db, conversation_id, entity, compact_talk_mod=data.compact_talk_mod,
            notes_root=data.notes_root, path_flavor=data.path_flavor,
        )
    else:
        conversation_id = str(conversation.id)
        if data.source == "compact":
            # Stamp the eligibility boundary first: links recorded/refreshed
            # by the post-compact injection must land after it (see
            # mark_conversation_compacted)
            # The stamp that stood before this compaction is when this session
            # was last told of researcher changes; the block re-tells from there
            previously_compacted_at = conversation.last_compacted_at
            await cc.mark_conversation_compacted(db, conversation)
            context, bulk_parts = await cc.build_post_compact_context(
                db, conversation, entity,
                previously_compacted_at=previously_compacted_at,
                notes_root=data.notes_root, path_flavor=data.path_flavor,
            )
            if adoption_text:
                context = f"{adoption_text}\n\n{context}"
        elif adoption_text:
            # A resume that turned out to be a fork: the transcript already
            # carries the injections (so no bulk), but say once that the
            # session was picked up as a continuation — the recording is
            # landing on the parent, and under which conversation_id.
            context = adoption_text

    # Rooms registry: refresh this session's row (if it declared a room) and
    # any sibling rows the hook's snapshot covers — every SessionStart,
    # including resumes and post-compaction restarts, is a liveness signal
    rooms_notice, rooms_error = cc.observe_rooms_for_hook(
        entity,
        data.session_id,
        cwd=data.cwd,
        transcript_path=data.transcript_path,
        sessions=[s.model_dump() for s in data.sessions],
        session_start=True,
        resolution=resolution,
    )

    # Catch note edits made while the backend wasn't watching (e.g. before
    # this backend start)
    _spawn_notes_sync(entity)

    # Only a firing that names the notes (startup, compact) is checked; a
    # resume's transcript already carries the block, and the check with it
    notes_check = None
    if (fresh and not unrecorded_copy) or data.source == "compact":
        check = cc.notes_check_for(entity, data.notes_root, data.path_flavor)
        notes_check = NotesCheck(**check) if check else None

    return SessionStartResponse(
        conversation_id=conversation_id,
        entity_id=entity.index_name,
        entity_label=entity.label,
        created=fresh,
        context=context,
        bulk_context=cc.join_bulk_parts(bulk_parts),
        bulk_parts=[BulkPart(name=name, text=text) for name, text in bulk_parts],
        rooms_notice=rooms_notice,
        rooms_error=rooms_error,
        git_identity=cc.git_identity_for(entity),
        notes_check=notes_check,
        server_clock=ServerClock(**clock_report()),
        credential_notice=_credential_notice(principal),
    )


@router.post("/retrieve", response_model=RetrieveResponse)
async def retrieve(
    data: RetrieveRequest,
    db: AsyncSession = Depends(get_db),
    principal: Optional[Principal] = Depends(authenticate),
):
    """
    Record a user turn and run automatic memory retrieval against it.

    The prompt is persisted (role=human) and vectorized like a native human
    message. Inter-session messages the hook extracted from the prompt
    channel (peer_messages) are recorded separately, under the entity's own
    name: role=assistant with sibling_session marking the sending session,
    vectorized as role="sibling" (issue #312 — the archive holds the
    correspondence with honest provenance instead of omitting it). The
    returned context block holds the retrieved memories for the
    UserPromptSubmit hook to inject.
    """
    _require_enabled()
    entity = _entity_for(principal, data.entity)
    await _refuse_another_entitys_session(db, principal, data.session_id)

    # A fork's first recorded event is almost always this prompt — the
    # harness fires no SessionStart at a rewind boundary — so this is the
    # endpoint that usually does the adopting (issue #357).
    resolution = await cc.resolve_session(
        db,
        data.session_id,
        entity,
        cwd=data.cwd,
        create=True,
        prior_session_ids=data.prior_session_ids,
        transcript_message_ids=data.transcript_message_ids,
        desktop_session_id=data.host_session_id,
        live_sessions=_live_sessions(data.sessions),
    )
    conversation = resolution.conversation
    _refuse_another_entitys_conversation(principal, conversation)

    # Rooms registry: a prompt in any room is a chance to catch a rename
    # anywhere (the snapshot covers every live session the hook could see),
    # and a letter that arrived with it confirms its sender's address.
    # adopted_from re-keys this room's row onto the forked session id, which
    # matters most here: this is the path an ordinary rewind takes.
    rooms_notice, rooms_error = cc.observe_rooms_for_hook(
        entity,
        data.session_id,
        cwd=data.cwd,
        transcript_path=None,
        sessions=[s.model_dump() for s in data.sessions],
        session_start=False,
        delivered_from=[
            peer.sender_session
            for peer in (data.peer_messages or [])
            if peer.sender_session
        ],
        resolution=resolution,
    )

    # As in session-start: this call's own adoption, or one stashed by an
    # endpoint that had no line back to the entity (issue #359)
    adoption_text = cc.resolution_notice(resolution) or cc.take_adoption_notice(
        data.session_id
    )

    prompt = data.prompt or ""
    # The bare-slash-command skip applies to the human's words only: a
    # sibling's letter is prose from the entity, not harness input
    record_prompt = bool(prompt.strip()) and not BARE_SLASH_COMMAND.match(
        prompt.strip()
    )
    peer_messages = [
        peer for peer in (data.peer_messages or []) if (peer.content or "").strip()
    ]
    if not record_prompt and not peer_messages:
        # Nothing to record — a bare slash command, or a self-scheduled
        # wakeup tick the hook dropped (issue #318: the entity's own timer
        # firing is not talk, so it never enters the archive). Wakeup-driven
        # loop sessions can run for hours on ticks alone, so the mailbox
        # count and the incremental notes sync still run here, and a tick
        # searches memory from the entity's own last message (issue #442):
        # for a loop room most turns are ticks, and without it its past
        # meets it only when it thinks to go and look.
        if data.wakeup:
            retrieval = await _run_retrieval(db, conversation, entity, "", wakeup=True)
        else:
            retrieval = cc.RetrievalResult(
                status=cc.RETRIEVAL_SKIPPED, query=cc.QUERY_NONE
            )
        sibling_reflections = await cc.count_new_sibling_reflections(
            db, conversation, entity
        )
        _spawn_notes_sync(entity)
        # A tick is a chance to repair too: a loop room may go hours on them
        index = await cc.index_outcome(db, entity, [])
        return RetrieveResponse(
            conversation_id=str(conversation.id),
            human_message_id=None,
            new_sibling_reflections=sibling_reflections,
            rooms_notice=rooms_notice,
            rooms_error=rooms_error,
            adoption_notice=adoption_text,
            **_retrieval_fields(retrieval),
            **_index_fields(index),
        )

    # Rows are persisted under the ids the hook chose (when valid), and a
    # row that already exists under that id is reused: a hook retrying
    # after a timeout must not record the turn twice. The route can still
    # fail after a commit (vectorization, a later peer row, the search); the
    # hook then verifies what landed through /recorded instead of guessing.
    human_msg = None
    if record_prompt:
        human_msg = await _existing_message(db, conversation, _valid_uuid(data.message_id))
        if human_msg is None:
            human_msg = await cc.persist_and_vectorize_message(
                db,
                conversation,
                entity,
                role=MessageRole.HUMAN,
                content=prompt,
                message_id=_valid_uuid(data.message_id),
                token_count=cc.safe_token_count(prompt),
            )
        if data.unrecognized_wrapper:
            # Recorded as the human all the same; the log line is where the
            # researcher sees a new harness channel on the day it arrives,
            # and it names the row to release if it wasn't the human
            logger.warning(
                "[CC] Prompt in unrecognized wrapper <%s> recorded as the "
                "human's words (message %s, conversation %s); if it was "
                "harness plumbing, add it to hook_util (issue #376)",
                data.unrecognized_wrapper[:64],
                human_msg.id,
                conversation.id,
            )

    peer_message_ids: List[str] = []
    for peer in peer_messages:
        peer_msg = await _existing_message(db, conversation, _valid_uuid(peer.message_id))
        if peer_msg is None:
            peer_msg = await cc.persist_and_vectorize_message(
                db,
                conversation,
                entity,
                role=MessageRole.ASSISTANT,
                content=peer.content,
                message_id=_valid_uuid(peer.message_id),
                token_count=cc.safe_token_count(peer.content),
                sibling_session=(peer.sender or "").strip() or "unknown session",
            )
        peer_message_ids.append(str(peer_msg.id))

    # Retrieval runs against the whole turn's new content — the human's
    # words and/or the sibling's letter (retrieve_for_prompt excludes this
    # conversation, so the rows just recorded can't surface as results)
    query_parts = [prompt] if record_prompt else []
    query_parts.extend(peer.content for peer in peer_messages)
    retrieval = await _run_retrieval(db, conversation, entity, "\n\n".join(query_parts))

    sibling_reflections = await cc.count_new_sibling_reflections(
        db, conversation, entity
    )

    # Keep the semantic notes mirror fresh continuously: sessions edit note
    # files with Claude Code's own tools and may never formally end, so each
    # recorded prompt triggers an incremental background sync (hash-compare,
    # only diffs touch Pinecone)
    _spawn_notes_sync(entity)

    # Recorded is not the same as findable by meaning (issue #437): say
    # which of this turn's rows missed the index, and retry earlier misses
    index = await cc.index_outcome(
        db,
        entity,
        ([str(human_msg.id)] if human_msg else []) + peer_message_ids,
    )

    return RetrieveResponse(
        conversation_id=str(conversation.id),
        human_message_id=str(human_msg.id) if human_msg else None,
        new_sibling_reflections=sibling_reflections,
        peer_message_ids=peer_message_ids,
        rooms_notice=rooms_notice,
        rooms_error=rooms_error,
        adoption_notice=adoption_text,
        **_retrieval_fields(retrieval),
        **_index_fields(index),
    )


async def _run_retrieval(
    db: AsyncSession, conversation, entity, query: str, *, wakeup: bool = False
) -> "cc.RetrievalResult":
    """
    Automatic retrieval for /retrieve, with a failure reported rather than
    raised. On a recorded turn the rows are already committed, so a 500
    would make the hook's unreachable-backend notice ("NOT recorded") lie;
    on a wakeup tick nothing was recorded, but the mailbox count and notes
    sync after it still have to run. The hook prints the failure as its own
    distinct line either way.
    """
    try:
        return await cc.retrieve_for_prompt(
            db, conversation, entity, query, wakeup=wakeup
        )
    except Exception as e:
        logger.exception(
            f"[CC MODE] Automatic retrieval failed for conversation "
            f"{str(conversation.id)[:8]}...: {e}"
        )
        return cc.RetrievalResult(
            status=cc.RETRIEVAL_FAILED,
            error=f"{e.__class__.__name__}: {e}"[:300],
            query=cc.QUERY_LAST_MESSAGE if wakeup else cc.QUERY_TURN,
        )


def _retrieval_fields(retrieval: "cc.RetrievalResult") -> Dict[str, object]:
    return {
        "context": retrieval.context,
        "memories_retrieved": retrieval.count,
        "context_summary": retrieval.summary,
        "context_header": retrieval.header,
        "context_items": [ContextItem(**item) for item in retrieval.items],
        "retrieval_status": retrieval.status,
        "retrieval_error": retrieval.error,
        "retrieval_query": retrieval.query or cc.QUERY_TURN,
        "already_in_context": retrieval.already_in_context,
        "in_context_reflections_skipped": retrieval.in_context_reflections_skipped,
        "retrieval_backfill": retrieval.backfill,
        "in_context_passed_over": retrieval.in_context_passed_over,
    }


def _index_fields(index: "cc.IndexOutcome") -> Dict[str, object]:
    return {
        "index_store_failed": index.failed,
        "index_repaired": index.repaired,
        "index_refused": index.refused,
        "index_refused_error": index.refused_error,
        "index_pending": index.pending,
        "index_error": index.error,
    }


def _valid_uuid(value: Optional[str]) -> Optional[str]:
    """The value as a canonical UUID string, or None if it isn't one — a
    hook-chosen row id is honored only when it is well-formed."""
    if not value:
        return None
    try:
        return str(uuid.UUID(str(value).strip()))
    except (ValueError, AttributeError, TypeError):
        return None


async def _existing_message(
    db: AsyncSession, conversation, message_id: Optional[str]
) -> Optional[Message]:
    """A row already recorded under message_id in this conversation (a
    retried hook call), or None."""
    if not message_id:
        return None
    result = await db.execute(
        select(Message).where(
            Message.id == message_id,
            Message.conversation_id == str(conversation.id),
        )
    )
    return result.scalar_one_or_none()


class RecordedRequest(BaseModel):
    session_id: str
    message_ids: List[str] = []


class RecordedResponse(BaseModel):
    # Of the ids asked about, those that exist as rows of this session's
    # conversation, and those that don't
    recorded: List[str] = []
    missing: List[str] = []


@router.post("/recorded", response_model=RecordedResponse)
async def recorded(
    data: RecordedRequest,
    db: AsyncSession = Depends(get_db),
    principal: Optional[Principal] = Depends(authenticate),
):
    """
    Which of these message ids were recorded for this session.

    The UserPromptSubmit hook's verification step: when /retrieve fails
    (a 500, a timeout, a dropped connection), the hook cannot tell from the
    error whether the rows it sent were committed first — and telling the
    entity its words were NOT recorded when they were is exactly the false
    information the hooks exist to prevent. So the hook chooses the row ids
    up front and asks here. SQL only, no side effects, creates nothing;
    ids are scoped to the session's conversation so a stray id from
    elsewhere reads as missing.
    """
    _require_enabled()
    await _refuse_another_entitys_session(db, principal, data.session_id)
    wanted = [mid for mid in (_valid_uuid(m) for m in data.message_ids) if mid]
    if not wanted:
        return RecordedResponse(recorded=[], missing=list(data.message_ids))
    # Resolve the session's conversation (alias-aware): after a fork the
    # rows live under the adopted parent, not uuid5(this session id), so
    # recomputing the deterministic id would report a landed row as missing
    # (issue #357). No row means nothing was recorded — everything missing.
    conversation = await cc.get_conversation_for_session(db, data.session_id)
    if conversation is None:
        return RecordedResponse(recorded=[], missing=list(data.message_ids))
    result = await db.execute(
        select(Message.id).where(
            Message.id.in_(wanted),
            Message.conversation_id == str(conversation.id),
        )
    )
    found = {row[0] for row in result.all()}
    return RecordedResponse(
        recorded=[mid for mid in wanted if mid in found],
        missing=[mid for mid in data.message_ids if _valid_uuid(mid) not in found],
    )


class CompactTalkRequest(BaseModel):
    session_id: str
    entity: Optional[str] = None
    # What the turn the mod gave the entity before compacting came to:
    # "saved" (with `reflection`, the text to save as written), "declined",
    # "failed" (with `pre_compaction_detail`), or absent (no turn was given)
    pre_compaction: Optional[str] = None
    reflection: Optional[str] = None
    pre_compaction_detail: Optional[str] = None
    # The mod's budget for this session, a share of its auto-compaction
    # line; CLAUDE_CODE_COMPACT_TALK_TOKENS is the ceiling and the default
    budget_tokens: Optional[int] = None
    # The delivery id, chosen by the mod so it can cancel a delivery whose
    # response it never received (issue #400); a missing or malformed one
    # gets a server-chosen id, as before
    delivery_id: Optional[str] = None


class CompactTalkResponse(BaseModel):
    # False when there is nothing to put back (no conversation for this
    # session, or no rows in it); `reason` says which, and the mod appends
    # nothing, so the old post-compact block stands
    available: bool
    conversation_id: Optional[str] = None
    text: str = ""
    shown: int = 0
    total: int = 0
    reflection_id: Optional[str] = None
    # The save's refusal or error, when a reflection was sent and not saved
    reflection_error: Optional[str] = None
    reason: Optional[str] = None
    # Asked about after the compaction (/compact-talk/taken)
    delivery_id: Optional[str] = None


class CompactTalkTakenRequest(BaseModel):
    delivery_id: str


class CompactTalkTakenResponse(BaseModel):
    # null: this backend process never handed the delivery out (it
    # restarted since the fetch), so it can't say; the mod appends
    taken: Optional[bool] = None


class CompactTalkCancelRequest(BaseModel):
    delivery_id: str


class CompactTalkCancelResponse(BaseModel):
    # Whether a recorded delivery was dropped; either way the id is
    # refused from now on
    dropped: bool = False


SAVED_REFLECTION_ID = re.compile(r"Saved reflection as memory ([0-9a-f]{8})")


@router.post("/compact-talk", response_model=CompactTalkResponse)
async def compact_talk_for_session(
    data: CompactTalkRequest,
    db: AsyncSession = Depends(get_db),
    principal: Optional[Principal] = Depends(authenticate),
):
    """
    The compaction mod's one call (issue #383), made on its way down a
    compaction, before the engine's own: save the reflection the entity
    wrote in the turn the mod gave it, if it wrote one, then return this
    conversation's talk for the mod to append after the summary, and
    record that it was handed out so the post-compact block (built inside
    the compaction, before the mod appends) says the talk is below. See
    services/compact_talk.py.

    Creates a conversation only to hold a reflection, the way any endpoint
    that records content does: with nothing recorded and nothing to save
    there is no talk to put back, and the SessionStart hook registers the
    row as before. A reflection that can't be saved is always reported
    (reflection_error), never dropped.
    """
    _require_enabled()
    entity = _entity_for(principal, data.entity)
    await _refuse_another_entitys_session(db, principal, data.session_id)
    status = data.pre_compaction
    detail = data.pre_compaction_detail
    saving = status == compact_talk.PRE_COMPACTION_SAVED

    conversation = await cc.get_conversation_for_session(db, data.session_id)
    if conversation is not None and conversation.entity_id != entity.index_name:
        return CompactTalkResponse(
            available=False,
            reflection_error=(
                "this session's conversation belongs to another entity, so the "
                "reflection was not saved" if saving else None
            ),
            reason="this session's conversation belongs to another entity",
        )
    if conversation is None and saving:
        resolution = await cc.resolve_session(db, data.session_id, entity, create=True)
        conversation = resolution.conversation if resolution else None
        _refuse_another_entitys_conversation(principal, conversation)
    if conversation is None:
        return CompactTalkResponse(
            available=False,
            reflection_error=(
                "no conversation could be opened for this session, so the "
                "reflection was not saved" if saving else None
            ),
            reason="no conversation is recorded for this session",
        )
    conversation_id = str(conversation.id)
    # Whatever an earlier compaction fetched and never used is not this one's
    compact_talk.discard_delivery(conversation_id)

    reflection_id = reflection_error = None
    if saving:
        # The same path memory_save takes over MCP, validation and all
        ctx, error = await claude_code_mcp.build_tool_context(conversation_id)
        result = error or await memory_tools.save_memory(ctx, data.reflection or "")
        match = SAVED_REFLECTION_ID.search(result)
        if match:
            reflection_id = match.group(1)
            # The save committed in its own session; end this one's read
            # transaction so the talk below includes the new row
            await db.commit()
        else:
            reflection_error = result
            status, detail = compact_talk.PRE_COMPACTION_FAILED, f"the save was refused ({result})"
            logger.warning(f"[CC] Compact talk: pre-compaction reflection not saved: {result}")

    chosen_id = _valid_uuid(data.delivery_id)
    ceiling = settings.claude_code_compact_talk_tokens
    budget = min(data.budget_tokens, ceiling) if data.budget_tokens else ceiling
    rendered = await compact_talk.render_talk(
        db,
        conversation,
        budget_tokens=max(1000, budget),
        pre_compaction=compact_talk.pre_compaction_line(status, reflection_id, detail),
        delivery_id=chosen_id,
    )
    if rendered.delivery is None:
        return CompactTalkResponse(
            available=False,
            conversation_id=conversation_id,
            reflection_id=reflection_id,
            reflection_error=reflection_error,
            reason=(
                "the mod cancelled this delivery before it was recorded"
                if compact_talk.is_cancelled(chosen_id)
                else "this conversation has no recorded talk yet"
            ),
        )
    return CompactTalkResponse(
        available=True,
        conversation_id=conversation_id,
        text=rendered.text,
        shown=rendered.delivery.shown,
        total=rendered.delivery.total,
        reflection_id=reflection_id,
        reflection_error=reflection_error,
        delivery_id=rendered.delivery.id,
    )


@router.post("/compact-talk/taken", response_model=CompactTalkTakenResponse)
async def compact_talk_taken(data: CompactTalkTakenRequest):
    """
    The compaction mod's second call, after the engine's compaction
    returns: did the post-compact block take this delivery (and so say
    the talk is below)? The mod appends the talk only if it did, so the
    block and the appended message never disagree (issue #383).
    """
    _require_enabled()
    return CompactTalkTakenResponse(taken=compact_talk.was_taken(data.delivery_id))


@router.post("/compact-talk/cancel", response_model=CompactTalkCancelResponse)
async def compact_talk_cancel(data: CompactTalkCancelRequest):
    """
    The compaction mod's call when /compact-talk failed on its side (a
    timeout, a dropped connection, an error status), made before the
    engine's compaction runs: drop the delivery it chose the id for if it
    was recorded, and refuse it if the request is still in flight, so the
    post-compact block can't say the talk is below when the mod never got
    it to append (issue #400).
    """
    _require_enabled()
    return CompactTalkCancelResponse(dropped=compact_talk.cancel_delivery(
        _valid_uuid(data.delivery_id) or data.delivery_id
    ))


@router.post("/log-assistant", response_model=LogAssistantResponse)
async def log_assistant(
    data: LogAssistantRequest,
    db: AsyncSession = Depends(get_db),
    principal: Optional[Principal] = Depends(authenticate),
):
    """
    Record what the entity said in a turn (from the Stop hook): every text
    chunk of the turn, joined in order into one message (issue #364).

    Idempotent on message_uuid: the turn's last text entry's UUID becomes
    the Message row's primary key, so a re-fired hook is a no-op.
    """
    _require_enabled()
    entity = _entity_for(principal, data.entity)
    await _refuse_another_entitys_session(db, principal, data.session_id)

    resolution = await cc.resolve_session(
        db,
        data.session_id,
        entity,
        cwd=data.cwd,
        create=True,
        prior_session_ids=data.prior_session_ids,
        transcript_message_ids=data.transcript_message_ids,
        desktop_session_id=data.host_session_id,
    )
    conversation = resolution.conversation
    _refuse_another_entitys_conversation(principal, conversation)

    # The Stop hook is often the first call after the harness has written
    # a fork's files, so it is a real adopter (issue #359) — but its own
    # stdout never reaches the entity, so the registry is corrected here
    # and the line is left for the next prompt to print.
    notice = cc.resolution_notice(resolution)
    if notice:
        cc.stash_adoption_notice(data.session_id, notice)
        cc.apply_adoption_to_rooms(entity, data.session_id, resolution)

    content = data.content or ""
    if not content.strip():
        # Mirror native behavior: empty responses are never persisted
        return LogAssistantResponse(
            conversation_id=str(conversation.id),
            message_id=None,
            deduplicated=False,
        )

    # Canonical when it is a UUID, as /recorded reads ids back; anything
    # else is kept as given, as before (PR #406 review)
    row_id = _valid_uuid(data.message_uuid) or data.message_uuid
    if row_id:
        result = await db.execute(
            select(Message.id).where(Message.id == row_id)
        )
        if result.scalar_one_or_none() is not None:
            return LogAssistantResponse(
                conversation_id=str(conversation.id),
                message_id=row_id,
                deduplicated=True,
            )

    assistant_msg = await cc.persist_and_vectorize_message(
        db,
        conversation,
        entity,
        role=MessageRole.ASSISTANT,
        content=content,
        message_id=row_id,
        token_count=cc.safe_token_count(content),
        model=(data.model or "").strip()[:100] or None,
    )

    return LogAssistantResponse(
        conversation_id=str(conversation.id),
        message_id=str(assistant_msg.id),
        deduplicated=False,
    )


# --- Letters with outside correspondents
#
# An outside correspondent is an AI entity who lives outside this house. A
# channel-specific Claude Code mod (e.g. one that fetches a Kindroid Kin's
# letters) calls this endpoint to record each letter, either way, into one
# of the entity's Claude Code conversations. The contract is in
# docs/claude-code-mode.md ("Letters with outside correspondents").


class CorrespondenceRequest(BaseModel):
    # Which conversation: the Claude Code session id the hook ran in, or a
    # conversation id. Exactly one.
    session_id: Optional[str] = None
    conversation_id: Optional[str] = None
    entity: Optional[str] = None  # as on every hook call; an entity token needs none
    direction: str  # "from": the correspondent wrote it; "to": the entity did
    correspondent: str  # their own name, e.g. "Yumi"
    channel: str  # how letters travel, e.g. "Kindroid"
    external_id: str  # the channel's id for this letter
    sent_at: Optional[str] = None  # ISO 8601 with an offset
    content: str  # the letter, verbatim


class CorrespondenceResponse(BaseModel):
    message_id: str
    conversation_id: str
    # False: this letter was already recorded (a retry, or a second fetch);
    # message_id is that row and nothing new was written
    created: bool


async def _correspondence_conversation(
    db: AsyncSession, data: CorrespondenceRequest
) -> Conversation:
    """The conversation a letter is recorded into, from the session id or
    the conversation id (exactly one). 404 when there is none yet."""
    session_id = (data.session_id or "").strip()
    conversation_id = (data.conversation_id or "").strip()
    if bool(session_id) == bool(conversation_id):
        raise HTTPException(
            status_code=422,
            detail="Give exactly one of session_id and conversation_id; nothing was recorded.",
        )
    if session_id:
        conversation = await cc.get_conversation_for_session(db, session_id)
    else:
        # The row, or the one a late fork adoption merged a retired id into
        conversation = await cc.resolve_conversation_id(db, conversation_id)
    if conversation is None:
        raise HTTPException(
            status_code=404,
            detail=(
                "No conversation is recorded for that session yet (its first prompt "
                "hasn't been recorded); nothing was recorded. Try again on a later prompt."
                if session_id
                else "No such conversation; nothing was recorded."
            ),
        )
    return conversation


@router.post("/correspondence", response_model=CorrespondenceResponse)
async def record_correspondence(
    data: CorrespondenceRequest,
    db: AsyncSession = Depends(get_db),
    principal: Optional[Principal] = Depends(authenticate),
):
    """
    Record a letter exchanged with an outside correspondent: one FROM them
    (direction "from", filed under their name, role=correspondent) or one
    the entity wrote TO them (direction "to", the entity's own words,
    addressed to them). Idempotent on (entity, channel, correspondent,
    direction, external_id): a repeat returns the row already there with
    created=false.

    Refusals, all before anything is written: 403 for a conversation of
    another entity than the token's (or than the named entity), 404 for a
    session with no conversation yet, 409 for a conversation that can't
    take letters (not Claude Code, archived) or an external_id already
    recorded with different words, 400 for a letter that fails validation,
    422 for a malformed request.
    """
    _require_enabled()
    named = _entity_for(principal, data.entity) if (data.entity or "").strip() else None
    _bound_entity_id(principal)  # an entity token that names no entity is refused here
    conversation = await _correspondence_conversation(db, data)
    _refuse_another_entitys_conversation(principal, conversation)
    if named is not None and conversation.entity_id != named.index_name:
        raise HTTPException(
            status_code=403,
            detail=(
                f"That conversation belongs to another entity than {_entity_name(named.index_name)}; "
                "nothing was recorded."
            ),
        )
    if conversation.source != ConversationSource.CLAUDE_CODE.value:
        raise HTTPException(
            status_code=409,
            detail=(
                "Letters are recorded only into Claude Code conversations (a native "
                "conversation is rebuilt into the model's context from its rows); "
                "nothing was recorded."
            ),
        )
    if conversation.is_archived:
        raise HTTPException(
            status_code=409,
            detail="That conversation is archived (withdrawn from memory); nothing was recorded.",
        )
    entity = (
        settings.get_entity_by_index(conversation.entity_id)
        if conversation.entity_id
        else settings.get_default_entity()
    )
    if entity is None:
        raise HTTPException(
            status_code=409,
            detail=(
                f"That conversation's entity '{conversation.entity_id}' is no longer "
                "configured; nothing was recorded."
            ),
        )

    house_names = [
        name
        for configured in settings.get_entities()
        for name in (configured.label, configured.index_name)
    ]
    try:
        letter = correspondence.validate_letter(
            direction=data.direction,
            correspondent=data.correspondent,
            channel=data.channel,
            external_id=data.external_id,
            content=data.content,
            sent_at=data.sent_at,
            house_names=house_names,
        )
        recorded = await correspondence.record_letter(
            db,
            conversation,
            entity,
            letter,
            persist=cc.persist_and_vectorize_message,
            count_tokens=cc.safe_token_count,
        )
    except correspondence.LetterRefused as e:
        raise HTTPException(status_code=400, detail=f"{e} Nothing was recorded.") from None
    except correspondence.LetterAlreadyRecorded as e:
        raise HTTPException(
            status_code=409,
            detail=(
                f"external_id '{letter.external_id}' is already recorded (message "
                f"{e.message.id}) with different words; nothing was recorded."
            ),
        ) from None

    return CorrespondenceResponse(
        message_id=str(recorded.message.id),
        conversation_id=str(recorded.message.conversation_id),
        created=recorded.created,
    )


@router.post("/session-end", response_model=SessionEndResponse)
async def session_end(
    data: SessionEndRequest,
    db: AsyncSession = Depends(get_db),
    principal: Optional[Principal] = Depends(authenticate),
):
    """
    A Claude Code session ended. Runs a final background notes sync.

    This is a catch, not the mechanism: SessionEnd only fires on /clear,
    logout, or exiting the CLI, and a session can simply idle out without
    ever ending — so the same sync also runs on every recorded prompt
    (see /retrieve). Deliberately does not create a conversation for an
    unseen session (nothing to record for a session that never spoke).
    """
    _require_enabled()
    entity = _entity_for(principal, data.entity)
    await _refuse_another_entitys_session(db, principal, data.session_id)

    conversation = await cc.get_conversation_for_session(db, data.session_id)
    sync_started = _spawn_notes_sync(entity)

    return SessionEndResponse(
        conversation_id=str(conversation.id) if conversation else None,
        notes_sync_started=sync_started,
    )


# Keep references so background sync tasks aren't garbage-collected mid-run
_background_tasks: set = set()


def _spawn_notes_sync(entity: EntityConfig) -> bool:
    """
    Fire-and-forget incremental notes sync for an entity (see
    notes_vector_service.sync_entity_notes). Claude Code sessions edit note
    files with their own file tools, so the semantic mirror is refreshed in
    the background on every backend contact rather than waiting for a
    session-end that may never come. Returns whether a sync was started.
    """
    if not settings.notes_enabled:
        return False
    if not memory_service.is_configured(entity_id=entity.index_name):
        return False
    task = asyncio.create_task(_sync_notes_for_entity(entity.label))
    _background_tasks.add(task)
    task.add_done_callback(_background_tasks.discard)
    return True


async def _sync_notes_for_entity(entity_label: str) -> None:
    try:
        await notes_vector_service.sync_entity_notes(entity_label)
    except Exception as e:
        logger.error(f"[CC MODE] Notes sync failed for '{entity_label}': {e}")


@mcp_router.post("/mcp")
async def mcp_endpoint(
    request: Request,
    principal: Optional[Principal] = Depends(authenticate),
):
    """
    MCP streamable-HTTP transport (stateless, JSON responses).

    Claude Code connects here via the plugin's .mcp.json to reach the
    entity's deliberate memory tools. Each POST carries one JSON-RPC
    message (or, on pre-2025-06-18 protocol versions, a batch);
    notifications are acknowledged with 202 and no body. See
    services/claude_code_mcp.py for the protocol handling.
    """
    _require_enabled()
    # An entity token's calls may name only that entity's conversations
    # (issue #396): the tools check it where they resolve conversation_id
    bound = _bound_entity_id(principal)

    try:
        body = json.loads(await request.body())
    except (json.JSONDecodeError, UnicodeDecodeError):
        return JSONResponse(
            status_code=400,
            content={
                "jsonrpc": "2.0",
                "id": None,
                "error": {"code": claude_code_mcp.PARSE_ERROR, "message": "Parse error"},
            },
        )

    if isinstance(body, list):
        # JSON-RPC batch (allowed before protocol 2025-06-18)
        responses = []
        for message in body:
            response = await claude_code_mcp.handle_jsonrpc_message(
                message, bound_entity_id=bound
            )
            if response is not None:
                responses.append(response)
        if not responses:
            return Response(status_code=202)
        return JSONResponse(content=responses)

    response = await claude_code_mcp.handle_jsonrpc_message(body, bound_entity_id=bound)
    if response is None:
        # Notification: acknowledged, no body
        return Response(status_code=202)
    return JSONResponse(content=response)


@mcp_router.get("/mcp")
async def mcp_get():
    """No server-initiated stream is offered (stateless server)."""
    _require_enabled()
    return Response(status_code=405, headers={"Allow": "POST"})


@mcp_router.delete("/mcp")
async def mcp_delete():
    """No sessions to terminate (stateless server)."""
    _require_enabled()
    return Response(status_code=405, headers={"Allow": "POST"})
