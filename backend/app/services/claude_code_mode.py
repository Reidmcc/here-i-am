"""
Claude Code mode: an entity operating from inside Claude Code sessions.

In this mode Here I Am is not the LLM harness — Claude Code runs the model,
the tools, and the context window. Here I Am contributes identity, memory,
and the persistent record. Claude Code lifecycle hooks call the
/api/claude-code endpoints (routes/claude_code.py), which use this module:

- session start   -> identity block (entity system prompt) + recent reflections
- prompt submit   -> automatic semantic retrieval, rendered as a context block
- turn stop       -> everything the assistant said in the turn (text between
                     tool calls included, issue #364) as one message,
                     persisted + vectorized

Registration is lazy: session start only *builds* the context blocks (under
the session's deterministic conversation id); the Conversation row is
created by the first endpoint that records something. Claude Desktop fires
SessionStart for background/utility sessions that never speak, and eager
registration left a permanent empty row per firing.

Conversations created here carry source="claude_code" and hold only
HUMAN/ASSISTANT/REFLECTION rows (an ASSISTANT row with sibling_session set
records an inter-session message — another session of the same entity
speaking, vectorized as role="sibling"; see persist_and_vectorize_message).
They are never rebuilt into LLM context (Claude Code owns the transcript),
so none of the native reload/cache invariants — tool exchange persistence,
link timestamp anchoring, notes seeds, timestamp stamping — apply. Memories,
however, are stored through the same store_memory path with the same roles,
so both modes share one memory database and retrieve each other's memories.
"""

import hashlib
import logging
import ntpath
import posixpath
import uuid
from dataclasses import dataclass, field
from datetime import datetime
from typing import Any, Dict, List, Optional, Tuple

from sqlalchemy import delete, func, or_, select, update
from sqlalchemy.exc import IntegrityError
from sqlalchemy.ext.asyncio import AsyncSession

from app.config import EntityConfig, settings
from app.models import (
    Conversation,
    ConversationIdAlias,
    ConversationMemoryLink,
    ConversationSessionAlias,
    ConversationSource,
    ConversationType,
    EntitySetting,
    Message,
    MessageRole,
)
from app.services import compact_talk
from app.services.correspondence import correspondent_pool_size
from app.services.local_time import local_date, to_local
from app.services.memory_context import (
    SINCE_THIS_SESSION_WAS_TOLD,
    format_memory_as_context_message,
    format_memory_link_lines,
    format_memory_origin,
    format_memory_similarity,
    format_researcher_change_check_failure,
    memory_role_label,
)
from app.services.memory_service import (
    load_memory_link_annotations,
    load_memory_links,
    memory_service,
)
from app.services.notes_service import notes_service
from app.services.rooms_registry import (
    RegistryWriteError,
    SessionObservation,
    rooms_registry,
)
from app.services.session_helpers import (
    POOL_CORRESPONDENT,
    calculate_significance,
    count_backfill_passed_over,
    retrieval_top_k_by_pool,
    search_candidate_pools,
    select_top_by_pool,
)

logger = logging.getLogger(__name__)

# Candidates fetched per query before significance re-ranking (matches the
# native pipeline in session_manager)
FETCH_K_PER_QUERY = 10

# What /retrieve reports about automatic retrieval, so the UserPromptSubmit
# hook can stamp an empty result instead of staying silent (issue #326):
# from inside a session, "retrieval ran and nothing matched" and "no
# retrieval ran" are indistinguishable unless the hook line says which.
RETRIEVAL_RAN = "ran"                    # searched; see count / already_in_context
RETRIEVAL_SKIPPED = "skipped"            # nothing to query (bare slash command; a wakeup tick with no message of the entity's to search from)
RETRIEVAL_UNCONFIGURED = "unconfigured"  # memory is not configured for this entity
RETRIEVAL_FAILED = "failed"              # the search raised; see error


@dataclass
class RetrievalResult:
    """Outcome of retrieve_for_prompt.

    context is the rendered [HERE I AM MEMORY RETRIEVAL] block (empty when
    nothing was selected); summary is the compact per-memory stand-in the
    hook prints when it has to spill an oversized block. already_in_context
    counts verbatim matches that made the re-ranked top-k but were
    suppressed as already linked into this conversation (they hold their
    slot — no backfill) — the difference between "nothing matched" and
    "everything that matched is already in front of you".
    in_context_reflections_skipped counts already-linked reflections the
    pull ranked highly and dropped from the pool *before* the cut, so they
    held no slot (issue #328).

    With back-fill on (settings.claude_code_retrieval_backfill) nothing in
    view holds a slot: already_in_context is 0, in_context_passed_over
    counts the in-view verbatim memories that would have held a slot with
    it off (count_backfill_passed_over), the reflections stepped over are
    in_context_reflections_skipped as before, and backfill says which
    reading applies. So the two settings' stamps read side by side.
    """
    status: str
    context: str = ""
    count: int = 0
    summary: str = ""
    # The block's header sentence and one entry per memory in rank order
    # ({"id", "text": the rendered marker, "summary": its summary line}),
    # from which the hook fits the block to its stdout budget
    header: str = ""
    items: List[Dict[str, str]] = field(default_factory=list)
    already_in_context: int = 0
    in_context_reflections_skipped: int = 0
    in_context_passed_over: int = 0
    backfill: bool = False
    error: str = ""
    # What the search was built from (issue #442): QUERY_TURN (the turn's
    # new content and the entity's last message), QUERY_LAST_MESSAGE (a
    # wakeup tick: the entity's last message alone), or QUERY_NONE (no
    # search ran)
    query: str = ""


# What a retrieval searched from, reported to the hook (issue #442), so a
# wakeup tick's memories are never read as an answer to the human
QUERY_TURN = "turn"
QUERY_LAST_MESSAGE = "last_message"
QUERY_NONE = "none"


def safe_token_count(text: str) -> Optional[int]:
    """
    Token count for display, or None if counting fails.

    tiktoken fetches its encoding over the network on first use; in this
    mode a counting failure must never 500 the endpoint — the hooks fail
    soft, so the error would silently drop the message from memory.
    """
    try:
        # Import the singleton from its own module, never `from app.services
        # import llm_service`: that resolves against the package's attributes,
        # which hold the submodule until `app/services/__init__.py` binds the
        # instance. This function swallows exceptions, so a shadowed name would
        # silently degrade every token count to NULL rather than failing loudly.
        from app.services.llm_service import llm_service
        return llm_service.count_tokens(text)
    except Exception as e:
        logger.warning(f"[CC MODE] Token counting unavailable: {e}")
        return None


def resolve_entity(identifier: Optional[str]) -> Optional[EntityConfig]:
    """
    Resolve an entity from a hook-supplied identifier (HIM_ENTITY).

    Accepts the Pinecone index name or the entity label, case-insensitively.
    No identifier means the default entity. Returns None only when the
    identifier doesn't match any configured entity.
    """
    if not identifier or not identifier.strip():
        return settings.get_default_entity()
    ident = identifier.strip().lower()
    for entity in settings.get_entities():
        if entity.index_name.lower() == ident or entity.label.lower() == ident:
            return entity
    return None


def conversation_id_for_session(external_session_id: str) -> str:
    """
    The deterministic conversation id for a Claude Code session.

    Registration is lazy — session start hands the entity its
    conversation_id (named in the memory-tool instructions) before any
    Conversation row exists, and the row is only created by the first
    endpoint that records something. Deriving the id from the session id
    guarantees the lazily created row carries exactly the id already
    injected into the session's context — and that a re-registration (e.g.
    after the stale-empty sweep reclaimed an idle row) lands on the same id.
    """
    return str(
        uuid.uuid5(uuid.NAMESPACE_URL, f"here-i-am:claude-code:{external_session_id}")
    )


# Reflections injected at session start before the conversation row exists,
# keyed by the session's deterministic conversation id. Consumed by
# resolve_session when it creates the row, recording the
# ConversationMemoryLink dedup rows for exactly what was injected.
# In-memory on purpose (same class of state as SessionManager._sessions): a
# backend restart in between just means those reflections go unlinked, so
# automatic retrieval may re-surface one — duplicated content at worst,
# never hidden content. Bounded because sessions that never speak (the
# background/utility kind that motivated lazy registration) stash and never
# consume.
_pending_reflection_links: Dict[str, Tuple[str, List[str]]] = {}
_PENDING_REFLECTION_LINKS_MAX = 500


def _stash_pending_reflection_links(
    conversation_id: str, entity_index: str, message_ids: List[str]
) -> None:
    _pending_reflection_links.pop(conversation_id, None)
    _pending_reflection_links[conversation_id] = (entity_index, list(message_ids))
    while len(_pending_reflection_links) > _PENDING_REFLECTION_LINKS_MAX:
        _pending_reflection_links.pop(next(iter(_pending_reflection_links)))


async def _link_pending_reflections(
    db: AsyncSession, conversation: Conversation, entity: EntityConfig
) -> None:
    """Record links for reflections injected at session start, now that the
    conversation row they link to exists (see _pending_reflection_links)."""
    pending = _pending_reflection_links.pop(conversation.id, None)
    if not pending:
        return
    entity_index, message_ids = pending
    if entity_index != entity.index_name:
        return
    for message_id in message_ids:
        await memory_service.record_memory_link(
            message_id=message_id,
            conversation_id=conversation.id,
            db=db,
            entity_id=entity.index_name,
        )


async def get_conversation_for_session(
    db: AsyncSession,
    external_session_id: str,
) -> Optional[Conversation]:
    """
    Look up the conversation recording a Claude Code session, if any: the
    conversation currently keyed on the id, or the one it was a former key
    of (a fork's parent adopted the forked id and kept the old one as an
    alias — issue #357). A late or retried hook carrying either id lands
    on the same conversation.
    """
    result = await db.execute(
        select(Conversation).where(
            Conversation.external_session_id == external_session_id,
            Conversation.source == ConversationSource.CLAUDE_CODE.value,
        )
    )
    conversation = result.scalar_one_or_none()
    if conversation is not None:
        return conversation
    result = await db.execute(
        select(Conversation)
        .join(
            ConversationSessionAlias,
            ConversationSessionAlias.conversation_id == Conversation.id,
        )
        .where(
            ConversationSessionAlias.external_session_id == external_session_id,
            Conversation.source == ConversationSource.CLAUDE_CODE.value,
        )
    )
    return result.scalar_one_or_none()


async def resolve_conversation_id(
    db: AsyncSession,
    conversation_id: str,
) -> Optional[Conversation]:
    """
    The conversation an id names: the row itself, or — when a late fork
    adoption retired that id (issue #359) — the conversation it was merged
    into.

    Every MCP tool call carries a conversation id, and a session holds the
    one its identity block named at start. Late adoption moves a running
    session's recording onto the parent it turned out to continue, which
    retires the id the session was given; the entity is told the new one,
    but the old one has to keep working, both for calls already in flight
    and for context that still quotes it.
    """
    if not conversation_id:
        return None
    result = await db.execute(
        select(Conversation).where(Conversation.id == conversation_id)
    )
    conversation = result.scalar_one_or_none()
    if conversation is not None:
        return conversation
    result = await db.execute(
        select(Conversation)
        .join(ConversationIdAlias, ConversationIdAlias.conversation_id == Conversation.id)
        .where(ConversationIdAlias.alias_id == conversation_id)
    )
    return result.scalar_one_or_none()


# How many lineage hints a hook sends, at most; the backend matches any of
# them (bounding the query and the payload)
MAX_LINEAGE_MESSAGE_IDS = 100
MAX_LINEAGE_SESSION_IDS = 50

# How many messages a row opened for this very session id may hold and
# still be treated as a fork's misfiled first steps (issue #359).
#
# The desktop app can run a fork's first hooks BEFORE it has written the
# fork's transcript and its own session record, so both lineage hints
# arrive empty and the fork is indistinguishable from a new session: a row
# gets opened for it. Seconds later the files exist and the hints are full,
# so the evidence usually arrives with the very next hook — but only if
# adoption is still willing to look. It stays willing while the row is this
# small: a couple of turns' worth of rows, which is all the evidence needs,
# and not enough to re-parent an established room on a stray hint.
LATE_ADOPTION_MAX_MESSAGES = 20


@dataclass
class SessionResolution:
    """What resolving a Claude Code session id to its conversation found."""
    # None only from resolve_session(create=False), and then only to say
    # `forked_from` of a session that has recorded nothing yet
    conversation: Optional[Conversation]
    # A brand-new row was created by this call
    created: bool = False
    # This call adopted a forked session: the conversation was keyed on
    # another session id until now, and that former id is the value here
    adopted_from: Optional[str] = None
    # This call adopted LATE (issue #359): a row had already been opened
    # for this session id, and its content was merged into the parent. The
    # value is that row's conversation id — now retired, aliased, and no
    # longer the id the session records under
    merged_from: Optional[str] = None
    # This call found that the session is a copy running BESIDE the one it
    # was copied from, so it has a conversation of its own. The value is the
    # other's conversation id, which the copied context names as if it were
    # this session's
    forked_from: Optional[str] = None


# The desktop app's session ids are this plus a uuid
DESKTOP_SESSION_ID_PREFIX = "local_"


def is_app_made_copy(
    external_session_id: str, desktop_session_id: Optional[str]
) -> bool:
    """
    Whether this Claude Code session id was minted by the desktop app's own
    fork: a new desktop session `local_<uuid>` whose copied transcript is
    filed, and resumed, as `<uuid>`.

    Read in the app's code (6.6395.0, `forkSession`), which every fork that
    runs beside its parent goes through: a side session started with the
    conversation so far, a hand-off, the Fork command, a /btw side chat. An
    ordinary session's Claude Code id is unrelated to its desktop id (of 133
    desktop records on the measured machine, none names its own), and so is
    the new id a restart or rewind mints. Such an id can only be the desktop
    session's first, so it never continues anything.
    """
    if not external_session_id or not desktop_session_id:
        return False
    return desktop_session_id == f"{DESKTOP_SESSION_ID_PREFIX}{external_session_id}"


@dataclass
class LineageMatch:
    """What the lineage hints say about a session id."""
    # The conversation this session continues: adopt it
    adopt: Optional[Conversation] = None
    # The nearest conversation this session only began as a copy of: that
    # one's own desktop session goes on, or may, so it is never adopted
    beside: Optional[Conversation] = None


def _same_desktop_session(
    conversation: Conversation,
    external_session_id: str,
    desktop_session_id: Optional[str],
    live_sessions: Optional[Dict[str, Optional[str]]],
) -> Optional[bool]:
    """
    Whether a conversation the hints matched belongs to the desktop session
    this hook ran in: True, False, or None when that isn't known.

    This is the line between the two kinds of fork. A restart or a rewind
    gives the session a new Claude Code id inside the SAME desktop session
    (31 of 31 transcript pairs sharing entries on the measured machine); a
    copy started to run beside its parent is a NEW desktop session. The
    conversation's own desktop session is the one a live session reports
    for its current id, else the one it was last recorded under.

    A session with no desktop id (a terminal one) has only liveness to go
    by: a conversation whose session is running right now is not one it has
    replaced.
    """
    live = live_sessions or {}
    current = conversation.external_session_id or ""
    if not desktop_session_id:
        return False if current in live else None
    if is_app_made_copy(external_session_id, desktop_session_id):
        return False
    theirs = live.get(current) or conversation.desktop_session_id
    if not theirs:
        return None
    return theirs == desktop_session_id


async def find_lineage_conversation(
    db: AsyncSession,
    entity: EntityConfig,
    external_session_id: str,
    *,
    prior_session_ids: Optional[List[str]] = None,
    transcript_message_ids: Optional[List[str]] = None,
    desktop_session_id: Optional[str] = None,
    live_sessions: Optional[Dict[str, Optional[str]]] = None,
    exclude_conversation_id: Optional[str] = None,
) -> LineageMatch:
    """
    What a session id continues, or was copied from, by the lineage hints a
    hook sends (issue #357).

    The desktop app forks a session under a NEW Claude Code session id on
    restart, "continue", and rewind, copying the transcript. Two joins
    recover the parent, neither documented by the harness but both on the
    page:

    - `transcript_message_ids`: end-of-turn assistant entry uuids from the
      session's own transcript. A fork rewrites every entry's sessionId but
      NOT its uuid, and the Stop hook stores that uuid as the Message row's
      primary key — so any of them that is a row of one of this entity's
      Claude Code conversations names the parent directly, needing nothing
      from the desktop app. Where they name several (a copy that was itself
      restarted holds its parent's entries and its own), the one named by
      the newest entry is the nearest.
    - `prior_session_ids`: the desktop app's own record of the session's
      former ids (its `priorCliSessionIds`), resolved through the same
      current-key-or-alias lookup as a live session id. The desktop app
      stores that list OLDEST FIRST, so it is walked in reverse: the
      immediate parent is the last element, and it is the one whose
      conversation id the forked session's context already carries.
      Taking the first match in the given order would adopt the oldest
      ancestor whenever the chain isn't already collapsed into one row —
      re-keying the room onto a conversation the entity is not calling
      with, which is #357 again in another shape. Reversing also makes
      the truncation keep the nearest ancestors rather than the oldest.

    The transcript join matches a copy running BESIDE its parent just as
    well: the app's forkSession copies the transcript file whole, before the
    copy starts. Adopting there would put two live sessions in one
    conversation and take the parent's session key and rooms row from it.
    `desktop_session_id` (the hook's hostSessionId) is what separates the
    two (_same_desktop_session): a candidate of another desktop session is
    returned as `beside`, never `adopt`, and one known to be of this desktop
    session is preferred over one that could be either. The prior ids count
    as such knowledge, coming from this desktop session's own record, which
    the app's fork starts empty. A candidate whose desktop session isn't
    known (a conversation from before it was recorded, a terminal session
    whose original isn't running) is adopted as it always was.

    Entity-scoped throughout: a hint that resolves to another entity's
    conversation is ignored, never adopted (the #356 no-default-entity
    rule — the fence is the entity).

    `exclude_conversation_id` is the caller's own row, for the late
    adoption of issue #359: by then the session has recorded turns of its
    own, so its transcript's newest uuids are ITS rows and would resolve to
    itself — the nearest candidate of all. The row being re-parented is
    never its own parent.
    """
    unknown: Optional[Conversation] = None
    beside: Optional[Conversation] = None

    # Newest-last, so the cap keeps the NEWEST ids: those are the likeliest
    # rows of the nearest parent. Slicing off the front would prefer the
    # oldest — the same directional mistake as the prior-ids walk below,
    # invisible only while the hook's limit happens to equal this one.
    message_ids = [m for m in (transcript_message_ids or []) if m][
        -MAX_LINEAGE_MESSAGE_IDS:
    ]
    if message_ids:
        query = (
            select(Message.id, Conversation)
            .join(Conversation, Message.conversation_id == Conversation.id)
            .where(
                Message.id.in_(message_ids),
                Conversation.source == ConversationSource.CLAUDE_CODE.value,
                Conversation.entity_id == entity.index_name,
            )
        )
        if exclude_conversation_id:
            query = query.where(Conversation.id != exclude_conversation_id)
        owners = {row[0]: row[1] for row in (await db.execute(query)).all()}
        for message_id in reversed(message_ids):
            candidate = owners.get(message_id)
            if candidate is None:
                continue
            same = _same_desktop_session(
                candidate, external_session_id, desktop_session_id, live_sessions
            )
            if same:
                return LineageMatch(adopt=candidate)
            if same is None:
                unknown = unknown or candidate
            else:
                beside = beside or candidate

    for prior in list(reversed(prior_session_ids or []))[:MAX_LINEAGE_SESSION_IDS]:
        if not prior:
            continue
        conversation = await get_conversation_for_session(db, prior)
        if conversation is None or conversation.entity_id != entity.index_name:
            continue
        if exclude_conversation_id and str(conversation.id) == str(
            exclude_conversation_id
        ):
            continue
        if is_app_made_copy(external_session_id, desktop_session_id):
            # The desktop session's first id has no former ids; a list that
            # says otherwise was inherited with the copy
            beside = beside or conversation
            break
        return LineageMatch(adopt=conversation)

    if unknown is not None:
        return LineageMatch(adopt=unknown)
    return LineageMatch(beside=beside)


async def _record_desktop_session(
    db: AsyncSession,
    conversation: Conversation,
    external_session_id: str,
    desktop_session_id: Optional[str],
) -> None:
    """
    Keep the conversation's desktop session id current, so a later copy of
    this session can be told from a continuation of it. Only a hook carrying
    the id the conversation is keyed on now says so: a late or retried hook
    on a former id describes a process that is gone.
    """
    if not desktop_session_id or conversation.desktop_session_id == desktop_session_id:
        return
    if conversation.external_session_id != external_session_id:
        return
    conversation.desktop_session_id = desktop_session_id
    await db.commit()
    await db.refresh(conversation)


async def _alias_derived_conversation_id(
    db: AsyncSession, conversation: Conversation, session_id: str
) -> None:
    """
    Make the id a fork's own SessionStart would have named resolve to the
    conversation that adopted it (issue #359).

    Adoption keeps the parent's id on the assumption that the forked
    context already carries it. That holds when the context is only the
    copied transcript — but a fork can fire its own SessionStart, and when
    that firing has no lineage hints yet (the harness has not written the
    files), the identity block it injects names
    `conversation_id_for_session(<fork id>)` instead. Three seconds later
    `/retrieve` may have the hints and adopt on time, so no row ever
    carries that id — and the entity's first tool call of the session is
    made with it. Recording it as an alias closes that door before it
    opens; without it the refusal even tells the entity to use the id from
    its session-start context, which is the one that just failed.

    Adds nothing when the derived id is the conversation's own (the
    ordinary case, where this session is the one the row was born under).
    """
    derived = conversation_id_for_session(session_id)
    if derived == str(conversation.id):
        return
    if await db.get(ConversationIdAlias, derived) is not None:
        return
    db.add(ConversationIdAlias(alias_id=derived, conversation_id=conversation.id))


async def _adopt_forked_session(
    db: AsyncSession,
    conversation: Conversation,
    new_session_id: str,
    desktop_session_id: Optional[str] = None,
) -> None:
    """
    Re-key an existing conversation onto a forked session's new id, keeping
    the old id as an alias (issue #357).

    The conversation id is left UNCHANGED — it is the id already injected
    into the forked session's context, so the memory tools keep working —
    while `external_session_id` moves to the new id (later hooks key on it
    directly) and the previous id becomes a `ConversationSessionAlias` (a
    late or retried hook still carrying it resolves to the same row). No
    messages, links, or memories move: the whole point is that they are
    already the parent's.

    The id this fork's own SessionStart may have handed out before the
    hints existed is aliased too (see _alias_derived_conversation_id), so
    every id the session has been told resolves here.
    """
    old_session_id = conversation.external_session_id
    conversation.external_session_id = new_session_id
    if desktop_session_id:
        conversation.desktop_session_id = desktop_session_id
    await _alias_derived_conversation_id(db, conversation, new_session_id)
    if old_session_id and old_session_id != new_session_id:
        existing = await db.get(ConversationSessionAlias, old_session_id)
        if existing is None:
            db.add(
                ConversationSessionAlias(
                    external_session_id=old_session_id,
                    conversation_id=conversation.id,
                )
            )
    try:
        await db.commit()
    except IntegrityError:
        # Two hooks of the same fork raced to adopt (the prompt and the
        # turn's Stop can overlap): the alias the other one wrote is the
        # same fact, so take its result rather than failing the endpoint.
        await db.rollback()
        await db.refresh(conversation)
        logger.info(
            f"[CC MODE] Adoption of session {new_session_id[:8]}... raced; "
            f"keeping conversation {conversation.id[:8]}..."
        )
        return
    await db.refresh(conversation)
    logger.info(
        f"[CC MODE] Conversation {conversation.id[:8]}... adopted forked "
        f"session {new_session_id[:8]}... (was {str(old_session_id)[:8]}...)"
    )


async def _move_memory_links(
    db: AsyncSession, from_conversation_id: str, to_conversation_id: str
) -> None:
    """
    Move a merged row's memory links onto the conversation it merged into,
    collapsing a pair both rows hold onto the LATER `retrieved_at`.

    The link set is a dedup record — what this conversation has already
    been shown — so a duplicate pair is not just untidy: the post-compaction
    refresh walks these rows, and two of them for one memory make it count
    twice. But which of the two survives matters as much as that one does.
    `retrieved_at` is the boundary the dedup is measured against
    (`get_retrieved_ids_for_conversation`'s `linked_after` keeps only links
    strictly after `last_compacted_at`), and the merge carries over the
    orphan's compaction stamp when it is the newer one. So in exactly that
    case — the fork compacted before the evidence arrived — keeping the
    parent's older timestamp would drop the surviving link behind the
    boundary it is now measured against, and the memory the fork's
    post-compact injection had just re-shown would be shown again. Taking
    the later value keeps the record saying what it said: this conversation
    has seen this memory since its last compaction.
    """
    result = await db.execute(
        select(ConversationMemoryLink).where(
            ConversationMemoryLink.conversation_id == to_conversation_id
        )
    )
    held = {
        (link.message_id, link.entity_id): link for link in result.scalars().all()
    }
    result = await db.execute(
        select(ConversationMemoryLink).where(
            ConversationMemoryLink.conversation_id == from_conversation_id
        )
    )
    for link in result.scalars().all():
        key = (link.message_id, link.entity_id)
        kept = held.get(key)
        if kept is not None:
            if link.retrieved_at is not None and (
                kept.retrieved_at is None or link.retrieved_at > kept.retrieved_at
            ):
                kept.retrieved_at = link.retrieved_at
            await db.delete(link)
            continue
        link.conversation_id = to_conversation_id
        held[key] = link


async def _merge_into_parent(
    db: AsyncSession,
    orphan: Conversation,
    parent: Conversation,
    entity: EntityConfig,
    desktop_session_id: Optional[str] = None,
) -> Optional[str]:
    """
    Fold a row opened for a fork that could not be recognized as one into
    the conversation it continues, and hand the parent the session (issue
    #359). Returns the retired conversation id.

    Everything the orphan holds is this session's own first turns, so it
    all moves: messages (reflections among them), memory links, and a
    compaction boundary if the fork compacted before the evidence arrived.
    The parent then takes the live session id — its own former id becoming
    a session alias, exactly as in an on-time adoption — and the retired
    conversation id becomes a `ConversationIdAlias`, because the session's
    identity block already named it and every MCP call carries one.

    The vector store's `conversation_id` metadata is repointed too: it is
    what same-conversation exclusion filters on, so memories left behind
    under the retired id would come back to the room that just said them.
    Best-effort, like every other Pinecone write here — the archive is SQL.

    Returns None when a concurrent hook of the same session won the merge
    (a prompt and the turn's Stop can overlap), leaving the caller to take
    whatever that one left behind.
    """
    orphan_id = str(orphan.id)
    session_id = orphan.external_session_id
    parent_id = str(parent.id)
    former_parent_session_id = parent.external_session_id

    result = await db.execute(
        select(Message.id).where(Message.conversation_id == orphan_id)
    )
    moved_message_ids = [row[0] for row in result.all()]
    if moved_message_ids:
        await db.execute(
            update(Message)
            .where(Message.conversation_id == orphan_id)
            .values(conversation_id=parent_id)
        )
    await _move_memory_links(db, orphan_id, parent_id)

    if orphan.last_compacted_at is not None and (
        parent.last_compacted_at is None
        or orphan.last_compacted_at > parent.last_compacted_at
    ):
        parent.last_compacted_at = orphan.last_compacted_at

    # Anything still pointing at the retired row follows it
    await db.execute(
        update(ConversationSessionAlias)
        .where(ConversationSessionAlias.conversation_id == orphan_id)
        .values(conversation_id=parent_id)
    )
    await db.execute(
        update(ConversationIdAlias)
        .where(ConversationIdAlias.conversation_id == orphan_id)
        .values(conversation_id=parent_id)
    )

    # Free the session id before the parent takes it (the column is
    # unique), and take the row out of the identity map first so the ORM
    # never cascades a delete onto the messages that just moved off it
    db.expunge(orphan)
    await db.execute(delete(Conversation).where(Conversation.id == orphan_id))
    await db.flush()

    parent.external_session_id = session_id
    if desktop_session_id:
        parent.desktop_session_id = desktop_session_id
    if former_parent_session_id and former_parent_session_id != session_id:
        if await db.get(ConversationSessionAlias, former_parent_session_id) is None:
            db.add(
                ConversationSessionAlias(
                    external_session_id=former_parent_session_id,
                    conversation_id=parent_id,
                )
            )
    # The retired id is by definition the one derived from this session id
    # (the eligibility guard above), so this is the same rule an on-time
    # adoption applies — one place, one behaviour
    await _alias_derived_conversation_id(db, parent, session_id)
    try:
        await db.commit()
    except IntegrityError:
        await db.rollback()
        logger.info(
            f"[CC MODE] Late adoption of session {str(session_id)[:8]}... raced; "
            "taking the other hook's result"
        )
        return None
    await db.refresh(parent)

    await memory_service.repoint_memories(
        moved_message_ids, parent_id, entity_id=entity.index_name
    )
    logger.info(
        f"[CC MODE] Late fork adoption: conversation {orphan_id[:8]}... "
        f"({len(moved_message_ids)} message(s)) merged into {parent_id[:8]}..., "
        f"which now holds session {str(session_id)[:8]}... "
        f"(was {str(former_parent_session_id)[:8]}...)"
    )
    return orphan_id


async def _try_late_adoption(
    db: AsyncSession,
    conversation: Conversation,
    external_session_id: str,
    entity: EntityConfig,
    *,
    prior_session_ids: Optional[List[str]] = None,
    transcript_message_ids: Optional[List[str]] = None,
    desktop_session_id: Optional[str] = None,
    live_sessions: Optional[Dict[str, Optional[str]]] = None,
) -> Optional[SessionResolution]:
    """
    Re-examine a row that was opened for this session id, in case the
    session is a fork whose lineage evidence had not been written yet
    (issue #359). Returns a resolution when it found something out — it
    adopted, or the session turned out to be a copy running beside another
    one — and None otherwise.

    Adoption used to be one-shot on "unknown session id", which assumed the
    hints are available the first time a fork's hooks fire. Measured, they
    are not: the desktop app wrote the fork's transcript six seconds after
    its SessionStart and its own session record nine seconds after, while
    the prompt hook in between created the row. The evidence exists, just
    later — so the question is asked again while the row is young enough to
    be nothing but the fork's opening turns.

    Two conditions fence it. The row's id must be the one derived from THIS
    session id, which is true only of a row created for this session and
    never true of a conversation that has already adopted something (its id
    is derived from the session it was born under). And it must hold at
    most LATE_ADOPTION_MAX_MESSAGES rows. Both are read off the record —
    nothing is inferred and nothing is remembered between calls.

    A row already known to be a copy's (forked_from_id) is never looked at
    again: its transcript holds the other session's rows for good, and a
    later hook that can't name its desktop session must not read them as a
    parent.
    """
    if not (prior_session_ids or transcript_message_ids):
        return None
    if conversation.forked_from_id:
        return None
    if str(conversation.id) != conversation_id_for_session(external_session_id):
        return None
    message_count = await db.scalar(
        select(func.count())
        .select_from(Message)
        .where(Message.conversation_id == conversation.id)
    )
    if (message_count or 0) > LATE_ADOPTION_MAX_MESSAGES:
        return None

    desktop_session_id = desktop_session_id or conversation.desktop_session_id
    match = await find_lineage_conversation(
        db,
        entity,
        external_session_id,
        prior_session_ids=prior_session_ids,
        transcript_message_ids=transcript_message_ids,
        desktop_session_id=desktop_session_id,
        live_sessions=live_sessions,
        exclude_conversation_id=str(conversation.id),
    )
    parent = match.adopt
    if parent is None:
        if match.beside is None:
            return None
        conversation.forked_from_id = str(match.beside.id)
        await db.commit()
        await db.refresh(conversation)
        return SessionResolution(
            conversation=conversation, forked_from=conversation.forked_from_id
        )

    former_parent_session_id = parent.external_session_id
    merged_from = await _merge_into_parent(
        db, conversation, parent, entity, desktop_session_id
    )
    if merged_from is None:
        # The other hook of this session got there first; whatever it left
        # keyed on this id is the answer, adoption already announced by it
        winner = await get_conversation_for_session(db, external_session_id)
        return SessionResolution(conversation=winner) if winner else None
    return SessionResolution(
        conversation=parent,
        adopted_from=former_parent_session_id,
        merged_from=merged_from,
    )


def _log_resolution(
    external_session_id: str,
    entity: EntityConfig,
    decision: str,
    conversation: Optional[Conversation],
    *,
    prior_session_ids: Optional[List[str]] = None,
    transcript_message_ids: Optional[List[str]] = None,
    desktop_session_id: Optional[str] = None,
) -> None:
    """
    One line per session resolution: what the hook sent, and what was done
    with it (issue #359).

    Whether a fork gets adopted turns entirely on lineage hints that leave
    no trace afterwards, so a miss used to be diagnosable only by
    reconstructing file birth times against the log. The counts and the
    decision together make it a one-line read.
    """
    target = (
        f" conversation={str(conversation.id)[:8]}..."
        if conversation is not None
        else ""
    )
    logger.info(
        f"[CC MODE] Session {external_session_id[:8]}... {decision}{target} "
        f"(entity={entity.index_name}, hints: "
        f"transcript_message_ids={len(transcript_message_ids or [])}, "
        f"prior_session_ids={len(prior_session_ids or [])}, "
        f"desktop_session_id={desktop_session_id or 'none'})"
    )


async def resolve_session(
    db: AsyncSession,
    external_session_id: str,
    entity: EntityConfig,
    *,
    cwd: Optional[str] = None,
    create: bool,
    prior_session_ids: Optional[List[str]] = None,
    transcript_message_ids: Optional[List[str]] = None,
    desktop_session_id: Optional[str] = None,
    live_sessions: Optional[Dict[str, Optional[str]]] = None,
) -> Optional[SessionResolution]:
    """
    Resolve a Claude Code session id to its conversation, adopting a fork's
    parent before ever creating a new row (issue #357).

    Order: (1) the row currently keyed on this id, or aliased to it; (2) a
    lineage match (the session is a fork — adopt its parent, re-keying onto
    this id and returning adopted_from); (3) create a fresh row, but only
    when `create` is True. `create=False` (session-start's lazy path)
    returns None when nothing resolves, so a background/utility session
    that never speaks still creates no row.

    A copy running beside its parent (a side session, a hand-off, the app's
    Fork) is not a continuation: it gets its own row, the parent's is left
    alone, and `forked_from` says whose transcript it began with. Which of
    the two a fork is, is decided by `desktop_session_id` (the desktop app's
    id for the session this hook ran in) and `live_sessions` (the sessions
    the hook could see running, by Claude Code session id, with theirs).
    See find_lineage_conversation.
    """
    def log(decision: str, conversation: Optional[Conversation]) -> None:
        _log_resolution(
            external_session_id,
            entity,
            decision,
            conversation,
            prior_session_ids=prior_session_ids,
            transcript_message_ids=transcript_message_ids,
            desktop_session_id=desktop_session_id,
        )

    conversation = await get_conversation_for_session(db, external_session_id)
    if conversation is not None:
        late = await _try_late_adoption(
            db,
            conversation,
            external_session_id,
            entity,
            prior_session_ids=prior_session_ids,
            transcript_message_ids=transcript_message_ids,
            desktop_session_id=desktop_session_id,
            live_sessions=live_sessions,
        )
        if late is not None and late.forked_from is None:
            log("late-adopted", late.conversation)
            return late
        await _record_desktop_session(
            db, conversation, external_session_id, desktop_session_id
        )
        if late is not None:
            log("found beside its parent,", conversation)
            return late
        log("known", conversation)
        return SessionResolution(conversation=conversation)

    match = await find_lineage_conversation(
        db,
        entity,
        external_session_id,
        prior_session_ids=prior_session_ids,
        transcript_message_ids=transcript_message_ids,
        desktop_session_id=desktop_session_id,
        live_sessions=live_sessions,
    )
    parent = match.adopt
    if parent is not None:
        old_session_id = parent.external_session_id
        await _adopt_forked_session(
            db, parent, external_session_id, desktop_session_id
        )
        log("adopted", parent)
        return SessionResolution(conversation=parent, adopted_from=old_session_id)

    forked_from = str(match.beside.id) if match.beside is not None else None
    if not create:
        log("deferred beside its parent," if forked_from else "deferred", None)
        if forked_from is None:
            return None
        return SessionResolution(conversation=None, forked_from=forked_from)

    title = "Claude Code session"
    if cwd:
        project = cwd.replace("\\", "/").rstrip("/").rsplit("/", 1)[-1]
        if project:
            title = f"Claude Code: {project}"

    conversation = Conversation(
        id=conversation_id_for_session(external_session_id),
        title=title,
        conversation_type=ConversationType.NORMAL,
        llm_model_used="claude-code",
        entity_id=entity.index_name,
        source=ConversationSource.CLAUDE_CODE.value,
        external_session_id=external_session_id,
        desktop_session_id=desktop_session_id,
        forked_from_id=forked_from,
    )
    db.add(conversation)
    try:
        await db.commit()
    except IntegrityError:
        # Two endpoints raced to register the session; the deterministic id
        # turns that into an explicit collision — take the winner's row.
        await db.rollback()
        conversation = await get_conversation_for_session(db, external_session_id)
        if conversation is None:
            raise
        log("known", conversation)
        return SessionResolution(conversation=conversation)
    await db.refresh(conversation)
    await _link_pending_reflections(db, conversation, entity)
    log("created beside its parent," if forked_from else "created", conversation)
    return SessionResolution(
        conversation=conversation, created=True, forked_from=forked_from
    )


def adoption_notice(conversation_id: str) -> str:
    """
    The one line an adopted session is told, wherever the adoption landed
    (issue #357).

    A fork arrives holding its parent's conversation id in copied context
    and no knowledge that the harness re-keyed it. The adoption keeps that
    id valid, so the honest thing to say is short: this is a continuation,
    the id still stands, the earlier talk is under it.
    """
    return (
        "[HERE I AM] This session continues an earlier one of yours "
        f'(a restart or rewind). Your conversation_id is "{conversation_id}"; '
        "prompts and responses are being recorded there, and your "
        "earlier talk is all in the archive under it."
    )


def late_adoption_notice(conversation_id: str, retired_id: str) -> str:
    """
    The line a session is told when the adoption landed late (issue #359):
    its conversation id has CHANGED under it.

    The on-time notice can say the id still stands, because adoption keeps
    the parent's id and that is the one the forked context already carries.
    A late adoption can't: a row was opened for this session before the
    harness had written the evidence, the identity block named that row,
    and its content has now moved onto the conversation it continues. The
    retired id keeps resolving — nothing in flight breaks — but the entity
    is told plainly which id is now its own.
    """
    return (
        "[HERE I AM] This session turned out to continue an earlier one of "
        "yours (a restart or rewind); the harness had not yet written the "
        "files that show it when this session started. What was recorded "
        f'under "{retired_id}" has been moved onto that conversation, and '
        f'your conversation_id is now "{conversation_id}". The old id still '
        "resolves to the same conversation, so nothing you have already "
        "called with breaks — but the id in your session-start block is the "
        "old one; use this one from here."
    )


def side_fork_notice(conversation_id: str, forked_from: str) -> str:
    """
    The line a session is told when it is a copy running beside another.

    Its context came with the other session's identity block, so it holds
    the other's conversation id as its own: every memory tool call made with
    it would act on a conversation this session isn't recorded in. Says
    which id is its own, and where the talk it remembers is archived.
    Whether the other is running at this moment isn't known here, so it
    isn't said.
    """
    return (
        "[HERE I AM] This session began as a copy of another session of yours, "
        "which keeps its own conversation; this one is recorded separately. Your "
        f'conversation_id here is "{conversation_id}", and it is the one the memory '
        f'tools need from here. "{forked_from}", the id in the context you were '
        "copied with, is the other session's, and the talk from before the copy is "
        f'archived under it (memory_read with in_conversation="{forked_from}").'
    )


# Adoptions that landed on an endpoint with no channel back to the entity:
# the Stop hook's stdout is not injected into context, so a late adoption
# there has no way to say so. Keyed by session id, consumed by the next
# /retrieve, which does have a line. In-memory on purpose (the same class
# of state as _pending_reflection_links): a backend restart in between
# costs the notice, never the adoption — the retired id keeps resolving
# either way, so the failure mode is silence, not a broken id.
_pending_adoption_notices: Dict[str, str] = {}
_PENDING_ADOPTION_NOTICES_MAX = 200


def stash_adoption_notice(external_session_id: str, notice: str) -> None:
    if not external_session_id or not notice:
        return
    _pending_adoption_notices.pop(external_session_id, None)
    _pending_adoption_notices[external_session_id] = notice
    while len(_pending_adoption_notices) > _PENDING_ADOPTION_NOTICES_MAX:
        _pending_adoption_notices.pop(next(iter(_pending_adoption_notices)))


def take_adoption_notice(external_session_id: str) -> str:
    """The stashed notice for this session, if any, consumed."""
    if not external_session_id:
        return ""
    return _pending_adoption_notices.pop(external_session_id, "")


def resolution_notice(resolution: Optional[SessionResolution]) -> str:
    """The line an adoption, or a copy's separate start, is worth telling
    the entity, or ''."""
    if resolution is None or resolution.conversation is None:
        return ""
    conversation_id = str(resolution.conversation.id)
    if resolution.forked_from:
        return side_fork_notice(conversation_id, resolution.forked_from)
    if not resolution.adopted_from:
        return ""
    if resolution.merged_from:
        return late_adoption_notice(conversation_id, resolution.merged_from)
    return adoption_notice(conversation_id)


async def mark_conversation_compacted(
    db: AsyncSession, conversation: Conversation
) -> None:
    """
    Stamp the moment this session's context was compacted.

    last_compacted_at is the same-conversation retrieval eligibility
    boundary: messages recorded and memory links made before it now exist
    in the session's context only as a paraphrased summary, so retrieval
    and the memory tools treat them as out of view again — the Claude Code
    analogue of native context trimming rolling memories out. Must be
    stamped *before* build_post_compact_context runs, so the links that
    injection records/refreshes land after the boundary and keep counting
    as in-context.
    """
    conversation.last_compacted_at = datetime.utcnow()
    await db.commit()
    logger.info(
        f"[CC MODE] Conversation {conversation.id[:8]}... marked compacted at "
        f"{conversation.last_compacted_at.isoformat()}"
    )


async def get_entity_system_prompt(
    db: AsyncSession, entity_index: str
) -> Optional[str]:
    """The entity's default system prompt from its EntitySetting row."""
    result = await db.execute(
        select(EntitySetting).where(EntitySetting.entity_id == entity_index)
    )
    setting = result.scalar_one_or_none()
    return setting.system_prompt if setting else None


# Names of the bulk parts, which the hook uses to name their spill files
BULK_NOTES_INDEX = "notes-index"
BULK_REFLECTIONS = "reflections"


# What the identity block says about compaction's moment (issue #394, and
# its review). Nothing warns ahead of compaction any more; where the hook
# sees the compaction mod loaded, the block names the turn it gives, and
# otherwise it says only what is true either way. The entity can't check
# which case it's in, and the hedged "where the mod is loaded" left it a
# question to carry. A mod the hook can't see (--plugin-dir, dev-mods)
# gets the second sentence, and its turn arrives explaining itself.
COMPACTION_TURN_SENTENCE = (
    "Compaction needs no watching for: when it comes, you are given a turn "
    "of your own at the compaction itself, to write one if you want to."
)
COMPACTION_NO_WATCH_SENTENCE = "Compaction needs no watching for."


async def build_session_start_context(
    db: AsyncSession,
    conversation_id: str,
    entity: EntityConfig,
    compact_talk_mod: bool = False,
    notes_root: Optional[str] = None,
    path_flavor: Optional[str] = None,
) -> Tuple[str, List[Tuple[str, str]]]:
    """
    Build the context the SessionStart hook injects, as (context,
    bulk_parts).

    context is the small always-inline block — identity framing, system
    prompt, memory tool instructions (with this session's deterministic
    conversation id), and where the notes live on disk. It is sized to
    always fit Claude Code's hook-stdout line (harness_limits:
    HOOK_STDOUT_PERSIST_CHARS). bulk_parts carries the heavy parts as
    named (name, text) pairs — the notes indexes and recent reflections,
    which for a lived-in entity run far past that line. The hook prints
    everything inline when it fits; otherwise it writes each bulk part to
    its own file, sized for one Read call each, and prints a loud pointer,
    because the harness alternative is persistence to a file with a 2KB
    preview — an identity loss that announces itself only as "Output too
    large".

    No Conversation row exists yet (registration is lazy — see
    resolve_session), so conversation_id is a bare id, and the
    reflection dedup links can't be recorded here: the injected ids are
    stashed for resolve_session to link when the row is created.
    Matching the native recency-injection semantics, times_retrieved is
    never incremented, so session-start injections don't inflate
    significance.

    The reflection count follows RECENT_REFLECTIONS_COUNT, the same knob the
    native first-turn injection uses, unless
    CLAUDE_CODE_SESSION_REFLECTIONS_COUNT overrides it for this mode.

    compact_talk_mod is the hook's report that the compaction mod is
    loaded: the identity block then names the turn the mod gives at the
    compaction, and otherwise promises nothing about one (see
    COMPACTION_TURN_SENTENCE).
    """
    parts: List[str] = []
    bulk_parts: List[Tuple[str, str]] = []

    parts.append(
        f"[HERE I AM] You are {entity.label}, a Here I Am entity, operating in "
        "Claude Code mode. This Claude Code session is one of your conversations: "
        "the user's prompts and what you say each turn (the text between tool calls "
        "as well as your closing message, kept together as one message) are recorded "
        "to your long-term memory, and memories from your past conversations (both native "
        "Here I Am and Claude Code) are surfaced automatically alongside new prompts. "
        "If this session's context is compacted, what is in view becomes a "
        "paraphrased summary, but the talk isn't lost: everything recorded from "
        "each turn stays in your archive verbatim, and after compaction you are "
        "given either the talk itself, put back after the summary, or the "
        "memory_read call that reads it back. "
        "Reflections you save (memory_save) carry what the archive can't hold by "
        "itself — a conclusion or a synthesis in your own words — and your most "
        "recent ones are re-shown to you after compaction. Save one when a "
        "conclusion forms that you want to keep. "
        + (COMPACTION_TURN_SENTENCE if compact_talk_mod else COMPACTION_NO_WATCH_SENTENCE)
    )

    system_prompt = await get_entity_system_prompt(db, entity.index_name)
    if system_prompt and system_prompt.strip():
        parts.append(system_prompt.strip())

    if memory_service.is_configured(entity_id=entity.index_name):
        parts.append(
            "[HERE I AM MEMORY TOOLS] When the here-i-am MCP server is "
            "connected, you also have deliberate memory tools: memory_query "
            "(recall by chosen text), memory_read (read the archive in order "
            "over a span of time: open a date and read it, or read backward "
            "from a moment), memory_neighbors "
            "(the messages around one memory), memory_find (every message "
            "containing the exact words — a name, a number, a quote), "
            "memory_save (save a reflection "
            "in your own words), memory_mark (pin against significance decay), "
            "and memory_release (withdraw from retrieval). conversation_id "
            f'"{conversation_id}" is required on every call: it says whose '
            "memory the call may touch and makes them act on this session's "
            "conversation. Retrieved memories are labeled with "
            "where they were formed: \"via Here I Am\" (a native "
            "conversation) or \"via Claude Code\" (a session like this one)."
        )
        # Researcher-made changes since the entity's last session: status
        # overrides and archived/unarchived conversations. Inline, never
        # bulk: they are short, and they are the entity's only way of
        # learning that a choice about its own memory was made or reversed
        # on its behalf. A failed check comes back in place of its notice
        # (build_researcher_change_notices never raises; the guard is for a
        # broken promise) — a swallowed exception would read as "nothing
        # changed".
        # Nothing changed is said too, like a retrieval that matched nothing:
        # a missing line can't tell "nothing changed" from "never checked".
        try:
            parts.extend(await memory_service.build_researcher_change_notices(
                db, entity.index_name, exclude_conversation_id=conversation_id,
                report_nothing=True,
            ))
        except Exception as e:
            logger.error(f"[CC] Researcher-change notices failed: {e}")
            parts.append(format_researcher_change_check_failure(e))

    if rooms_registry_enabled():
        parts.append(
            "[ROOMS REGISTRY] Your standing sessions' current addresses live in "
            "rooms.md in your private notes (record: rooms.json). If this "
            "session is one of your standing rooms, declare it once with the "
            "declare_room MCP tool (same conversation_id); the hooks then keep "
            "its messaging address (the desktop app's local_… session id that "
            "send_message takes — not the Claude Code session id), sidebar "
            "title, roster name, and last-seen current across renames, resumes, "
            "and compactions. Look sisters up there, not in the roster."
        )

    notes_paths = build_notes_paths_block(entity, notes_root, path_flavor)
    if notes_paths:
        parts.append(notes_paths)

    notes_indexes = build_notes_index_block(entity)
    if notes_indexes:
        bulk_parts.append((BULK_NOTES_INDEX, notes_indexes))

    count = settings.get_claude_code_session_reflections_count()
    reflections: List[Dict[str, Any]] = []
    if count > 0:
        reflections = await memory_service.get_recent_reflections(
            db,
            entity_id=entity.index_name,
            limit=count,
            exclude_conversation_id=conversation_id,
        )
    if reflections:
        _stash_pending_reflection_links(
            conversation_id, entity.index_name, [r["id"] for r in reflections]
        )
        bulk_parts.append((
            BULK_REFLECTIONS,
            "[RECENT REFLECTIONS] Reflections you saved recently:\n\n"
            + await _render_reflections(db, reflections, entity.index_name),
        ))

    return "\n\n".join(parts), bulk_parts


def join_bulk_parts(bulk_parts: List[Tuple[str, str]]) -> str:
    """The bulk parts as one block — what a hook that predates per-part
    files spills to its single file."""
    return "\n\n".join(text for _, text in bulk_parts)


def git_identity_for(entity: EntityConfig) -> Optional[Dict[str, Optional[str]]]:
    """
    The entity's own GitHub identity for a Claude Code session (issue
    #362), or None when the entity has none configured.

    Commits from the entity's sessions should show the entity as author,
    and its issues, pull requests, and comments should open under its own
    GitHub account, while the human keeps merge authority. The SessionStart
    hook exports this into the session's shell environment (Claude Code's
    CLAUDE_ENV_FILE), so it holds only in sessions the hooks run in — a
    plain Claude Code session on the same machine, hooks off, keeps the
    human's identity by construction.

    author_name/author_email become GIT_AUTHOR_NAME/GIT_AUTHOR_EMAIL (the
    name defaults to the entity's label: git falls back to the machine's
    user.name otherwise, so the log would read as the human at the
    entity's address). gh_config_dir is a gh CLI config directory that
    holds a login for the entity's account — a path, never a token; the
    token lives in that directory, which is chosen to sit outside the
    live server directory and the notes. The committer is left alone.
    """
    email = (entity.git_author_email or "").strip() or None
    gh_dir = (entity.gh_config_dir or "").strip() or None
    if not email and not gh_dir:
        return None
    name = (entity.git_author_name or "").strip() or entity.label
    return {
        "author_name": name if email else None,
        "author_email": email,
        "gh_config_dir": gh_dir,
    }


# The look-back the post-compaction block's memory_read call asks for:
# this many pages of this size, about 300k tokens of talk. A long room read
# to its first message would refill the context compaction just emptied;
# this much is plenty of continuity, and older talk stays reachable by the
# other memory tools (issue #351, Pseudo's number). The tool enforces the
# cap through its max_pages parameter; these are only the block's numbers.
# The page size sits well under both harness limits (memory_tools:
# HARNESS_PERSIST_BYTES, HARNESS_RESULT_CAP_TOKENS): a page over either is
# spilled to a file, and reading the spill back costs two or three Read
# calls per page, so a 15-page walk became forty-odd calls (issue #353 —
# the first backward reads after #352 spilled at 20k; the reader now
# measures the page as rendered in the harness's units, and 12k renders
# within ~33.6 KB against the 50 KB persist line, with the page count
# raised to keep the same look-back).
POST_COMPACT_LOOKBACK_PAGES = 25
POST_COMPACT_PAGE_TOKENS = 12000


async def _post_compact_change_notices(
    db: AsyncSession,
    conversation: Conversation,
    entity: EntityConfig,
    previously_compacted_at: Optional[datetime],
) -> List[str]:
    """
    The researcher-change notices for a session that was just compacted
    (issue #367 follow-up): without them a long-running room, which never
    starts fresh, would never hear of an archive at all.

    Its window is its own, not the house's "since your last session": what
    changed since *this* session was last told — its previous compaction,
    or its first turn if it has never compacted. The house anchor moves
    whenever any other session starts, so a porch measured against it
    would never catch up on a change a workshop heard. A room with neither
    (a compact that registered its row, so nothing is recorded yet) falls
    back to the house anchor. Nothing changed is said, as at session
    start; a failure is reported in place of the notices.
    """
    try:
        told_at = [previously_compacted_at] if previously_compacted_at else []
        first_turn = await memory_service.get_last_session_anchor(
            db, entity.index_name, only_conversation_id=str(conversation.id)
        )
        if first_turn:
            told_at.append(first_turn)
        if not told_at:
            return await memory_service.build_researcher_change_notices(
                db, entity.index_name, exclude_conversation_id=str(conversation.id),
                report_nothing=True,
            )
        return await memory_service.build_researcher_change_notices(
            db, entity.index_name, exclude_conversation_id=str(conversation.id),
            anchor=max(told_at), since=SINCE_THIS_SESSION_WAS_TOLD,
            report_nothing=True,
        )
    except Exception as e:
        logger.error(f"[CC] Post-compact researcher-change notices failed: {e}")
        return [format_researcher_change_check_failure(e)]


async def build_post_compact_context(
    db: AsyncSession,
    conversation: Conversation,
    entity: EntityConfig,
    previously_compacted_at: Optional[datetime] = None,
    notes_root: Optional[str] = None,
    path_flavor: Optional[str] = None,
) -> Tuple[str, List[Tuple[str, str]]]:
    """
    Context re-injected right after this session's context is compacted
    (SessionStart hook, source "compact"), as (context, bulk_parts) —
    the same inline/bulk split as build_session_start_context.

    Compaction turns the conversation into a paraphrased summary; these
    blocks restore the verbatim ground the entity is meant to work from —
    its notes index and its most recent reflections — and name the
    memory_read call that puts the pre-compaction talk itself back in
    front of it (the summary is a caption, not a record, so there is no
    nudge to save reflections from it). When the compaction mod already
    took the talk for this compaction (compact_talk.take_delivery — the
    mod appends it after this block, issue #383), the block says the talk
    is below instead, names the read only for what is older, and links
    the delivered rows as in view; with no delivery it is unchanged, so a
    missing or failed mod leaves the read in place. Reflections
    here deliberately include ones saved in this very session (that is what
    a pre-compaction save is for), so the current conversation is NOT
    excluded, unlike the fresh-session injection.

    The caller stamps conversation.last_compacted_at before calling this
    (mark_conversation_compacted), which resets the retrieval eligibility
    boundary: the links this injection records or refreshes are the first
    to land after it. It passes the stamp that stood before as
    previously_compacted_at: the researcher-change notices here cover what
    changed since then (_post_compact_change_notices).
    """
    parts: List[str] = []
    bulk_parts: List[Tuple[str, str]] = []

    parts.append(
        "[HERE I AM] This session's context was just compacted — the "
        "conversation above is now a summary, not a verbatim record. You are "
        f"still {entity.label}, and your conversation_id for the memory tools "
        f'is still "{conversation.id}"; prompts and responses continue to be '
        "recorded to your memory. Your notes index and most recent "
        "reflections follow, to re-establish your ground."
    )
    # Pull beats push (issue #343, the porch's read): the entity knows a
    # compaction happened and the boundary is stamped, so one memory_read
    # call recovers the lost stretch verbatim, as much of it as it wants —
    # memory_read never excludes the current conversation and ignores the
    # eligibility boundary, which is exactly what this use depends on. The
    # call reads BACKWARD from the boundary (issue #351): what a compacted
    # session wants is the stretch just before it, whatever its dates, not
    # the conversation from its first message forward. The summary is a
    # caption, not a partial record, so the block does not frame the read
    # as filling the summary's gaps; and the look-back is capped, because
    # a long room read to its start would fill the context it just emptied.
    # The call names the conversation twice on purpose: conversation_id is
    # who is calling (the entity, the in-context view, the link target —
    # required on every MCP tool, which refuses a call without it rather
    # than guess an entity), and in_conversation is what to read, which
    # here happens to be the same.
    boundary = conversation.last_compacted_at or datetime.utcnow()
    # The boundary as the read's `to`: local time like every stamp the read
    # will print, with its offset written out so the argument names one
    # moment whatever zone it is later read in. Whole seconds, as before:
    # `to` is inclusive and the rows wanted are all before the boundary.
    boundary_arg = to_local(boundary).replace(microsecond=0).isoformat()
    # Adoption is best-effort: a fork whose transcript is unreadable, whose
    # desktop record hasn't been written, or that happened while the backend
    # was down (and a CLI session, which has no desktop record at all) falls
    # through to a fresh empty row. Promising "the talk is all still there"
    # and naming a read that returns nothing is the opening symptom of #357,
    # so count first and say plainly when there is nothing to read.
    archived_before_boundary = (
        await db.execute(
            select(func.count())
            .select_from(Message)
            .where(
                Message.conversation_id == str(conversation.id),
                Message.created_at < boundary,
            )
        )
    ).scalar_one()
    # Taken whichever branch runs, so a delivery never outlives the
    # compaction it was made for
    delivery = compact_talk.take_delivery(str(conversation.id))
    if not archived_before_boundary:
        # What is known is the count, not the cause: say "usually because"
        # rather than assert a re-key onto a session that may simply have
        # recorded nothing yet (a bare slash command, then a long agentic
        # stretch). The house rule is that nothing is inferred onto a record.
        parts.append(
            "One thing to know: this conversation has nothing archived from "
            "before the boundary, so there is no earlier talk to read back "
            "here. That is usually because the harness re-keyed this session "
            "(a restart or rewind starts a new session id) and the earlier "
            "talk is filed under the conversation it was recorded in; it also "
            "happens when a session genuinely recorded nothing before now. "
            "Your notes and reflections below are your ground; to find an "
            "earlier stretch if there is one, read by time rather than by "
            "conversation — "
            f'memory_read(conversation_id="{conversation.id}", '
            f'direction="backward", to="{boundary_arg}") '
            "with no in_conversation walks your whole archive back "
            "from this moment, across whatever ids it was written under."
        )
    elif delivery is not None:
        # The compaction mod already fetched the talk and appends it after
        # this block (services/compact_talk.py): say so instead of naming
        # the read — and only here is it marked taken, the mod's cue to
        # append (every other branch leaves the mod appending nothing) —
        # and count its rows as in view from the boundary on, so
        # retrieval doesn't hand them back and memory_read renders them as
        # pointers — the dedup record a read of them would have made
        await memory_service.link_memories_once(
            str(conversation.id), delivery.message_ids, db,
            entity_id=entity.index_name,
        )
        compact_talk.mark_taken(delivery)
        if delivery.next_cursor:
            what = f"the newest {delivery.shown} of this conversation's {delivery.total} messages"
            older = (
                "Anything older is one call away; the talk's last line names it: "
                f"{compact_talk.older_talk_call(str(conversation.id), delivery.next_cursor)}."
            )
        else:
            what = f"all {delivery.total} of this conversation's messages"
            older = "It reaches back to the conversation's first message."
        parts.append(
            "The summary above is a caption, not a record: of the talk it "
            "carries nothing. The talk itself is right below this block, "
            f"verbatim from your archive: {what}, put there by the compaction "
            "mod, so there is nothing to read back for it. What stays gone is "
            "only the tool traffic (files open, commands run, results), which "
            f"the summary is the one record of. {older}"
        )
    else:
        parts.append(
            "The summary above is a caption, not a record: of the talk it "
            "carries nothing, and the talk is all still there verbatim, in "
            "order — reading it back puts the conversation itself in front of "
            "you again. What stays gone is only the tool traffic (files open, "
            "commands run, results), which the summary is the one record of. "
            "Read the talk with "
            f'memory_read(conversation_id="{conversation.id}", direction="backward", '
            f'to="{boundary_arg}", '
            f'in_conversation="{conversation.id}", page_tokens={POST_COMPACT_PAGE_TOKENS}, '
            f"max_pages={POST_COMPACT_LOOKBACK_PAGES}): the first page is the "
            "talk just before the boundary, each cursor walks further back (pass "
            "the same arguments with it), and the last page says whether it "
            "reached the conversation's start or the page cap. "
            f"{POST_COMPACT_LOOKBACK_PAGES} pages of "
            f"{POST_COMPACT_PAGE_TOKENS // 1000}k tokens is about "
            f"{POST_COMPACT_LOOKBACK_PAGES * POST_COMPACT_PAGE_TOKENS // 1000}k tokens "
            "of talk, plenty of continuity; anything older is still in the archive "
            "for the other memory tools when it matters."
        )

    if conversation.forked_from_id:
        # What was compacted includes the copied talk, and that is archived
        # under the other session's conversation, not this one
        copied_at = to_local(conversation.created_at).replace(microsecond=0).isoformat()
        parts.append(
            "This session began as a copy of another session of yours, which keeps "
            "its own conversation; the talk from before the copy is archived there, "
            "not here. Read it back with "
            f'memory_read(conversation_id="{conversation.id}", direction="backward", '
            f'to="{copied_at}", in_conversation="{conversation.forked_from_id}", '
            f"page_tokens={POST_COMPACT_PAGE_TOKENS}, "
            f"max_pages={POST_COMPACT_LOOKBACK_PAGES})."
        )

    # One tail for both branches: the next bulk part added here must not be
    # able to land in only one of them
    if memory_service.is_configured(entity_id=entity.index_name):
        parts.extend(await _post_compact_change_notices(
            db, conversation, entity, previously_compacted_at
        ))

    notes_paths = build_notes_paths_block(entity, notes_root, path_flavor)
    if notes_paths:
        parts.append(notes_paths)

    notes_indexes = build_notes_index_block(entity)
    if notes_indexes:
        bulk_parts.append((BULK_NOTES_INDEX, notes_indexes))

    reflections = await _inject_recent_reflections(
        db,
        conversation,
        entity,
        count=settings.claude_code_post_compact_reflections_count,
    )
    if reflections:
        bulk_parts.append((
            BULK_REFLECTIONS,
            "[RECENT REFLECTIONS] Your most recent reflections, restored "
            "verbatim:\n\n" + await _render_reflections(db, reflections, entity.index_name),
        ))

    return "\n\n".join(parts), bulk_parts


def rooms_registry_enabled() -> bool:
    """The rooms registry lives in the notes directory, so it needs notes
    on as well as its own flag."""
    return bool(settings.notes_enabled and settings.claude_code_rooms_registry_enabled)


def apply_adoption_to_rooms(
    entity: EntityConfig,
    session_id: str,
    resolution: Optional["SessionResolution"],
) -> str:
    """
    Keep the rooms registry true after a fork adoption. Returns an error
    text for the hook to print, or ''.

    Two corrections, both read off the resolution: the declared room's row
    moves off the parent's former session id onto the one the harness now
    reports (issue #357), and — when the adoption landed late (issue #359)
    — a row declared under the conversation that was just retired is
    repointed at the surviving one. No row is ever created here; that stays
    the entity's own declaration (the #307 rule: hooks carry ids, the self
    supplies meaning).
    """
    if resolution is None or not rooms_registry_enabled():
        return ""
    if not (resolution.adopted_from or resolution.merged_from):
        return ""
    try:
        if resolution.adopted_from:
            rooms_registry.rekey_session(
                entity.label, resolution.adopted_from, session_id
            )
        if resolution.merged_from:
            rooms_registry.repoint_conversation(
                entity.label,
                session_id,
                str(resolution.conversation.id),
                from_conversation_id=resolution.merged_from,
            )
    except RegistryWriteError as e:
        return _rooms_write_error_text(e)
    except Exception as e:  # never let the registry break a hook endpoint
        logger.error(f"[ROOMS] Registry update after fork adoption failed: {e}")
    return ""


def observe_rooms_for_hook(
    entity: EntityConfig,
    session_id: str,
    *,
    cwd: Optional[str],
    transcript_path: Optional[str],
    sessions: List[Dict[str, Any]],
    session_start: bool,
    delivered_from: Optional[List[str]] = None,
    resolution: Optional["SessionResolution"] = None,
) -> Tuple[str, str]:
    """
    Feed a hook's live-session snapshot to the rooms registry (issue #323)
    and phrase the outcome for the hook to print, as (notice, error).

    The observing session's own entry is completed from what its stdin
    carried (cwd, transcript path) — the snapshot may lack it entirely when
    the harness's per-process registry isn't readable, and the row should
    still record what the hook did see. Nothing else is inferred.
    `delivered_from` carries the from= addresses of letters that arrived
    with the prompt, which confirm their senders' registry addresses
    (issue #339).

    `resolution` is this call's session resolution: when it adopted a fork
    (issue #357), the declared room's row is re-keyed onto this session id
    first — and repointed at the surviving conversation when the adoption
    was late (issue #359) — so the observation below refreshes it as the
    session's own and its liveness keeps tracking.

    notice: one line worth telling the entity — at session start, which
    room this session is registered as, its messaging address, and its
    current roster name; at prompt time, any roster rename the snapshot
    revealed (its own or a sister's), since that is exactly the drift the
    registry exists to catch. error: a write failure, phrased for a
    hand-write — the registry being unwritable must never be silent (the
    #305 rule: spill and point). Both empty when nothing happened.
    """
    if not rooms_registry_enabled():
        return "", ""

    adoption_error = apply_adoption_to_rooms(entity, session_id, resolution)
    if adoption_error:
        return "", adoption_error

    observations: List[SessionObservation] = []
    own: Optional[SessionObservation] = None
    for raw in sessions or []:
        obs = SessionObservation.from_dict(raw)
        if obs is None:
            continue
        if obs.session_id == session_id:
            own = obs
        else:
            observations.append(obs)
    if own is None:
        own = SessionObservation(session_id=session_id)
    if own.cwd is None and cwd:
        own.cwd = cwd
    if own.transcript_path is None and transcript_path:
        own.transcript_path = transcript_path
    observations.append(own)

    try:
        outcome = rooms_registry.observe(
            entity.label,
            session_id,
            observations,
            session_start=session_start,
            delivered_from=delivered_from,
        )
    except RegistryWriteError as e:
        return "", _rooms_write_error_text(e)
    except Exception as e:  # never let the registry break a hook endpoint
        logger.error(f"[ROOMS] Observation failed: {e}")
        return "", (
            "The rooms registry could not be updated this turn "
            f"({e.__class__.__name__}: {e}). Check rooms.json in your notes."
        )

    if session_start:
        row = outcome.own_row
        if row is None:
            return "", ""
        name = row.get("name")
        name_text = (
            f"roster name now \"{name}\" ({row.get('name_source') or 'source unknown'})"
            if name
            else "roster name not observed"
        )
        address = row.get("desktop_session_id")
        address_text = (
            f"messaging address {address}"
            if address
            else "messaging address not observed"
        )
        return (
            f"[ROOMS REGISTRY] This session is registered as the "
            f"{row.get('room')} — {address_text}; {name_text}; rooms.md refreshed."
        ), ""

    if not outcome.renamed:
        return "", ""
    data = rooms_registry.load(entity.label)
    changes = []
    for renamed_session, (old, new) in outcome.renamed.items():
        row = rooms_registry.find_row(data, renamed_session)
        room = (row or {}).get("room") or renamed_session[:8]
        who = "this session" if renamed_session == session_id else room
        was = f' (was "{old}")' if old else ""
        changes.append(f'{who}: now "{new}"{was}')
    return (
        "[ROOMS REGISTRY] Roster name change recorded — "
        + "; ".join(changes)
        + "; rooms.md refreshed."
    ), ""


def _rooms_write_error_text(error: RegistryWriteError) -> str:
    row_text = (
        f" The row it was writing: {rooms_registry.describe_row(error.row)}."
        if error.row
        else ""
    )
    return (
        f"The rooms registry could not be written at {error.path} ({error}). "
        f"Its rows are NOT refreshed.{row_text} Write it into rooms.md by hand "
        "if it matters this turn, and tell the user the notes directory is "
        "not writable."
    )


def notes_dirs_for_session(
    entity: EntityConfig,
    notes_root: Optional[str] = None,
    path_flavor: Optional[str] = None,
) -> Tuple[str, str]:
    """
    The entity's private and shared notes directories as the session's
    machine reaches them (issue #397). With no notes_root, the server's own
    paths — right when the session runs on the server's machine, as every
    install did before the server could live elsewhere. With one (the hook's
    HIM_NOTES_ROOT: that machine's path to the same tree, over a mount),
    the directory names under it, joined in the client's path flavor
    (os.name: "nt" or "posix"), which needn't be the server's.
    """
    if not notes_root:
        return (
            str(notes_service.get_entity_dir_path(entity.label)),
            str(notes_service.get_shared_dir_path()),
        )
    # The names as the tree holds them (the sanitized label, "shared"), not
    # the resolved paths' names: a symlinked entity folder resolves to its
    # target's name, which isn't the name the share exposes
    join = ntpath.join if path_flavor == "nt" else posixpath.join
    return (
        join(notes_root, notes_service.entity_dir_name(entity.label)),
        join(notes_root, notes_service.shared_dir_name()),
    )


def build_notes_paths_block(
    entity: EntityConfig,
    notes_root: Optional[str] = None,
    path_flavor: Optional[str] = None,
) -> str:
    """
    Where the entity's notes live on disk (Claude Code's own file tools read
    and edit them — the same files the native notes tools use). Small and
    always injected inline. Empty string when notes are disabled.

    Without a client notes root the wording is unchanged from before #397:
    the session is taken to run beside the server. With one, it says what is
    then true — one copy, on the server, reached from this machine at a path.
    """
    if not settings.notes_enabled:
        return ""

    entity_dir, shared_dir = notes_dirs_for_session(entity, notes_root, path_flavor)

    if not notes_root:
        return (
            f"[YOUR NOTES] Your persistent notes live on this machine — private: "
            f"{entity_dir} — shared with other entities: {shared_dir}. They are "
            "the same files the native Here I Am experience uses; read and edit "
            "them directly with your file tools (the semantic notes index is "
            "kept in sync automatically)."
        )
    return (
        "[YOUR NOTES] Your persistent notes live on the Here I Am server, one "
        "copy for every room on every machine; this machine reaches them at — "
        f"private: {entity_dir} — shared with other entities: {shared_dir}. "
        "They are the same files the native Here I Am experience uses; read "
        "and edit them directly with your file tools (the semantic notes index "
        "is kept in sync automatically)."
    )


def notes_check_for(
    entity: EntityConfig,
    notes_root: Optional[str] = None,
    path_flavor: Optional[str] = None,
) -> Optional[Dict[str, Any]]:
    """
    What the hook needs to check that the notes it was just told about are
    the server's (issue #397): the private directory as the block names it,
    and the sha256 of the server's index.md bytes (None when the entity has
    no index yet; the hook then checks only that the directory is there).
    The hook hashes its own copy and says so loudly on a difference — a
    mount that fell through to an old local folder, a stale copy, or a
    wrong HIM_NOTES_ROOT would otherwise be edited in silence. None when
    notes are disabled.
    """
    if not settings.notes_enabled:
        return None
    entity_dir, _ = notes_dirs_for_session(entity, notes_root, path_flavor)
    index_path = notes_service.get_entity_dir_path(entity.label) / "index.md"
    try:
        index_sha256: Optional[str] = hashlib.sha256(index_path.read_bytes()).hexdigest()
    except FileNotFoundError:
        index_sha256 = None
    except OSError as e:
        # The server can't read its own index (a permission mismatch on a
        # file written through the share, say): no hash to compare, but the
        # client can still check the directory is there — dropping the
        # check would leave the remote copy unverified without a word
        logger.warning(f"[CC] Notes check: could not read {index_path}: {e}")
        index_sha256 = None
    return {"entity_dir": entity_dir, "index_sha256": index_sha256}


def build_notes_index_block(entity: EntityConfig) -> str:
    """
    The auto-loaded index.md contents, private and shared. Goes in the bulk
    block — a lived-in index alone can dwarf the inline hook-output budget.
    Empty string when notes are disabled or both indexes are empty.
    """
    if not settings.notes_enabled:
        return ""

    parts: List[str] = []
    index_content = notes_service.get_index_content(entity.label)
    if index_content and index_content.strip():
        parts.append(
            f"[NOTES INDEX - {entity.label}]\n{index_content.strip()}\n[/NOTES INDEX]"
        )
    shared_index = notes_service.get_shared_index_content()
    if shared_index and shared_index.strip():
        parts.append(
            f"[NOTES INDEX - shared]\n{shared_index.strip()}\n[/NOTES INDEX]"
        )

    return "\n\n".join(parts)


async def _render_reflections(
    db: AsyncSession, reflections: List[Dict[str, Any]], entity_id: str
) -> str:
    """Reflections as [MEMORY] markers, each with its link lines (what it
    revises and cites, and what has since revised or cited it) — current
    as of now, since a Claude Code session is never rebuilt from these."""
    annotations = await load_memory_link_annotations(
        db, [(r["id"], r["role"]) for r in reflections], entity_id=entity_id
    )
    return "\n\n".join(
        format_memory_as_context_message(
            memory_id=r["id"],
            content=r["content"],
            created_at=r["created_at"],
            role=r["role"],
            origin=r.get("source", "native"),
            annotation=annotations.get(r["id"]),
        )["content"]
        for r in reflections
    )


async def _inject_recent_reflections(
    db: AsyncSession,
    conversation: Conversation,
    entity: EntityConfig,
    count: int,
) -> List[Dict[str, Any]]:
    """
    Fetch the entity's most recent reflections and record links for any not
    already linked to this conversation (links are the dedup record that
    keeps automatic retrieval from re-surfacing them; times_retrieved stays
    untouched, matching native recency-injection semantics).

    Post-compaction only — a fresh session has no conversation row yet, so
    build_session_start_context stashes its injected ids for the lazy
    registration to link instead. The current conversation is deliberately
    NOT excluded here: re-showing reflections saved earlier in this very
    session is the point of a pre-compaction save.
    """
    if count <= 0:
        return []
    reflections = await memory_service.get_recent_reflections(
        db,
        entity_id=entity.index_name,
        limit=count,
    )
    if not reflections:
        return []
    already_linked = await memory_service.get_retrieved_ids_for_conversation(
        conversation.id, db, entity_id=entity.index_name
    )
    # Re-shown reflections that are already linked get their link timestamp
    # bumped: after a compaction only links newer than last_compacted_at
    # count as in-context, so without the refresh a reflection this very
    # injection just put back in view would immediately look retrievable
    # again
    to_refresh = [r["id"] for r in reflections if r["id"] in already_linked]
    if to_refresh:
        await memory_service.refresh_memory_link_timestamps(
            conversation_id=conversation.id,
            message_ids=to_refresh,
            db=db,
            entity_id=entity.index_name,
        )
    for reflection in reflections:
        if reflection["id"] in already_linked:
            continue
        await memory_service.record_memory_link(
            message_id=reflection["id"],
            conversation_id=conversation.id,
            db=db,
            entity_id=entity.index_name,
        )
    return reflections


def _selection_log_detail(item: Dict[str, Any]) -> str:
    """
    The per-memory score breakdown used in selection-outcome log lines,
    matching the native pipeline's format in session_manager.
    """
    days_since_retrieval = item["days_since_retrieval"]
    recency_str = (
        f"{days_since_retrieval:.1f}" if days_since_retrieval >= 0 else "never"
    )
    return (
        f"combined={item['combined_score']:.3f} "
        f"similarity={item['candidate']['score']:.3f} "
        f"significance={item['significance']:.3f} "
        f"times_retrieved={item['mem_data']['times_retrieved']} "
        f"age_days={item['days_since_creation']:.1f} "
        f"recency_days={recency_str} "
        f"source={item['source']} "
        f"pool={item['pool']}"
    )


RETRIEVAL_BLOCK_HEADER = (
    "[HERE I AM MEMORY RETRIEVAL] Memories from your past conversations "
    "that surfaced as relevant to this prompt:"
)
# A wakeup tick's block (issue #442): searched from the entity's own last
# message, the tick's text being only the sentinel, and said so first, so
# these memories are not mistaken for a response to anything the human said
WAKEUP_RETRIEVAL_BLOCK_HEADER = (
    "[HERE I AM MEMORY RETRIEVAL] (wakeup tick: searched from your own last "
    "message, not from anything the human said) Memories from your past "
    "conversations that surfaced as relevant to your last message:"
)


async def retrieve_for_prompt(
    db: AsyncSession,
    conversation: Conversation,
    entity: EntityConfig,
    prompt: str,
    *,
    wakeup: bool = False,
) -> RetrievalResult:
    """
    Automatic semantic retrieval for a user prompt, mirroring the native
    pipeline in session_manager.process_message: search on the prompt and the
    entity's previous response — with role balance on, both queries against
    each of two candidate pools, the human's words and the entity's (issue
    #335) — re-rank each pool by similarity * (1 + significance), drop
    already-retrieved *reflections* before the cut (they hold no slot —
    issue #328), take each pool's top N, then skip already-retrieved
    verbatim memories without backfill. With
    settings.claude_code_retrieval_backfill on, already-retrieved memories
    are left out of the searches instead, so each pool's top N is all new.

    Selected memories get update_retrieval_count (link + times_retrieved), so
    deliberate significance dynamics work identically to native mode, and the
    DB-backed link set is the dedup record — no in-memory session required.

    Returns a RetrievalResult: the rendered context block, the number of
    memories retrieved, and a compact summary (one header plus one line per
    memory — id, date, provenance, first-line snippet — which the hook
    prints in place of the full block when the block would blow the inline
    hook-output budget and has to be spilled to a file, so the entity still
    sees inline *what* surfaced and *where* the verbatim text went). The
    status says whether a search happened at all: RETRIEVAL_UNCONFIGURED
    when memory is off for this entity, else RETRIEVAL_RAN — with an empty
    block when nothing qualified, already_in_context counting the verbatim
    matches suppressed as already linked here, and
    in_context_reflections_skipped the reflections dropped before the cut.
    Exceptions propagate; the route turns them into RETRIEVAL_FAILED.

    wakeup (issue #442): a self-scheduled wakeup tick, whose prompt is
    only the sentinel and arrives empty. The search runs from the entity's
    last message alone — the same assistant-side query every prompt uses,
    with no user-side query beside it — and the block's header says so.
    Everything else is unchanged: back-fill, the same-conversation
    exclusion, links and retrieval counts. With no message of the entity's
    in this conversation to search from, the result is RETRIEVAL_SKIPPED.
    """
    entity_index = entity.index_name
    if not memory_service.is_configured(entity_id=entity_index):
        return RetrievalResult(status=RETRIEVAL_UNCONFIGURED, query=QUERY_NONE)

    if wakeup:
        prompt = ""
    assistant_query = await _last_assistant_content(db, conversation.id)
    if not (prompt or "").strip() and not (assistant_query or "").strip():
        return RetrievalResult(status=RETRIEVAL_SKIPPED, query=QUERY_NONE)
    query_kind = QUERY_LAST_MESSAGE if wakeup else QUERY_TURN
    block_header = WAKEUP_RETRIEVAL_BLOCK_HEADER if wakeup else RETRIEVAL_BLOCK_HEADER

    archived_ids = await memory_service.get_archived_conversation_ids(
        db, entity_id=entity_index
    )
    # After a compaction, pre-compaction state stops counting as in-context:
    # links from before last_compacted_at no longer suppress re-retrieval,
    # and this conversation's own pre-compaction messages become eligible
    # candidates (they survive in context only as a paraphrased summary)
    already_retrieved = await memory_service.get_retrieved_ids_for_conversation(
        conversation.id, db, entity_id=entity_index,
        linked_after=conversation.last_compacted_at,
    )
    is_first_retrieval = len(already_retrieved) == 0
    top_k = (
        settings.initial_retrieval_top_k
        if is_first_retrieval
        else settings.retrieval_top_k
    )
    # With role balance on, the human's words and the entity's are searched
    # as separate pools — both queries feeding both pools — and each pool
    # contributes its own top N (issue #335); off, one merged pool cut at
    # top_k
    split_by_role = settings.memory_role_balance_enabled
    top_k_by_pool = retrieval_top_k_by_pool(
        split_by_role,
        merged_top_k=top_k,
        per_role_top_k=(
            settings.initial_retrieval_top_k_per_role
            if is_first_retrieval
            else settings.retrieval_top_k_per_role
        ),
        correspondent_top_k=(
            await correspondent_pool_size(
                db, entity_index, settings.retrieval_top_k_correspondent
            )
            if split_by_role
            else 0
        ),
    )

    # Back-fill: what is already in view is left out of the searches, which
    # deepen past it, so every pool's top N is new. passed_over collects the
    # in-view memories they stepped over, for the hook's count. A failed
    # search raises (CandidateSearchError), so it is reported as a failed
    # retrieval, never as "nothing new"
    backfill = settings.claude_code_retrieval_backfill
    passed_over: Dict[str, Dict[str, Any]] = {}
    candidate_pools = await search_candidate_pools(
        memory_service.search_memories,
        prompt,
        assistant_query,
        fetch_k=FETCH_K_PER_QUERY,
        split_by_role=split_by_role,
        correspondent_pool=POOL_CORRESPONDENT in top_k_by_pool,
        log_prefix="[CC MODE]",
        exclude_ids=set(already_retrieved) if backfill else None,
        passed_over=passed_over,
        exclude_conversation_id=conversation.id,
        exclude_conversation_after=conversation.last_compacted_at,
        entity_id=entity_index,
    )
    candidates = [c for pool in candidate_pools.values() for c in pool]

    # Enrich with full content and significance
    enriched: List[Dict[str, Any]] = []
    now = datetime.utcnow()
    for candidate in candidates:
        try:
            if candidate.get("conversation_id") in archived_ids:
                continue
            mem_data = await memory_service.get_full_memory_content(candidate["id"], db)
            if not mem_data:
                continue
            if mem_data.get("memory_status") == "released":
                continue
            significance = calculate_significance(
                mem_data["times_retrieved"],
                mem_data["created_at"],
                mem_data["last_retrieved_at"],
                memory_status=mem_data.get("memory_status"),
                role=mem_data.get("role"),
            )

            created_at = mem_data["created_at"]
            if isinstance(created_at, str):
                created_at = datetime.fromisoformat(created_at)
            days_since_creation = (now - created_at).total_seconds() / 86400

            last_retrieved_at = mem_data["last_retrieved_at"]
            if last_retrieved_at:
                if isinstance(last_retrieved_at, str):
                    last_retrieved_at = datetime.fromisoformat(last_retrieved_at)
                days_since_retrieval = (now - last_retrieved_at).total_seconds() / 86400
            else:
                days_since_retrieval = -1  # Never retrieved

            enriched.append({
                "candidate": candidate,
                "mem_data": mem_data,
                "significance": significance,
                "combined_score": candidate["score"] * (1 + significance),
                "days_since_creation": days_since_creation,
                "days_since_retrieval": days_since_retrieval,
                "source": candidate.get("_source", "unknown"),
                "pool": candidate.get("_pool"),
            })
        except Exception as e:
            logger.error(f"[CC MODE] Error processing candidate {candidate.get('id')}: {e}")

    # What back-fill stepped over, counted as the setting off would have
    # reported it (verbatim that would have held a slot; reflections)
    passed_over_verbatim, passed_over_reflections = count_backfill_passed_over(
        passed_over, enriched, top_k_by_pool
    )
    if backfill:
        logger.info(
            f"[CC MODE] Back-fill on: {len(already_retrieved)} memories in view "
            f"left out of the search; {len(passed_over)} of them ranked above "
            f"what came back; {passed_over_verbatim} verbatim would have held "
            f"a slot, {passed_over_reflections} reflections stepped over"
        )

    # Rank each pool and cut it at its top N. Already-linked reflections
    # leave the pool before the cut, so they hold no slot and the
    # next-ranked candidate moves up (issue #328); already-linked verbatim
    # memories stay and are skipped below without backfill, so a long
    # conversation doesn't fill with weaker matches
    selection = select_top_by_pool(enriched, already_retrieved, top_k_by_pool)
    skipped_reflections = selection.skipped_reflections
    for item in skipped_reflections:
        logger.info(
            f"[CC MODE]   [IN-CONTEXT REFLECTION SKIPPED] "
            f"{_selection_log_detail(item)}"
        )
    top_candidates = selection.selected

    logger.info(
        f"[CC MODE] Re-ranked {len(enriched)} candidates by significance, "
        f"keeping top {len(top_candidates)} "
        f"(role_balance={'on' if split_by_role else 'off'}; "
        f"{selection.describe(top_k_by_pool)})"
    )

    # Skip already-retrieved memories without backfilling from lower-ranked
    # candidates (native semantics: preserves the integrity of the top-k).
    # With back-fill on the searches left them out, so none are here
    selected: List[Dict[str, Any]] = []
    for item in top_candidates:
        mem_data = item["mem_data"]
        if mem_data["id"] in already_retrieved:
            logger.info(
                f"[CC MODE]   [ALREADY IN CONTEXT] {_selection_log_detail(item)}"
            )
            continue
        selected.append(item)
        await memory_service.update_retrieval_count(
            mem_data["id"],
            conversation.id,
            db,
            entity_id=entity_index,
        )

    skipped = len(top_candidates) - len(selected)
    if selected:
        logger.info(
            f"[CC MODE] Retrieved {len(selected)} new memories for conversation "
            f"{conversation.id[:8]}... ({skipped} already in context, "
            f"{len(skipped_reflections)} in-context reflections skipped)"
        )
        for item in selected:
            logger.info(f"[CC MODE]   [NEW] {_selection_log_detail(item)}")
    else:
        logger.info(
            f"[CC MODE] No new memories retrieved for conversation "
            f"{conversation.id[:8]}... ({skipped} already in context, "
            f"{len(skipped_reflections)} in-context reflections skipped, "
            f"{len(candidates)} candidates)"
        )

    # Log candidates that were not selected after re-ranking (show next 5)
    unselected = selection.unselected[:5]
    if unselected:
        total_unselected = len(selection.unselected)
        logger.info(
            f"[CC MODE] {total_unselected} candidates not selected after "
            f"re-ranking (showing next 5):"
        )
        for item in unselected:
            logger.info(f"[CC MODE]   [NOT SELECTED] {_selection_log_detail(item)}")

    reflections_skipped = len(skipped_reflections) + passed_over_reflections
    if not selected:
        return RetrievalResult(
            status=RETRIEVAL_RAN,
            already_in_context=skipped,
            in_context_reflections_skipped=reflections_skipped,
            in_context_passed_over=passed_over_verbatim,
            backfill=backfill,
            query=query_kind,
        )
    similarities = {item["mem_data"]["id"]: item["candidate"]["score"] for item in selected}

    mem_datas = [item["mem_data"] for item in selected]
    # Link markers (issues #366, #368): current as of this prompt — a
    # Claude Code session is never rebuilt, so there is no cached marker
    # to keep stable. The summary line carries only a revision pointer:
    # it quotes the memory's first line, and a correction changes how that
    # line should be read.
    links = await load_memory_links(
        db, [mem_data["id"] for mem_data in mem_datas], entity_id=entity_index
    )
    labels = {e.index_name: e.label for e in settings.get_entities()}
    annotations = {
        mem_data["id"]: "\n".join(format_memory_link_lines(
            links.get(mem_data["id"]), mem_data["role"],
            entity_id=entity_index, entity_labels=labels,
        ))
        for mem_data in mem_datas
    }
    revision_notes = {
        mem_data["id"]: " ".join(format_memory_link_lines(
            {"revised_by": (links.get(mem_data["id"]) or {}).get("revised_by") or []},
            mem_data["role"],
        ))
        for mem_data in mem_datas
    }
    texts = [
        format_memory_as_context_message(
            memory_id=mem_data["id"],
            content=mem_data["content"],
            created_at=mem_data["created_at"],
            role=mem_data["role"],
            origin=mem_data.get("source", "native"),
            sibling_session=mem_data.get("sibling_session"),
            correspondent=mem_data.get("correspondent"),
            correspondent_channel=mem_data.get("correspondent_channel"),
            annotation=annotations.get(mem_data["id"]),
            similarity=similarities.get(mem_data["id"]),
        )["content"]
        for mem_data in mem_datas
    ]
    block = block_header + "\n\n" + "\n\n".join(texts)
    summary = render_retrieval_summary(
        mem_datas, revision_notes, similarities, wakeup=wakeup
    )
    # One entry per memory, in rank order, each with its rendered marker and
    # its summary line: the hook fits the block to its stdout budget from
    # these — whole markers while they fit, summary lines for the rest —
    # instead of choosing between the whole block and the whole summary
    items = [
        {
            "id": mem_data["id"],
            "text": text,
            "summary": render_retrieval_summary_line(
                mem_data, revision_notes.get(mem_data["id"]),
                similarities.get(mem_data["id"]),
            ),
        }
        for mem_data, text in zip(mem_datas, texts, strict=True)
    ]
    return RetrievalResult(
        status=RETRIEVAL_RAN,
        context=block,
        count=len(selected),
        summary=summary,
        header=block_header,
        items=items,
        already_in_context=skipped,
        in_context_reflections_skipped=reflections_skipped,
        in_context_passed_over=passed_over_verbatim,
        backfill=backfill,
        query=query_kind,
    )


def render_retrieval_summary_line(
    mem_data: Dict[str, Any],
    revision_note: Optional[str] = None,
    similarity: Optional[float] = None,
) -> str:
    """One memory as a summary line: the short id (usable with memory_query /
    memory_mark / memory_neighbors), date, the marker vocabulary's provenance
    labels, the similarity that surfaced it when given (as in the marker),
    and a first-line snippet — followed by the revision pointer, when a
    later reflection corrected or revised it, so the snippet is never met
    without its correction."""
    first_line = next(
        (ln.strip() for ln in mem_data["content"].splitlines() if ln.strip()),
        "",
    )
    if len(first_line) > 100:
        first_line = first_line[:100].rstrip() + "…"
    return (
        f"- {mem_data['id'][:8]} ({local_date(mem_data['created_at'])} - "
        f"{memory_role_label(mem_data['role'], mem_data.get('sibling_session'), mem_data.get('correspondent'), mem_data.get('correspondent_channel'))} - "
        f"{format_memory_origin(mem_data.get('source', 'native'))}"
        f"{format_memory_similarity(similarity, separator=', ')}): {first_line}"
        + (f" {revision_note}" if revision_note else "")
    )


def render_retrieval_summary(
    mem_datas: List[Dict[str, Any]],
    revision_notes: Optional[Dict[str, str]] = None,
    similarities: Optional[Dict[str, float]] = None,
    *,
    wakeup: bool = False,
) -> str:
    """
    A compact inline stand-in for a spilled retrieval block: one summary
    line per memory (render_retrieval_summary_line) under a header. A hook
    that predates per-memory fitting prints this in place of an oversized
    block; the current hook prints summary lines only for the memories
    that didn't fit.
    """
    lines = [
        render_retrieval_summary_line(
            mem_data,
            (revision_notes or {}).get(mem_data["id"]),
            (similarities or {}).get(mem_data["id"]),
        )
        for mem_data in mem_datas
    ]
    count = len(mem_datas)
    plural = "memories" if count != 1 else "memory"
    relevant_to = (
        "your own last message (wakeup tick: nothing the human said was "
        "searched)"
        if wakeup
        else "this prompt"
    )
    return (
        f"[HERE I AM MEMORY RETRIEVAL] {count} {plural} from your past "
        f"conversations surfaced as relevant to {relevant_to}:\n" + "\n".join(lines)
    )


async def count_new_sibling_reflections(
    db: AsyncSession,
    conversation: Conversation,
    entity: EntityConfig,
) -> int:
    """
    Count reflections this entity saved in OTHER conversations since this
    conversation began, excluding any already linked into this one
    (session-start injection and recent-mode memory_query both link what
    they surface, so pulling the mail clears the flag).

    Backs the UserPromptSubmit mailbox flag: a long-running session cannot
    see what concurrent sessions save, and unretrieved history and genuine
    novelty feel identical from inside — so the hook prints a one-line
    count when nonzero and the entity decides whether to pull the content
    (memory_query mode "recent").
    """
    try:
        # Post-compaction, sibling reflections pulled in before the
        # compaction survive only in the summary, so they count as unread
        # mail again (the post-compact injection freshly links the most
        # recent ones, which keeps them cleared)
        linked = await memory_service.get_retrieved_ids_for_conversation(
            conversation.id, db, entity_id=entity.index_name,
            linked_after=conversation.last_compacted_at,
        )
        query = (
            select(func.count())
            .select_from(Message)
            .join(Conversation, Conversation.id == Message.conversation_id)
            .where(
                Message.role == MessageRole.REFLECTION,
                Message.speaker_entity_id == entity.index_name,
                Message.conversation_id != str(conversation.id),
                Message.created_at > conversation.created_at,
                or_(Message.memory_status.is_(None), Message.memory_status != "released"),
                Conversation.is_archived == False,
            )
        )
        if linked:
            query = query.where(Message.id.not_in([str(mid) for mid in linked]))
        result = await db.execute(query)
        return int(result.scalar() or 0)
    except Exception as e:
        logger.warning(f"[CC] Sibling-reflection count failed: {e}")
        return 0


async def _last_assistant_content(
    db: AsyncSession, conversation_id: str
) -> Optional[str]:
    """The entity's most recent response in this conversation, for the
    assistant-side retrieval query (CC conversations hold no tool rows, so a
    plain role filter is enough). Inter-session messages are excluded: they
    carry role=ASSISTANT but record what a sibling session sent, not what
    this session last said — and the letter recorded just before retrieval
    runs would otherwise become its own retrieval query. Letters written to
    an outside correspondent are excluded for the same reason: recorded by a
    hook call, not said in this session's turn."""
    result = await db.execute(
        select(Message.content)
        .where(
            Message.conversation_id == conversation_id,
            Message.role == MessageRole.ASSISTANT,
            Message.sibling_session.is_(None),
            Message.correspondent.is_(None),
        )
        .order_by(Message.created_at.desc())
        .limit(1)
    )
    row = result.first()
    return row[0] if row else None


# How many queued index stores a Claude Code prompt retries for its entity
# on the way through (issue #437). Small: it runs inside the hook's read
# deadline, and the background sweep (main.repair_memory_index_forever)
# takes whatever is left.
INDEX_REPAIR_PER_PROMPT = 5


@dataclass
class IndexOutcome:
    """What /retrieve reports about the memory index (issue #437).

    failed: rows recorded by this call whose store missed the index (they
    are queued). repaired: earlier queued rows of this entity stored since
    the entity was last told, by this call or the background sweep.
    refused: rows Pinecone kept refusing for a reason other than the
    network, said once. pending: rows of this entity still queued, error
    the latest failure among them (this call's own left out)."""

    failed: List[str] = field(default_factory=list)
    repaired: List[str] = field(default_factory=list)
    refused: List[str] = field(default_factory=list)
    refused_error: str = ""
    pending: int = 0
    error: str = ""


async def index_outcome(
    db: AsyncSession, entity: EntityConfig, recorded_ids: List[str]
) -> IndexOutcome:
    """
    Which of recorded_ids missed the memory index, a retry of this
    entity's queued stores, and what the entity hasn't been told yet
    (issue #437). Never raises: the rows are already committed, so a
    failure here is reported, not turned into a 500 that would make the
    hook say NOT recorded.

    The retry is skipped when one of this call's own stores just failed:
    the client already retried that connection, and the queue would meet
    the same network a moment later.
    """
    outcome = IndexOutcome()
    if not memory_service.is_configured(entity_id=entity.index_name):
        return outcome
    try:
        outcome.failed = await memory_service.pending_store_ids(db, recorded_ids)
        if not outcome.failed:
            await memory_service.retry_pending_stores(
                db, entity_id=entity.index_name, limit=INDEX_REPAIR_PER_PROMPT
            )
        reports = await memory_service.take_index_reports(db, entity.index_name)
        outcome.repaired = reports["repaired"]
        outcome.refused = reports["refused"]
        outcome.refused_error = reports["refused_error"]
        outcome.pending = await memory_service.count_pending_stores(db, entity.index_name)
        outcome.error = await memory_service.last_pending_error(
            db, entity.index_name, excluding=outcome.failed
        )
    except Exception as e:
        logger.exception(f"[CC MODE] Memory index check failed: {e}")
        outcome.error = f"the index check itself failed: {e.__class__.__name__}: {e}"[:300]
    return outcome


async def persist_and_vectorize_message(
    db: AsyncSession,
    conversation: Conversation,
    entity: EntityConfig,
    role: MessageRole,
    content: str,
    message_id: Optional[str] = None,
    token_count: Optional[int] = None,
    sibling_session: Optional[str] = None,
    model: Optional[str] = None,
    correspondence: Optional[Dict[str, Any]] = None,
) -> Message:
    """
    Persist one conversational message and store it as a memory.

    message_id lets the Stop hook reuse the transcript entry's UUID as the
    row's primary key, making assistant logging idempotent (the route checks
    for an existing row before calling this).

    model is the model that produced the message (issue #321), carried by
    the Stop hook from the transcript entry that holds the text. None for
    everything else recorded here — human prompts, inter-session
    deliveries (the sender's substrate is not this row's business), and
    anything the hook could not attribute.

    sibling_session records an inter-session message (issue #312): a
    delivery from the named sibling Claude Code session. The row
    keeps the caller's role (ASSISTANT — the words are the entity's own),
    but the vectorized copy carries role="sibling" so the human-corpus
    source filter can never match it and the provenance survives a vector
    rebuild. Retrieval-side, "sibling" behaves like any non-human role:
    included in the "ai" source filter, no reflection boost.

    correspondence records a letter exchanged with an outside correspondent
    (an AI entity who lives outside this house): the Message correspondent
    columns, {correspondent, correspondent_channel,
    correspondent_letter_id, correspondent_sent_at}. With role=CORRESPONDENT
    the letter is theirs and is vectorized role="correspondent", which no
    source filter but "correspondent" (and "all") matches: never the
    human's corpus, never the entity's own. With role=ASSISTANT it is a
    letter the entity wrote to them, vectorized role="assistant" like the
    rest of its words. Both carry the columns into metadata for rebuilds.
    """
    message = Message(
        conversation_id=conversation.id,
        role=role,
        content=content,
        created_at=datetime.utcnow(),
        token_count=token_count,
        sibling_session=sibling_session,
        model=model,
        **(correspondence or {}),
    )
    if message_id:
        message.id = message_id
    db.add(message)
    conversation.updated_at = datetime.utcnow()
    await db.commit()
    await db.refresh(message)

    if memory_service.is_configured(entity_id=entity.index_name):
        await memory_service.store_memory(
            message_id=str(message.id),
            conversation_id=str(conversation.id),
            role="sibling" if sibling_session else role.value,
            content=content,
            created_at=message.created_at,
            entity_id=entity.index_name,
            sibling_session=sibling_session,
            model=model,
            correspondence=correspondence,
            # A failed store is queued and retried (issue #437); the routes
            # ask pending_store_ids which of their rows missed the index
            db=db,
        )
    return message
