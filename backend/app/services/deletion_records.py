"""
Tombstones for the researcher's permanent deletions (issue #433).

The deleting routes call these *before* they delete and commit, so the
record lands in the same commit as the delete: a delete that fails leaves
no record of a deletion that didn't happen, and one that succeeds can't
leave without its record. What is written is described on
app.models.memory_deletion.MemoryDeletion; what the entity is told is
memory_service.build_deletion_notice.
"""
import logging
from collections import Counter
from datetime import datetime
from typing import Dict, Iterable, List, Optional, Sequence

from pydantic import BaseModel, Field
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from app.config import settings
from app.models import (
    DELETION_KIND_CONVERSATION,
    DELETION_KIND_MESSAGES,
    Conversation,
    ConversationEntity,
    MemoryDeletion,
    Message,
    MessageRole,
)
from app.services.memory_service import MEMORY_ROLES

logger = logging.getLogger(__name__)

# The same bound as an archive note (routes/conversations.ARCHIVE_NOTE_MAX_LENGTH)
DELETION_NOTE_MAX_LENGTH = 500


class DeletionNote(BaseModel):
    """Optional body for a permanent delete (every deleting route): the
    researcher's note to the entity, quoted in the [MEMORY DELETION NOTICE]
    it gets at its next session, as archiving's note is. Leaving it out is
    a choice too — the notice then gives only the facts."""
    reason: Optional[str] = Field(default=None, max_length=DELETION_NOTE_MAX_LENGTH)

async def experience_entity_ids(db: AsyncSession, conversation: Conversation) -> List[str]:
    """
    The entities whose experience holds this conversation — the same three
    cases memory_service._entity_experience_clause selects, from the other
    side: every participant of a multi-entity conversation, the owner of a
    single-entity one, and the default entity for a legacy conversation
    with no entity_id. Also the indexes its messages were vectorized into,
    so the deleting routes use it to remove every copy, not just the one in
    `conversation.entity_id` (which for a multi-entity conversation is the
    "multi-entity" sentinel, an index nobody has).
    """
    if conversation.entity_id == "multi-entity":
        rows = await db.execute(
            select(ConversationEntity.entity_id)
            .where(ConversationEntity.conversation_id == str(conversation.id))
            .order_by(ConversationEntity.display_order)
        )
        return list(dict.fromkeys(row[0] for row in rows.all() if row[0]))
    if conversation.entity_id:
        return [conversation.entity_id]
    default_entity = settings.get_default_entity()
    return [default_entity.index_name] if default_entity else []


async def delete_vectors(
    service, message_ids: Sequence[str], entity_ids: Sequence[str], act: str
) -> int:
    """
    Remove each message's vector from every index holding a copy, for a
    researcher's delete. Returns how many messages are gone from all of
    them (messages, not copies: a multi-entity room has one per
    participant).

    A copy that wasn't removed is logged at warning level with its id and
    index, so it can be found and removed by hand: restore-from-vectors
    rebuilds conversations from exactly these records. The delete itself
    goes on, and the entity's notice promises only what the archive did
    (the words are gone from the archive and every memory surface), never
    that no copy survives anywhere.

    `service` is the memory service the route already asked
    is_configured(), so the check and the deletes go to one object.
    """
    removed = 0
    leftover = []
    for message_id in message_ids:
        whole = True
        for entity_id in entity_ids:
            if not await service.delete_memory(message_id, entity_id=entity_id):
                whole = False
                leftover.append(f"{message_id} in {entity_id}")
        removed += whole
    if leftover:
        logger.warning(
            f"[MEMORY] {act}: {len(leftover)} vector cop"
            f"{'y' if len(leftover) == 1 else 'ies'} not removed from the index; "
            f"remove by hand or they can be restored: {', '.join(leftover)}"
        )
    return removed


def _role_bucket(message: Message, entity_id: str) -> str:
    """Whose words a deleted row was, as the entity being told names them."""
    if message.role == MessageRole.HUMAN:
        return "human"
    if message.role == MessageRole.CORRESPONDENT:
        return "correspondent"
    own = message.speaker_entity_id is None or message.speaker_entity_id == entity_id
    if not own:
        return "other_entity"
    if message.role == MessageRole.REFLECTION:
        return "reflection"
    return "yours"


def _records(
    entity_ids: Iterable[str],
    conversation: Conversation,
    messages: List[Message],
    kind: str,
    note: Optional[str],
    deleted_at: datetime,
) -> List[MemoryDeletion]:
    memories = [m for m in messages if m.role in MEMORY_ROLES]
    first = min((m.created_at for m in memories), default=None)
    last = max((m.created_at for m in memories), default=None)
    note = " ".join((note or "").split()) or None
    records = []
    for entity_id in entity_ids:
        counts: Dict[str, int] = dict(Counter(_role_bucket(m, entity_id) for m in memories))
        records.append(MemoryDeletion(
            entity_id=entity_id,
            kind=kind,
            conversation_id=str(conversation.id),
            source=conversation.source or "native",
            conversation_created_at=conversation.created_at,
            first_message_at=first,
            last_message_at=last,
            message_count=len(memories),
            role_counts=counts,
            deleted_at=deleted_at,
            note=note,
        ))
    return records


async def record_conversation_deletion(
    db: AsyncSession,
    conversation: Conversation,
    note: Optional[str] = None,
    deleted_at: Optional[datetime] = None,
) -> int:
    """
    Add (not commit) one tombstone per entity whose experience held the
    conversation, from the messages it still has. Returns how many.
    """
    messages = (await db.execute(
        select(Message).where(Message.conversation_id == str(conversation.id))
    )).scalars().all()
    records = _records(
        await experience_entity_ids(db, conversation), conversation, list(messages),
        DELETION_KIND_CONVERSATION, note, deleted_at or datetime.utcnow(),
    )
    db.add_all(records)
    return len(records)


async def record_messages_deletion(
    db: AsyncSession,
    conversation: Conversation,
    messages: List[Message],
    note: Optional[str] = None,
    deleted_at: Optional[datetime] = None,
) -> int:
    """
    Add (not commit) one tombstone per entity for messages deleted together
    in one act — a memory, or a human message with the response it got.
    Rows that are not memories (tool exchanges) don't count; an act that
    removes no memory records nothing. Returns how many records.
    """
    if not any(m.role in MEMORY_ROLES for m in messages):
        return 0
    records = _records(
        await experience_entity_ids(db, conversation), conversation, list(messages),
        DELETION_KIND_MESSAGES, note, deleted_at or datetime.utcnow(),
    )
    db.add_all(records)
    return len(records)
