"""
Routes for individual message operations (edit, delete).
"""
from datetime import datetime
from typing import List, Optional

from fastapi import APIRouter, Depends, HTTPException
from pydantic import BaseModel
from sqlalchemy import and_, select
from sqlalchemy.ext.asyncio import AsyncSession

from app.config import settings
from app.database import get_db
from app.models import (
    Conversation,
    ConversationEntity,
    ConversationSource,
    ConversationType,
    Message,
    MessageRole,
)
from app.services import llm_service, memory_service, session_manager
from app.services.deletion_records import DeletionNote, record_messages_deletion
from app.services.message_history import (
    delete_tool_exchange_messages,
    find_preceding_conversational_message,
)

router = APIRouter(prefix="/api/messages", tags=["messages"])


class MessageUpdate(BaseModel):
    """Request body for updating a message."""
    content: str


class MessageResponse(BaseModel):
    """Response for a message."""
    id: str
    conversation_id: str
    role: str
    content: str
    created_at: str
    token_count: Optional[int] = None
    times_retrieved: int = 0
    edited_at: Optional[str] = None


async def get_entity_ids_for_conversation(
    conversation: Conversation,
    db: AsyncSession
) -> List[str]:
    """
    Get the entity IDs to use for memory operations.

    For single-entity conversations: returns [conversation.entity_id]
    For multi-entity conversations: returns all participating entity IDs
    """
    if conversation.conversation_type == ConversationType.MULTI_ENTITY:
        result = await db.execute(
            select(ConversationEntity.entity_id)
            .where(ConversationEntity.conversation_id == str(conversation.id))
            .order_by(ConversationEntity.display_order)
        )
        entity_ids = [row[0] for row in result.fetchall()]
        return entity_ids if entity_ids else []
    else:
        return [conversation.entity_id] if conversation.entity_id else []


def get_entity_label(entity_id: str) -> Optional[str]:
    """Get the label for an entity from settings."""
    entity = settings.get_entity_by_index(entity_id)
    return entity.label if entity else None


async def next_turn_start(
    message: Message,
    db: AsyncSession,
) -> Optional[datetime]:
    """
    When the turn a human message opened ends: the created_at of the next
    human message, or None if it is the last turn in the conversation.

    Discarding a response has to take its tool exchange rows with it, and
    they are only identifiable by position - between the human message and
    whatever starts the following turn. Bounding on the next *human* message
    rather than on the response covers the turns that never produced one
    (the stream failed after the tools ran).
    """
    result = await db.execute(
        select(Message)
        .where(
            and_(
                Message.conversation_id == message.conversation_id,
                Message.created_at > message.created_at,
                Message.role == MessageRole.HUMAN,
            )
        )
        .order_by(Message.created_at)
        .limit(1)
    )
    following_human = result.scalar_one_or_none()
    return following_human.created_at if following_human else None


@router.put("/{message_id}")
async def update_message(
    message_id: str,
    data: MessageUpdate,
    db: AsyncSession = Depends(get_db),
):
    """
    Update a human message's content.

    This will:
    1. Update the message content in the database
    2. Update the message embedding in Pinecone
    3. Delete any subsequent assistant message (to be regenerated)
    4. Invalidate the session cache so context is rebuilt

    Only human messages can be edited, and only in native conversations: a
    Claude Code conversation is a record of a transcript Claude Code owns,
    so its rows are not rewritten (issue #433). An edit leaves no notice to
    the entity — it is ordinary use, often seconds after sending — but the
    message is stamped edited_at, which the archive readers show, so the
    changed words are never presented as the original. The response it
    discards goes without a record too, as regenerate's does.
    """
    # Get the message
    result = await db.execute(
        select(Message).where(Message.id == message_id)
    )
    message = result.scalar_one_or_none()

    if not message:
        raise HTTPException(status_code=404, detail="Message not found")

    if message.role != MessageRole.HUMAN:
        raise HTTPException(
            status_code=400,
            detail="Only human messages can be edited"
        )

    # Get the conversation to find the entity_id
    result = await db.execute(
        select(Conversation).where(Conversation.id == message.conversation_id)
    )
    conversation = result.scalar_one_or_none()

    if not conversation:
        raise HTTPException(status_code=404, detail="Conversation not found")

    if conversation.source == ConversationSource.CLAUDE_CODE.value:
        raise HTTPException(
            status_code=400,
            detail=(
                "Messages in a Claude Code conversation are a record and can't "
                "be edited"
            ),
        )

    # Find the subsequent assistant message (if any)
    result = await db.execute(
        select(Message)
        .where(
            and_(
                Message.conversation_id == message.conversation_id,
                Message.created_at > message.created_at,
                Message.role == MessageRole.ASSISTANT
            )
        )
        .order_by(Message.created_at)
        .limit(1)
    )
    subsequent_assistant_msg = result.scalar_one_or_none()

    # Update the message content
    message.content = data.content
    message.token_count = llm_service.count_tokens(data.content)
    message.edited_at = datetime.utcnow()

    # Delete the subsequent assistant message if it exists, together with the
    # tool exchange rows of that response - the edited message is about to be
    # answered again, and leftover exchanges would render as tool cards for a
    # response that no longer exists.
    deleted_assistant_id = None
    if subsequent_assistant_msg:
        deleted_assistant_id = subsequent_assistant_msg.id
        await db.delete(subsequent_assistant_msg)

    await delete_tool_exchange_messages(
        db,
        message.conversation_id,
        after=message.created_at,
        before=await next_turn_start(message, db),
    )

    # Update conversation timestamp
    conversation.updated_at = datetime.utcnow()

    await db.commit()
    await db.refresh(message)

    # Update Pinecone embedding for the edited message
    if memory_service.is_configured():
        # Get entity IDs for memory operations (handles multi-entity)
        entity_ids = await get_entity_ids_for_conversation(conversation, db)

        for entity_id in entity_ids:
            # Delete old embedding and store new one
            await memory_service.delete_memory(message_id, entity_id=entity_id)
            await memory_service.store_memory(
                message_id=message.id,
                conversation_id=message.conversation_id,
                role="human",
                content=data.content,
                created_at=message.created_at,
                entity_id=entity_id,
                db=db,
            )

            # Also delete the subsequent assistant message from Pinecone
            if deleted_assistant_id:
                await memory_service.delete_memory(
                    deleted_assistant_id,
                    entity_id=entity_id
                )

    # Invalidate the session cache so it gets rebuilt
    session_manager.close_session(message.conversation_id)

    return {
        "message": MessageResponse(
            id=message.id,
            conversation_id=message.conversation_id,
            role=message.role.value,
            content=message.content,
            created_at=message.created_at.isoformat(),
            token_count=message.token_count,
            times_retrieved=message.times_retrieved,
            edited_at=message.edited_at.isoformat() if message.edited_at else None,
        ),
        "deleted_assistant_message_id": deleted_assistant_id,
    }


@router.delete("/{message_id}")
async def delete_message(
    message_id: str,
    change: Optional[DeletionNote] = None,
    db: AsyncSession = Depends(get_db),
):
    """
    Delete a message and optionally its paired response.

    If deleting a human message, also deletes the subsequent assistant message.
    If deleting an assistant message, only deletes that message.

    Leaves one tombstone for what was deleted together, so the entity is
    told at its next session (issue #433) — never the content.
    """
    # Get the message
    result = await db.execute(
        select(Message).where(Message.id == message_id)
    )
    message = result.scalar_one_or_none()

    if not message:
        raise HTTPException(status_code=404, detail="Message not found")

    # Get the conversation to find the entity_id
    result = await db.execute(
        select(Conversation).where(Conversation.id == message.conversation_id)
    )
    conversation = result.scalar_one_or_none()

    deleted_ids = [message_id]
    deleted_rows = [message]

    # If deleting a human message, also delete the subsequent assistant message
    if message.role == MessageRole.HUMAN:
        result = await db.execute(
            select(Message)
            .where(
                and_(
                    Message.conversation_id == message.conversation_id,
                    Message.created_at > message.created_at,
                    Message.role == MessageRole.ASSISTANT
                )
            )
            .order_by(Message.created_at)
            .limit(1)
        )
        subsequent_msg = result.scalar_one_or_none()
        if subsequent_msg:
            deleted_ids.append(subsequent_msg.id)
            deleted_rows.append(subsequent_msg)
            await db.delete(subsequent_msg)

        # The turn's tool exchanges go with it. They are never vectorized,
        # so they stay out of deleted_ids (which drives the Pinecone cleanup).
        await delete_tool_exchange_messages(
            db,
            message.conversation_id,
            after=message.created_at,
            before=await next_turn_start(message, db),
        )
    elif message.role == MessageRole.ASSISTANT:
        # Deleting a response on its own still takes its tool exchanges: they
        # sit between it and the message it answered.
        preceding = await find_preceding_conversational_message(
            db, message.conversation_id, message
        )
        await delete_tool_exchange_messages(
            db,
            message.conversation_id,
            after=preceding.created_at if preceding else None,
            before=message.created_at,
        )

    if conversation:
        await record_messages_deletion(
            db, conversation, deleted_rows, note=change.reason if change else None
        )
    await db.delete(message)

    # Update conversation timestamp
    if conversation:
        conversation.updated_at = datetime.utcnow()

    await db.commit()

    # Delete from Pinecone
    if memory_service.is_configured() and conversation:
        # Get entity IDs for memory operations (handles multi-entity)
        entity_ids = await get_entity_ids_for_conversation(conversation, db)

        for entity_id in entity_ids:
            for del_id in deleted_ids:
                await memory_service.delete_memory(del_id, entity_id=entity_id)

    # Invalidate the session cache
    session_manager.close_session(message.conversation_id)

    return {
        "deleted_message_ids": deleted_ids,
    }
