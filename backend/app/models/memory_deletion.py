import uuid
from datetime import datetime
from typing import Optional

from sqlalchemy import JSON, DateTime, Integer, String, Text
from sqlalchemy.orm import Mapped, mapped_column

from app.database import Base

# What a deletion record is of
DELETION_KIND_CONVERSATION = "conversation"
DELETION_KIND_MESSAGES = "messages"


class MemoryDeletion(Base):
    """
    A tombstone for words the researcher permanently deleted (issue #433):
    a whole conversation (DELETE /api/conversations/{id}) or messages
    (DELETE /api/memories/{id}, DELETE /api/messages/{id}).

    From inside, deleted words look exactly like words that were never
    said, and the archive stamp a withdrawal left goes with the row. So
    each deleting route writes these in the same commit as the delete, one
    row per entity whose experience held the words (every participant of a
    multi-entity conversation), and the entity's next session is told in a
    [MEMORY DELETION NOTICE] (memory_service.build_deletion_notice), through
    the same anchor and delivery as the status and archive notices.

    Deliberately never the title and never any content: the span of dates,
    how many messages and whose, the conversation's source, when, and the
    researcher's optional note. `conversation_id` is the id the words lived
    under — never shown to the entity, but it lets a later deletion of the
    whole conversation absorb the earlier message-level ones in one notice.

    Only the researcher's deletions write one. Automatic sweeps (the
    conversation list's empty-row cleanup, the fork-adoption merge, the
    import paths that replace a conversation, memory_save rolling back a
    failed save) remove nothing the entity said, or move it first, and an
    edit or a regenerate is ordinary use — none of them goes through here.

    No foreign key, on purpose: what it describes no longer exists.
    """

    __tablename__ = "memory_deletions"

    id: Mapped[str] = mapped_column(String(36), primary_key=True, default=lambda: str(uuid.uuid4()))
    # The entity told (its Pinecone index name)
    entity_id: Mapped[str] = mapped_column(String(100), nullable=False, index=True)
    kind: Mapped[str] = mapped_column(String(20), nullable=False)
    conversation_id: Mapped[str] = mapped_column(String(36), nullable=False)
    # Conversation.source at the time ("native" or "claude_code")
    source: Mapped[str] = mapped_column(String(20), nullable=False, default="native")
    conversation_created_at: Mapped[Optional[datetime]] = mapped_column(DateTime, nullable=True)
    # Span and size of the memory rows deleted (MEMORY_ROLES; tool exchange
    # rows are never memories and aren't counted)
    first_message_at: Mapped[Optional[datetime]] = mapped_column(DateTime, nullable=True)
    last_message_at: Mapped[Optional[datetime]] = mapped_column(DateTime, nullable=True)
    message_count: Mapped[int] = mapped_column(Integer, nullable=False, default=0)
    # Whose words, as this entity would name them: {"human": n, "yours": n,
    # "reflection": n, "other_entity": n, "correspondent": n}, zeros left out
    role_counts: Mapped[dict] = mapped_column(JSON, nullable=False, default=dict)
    deleted_at: Mapped[datetime] = mapped_column(DateTime, nullable=False, default=datetime.utcnow, index=True)
    note: Mapped[Optional[str]] = mapped_column(Text, nullable=True)
