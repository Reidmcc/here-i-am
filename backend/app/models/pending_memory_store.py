from datetime import datetime

from sqlalchemy import JSON, DateTime, Integer, String, Text
from sqlalchemy.orm import Mapped, mapped_column

from app.database import Base


class PendingMemoryStore(Base):
    """
    A message that is in the archive but never reached the memory index
    (issue #437).

    `store_memory` writes one of these when its upsert fails and it was
    handed the caller's session; `memory_service.retry_pending_stores`
    upserts the kept record again and deletes the row once Pinecone takes
    it. Without it a failed store is silent and permanent: the message is
    readable by `memory_read` / `memory_find` but recall by meaning never
    brings it back, and nothing would ever say so.

    `record` is the exact Pinecone record the failed call sent, so a retry
    reproduces the vectorization rules the caller applied (role, label
    roles in multi-entity rooms, attachment stripping) without re-deriving
    them. `content_hash` is a hash of the Message row's content at the
    time: a row whose content has changed since (an edit, which stores its
    own record) is dropped rather than overwritten with the old text.

    No foreign key, on purpose: the retry checks that the message still
    exists and drops the row otherwise, so deleting a message or a
    conversation never has to know about this table.
    """

    __tablename__ = "pending_memory_stores"

    message_id: Mapped[str] = mapped_column(String(36), primary_key=True)
    # The Pinecone index name (the entity), part of the key: a multi-entity
    # message is stored once per participant and can miss any of them
    entity_id: Mapped[str] = mapped_column(String(100), primary_key=True)
    record: Mapped[dict] = mapped_column(JSON, nullable=False)
    content_hash: Mapped[str] = mapped_column(String(64), nullable=False)
    first_failed_at: Mapped[datetime] = mapped_column(DateTime, default=datetime.utcnow)
    last_attempt_at: Mapped[datetime] = mapped_column(DateTime, default=datetime.utcnow)
    attempts: Mapped[int] = mapped_column(Integer, default=1)
    last_error: Mapped[str] = mapped_column(Text, default="")
