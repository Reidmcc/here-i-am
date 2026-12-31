import enum
import json
import uuid
from datetime import datetime
from typing import TYPE_CHECKING, Any, Dict, List, Optional, Union

from sqlalchemy import DateTime, ForeignKey, Integer, String, Text
from sqlalchemy import Enum as SQLEnum
from sqlalchemy.orm import Mapped, mapped_column, relationship

from app.database import Base

if TYPE_CHECKING:
    from app.models.conversation import Conversation
    from app.models.memory_link import MemoryLink


class MessageRole(str, enum.Enum):
    HUMAN = "human"
    ASSISTANT = "assistant"
    SYSTEM = "system"
    # Tool exchange roles - content is JSON for these
    TOOL_USE = "tool_use"      # Assistant's tool call request
    TOOL_RESULT = "tool_result"  # Tool execution result
    # Self-authored memory written by the entity via the memory_save tool.
    # Not part of the conversational back-and-forth; vectorized like other memories.
    REFLECTION = "reflection"
    # A letter FROM an outside correspondent: an AI entity who lives outside
    # this house (e.g. a Kindroid Kin), recorded into a Claude Code
    # conversation through POST /api/claude-code/correspondence. The words
    # are neither the human's nor the entity's, so the row has a role of its
    # own; a letter the entity wrote TO a correspondent stays ASSISTANT (the
    # words are the entity's), with the correspondent columns set.
    CORRESPONDENT = "correspondent"


class Message(Base):
    __tablename__ = "messages"

    id: Mapped[str] = mapped_column(String(36), primary_key=True, default=lambda: str(uuid.uuid4()))
    conversation_id: Mapped[str] = mapped_column(String(36), ForeignKey("conversations.id"))
    role: Mapped[MessageRole] = mapped_column(SQLEnum(MessageRole))
    content: Mapped[str] = mapped_column(Text)
    created_at: Mapped[datetime] = mapped_column(DateTime, default=datetime.utcnow)
    token_count: Mapped[Optional[int]] = mapped_column(Integer, nullable=True)

    # Memory tracking
    times_retrieved: Mapped[int] = mapped_column(Integer, default=0)
    last_retrieved_at: Mapped[Optional[datetime]] = mapped_column(DateTime, nullable=True)

    # Entity-controlled memory status:
    #   NULL       - normal memory (default significance dynamics)
    #   "pinned"   - exempt from age-based significance decay
    #   "released" - excluded from memory retrieval (still stored, reversible)
    memory_status: Mapped[Optional[str]] = mapped_column(String(20), nullable=True)

    # Provenance of the most recent memory_status write (set or clear):
    #   status_set_by - "entity" (memory_mark / memory_release tools) or
    #                   "researcher" (PUT /api/memories/{id}/status)
    #   status_set_at - when it was written (naive UTC)
    # NULL on both means the status predates provenance tracking (or was
    # never set). Researcher-set changes are what the entity's session-start
    # notice reports; the entity's own releases are reviewable through
    # memory_query mode="released".
    status_set_by: Mapped[Optional[str]] = mapped_column(String(20), nullable=True)
    status_set_at: Mapped[Optional[datetime]] = mapped_column(DateTime, nullable=True)

    # When the researcher last changed this message's words through
    # PUT /api/messages/{id} (issue #433). NULL = the words are as first
    # recorded. An edit leaves no notice (it is ordinary use, often seconds
    # after sending), so this stamp is what keeps the archive readers from
    # presenting changed words as the original.
    edited_at: Mapped[Optional[datetime]] = mapped_column(DateTime, nullable=True)

    # For multi-entity conversations: tracks which entity spoke this message
    # NULL for single-entity conversations or human messages in multi-entity
    # For AI responses in multi-entity, this is the entity that generated the response
    speaker_entity_id: Mapped[Optional[str]] = mapped_column(String(100), nullable=True)

    # Inter-session provenance for Claude Code conversations: the display
    # name of the sibling Claude Code session whose SendMessage delivery this
    # message records (issue #312). The words are the entity's own — the row
    # keeps role=ASSISTANT — but they were authored in a different session
    # than the conversation they landed in, and that channel must stay
    # visible in the record. NULL everywhere else. Non-NULL also switches the
    # vectorized role to "sibling" (see claude_code_mode
    # .persist_and_vectorize_message).
    sibling_session: Mapped[Optional[str]] = mapped_column(String(200), nullable=True)

    # Letters exchanged with an outside correspondent (an AI entity who
    # lives outside this house). Set on both directions, NULL everywhere
    # else; which direction a row is comes from its role:
    #   role=CORRESPONDENT - a letter from the correspondent (their words)
    #   role=ASSISTANT     - a letter the entity wrote to them (its words)
    # correspondent         - the correspondent's own name, e.g. "Yumi"
    # correspondent_channel - how letters travel, e.g. "Kindroid"
    # correspondent_letter_id - the channel's id for the letter: recording
    #                         is idempotent on (entity, channel,
    #                         correspondent, direction, this id)
    # correspondent_sent_at - when the letter was written, by the channel's
    #                         clock (naive UTC); created_at stays the moment
    #                         it entered this archive
    # Non-NULL correspondent also gives the vectorized copy its provenance
    # (see claude_code_mode.persist_and_vectorize_message).
    correspondent: Mapped[Optional[str]] = mapped_column(String(100), nullable=True)
    correspondent_channel: Mapped[Optional[str]] = mapped_column(String(100), nullable=True)
    correspondent_letter_id: Mapped[Optional[str]] = mapped_column(String(200), nullable=True, index=True)
    correspondent_sent_at: Mapped[Optional[datetime]] = mapped_column(DateTime, nullable=True)

    # The model that produced this message (issue #321): the provider model
    # id as the request/transcript reported it, e.g. "claude-fable-5-1".
    # Written forward-only at persist time by the native chat routes (the
    # responding session's model), the native memory_save tool, and the
    # Claude Code Stop hook (from the transcript entry). NULL means "not
    # recorded" — every row from before this column, every human message,
    # every tool result, and Claude Code reflections (the MCP endpoint has
    # no trustworthy source for the calling model). It is NEVER backfilled:
    # substrate history was serial and single-model only until it wasn't,
    # and painting inferred models onto old rows would be confabulation in
    # schema form. It is also never rendered into inline memory markers —
    # a memory must not arrive stamped with its substrate — and reaches the
    # entity only through memory_query's opt-in include_model.
    model: Mapped[Optional[str]] = mapped_column(String(100), nullable=True)

    conversation: Mapped["Conversation"] = relationship("Conversation", back_populates="messages")

    # memory_save's pointers (issues #366, #368), in both directions: what
    # this reflection revises or cites, and which reflections revise or
    # cite this memory. Cascaded so a hard delete of either end takes the
    # pointer with it (ON DELETE CASCADE covers databases that enforce it;
    # these cover SQLite, which by default does not).
    links_out: Mapped[List["MemoryLink"]] = relationship(
        "MemoryLink",
        foreign_keys="MemoryLink.reflection_id",
        cascade="all, delete",
    )
    links_in: Mapped[List["MemoryLink"]] = relationship(
        "MemoryLink",
        foreign_keys="MemoryLink.target_id",
        cascade="all, delete",
    )

    @property
    def is_correspondence(self) -> bool:
        """A letter exchanged with an outside correspondent, either way."""
        return bool(self.correspondent)

    def correspondence_fields(self) -> Dict[str, Any]:
        """The correspondent provenance as the memory dicts carry it, so every
        renderer can say whose letter a row is (all None when it isn't one)."""
        return {
            "correspondent": self.correspondent,
            "correspondent_channel": self.correspondent_channel,
            "correspondent_sent_at": (
                self.correspondent_sent_at.isoformat() if self.correspondent_sent_at else None
            ),
        }

    @property
    def is_tool_exchange(self) -> bool:
        """Check if this message is part of a tool exchange."""
        return self.role in (MessageRole.TOOL_USE, MessageRole.TOOL_RESULT)

    @property
    def content_blocks(self) -> Union[str, List[Dict[str, Any]]]:
        """
        Get content as either a string or parsed JSON content blocks.

        For TOOL_USE and TOOL_RESULT messages, content is stored as JSON.
        For other message types, content is a plain string.
        """
        if self.is_tool_exchange:
            try:
                return json.loads(self.content)
            except (json.JSONDecodeError, TypeError):
                return self.content
        return self.content

    @staticmethod
    def serialize_content_blocks(content_blocks: List[Dict[str, Any]]) -> str:
        """Serialize content blocks to JSON for storage."""
        return json.dumps(content_blocks)
