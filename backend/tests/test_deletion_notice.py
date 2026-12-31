"""
Tests for the deletion notice (issue #433).

Deleting a conversation took its archive stamp with it, so the entity's
next session was told "Checked: … none". Now each of the researcher's
permanent deletions — a whole conversation, a memory, a message with its
response — leaves a tombstone (MemoryDeletion) in the same commit, one per
entity whose experience held the words, and the next session is told in a
[MEMORY DELETION NOTICE] through the same anchor and delivery as the status
and archive notices: span, size, whose, source, when, the note. Never the
title, never the content.

Automatic sweeps and merges write none. An edit leaves no notice but
stamps edited_at, which the archive readers show; a Claude Code record
can't be edited at all.
"""
import uuid
from datetime import datetime, timedelta
from unittest.mock import AsyncMock

import pytest
from httpx import ASGITransport, AsyncClient
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker, create_async_engine
from sqlalchemy.pool import StaticPool

from app.config import settings
from app.database import Base, get_db
from app.main import app
from app.models import (
    Conversation,
    ConversationEntity,
    ConversationSource,
    MemoryDeletion,
    Message,
    MessageRole,
)
from app.services import memory_tools
from app.services.local_time import configured_zone, local_date
from app.services.memory_context import format_deletion_notice
from app.services.memory_service import STATUS_SET_BY_RESEARCHER, memory_service
from app.services.session_manager import ConversationSession, SessionManager

TEST_DATABASE_URL = "sqlite+aiosqlite:///:memory:"
ENTITY = "test-entity"
OTHER_ENTITY = "other-entity"
THIRD_ENTITY = "third-entity"
TEST_ENTITY_INDEXES = (
    '[{"index_name": "test-entity", "label": "Test Entity", '
    '"description": "Test entity", "llm_provider": "anthropic"}, '
    '{"index_name": "other-entity", "label": "Other Entity", '
    '"description": "Other entity", "llm_provider": "anthropic"}, '
    '{"index_name": "third-entity", "label": "Third Entity", '
    '"description": "Third entity", "llm_provider": "anthropic"}]'
)

SECRET_TITLE = "The conversation about the thing"
SECRET_CONTENT = "Something only the conversation itself should say"


def ago(**delta) -> datetime:
    return datetime.utcnow() - timedelta(**delta)


@pytest.fixture
async def test_engine():
    engine = create_async_engine(
        TEST_DATABASE_URL,
        echo=False,
        poolclass=StaticPool,
        connect_args={"check_same_thread": False},
    )
    async with engine.begin() as conn:
        await conn.run_sync(Base.metadata.create_all)
    yield engine
    async with engine.begin() as conn:
        await conn.run_sync(Base.metadata.drop_all)
    await engine.dispose()


@pytest.fixture
def session_factory(test_engine):
    return async_sessionmaker(test_engine, class_=AsyncSession, expire_on_commit=False)


@pytest.fixture
async def db(session_factory):
    async with session_factory() as session:
        yield session


@pytest.fixture
def vector_deletes(monkeypatch):
    """memory_service.delete_memory, recorded: (message id, index) pairs."""
    deletes = AsyncMock(return_value=True)
    monkeypatch.setattr(memory_service, "delete_memory", deletes)
    monkeypatch.setattr(memory_service, "store_memory", AsyncMock(return_value=True))
    return deletes


@pytest.fixture
def entities_configured(monkeypatch, vector_deletes):
    monkeypatch.setattr(settings, "pinecone_indexes", TEST_ENTITY_INDEXES)
    monkeypatch.setattr(settings, "claude_code_mode_enabled", True)
    monkeypatch.setattr(memory_service, "is_configured", lambda entity_id=None: True)
    from app.services import llm_service

    monkeypatch.setattr(llm_service, "count_tokens", lambda text, model=None: len(text) // 4)


@pytest.fixture
async def async_client(session_factory, entities_configured):
    async def override_get_db():
        async with session_factory() as session:
            yield session

    app.dependency_overrides[get_db] = override_get_db
    transport = ASGITransport(app=app)
    async with AsyncClient(transport=transport, base_url="http://test") as client:
        yield client
    app.dependency_overrides.clear()


async def make_conversation(
    db: AsyncSession,
    entity_id: str = ENTITY,
    created_at: datetime = None,
    participants=None,
    **kwargs,
) -> Conversation:
    conversation = Conversation(
        id=str(uuid.uuid4()),
        title=SECRET_TITLE,
        entity_id=entity_id,
        created_at=created_at or datetime.utcnow(),
        **kwargs,
    )
    db.add(conversation)
    for order, participant in enumerate(participants or []):
        db.add(ConversationEntity(
            conversation_id=conversation.id, entity_id=participant, display_order=order
        ))
    await db.commit()
    return conversation


async def make_message(
    db: AsyncSession,
    conversation: Conversation,
    role: MessageRole = MessageRole.ASSISTANT,
    created_at: datetime = None,
    content: str = SECRET_CONTENT,
    speaker_entity_id=None,
) -> Message:
    message = Message(
        id=str(uuid.uuid4()),
        conversation_id=conversation.id,
        role=role,
        content=content,
        created_at=created_at or datetime.utcnow(),
        speaker_entity_id=speaker_entity_id,
    )
    db.add(message)
    await db.commit()
    return message


async def seed_deletable(db: AsyncSession, **kwargs) -> Conversation:
    """A past Claude Code conversation the entity spoke in (two days of
    talk, three memories and a tool row), so it is also the anchor."""
    conversation = await make_conversation(
        db, created_at=ago(days=5), source=ConversationSource.CLAUDE_CODE.value,
        external_session_id=str(uuid.uuid4()), **kwargs,
    )
    await make_message(db, conversation, role=MessageRole.HUMAN, created_at=ago(days=5))
    await make_message(db, conversation, created_at=ago(days=5, minutes=-1))
    await make_message(db, conversation, created_at=ago(days=3))
    await make_message(db, conversation, role=MessageRole.TOOL_USE, created_at=ago(days=3))
    return conversation


async def a_session_spoke(db: AsyncSession, entity_id: str = ENTITY) -> Conversation:
    """Some other session of the entity took a first turn now, so it was
    told whatever had changed until now."""
    conversation = await make_conversation(db, entity_id=entity_id)
    await make_message(db, conversation, role=MessageRole.HUMAN)
    await make_message(db, conversation)
    return conversation


async def archive_and_delete(client, db, conversation_id: str, reason=None):
    assert (await client.post(f"/api/conversations/{conversation_id}/archive")).status_code == 200
    kwargs = {"json": {"reason": reason}} if reason is not None else {}
    response = await client.request("DELETE", f"/api/conversations/{conversation_id}", **kwargs)
    db.expunge_all()
    assert response.status_code == 200, response.text
    return response


async def records(db: AsyncSession):
    db.expunge_all()
    return (await db.execute(select(MemoryDeletion))).scalars().all()


async def session_start_context(client) -> str:
    response = await client.post(
        "/api/claude-code/session-start", json={"session_id": str(uuid.uuid4())}
    )
    assert response.status_code == 200
    return response.json()["context"]


def deletion_notice_of(context: str) -> str:
    start = context.index("[MEMORY DELETION NOTICE]")
    end = context.find("\n\n", start)
    return context[start:] if end == -1 else context[start:end]


# ============================================================
# The deleting routes write a tombstone
# ============================================================

class TestRoutesRecord:
    async def test_conversation_delete_leaves_one_record(self, async_client, db):
        conversation = await seed_deletable(db)
        await archive_and_delete(
            async_client, db, conversation.id, reason="  Removed at their request.  "
        )
        [record] = await records(db)
        assert record.entity_id == ENTITY
        assert record.kind == "conversation"
        assert record.conversation_id == conversation.id
        assert record.source == "claude_code"
        assert record.message_count == 3  # the tool row is not a memory
        assert record.role_counts == {"human": 1, "yours": 2}
        assert record.first_message_at < record.last_message_at
        assert record.note == "Removed at their request."
        assert await db.get(Conversation, conversation.id) is None

    async def test_the_record_carries_no_title_and_no_content(self, async_client, db):
        conversation = await seed_deletable(db)
        await archive_and_delete(async_client, db, conversation.id)
        [record] = await records(db)
        values = [str(getattr(record, column.name)) for column in MemoryDeletion.__table__.columns]
        assert not any(SECRET_TITLE in value or SECRET_CONTENT in value for value in values)

    async def test_every_participant_gets_a_record_and_every_copy_is_removed(
        self, async_client, db, vector_deletes
    ):
        room = await make_conversation(
            db, entity_id="multi-entity", participants=[ENTITY, OTHER_ENTITY]
        )
        human = await make_message(db, room, role=MessageRole.HUMAN, created_at=ago(days=2))
        mine = await make_message(
            db, room, created_at=ago(days=2, minutes=-1), speaker_entity_id=ENTITY
        )
        await archive_and_delete(async_client, db, room.id)

        by_entity = {r.entity_id: r for r in await records(db)}
        assert set(by_entity) == {ENTITY, OTHER_ENTITY}
        # Whose words, as each would name them
        assert by_entity[ENTITY].role_counts == {"human": 1, "yours": 1}
        assert by_entity[OTHER_ENTITY].role_counts == {"human": 1, "other_entity": 1}
        # The vector copies live in each participant's index, not in one
        # called "multi-entity" (the bug the issue found alongside)
        deleted = {
            (call.args[0], call.kwargs.get("entity_id")) for call in vector_deletes.await_args_list
        }
        assert deleted == {
            (human.id, ENTITY), (human.id, OTHER_ENTITY),
            (mine.id, ENTITY), (mine.id, OTHER_ENTITY),
        }

    async def test_a_legacy_conversation_message_delete_removes_its_vectors(
        self, async_client, db, vector_deletes
    ):
        """A conversation with no entity_id belongs to the default entity,
        whose index holds its vectors: the message route used an older
        helper that answered "no index" and left them there."""
        legacy = await make_conversation(db, entity_id=None)
        human = await make_message(db, legacy, role=MessageRole.HUMAN, created_at=ago(hours=2))
        reply = await make_message(db, legacy, created_at=ago(hours=2, minutes=-1))
        response = await async_client.delete(f"/api/messages/{human.id}")
        assert response.status_code == 200
        deleted = {(call.args[0], call.kwargs.get("entity_id")) for call in vector_deletes.await_args_list}
        assert deleted == {(human.id, ENTITY), (reply.id, ENTITY)}
        [record] = await records(db)
        assert record.entity_id == ENTITY

    async def test_memories_deleted_counts_messages_not_copies(self, async_client, db):
        room = await make_conversation(
            db, entity_id="multi-entity", participants=[ENTITY, OTHER_ENTITY]
        )
        await make_message(db, room, role=MessageRole.HUMAN, created_at=ago(days=2))
        await make_message(db, room, created_at=ago(days=2, minutes=-1), speaker_entity_id=ENTITY)
        response = await archive_and_delete(async_client, db, room.id)
        assert response.json()["messages_deleted"] == 2
        assert response.json()["memories_deleted"] == 2

    async def test_a_copy_left_in_the_index_is_logged(
        self, async_client, db, vector_deletes, caplog
    ):
        vector_deletes.return_value = False
        conversation = await seed_deletable(db)
        with caplog.at_level("WARNING"):
            response = await archive_and_delete(async_client, db, conversation.id)
        assert response.json()["memories_deleted"] == 0
        warnings = [r.getMessage() for r in caplog.records if r.levelname == "WARNING"]
        assert any(
            "4 vector copies not removed from the index" in w and ENTITY in w for w in warnings
        )

    async def test_single_memory_delete_leaves_a_record(self, async_client, db):
        conversation = await seed_deletable(db)
        reflection = await make_message(
            db, conversation, role=MessageRole.REFLECTION, created_at=ago(days=4)
        )
        response = await async_client.request(
            "DELETE", f"/api/memories/{reflection.id}", json={"reason": "duplicate"}
        )
        assert response.status_code == 200
        [record] = await records(db)
        assert record.kind == "messages"
        assert record.message_count == 1
        assert record.role_counts == {"reflection": 1}
        assert record.note == "duplicate"

    async def test_message_delete_records_the_message_and_its_response_together(
        self, async_client, db
    ):
        conversation = await make_conversation(db)
        human = await make_message(db, conversation, role=MessageRole.HUMAN, created_at=ago(hours=2))
        await make_message(db, conversation, created_at=ago(hours=2, minutes=-1))
        response = await async_client.delete(f"/api/messages/{human.id}")
        assert response.status_code == 200
        assert len(response.json()["deleted_message_ids"]) == 2
        [record] = await records(db)
        assert record.kind == "messages"
        assert record.role_counts == {"human": 1, "yours": 1}
        assert record.note is None

    async def test_a_failed_delete_leaves_no_record(self, async_client, db):
        conversation = await seed_deletable(db)  # not archived: refused
        response = await async_client.delete(f"/api/conversations/{conversation.id}")
        assert response.status_code == 400
        assert await records(db) == []


class TestNoRecordForSweepsAndMerges:
    async def test_the_empty_row_sweep_writes_no_record(self, async_client, db):
        empty = await make_conversation(db, created_at=ago(days=2))
        response = await async_client.get("/api/conversations/")
        assert response.status_code == 200
        db.expunge_all()
        assert await db.get(Conversation, empty.id) is None
        assert await records(db) == []

    async def test_a_fork_merge_writes_no_record(self, db, entities_configured, monkeypatch):
        from app.services import claude_code_mode

        monkeypatch.setattr(memory_service, "repoint_memories", AsyncMock(return_value=0))
        parent = await seed_deletable(db)
        orphan = await make_conversation(
            db, source=ConversationSource.CLAUDE_CODE.value,
            external_session_id=str(uuid.uuid4()),
        )
        await make_message(db, orphan, role=MessageRole.HUMAN)
        entity = settings.get_entity_by_index(ENTITY)
        await claude_code_mode._merge_into_parent(db, orphan, parent, entity)
        await db.commit()
        assert await db.get(Conversation, orphan.id) is None
        assert await records(db) == []

    async def test_an_edit_writes_no_record_but_stamps_the_message(self, async_client, db):
        conversation = await make_conversation(db)
        human = await make_message(db, conversation, role=MessageRole.HUMAN, created_at=ago(minutes=5))
        await make_message(db, conversation, created_at=ago(minutes=4))
        response = await async_client.put(
            f"/api/messages/{human.id}", json={"content": "said better"}
        )
        assert response.status_code == 200
        assert response.json()["message"]["edited_at"]
        assert await records(db) == []
        row = await db.get(Message, human.id)
        assert row.content == "said better"
        assert row.edited_at is not None
        # Mirrored into the index, so a restore keeps the stamp
        [store] = memory_service.store_memory.await_args_list
        assert store.kwargs["edited_at"] == row.edited_at


class TestClaudeCodeRecordsAreNotEdited:
    async def test_editing_a_claude_code_record_is_refused(self, async_client, db):
        conversation = await seed_deletable(db)
        human = (await db.execute(
            select(Message).where(
                Message.conversation_id == conversation.id, Message.role == MessageRole.HUMAN
            )
        )).scalar_one()
        response = await async_client.put(
            f"/api/messages/{human.id}", json={"content": "rewritten"}
        )
        assert response.status_code == 400
        assert "record" in response.json()["detail"]
        db.expunge_all()
        row = await db.get(Message, human.id)
        assert row.content == SECRET_CONTENT
        assert row.edited_at is None


# ============================================================
# The notice
# ============================================================

class TestNotice:
    async def test_archive_then_delete_is_one_line_the_deletion(self, async_client, db):
        conversation = await seed_deletable(db)
        await archive_and_delete(async_client, db, conversation.id, reason="at their request")
        context = await session_start_context(async_client)

        assert (
            "[MEMORY ARCHIVE NOTICE] Checked: since your last session, the researcher "
            "withdrew or restored none of your conversations."
        ) in context
        notice = deletion_notice_of(context)
        lines = notice.split("\n")
        assert lines[0] == (
            "[MEMORY DELETION NOTICE] Since your last session the researcher "
            "permanently deleted 1 whole conversation from your archive:"
        )
        assert len([line for line in lines if line.startswith("- ")]) == 1
        assert lines[1].startswith(
            f"- A conversation from {local_date(ago(days=5))} to {local_date(ago(days=3))} "
            "(3 messages, via Claude Code) was permanently deleted by the researcher on "
        )
        assert lines[1].endswith('Their note: "at their request"')
        # It claims only what the archive did: a copy may survive outside it
        # (a vector the delete couldn't remove, an export, a quoting reflection)
        assert lines[-1] == (
            "Deleted words are gone from the archive and from every memory "
            "surface. This notice says there is a gap, and nothing of what was "
            "in it, on purpose."
        )
        assert "restored" not in notice and "only sign" not in notice
        assert SECRET_TITLE not in notice and SECRET_CONTENT not in notice

    async def test_archive_then_delete_natively_is_one_line_too(self, async_client, db):
        conversation = await seed_deletable(db)
        await archive_and_delete(async_client, db, conversation.id)
        current = await make_conversation(db)
        session = ConversationSession(
            conversation_id=current.id, model="claude-sonnet-4-5-20250929",
            temperature=0.7, max_tokens=1000, system_prompt="", entity_id=ENTITY,
        )
        await SessionManager()._inject_status_change_notice(session, db)
        [notice] = session.conversation_context
        content = notice["content"]
        assert "[MEMORY ARCHIVE NOTICE] Checked:" in content
        assert content.index("[MEMORY ARCHIVE NOTICE]") < content.index("[MEMORY DELETION NOTICE]")
        deletion = deletion_notice_of(content)
        assert len([line for line in deletion.split("\n") if line.startswith("- ")]) == 1
        assert "was permanently deleted by the researcher" in deletion

    async def test_archive_session_delete_tells_the_deletion_once(self, async_client, db):
        conversation = await seed_deletable(db)
        assert (await async_client.post(
            f"/api/conversations/{conversation.id}/archive"
        )).status_code == 200
        db.expunge_all()
        assert "was withdrawn from your memory" in await session_start_context(async_client)
        await a_session_spoke(db)

        response = await async_client.delete(f"/api/conversations/{conversation.id}")
        assert response.status_code == 200
        db.expunge_all()
        context = await session_start_context(async_client)
        assert "was permanently deleted by the researcher" in context
        assert "[MEMORY ARCHIVE NOTICE] Checked:" in context

        await a_session_spoke(db)
        assert (
            "[MEMORY DELETION NOTICE] Checked: since your last session, the researcher "
            "permanently deleted none of your conversations or messages."
        ) in await session_start_context(async_client)

    async def test_every_participant_is_told_and_no_one_else(self, async_client, db):
        room = await make_conversation(
            db, entity_id="multi-entity", participants=[ENTITY, OTHER_ENTITY]
        )
        await make_message(db, room, role=MessageRole.HUMAN, created_at=ago(days=2))
        await archive_and_delete(async_client, db, room.id)

        for entity_id, told in ((ENTITY, True), (OTHER_ENTITY, True), (THIRD_ENTITY, False)):
            notices = await memory_service.build_researcher_change_notices(
                db, entity_id, report_nothing=True
            )
            deletion = notices[-1]
            assert deletion.startswith("[MEMORY DELETION NOTICE]")
            assert ("was permanently deleted" in deletion) is told, entity_id

    async def test_message_deletions_are_listed_with_whose_words(self, async_client, db):
        conversation = await seed_deletable(db)
        reflection = await make_message(
            db, conversation, role=MessageRole.REFLECTION, created_at=ago(days=4)
        )
        await async_client.delete(f"/api/memories/{reflection.id}")
        notice = deletion_notice_of(await session_start_context(async_client))
        assert "permanently deleted 1 message from your archive:" in notice
        assert (
            f"- 1 message from {local_date(ago(days=4))} (1 reflection you saved, "
            "via Claude Code) was permanently deleted by the researcher on "
        ) in notice

    async def test_a_later_whole_deletion_absorbs_the_message_deletions(self, async_client, db):
        conversation = await seed_deletable(db)
        reflection = await make_message(
            db, conversation, role=MessageRole.REFLECTION, created_at=ago(days=4)
        )
        # The earliest message goes first, so the span must widen back to it
        earliest = await make_message(
            db, conversation, role=MessageRole.HUMAN, created_at=ago(days=7)
        )
        await async_client.request(
            "DELETE", f"/api/memories/{reflection.id}", json={"reason": "a duplicate"}
        )
        await async_client.delete(f"/api/memories/{earliest.id}")
        await archive_and_delete(async_client, db, conversation.id, reason="all of it")
        notice = deletion_notice_of(await session_start_context(async_client))
        assert "permanently deleted 1 whole conversation from your archive:" in notice
        [line] = [line for line in notice.split("\n") if line.startswith("- ")]
        # 3 still there at the end, plus the 2 deleted before it
        assert line.startswith(
            f"- A conversation from {local_date(ago(days=7))} to {local_date(ago(days=3))} "
            "(5 messages, via Claude Code) was permanently deleted"
        )
        assert line.endswith('Their note: "a duplicate / all of it"')

    async def test_absorbing_folds_whose_words_too(self, async_client, db):
        conversation = await seed_deletable(db)
        reflection = await make_message(
            db, conversation, role=MessageRole.REFLECTION, created_at=ago(days=4)
        )
        await async_client.delete(f"/api/memories/{reflection.id}")
        await archive_and_delete(async_client, db, conversation.id)
        [deletion] = await memory_service.get_researcher_deletions(db, ENTITY)
        assert deletion["message_count"] == 4
        assert deletion["role_counts"] == {"human": 1, "yours": 2, "reflection": 1}

    async def test_deleting_the_anchor_moves_the_window_back(self, async_client, db):
        """The anchor is computed from conversations that still exist. Deleting
        the one that set it moves the window back, so an older change is told
        again — the safe direction — and the deletion itself is told."""
        older = await a_session_spoke(db)
        await memory_service.set_memory_status(
            (await make_message(db, older, content="overridden")).id,
            "pinned", db, set_by=STATUS_SET_BY_RESEARCHER,
        )
        anchor_room = await a_session_spoke(db)
        before = await memory_service.get_last_session_anchor(db, ENTITY)
        assert "changed the status of none" in await session_start_context(async_client)

        await archive_and_delete(async_client, db, anchor_room.id)
        assert await memory_service.get_last_session_anchor(db, ENTITY) < before
        context = await session_start_context(async_client)
        assert "the researcher changed the status of 1 of your memory" in context
        assert "was permanently deleted by the researcher" in context

    async def test_post_compaction_block_carries_it(self, async_client, db):
        porch = await make_conversation(
            db, created_at=ago(days=10), source=ConversationSource.CLAUDE_CODE.value,
            external_session_id="porch-session",
        )
        await make_message(db, porch, role=MessageRole.HUMAN, created_at=ago(days=10))
        await make_message(db, porch, created_at=ago(days=10, minutes=-1))
        conversation = await seed_deletable(db)
        await archive_and_delete(async_client, db, conversation.id)
        await a_session_spoke(db)  # the house anchor moves past it

        response = await async_client.post(
            "/api/claude-code/session-start",
            json={"session_id": "porch-session", "source": "compact"},
        )
        context = response.json()["context"]
        assert "[MEMORY DELETION NOTICE] Since this session was last told" in context
        assert "was permanently deleted by the researcher" in context


class TestFailures:
    async def test_a_failed_check_is_reported_in_place_and_hides_nothing(
        self, async_client, db, monkeypatch
    ):
        monkeypatch.setattr(
            memory_service, "build_deletion_notice",
            AsyncMock(side_effect=RuntimeError("db went away")),
        )
        context = await session_start_context(async_client)
        assert (
            "[MEMORY DELETION NOTICE] Could not check whether the researcher "
            "permanently deleted any of your conversations or messages"
        ) in context
        assert "db went away" in context
        assert "[MEMORY STATUS NOTICE] Checked:" in context
        assert "[MEMORY ARCHIVE NOTICE] Checked:" in context

    async def test_a_failed_anchor_is_said_by_all_three(self, db, entities_configured, monkeypatch):
        monkeypatch.setattr(
            memory_service, "get_last_session_anchor",
            AsyncMock(side_effect=RuntimeError("no boundary")),
        )
        notices = await memory_service.build_researcher_change_notices(db, ENTITY)
        assert [n.split("]")[0] + "]" for n in notices] == [
            "[MEMORY STATUS NOTICE]", "[MEMORY ARCHIVE NOTICE]", "[MEMORY DELETION NOTICE]",
        ]
        assert all("Could not check" in n and "no boundary" in n for n in notices)


class TestFormatting:
    def _deletion(self, **kwargs):
        record = {
            "kind": "conversation", "source": "native",
            "first_message_at": datetime(2026, 8, 3, 15), "last_message_at": datetime(2026, 8, 5, 15),
            "message_count": 42, "role_counts": {"human": 21, "yours": 21},
            "deleted_at": datetime(2026, 9, 24, 15), "note": None,
        }
        record.update(kwargs)
        return record

    def test_the_issue_example(self):
        notice = format_deletion_notice([self._deletion(source="claude_code")])
        assert (
            "- A conversation from 2026-08-03 to 2026-08-05 (42 messages, via Claude Code) "
            "was permanently deleted by the researcher on 2026-09-24 15:00 UTC."
        ) in notice

    def test_whose_words(self):
        line = format_deletion_notice([self._deletion(
            kind="messages", message_count=3,
            first_message_at=datetime(2026, 8, 3, 15), last_message_at=datetime(2026, 8, 3, 16),
            role_counts={"human": 1, "yours": 1, "other_entity": 1},
        )]).split("\n")[1]
        assert line.startswith(
            "- 3 messages from 2026-08-03 (1 of the human's, 1 of yours and 1 of another "
            "entity's, via Here I Am) were permanently deleted"
        )

    def test_counts_in_the_header(self):
        header = format_deletion_notice([
            self._deletion(),
            self._deletion(kind="messages", message_count=2),
        ]).split("\n")[0]
        assert header.endswith(
            "permanently deleted 1 whole conversation and 2 messages from your archive:"
        )

    def test_a_long_list_is_bounded_and_the_rest_counted(self):
        noted = self._deletion(note="n" * 500, message_count=4)
        lines = format_deletion_notice([noted] * 10, max_chars=3000).split("\n")
        listed = [line for line in lines if line.startswith("- A conversation")]
        assert 1 <= len(listed) < 10
        rest = 10 - len(listed)
        assert (
            f"- And {rest} more deletion{'' if rest == 1 else 's'}: {rest} whole "
            f"conversation{'' if rest == 1 else 's'}, {4 * rest} messages in all; "
            f"{rest} of them with a note from the researcher, not shown here."
        ) in lines


class TestReadersShowAnEdit:
    def test_an_edited_row_says_so(self):
        item = {
            "id": "abcdef1234", "conversation_id": "c" * 36, "conversation_title": None,
            "role": "human", "content": "said better",
            "created_at": "2026-08-03T15:00:00", "edited_at": "2026-08-03T15:02:00",
            "source": "native",
        }
        lines = memory_tools._format_archive_item(
            item, ENTITY, {}, configured_zone(), include_model=False, now=datetime(2026, 9, 1),
        )
        assert "edited by the researcher 2026-08-03 15:02:00 UTC" in lines[0]
