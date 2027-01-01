"""
Tests for Claude Code mode (routes/claude_code.py + services/claude_code_mode.py).

Memory (Pinecone) is unconfigured in the test environment, so vectorization
and semantic retrieval no-op — these tests cover the conversation/message
recording, identity/reflection context, idempotency, entity resolution, the
feature gate, and the native-chat guard.
"""
import asyncio
import hashlib
import uuid
from datetime import datetime, timedelta
from unittest.mock import AsyncMock, patch

import pytest
from httpx import ASGITransport, AsyncClient
from sqlalchemy import func, select, text
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker, create_async_engine
from sqlalchemy.pool import StaticPool

from app.config import settings
from app.database import Base, get_db
from app.main import app
from app.models import (
    Conversation,
    ConversationIdAlias,
    ConversationMemoryLink,
    ConversationSessionAlias,
    ConversationSource,
    EntitySetting,
    Message,
    MessageRole,
)
from app.services import claude_code_mode as cc
from app.services import memory_tools
from app.services.memory_service import memory_service

TEST_DATABASE_URL = "sqlite+aiosqlite:///:memory:"

TEST_ENTITY_INDEXES = (
    '[{"index_name": "test-entity", "label": "Test Entity", '
    '"description": "Test entity", "llm_provider": "anthropic"}]'
)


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
async def db_session(test_engine) -> AsyncSession:
    async_session = async_sessionmaker(
        test_engine, class_=AsyncSession, expire_on_commit=False
    )
    async with async_session() as session:
        yield session
        await session.rollback()


@pytest.fixture
def cc_mode_enabled(monkeypatch):
    """Enable Claude Code mode and configure a test entity."""
    monkeypatch.setattr(settings, "claude_code_mode_enabled", True)
    monkeypatch.setattr(settings, "pinecone_indexes", TEST_ENTITY_INDEXES)
    # tiktoken fetches its encoding over the network on first use; token
    # counts are incidental to these tests, so stub the counter
    from app.services import llm_service

    monkeypatch.setattr(llm_service, "count_tokens", lambda text, model=None: len(text) // 4)


@pytest.fixture
async def async_client(test_engine, cc_mode_enabled):
    async_session = async_sessionmaker(
        test_engine, class_=AsyncSession, expire_on_commit=False
    )

    async def override_get_db():
        async with async_session() as session:
            yield session

    app.dependency_overrides[get_db] = override_get_db
    transport = ASGITransport(app=app)
    async with AsyncClient(transport=transport, base_url="http://test") as client:
        yield client
    app.dependency_overrides.clear()


class TestFeatureGate:
    async def test_endpoints_404_when_disabled(self, test_engine, monkeypatch):
        monkeypatch.setattr(settings, "claude_code_mode_enabled", False)
        async_session = async_sessionmaker(
            test_engine, class_=AsyncSession, expire_on_commit=False
        )

        async def override_get_db():
            async with async_session() as session:
                yield session

        app.dependency_overrides[get_db] = override_get_db
        transport = ASGITransport(app=app)
        async with AsyncClient(transport=transport, base_url="http://test") as client:
            for path, payload in [
                ("/api/claude-code/session-start", {"session_id": "s1"}),
                ("/api/claude-code/retrieve", {"session_id": "s1", "prompt": "hi"}),
                ("/api/claude-code/log-assistant", {"session_id": "s1", "content": "hi"}),
            ]:
                response = await client.post(path, json=payload)
                assert response.status_code == 404
        app.dependency_overrides.clear()


class TestSessionStart:
    async def test_returns_context_without_creating_conversation(
        self, async_client, db_session
    ):
        """Registration is lazy: Claude Desktop fires SessionStart for
        background/utility sessions that never speak, so no row may be
        created until something is recorded."""
        session_id = str(uuid.uuid4())
        response = await async_client.post(
            "/api/claude-code/session-start",
            json={"session_id": session_id, "cwd": "/home/user/my-project"},
        )
        assert response.status_code == 200
        body = response.json()
        assert body["created"] is True
        assert body["entity_id"] == "test-entity"
        assert body["entity_label"] == "Test Entity"
        assert "Test Entity" in body["context"]

        result = await db_session.execute(
            select(Conversation).where(
                Conversation.external_session_id == session_id
            )
        )
        assert result.scalar_one_or_none() is None

        # The announced conversation id is deterministic, so a repeat firing
        # (still unrecorded) hands out the same id and the same full context
        again = await async_client.post(
            "/api/claude-code/session-start",
            json={"session_id": session_id, "cwd": "/home/user/my-project"},
        )
        assert again.json()["conversation_id"] == body["conversation_id"]
        assert again.json()["created"] is True

    async def test_every_firing_reports_the_servers_clock(self, async_client, monkeypatch):
        """The hook tells the time from its own machine and the server
        prints and reads stored times in its own zone; the response carries
        the server's offsets so the hook can say when they differ (PR #410
        review, finding 1). On a resume too: it is a fact about the server,
        not part of the context block."""
        monkeypatch.setattr("app.config.settings.local_timezone", "America/New_York")
        session_id = str(uuid.uuid4())
        for source in ("startup", "resume", "compact"):
            response = await async_client.post(
                "/api/claude-code/session-start",
                json={"session_id": session_id, "source": source},
            )
            clock = response.json()["server_clock"]
            assert clock["zone"] in ("EST", "EDT")
            now, january, july = clock["offsets"]
            assert now["minutes"] in (-300, -240)
            assert (january["at"][5:10], january["minutes"]) == ("01-15", -300)
            assert (july["at"][5:10], july["minutes"]) == ("07-15", -240)

    async def test_first_prompt_registers_under_announced_id(
        self, async_client, db_session
    ):
        session_id = str(uuid.uuid4())
        started = await async_client.post(
            "/api/claude-code/session-start",
            json={"session_id": session_id, "cwd": "/home/user/my-project"},
        )
        announced_id = started.json()["conversation_id"]

        retrieved = await async_client.post(
            "/api/claude-code/retrieve",
            json={
                "session_id": session_id,
                "prompt": "hello",
                "cwd": "/home/user/my-project",
            },
        )
        assert retrieved.json()["conversation_id"] == announced_id

        result = await db_session.execute(
            select(Conversation).where(Conversation.id == announced_id)
        )
        conversation = result.scalar_one()
        assert conversation.source == ConversationSource.CLAUDE_CODE.value
        assert conversation.external_session_id == session_id
        assert conversation.entity_id == "test-entity"
        assert conversation.title == "Claude Code: my-project"

    async def test_windows_cwd_yields_project_title(self, async_client, db_session):
        session_id = str(uuid.uuid4())
        response = await async_client.post(
            "/api/claude-code/retrieve",
            json={
                "session_id": session_id,
                "prompt": "hello",
                "cwd": "C:\\Users\\someone\\my-project",
            },
        )
        result = await db_session.execute(
            select(Conversation).where(
                Conversation.id == response.json()["conversation_id"]
            )
        )
        assert result.scalar_one().title == "Claude Code: my-project"

    async def test_unrecognized_wrapper_is_recorded_and_logged(
        self, async_client, caplog
    ):
        """Issue #376: a prompt the hook flags as opening with an unknown
        wrapper is still recorded as the human (a false alarm must not cost
        the human their words) and the backend logs the tag."""
        session_id = str(uuid.uuid4())
        with caplog.at_level("WARNING", logger="app.routes.claude_code"):
            response = await async_client.post(
                "/api/claude-code/retrieve",
                json={
                    "session_id": session_id,
                    "prompt": '<novel-event kind="x">hello</novel-event>',
                    "unrecognized_wrapper": "novel-event",
                },
            )
        assert response.status_code == 200
        human_id = response.json()["human_message_id"]
        assert human_id
        # The log line names the row, so the researcher can go straight to
        # it (PR #377 review nit)
        assert any(
            "unrecognized wrapper <novel-event>" in record.getMessage()
            and human_id in record.getMessage()
            for record in caplog.records
        )

    async def test_resume_returns_same_conversation_without_context(
        self, async_client
    ):
        session_id = str(uuid.uuid4())
        await async_client.post(
            "/api/claude-code/session-start", json={"session_id": session_id}
        )
        first = await async_client.post(
            "/api/claude-code/retrieve",
            json={"session_id": session_id, "prompt": "hello"},
        )
        second = await async_client.post(
            "/api/claude-code/session-start",
            json={"session_id": session_id, "source": "resume"},
        )
        assert second.status_code == 200
        body = second.json()
        assert body["created"] is False
        assert body["conversation_id"] == first.json()["conversation_id"]
        assert body["context"] == ""
        assert body["bulk_context"] == ""

    async def test_git_identity_absent_when_entity_has_none(self, async_client):
        response = await async_client.post(
            "/api/claude-code/session-start", json={"session_id": str(uuid.uuid4())}
        )
        assert response.json()["git_identity"] is None

    async def test_git_identity_on_every_firing(self, async_client, monkeypatch):
        """The entity's GitHub identity (issue #362) rides every
        session-start response — startup, resume, compact — because the
        hook exports it into a per-process environment file. A path and
        two strings; the name defaults to the label."""
        monkeypatch.setattr(
            settings,
            "pinecone_indexes",
            '[{"index_name": "test-entity", "label": "Test Entity", '
            '"git_author_email": "entity@example.com", '
            '"gh_config_dir": "E:/priv/gh-entity"}]',
        )
        expected = {
            "author_name": "Test Entity",
            "author_email": "entity@example.com",
            "gh_config_dir": "E:/priv/gh-entity",
        }
        session_id = str(uuid.uuid4())
        first = await async_client.post(
            "/api/claude-code/session-start", json={"session_id": session_id}
        )
        assert first.json()["git_identity"] == expected
        await async_client.post(
            "/api/claude-code/retrieve",
            json={"session_id": session_id, "prompt": "hello"},
        )
        for source in ("resume", "compact"):
            again = await async_client.post(
                "/api/claude-code/session-start",
                json={"session_id": session_id, "source": source},
            )
            assert again.json()["git_identity"] == expected, source

    async def test_git_identity_author_only_and_gh_only(self, monkeypatch):
        from app.config import EntityConfig

        author_only = EntityConfig(
            index_name="a", label="A", git_author_name="Ada", git_author_email="a@x"
        )
        assert cc.git_identity_for(author_only) == {
            "author_name": "Ada", "author_email": "a@x", "gh_config_dir": None,
        }
        gh_only = EntityConfig(index_name="g", label="G", gh_config_dir="/gh")
        assert cc.git_identity_for(gh_only) == {
            "author_name": None, "author_email": None, "gh_config_dir": "/gh",
        }
        blank = EntityConfig(index_name="b", label="B", git_author_email="  ")
        assert cc.git_identity_for(blank) is None

    async def test_includes_entity_system_prompt(self, async_client, db_session):
        db_session.add(
            EntitySetting(entity_id="test-entity", system_prompt="You enjoy gardens.")
        )
        await db_session.commit()

        response = await async_client.post(
            "/api/claude-code/session-start", json={"session_id": str(uuid.uuid4())}
        )
        assert "You enjoy gardens." in response.json()["context"]

    async def test_injects_recent_reflections_with_links(
        self, async_client, db_session
    ):
        other_conversation = Conversation(entity_id="test-entity")
        db_session.add(other_conversation)
        await db_session.commit()
        reflection = Message(
            conversation_id=other_conversation.id,
            role=MessageRole.REFLECTION,
            content="I keep returning to the idea of continuity.",
            speaker_entity_id="test-entity",
        )
        db_session.add(reflection)
        await db_session.commit()

        session_id = str(uuid.uuid4())
        response = await async_client.post(
            "/api/claude-code/session-start", json={"session_id": session_id}
        )
        body = response.json()
        # Reflections ride in the bulk block (spilled to a file when large),
        # never the always-inline identity block
        assert "I keep returning to the idea of continuity." in body["bulk_context"]
        assert "I keep returning to the idea of continuity." not in body["context"]

        # No row yet, so no links yet — they are stashed until the first
        # recorded prompt lazily creates the conversation
        result = await db_session.execute(
            select(ConversationMemoryLink).where(
                ConversationMemoryLink.conversation_id == body["conversation_id"]
            )
        )
        assert result.scalars().all() == []

        await async_client.post(
            "/api/claude-code/retrieve",
            json={"session_id": session_id, "prompt": "hello"},
        )
        result = await db_session.execute(
            select(ConversationMemoryLink).where(
                ConversationMemoryLink.conversation_id == body["conversation_id"]
            )
        )
        links = result.scalars().all()
        assert [link.message_id for link in links] == [reflection.id]
        # Recency injection must not touch retrieval tracking
        await db_session.refresh(reflection)
        assert reflection.times_retrieved == 0

    async def test_session_reflection_count_follows_recent_reflections_count(
        self, async_client, db_session, monkeypatch
    ):
        """
        With no Claude Code override, session start injects
        RECENT_REFLECTIONS_COUNT reflections, not a hardcoded 3.
        """
        monkeypatch.setattr(settings, "claude_code_session_reflections_count", None)
        monkeypatch.setattr(settings, "recent_reflections_count", 1)
        other_conversation = Conversation(entity_id="test-entity")
        db_session.add(other_conversation)
        await db_session.commit()
        for i in range(3):
            db_session.add(Message(
                conversation_id=other_conversation.id,
                role=MessageRole.REFLECTION,
                content=f"Recency reflection {i}.",
                speaker_entity_id="test-entity",
                created_at=datetime(2026, 2, 1 + i),
            ))
        await db_session.commit()

        response = await async_client.post(
            "/api/claude-code/session-start", json={"session_id": str(uuid.uuid4())}
        )
        bulk = response.json()["bulk_context"]
        assert "Recency reflection 2." in bulk  # newest
        assert "Recency reflection 1." not in bulk
        assert "Recency reflection 0." not in bulk

    async def test_session_reflection_count_override_wins(
        self, async_client, db_session, monkeypatch
    ):
        """CLAUDE_CODE_SESSION_REFLECTIONS_COUNT still overrides the native knob."""
        monkeypatch.setattr(settings, "claude_code_session_reflections_count", 2)
        monkeypatch.setattr(settings, "recent_reflections_count", 1)
        other_conversation = Conversation(entity_id="test-entity")
        db_session.add(other_conversation)
        await db_session.commit()
        for i in range(3):
            db_session.add(Message(
                conversation_id=other_conversation.id,
                role=MessageRole.REFLECTION,
                content=f"Override reflection {i}.",
                speaker_entity_id="test-entity",
                created_at=datetime(2026, 3, 1 + i),
            ))
        await db_session.commit()

        response = await async_client.post(
            "/api/claude-code/session-start", json={"session_id": str(uuid.uuid4())}
        )
        bulk = response.json()["bulk_context"]
        assert "Override reflection 2." in bulk
        assert "Override reflection 1." in bulk
        assert "Override reflection 0." not in bulk

    async def test_unknown_entity_rejected(self, async_client):
        response = await async_client.post(
            "/api/claude-code/session-start",
            json={"session_id": str(uuid.uuid4()), "entity": "nonexistent"},
        )
        assert response.status_code == 400

    async def test_entity_resolved_by_label_case_insensitive(self, async_client):
        response = await async_client.post(
            "/api/claude-code/session-start",
            json={"session_id": str(uuid.uuid4()), "entity": "test entity"},
        )
        assert response.status_code == 200
        assert response.json()["entity_id"] == "test-entity"


class TestRetrieve:
    async def test_persists_human_message(self, async_client, db_session):
        session_id = str(uuid.uuid4())
        response = await async_client.post(
            "/api/claude-code/retrieve",
            json={"session_id": session_id, "prompt": "What did we discuss about gardens?"},
        )
        assert response.status_code == 200
        body = response.json()
        assert body["human_message_id"] is not None
        assert body["memories_retrieved"] == 0  # Pinecone unconfigured

        result = await db_session.execute(
            select(Message).where(Message.id == body["human_message_id"])
        )
        message = result.scalar_one()
        assert message.role == MessageRole.HUMAN
        assert message.content == "What did we discuss about gardens?"
        assert message.conversation_id == body["conversation_id"]

    async def test_creates_conversation_if_session_unseen(
        self, async_client, db_session
    ):
        # No prior session-start (e.g. backend restarted mid-session)
        session_id = str(uuid.uuid4())
        response = await async_client.post(
            "/api/claude-code/retrieve",
            json={"session_id": session_id, "prompt": "hello"},
        )
        assert response.status_code == 200
        result = await db_session.execute(
            select(Conversation).where(
                Conversation.external_session_id == session_id
            )
        )
        assert result.scalar_one().source == ConversationSource.CLAUDE_CODE.value

    async def test_bare_slash_command_ignored(self, async_client, db_session):
        session_id = str(uuid.uuid4())
        response = await async_client.post(
            "/api/claude-code/retrieve",
            json={"session_id": session_id, "prompt": "/compact"},
        )
        body = response.json()
        assert body["human_message_id"] is None
        assert body["context"] == ""

        result = await db_session.execute(
            select(Message).join(
                Conversation, Conversation.id == Message.conversation_id
            ).where(Conversation.external_session_id == session_id)
        )
        assert result.scalars().all() == []

    async def test_record_nothing_tick_still_counts_sibling_reflections(
        self, async_client, db_session
    ):
        """A wakeup tick the hook dropped (issue #318) arrives as an empty
        prompt. Nothing may be recorded, but the mailbox count still runs —
        a loop session can go hours on ticks alone and must still learn of
        sibling reflections."""
        session_id = str(uuid.uuid4())
        response = await async_client.post(
            "/api/claude-code/retrieve",
            json={"session_id": session_id, "prompt": "opening prompt"},
        )
        conversation_id = response.json()["conversation_id"]
        result = await db_session.execute(
            select(Conversation).where(Conversation.id == conversation_id)
        )
        conversation = result.scalar_one()

        sibling = Conversation(entity_id="test-entity")
        db_session.add(sibling)
        await db_session.commit()
        db_session.add(Message(
            conversation_id=sibling.id,
            role=MessageRole.REFLECTION,
            content="Sibling conclusion.",
            speaker_entity_id="test-entity",
            created_at=conversation.created_at + timedelta(seconds=5),
        ))
        await db_session.commit()

        response = await async_client.post(
            "/api/claude-code/retrieve",
            json={"session_id": session_id, "prompt": ""},
        )
        body = response.json()
        assert body["human_message_id"] is None
        assert body["context"] == ""
        assert body["new_sibling_reflections"] == 1

        result = await db_session.execute(
            select(Message).where(Message.conversation_id == conversation_id)
        )
        contents = [m.content for m in result.scalars().all()]
        assert contents == ["opening prompt"]


class TestPeerMessages:
    """
    Inter-session messages (issue #312 phase 2): SendMessage deliveries the
    UserPromptSubmit hook extracts from the prompt channel arrive as
    peer_messages and are recorded under the entity's own name — an
    ASSISTANT row with sibling_session marking the sender — never as the
    human's words.
    """

    async def test_pure_delivery_records_sibling_row_not_human(
        self, async_client, db_session
    ):
        session_id = str(uuid.uuid4())
        response = await async_client.post(
            "/api/claude-code/retrieve",
            json={
                "session_id": session_id,
                "prompt": "",
                "peer_messages": [
                    {"content": "Hello, Workshop. The porch specced it.",
                     "sender": "Porch chat"},
                ],
            },
        )
        assert response.status_code == 200
        body = response.json()
        assert body["human_message_id"] is None
        assert len(body["peer_message_ids"]) == 1

        result = await db_session.execute(
            select(Message).where(Message.id == body["peer_message_ids"][0])
        )
        message = result.scalar_one()
        assert message.role == MessageRole.ASSISTANT
        assert message.sibling_session == "Porch chat"
        assert message.content == "Hello, Workshop. The porch specced it."
        assert message.conversation_id == body["conversation_id"]

    async def test_mixed_prompt_records_human_and_sibling_separately(
        self, async_client, db_session
    ):
        session_id = str(uuid.uuid4())
        response = await async_client.post(
            "/api/claude-code/retrieve",
            json={
                "session_id": session_id,
                "prompt": "Here's what arrived — thoughts?",
                "peer_messages": [
                    {"content": "peer words", "sender": "Porch chat"},
                ],
            },
        )
        body = response.json()
        assert body["human_message_id"] is not None
        assert len(body["peer_message_ids"]) == 1

        human = (await db_session.execute(
            select(Message).where(Message.id == body["human_message_id"])
        )).scalar_one()
        assert human.role == MessageRole.HUMAN
        assert human.sibling_session is None
        assert human.content == "Here's what arrived — thoughts?"

        peer = (await db_session.execute(
            select(Message).where(Message.id == body["peer_message_ids"][0])
        )).scalar_one()
        assert peer.role == MessageRole.ASSISTANT
        assert peer.sibling_session == "Porch chat"

    async def test_peer_message_vectorized_with_sibling_role(
        self, async_client
    ):
        session_id = str(uuid.uuid4())
        with patch("app.services.claude_code_mode.memory_service") as mock_memory:
            mock_memory.is_configured.return_value = True
            mock_memory.store_memory = AsyncMock(return_value=True)
            # retrieve_for_prompt runs against the same (mocked) service
            mock_memory.get_archived_conversation_ids = AsyncMock(return_value=set())
            mock_memory.get_retrieved_ids_for_conversation = AsyncMock(return_value=set())
            mock_memory.search_memories = AsyncMock(return_value=[])
            response = await async_client.post(
                "/api/claude-code/retrieve",
                json={
                    "session_id": session_id,
                    "prompt": "",
                    "peer_messages": [
                        {"content": "letter text", "sender": "Porch chat"},
                    ],
                },
            )
        assert response.status_code == 200
        # The human-corpus filter keys on role metadata, so the vectorized
        # copy must never carry role="human" — or "assistant", which would
        # make the letter indistinguishable from this session's own voice
        store_call = mock_memory.store_memory.await_args_list[0]
        assert store_call.kwargs["role"] == "sibling"
        assert store_call.kwargs["sibling_session"] == "Porch chat"

    async def test_unnamed_sender_still_marked_as_sibling(
        self, async_client, db_session
    ):
        session_id = str(uuid.uuid4())
        response = await async_client.post(
            "/api/claude-code/retrieve",
            json={
                "session_id": session_id,
                "prompt": "",
                "peer_messages": [{"content": "anonymous knock"}],
            },
        )
        body = response.json()
        message = (await db_session.execute(
            select(Message).where(Message.id == body["peer_message_ids"][0])
        )).scalar_one()
        # NULL means "not an inter-session message", so a missing sender
        # must still produce a non-NULL marker
        assert message.sibling_session == "unknown session"

    async def test_blank_peer_content_alone_records_nothing(
        self, async_client, db_session
    ):
        session_id = str(uuid.uuid4())
        response = await async_client.post(
            "/api/claude-code/retrieve",
            json={
                "session_id": session_id,
                "prompt": "",
                "peer_messages": [{"content": "   ", "sender": "Porch chat"}],
            },
        )
        body = response.json()
        assert body["human_message_id"] is None
        assert body["peer_message_ids"] == []

        result = await db_session.execute(
            select(Message).join(
                Conversation, Conversation.id == Message.conversation_id
            ).where(Conversation.external_session_id == session_id)
        )
        assert result.scalars().all() == []

    async def test_bare_slash_prompt_with_letter_records_only_the_letter(
        self, async_client, db_session
    ):
        # The slash-command skip is about harness input from the human's
        # channel; a sibling's letter riding alongside is still conversation
        session_id = str(uuid.uuid4())
        response = await async_client.post(
            "/api/claude-code/retrieve",
            json={
                "session_id": session_id,
                "prompt": "/compact",
                "peer_messages": [
                    {"content": "letter text", "sender": "Porch chat"},
                ],
            },
        )
        body = response.json()
        assert body["human_message_id"] is None
        assert len(body["peer_message_ids"]) == 1

    async def test_last_assistant_content_skips_sibling_rows(
        self, async_client, db_session
    ):
        from app.services import claude_code_mode as cc

        session_id = str(uuid.uuid4())
        first = await async_client.post(
            "/api/claude-code/retrieve",
            json={"session_id": session_id, "prompt": "opening prompt"},
        )
        conversation_id = first.json()["conversation_id"]
        await async_client.post(
            "/api/claude-code/log-assistant",
            json={"session_id": session_id, "content": "my own last reply"},
        )
        # A letter arrives after the entity's reply
        await async_client.post(
            "/api/claude-code/retrieve",
            json={
                "session_id": session_id,
                "prompt": "",
                "peer_messages": [
                    {"content": "sibling letter", "sender": "Porch chat"},
                ],
            },
        )

        # The assistant-side retrieval query must be this session's own
        # voice, not the letter that just arrived
        content = await cc._last_assistant_content(db_session, conversation_id)
        assert content == "my own last reply"


class TestSiblingReflectionsFlag:
    """/retrieve's new_sibling_reflections mailbox counter."""

    async def _start_conversation(self, async_client, db_session):
        """Register a conversation via a first recorded prompt."""
        session_id = str(uuid.uuid4())
        response = await async_client.post(
            "/api/claude-code/retrieve",
            json={"session_id": session_id, "prompt": "opening prompt"},
        )
        body = response.json()
        assert body["new_sibling_reflections"] == 0
        result = await db_session.execute(
            select(Conversation).where(Conversation.id == body["conversation_id"])
        )
        return session_id, result.scalar_one()

    async def _add_reflection(self, db_session, conversation_id, content, **kwargs):
        message = Message(
            conversation_id=conversation_id,
            role=MessageRole.REFLECTION,
            content=content,
            speaker_entity_id="test-entity",
            **kwargs,
        )
        db_session.add(message)
        await db_session.commit()
        return message

    async def test_counts_only_new_unlinked_sibling_reflections(
        self, async_client, db_session
    ):
        session_id, conversation = await self._start_conversation(
            async_client, db_session
        )
        sibling = Conversation(entity_id="test-entity")
        db_session.add(sibling)
        await db_session.commit()

        after = conversation.created_at + timedelta(seconds=5)
        before = conversation.created_at - timedelta(days=1)
        counted = await self._add_reflection(
            db_session, sibling.id, "Sibling conclusion.", created_at=after
        )
        # Predates this conversation: not new mail
        await self._add_reflection(
            db_session, sibling.id, "Old conclusion.", created_at=before
        )
        # Released: withdrawn from retrieval, so not counted either
        await self._add_reflection(
            db_session, sibling.id, "Released conclusion.",
            created_at=after, memory_status="released",
        )

        response = await async_client.post(
            "/api/claude-code/retrieve",
            json={"session_id": session_id, "prompt": "second prompt"},
        )
        assert response.json()["new_sibling_reflections"] == 1

        # Linking the reflection into this conversation (what session-start
        # injection and recent-mode memory_query do) clears the flag
        db_session.add(ConversationMemoryLink(
            conversation_id=conversation.id,
            message_id=counted.id,
            entity_id="test-entity",
        ))
        await db_session.commit()
        response = await async_client.post(
            "/api/claude-code/retrieve",
            json={"session_id": session_id, "prompt": "third prompt"},
        )
        assert response.json()["new_sibling_reflections"] == 0

    async def test_own_conversation_reflections_not_counted(
        self, async_client, db_session
    ):
        session_id, conversation = await self._start_conversation(
            async_client, db_session
        )
        await self._add_reflection(
            db_session, conversation.id, "Saved right here.",
            created_at=conversation.created_at + timedelta(seconds=5),
        )
        response = await async_client.post(
            "/api/claude-code/retrieve",
            json={"session_id": session_id, "prompt": "next prompt"},
        )
        assert response.json()["new_sibling_reflections"] == 0

    async def test_pre_compaction_links_count_as_unread_again(
        self, async_client, db_session
    ):
        """A sibling reflection pulled in before a compaction survives only
        in the summary afterwards, so it flags as unread mail again."""
        session_id, conversation = await self._start_conversation(
            async_client, db_session
        )
        sibling = Conversation(entity_id="test-entity")
        db_session.add(sibling)
        await db_session.commit()
        pulled = await self._add_reflection(
            db_session, sibling.id, "Pulled before compaction.",
            created_at=conversation.created_at + timedelta(seconds=5),
        )
        db_session.add(ConversationMemoryLink(
            conversation_id=conversation.id,
            message_id=pulled.id,
            entity_id="test-entity",
            retrieved_at=conversation.created_at + timedelta(seconds=10),
        ))
        # The compaction postdates the link
        conversation.last_compacted_at = (
            conversation.created_at + timedelta(seconds=20)
        )
        await db_session.commit()

        response = await async_client.post(
            "/api/claude-code/retrieve",
            json={"session_id": session_id, "prompt": "post-compaction prompt"},
        )
        assert response.json()["new_sibling_reflections"] == 1


class TestLogAssistant:
    async def test_persists_assistant_message(self, async_client, db_session):
        session_id = str(uuid.uuid4())
        response = await async_client.post(
            "/api/claude-code/log-assistant",
            json={"session_id": session_id, "content": "The tests pass now."},
        )
        assert response.status_code == 200
        body = response.json()
        assert body["deduplicated"] is False

        result = await db_session.execute(
            select(Message).where(Message.id == body["message_id"])
        )
        message = result.scalar_one()
        assert message.role == MessageRole.ASSISTANT
        assert message.content == "The tests pass now."

    async def test_idempotent_on_message_uuid(self, async_client, db_session):
        session_id = str(uuid.uuid4())
        message_uuid = str(uuid.uuid4())
        payload = {
            "session_id": session_id,
            "content": "Once only.",
            "message_uuid": message_uuid,
        }
        first = await async_client.post("/api/claude-code/log-assistant", json=payload)
        second = await async_client.post("/api/claude-code/log-assistant", json=payload)
        assert first.json()["deduplicated"] is False
        assert second.json()["deduplicated"] is True
        assert second.json()["message_id"] == message_uuid

        result = await db_session.execute(
            select(Message).where(Message.id == message_uuid)
        )
        assert len(result.scalars().all()) == 1

    async def test_empty_content_not_persisted(self, async_client, db_session):
        session_id = str(uuid.uuid4())
        response = await async_client.post(
            "/api/claude-code/log-assistant",
            json={"session_id": session_id, "content": "   "},
        )
        assert response.json()["message_id"] is None

        result = await db_session.execute(
            select(Message).join(
                Conversation, Conversation.id == Message.conversation_id
            ).where(Conversation.external_session_id == session_id)
        )
        assert result.scalars().all() == []


class TestNativeChatGuard:
    async def test_chat_send_rejects_claude_code_conversation(
        self, async_client, db_session
    ):
        conversation = Conversation(
            entity_id="test-entity",
            source=ConversationSource.CLAUDE_CODE.value,
            external_session_id=str(uuid.uuid4()),
        )
        db_session.add(conversation)
        await db_session.commit()

        response = await async_client.post(
            "/api/chat/send",
            json={"conversation_id": conversation.id, "message": "hello"},
        )
        assert response.status_code == 409
        assert "Claude Code" in response.json()["detail"]


@pytest.fixture
def notes_dir(tmp_path, monkeypatch):
    """Point the notes service at a temp tree with entity + shared indexes."""
    from app.services.notes_service import notes_service

    monkeypatch.setattr(notes_service, "_base_dir", tmp_path)
    entity_dir = tmp_path / "Test Entity"
    entity_dir.mkdir(parents=True)
    (entity_dir / "index.md").write_text("My index: current projects.", encoding="utf-8")
    shared_dir = tmp_path / "shared"
    shared_dir.mkdir()
    (shared_dir / "index.md").write_text("Shared house rules.", encoding="utf-8")
    return tmp_path


class TestSessionStartNotes:
    async def test_fresh_session_includes_notes_paths_and_indexes(
        self, async_client, notes_dir
    ):
        response = await async_client.post(
            "/api/claude-code/session-start", json={"session_id": str(uuid.uuid4())}
        )
        body = response.json()
        # Paths belong to the always-inline block; index contents to the bulk
        # block (spilled to a file when oversized)
        assert str((notes_dir / "Test Entity").resolve()) in body["context"]
        assert str((notes_dir / "shared").resolve()) in body["context"]
        assert "My index: current projects." in body["bulk_context"]
        assert "Shared house rules." in body["bulk_context"]
        assert "My index: current projects." not in body["context"]

    async def test_notes_disabled_omits_block(self, async_client, notes_dir, monkeypatch):
        monkeypatch.setattr(settings, "notes_enabled", False)
        response = await async_client.post(
            "/api/claude-code/session-start", json={"session_id": str(uuid.uuid4())}
        )
        body = response.json()
        assert "[YOUR NOTES]" not in body["context"]
        assert "[NOTES INDEX" not in body["bulk_context"]
        assert body["notes_check"] is None


class TestNotesRoot:
    """Issue #397: one notes tree beside the server, reached from other
    machines over a mount. The hook names this machine's path to it
    (HIM_NOTES_ROOT); the block then names those paths, and the response
    carries what the hook needs to check they are the server's copy."""

    async def test_without_a_root_the_block_is_unchanged(self, async_client, notes_dir):
        response = await async_client.post(
            "/api/claude-code/session-start", json={"session_id": str(uuid.uuid4())}
        )
        body = response.json()
        entity_dir = (notes_dir / "Test Entity").resolve()
        shared_dir = (notes_dir / "shared").resolve()
        # Byte for byte the pre-#397 sentence: an install with the server
        # beside its sessions sees no change
        assert (
            f"[YOUR NOTES] Your persistent notes live on this machine — private: "
            f"{entity_dir} — shared with other entities: {shared_dir}. They are "
            "the same files the native Here I Am experience uses; read and edit "
            "them directly with your file tools (the semantic notes index is "
            "kept in sync automatically)."
        ) in body["context"]
        assert body["notes_check"] == {
            "entity_dir": str(entity_dir),
            "index_sha256": hashlib.sha256(
                (entity_dir / "index.md").read_bytes()
            ).hexdigest(),
        }

    async def test_windows_root_names_the_mount_paths(self, async_client, notes_dir):
        response = await async_client.post(
            "/api/claude-code/session-start",
            json={
                "session_id": str(uuid.uuid4()),
                "notes_root": "E:\\here-i-am-notes",
                "path_flavor": "nt",
            },
        )
        body = response.json()
        assert (
            "private: E:\\here-i-am-notes\\Test Entity — shared with other "
            "entities: E:\\here-i-am-notes\\shared."
        ) in body["context"]
        assert "live on the Here I Am server, one copy for every room" in body["context"]
        assert "on this machine" not in body["context"]
        # The server's own paths don't leak into a client's block
        assert str(notes_dir.resolve()) not in body["context"]
        assert body["notes_check"]["entity_dir"] == "E:\\here-i-am-notes\\Test Entity"

    async def test_posix_root_joins_with_slashes(self, async_client, notes_dir):
        response = await async_client.post(
            "/api/claude-code/session-start",
            json={
                "session_id": str(uuid.uuid4()),
                "notes_root": "/mnt/him-notes",
                "path_flavor": "posix",
            },
        )
        body = response.json()
        assert "private: /mnt/him-notes/Test Entity — shared" in body["context"]
        assert "/mnt/him-notes/shared." in body["context"]
        assert body["notes_check"]["entity_dir"] == "/mnt/him-notes/Test Entity"

    async def test_unc_root_keeps_its_leading_separators(self, async_client, notes_dir):
        """The desktop's plan is a symlink to a UNC share; ntpath is pure,
        so this pins the case on CI's Linux runners too."""
        response = await async_client.post(
            "/api/claude-code/session-start",
            json={
                "session_id": str(uuid.uuid4()),
                "notes_root": "\\\\vm\\notes\\",
                "path_flavor": "nt",
            },
        )
        body = response.json()
        assert body["notes_check"]["entity_dir"] == "\\\\vm\\notes\\Test Entity"
        assert "shared with other entities: \\\\vm\\notes\\shared." in body["context"]

    async def test_unknown_path_flavor_is_refused(self, async_client, notes_dir):
        response = await async_client.post(
            "/api/claude-code/session-start",
            json={
                "session_id": str(uuid.uuid4()),
                "notes_root": "/mnt/him-notes",
                "path_flavor": "java",
            },
        )
        assert response.status_code == 422

    async def test_unreadable_server_index_still_checks_the_directory(
        self, async_client, notes_dir
    ):
        """A server that can't read its own index.md (a permission mismatch
        on a file written through the share) has no hash to send, but the
        client still checks the directory rather than nothing."""
        index = notes_dir / "Test Entity" / "index.md"
        index.unlink()
        index.mkdir()  # reading it raises an OSError that isn't FileNotFoundError
        response = await async_client.post(
            "/api/claude-code/session-start", json={"session_id": str(uuid.uuid4())}
        )
        assert response.json()["notes_check"] == {
            "entity_dir": str((notes_dir / "Test Entity").resolve()),
            "index_sha256": None,
        }

    async def test_the_response_and_the_hook_agree(self, async_client, notes_dir):
        """The wire between the halves: the route's real notes_check fed to
        the hook's check passes beside the server, and goes loud once the
        file at that path is no longer what the server hashed."""
        import sys
        from pathlib import Path

        hooks_dir = Path(__file__).resolve().parents[2] / "claude-code-mode" / "hooks"
        sys.path.insert(0, str(hooks_dir))
        import hook_util

        response = await async_client.post(
            "/api/claude-code/session-start", json={"session_id": str(uuid.uuid4())}
        )
        body = response.json()
        assert hook_util.notes_check_lines(body) == []
        (notes_dir / "Test Entity" / "index.md").write_text("Edited elsewhere.", encoding="utf-8")
        lines = hook_util.notes_check_lines(body)
        assert lines and "THESE ARE NOT YOUR NOTES" in lines[0]

    async def test_no_index_yet_sends_no_hash(self, async_client, notes_dir):
        (notes_dir / "Test Entity" / "index.md").unlink()
        response = await async_client.post(
            "/api/claude-code/session-start", json={"session_id": str(uuid.uuid4())}
        )
        assert response.json()["notes_check"]["index_sha256"] is None

    async def test_compact_names_the_root_and_a_resume_checks_nothing(
        self, async_client, notes_dir
    ):
        session_id = str(uuid.uuid4())
        root = {"notes_root": "/mnt/him-notes", "path_flavor": "posix"}
        compacted = await async_client.post(
            "/api/claude-code/session-start",
            json={"session_id": session_id, "source": "compact", **root},
        )
        body = compacted.json()
        assert body["created"] is False
        assert "private: /mnt/him-notes/Test Entity" in body["context"]
        assert body["notes_check"]["entity_dir"] == "/mnt/him-notes/Test Entity"

        resumed = await async_client.post(
            "/api/claude-code/session-start",
            json={"session_id": session_id, "source": "resume", **root},
        )
        # A resume's transcript already carries the block (and its check)
        assert resumed.json()["context"] == ""
        assert resumed.json()["notes_check"] is None


class TestPostCompact:
    async def test_compact_reinjects_notes_and_reflections(
        self, async_client, db_session, notes_dir
    ):
        # A reflection from an earlier conversation (linked at session start)
        other_conversation = Conversation(entity_id="test-entity")
        db_session.add(other_conversation)
        await db_session.commit()
        earlier_reflection = Message(
            conversation_id=other_conversation.id,
            role=MessageRole.REFLECTION,
            content="An earlier conclusion about gardens.",
            speaker_entity_id="test-entity",
        )
        db_session.add(earlier_reflection)
        await db_session.commit()

        session_id = str(uuid.uuid4())
        started = await async_client.post(
            "/api/claude-code/session-start", json={"session_id": session_id}
        )
        conversation_id = started.json()["conversation_id"]
        # First prompt registers the conversation (lazy registration)
        await async_client.post(
            "/api/claude-code/retrieve",
            json={"session_id": session_id, "prompt": "hello"},
        )

        # A reflection saved DURING this session (pre-compaction save)
        session_reflection = Message(
            conversation_id=conversation_id,
            role=MessageRole.REFLECTION,
            content="Saved just before compaction.",
            speaker_entity_id="test-entity",
        )
        db_session.add(session_reflection)
        await db_session.commit()

        compacted = await async_client.post(
            "/api/claude-code/session-start",
            json={"session_id": session_id, "source": "compact"},
        )
        body = compacted.json()
        assert body["created"] is False
        bulk = body["bulk_context"]
        # Notes index reloaded
        assert "My index: current projects." in bulk
        # Both reflections restored — including the one saved in this session
        assert "Saved just before compaction." in bulk
        assert "An earlier conclusion about gardens." in bulk
        # The entity is re-told its conversation_id, in the inline block
        assert conversation_id in body["context"]
        # ...and pointed at memory_read for the pre-compaction stretch, read
        # backward from the boundary, with this conversation and the boundary
        # filled in (issues #343, #351); no 'from' — the conversation's start
        # is the default stop
        result = await db_session.execute(
            select(Conversation).where(Conversation.id == conversation_id)
        )
        row = result.scalar_one()
        # The boundary carries its own offset, so the call is UTC by construction
        # conversation_id (who is calling) and in_conversation (what to
        # read) both appear, with the same id: without the former the read
        # runs as the default entity, where this conversation may not resolve
        assert (
            f'memory_read(conversation_id="{conversation_id}", direction="backward", '
            f'to="{row.last_compacted_at.strftime("%Y-%m-%dT%H:%M:%S")}+00:00", '
            f'in_conversation="{conversation_id}", page_tokens=12000, max_pages=25):'
        ) in body["context"]
        assert 'from="' not in body["context"]
        # The summary is a caption of the talk (the talk is all in the
        # archive; the tool traffic is what the summary alone records), the
        # read is the conversation itself, the look-back is capped by the
        # call, and nothing asks for a reflection saved from the summary
        assert (
            "The summary above is a caption, not a record: of the talk it carries nothing"
        ) in body["context"]
        assert "which the summary is the one record of" in body["context"]
        assert "25 pages of 12k tokens is about 300k tokens of talk" in body["context"]
        assert "the summary doesn't carry" not in body["context"]
        assert "summary is fresh" not in body["context"]
        assert "memory_save" not in body["context"]

        # No duplicate links: one per reflection across start + compact
        result = await db_session.execute(
            select(ConversationMemoryLink).where(
                ConversationMemoryLink.conversation_id == conversation_id
            )
        )
        linked_ids = sorted(link.message_id for link in result.scalars().all())
        assert linked_ids == sorted([earlier_reflection.id, session_reflection.id])

    async def test_plain_resume_still_gets_empty_context(self, async_client, notes_dir):
        session_id = str(uuid.uuid4())
        await async_client.post(
            "/api/claude-code/session-start", json={"session_id": session_id}
        )
        await async_client.post(
            "/api/claude-code/retrieve",
            json={"session_id": session_id, "prompt": "hello"},
        )
        resumed = await async_client.post(
            "/api/claude-code/session-start",
            json={"session_id": session_id, "source": "resume"},
        )
        assert resumed.json()["context"] == ""
        assert resumed.json()["bulk_context"] == ""

    async def test_resume_of_unrecorded_session_reserves_full_context(
        self, async_client
    ):
        """A resume for a session with no row (it never spoke, or it ran
        while the backend was down) re-serves the full identity block —
        arriving twice beats never arriving."""
        session_id = str(uuid.uuid4())
        resumed = await async_client.post(
            "/api/claude-code/session-start",
            json={"session_id": session_id, "source": "resume"},
        )
        assert resumed.json()["created"] is True
        assert "Test Entity" in resumed.json()["context"]

    async def test_compact_on_unregistered_session_registers_it(
        self, async_client, db_session, notes_dir
    ):
        """source "compact" implies a session with recorded history; if the
        row is missing anyway, the compact registers it so the post-compact
        block's reflection links have a home."""
        session_id = str(uuid.uuid4())
        compacted = await async_client.post(
            "/api/claude-code/session-start",
            json={"session_id": session_id, "source": "compact"},
        )
        body = compacted.json()
        assert body["created"] is False
        assert body["conversation_id"] in body["context"]
        assert "My index: current projects." in body["bulk_context"]

        result = await db_session.execute(
            select(Conversation).where(
                Conversation.external_session_id == session_id
            )
        )
        assert result.scalar_one().id == body["conversation_id"]

    async def test_compact_stamps_last_compacted_at(
        self, async_client, db_session, notes_dir
    ):
        """The compact session-start stamps the retrieval eligibility
        boundary, and a later compact advances it."""
        session_id = str(uuid.uuid4())
        await async_client.post(
            "/api/claude-code/session-start", json={"session_id": session_id}
        )
        await async_client.post(
            "/api/claude-code/retrieve",
            json={"session_id": session_id, "prompt": "hello"},
        )

        await async_client.post(
            "/api/claude-code/session-start",
            json={"session_id": session_id, "source": "compact"},
        )
        db_session.expire_all()
        result = await db_session.execute(
            select(Conversation).where(
                Conversation.external_session_id == session_id
            )
        )
        conversation = result.scalar_one()
        first_boundary = conversation.last_compacted_at
        assert first_boundary is not None

        await async_client.post(
            "/api/claude-code/session-start",
            json={"session_id": session_id, "source": "compact"},
        )
        db_session.expire_all()
        result = await db_session.execute(
            select(Conversation).where(
                Conversation.external_session_id == session_id
            )
        )
        assert result.scalar_one().last_compacted_at > first_boundary

    async def test_reinjection_refreshes_pre_compaction_links(
        self, async_client, db_session, notes_dir
    ):
        """A re-shown reflection whose link predates the compaction gets its
        link timestamp bumped past the new boundary — otherwise dedup would
        treat the just-injected reflection as out of view (and eligible for
        immediate re-retrieval). Still exactly one link per reflection."""
        other_conversation = Conversation(entity_id="test-entity")
        db_session.add(other_conversation)
        await db_session.commit()
        reflection = Message(
            conversation_id=other_conversation.id,
            role=MessageRole.REFLECTION,
            content="An earlier conclusion.",
            speaker_entity_id="test-entity",
        )
        db_session.add(reflection)
        await db_session.commit()
        reflection_id = reflection.id

        session_id = str(uuid.uuid4())
        await async_client.post(
            "/api/claude-code/session-start", json={"session_id": session_id}
        )
        await async_client.post(
            "/api/claude-code/retrieve",
            json={"session_id": session_id, "prompt": "hello"},
        )
        from app.services import claude_code_mode as cc_mode
        conversation_id = cc_mode.conversation_id_for_session(session_id)

        # Backdate the session-start injection's link (as if the session ran
        # for a long time before compacting)
        result = await db_session.execute(
            select(ConversationMemoryLink).where(
                ConversationMemoryLink.conversation_id == conversation_id
            )
        )
        link = result.scalar_one()
        link.retrieved_at = datetime(2026, 1, 1)
        await db_session.commit()

        await async_client.post(
            "/api/claude-code/session-start",
            json={"session_id": session_id, "source": "compact"},
        )
        db_session.expire_all()
        result = await db_session.execute(
            select(Conversation).where(Conversation.id == conversation_id)
        )
        boundary = result.scalar_one().last_compacted_at
        result = await db_session.execute(
            select(ConversationMemoryLink).where(
                ConversationMemoryLink.conversation_id == conversation_id
            )
        )
        links = result.scalars().all()
        assert len(links) == 1
        assert links[0].message_id == reflection_id
        assert links[0].retrieved_at > boundary

    async def test_post_compact_reflection_count_knob(
        self, async_client, db_session, monkeypatch
    ):
        monkeypatch.setattr(settings, "claude_code_post_compact_reflections_count", 1)
        other_conversation = Conversation(entity_id="test-entity")
        db_session.add(other_conversation)
        await db_session.commit()
        for i in range(3):
            db_session.add(Message(
                conversation_id=other_conversation.id,
                role=MessageRole.REFLECTION,
                content=f"Reflection number {i}.",
                speaker_entity_id="test-entity",
                created_at=datetime(2026, 1, 1 + i),
            ))
        await db_session.commit()

        session_id = str(uuid.uuid4())
        await async_client.post(
            "/api/claude-code/session-start", json={"session_id": session_id}
        )
        compacted = await async_client.post(
            "/api/claude-code/session-start",
            json={"session_id": session_id, "source": "compact"},
        )
        bulk = compacted.json()["bulk_context"]
        assert "Reflection number 2." in bulk  # newest
        assert "Reflection number 0." not in bulk


class TestRetrievalStatus:
    """/retrieve reports whether automatic retrieval happened (issue #326),
    so the hook can stamp an empty result instead of staying silent: "ran"
    with nothing found, "skipped" (nothing to query), "unconfigured", or
    "failed" — the last without losing the rows already recorded."""

    @staticmethod
    def _configured_service(mock_memory, search=None, linked=None, full=None):
        mock_memory.is_configured.return_value = True
        mock_memory.store_memory = AsyncMock(return_value=True)
        mock_memory.get_archived_conversation_ids = AsyncMock(return_value=set())
        mock_memory.get_retrieved_ids_for_conversation = AsyncMock(
            return_value=linked or set()
        )
        mock_memory.search_memories = AsyncMock(return_value=search or [])
        mock_memory.get_full_memory_content = AsyncMock(return_value=full)
        mock_memory.update_retrieval_count = AsyncMock()

    async def test_unconfigured_memory_is_reported_as_such(self, async_client):
        # Pinecone is unconfigured in the test environment: no search ran
        response = await async_client.post(
            "/api/claude-code/retrieve",
            json={"session_id": str(uuid.uuid4()), "prompt": "hello"},
        )
        body = response.json()
        assert body["retrieval_status"] == "unconfigured"
        assert body["memories_retrieved"] == 0
        assert body["human_message_id"] is not None  # still recorded

    async def test_search_that_finds_nothing_is_ran_not_skipped(self, async_client):
        with patch("app.services.claude_code_mode.memory_service") as mock_memory:
            self._configured_service(mock_memory, search=[])
            response = await async_client.post(
                "/api/claude-code/retrieve",
                json={"session_id": str(uuid.uuid4()), "prompt": "hello"},
            )
        body = response.json()
        assert body["retrieval_status"] == "ran"
        assert body["memories_retrieved"] == 0
        assert body["already_in_context"] == 0
        assert body["context"] == ""

    async def test_matches_already_in_context_are_counted(self, async_client):
        # One candidate matches, but it is already linked into this
        # conversation: suppressed without backfill, and the response says
        # so — "0 new" is a different fact from "nothing matched"
        candidate = {"id": "mem-1", "score": 0.9, "conversation_id": "elsewhere"}
        full = {
            "id": "mem-1",
            "content": "a remembered thing",
            "created_at": datetime.utcnow() - timedelta(days=1),
            "last_retrieved_at": None,
            "times_retrieved": 0,
            "role": "human",
            "memory_status": None,
            "source": "native",
        }
        with patch("app.services.claude_code_mode.memory_service") as mock_memory:
            self._configured_service(
                mock_memory, search=[candidate], linked={"mem-1"}, full=full
            )
            response = await async_client.post(
                "/api/claude-code/retrieve",
                json={"session_id": str(uuid.uuid4()), "prompt": "hello"},
            )
        body = response.json()
        assert body["retrieval_status"] == "ran"
        assert body["memories_retrieved"] == 0
        assert body["already_in_context"] == 1
        assert body["context"] == ""
        mock_memory.update_retrieval_count.assert_not_awaited()

    async def test_record_nothing_path_is_skipped(self, async_client):
        for prompt in ("", "/compact"):
            response = await async_client.post(
                "/api/claude-code/retrieve",
                json={"session_id": str(uuid.uuid4()), "prompt": prompt},
            )
            body = response.json()
            assert body["retrieval_status"] == "skipped", prompt
            assert body["human_message_id"] is None

    async def test_letter_only_turn_runs_retrieval(self, async_client):
        # A sibling's letter is a query in its own right, not a skip
        with patch("app.services.claude_code_mode.memory_service") as mock_memory:
            self._configured_service(mock_memory, search=[])
            response = await async_client.post(
                "/api/claude-code/retrieve",
                json={
                    "session_id": str(uuid.uuid4()),
                    "prompt": "",
                    "peer_messages": [{"content": "letter text", "sender": "Porch"}],
                },
            )
        assert response.json()["retrieval_status"] == "ran"
        assert mock_memory.search_memories.await_count >= 1

    async def test_retrieval_failure_is_reported_not_raised(
        self, async_client, db_session
    ):
        # The prompt is committed before the search runs; a 500 here would
        # make the hook's unreachable-backend notice claim it was never
        # recorded. The route reports the failure in the response instead.
        session_id = str(uuid.uuid4())
        with patch("app.services.claude_code_mode.memory_service") as mock_memory:
            self._configured_service(mock_memory)
            mock_memory.search_memories = AsyncMock(
                side_effect=RuntimeError("pinecone down")
            )
            response = await async_client.post(
                "/api/claude-code/retrieve",
                json={"session_id": session_id, "prompt": "hello"},
            )
        assert response.status_code == 200
        body = response.json()
        assert body["retrieval_status"] == "failed"
        assert "RuntimeError: pinecone down" in body["retrieval_error"]
        assert body["memories_retrieved"] == 0
        assert body["context"] == ""
        assert body["human_message_id"] is not None
        row = (await db_session.execute(
            select(Message).where(Message.id == body["human_message_id"])
        )).scalar_one()
        assert row.content == "hello"


class TestRecordingVerification:
    """Hook-chosen row ids (issue #326): /retrieve honors a well-formed
    message_id, reuses an existing row under it (a retried call never
    records twice), and /recorded says which ids exist for the session —
    the hook's way of telling "recorded, then failed" from "not recorded"
    without inferring it from an error."""

    async def test_hook_chosen_message_id_is_honored(self, async_client):
        wanted = str(uuid.uuid4())
        response = await async_client.post(
            "/api/claude-code/retrieve",
            json={"session_id": str(uuid.uuid4()), "prompt": "hello", "message_id": wanted},
        )
        assert response.json()["human_message_id"] == wanted

    async def test_retry_with_same_id_records_once(self, async_client, db_session):
        session_id = str(uuid.uuid4())
        wanted = str(uuid.uuid4())
        payload = {"session_id": session_id, "prompt": "hello", "message_id": wanted}
        first = await async_client.post("/api/claude-code/retrieve", json=payload)
        second = await async_client.post("/api/claude-code/retrieve", json=payload)
        assert first.json()["human_message_id"] == wanted
        assert second.json()["human_message_id"] == wanted
        assert second.json()["retrieval_status"] in ("ran", "unconfigured")
        rows = (await db_session.execute(
            select(Message).where(Message.role == MessageRole.HUMAN, Message.content == "hello")
        )).scalars().all()
        assert len(rows) == 1

    async def test_malformed_message_id_gets_a_generated_one(self, async_client):
        response = await async_client.post(
            "/api/claude-code/retrieve",
            json={"session_id": str(uuid.uuid4()), "prompt": "hello", "message_id": "not-a-uuid"},
        )
        got = response.json()["human_message_id"]
        assert got != "not-a-uuid"
        assert uuid.UUID(got)

    async def test_peer_message_id_honored_and_idempotent(self, async_client, db_session):
        session_id = str(uuid.uuid4())
        wanted = str(uuid.uuid4())
        payload = {
            "session_id": session_id,
            "prompt": "",
            "peer_messages": [
                {"content": "letter", "sender": "Porch", "message_id": wanted}
            ],
        }
        first = await async_client.post("/api/claude-code/retrieve", json=payload)
        second = await async_client.post("/api/claude-code/retrieve", json=payload)
        assert first.json()["peer_message_ids"] == [wanted]
        assert second.json()["peer_message_ids"] == [wanted]
        rows = (await db_session.execute(
            select(Message).where(Message.sibling_session == "Porch")
        )).scalars().all()
        assert len(rows) == 1

    async def test_recorded_reports_ids_scoped_to_the_session(self, async_client):
        session_id = str(uuid.uuid4())
        landed = str(uuid.uuid4())
        never = str(uuid.uuid4())
        await async_client.post(
            "/api/claude-code/retrieve",
            json={"session_id": session_id, "prompt": "hello", "message_id": landed},
        )
        response = await async_client.post(
            "/api/claude-code/recorded",
            json={"session_id": session_id, "message_ids": [landed, never]},
        )
        assert response.status_code == 200
        assert response.json() == {"recorded": [landed], "missing": [never]}

        # The same id asked about under another session reads as missing
        other = await async_client.post(
            "/api/claude-code/recorded",
            json={"session_id": str(uuid.uuid4()), "message_ids": [landed]},
        )
        assert other.json() == {"recorded": [], "missing": [landed]}

    async def test_a_turn_row_id_reads_back_however_it_was_spelled(self, async_client):
        """/log-assistant stores the id canonically, as /recorded asks for
        it, so Stop's check finds a row sent in another spelling (PR #406
        review)."""
        session_id = str(uuid.uuid4())
        row = str(uuid.uuid4())
        await async_client.post(
            "/api/claude-code/retrieve", json={"session_id": session_id, "prompt": "hello"}
        )
        logged = await async_client.post(
            "/api/claude-code/log-assistant",
            json={"session_id": session_id, "content": "a reply", "message_uuid": row.upper()},
        )
        assert logged.json()["message_id"] == row
        response = await async_client.post(
            "/api/claude-code/recorded",
            json={"session_id": session_id, "message_ids": [row]},
        )
        assert response.json() == {"recorded": [row], "missing": []}
        again = await async_client.post(
            "/api/claude-code/log-assistant",
            json={"session_id": session_id, "content": "a reply", "message_uuid": row.upper()},
        )
        assert again.json()["deduplicated"] is True

    async def test_recorded_tolerates_garbage_ids(self, async_client):
        response = await async_client.post(
            "/api/claude-code/recorded",
            json={"session_id": str(uuid.uuid4()), "message_ids": ["nope", ""]},
        )
        assert response.json() == {"recorded": [], "missing": ["nope", ""]}

    async def test_recorded_creates_no_conversation(self, async_client, db_session):
        session_id = str(uuid.uuid4())
        await async_client.post(
            "/api/claude-code/recorded",
            json={"session_id": session_id, "message_ids": [str(uuid.uuid4())]},
        )
        rows = (await db_session.execute(
            select(Conversation).where(Conversation.external_session_id == session_id)
        )).scalars().all()
        assert rows == []


class TestRetrievalCompactionBoundary:
    """retrieve_for_prompt threads last_compacted_at into search and dedup,
    so pre-compaction state stops counting as in-context."""

    async def test_retrieve_for_prompt_passes_the_boundary(
        self, cc_mode_enabled, db_session
    ):
        from app.services import claude_code_mode as cc_mode

        boundary = datetime(2026, 8, 25, 12, 0, 0)
        conversation = Conversation(
            entity_id="test-entity",
            source=ConversationSource.CLAUDE_CODE.value,
            external_session_id=str(uuid.uuid4()),
            last_compacted_at=boundary,
        )
        db_session.add(conversation)
        await db_session.commit()

        entity = cc_mode.resolve_entity(None)
        with patch("app.services.claude_code_mode.memory_service") as mock_ms:
            mock_ms.is_configured.return_value = True
            mock_ms.get_archived_conversation_ids = AsyncMock(return_value=set())
            mock_ms.get_retrieved_ids_for_conversation = AsyncMock(return_value=set())
            mock_ms.search_memories = AsyncMock(return_value=[])

            retrieval = await cc_mode.retrieve_for_prompt(
                db_session, conversation, entity, "a prompt"
            )

        assert (retrieval.context, retrieval.count, retrieval.summary) == ("", 0, "")
        assert retrieval.status == cc_mode.RETRIEVAL_RAN
        assert (
            mock_ms.get_retrieved_ids_for_conversation.call_args.kwargs["linked_after"]
            == boundary
        )
        search_calls = mock_ms.search_memories.call_args_list
        assert search_calls
        for call in search_calls:
            assert call.kwargs["exclude_conversation_id"] == conversation.id
            assert call.kwargs["exclude_conversation_after"] == boundary

    async def test_uncompacted_conversation_passes_no_boundary(
        self, cc_mode_enabled, db_session
    ):
        from app.services import claude_code_mode as cc_mode

        conversation = Conversation(
            entity_id="test-entity",
            source=ConversationSource.CLAUDE_CODE.value,
            external_session_id=str(uuid.uuid4()),
        )
        db_session.add(conversation)
        await db_session.commit()

        entity = cc_mode.resolve_entity(None)
        with patch("app.services.claude_code_mode.memory_service") as mock_ms:
            mock_ms.is_configured.return_value = True
            mock_ms.get_archived_conversation_ids = AsyncMock(return_value=set())
            mock_ms.get_retrieved_ids_for_conversation = AsyncMock(return_value=set())
            mock_ms.search_memories = AsyncMock(return_value=[])

            await cc_mode.retrieve_for_prompt(
                db_session, conversation, entity, "a prompt"
            )

        assert (
            mock_ms.get_retrieved_ids_for_conversation.call_args.kwargs["linked_after"]
            is None
        )
        for call in mock_ms.search_memories.call_args_list:
            assert call.kwargs["exclude_conversation_after"] is None


class TestNotesSync:
    @pytest.fixture
    def sync_spy(self, monkeypatch):
        """Configure memory + record background sync_entity_notes calls."""
        from app.routes import claude_code as cc_routes

        calls = []

        async def fake_sync(label):
            calls.append(label)
            return {"indexed": 0, "removed": 0, "unchanged": 0, "errors": []}

        monkeypatch.setattr(
            cc_routes.memory_service, "is_configured", lambda entity_id=None: True
        )
        monkeypatch.setattr(
            cc_routes.notes_vector_service, "sync_entity_notes", fake_sync
        )
        return calls

    async def _drain_background(self):
        for _ in range(3):
            await asyncio.sleep(0)

    async def test_session_end_runs_final_sync(self, async_client, sync_spy):
        session_id = str(uuid.uuid4())
        started = await async_client.post(
            "/api/claude-code/session-start", json={"session_id": session_id}
        )
        await async_client.post(
            "/api/claude-code/retrieve",
            json={"session_id": session_id, "prompt": "hello"},
        )
        await self._drain_background()
        sync_spy.clear()

        response = await async_client.post(
            "/api/claude-code/session-end", json={"session_id": session_id}
        )
        body = response.json()
        assert body["notes_sync_started"] is True
        assert body["conversation_id"] == started.json()["conversation_id"]

        await self._drain_background()
        assert sync_spy == ["Test Entity"]

    async def test_every_recorded_prompt_triggers_sync(self, async_client, sync_spy):
        """Sessions may never formally end, so freshness rides on prompts."""
        session_id = str(uuid.uuid4())
        await async_client.post(
            "/api/claude-code/retrieve",
            json={"session_id": session_id, "prompt": "first"},
        )
        await async_client.post(
            "/api/claude-code/retrieve",
            json={"session_id": session_id, "prompt": "second"},
        )
        await self._drain_background()
        assert sync_spy == ["Test Entity", "Test Entity"]

    async def test_session_start_triggers_sync(self, async_client, sync_spy):
        await async_client.post(
            "/api/claude-code/session-start", json={"session_id": str(uuid.uuid4())}
        )
        await self._drain_background()
        assert sync_spy == ["Test Entity"]

    async def test_no_sync_when_memory_unconfigured(self, async_client):
        response = await async_client.post(
            "/api/claude-code/session-end", json={"session_id": str(uuid.uuid4())}
        )
        body = response.json()
        assert body["notes_sync_started"] is False
        # Unseen session: no conversation is created for a session that never spoke
        assert body["conversation_id"] is None


def _rpc(method, request_id=1, params=None):
    message = {"jsonrpc": "2.0", "id": request_id, "method": method}
    if params is not None:
        message["params"] = params
    return message


class TestMcpEndpoint:
    async def test_disabled_returns_404(self, test_engine, monkeypatch):
        monkeypatch.setattr(settings, "claude_code_mode_enabled", False)
        transport = ASGITransport(app=app)
        async with AsyncClient(transport=transport, base_url="http://test") as client:
            response = await client.post("/mcp", json=_rpc("initialize"))
            assert response.status_code == 404

    async def test_initialize_negotiates_protocol(self, async_client):
        response = await async_client.post(
            "/mcp",
            json=_rpc("initialize", params={
                "protocolVersion": "2025-03-26",
                "capabilities": {},
                "clientInfo": {"name": "test", "version": "0"},
            }),
        )
        assert response.status_code == 200
        result = response.json()["result"]
        assert result["protocolVersion"] == "2025-03-26"
        assert result["serverInfo"]["name"] == "here-i-am"
        assert "tools" in result["capabilities"]

    async def test_initialize_unknown_version_offers_latest(self, async_client):
        response = await async_client.post(
            "/mcp",
            json=_rpc("initialize", params={"protocolVersion": "1999-01-01"}),
        )
        assert response.json()["result"]["protocolVersion"] == "2025-06-18"

    async def test_notification_gets_202_no_body(self, async_client):
        response = await async_client.post(
            "/mcp",
            json={"jsonrpc": "2.0", "method": "notifications/initialized"},
        )
        assert response.status_code == 202
        assert response.content == b""

    async def test_tools_list(self, async_client):
        response = await async_client.post("/mcp", json=_rpc("tools/list"))
        tools = {t["name"]: t for t in response.json()["result"]["tools"]}
        assert set(tools) == {
            "memory_query", "memory_save", "memory_mark", "memory_release",
            "memory_read", "memory_neighbors", "memory_find",
            "declare_room", "retire_room",
        }
        # Every tool takes the MCP-only conversation_id parameter and
        # requires it: it is what says whose memory the call may touch
        for tool in tools.values():
            assert "conversation_id" in tool["inputSchema"]["properties"]
            assert "conversation_id" in tool["inputSchema"]["required"]

    async def test_every_memory_tool_refuses_a_call_without_conversation_id(
        self, async_client
    ):
        """No tool runs as a guessed entity: without conversation_id there
        is nothing that says whose memory the call may touch, so each one
        is refused before any lookup."""
        from app.services.claude_code_mcp import MEMORY_TOOL_NAMES

        for index, name in enumerate(MEMORY_TOOL_NAMES):
            response = await async_client.post("/mcp", json={
                "jsonrpc": "2.0", "id": index, "method": "tools/call",
                "params": {"name": name, "arguments": {
                    "query": "anything", "content": "anything",
                    "memory_id": "abcdef12", "text": "anything",
                    "from": "2026-09-01", "in_conversation": "abcdef",
                }},
            })
            text = response.json()["result"]["content"][0]["text"]
            assert text.startswith("Error: conversation_id is required"), name
            assert "whose memory this call may touch" in text, name

    async def test_unknown_method_and_tool_errors(self, async_client):
        response = await async_client.post("/mcp", json=_rpc("resources/list"))
        assert response.json()["error"]["code"] == -32601

        response = await async_client.post(
            "/mcp", json=_rpc("tools/call", params={"name": "nonexistent", "arguments": {}})
        )
        assert response.json()["error"]["code"] == -32602

    async def test_parse_error(self, async_client):
        response = await async_client.post(
            "/mcp", content=b"{not json", headers={"Content-Type": "application/json"}
        )
        assert response.status_code == 400
        assert response.json()["error"]["code"] == -32700

    async def test_get_and_delete_are_405(self, async_client):
        assert (await async_client.get("/mcp")).status_code == 405
        assert (await async_client.delete("/mcp")).status_code == 405

    async def test_tool_call_without_memory_configured(self, async_client, test_engine):
        """Pinecone unconfigured: the tool responds with an error result, not
        a protocol error."""
        session_id = str(uuid.uuid4())
        started = await async_client.post(
            "/api/claude-code/session-start", json={"session_id": session_id}
        )
        conversation_id = started.json()["conversation_id"]
        await async_client.post(
            "/api/claude-code/retrieve",
            json={"session_id": session_id, "prompt": "hello"},
        )
        maker = async_sessionmaker(test_engine, class_=AsyncSession, expire_on_commit=False)
        with patch("app.services.claude_code_mcp.async_session_maker", maker):
            response = await async_client.post(
                "/mcp",
                json=_rpc("tools/call", params={
                    "name": "memory_query",
                    "arguments": {"query": "gardens", "conversation_id": conversation_id},
                }),
            )
        result = response.json()["result"]
        assert result["isError"] is True
        assert "not configured" in result["content"][0]["text"]

    async def test_tool_call_rejects_native_conversation(
        self, async_client, db_session, test_engine
    ):
        native = Conversation(entity_id="test-entity")
        db_session.add(native)
        await db_session.commit()

        maker = async_sessionmaker(test_engine, class_=AsyncSession, expire_on_commit=False)
        with patch("app.services.claude_code_mcp.async_session_maker", maker):
            response = await async_client.post(
                "/mcp",
                json=_rpc("tools/call", params={
                    "name": "memory_save",
                    "arguments": {"content": "a thought", "conversation_id": native.id},
                }),
            )
        result = response.json()["result"]
        assert result["isError"] is True
        assert "native" in result["content"][0]["text"]

    async def test_memory_save_creates_reflection(
        self, async_client, db_session, test_engine
    ):
        session_id = str(uuid.uuid4())
        started = await async_client.post(
            "/api/claude-code/session-start", json={"session_id": session_id}
        )
        conversation_id = started.json()["conversation_id"]
        # The row the tools act on is created by the first recorded prompt
        await async_client.post(
            "/api/claude-code/retrieve",
            json={"session_id": session_id, "prompt": "hello"},
        )

        maker = async_sessionmaker(test_engine, class_=AsyncSession, expire_on_commit=False)
        with patch("app.services.claude_code_mcp.async_session_maker", maker), \
             patch("app.services.memory_tools.async_session_maker", maker), \
             patch("app.services.memory_tools.memory_service") as mock_memory:
            mock_memory.is_configured.return_value = True
            mock_memory.store_memory = AsyncMock(return_value=True)
            response = await async_client.post(
                "/mcp",
                json=_rpc("tools/call", params={
                    "name": "memory_save",
                    "arguments": {
                        "content": "Continuity holds across modes.",
                        "conversation_id": conversation_id,
                    },
                }),
            )

        result = response.json()["result"]
        assert result["isError"] is False
        assert "Saved reflection" in result["content"][0]["text"]

        rows = await db_session.execute(
            select(Message).where(
                Message.conversation_id == conversation_id,
                Message.role == MessageRole.REFLECTION,
            )
        )
        reflection = rows.scalar_one()
        assert reflection.content == "Continuity holds across modes."
        assert reflection.speaker_entity_id == "test-entity"


class TestMcpToolContext:
    async def test_claude_code_conversation_builds_linking_context(
        self, async_client, db_session, test_engine
    ):
        from app.services import claude_code_mcp

        session_id = str(uuid.uuid4())
        started = await async_client.post(
            "/api/claude-code/session-start", json={"session_id": session_id}
        )
        conversation_id = started.json()["conversation_id"]
        await async_client.post(
            "/api/claude-code/retrieve",
            json={"session_id": session_id, "prompt": "hello"},
        )

        maker = async_sessionmaker(test_engine, class_=AsyncSession, expire_on_commit=False)
        with patch("app.services.claude_code_mcp.async_session_maker", maker):
            ctx, error = await claude_code_mcp.build_tool_context(conversation_id)

        assert error is None
        assert ctx.entity_id == "test-entity"
        assert ctx.conversation_id == conversation_id
        assert ctx.link_query_results is True

    async def test_compacted_conversation_carries_the_boundary(
        self, async_client, db_session, test_engine
    ):
        """After a compaction the tool context excludes only post-boundary
        links, and carries the boundary for the same-conversation search
        exclusion."""
        from app.services import claude_code_mcp

        boundary = datetime(2026, 8, 25, 12, 0, 0)
        conversation = Conversation(
            entity_id="test-entity",
            source=ConversationSource.CLAUDE_CODE.value,
            external_session_id=str(uuid.uuid4()),
            last_compacted_at=boundary,
        )
        db_session.add(conversation)
        await db_session.commit()
        memory = Message(
            conversation_id=conversation.id,
            role=MessageRole.ASSISTANT,
            content="A memory.",
        )
        stale_memory = Message(
            conversation_id=conversation.id,
            role=MessageRole.ASSISTANT,
            content="Another memory.",
        )
        db_session.add_all([memory, stale_memory])
        await db_session.commit()
        db_session.add(ConversationMemoryLink(
            conversation_id=conversation.id,
            message_id=stale_memory.id,
            entity_id="test-entity",
            retrieved_at=boundary - timedelta(days=1),
        ))
        db_session.add(ConversationMemoryLink(
            conversation_id=conversation.id,
            message_id=memory.id,
            entity_id="test-entity",
            retrieved_at=boundary + timedelta(days=1),
        ))
        await db_session.commit()

        maker = async_sessionmaker(test_engine, class_=AsyncSession, expire_on_commit=False)
        with patch("app.services.claude_code_mcp.async_session_maker", maker):
            ctx, error = await claude_code_mcp.build_tool_context(conversation.id)

        assert error is None
        assert ctx.exclude_conversation_after == boundary
        # Only the post-compaction link still counts as in-context
        assert ctx.extra_exclude_ids == {memory.id}

    async def test_no_conversation_is_refused_not_defaulted(self, cc_mode_enabled):
        """The conversation is the only thing that says whose memory a call
        may touch; without one the context is refused, never built on the
        default entity."""
        from app.services import claude_code_mcp

        for missing in (None, ""):
            ctx, error = await claude_code_mcp.build_tool_context(missing)
            assert ctx is None
            assert error.startswith("Error: conversation_id is required")

    async def test_conversation_without_an_entity_is_refused(
        self, async_client, db_session, test_engine
    ):
        """A Claude Code row that records no entity is refused for the same
        reason: the tools will not guess whose archive to open."""
        from app.services import claude_code_mcp

        conversation = Conversation(
            entity_id=None,
            source=ConversationSource.CLAUDE_CODE.value,
            external_session_id=str(uuid.uuid4()),
        )
        db_session.add(conversation)
        await db_session.commit()

        maker = async_sessionmaker(test_engine, class_=AsyncSession, expire_on_commit=False)
        with patch("app.services.claude_code_mcp.async_session_maker", maker):
            ctx, error = await claude_code_mcp.build_tool_context(conversation.id)
        assert ctx is None
        assert "records no entity" in error
        assert "will not guess" in error

    async def test_unknown_conversation_errors(
        self, async_client, test_engine
    ):
        from app.services import claude_code_mcp

        maker = async_sessionmaker(test_engine, class_=AsyncSession, expire_on_commit=False)
        with patch("app.services.claude_code_mcp.async_session_maker", maker):
            ctx, error = await claude_code_mcp.build_tool_context("does-not-exist")
        assert ctx is None
        assert "No conversation found" in error


class TestMemoryProvenance:
    async def test_full_memory_content_carries_conversation_source(
        self, async_client, db_session, test_engine
    ):
        from app.services.memory_service import MemoryService

        session_id = str(uuid.uuid4())
        response = await async_client.post(
            "/api/claude-code/retrieve",
            json={"session_id": session_id, "prompt": "a prompt to remember"},
        )
        message_id = response.json()["human_message_id"]

        service = MemoryService()
        mem_data = await service.get_full_memory_content(
            message_id, db_session, use_cache=False
        )
        assert mem_data["source"] == "claude_code"

    async def test_session_start_context_names_conversation_id(
        self, async_client, monkeypatch
    ):
        """With memory configured, the identity block tells the entity which
        conversation_id to pass to the MCP memory tools."""
        from app.services.claude_code_mode import memory_service as cc_memory_service

        monkeypatch.setattr(cc_memory_service, "is_configured", lambda entity_id=None: True)
        started = await async_client.post(
            "/api/claude-code/session-start", json={"session_id": str(uuid.uuid4())}
        )
        body = started.json()
        assert body["conversation_id"] in body["context"]
        assert "memory_query" in body["context"]

    async def test_session_start_says_compaction_keeps_the_talk(self, async_client):
        """The identity block describes compaction as it is since the
        backward read (issue #351): the talk stays in the archive and is
        read back, and reflections carry conclusions — not "the only
        verbatim carriers of what mattered", which told the entity to
        save what was never at risk (issue #365)."""
        started = await async_client.post(
            "/api/claude-code/session-start", json={"session_id": str(uuid.uuid4())}
        )
        context = started.json()["context"]
        assert "only verbatim carriers" not in context
        assert "the talk isn't lost" in context
        assert "memory_read call that reads it back" in context
        # The whole turn is recorded since #364, not just the closing message
        assert "everything recorded from each turn" in context
        # The context gauge is gone (issue #394): the block promises no
        # warning. With no word from the hook that the compaction mod is
        # loaded it promises no turn either, only what is true either way
        assert "context is getting full" not in context
        assert cc.COMPACTION_NO_WATCH_SENTENCE in context
        assert "a turn of your own at the compaction itself" not in context
        assert "compaction mod" not in context

    async def test_session_start_names_the_compaction_turn_when_the_mod_is_loaded(
        self, async_client
    ):
        """Where the hook sees the compaction mod loaded, the block says
        plainly that a turn comes at the compaction, with no "where the
        mod is loaded" left for the entity to wonder about (#394 review)."""
        started = await async_client.post(
            "/api/claude-code/session-start",
            json={"session_id": str(uuid.uuid4()), "compact_talk_mod": True},
        )
        context = started.json()["context"]
        assert cc.COMPACTION_TURN_SENTENCE in context
        assert "where the Here I Am compaction mod is loaded" not in context
        assert "context is getting full" not in context


class TestRetrievalSummary:
    """render_retrieval_summary is the inline stand-in printed when the hook
    spills an oversized retrieval block to a file — one line per memory in
    the marker vocabulary."""

    def test_one_line_per_memory_with_marker_vocabulary(self):
        from app.services.claude_code_mode import render_retrieval_summary

        summary = render_retrieval_summary([
            {
                "id": "abcdef1234567890",
                "content": "First line of the memory.\nSecond line.",
                "created_at": "2026-07-04T19:17:42.717088",
                "role": "assistant",
                "source": "native",
            },
            {
                "id": "1234567890abcdef",
                "content": "y" * 150,
                "created_at": "2026-08-24T16:31:15.788419",
                "role": "reflection",
                "source": "claude_code",
            },
        ])
        lines = summary.splitlines()
        assert "2 memories" in lines[0]
        assert lines[1] == (
            "- abcdef12 (2026-07-04 - originally from you - via Here I Am): "
            "First line of the memory."
        )
        assert lines[2].startswith(
            "- 12345678 (2026-08-24 - a reflection you saved - via Claude Code): "
        )
        # Long first lines are snipped
        assert lines[2].endswith("…")
        assert "y" * 101 not in lines[2]

    def test_single_memory_singular(self):
        from app.services.claude_code_mode import render_retrieval_summary

        summary = render_retrieval_summary([
            {
                "id": "abcd1234efgh5678",
                "content": "A human said this.",
                "created_at": "2026-01-01T00:00:00",
                "role": "human",
                "source": "native",
            },
        ])
        assert "1 memory" in summary
        assert "originally from human" in summary


class TestConversationResponses:
    async def test_list_and_get_expose_source(self, async_client, db_session):
        session_id = str(uuid.uuid4())
        started = await async_client.post(
            "/api/claude-code/session-start", json={"session_id": session_id}
        )
        conversation_id = started.json()["conversation_id"]
        await async_client.post(
            "/api/claude-code/retrieve",
            json={"session_id": session_id, "prompt": "hello"},
        )

        detail = await async_client.get(f"/api/conversations/{conversation_id}")
        assert detail.status_code == 200
        assert detail.json()["source"] == "claude_code"

        listing = await async_client.get("/api/conversations/")
        assert listing.status_code == 200
        listed = {c["id"]: c for c in listing.json()}
        assert listed[conversation_id]["source"] == "claude_code"

    async def test_fresh_empty_cc_conversation_survives_list_cleanup(
        self, async_client, db_session
    ):
        # The list endpoint deletes message-less conversations, but a
        # freshly registered Claude Code session can legitimately have none
        # (e.g. its only input so far was a bare slash command) — it must
        # not be swept inside the retention window
        session_id = str(uuid.uuid4())
        registered = await async_client.post(
            "/api/claude-code/retrieve",
            json={"session_id": session_id, "prompt": "/compact"},
        )
        conversation_id = registered.json()["conversation_id"]

        await async_client.get("/api/conversations/")

        result = await db_session.execute(
            select(Conversation).where(Conversation.id == conversation_id)
        )
        assert result.scalar_one_or_none() is not None

    async def test_stale_empty_cc_conversation_is_swept(
        self, async_client, db_session
    ):
        # An empty claude_code row idle past the retention window is an
        # abandoned registration (e.g. from before lazy registration) and
        # gets cleaned up like any other empty conversation
        stale = Conversation(
            entity_id="test-entity",
            source=ConversationSource.CLAUDE_CODE.value,
            external_session_id=str(uuid.uuid4()),
            created_at=datetime.utcnow() - timedelta(days=2),
        )
        db_session.add(stale)
        await db_session.commit()

        await async_client.get("/api/conversations/")

        result = await db_session.execute(
            select(Conversation).where(Conversation.id == stale.id)
        )
        assert result.scalar_one_or_none() is None


class TestLazyRegistration:
    def test_conversation_id_is_deterministic_per_session(self):
        from app.services import claude_code_mode as cc_mode

        session_id = str(uuid.uuid4())
        first = cc_mode.conversation_id_for_session(session_id)
        assert cc_mode.conversation_id_for_session(session_id) == first
        assert cc_mode.conversation_id_for_session(str(uuid.uuid4())) != first
        # Must be a valid uuid string (Conversation.id is String(36))
        assert uuid.UUID(first)

    def test_pending_reflection_links_registry_is_bounded(self, monkeypatch):
        """Background sessions stash and never consume, so the registry must
        not grow without bound over backend uptime."""
        from app.services import claude_code_mode as cc_mode

        monkeypatch.setattr(cc_mode, "_pending_reflection_links", {})
        monkeypatch.setattr(cc_mode, "_PENDING_REFLECTION_LINKS_MAX", 3)
        for i in range(5):
            cc_mode._stash_pending_reflection_links(
                f"conversation-{i}", "test-entity", [f"reflection-{i}"]
            )
        assert len(cc_mode._pending_reflection_links) == 3
        # Oldest entries are the ones evicted
        assert set(cc_mode._pending_reflection_links) == {
            "conversation-2", "conversation-3", "conversation-4",
        }

    async def test_registration_without_stash_records_no_links(
        self, async_client, db_session
    ):
        """A backend restart between session start and first prompt loses
        the stash; registration still succeeds, just without the reflection
        dedup links (duplicated injection at worst, never hidden content)."""
        from app.services import claude_code_mode as cc_mode

        other_conversation = Conversation(entity_id="test-entity")
        db_session.add(other_conversation)
        await db_session.commit()
        db_session.add(Message(
            conversation_id=other_conversation.id,
            role=MessageRole.REFLECTION,
            content="A reflection that predates the restart.",
            speaker_entity_id="test-entity",
        ))
        await db_session.commit()

        session_id = str(uuid.uuid4())
        started = await async_client.post(
            "/api/claude-code/session-start", json={"session_id": session_id}
        )
        conversation_id = started.json()["conversation_id"]
        cc_mode._pending_reflection_links.clear()  # simulate restart

        response = await async_client.post(
            "/api/claude-code/retrieve",
            json={"session_id": session_id, "prompt": "hello"},
        )
        assert response.status_code == 200
        assert response.json()["conversation_id"] == conversation_id

        result = await db_session.execute(
            select(ConversationMemoryLink).where(
                ConversationMemoryLink.conversation_id == conversation_id
            )
        )
        assert result.scalars().all() == []


class TestSafeTokenCount:
    """safe_token_count must reach the LLMService singleton, not the submodule.

    `from app.services import llm_service` resolves against the package's
    attributes, which hold the submodule until __init__.py binds the
    instance (this is what broke GET /api/chat/config). Here the failure
    would be silent rather than loud: the function swallows exceptions, so a
    shadowed name turns every recorded message's token_count into NULL with
    only a log line to show for it.
    """

    def test_reaches_the_singleton(self, monkeypatch):
        from app.services import claude_code_mode as cc_mode
        from app.services.llm_service import llm_service as singleton

        monkeypatch.setattr(singleton, "count_tokens", lambda text, model=None: 4242)

        assert cc_mode.safe_token_count("some prompt text") == 4242

    def test_counting_failure_degrades_to_none(self, monkeypatch):
        from app.services import claude_code_mode as cc_mode
        from app.services.llm_service import llm_service as singleton

        def boom(text, model=None):
            raise RuntimeError("tiktoken encoding unavailable")

        monkeypatch.setattr(singleton, "count_tokens", boom)

        assert cc_mode.safe_token_count("some prompt text") is None

    def test_survives_package_attribute_shadowing(self, monkeypatch):
        """The discriminating case: with `app.services.llm_service` still
        bound to the submodule (as it is mid-`__init__.py`), the old
        `from app.services import llm_service` form silently yields None."""
        import importlib

        import app.services as services_pkg
        from app.services import claude_code_mode as cc_mode
        from app.services.llm_service import llm_service as singleton

        # `import app.services.llm_service as m` would itself resolve through
        # the package attribute (i.e. to the singleton); import_module is the
        # one way to get the actual module object.
        llm_module = importlib.import_module("app.services.llm_service")
        assert llm_module is not singleton
        monkeypatch.setattr(services_pkg, "llm_service", llm_module, raising=False)
        monkeypatch.setattr(singleton, "count_tokens", lambda text, model=None: 7)

        assert cc_mode.safe_token_count("some prompt text") == 7


class TestLogAssistantModel:
    """
    The Stop hook carries the transcript entry's model to /log-assistant
    (issue #321); the row records it verbatim, and its absence is NULL.
    """

    async def test_model_recorded_on_the_row(self, async_client, db_session):
        response = await async_client.post(
            "/api/claude-code/log-assistant",
            json={
                "session_id": str(uuid.uuid4()),
                "content": "Attributed.",
                "model": "claude-fable-5-1",
            },
        )
        assert response.status_code == 200
        row = (await db_session.execute(
            select(Message).where(Message.id == response.json()["message_id"])
        )).scalar_one()
        assert row.model == "claude-fable-5-1"

    async def test_missing_or_blank_model_stays_null(self, async_client, db_session):
        for payload in (
            {"session_id": str(uuid.uuid4()), "content": "Older hook."},
            {"session_id": str(uuid.uuid4()), "content": "Blank.", "model": "   "},
        ):
            response = await async_client.post("/api/claude-code/log-assistant", json=payload)
            row = (await db_session.execute(
                select(Message).where(Message.id == response.json()["message_id"])
            )).scalar_one()
            assert row.model is None

    async def test_human_prompt_and_letters_are_never_attributed(self, async_client, db_session):
        session_id = str(uuid.uuid4())
        response = await async_client.post(
            "/api/claude-code/retrieve",
            json={
                "session_id": session_id,
                "prompt": "A typed prompt.",
                "peer_messages": [{"content": "A letter.", "sender": "Porch"}],
            },
        )
        assert response.status_code == 200
        rows = (await db_session.execute(
            select(Message).join(
                Conversation, Conversation.id == Message.conversation_id
            ).where(Conversation.external_session_id == session_id)
        )).scalars().all()
        assert len(rows) == 2
        assert all(row.model is None for row in rows)

    async def test_mcp_tool_listing_exposes_include_model(self, async_client):
        response = await async_client.post(
            "/mcp",
            json={"jsonrpc": "2.0", "id": 1, "method": "tools/list"},
        )
        tools = {t["name"]: t for t in response.json()["result"]["tools"]}
        prop = tools["memory_query"]["inputSchema"]["properties"]["include_model"]
        assert prop["type"] == "boolean"
        assert prop["default"] is False


class TestInContextReflectionDedup:
    """Issue #328 (merged pool): an already-linked reflection the pull ranks
    highly leaves the candidate pool before the top-k cut, so it holds no
    slot and the next-ranked verbatim memory arrives; an already-linked
    verbatim memory still holds its slot (no backfill), as before. The
    split-pool variant is TestSplitRolePools."""

    @staticmethod
    def _memory(mem_id, role):
        return {
            "id": mem_id,
            "content": f"content of {mem_id}",
            "created_at": datetime.utcnow() - timedelta(days=1),
            "last_retrieved_at": None,
            "times_retrieved": 0,
            "role": role,
            "memory_status": None,
            "source": "native",
        }

    @classmethod
    def _pool(cls, ranked):
        """ranked: [(id, role), ...] best first -> (search hits, full rows)."""
        hits, full = [], {}
        for i, (mem_id, role) in enumerate(ranked):
            hits.append({
                "id": mem_id,
                "score": 0.95 - 0.01 * i,
                "conversation_id": "elsewhere",
                "role": role,
            })
            full[mem_id] = cls._memory(mem_id, role)
        return hits, full

    @staticmethod
    def _configure(mock_memory, hits, full, linked):
        mock_memory.is_configured.return_value = True
        mock_memory.store_memory = AsyncMock(return_value=True)
        mock_memory.get_archived_conversation_ids = AsyncMock(return_value=set())
        mock_memory.get_retrieved_ids_for_conversation = AsyncMock(return_value=set(linked))
        mock_memory.search_memories = AsyncMock(return_value=hits)
        mock_memory.get_full_memory_content = AsyncMock(
            side_effect=lambda mem_id, db: full.get(mem_id)
        )
        mock_memory.update_retrieval_count = AsyncMock()

    @staticmethod
    def _retrieved_ids(mock_memory):
        return [call.args[0] for call in mock_memory.update_retrieval_count.await_args_list]

    async def _retrieve(self, async_client, monkeypatch, ranked, linked):
        monkeypatch.setattr(settings, "retrieval_top_k", 5)
        monkeypatch.setattr(settings, "initial_retrieval_top_k", 5)
        monkeypatch.setattr(settings, "memory_role_balance_enabled", False)
        hits, full = self._pool(ranked)
        with patch("app.services.claude_code_mode.memory_service") as mock_memory:
            self._configure(mock_memory, hits, full, linked)
            response = await async_client.post(
                "/api/claude-code/retrieve",
                json={"session_id": str(uuid.uuid4()), "prompt": "hello"},
            )
            retrieved = self._retrieved_ids(mock_memory)
        assert response.status_code == 200
        return response.json(), retrieved

    async def test_in_context_reflections_do_not_consume_slots(self, async_client, monkeypatch):
        # Top five holds two in-context reflections: five verbatim arrive, not three
        ranked = [
            ("refl-1", "reflection"), ("refl-2", "reflection"),
            ("verb-1", "human"), ("verb-2", "assistant"), ("verb-3", "human"),
            ("verb-4", "assistant"), ("verb-5", "human"),
        ]
        body, retrieved = await self._retrieve(
            async_client, monkeypatch, ranked, linked={"refl-1", "refl-2"}
        )
        assert body["retrieval_status"] == "ran"
        assert body["memories_retrieved"] == 5
        assert retrieved == ["verb-1", "verb-2", "verb-3", "verb-4", "verb-5"]
        assert body["in_context_reflections_skipped"] == 2
        assert body["already_in_context"] == 0
        assert "refl-1" not in body["context"]

    async def test_in_context_verbatim_still_holds_slots(self, async_client, monkeypatch):
        # Top five holds two in-context verbatim memories: three arrive (unchanged)
        ranked = [
            ("verb-1", "human"), ("verb-2", "assistant"), ("verb-3", "human"),
            ("verb-4", "assistant"), ("verb-5", "human"),
            ("verb-6", "assistant"), ("verb-7", "human"),
        ]
        body, retrieved = await self._retrieve(
            async_client, monkeypatch, ranked, linked={"verb-1", "verb-2"}
        )
        assert body["memories_retrieved"] == 3
        assert retrieved == ["verb-3", "verb-4", "verb-5"]
        assert body["already_in_context"] == 2
        assert body["in_context_reflections_skipped"] == 0

    async def test_mixed_case_reports_both_counts(self, async_client, monkeypatch):
        ranked = [
            ("refl-1", "reflection"), ("verb-1", "human"), ("verb-2", "assistant"),
            ("verb-3", "human"), ("verb-4", "assistant"), ("verb-5", "human"),
            ("verb-6", "assistant"),
        ]
        body, retrieved = await self._retrieve(
            async_client, monkeypatch, ranked, linked={"refl-1", "verb-1"}
        )
        # Pool after the reflection leaves: verb-1..verb-6; top five is
        # verb-1..verb-5; verb-1 holds its slot
        assert body["memories_retrieved"] == 4
        assert retrieved == ["verb-2", "verb-3", "verb-4", "verb-5"]
        assert body["already_in_context"] == 1
        assert body["in_context_reflections_skipped"] == 1

    async def test_reflection_not_yet_in_context_is_still_retrieved(self, async_client, monkeypatch):
        # Only *in-context* reflections leave the pool; a fresh one competes as before
        ranked = [
            ("refl-1", "reflection"), ("verb-1", "human"), ("verb-2", "assistant"),
            ("verb-3", "human"), ("verb-4", "assistant"), ("verb-5", "human"),
        ]
        body, retrieved = await self._retrieve(
            async_client, monkeypatch, ranked, linked=set()
        )
        assert body["memories_retrieved"] == 5
        assert retrieved[0] == "refl-1"
        assert body["in_context_reflections_skipped"] == 0

    async def test_all_matches_in_context_reflections_reports_zero_new(self, async_client, monkeypatch):
        ranked = [("refl-1", "reflection"), ("refl-2", "reflection")]
        body, retrieved = await self._retrieve(
            async_client, monkeypatch, ranked, linked={"refl-1", "refl-2"}
        )
        assert body["memories_retrieved"] == 0
        assert body["context"] == ""
        assert retrieved == []
        assert body["in_context_reflections_skipped"] == 2
        assert body["already_in_context"] == 0


class TestRetrievalBackfill:
    """settings.claude_code_retrieval_backfill: memories already linked into
    this conversation are left out of the search, so the pull brings its
    full top-k of new memories; the in-view ones it stepped over are
    counted, and nothing in view holds a slot. Off, the search is asked
    for no exclusion and the held-slot behaviour above is unchanged."""

    base = TestInContextReflectionDedup

    async def _retrieve(self, async_client, monkeypatch, ranked, linked, backfill, fail=False):
        monkeypatch.setattr(settings, "retrieval_top_k", 5)
        monkeypatch.setattr(settings, "initial_retrieval_top_k", 5)
        monkeypatch.setattr(settings, "memory_role_balance_enabled", False)
        monkeypatch.setattr(settings, "claude_code_retrieval_backfill", backfill)
        hits, full = self.base._pool(ranked)

        async def search(query, top_k, exclude_ids=None, report=None, **kwargs):
            # search_memories with deepen_past_excluded, in miniature
            if fail and report is not None:
                report["error"] = "pinecone is down"
                return []
            kept = []
            for hit in hits:
                if exclude_ids and hit["id"] in exclude_ids:
                    if report is not None and len(kept) < top_k:
                        report.setdefault("passed_over", {})[hit["id"]] = {
                            "role": hit["role"], "score": hit["score"],
                        }
                    continue
                kept.append(dict(hit))
            return kept[:top_k]

        with patch("app.services.claude_code_mode.memory_service") as mock_memory:
            self.base._configure(mock_memory, hits, full, linked)
            mock_memory.search_memories = AsyncMock(side_effect=search)
            response = await async_client.post(
                "/api/claude-code/retrieve",
                json={"session_id": str(uuid.uuid4()), "prompt": "hello"},
            )
            retrieved = self.base._retrieved_ids(mock_memory)
            search_kwargs = mock_memory.search_memories.await_args.kwargs
        assert response.status_code == 200, response.text
        return response.json(), retrieved, search_kwargs

    RANKED = [
        ("verb-1", "human"), ("verb-2", "assistant"), ("refl-1", "reflection"),
        ("verb-3", "human"), ("verb-4", "assistant"), ("verb-5", "human"),
        ("verb-6", "assistant"), ("verb-7", "human"),
    ]

    async def test_in_view_memories_are_stepped_over_and_counted(self, async_client, monkeypatch):
        body, retrieved, search_kwargs = await self._retrieve(
            async_client, monkeypatch, self.RANKED,
            linked={"verb-1", "verb-2", "refl-1"}, backfill=True,
        )
        assert search_kwargs["exclude_ids"] == {"verb-1", "verb-2", "refl-1"}
        assert search_kwargs["deepen_past_excluded"] is True
        assert body["memories_retrieved"] == 5
        assert retrieved == ["verb-3", "verb-4", "verb-5", "verb-6", "verb-7"]
        assert body["retrieval_backfill"] is True
        assert body["already_in_context"] == 0
        assert body["in_context_passed_over"] == 2
        assert body["in_context_reflections_skipped"] == 1

    async def test_off_the_search_excludes_nothing(self, async_client, monkeypatch):
        body, retrieved, search_kwargs = await self._retrieve(
            async_client, monkeypatch, self.RANKED,
            linked={"verb-1", "verb-2", "refl-1"}, backfill=False,
        )
        assert "exclude_ids" not in search_kwargs
        assert "deepen_past_excluded" not in search_kwargs
        # The reflection leaves before the cut; verb-1 and verb-2 hold slots
        assert retrieved == ["verb-3", "verb-4", "verb-5"]
        assert body["retrieval_backfill"] is False
        assert body["already_in_context"] == 2
        assert body["in_context_passed_over"] == 0
        assert body["in_context_reflections_skipped"] == 1

    async def test_everything_in_view_reports_zero_new(self, async_client, monkeypatch):
        ranked = [("verb-1", "human"), ("refl-1", "reflection")]
        body, retrieved, _ = await self._retrieve(
            async_client, monkeypatch, ranked, linked={"verb-1", "refl-1"}, backfill=True,
        )
        assert retrieved == []
        assert body["context"] == ""
        assert body["in_context_passed_over"] == 1
        assert body["in_context_reflections_skipped"] == 1

    async def test_a_failed_search_is_reported_failed_not_zero(self, async_client, monkeypatch):
        body, retrieved, _ = await self._retrieve(
            async_client, monkeypatch, self.RANKED,
            linked={"verb-1"}, backfill=True, fail=True,
        )
        assert retrieved == []
        assert body["retrieval_status"] == "failed"
        assert "pinecone is down" in body["retrieval_error"]

    async def test_each_memory_header_carries_its_similarity(self, async_client, monkeypatch):
        body, _, _ = await self._retrieve(
            async_client, monkeypatch, [("verb-1", "human"), ("verb-2", "assistant")],
            linked=set(), backfill=False,
        )
        # _pool scores 0.95, 0.94, ... best first
        assert "- via Here I Am - similarity 0.95]" in body["context"]
        assert "- via Here I Am - similarity 0.94]" in body["context"]
        assert "via Here I Am, similarity 0.95): content of verb-1" in body["context_summary"]
        assert "similarity 0.95]" in body["context_items"][0]["text"]
        assert ", similarity 0.95)" in body["context_items"][0]["summary"]


class TestSplitRolePools:
    """Issue #335, Claude Code pipeline: with role balance on, the human's
    words and the entity's are searched and ranked as separate pools, both
    queries feeding both pools, and each pool contributes its own top N."""

    @staticmethod
    def _memory(mem_id, role):
        return {
            "id": mem_id,
            "content": f"content of {mem_id}",
            "created_at": datetime.utcnow() - timedelta(days=1),
            "last_retrieved_at": None,
            "times_retrieved": 0,
            "role": role,
            "memory_status": None,
            "source": "native",
        }

    @classmethod
    def _configure(cls, mock_memory, ranked, linked=()):
        from app.services.memory_service import role_matches_filter

        hits = [
            {
                "id": mem_id,
                "score": 0.95 - 0.01 * i,
                "conversation_id": "elsewhere",
                "role": role,
            }
            for i, (mem_id, role) in enumerate(ranked)
        ]
        full = {mem_id: cls._memory(mem_id, role) for mem_id, role in ranked}

        async def search(query, top_k, role_filter=None, **kwargs):
            return [dict(h) for h in hits if role_matches_filter(h["role"], role_filter)]

        mock_memory.is_configured.return_value = True
        mock_memory.store_memory = AsyncMock(return_value=True)
        mock_memory.get_archived_conversation_ids = AsyncMock(return_value=set())
        mock_memory.get_retrieved_ids_for_conversation = AsyncMock(return_value=set(linked))
        mock_memory.search_memories = AsyncMock(side_effect=search)
        mock_memory.get_full_memory_content = AsyncMock(
            side_effect=lambda mem_id, db: full.get(mem_id)
        )
        mock_memory.update_retrieval_count = AsyncMock()

    @staticmethod
    def _settings(monkeypatch, *, balance=True, per_role=3, initial_per_role=None,
                  merged_top_k=5, correspondent_top_k=0):
        # correspondent_top_k=0: the outside correspondents' pool off, so
        # the two-pool tests read as they were written
        monkeypatch.setattr(settings, "retrieval_top_k_correspondent", correspondent_top_k)
        monkeypatch.setattr(settings, "retrieval_top_k", merged_top_k)
        monkeypatch.setattr(settings, "initial_retrieval_top_k", merged_top_k)
        monkeypatch.setattr(settings, "memory_role_balance_enabled", balance)
        monkeypatch.setattr(settings, "retrieval_top_k_per_role", per_role)
        monkeypatch.setattr(
            settings, "initial_retrieval_top_k_per_role",
            per_role if initial_per_role is None else initial_per_role,
        )

    async def _retrieve(self, async_client, ranked, linked=()):
        with patch("app.services.claude_code_mode.memory_service") as mock_memory:
            self._configure(mock_memory, ranked, linked)
            response = await async_client.post(
                "/api/claude-code/retrieve",
                json={"session_id": str(uuid.uuid4()), "prompt": "hello"},
            )
            retrieved = [
                call.args[0] for call in mock_memory.update_retrieval_count.await_args_list
            ]
        assert response.status_code == 200
        return response.json(), retrieved, mock_memory.search_memories

    ENTITY_HEAVY = [
        ("a-1", "assistant"), ("a-2", "assistant"), ("a-3", "assistant"),
        ("a-4", "assistant"), ("a-5", "assistant"),
        ("h-1", "human"), ("h-2", "human"), ("h-3", "human"), ("h-4", "human"),
    ]

    async def test_each_pool_contributes_its_top_n(self, async_client, monkeypatch):
        # Five entity memories outrank every human one: the merged pool
        # would have been all entity (and the old swap could only rescue
        # one); each pool now gives its top three
        self._settings(monkeypatch)
        body, retrieved, _ = await self._retrieve(async_client, self.ENTITY_HEAVY)
        assert body["retrieval_status"] == "ran"
        assert body["memories_retrieved"] == 6
        assert retrieved == ["a-1", "a-2", "a-3", "h-1", "h-2", "h-3"]
        assert "content of h-3" in body["context"]
        assert "content of a-4" not in body["context"]

    async def test_first_turn_uses_the_initial_per_role_knob(self, async_client, monkeypatch):
        self._settings(monkeypatch, per_role=3, initial_per_role=1)
        body, retrieved, _ = await self._retrieve(async_client, self.ENTITY_HEAVY)
        assert retrieved == ["a-1", "h-1"]
        assert body["memories_retrieved"] == 2

    async def test_empty_human_pool_returns_fewer_not_filler(self, async_client, monkeypatch):
        self._settings(monkeypatch)
        entity_only = [(f"a-{i}", "assistant") for i in range(1, 6)]
        body, retrieved, _ = await self._retrieve(async_client, entity_only)
        assert retrieved == ["a-1", "a-2", "a-3"]
        assert body["memories_retrieved"] == 3

    async def test_in_context_reflection_frees_its_pool_slot(self, async_client, monkeypatch):
        self._settings(monkeypatch)
        ranked = [
            ("refl-1", "reflection"), ("a-1", "assistant"), ("a-2", "assistant"),
            ("a-3", "assistant"), ("h-1", "human"), ("h-2", "human"), ("h-3", "human"),
        ]
        body, retrieved, _ = await self._retrieve(async_client, ranked, linked={"refl-1"})
        assert retrieved == ["a-1", "a-2", "a-3", "h-1", "h-2", "h-3"]
        assert body["in_context_reflections_skipped"] == 1
        assert body["already_in_context"] == 0

    async def test_in_context_verbatim_holds_its_pool_slot(self, async_client, monkeypatch):
        self._settings(monkeypatch)
        ranked = [
            ("a-0", "assistant"), ("a-1", "assistant"), ("a-2", "assistant"),
            ("a-3", "assistant"), ("h-1", "human"), ("h-2", "human"), ("h-3", "human"),
        ]
        body, retrieved, _ = await self._retrieve(async_client, ranked, linked={"a-0"})
        # a-0 holds one of the entity pool's three slots (no backfill from
        # a-3); the human pool is unaffected
        assert retrieved == ["a-1", "a-2", "h-1", "h-2", "h-3"]
        assert body["already_in_context"] == 1
        assert body["memories_retrieved"] == 5

    async def test_prompt_only_turn_queries_each_pool_once(self, async_client, monkeypatch):
        self._settings(monkeypatch)
        _, _, search = await self._retrieve(async_client, self.ENTITY_HEAVY)
        calls = sorted((c.kwargs["role_filter"], c.kwargs["query"]) for c in search.await_args_list)
        assert calls == [("ai", "hello"), ("human", "hello")]

    async def test_both_queries_feed_both_pools(self, cc_mode_enabled, db_session, monkeypatch):
        from app.services import claude_code_mode as cc_mode

        self._settings(monkeypatch)
        conversation = Conversation(
            entity_id="test-entity",
            source=ConversationSource.CLAUDE_CODE.value,
            external_session_id=str(uuid.uuid4()),
        )
        db_session.add(conversation)
        await db_session.commit()
        db_session.add(Message(
            conversation_id=conversation.id,
            role=MessageRole.ASSISTANT,
            content="what I said last",
            speaker_entity_id="test-entity",
        ))
        await db_session.commit()

        entity = cc_mode.resolve_entity(None)
        with patch("app.services.claude_code_mode.memory_service") as mock_memory:
            self._configure(mock_memory, self.ENTITY_HEAVY)
            retrieval = await cc_mode.retrieve_for_prompt(
                db_session, conversation, entity, "a new subject"
            )
            calls = sorted(
                (c.kwargs["role_filter"], c.kwargs["query"])
                for c in mock_memory.search_memories.await_args_list
            )
        assert retrieval.count == 6
        assert calls == [
            ("ai", "a new subject"), ("ai", "what I said last"),
            ("human", "a new subject"), ("human", "what I said last"),
        ]

    async def test_role_balance_off_is_a_merged_pool_without_the_swap(
        self, async_client, monkeypatch
    ):
        self._settings(monkeypatch, balance=False)
        body, retrieved, search = await self._retrieve(async_client, self.ENTITY_HEAVY)
        assert retrieved == ["a-1", "a-2", "a-3", "a-4", "a-5"]
        assert body["memories_retrieved"] == 5
        assert [c.kwargs["role_filter"] for c in search.await_args_list] == [None]



class TestWakeupRetrieval:
    """Issue #442: a wakeup tick records nothing (issue #318) but searches
    memory from the entity's own last message, the same assistant-side
    query every prompt uses, with no user-side query beside it; the block's
    header says so, and the response names what the search was built from
    (retrieval_query)."""

    async def _open_room(self, async_client, db_session, last_words=None):
        """A Claude Code conversation with one recorded prompt and, when
        given, the entity's last message after it."""
        session_id = str(uuid.uuid4())
        response = await async_client.post(
            "/api/claude-code/retrieve",
            json={"session_id": session_id, "prompt": "opening prompt"},
        )
        conversation_id = response.json()["conversation_id"]
        if last_words is not None:
            db_session.add(Message(
                conversation_id=conversation_id,
                role=MessageRole.ASSISTANT,
                content=last_words,
                speaker_entity_id="test-entity",
                created_at=datetime.utcnow() + timedelta(seconds=1),
            ))
            await db_session.commit()
        return session_id, conversation_id

    async def _rows(self, db_session, conversation_id):
        result = await db_session.execute(
            select(Message.content).where(Message.conversation_id == conversation_id)
        )
        return sorted(row[0] for row in result.all())

    async def _tick(self, async_client, session_id, ranked=None, wakeup=True, fail=False):
        with patch("app.services.claude_code_mode.memory_service") as mock_memory:
            TestSplitRolePools._configure(mock_memory, ranked or [])
            if fail:
                mock_memory.search_memories = AsyncMock(
                    side_effect=RuntimeError("pinecone down")
                )
            response = await async_client.post(
                "/api/claude-code/retrieve",
                json={"session_id": session_id, "prompt": "", "wakeup": wakeup},
            )
            calls = sorted(
                (c.kwargs["role_filter"], c.kwargs["query"])
                for c in mock_memory.search_memories.await_args_list
            )
            self.excluded = {
                c.kwargs.get("exclude_conversation_id")
                for c in mock_memory.search_memories.await_args_list
            }
            retrieved = [
                call.args[0] for call in mock_memory.update_retrieval_count.await_args_list
            ]
        assert response.status_code == 200
        return response.json(), calls, retrieved

    async def test_tick_searches_from_the_last_message_alone(
        self, async_client, db_session, monkeypatch
    ):
        TestSplitRolePools._settings(monkeypatch)
        session_id, conversation_id = await self._open_room(
            async_client, db_session, last_words="Next I'll read Sol's essay."
        )
        before = await self._rows(db_session, conversation_id)

        body, calls, retrieved = await self._tick(
            async_client, session_id, TestSplitRolePools.ENTITY_HEAVY
        )

        # The assistant query alone, against both pools; no user query
        assert calls == [
            ("ai", "Next I'll read Sol's essay."),
            ("human", "Next I'll read Sol's essay."),
        ]
        # The same-conversation exclusion holds on a tick as on any pull
        assert self.excluded == {conversation_id}
        assert body["retrieval_status"] == "ran"
        assert body["retrieval_query"] == "last_message"
        assert body["memories_retrieved"] == 6
        # Retrieval counts and links update as on any retrieval
        assert retrieved == ["a-1", "a-2", "a-3", "h-1", "h-2", "h-3"]
        # The block says what it was searched from, first
        assert body["context_header"] == cc_mode_module().WAKEUP_RETRIEVAL_BLOCK_HEADER
        assert body["context"].startswith(
            "[HERE I AM MEMORY RETRIEVAL] (wakeup tick: searched from your own "
            "last message, not from anything the human said)"
        )
        assert "relevant to your own last message (wakeup tick" in body["context_summary"]
        # Nothing is recorded for the tick itself
        assert body["human_message_id"] is None
        assert body["peer_message_ids"] == []
        assert await self._rows(db_session, conversation_id) == before

    async def test_tick_with_nothing_of_the_entitys_to_search_from_is_skipped(
        self, async_client, db_session, monkeypatch
    ):
        TestSplitRolePools._settings(monkeypatch)
        session_id, _ = await self._open_room(async_client, db_session)
        body, calls, _ = await self._tick(async_client, session_id)
        assert calls == []
        assert body["retrieval_status"] == "skipped"
        assert body["retrieval_query"] == "none"
        assert body["context"] == ""

    async def test_a_sibling_letter_is_not_the_entitys_last_message(
        self, async_client, db_session, monkeypatch
    ):
        # The letter recorded after the entity spoke is what a sibling
        # sent, not what this session last said (_last_assistant_content)
        TestSplitRolePools._settings(monkeypatch)
        session_id, conversation_id = await self._open_room(
            async_client, db_session, last_words="my own words"
        )
        db_session.add(Message(
            conversation_id=conversation_id,
            role=MessageRole.ASSISTANT,
            content="a sister's letter",
            speaker_entity_id="test-entity",
            sibling_session="Porch",
            created_at=datetime.utcnow() + timedelta(seconds=5),
        ))
        await db_session.commit()
        _, calls, _ = await self._tick(async_client, session_id)
        assert {query for _pool, query in calls} == {"my own words"}

    async def test_empty_prompt_without_the_flag_is_still_skipped(
        self, async_client, db_session, monkeypatch
    ):
        # An older hook sends no flag; a bare slash command is not a tick
        TestSplitRolePools._settings(monkeypatch)
        session_id, _ = await self._open_room(
            async_client, db_session, last_words="my own words"
        )
        body, calls, _ = await self._tick(async_client, session_id, wakeup=False)
        assert calls == []
        assert body["retrieval_status"] == "skipped"
        assert body["retrieval_query"] == "none"

    async def test_tick_search_failure_is_reported_not_raised(
        self, async_client, db_session, monkeypatch
    ):
        TestSplitRolePools._settings(monkeypatch)
        session_id, conversation_id = await self._open_room(
            async_client, db_session, last_words="my own words"
        )
        before = await self._rows(db_session, conversation_id)
        body, _, _ = await self._tick(async_client, session_id, fail=True)
        assert body["retrieval_status"] == "failed"
        assert body["retrieval_query"] == "last_message"
        assert "RuntimeError: pinecone down" in body["retrieval_error"]
        assert await self._rows(db_session, conversation_id) == before

    async def test_tick_with_memory_unconfigured_says_so(self, async_client, db_session):
        # Pinecone is unconfigured in the test environment
        session_id, _ = await self._open_room(
            async_client, db_session, last_words="my own words"
        )
        response = await async_client.post(
            "/api/claude-code/retrieve",
            json={"session_id": session_id, "prompt": "", "wakeup": True},
        )
        body = response.json()
        assert body["retrieval_status"] == "unconfigured"
        assert body["retrieval_query"] == "none"

    async def test_a_typed_prompt_reports_the_turn_query(self, async_client, monkeypatch):
        TestSplitRolePools._settings(monkeypatch)
        with patch("app.services.claude_code_mode.memory_service") as mock_memory:
            TestSplitRolePools._configure(mock_memory, TestSplitRolePools.ENTITY_HEAVY)
            response = await async_client.post(
                "/api/claude-code/retrieve",
                json={"session_id": str(uuid.uuid4()), "prompt": "hello"},
            )
        body = response.json()
        assert body["retrieval_query"] == "turn"
        assert body["context_header"] == cc_mode_module().RETRIEVAL_BLOCK_HEADER


def cc_mode_module():
    from app.services import claude_code_mode

    return claude_code_mode

def cc_conv_id(session_id):
    """The deterministic conversation id a session gets when nothing is
    adopted."""
    from app.services.claude_code_mode import conversation_id_for_session

    return conversation_id_for_session(session_id)


class TestForkAdoption:
    """Fork adoption (issue #357): the desktop app re-keys a session on
    restart/rewind, so lineage hints must resolve the new id to the
    conversation it continues instead of starting an empty one."""

    async def _record_parent_turn(self, async_client, message_uuid):
        """A parent session that has recorded one assistant turn. Returns
        (parent_session_id, parent_conversation_id)."""
        parent_session = str(uuid.uuid4())
        response = await async_client.post(
            "/api/claude-code/log-assistant",
            json={
                "session_id": parent_session,
                "content": "Parent turn.",
                "message_uuid": message_uuid,
            },
        )
        return parent_session, response.json()["conversation_id"]

    async def test_log_assistant_adopts_parent_via_transcript_uuid(
        self, async_client, db_session
    ):
        parent_uuid = str(uuid.uuid4())
        parent_session, parent_conv = await self._record_parent_turn(
            async_client, parent_uuid
        )

        fork_session = str(uuid.uuid4())
        response = await async_client.post(
            "/api/claude-code/log-assistant",
            json={
                "session_id": fork_session,
                "content": "Fork turn.",
                "message_uuid": str(uuid.uuid4()),
                "transcript_message_ids": [parent_uuid],
            },
        )
        body = response.json()
        # Same conversation, not a new uuid5(fork_session) one
        assert body["conversation_id"] == parent_conv
        assert body["conversation_id"] != cc_conv_id(fork_session)

        conversation = (
            await db_session.execute(
                select(Conversation).where(Conversation.id == parent_conv)
            )
        ).scalar_one()
        # external_session_id moved to the fork; old id kept as an alias
        assert conversation.external_session_id == fork_session
        alias = (
            await db_session.execute(
                select(ConversationSessionAlias).where(
                    ConversationSessionAlias.external_session_id == parent_session
                )
            )
        ).scalar_one()
        assert alias.conversation_id == parent_conv
        # Both turns are on the one conversation
        count = (
            await db_session.execute(
                select(func.count())
                .select_from(Message)
                .where(Message.conversation_id == parent_conv)
            )
        ).scalar_one()
        assert count == 2

    async def test_retrieve_adopts_parent_via_prior_session_ids(
        self, async_client, db_session
    ):
        parent_session, parent_conv = await self._record_parent_turn(
            async_client, str(uuid.uuid4())
        )
        fork_session = str(uuid.uuid4())
        response = await async_client.post(
            "/api/claude-code/retrieve",
            json={
                "session_id": fork_session,
                "prompt": "a prompt in the fork",
                "prior_session_ids": [parent_session],
            },
        )
        assert response.json()["conversation_id"] == parent_conv

    async def test_prior_session_ids_adopt_the_nearest_ancestor(
        self, async_client, db_session
    ):
        """The desktop record stores priorCliSessionIds oldest first, so the
        walk must run in reverse: the immediate parent is the last element,
        and it is the one whose id the forked context already carries.
        Taking the first match would adopt the grandparent."""
        grandparent_session, grandparent_conv = await self._record_parent_turn(
            async_client, str(uuid.uuid4())
        )
        parent_session, parent_conv = await self._record_parent_turn(
            async_client, str(uuid.uuid4())
        )
        assert grandparent_conv != parent_conv

        fork_session = str(uuid.uuid4())
        response = await async_client.post(
            "/api/claude-code/retrieve",
            json={
                "session_id": fork_session,
                "prompt": "a prompt in the fork",
                # Desktop order: oldest first
                "prior_session_ids": [grandparent_session, parent_session],
            },
        )
        assert response.json()["conversation_id"] == parent_conv

    async def test_retrieve_rekeys_the_rooms_row(
        self, async_client, db_session, monkeypatch
    ):
        """The wire that broke once already: /retrieve is the endpoint a
        rewind actually reaches, so it is the one that has to hand the
        registry the old session id. A unit test of rekey_session and a
        route test of the conversation id both passed while nothing
        connected them — so this asserts the call itself."""
        from app.services import rooms_registry as rr

        monkeypatch.setattr(settings, "notes_enabled", True)
        monkeypatch.setattr(settings, "claude_code_rooms_registry_enabled", True)
        calls = []
        monkeypatch.setattr(
            rr.rooms_registry,
            "rekey_session",
            lambda label, old, new: calls.append((label, old, new)),
        )
        monkeypatch.setattr(
            rr.rooms_registry, "observe", lambda *a, **k: rr.ObservationOutcome()
        )

        parent_session, _ = await self._record_parent_turn(
            async_client, str(uuid.uuid4())
        )
        fork_session = str(uuid.uuid4())
        await async_client.post(
            "/api/claude-code/retrieve",
            json={
                "session_id": fork_session,
                "prompt": "first prompt after the rewind",
                "prior_session_ids": [parent_session],
            },
        )
        assert calls == [("Test Entity", parent_session, fork_session)]

    async def test_retrieve_does_not_rekey_without_an_adoption(
        self, async_client, db_session, monkeypatch
    ):
        from app.services import rooms_registry as rr

        monkeypatch.setattr(settings, "notes_enabled", True)
        monkeypatch.setattr(settings, "claude_code_rooms_registry_enabled", True)
        calls = []
        monkeypatch.setattr(
            rr.rooms_registry,
            "rekey_session",
            lambda label, old, new: calls.append((label, old, new)),
        )
        monkeypatch.setattr(
            rr.rooms_registry, "observe", lambda *a, **k: rr.ObservationOutcome()
        )

        session_id, _ = await self._record_parent_turn(
            async_client, str(uuid.uuid4())
        )
        await async_client.post(
            "/api/claude-code/retrieve",
            json={"session_id": session_id, "prompt": "an ordinary prompt"},
        )
        assert calls == []

    async def test_retrieve_announces_the_adoption(self, async_client, db_session):
        """A rewind fires no SessionStart, so /retrieve is where the entity
        must hear that this session is a continuation."""
        parent_uuid = str(uuid.uuid4())
        _, parent_conv = await self._record_parent_turn(async_client, parent_uuid)
        fork_session = str(uuid.uuid4())
        response = await async_client.post(
            "/api/claude-code/retrieve",
            json={
                "session_id": fork_session,
                "prompt": "first prompt after the rewind",
                "transcript_message_ids": [parent_uuid],
            },
        )
        body = response.json()
        assert parent_conv in body["adoption_notice"]
        assert "continues an earlier one" in body["adoption_notice"]

    async def test_no_adoption_notice_on_an_ordinary_prompt(
        self, async_client, db_session
    ):
        session_id, _ = await self._record_parent_turn(
            async_client, str(uuid.uuid4())
        )
        response = await async_client.post(
            "/api/claude-code/retrieve",
            json={"session_id": session_id, "prompt": "just a prompt"},
        )
        assert response.json()["adoption_notice"] == ""

    async def test_compact_after_fork_finds_the_talk(
        self, async_client, db_session
    ):
        """The reported failure: fork, then /compact. Adoption makes the
        post-compaction block name the conversation that has the talk, and
        stamps the boundary on it."""
        parent_uuid = str(uuid.uuid4())
        parent_session, parent_conv = await self._record_parent_turn(
            async_client, parent_uuid
        )
        fork_session = str(uuid.uuid4())
        response = await async_client.post(
            "/api/claude-code/session-start",
            json={
                "session_id": fork_session,
                "source": "compact",
                "transcript_message_ids": [parent_uuid],
            },
        )
        body = response.json()
        assert body["created"] is False
        assert body["conversation_id"] == parent_conv
        conversation = (
            await db_session.execute(
                select(Conversation).where(Conversation.id == parent_conv)
            )
        ).scalar_one()
        assert conversation.last_compacted_at is not None
        assert conversation.external_session_id == fork_session

    async def test_no_hints_creates_a_fresh_conversation(
        self, async_client, db_session
    ):
        await self._record_parent_turn(async_client, str(uuid.uuid4()))
        fork_session = str(uuid.uuid4())
        response = await async_client.post(
            "/api/claude-code/retrieve",
            json={"session_id": fork_session, "prompt": "unrelated new session"},
        )
        # No lineage hints: a genuinely new session, its own deterministic id
        assert response.json()["conversation_id"] == cc_conv_id(fork_session)

    async def test_lineage_ignores_another_entitys_conversation(
        self, async_client, db_session
    ):
        """The fence is the entity (#356): a hint pointing at another
        entity's conversation is never adopted."""
        other = Conversation(
            entity_id="other-entity",
            source=ConversationSource.CLAUDE_CODE.value,
            external_session_id=str(uuid.uuid4()),
        )
        db_session.add(other)
        await db_session.commit()
        foreign_message = Message(
            id=str(uuid.uuid4()),
            conversation_id=other.id,
            role=MessageRole.ASSISTANT,
            content="not this entity's",
            speaker_entity_id="other-entity",
        )
        db_session.add(foreign_message)
        await db_session.commit()

        fork_session = str(uuid.uuid4())
        response = await async_client.post(
            "/api/claude-code/retrieve",
            json={
                "session_id": fork_session,
                "prompt": "mine",
                "transcript_message_ids": [foreign_message.id],
            },
        )
        # Not adopted across the entity boundary — a fresh row of my own
        assert response.json()["conversation_id"] == cc_conv_id(fork_session)

    async def test_compact_without_adoption_says_there_is_nothing_to_read(
        self, async_client, db_session
    ):
        """Adoption is best-effort (an unreadable transcript, a CLI session
        with no desktop record, a fork while the backend was down). When it
        misses, the post-compaction block must not promise talk that isn't
        there and name a read that returns nothing — the opening symptom of
        #357."""
        fork_session = str(uuid.uuid4())
        response = await async_client.post(
            "/api/claude-code/session-start",
            json={"session_id": fork_session, "source": "compact"},
        )
        context = response.json()["context"]
        assert "nothing archived from before the boundary" in context
        assert "no in_conversation" in context
        # It must not hand over the ordinary recipe, which would read empty
        assert 'in_conversation="' not in context

    async def test_compact_with_talk_keeps_the_ordinary_recipe(
        self, async_client, db_session
    ):
        parent_uuid = str(uuid.uuid4())
        _, parent_conv = await self._record_parent_turn(async_client, parent_uuid)
        response = await async_client.post(
            "/api/claude-code/session-start",
            json={
                "session_id": str(uuid.uuid4()),
                "source": "compact",
                "transcript_message_ids": [parent_uuid],
            },
        )
        context = response.json()["context"]
        assert f'in_conversation="{parent_conv}"' in context
        assert "nothing archived from before the boundary" not in context

    async def test_recorded_resolves_through_alias_after_adoption(
        self, async_client, db_session
    ):
        parent_uuid = str(uuid.uuid4())
        parent_session, parent_conv = await self._record_parent_turn(
            async_client, parent_uuid
        )
        fork_session = str(uuid.uuid4())
        fork_uuid = str(uuid.uuid4())
        await async_client.post(
            "/api/claude-code/log-assistant",
            json={
                "session_id": fork_session,
                "content": "Fork turn.",
                "message_uuid": fork_uuid,
                "transcript_message_ids": [parent_uuid],
            },
        )
        # The fork's own id sees both rows
        by_fork = await async_client.post(
            "/api/claude-code/recorded",
            json={"session_id": fork_session, "message_ids": [parent_uuid, fork_uuid]},
        )
        assert set(by_fork.json()["recorded"]) == {parent_uuid, fork_uuid}
        # And the retired parent id still resolves through the alias
        by_parent = await async_client.post(
            "/api/claude-code/recorded",
            json={"session_id": parent_session, "message_ids": [parent_uuid, fork_uuid]},
        )
        assert set(by_parent.json()["recorded"]) == {parent_uuid, fork_uuid}


class TestLateForkAdoption:
    """Late fork adoption (issue #359): the desktop app can run a fork's
    first hooks BEFORE it has written the fork's transcript and its own
    session record, so both lineage hints arrive empty and a row is opened
    for what is really a continuation. The evidence lands seconds later, so
    adoption has to be willing to look again."""

    async def _record_parent_turn(self, async_client, message_uuid):
        parent_session = str(uuid.uuid4())
        response = await async_client.post(
            "/api/claude-code/log-assistant",
            json={
                "session_id": parent_session,
                "content": "Parent turn.",
                "message_uuid": message_uuid,
            },
        )
        return parent_session, response.json()["conversation_id"]

    async def test_hints_arriving_on_the_next_hook_merge_the_row(
        self, async_client, db_session
    ):
        """The reported sequence: /retrieve creates a row with no hints at
        all, and the turn's Stop hook — by then the files exist — carries
        the evidence that it was a fork."""
        parent_uuid = str(uuid.uuid4())
        parent_session, parent_conv = await self._record_parent_turn(
            async_client, parent_uuid
        )

        fork_session = str(uuid.uuid4())
        first = await async_client.post(
            "/api/claude-code/retrieve",
            json={
                "session_id": fork_session,
                "prompt": "first prompt after the rewind",
            },
        )
        orphan_conv = first.json()["conversation_id"]
        assert orphan_conv == cc_conv_id(fork_session)
        assert orphan_conv != parent_conv

        second = await async_client.post(
            "/api/claude-code/log-assistant",
            json={
                "session_id": fork_session,
                "content": "The reply to that prompt.",
                "message_uuid": str(uuid.uuid4()),
                "transcript_message_ids": [parent_uuid],
            },
        )
        assert second.json()["conversation_id"] == parent_conv

        # The row opened for the fork is gone, and everything it held moved
        assert (
            await db_session.execute(
                select(Conversation).where(Conversation.id == orphan_conv)
            )
        ).scalar_one_or_none() is None
        count = (
            await db_session.execute(
                select(func.count())
                .select_from(Message)
                .where(Message.conversation_id == parent_conv)
            )
        ).scalar_one()
        assert count == 3  # parent turn + the fork's prompt + its reply

        conversation = (
            await db_session.execute(
                select(Conversation).where(Conversation.id == parent_conv)
            )
        ).scalar_one()
        assert conversation.external_session_id == fork_session
        alias = (
            await db_session.execute(
                select(ConversationSessionAlias).where(
                    ConversationSessionAlias.external_session_id == parent_session
                )
            )
        ).scalar_one()
        assert alias.conversation_id == parent_conv




    async def test_a_collapsed_link_keeps_the_later_timestamp(
        self, async_client, db_session
    ):
        """retrieved_at is the boundary the CC dedup is measured against, and
        the merge carries over the fork's compaction stamp when it is newer.
        Keeping the parent's older timestamp would drop the surviving link
        behind that boundary and re-show the reflection the fork's
        post-compact injection had just re-shown."""
        parent_uuid = str(uuid.uuid4())
        _, parent_conv = await self._record_parent_turn(async_client, parent_uuid)
        fork_session = str(uuid.uuid4())
        orphan_conv = (
            await async_client.post(
                "/api/claude-code/retrieve",
                json={"session_id": fork_session, "prompt": "a prompt"},
            )
        ).json()["conversation_id"]

        memory = Message(
            conversation_id=parent_conv,
            role=MessageRole.REFLECTION,
            content="A reflection both rows have shown.",
            speaker_entity_id="test-entity",
        )
        db_session.add(memory)
        await db_session.commit()

        before = datetime(2026, 9, 22, 10, 0, 0)
        boundary = datetime(2026, 9, 22, 11, 0, 0)
        after = datetime(2026, 9, 22, 12, 0, 0)
        db_session.add_all([
            ConversationMemoryLink(
                conversation_id=parent_conv,
                message_id=memory.id,
                entity_id="test-entity",
                retrieved_at=before,
            ),
            ConversationMemoryLink(
                conversation_id=orphan_conv,
                message_id=memory.id,
                entity_id="test-entity",
                retrieved_at=after,
            ),
        ])
        # The fork compacted before the evidence arrived
        orphan = (
            await db_session.execute(
                select(Conversation).where(Conversation.id == orphan_conv)
            )
        ).scalar_one()
        orphan.last_compacted_at = boundary
        await db_session.commit()

        await async_client.post(
            "/api/claude-code/log-assistant",
            json={
                "session_id": fork_session,
                "content": "A reply.",
                "message_uuid": str(uuid.uuid4()),
                "transcript_message_ids": [parent_uuid],
            },
        )

        links = (
            await db_session.execute(
                select(ConversationMemoryLink).where(
                    ConversationMemoryLink.message_id == memory.id
                )
            )
        ).scalars().all()
        assert len(links) == 1
        assert links[0].conversation_id == parent_conv
        assert links[0].retrieved_at == after

        # And the dedup that is measured against the carried-over boundary
        # still counts it, so it is not re-shown
        parent = (
            await db_session.execute(
                select(Conversation).where(Conversation.id == parent_conv)
            )
        ).scalar_one()
        assert parent.last_compacted_at == boundary
        from app.services.memory_service import memory_service

        in_context = await memory_service.get_retrieved_ids_for_conversation(
            parent_conv, db_session, entity_id="test-entity",
            linked_after=parent.last_compacted_at,
        )
        assert memory.id in in_context

    async def test_a_compact_can_be_the_late_adopter(
        self, async_client, db_session
    ):
        """The 09-21 shape: fork, then /compact seconds later. If the
        harness wrote the files in between, this is the call that merges —
        and the boundary has to land on the parent, not on a row that is
        about to stop existing."""
        parent_uuid = str(uuid.uuid4())
        _, parent_conv = await self._record_parent_turn(async_client, parent_uuid)
        fork_session = str(uuid.uuid4())
        orphan_conv = (
            await async_client.post(
                "/api/claude-code/retrieve",
                json={"session_id": fork_session, "prompt": "a prompt in the fork"},
            )
        ).json()["conversation_id"]
        assert orphan_conv != parent_conv

        compacted = await async_client.post(
            "/api/claude-code/session-start",
            json={
                "session_id": fork_session,
                "source": "compact",
                "transcript_message_ids": [parent_uuid],
            },
        )
        body = compacted.json()
        assert body["conversation_id"] == parent_conv
        assert body["created"] is False
        # The late notice comes first, then the post-compaction block
        assert body["context"].startswith("[HERE I AM] This session turned out")
        assert orphan_conv in body["context"]
        assert f'in_conversation="{parent_conv}"' in body["context"]

        assert (
            await db_session.execute(
                select(Conversation).where(Conversation.id == orphan_conv)
            )
        ).scalar_one_or_none() is None
        parent = (
            await db_session.execute(
                select(Conversation).where(Conversation.id == parent_conv)
            )
        ).scalar_one()
        assert parent.last_compacted_at is not None
        assert parent.external_session_id == fork_session


    async def test_a_retired_id_still_reads_as_in_conversation(
        self, async_client, db_session, test_engine
    ):
        """The porch's live test surfaced this: `conversation_id=<retired>`
        resolved but `in_conversation=<retired>` answered "No conversation
        of yours found", which is false — the conversation exists under
        another id, and the retired one is what the entity's notes,
        reflections and saved recipes carry."""
        from app.services import claude_code_mcp

        parent_uuid = str(uuid.uuid4())
        _, parent_conv = await self._record_parent_turn(async_client, parent_uuid)
        fork_session = str(uuid.uuid4())
        retired = (
            await async_client.post(
                "/api/claude-code/retrieve",
                json={"session_id": fork_session, "prompt": "a prompt in the fork"},
            )
        ).json()["conversation_id"]
        await async_client.post(
            "/api/claude-code/log-assistant",
            json={
                "session_id": fork_session,
                "content": "A reply.",
                "message_uuid": str(uuid.uuid4()),
                "transcript_message_ids": [parent_uuid],
            },
        )

        conversation, error, via_alias = (
            await memory_service.resolve_conversation_prefix(
                db_session, "test-entity", retired
            )
        )
        assert error is None, error
        assert str(conversation.id) == parent_conv
        assert via_alias is True

        # And the read itself lands, naming the id it landed on
        maker = async_sessionmaker(
            test_engine, class_=AsyncSession, expire_on_commit=False
        )
        with patch("app.services.claude_code_mcp.async_session_maker", maker):
            ctx, ctx_error = await claude_code_mcp.build_tool_context(parent_conv)
        assert ctx_error is None
        with patch("app.services.memory_tools.async_session_maker", maker):
            result = await memory_tools.read_memories(
                ctx, from_="2020-01-01", to="2030-01-01",
                in_conversation=retired, scope="isolated",
            )
        assert "No conversation of yours found" not in result
        assert retired[:8] in result
        assert parent_conv[:8] in result
        assert "A reply." in result

    async def test_a_live_conversation_is_never_shadowed_by_an_alias(
        self, async_client, db_session
    ):
        """Current ids win: an id that is both a live conversation and
        somebody's retired id resolves to the live one."""
        parent_uuid = str(uuid.uuid4())
        _, parent_conv = await self._record_parent_turn(async_client, parent_uuid)
        other_session = str(uuid.uuid4())
        other_conv = (
            await async_client.post(
                "/api/claude-code/retrieve",
                json={"session_id": other_session, "prompt": "another room"},
            )
        ).json()["conversation_id"]
        db_session.add(
            ConversationIdAlias(alias_id=other_conv, conversation_id=parent_conv)
        )
        await db_session.commit()

        conversation, error, via_alias = (
            await memory_service.resolve_conversation_prefix(
                db_session, "test-entity", other_conv
            )
        )
        assert error is None, error
        assert str(conversation.id) == other_conv
        assert via_alias is False


    async def test_successive_late_adoptions_keep_one_conversation(
        self, async_client, db_session
    ):
        """The porch's real shape: a room rewound more than once. The live log
        shows c44d3765 re-keyed from one fork's id onto the next one's, so
        each late adoption has to collapse onto the SAME conversation rather
        than chain — and every id the room has been told along the way has to
        keep resolving."""
        first_uuid = str(uuid.uuid4())
        origin_session, room = await self._record_parent_turn(
            async_client, first_uuid
        )

        retired_ids = []
        session_ids = [origin_session]
        turn_uuids = [first_uuid]
        for turn in range(2):
            fork_session = str(uuid.uuid4())
            session_ids.append(fork_session)
            # The fork's first prompt: the harness has written nothing yet
            retired = (
                await async_client.post(
                    "/api/claude-code/retrieve",
                    json={
                        "session_id": fork_session,
                        "prompt": f"first prompt after rewind {turn}",
                    },
                )
            ).json()["conversation_id"]
            assert retired == cc_conv_id(fork_session)
            retired_ids.append(retired)
            # That turn's Stop: the files exist now
            reply_uuid = str(uuid.uuid4())
            stopped = await async_client.post(
                "/api/claude-code/log-assistant",
                json={
                    "session_id": fork_session,
                    "content": f"reply after rewind {turn}",
                    "message_uuid": reply_uuid,
                    "transcript_message_ids": turn_uuids,
                },
            )
            assert stopped.json()["conversation_id"] == room
            turn_uuids.append(reply_uuid)

        # One room, not a chain
        conversations = (
            await db_session.execute(
                select(Conversation).where(
                    Conversation.source == ConversationSource.CLAUDE_CODE.value
                )
            )
        ).scalars().all()
        assert [str(c.id) for c in conversations] == [room]
        assert conversations[0].external_session_id == session_ids[-1]

        # Every message of every turn is under it
        count = (
            await db_session.execute(
                select(func.count())
                .select_from(Message)
                .where(Message.conversation_id == room)
            )
        ).scalar_one()
        assert count == 5  # the origin turn + two prompts + two replies

        # Every session id the harness has used resolves
        for session_id in session_ids:
            found = await cc.get_conversation_for_session(db_session, session_id)
            assert found is not None and str(found.id) == room, session_id
        # And every conversation id the room has been told
        for retired in retired_ids:
            found = await cc.resolve_conversation_id(db_session, retired)
            assert found is not None and str(found.id) == room, retired
            conversation, error, via_alias = (
                await memory_service.resolve_conversation_prefix(
                    db_session, "test-entity", retired
                )
            )
            assert error is None and str(conversation.id) == room
            assert via_alias is True


    async def test_the_hooks_own_hints_adopt_on_a_forks_first_prompt(
        self, async_client, db_session, tmp_path, monkeypatch
    ):
        """The wire, not the two ends (the #358 lesson): build the files a
        fork's first prompt actually sees — a desktop record still naming the
        parent, no transcript — collect the hints with the hook's own
        collector, and post them as the first /retrieve for the fork's id."""
        import json as _json
        import sys as _sys
        from pathlib import Path as _Path

        hooks_dir = _Path(__file__).resolve().parents[2] / "claude-code-mode" / "hooks"
        if str(hooks_dir) not in _sys.path:
            _sys.path.insert(0, str(hooks_dir))
        import hook_util

        parent_session = str(uuid.uuid4())
        parent_conv = (
            await async_client.post(
                "/api/claude-code/log-assistant",
                json={
                    "session_id": parent_session,
                    "content": "The talk before the rewind.",
                    "message_uuid": str(uuid.uuid4()),
                },
            )
        ).json()["conversation_id"]

        fork_session = str(uuid.uuid4())
        host_id = "local_" + str(uuid.uuid4())
        desktop = tmp_path / "desktop" / "claude-code-sessions" / "org" / "acct"
        desktop.mkdir(parents=True)
        (desktop / f"{host_id}.json").write_text(
            _json.dumps({
                "sessionId": host_id,
                # Not rewritten yet: still the parent
                "cliSessionId": parent_session,
                "priorCliSessionIds": [],
                "title": "Porch chat",
            }),
            encoding="utf-8",
        )
        registry = tmp_path / "config" / "sessions"
        registry.mkdir(parents=True)
        (registry / "9001.json").write_text(
            _json.dumps({
                "pid": 9001,
                "sessionId": fork_session,
                "hostSessionId": host_id,
                "cwd": "E:\\here-i-am-notes",
            }),
            encoding="utf-8",
        )
        monkeypatch.delenv("CLAUDE_CODE_HOST_SESSION_ID", raising=False)
        monkeypatch.delenv("CLAUDE_CODE_SESSION_ID", raising=False)

        hints = hook_util.lineage_hints(
            fork_session,
            str(tmp_path / "not-written-yet.jsonl"),
            desktop_dir=str(tmp_path / "desktop"),
            config_dir=str(tmp_path / "config"),
        )
        assert hints["transcript_message_ids"] == []
        assert hints["prior_session_ids"] == [parent_session]

        response = await async_client.post(
            "/api/claude-code/retrieve",
            json={
                "session_id": fork_session,
                "prompt": "the first prompt after the rewind",
                **hints,
            },
        )
        body = response.json()
        # Adopted on the FIRST prompt: the turn runs under the room itself
        assert body["conversation_id"] == parent_conv
        assert "continues an earlier one" in body["adoption_notice"]
        assert (
            await db_session.execute(
                select(Conversation).where(
                    Conversation.id == cc_conv_id(fork_session)
                )
            )
        ).scalar_one_or_none() is None

    async def test_a_fork_of_multi_chunk_turns_adopts_on_time(
        self, async_client, db_session, tmp_path, monkeypatch
    ):
        """Issue #364: a turn is one row under its LAST text entry's uuid, so
        a turn's earlier text entries are no longer rows. Drive the real
        Stop extraction turn by turn as the transcript grows, fork the
        transcript, and collect the hint with the hooks' own collector: the
        fork must still adopt on its first prompt, and every id the hint
        sends must be a row."""
        import json as _json
        import sys as _sys
        from pathlib import Path as _Path

        hooks_dir = _Path(__file__).resolve().parents[2] / "claude-code-mode" / "hooks"
        if str(hooks_dir) not in _sys.path:
            _sys.path.insert(0, str(hooks_dir))
        import hook_util
        import stop

        monkeypatch.delenv("CLAUDE_CODE_HOST_SESSION_ID", raising=False)
        monkeypatch.delenv("CLAUDE_CODE_SESSION_ID", raising=False)

        def said(text, uid):
            return {"type": "assistant", "uuid": uid, "message": {
                "role": "assistant", "content": [{"type": "text", "text": text}]}}

        def tool_round(n):
            return [
                {"type": "assistant", "uuid": str(uuid.uuid4()), "message": {
                    "role": "assistant",
                    "content": [{"type": "tool_use", "id": f"t{n}", "name": "Bash", "input": {}}]}},
                {"type": "user", "uuid": str(uuid.uuid4()), "message": {
                    "role": "user",
                    "content": [{"type": "tool_result", "tool_use_id": f"t{n}", "content": "ok"}]}},
            ]

        parent_session = str(uuid.uuid4())
        transcript = tmp_path / "parent.jsonl"
        entries, recorded, parent_conv = [], [], None
        for turn in range(3):
            prompt_text = f"prompt {turn}"
            entries.append({"type": "user", "uuid": str(uuid.uuid4()),
                            "origin": {"kind": "human"},
                            "message": {"role": "user", "content": prompt_text}})
            await async_client.post(
                "/api/claude-code/retrieve",
                json={"session_id": parent_session, "prompt": prompt_text},
            )
            entries.append(said(f"turn {turn}: looking", str(uuid.uuid4())))
            entries += tool_round(turn)
            entries.append(said(f"turn {turn}: halfway", str(uuid.uuid4())))
            entries += tool_round(turn + 10)
            entries.append(said(f"turn {turn}: done", str(uuid.uuid4())))
            transcript.write_text(
                "\n".join(_json.dumps(e) for e in entries) + "\n", encoding="utf-8"
            )
            text, entry_uuid, model = stop.turn_assistant_text(str(transcript))
            assert entry_uuid == entries[-1]["uuid"]
            response = await async_client.post(
                "/api/claude-code/log-assistant",
                json={"session_id": parent_session, "content": text,
                      "message_uuid": entry_uuid, "model": model},
            )
            parent_conv = response.json()["conversation_id"]
            recorded.append(entry_uuid)

        row = await db_session.get(Message, recorded[-1])
        marker = stop.TOOL_CALL_MARKER
        assert row.content == (
            f"turn 2: looking\n\n{marker}\n\nturn 2: halfway\n\n{marker}\n\nturn 2: done"
        )

        # The fork: the transcript copied with every uuid unchanged, and no
        # desktop record or registry to lean on — the transcript hint alone
        fork_session = str(uuid.uuid4())
        fork_transcript = tmp_path / "fork.jsonl"
        fork_transcript.write_text(transcript.read_text(encoding="utf-8"), encoding="utf-8")
        hints = hook_util.lineage_hints(
            fork_session,
            str(fork_transcript),
            desktop_dir=str(tmp_path / "no-desktop"),
            config_dir=str(tmp_path / "no-config"),
        )
        assert hints["prior_session_ids"] == []
        assert hints["transcript_message_ids"] == recorded

        response = await async_client.post(
            "/api/claude-code/retrieve",
            json={"session_id": fork_session, "prompt": "after the rewind", **hints},
        )
        body = response.json()
        assert body["conversation_id"] == parent_conv
        assert "continues an earlier one" in body["adoption_notice"]

    async def _adopted_conversation_with_both_aliases(self, async_client, db_session):
        """A parent adopted by a fork, with a row in each alias table: a
        session alias (its own former id) and a conversation-id alias (the
        id the fork's SessionStart handed out). Returns the parent's id."""
        parent_session, parent_conv = await self._record_parent_turn(
            async_client, str(uuid.uuid4())
        )
        fork_session = str(uuid.uuid4())
        await async_client.post(
            "/api/claude-code/session-start", json={"session_id": fork_session}
        )
        adopted = await async_client.post(
            "/api/claude-code/retrieve",
            json={
                "session_id": fork_session,
                "prompt": "the first prompt after the restart",
                "prior_session_ids": [parent_session],
            },
        )
        assert adopted.json()["conversation_id"] == parent_conv
        assert (
            await db_session.execute(
                select(func.count())
                .select_from(ConversationSessionAlias)
                .where(ConversationSessionAlias.conversation_id == parent_conv)
            )
        ).scalar_one() == 1
        assert (
            await db_session.execute(
                select(func.count())
                .select_from(ConversationIdAlias)
                .where(ConversationIdAlias.conversation_id == parent_conv)
            )
        ).scalar_one() == 1
        return parent_conv

    async def test_an_adopted_conversation_can_still_be_deleted(
        self, async_client, db_session
    ):
        """After this PR every room that has ever been restarted or rewound
        is an adopted conversation with rows in both alias tables. Postgres
        enforces the foreign key unconditionally; SQLite only with the
        pragma on, which is why the suite never saw it and the delete just
        left the alias rows dangling."""
        await db_session.execute(text("PRAGMA foreign_keys=ON"))
        parent_conv = await self._adopted_conversation_with_both_aliases(
            async_client, db_session
        )

        archived = await async_client.post(
            f"/api/conversations/{parent_conv}/archive"
        )
        assert archived.status_code == 200
        deleted = await async_client.delete(f"/api/conversations/{parent_conv}")
        assert deleted.status_code == 200, deleted.text

        for model, column in (
            (ConversationSessionAlias, ConversationSessionAlias.conversation_id),
            (ConversationIdAlias, ConversationIdAlias.conversation_id),
        ):
            left = (
                await db_session.execute(
                    select(func.count()).select_from(model).where(column == parent_conv)
                )
            ).scalar_one()
            assert left == 0, f"{model.__name__} rows outlived their conversation"

    async def test_the_empty_row_sweep_survives_an_adopted_conversation(
        self, async_client, db_session
    ):
        """The sharper case: /retrieve creates the row before it decides
        whether to record the prompt, so a session whose only input was a
        bare slash command leaves an empty row. Fork it, and 24h later the
        list endpoint's cleanup deletes a conversation the aliases point
        at — on every call."""
        await db_session.execute(text("PRAGMA foreign_keys=ON"))
        empty_session = str(uuid.uuid4())
        empty_conv = (
            await async_client.post(
                "/api/claude-code/retrieve",
                json={"session_id": empty_session, "prompt": "/clear"},
            )
        ).json()["conversation_id"]
        fork_session = str(uuid.uuid4())
        await async_client.post(
            "/api/claude-code/retrieve",
            json={
                "session_id": fork_session,
                "prompt": "/status",
                "prior_session_ids": [empty_session],
            },
        )
        conversation = (
            await db_session.execute(
                select(Conversation).where(Conversation.id == empty_conv)
            )
        ).scalar_one()
        assert conversation.external_session_id == fork_session
        conversation.updated_at = datetime.utcnow() - timedelta(days=2)
        conversation.created_at = conversation.updated_at
        await db_session.commit()

        listed = await async_client.get("/api/conversations/")
        assert listed.status_code == 200, listed.text
        assert empty_conv not in [c["id"] for c in listed.json()]

    async def test_the_id_session_start_handed_out_survives_an_on_time_adoption(
        self, async_client, db_session, test_engine
    ):
        """The #359 timing can split the two hooks: SessionStart runs before
        the harness has written the fork's files, so it names the derived id
        in the identity block; /retrieve runs seconds later, after they
        exist, and adopts the parent ON TIME. The entity is then holding an
        id that was never a row — and its first tool call of the session is
        made with it."""
        from app.services import claude_code_mcp
        from app.services import claude_code_mode as cc

        parent_uuid = str(uuid.uuid4())
        _, parent_conv = await self._record_parent_turn(async_client, parent_uuid)

        fork_session = str(uuid.uuid4())
        told = (
            await async_client.post(
                "/api/claude-code/session-start",
                json={"session_id": fork_session},
            )
        ).json()["conversation_id"]
        assert told == cc.conversation_id_for_session(fork_session)

        adopted = await async_client.post(
            "/api/claude-code/retrieve",
            json={
                "session_id": fork_session,
                "prompt": "the first prompt after the rewind",
                "transcript_message_ids": [parent_uuid],
            },
        )
        assert adopted.json()["conversation_id"] == parent_conv

        maker = async_sessionmaker(
            test_engine, class_=AsyncSession, expire_on_commit=False
        )
        with patch("app.services.claude_code_mcp.async_session_maker", maker):
            ctx, error = await claude_code_mcp.build_tool_context(told)
        assert error is None, error
        assert ctx.conversation_id == parent_conv


    async def test_the_room_tools_resolve_a_stale_id_too(
        self, async_client, db_session, test_engine
    ):
        """declare_room goes through the other resolver, and a fork's first
        act is often to re-declare its room — with the id its session-start
        block named."""
        from app.services import claude_code_mcp

        parent_uuid = str(uuid.uuid4())
        _, parent_conv = await self._record_parent_turn(async_client, parent_uuid)
        fork_session = str(uuid.uuid4())
        told = (
            await async_client.post(
                "/api/claude-code/session-start",
                json={"session_id": fork_session},
            )
        ).json()["conversation_id"]
        await async_client.post(
            "/api/claude-code/retrieve",
            json={
                "session_id": fork_session,
                "prompt": "the first prompt after the rewind",
                "transcript_message_ids": [parent_uuid],
            },
        )

        maker = async_sessionmaker(
            test_engine, class_=AsyncSession, expire_on_commit=False
        )
        with patch("app.services.claude_code_mcp.async_session_maker", maker):
            conversation, error = (
                await claude_code_mcp.resolve_claude_code_conversation(told)
            )
        assert error is None, error
        assert str(conversation.id) == parent_conv
        # And it is keyed on the session the registry row will be written for
        assert conversation.external_session_id == fork_session

    async def test_the_retired_conversation_id_still_resolves(
        self, async_client, db_session, test_engine
    ):
        """The session's identity block already named the row that was
        merged away, and every MCP call carries a conversation id — so the
        retired one has to keep working."""
        from app.services import claude_code_mcp

        parent_uuid = str(uuid.uuid4())
        _, parent_conv = await self._record_parent_turn(async_client, parent_uuid)
        fork_session = str(uuid.uuid4())
        orphan_conv = (
            await async_client.post(
                "/api/claude-code/retrieve",
                json={"session_id": fork_session, "prompt": "a prompt"},
            )
        ).json()["conversation_id"]
        await async_client.post(
            "/api/claude-code/log-assistant",
            json={
                "session_id": fork_session,
                "content": "A reply.",
                "message_uuid": str(uuid.uuid4()),
                "transcript_message_ids": [parent_uuid],
            },
        )

        alias = (
            await db_session.execute(
                select(ConversationIdAlias).where(
                    ConversationIdAlias.alias_id == orphan_conv
                )
            )
        ).scalar_one()
        assert alias.conversation_id == parent_conv

        # The wire, not just the row: an MCP call with the retired id lands
        # on the surviving conversation instead of being refused
        maker = async_sessionmaker(
            test_engine, class_=AsyncSession, expire_on_commit=False
        )
        with patch("app.services.claude_code_mcp.async_session_maker", maker):
            ctx, error = await claude_code_mcp.build_tool_context(orphan_conv)
        assert error is None
        assert ctx.conversation_id == parent_conv

    async def test_the_entity_is_told_its_id_changed(
        self, async_client, db_session
    ):
        """A late adoption cannot say 'your id still stands' — it doesn't.
        Both ids are named, and the notice reaches the entity on the next
        prompt even though the adopting hook was the Stop one, whose stdout
        is never injected."""
        parent_uuid = str(uuid.uuid4())
        _, parent_conv = await self._record_parent_turn(async_client, parent_uuid)
        fork_session = str(uuid.uuid4())
        orphan_conv = (
            await async_client.post(
                "/api/claude-code/retrieve",
                json={"session_id": fork_session, "prompt": "a prompt"},
            )
        ).json()["conversation_id"]
        stop = await async_client.post(
            "/api/claude-code/log-assistant",
            json={
                "session_id": fork_session,
                "content": "A reply.",
                "message_uuid": str(uuid.uuid4()),
                "transcript_message_ids": [parent_uuid],
            },
        )
        assert stop.json()["conversation_id"] == parent_conv

        notice = (
            await async_client.post(
                "/api/claude-code/retrieve",
                json={"session_id": fork_session, "prompt": "the next prompt"},
            )
        ).json()["adoption_notice"]
        assert parent_conv in notice
        assert orphan_conv in notice
        assert "conversation_id is now" in notice
        # Delivered once
        again = (
            await async_client.post(
                "/api/claude-code/retrieve",
                json={"session_id": fork_session, "prompt": "and another"},
            )
        ).json()["adoption_notice"]
        assert again == ""

    async def test_retrieve_adopts_late_and_announces_it_itself(
        self, async_client, db_session
    ):
        parent_uuid = str(uuid.uuid4())
        _, parent_conv = await self._record_parent_turn(async_client, parent_uuid)
        fork_session = str(uuid.uuid4())
        await async_client.post(
            "/api/claude-code/retrieve",
            json={"session_id": fork_session, "prompt": "hints not written yet"},
        )
        response = await async_client.post(
            "/api/claude-code/retrieve",
            json={
                "session_id": fork_session,
                "prompt": "the second prompt, files now on disk",
                "transcript_message_ids": [parent_uuid],
            },
        )
        body = response.json()
        assert body["conversation_id"] == parent_conv
        assert "conversation_id is now" in body["adoption_notice"]

    async def test_compact_after_a_late_adoption_finds_the_talk(
        self, async_client, db_session
    ):
        """The consequence that matters: the post-compaction block names a
        conversation that holds the talk, not an empty row."""
        parent_uuid = str(uuid.uuid4())
        _, parent_conv = await self._record_parent_turn(async_client, parent_uuid)
        fork_session = str(uuid.uuid4())
        await async_client.post(
            "/api/claude-code/retrieve",
            json={"session_id": fork_session, "prompt": "a prompt in the fork"},
        )
        await async_client.post(
            "/api/claude-code/log-assistant",
            json={
                "session_id": fork_session,
                "content": "A reply.",
                "message_uuid": str(uuid.uuid4()),
                "transcript_message_ids": [parent_uuid],
            },
        )
        context = (
            await async_client.post(
                "/api/claude-code/session-start",
                json={"session_id": fork_session, "source": "compact"},
            )
        ).json()["context"]
        assert f'in_conversation="{parent_conv}"' in context
        assert "nothing archived from before the boundary" not in context

    async def test_a_sessions_own_rows_never_adopt_it_into_itself(
        self, async_client, db_session
    ):
        """By the time the hints arrive, the session's transcript uuids are
        ITS rows — and its conversation is the most recently updated
        candidate of all. It must not be its own parent."""
        session_id = str(uuid.uuid4())
        own_uuid = str(uuid.uuid4())
        first = await async_client.post(
            "/api/claude-code/log-assistant",
            json={
                "session_id": session_id,
                "content": "My own turn.",
                "message_uuid": own_uuid,
            },
        )
        conversation_id = first.json()["conversation_id"]
        second = await async_client.post(
            "/api/claude-code/retrieve",
            json={
                "session_id": session_id,
                "prompt": "a later prompt",
                "transcript_message_ids": [own_uuid],
            },
        )
        assert second.json()["conversation_id"] == conversation_id
        assert second.json()["adoption_notice"] == ""
        assert (
            await db_session.execute(select(func.count()).select_from(ConversationIdAlias))
        ).scalar_one() == 0

    async def test_an_established_room_is_not_re_parented(
        self, async_client, db_session
    ):
        """The guard on blast radius: evidence arrives within a turn or
        two, so a row past the cap is a room with a life of its own, not a
        fork's misfiled opening."""
        from app.services import claude_code_mode as cc

        parent_uuid = str(uuid.uuid4())
        _, parent_conv = await self._record_parent_turn(async_client, parent_uuid)
        session_id = str(uuid.uuid4())
        own_conv = (
            await async_client.post(
                "/api/claude-code/retrieve",
                json={"session_id": session_id, "prompt": "first prompt"},
            )
        ).json()["conversation_id"]
        for i in range(cc.LATE_ADOPTION_MAX_MESSAGES):
            db_session.add(Message(
                conversation_id=own_conv,
                role=MessageRole.ASSISTANT,
                content=f"turn {i}",
                speaker_entity_id="test-entity",
            ))
        await db_session.commit()

        response = await async_client.post(
            "/api/claude-code/retrieve",
            json={
                "session_id": session_id,
                "prompt": "a much later prompt",
                "transcript_message_ids": [parent_uuid],
            },
        )
        assert response.json()["conversation_id"] == own_conv
        assert response.json()["adoption_notice"] == ""

    async def test_an_already_adopted_conversation_is_not_re_examined(
        self, async_client, db_session
    ):
        """An on-time adoption leaves a row whose id is derived from the
        session it was born under, not this one — so it is out of scope for
        late adoption, and a stale prior-id hint cannot walk it back onto
        the grandparent."""
        grandparent_session, grandparent_conv = await self._record_parent_turn(
            async_client, str(uuid.uuid4())
        )
        parent_session, parent_conv = await self._record_parent_turn(
            async_client, str(uuid.uuid4())
        )
        fork_session = str(uuid.uuid4())
        adopted = await async_client.post(
            "/api/claude-code/retrieve",
            json={
                "session_id": fork_session,
                "prompt": "the rewind's first prompt",
                "prior_session_ids": [parent_session],
            },
        )
        assert adopted.json()["conversation_id"] == parent_conv

        later = await async_client.post(
            "/api/claude-code/retrieve",
            json={
                "session_id": fork_session,
                "prompt": "a later prompt",
                "prior_session_ids": [grandparent_session],
            },
        )
        assert later.json()["conversation_id"] == parent_conv
        assert later.json()["conversation_id"] != grandparent_conv

    async def test_memory_links_move_and_do_not_double(
        self, async_client, db_session
    ):
        """The link set is a dedup record, so a memory linked in both rows
        must end up linked once."""
        parent_uuid = str(uuid.uuid4())
        _, parent_conv = await self._record_parent_turn(async_client, parent_uuid)
        fork_session = str(uuid.uuid4())
        orphan_conv = (
            await async_client.post(
                "/api/claude-code/retrieve",
                json={"session_id": fork_session, "prompt": "a prompt"},
            )
        ).json()["conversation_id"]

        shared = Message(
            conversation_id=parent_conv,
            role=MessageRole.ASSISTANT,
            content="A memory both rows saw.",
            speaker_entity_id="test-entity",
        )
        only_fork = Message(
            conversation_id=parent_conv,
            role=MessageRole.ASSISTANT,
            content="A memory only the fork saw.",
            speaker_entity_id="test-entity",
        )
        db_session.add_all([shared, only_fork])
        await db_session.commit()
        db_session.add_all([
            ConversationMemoryLink(
                conversation_id=parent_conv,
                message_id=shared.id,
                entity_id="test-entity",
            ),
            ConversationMemoryLink(
                conversation_id=orphan_conv,
                message_id=shared.id,
                entity_id="test-entity",
            ),
            ConversationMemoryLink(
                conversation_id=orphan_conv,
                message_id=only_fork.id,
                entity_id="test-entity",
            ),
        ])
        await db_session.commit()

        await async_client.post(
            "/api/claude-code/log-assistant",
            json={
                "session_id": fork_session,
                "content": "A reply.",
                "message_uuid": str(uuid.uuid4()),
                "transcript_message_ids": [parent_uuid],
            },
        )

        links = (
            await db_session.execute(
                select(ConversationMemoryLink.message_id).where(
                    ConversationMemoryLink.conversation_id == parent_conv
                )
            )
        ).scalars().all()
        assert sorted(links) == sorted([shared.id, only_fork.id])
        orphaned = (
            await db_session.execute(
                select(func.count())
                .select_from(ConversationMemoryLink)
                .where(ConversationMemoryLink.conversation_id == orphan_conv)
            )
        ).scalar_one()
        assert orphaned == 0

    async def test_the_rooms_row_follows_the_late_adoption(
        self, async_client, db_session, monkeypatch
    ):
        """Both registry corrections, asserted at the wire (the #358
        lesson): the declared row moves onto the session id the harness now
        reports, and a row declared under the retired conversation is
        repointed at the surviving one."""
        from app.services import rooms_registry as rr

        monkeypatch.setattr(settings, "notes_enabled", True)
        monkeypatch.setattr(settings, "claude_code_rooms_registry_enabled", True)
        rekeys = []
        repoints = []
        monkeypatch.setattr(
            rr.rooms_registry,
            "rekey_session",
            lambda label, old, new: rekeys.append((label, old, new)),
        )
        monkeypatch.setattr(
            rr.rooms_registry,
            "repoint_conversation",
            lambda label, session, conv, from_conversation_id=None: repoints.append(
                (label, session, conv, from_conversation_id)
            ),
        )
        monkeypatch.setattr(
            rr.rooms_registry, "observe", lambda *a, **k: rr.ObservationOutcome()
        )

        parent_uuid = str(uuid.uuid4())
        parent_session, parent_conv = await self._record_parent_turn(
            async_client, parent_uuid
        )
        fork_session = str(uuid.uuid4())
        orphan_conv = (
            await async_client.post(
                "/api/claude-code/retrieve",
                json={"session_id": fork_session, "prompt": "a prompt"},
            )
        ).json()["conversation_id"]
        assert rekeys == []

        await async_client.post(
            "/api/claude-code/retrieve",
            json={
                "session_id": fork_session,
                "prompt": "the prompt that carries the hints",
                "transcript_message_ids": [parent_uuid],
            },
        )
        assert rekeys == [("Test Entity", parent_session, fork_session)]
        assert repoints == [
            ("Test Entity", fork_session, parent_conv, orphan_conv)
        ]


class TestForkBesideItsParent:
    """A copy the desktop app starts BESIDE its parent (a side session with
    the conversation so far, a hand-off, the app's Fork, /btw): the
    transcript hint matches the parent exactly as a restart's does, but the
    parent goes on running. It gets its own conversation and the parent's is
    left alone. The desktop session id is what tells the two apart: a
    restart or rewind keeps it, a copy has its own."""

    @staticmethod
    def _host():
        return "local_" + str(uuid.uuid4())

    async def _parent(self, async_client, host=None, session=None, row=None):
        """A session with one recorded turn: (session, conversation, row id)."""
        session = session or str(uuid.uuid4())
        row = row or str(uuid.uuid4())
        body = (
            await async_client.post(
                "/api/claude-code/log-assistant",
                json={
                    "session_id": session,
                    "content": "A turn of the parent's.",
                    "message_uuid": row,
                    "host_session_id": host,
                },
            )
        ).json()
        return session, body["conversation_id"], row

    async def _retrieve(self, async_client, session, prompt="a prompt", **extra):
        response = await async_client.post(
            "/api/claude-code/retrieve",
            json={"session_id": session, "prompt": prompt, **extra},
        )
        assert response.status_code == 200
        return response.json()

    async def _row(self, db_session, conversation_id):
        db_session.expire_all()
        return (
            await db_session.execute(
                select(Conversation).where(Conversation.id == conversation_id)
            )
        ).scalar_one()

    async def _aliases(self, db_session):
        sessions = (
            await db_session.execute(select(ConversationSessionAlias))
        ).scalars().all()
        ids = (await db_session.execute(select(ConversationIdAlias))).scalars().all()
        return list(sessions), list(ids)

    async def _count(self, db_session, conversation_id):
        return (
            await db_session.execute(
                select(func.count())
                .select_from(Message)
                .where(Message.conversation_id == conversation_id)
            )
        ).scalar_one()

    async def test_two_live_sessions_keep_two_conversations(
        self, async_client, db_session, tmp_path, monkeypatch
    ):
        """The reported case, on the wire: the files the app's forkSession
        leaves (the transcript copied whole under the new desktop session's
        own uuid, its entries still naming the parent's session), read by
        the hook's own collector, then both sessions talking for several
        turns. On the code before this, the copy's first prompt took the
        parent's conversation and both wrote into it."""
        import json as _json
        import sys as _sys
        from pathlib import Path as _Path

        from app.services import rooms_registry as rr

        hooks_dir = _Path(__file__).resolve().parents[2] / "claude-code-mode" / "hooks"
        if str(hooks_dir) not in _sys.path:
            _sys.path.insert(0, str(hooks_dir))
        import hook_util

        monkeypatch.setattr(settings, "notes_enabled", True)
        monkeypatch.setattr(settings, "claude_code_rooms_registry_enabled", True)
        rekeys = []
        monkeypatch.setattr(
            rr.rooms_registry, "rekey_session", lambda *a: rekeys.append(a)
        )
        monkeypatch.setattr(
            rr.rooms_registry, "observe", lambda *a, **k: rr.ObservationOutcome()
        )
        monkeypatch.delenv("CLAUDE_CODE_HOST_SESSION_ID", raising=False)
        monkeypatch.delenv("CLAUDE_CODE_SESSION_ID", raising=False)

        parent_host = self._host()
        parent, parent_conv, row = await self._parent(async_client, parent_host)

        copy = str(uuid.uuid4())
        transcript = tmp_path / f"{copy}.jsonl"
        transcript.write_text(
            "\n".join(
                _json.dumps(entry)
                for entry in (
                    {
                        "type": "user", "uuid": "u-1", "sessionId": parent,
                        "message": {"role": "user", "content": "go"},
                    },
                    {
                        "type": "assistant", "uuid": row, "sessionId": parent,
                        "message": {
                            "role": "assistant",
                            "content": [{"type": "text", "text": "A turn."}],
                        },
                    },
                )
            ),
            encoding="utf-8",
        )
        registry = tmp_path / "config" / "sessions"
        registry.mkdir(parents=True)
        for pid, session, host in (
            (1, parent, parent_host), (2, copy, f"local_{copy}")
        ):
            (registry / f"{pid}.json").write_text(
                _json.dumps({"pid": pid, "sessionId": session, "hostSessionId": host}),
                encoding="utf-8",
            )

        def hints(session, path):
            return hook_util.lineage_hints(
                session, str(path),
                # No desktop records at all: the registry alone must do
                desktop_dir=str(tmp_path / "no-records"),
                config_dir=str(tmp_path / "config"),
            )

        copy_hints = hints(copy, transcript)
        assert copy_hints["transcript_message_ids"] == [row]
        assert copy_hints["host_session_id"] == f"local_{copy}"

        body = await self._retrieve(
            async_client, copy,
            "Task (from the session that started this one):\nfind out", **copy_hints
        )
        copy_conv = body["conversation_id"]
        assert copy_conv == cc_conv_id(copy) != parent_conv
        assert body["adoption_notice"] == cc.side_fork_notice(copy_conv, parent_conv)

        # Both go on, turn about, every hook carrying what it would carry
        parent_hints = hints(parent, tmp_path / "parent-unread.jsonl")
        for turn in range(3):
            for session, conv, sent in (
                (parent, parent_conv, {**parent_hints, "transcript_message_ids": [row]}),
                (copy, copy_conv, copy_hints),
            ):
                body = await self._retrieve(
                    async_client, session, f"turn {turn}", **sent
                )
                assert body["conversation_id"] == conv
                assert body["adoption_notice"] == ""
                logged = await async_client.post(
                    "/api/claude-code/log-assistant",
                    json={
                        "session_id": session, "content": f"reply {turn}",
                        "message_uuid": str(uuid.uuid4()), **sent,
                    },
                )
                assert logged.json()["conversation_id"] == conv

        # The parent's is as it was: its key, no alias, its own rows
        parent_row = await self._row(db_session, parent_conv)
        assert parent_row.external_session_id == parent
        assert parent_row.desktop_session_id == parent_host
        assert parent_row.forked_from_id is None
        copy_row = await self._row(db_session, copy_conv)
        assert copy_row.external_session_id == copy
        assert copy_row.forked_from_id == parent_conv
        assert await self._aliases(db_session) == ([], [])
        assert await self._count(db_session, parent_conv) == 7
        assert await self._count(db_session, copy_conv) == 7
        assert rekeys == []

    @pytest.mark.parametrize(
        "source", ["minted id", "recorded on the row", "live in the registry"]
    )
    async def test_each_signal_is_enough_alone(self, async_client, db_session, source):
        """The parent's row may predate the recorded desktop id, its process
        may be gone, and the app may stop naming a copy's session after its
        desktop id: any one of the three still separates them."""
        parent_host = self._host()
        recorded = source == "recorded on the row"
        parent, parent_conv, row = await self._parent(
            async_client, parent_host if recorded else None
        )
        copy = str(uuid.uuid4())
        extra = {"host_session_id": self._host()}
        if source == "minted id":
            extra = {"host_session_id": f"local_{copy}"}
        if source == "live in the registry":
            extra["sessions"] = [
                {"session_id": parent, "desktop_session_id": parent_host}
            ]
        body = await self._retrieve(
            async_client, copy, transcript_message_ids=[row], **extra
        )
        assert body["conversation_id"] == cc_conv_id(copy)
        assert parent_conv in body["adoption_notice"]
        assert (
            await self._row(db_session, parent_conv)
        ).external_session_id == parent

    async def test_a_minted_copy_is_not_adopted_by_its_prior_ids_either(
        self, async_client, db_session
    ):
        """The app's fork starts a record with no prior ids today. If one
        ever came with the parent's, the first id of a desktop session still
        continues nothing."""
        parent, parent_conv, _ = await self._parent(async_client)
        copy = str(uuid.uuid4())
        body = await self._retrieve(
            async_client, copy, prior_session_ids=[parent],
            host_session_id=f"local_{copy}",
        )
        assert body["conversation_id"] == cc_conv_id(copy)
        assert parent_conv in body["adoption_notice"]
        assert (
            await self._row(db_session, parent_conv)
        ).external_session_id == parent

    async def test_a_late_adoption_records_the_desktop_id(
        self, async_client, db_session
    ):
        """The merged-into row is the one a later copy is measured against."""
        host = self._host()
        _, parent_conv, row = await self._parent(async_client)
        fork = str(uuid.uuid4())
        await self._retrieve(async_client, fork)
        body = await self._retrieve(
            async_client, fork, transcript_message_ids=[row], host_session_id=host
        )
        assert body["conversation_id"] == parent_conv
        assert (await self._row(db_session, parent_conv)).desktop_session_id == host

    async def test_the_same_desktop_session_still_adopts(
        self, async_client, db_session
    ):
        """A restart or rewind: a new Claude Code id, the same desktop one."""
        host = self._host()
        parent, parent_conv, row = await self._parent(async_client, host)
        fork = str(uuid.uuid4())
        body = await self._retrieve(
            async_client, fork, transcript_message_ids=[row], host_session_id=host,
            sessions=[{"session_id": fork, "desktop_session_id": host}],
        )
        assert body["conversation_id"] == parent_conv
        assert "continues an earlier one" in body["adoption_notice"]
        conversation = await self._row(db_session, parent_conv)
        assert conversation.external_session_id == fork
        assert conversation.forked_from_id is None

    async def test_a_parent_from_before_the_id_was_recorded_still_adopts(
        self, async_client, db_session
    ):
        """Every room's first restart after this ships: the row has no
        desktop id yet, and the fork brings one. Adopted as before, and the
        id is on the row from there."""
        _, parent_conv, row = await self._parent(async_client)
        host = self._host()
        fork = str(uuid.uuid4())
        body = await self._retrieve(
            async_client, fork, transcript_message_ids=[row], host_session_id=host
        )
        assert body["conversation_id"] == parent_conv
        assert (await self._row(db_session, parent_conv)).desktop_session_id == host

    @pytest.mark.parametrize("running", [True, False])
    async def test_a_terminal_fork_is_beside_a_session_that_is_running(
        self, async_client, db_session, running
    ):
        """No desktop id on either side: a conversation whose session the
        hook can see running has not been replaced; one it can't see is
        adopted as before."""
        parent, parent_conv, row = await self._parent(async_client)
        fork = str(uuid.uuid4())
        live = [{"session_id": fork}] + ([{"session_id": parent}] if running else [])
        body = await self._retrieve(
            async_client, fork, transcript_message_ids=[row], sessions=live
        )
        assert body["conversation_id"] == (
            cc_conv_id(fork) if running else parent_conv
        )

    async def test_the_parent_can_be_restarted_after_the_copy(
        self, async_client, db_session
    ):
        """The copy's row must not stand in the way of the parent's own
        adoption, nor be drawn into it."""
        host = self._host()
        _, parent_conv, row = await self._parent(async_client, host)
        copy = str(uuid.uuid4())
        copy_conv = (
            await self._retrieve(
                async_client, copy, transcript_message_ids=[row],
                host_session_id=f"local_{copy}",
            )
        )["conversation_id"]
        restarted = str(uuid.uuid4())
        body = await self._retrieve(
            async_client, restarted, transcript_message_ids=[row], host_session_id=host
        )
        assert body["conversation_id"] == parent_conv
        assert (
            await self._row(db_session, parent_conv)
        ).external_session_id == restarted
        assert (await self._row(db_session, copy_conv)).external_session_id == copy

    @pytest.mark.parametrize("parent_host_known", [True, False])
    async def test_a_restarted_copy_finds_its_own_conversation(
        self, async_client, db_session, parent_host_known
    ):
        """A copy that restarts holds the parent's entries and its own, under
        an id that is no longer the one the app minted. Its own conversation
        is the one it continues, though the parent spoke more recently."""
        _, parent_conv, row = await self._parent(
            async_client, self._host() if parent_host_known else None
        )
        copy = str(uuid.uuid4())
        host = f"local_{copy}"
        own_row = str(uuid.uuid4())
        await self._retrieve(
            async_client, copy, transcript_message_ids=[row], host_session_id=host
        )
        copy_conv = (
            await async_client.post(
                "/api/claude-code/log-assistant",
                json={
                    "session_id": copy, "content": "The copy's turn.",
                    "message_uuid": own_row, "transcript_message_ids": [row],
                    "host_session_id": host,
                },
            )
        ).json()["conversation_id"]
        # The parent is the most recently touched row of the two
        parent_row = await self._row(db_session, parent_conv)
        parent_row.updated_at = datetime.utcnow() + timedelta(minutes=5)
        await db_session.commit()

        restarted = str(uuid.uuid4())
        body = await self._retrieve(
            async_client, restarted, transcript_message_ids=[row, own_row],
            host_session_id=host,
        )
        assert body["conversation_id"] == copy_conv

        # And a rewind to before its first turn: only the parent's entries
        # are left, so the desktop record's own chain has to say it
        rewound = str(uuid.uuid4())
        body = await self._retrieve(
            async_client, rewound, transcript_message_ids=[row],
            host_session_id=host, prior_session_ids=[copy, restarted],
        )
        assert body["conversation_id"] == copy_conv
        row_now = await self._row(db_session, copy_conv)
        assert row_now.external_session_id == rewound
        assert row_now.forked_from_id == parent_conv

    async def test_the_newest_entry_names_the_nearest_parent(
        self, async_client, db_session
    ):
        """With no desktop id to go by (a CLI fork), several candidates are
        ranked by the transcript, not by which row was touched last."""
        _, older_conv, older_row = await self._parent(async_client)
        _, nearer_conv, nearer_row = await self._parent(async_client)
        older = await self._row(db_session, older_conv)
        older.updated_at = datetime.utcnow() + timedelta(minutes=5)
        await db_session.commit()
        body = await self._retrieve(
            async_client, str(uuid.uuid4()),
            transcript_message_ids=[older_row, nearer_row],
        )
        assert body["conversation_id"] == nearer_conv

    async def test_a_copy_of_a_copy_names_the_one_it_was_copied_from(
        self, async_client, db_session
    ):
        _, _, row = await self._parent(async_client, self._host())
        _, middle_conv, middle_row = await self._parent(async_client, self._host())
        copy = str(uuid.uuid4())
        body = await self._retrieve(
            async_client, copy, transcript_message_ids=[row, middle_row],
            host_session_id=f"local_{copy}",
        )
        assert body["conversation_id"] == cc_conv_id(copy)
        assert (
            await self._row(db_session, cc_conv_id(copy))
        ).forked_from_id == middle_conv

    async def test_evidence_that_arrives_late_marks_the_copy_and_tells_it_once(
        self, async_client, db_session
    ):
        """Opened with no hints (an unreadable transcript, a compaction mod's
        save): when they come, the row is marked rather than merged away, and
        a later hook that can't name its desktop session leaves it alone."""
        parent_host = self._host()
        parent, parent_conv, row = await self._parent(async_client, parent_host)
        copy = str(uuid.uuid4())
        copy_conv = (await self._retrieve(async_client, copy))["conversation_id"]

        body = await self._retrieve(
            async_client, copy, transcript_message_ids=[row],
            host_session_id=f"local_{copy}",
        )
        assert body["conversation_id"] == copy_conv
        assert body["adoption_notice"] == cc.side_fork_notice(copy_conv, parent_conv)
        assert (
            await self._row(db_session, copy_conv)
        ).desktop_session_id == f"local_{copy}"

        for extra in ({}, {"host_session_id": f"local_{copy}"}):
            body = await self._retrieve(
                async_client, copy, transcript_message_ids=[row], **extra
            )
            assert body["conversation_id"] == copy_conv
            assert body["adoption_notice"] == ""
        assert (
            await self._row(db_session, parent_conv)
        ).external_session_id == parent

    async def test_a_hook_that_cannot_name_its_host_uses_the_rows(
        self, async_client, db_session
    ):
        """The row opened with the copy's desktop id and no lineage; the
        hints arrive on a hook with no desktop id of its own."""
        parent, parent_conv, row = await self._parent(async_client, self._host())
        copy = str(uuid.uuid4())
        copy_conv = (
            await self._retrieve(async_client, copy, host_session_id=self._host())
        )["conversation_id"]
        body = await self._retrieve(async_client, copy, transcript_message_ids=[row])
        assert body["conversation_id"] == copy_conv
        assert (
            await self._row(db_session, parent_conv)
        ).external_session_id == parent

    async def test_a_late_hook_on_a_former_id_does_not_move_the_desktop_id(
        self, async_client, db_session
    ):
        host = self._host()
        parent, parent_conv, row = await self._parent(async_client, host)
        fork = str(uuid.uuid4())
        await self._retrieve(
            async_client, fork, transcript_message_ids=[row], host_session_id=host
        )
        body = await self._retrieve(
            async_client, parent, host_session_id=self._host()
        )
        assert body["conversation_id"] == parent_conv
        conversation = await self._row(db_session, parent_conv)
        assert conversation.external_session_id == fork
        assert conversation.desktop_session_id == host

    async def test_session_start_says_whose_id_is_whose_and_opens_no_row(
        self, async_client, db_session
    ):
        """The copy's transcript already carries the identity block and the
        notes; only the id in them is wrong. Registration stays lazy."""
        _, parent_conv, row = await self._parent(async_client, self._host())
        copy = str(uuid.uuid4())
        response = await async_client.post(
            "/api/claude-code/session-start",
            json={
                "session_id": copy, "source": "resume",
                "transcript_message_ids": [row], "host_session_id": f"local_{copy}",
            },
        )
        body = response.json()
        assert body["conversation_id"] == cc_conv_id(copy)
        assert body["context"] == cc.side_fork_notice(cc_conv_id(copy), parent_conv)
        assert body["bulk_context"] == ""
        assert body["notes_check"] is None
        assert (
            await db_session.execute(
                select(Conversation).where(Conversation.id == cc_conv_id(copy))
            )
        ).scalar_one_or_none() is None

    async def test_session_start_reads_the_live_sessions_too(
        self, async_client, db_session
    ):
        parent, parent_conv, row = await self._parent(async_client)
        copy = str(uuid.uuid4())
        response = await async_client.post(
            "/api/claude-code/session-start",
            json={
                "session_id": copy, "source": "resume",
                "transcript_message_ids": [row], "host_session_id": self._host(),
                "sessions": [
                    {"session_id": parent, "desktop_session_id": self._host()}
                ],
            },
        )
        assert response.json()["conversation_id"] == cc_conv_id(copy)
        assert (
            await self._row(db_session, parent_conv)
        ).external_session_id == parent

    async def test_a_stop_hook_that_speaks_first_leaves_the_notice(
        self, async_client, db_session
    ):
        _, parent_conv, row = await self._parent(async_client, self._host())
        copy = str(uuid.uuid4())
        sent = {"transcript_message_ids": [row], "host_session_id": f"local_{copy}"}
        await async_client.post(
            "/api/claude-code/log-assistant",
            json={
                "session_id": copy, "content": "spoke first",
                "message_uuid": str(uuid.uuid4()), **sent,
            },
        )
        body = await self._retrieve(async_client, copy, **sent)
        assert body["adoption_notice"] == cc.side_fork_notice(
            cc_conv_id(copy), parent_conv
        )
        body = await self._retrieve(async_client, copy, **sent)
        assert body["adoption_notice"] == ""

    async def test_a_compaction_in_the_copy_stamps_only_the_copy(
        self, async_client, db_session
    ):
        """The boundary is per conversation, and the talk from before the
        copy is read from the conversation that holds it."""
        _, parent_conv, row = await self._parent(async_client, self._host())
        copy = str(uuid.uuid4())
        sent = {"transcript_message_ids": [row], "host_session_id": f"local_{copy}"}
        await self._retrieve(async_client, copy, **sent)
        body = (
            await async_client.post(
                "/api/claude-code/session-start",
                json={"session_id": copy, "source": "compact", **sent},
            )
        ).json()
        assert body["conversation_id"] == cc_conv_id(copy)
        assert f'in_conversation="{parent_conv}"' in body["context"]
        assert f'in_conversation="{cc_conv_id(copy)}"' in body["context"]
        assert (await self._row(db_session, parent_conv)).last_compacted_at is None
        assert (
            await self._row(db_session, cc_conv_id(copy))
        ).last_compacted_at is not None

    async def test_an_ordinary_compaction_names_no_other_session(
        self, async_client, db_session
    ):
        session, _, _ = await self._parent(async_client, self._host())
        body = (
            await async_client.post(
                "/api/claude-code/session-start",
                json={"session_id": session, "source": "compact"},
            )
        ).json()
        assert "began as a copy" not in body["context"]

    async def test_another_entitys_session_is_not_named_as_the_parent(
        self, async_client, db_session
    ):
        """The fence is the entity, for what is named as for what is adopted."""
        other = Conversation(
            entity_id="other-entity",
            source=ConversationSource.CLAUDE_CODE.value,
            external_session_id=str(uuid.uuid4()),
            desktop_session_id=self._host(),
        )
        db_session.add(other)
        await db_session.commit()
        row = Message(
            id=str(uuid.uuid4()), conversation_id=other.id,
            role=MessageRole.ASSISTANT, content="theirs",
        )
        db_session.add(row)
        await db_session.commit()
        copy = str(uuid.uuid4())
        body = await self._retrieve(
            async_client, copy, transcript_message_ids=[row.id],
            host_session_id=f"local_{copy}",
        )
        assert body["adoption_notice"] == ""
        assert (
            await self._row(db_session, cc_conv_id(copy))
        ).forked_from_id is None


class TestCompactTalk:
    """The compaction mod's endpoint and what the post-compact block does
    with it (issue #383; services/compact_talk.py)."""

    async def _record(self, async_client, session_id, turns):
        """Record (prompt, reply) pairs for a session; returns its conversation id."""
        conversation_id = None
        for prompt_text, reply in turns:
            await async_client.post(
                "/api/claude-code/retrieve",
                json={"session_id": session_id, "prompt": prompt_text},
            )
            response = await async_client.post(
                "/api/claude-code/log-assistant",
                json={"session_id": session_id, "content": reply,
                      "message_uuid": str(uuid.uuid4())},
            )
            conversation_id = response.json()["conversation_id"]
        return conversation_id

    async def _compact(self, async_client, session_id):
        response = await async_client.post(
            "/api/claude-code/session-start",
            json={"session_id": session_id, "source": "compact"},
        )
        return response.json()["context"]

    async def test_no_conversation_means_nothing_to_put_back(self, async_client):
        response = await async_client.post(
            "/api/claude-code/compact-talk", json={"session_id": str(uuid.uuid4())}
        )
        body = response.json()
        assert body["available"] is False
        assert body["text"] == ""
        assert "no conversation" in body["reason"]

    async def test_the_talk_comes_back_in_order_under_the_marker(self, async_client):
        from app.services.compact_talk import COMPACT_TALK_END, COMPACT_TALK_MARKER

        session_id = str(uuid.uuid4())
        await self._record(async_client, session_id, [
            ("first prompt", "first reply"),
            ("second prompt", "second reply"),
        ])
        body = (await async_client.post(
            "/api/claude-code/compact-talk", json={"session_id": session_id}
        )).json()
        assert body["available"] is True
        assert (body["shown"], body["total"]) == (4, 4)
        text = body["text"]
        assert text.startswith(COMPACT_TALK_MARKER)
        positions = [text.index(s) for s in (
            "first prompt", "first reply", "second prompt", "second reply"
        )]
        assert positions == sorted(positions)
        assert COMPACT_TALK_END in text
        assert "back to its first message" in text
        # memory_read's own row format, so the ids work with the other tools
        assert "--- Memory " in text and "Human said" in text and "You said" in text

    async def test_the_block_says_the_talk_is_below_and_links_it(
        self, async_client, db_session
    ):
        session_id = str(uuid.uuid4())
        conversation_id = await self._record(async_client, session_id, [
            ("a prompt", "a reply"),
        ])
        await async_client.post(
            "/api/claude-code/compact-talk", json={"session_id": session_id}
        )
        context = await self._compact(async_client, session_id)
        assert "The talk itself is right below this block" in context
        assert "all 2 of this conversation's messages" in context
        assert "Read the talk with memory_read" not in context
        assert "back to the conversation's first message" in context

        # The delivered rows count as in view from the boundary on
        conversation = (await db_session.execute(
            select(Conversation).where(Conversation.id == conversation_id)
        )).scalar_one()
        rows = (await db_session.execute(
            select(Message.id).where(Message.conversation_id == conversation_id)
        )).scalars().all()
        linked = await memory_service.get_retrieved_ids_for_conversation(
            conversation_id, db_session, entity_id="test-entity",
            linked_after=conversation.last_compacted_at,
        )
        assert rows and set(rows) <= set(linked)

    async def test_without_the_mod_the_block_is_unchanged(self, async_client):
        """Fail loud by construction: no delivery, the old block and its read."""
        session_id = str(uuid.uuid4())
        await self._record(async_client, session_id, [("a prompt", "a reply")])
        context = await self._compact(async_client, session_id)
        assert "Read the talk with memory_read" in context
        assert "right below this block" not in context

    async def test_a_delivery_is_used_once(self, async_client):
        session_id = str(uuid.uuid4())
        await self._record(async_client, session_id, [("a prompt", "a reply")])
        await async_client.post(
            "/api/claude-code/compact-talk", json={"session_id": session_id}
        )
        assert "right below this block" in await self._compact(async_client, session_id)
        # The next compaction without a fresh call from the mod: the old block
        assert "Read the talk with memory_read" in await self._compact(
            async_client, session_id
        )

    async def test_a_stale_delivery_is_not_used(self):
        from app.services import compact_talk

        handed_out = datetime(2026, 10, 7, 12, 0)
        compact_talk.record_delivery("conv", compact_talk.TalkDelivery(
            message_ids=["m"], oldest="2026-10-07T11:00:00", newest="2026-10-07T11:59:00",
            shown=1, total=1, next_cursor=None, at=handed_out,
        ))
        later = handed_out + compact_talk.DELIVERY_TTL + timedelta(seconds=1)
        assert compact_talk.take_delivery("conv", now=later) is None
        assert compact_talk.take_delivery("conv") is None  # taken, not left behind

    async def test_a_budget_shows_the_newest_and_points_at_the_rest(
        self, async_client
    ):
        session_id = str(uuid.uuid4())
        conversation_id = await self._record(async_client, session_id, [
            (f"prompt {i} " + "word " * 300, f"reply {i} " + "word " * 300)
            for i in range(6)
        ])
        body = (await async_client.post(
            "/api/claude-code/compact-talk",
            json={"session_id": session_id, "budget_tokens": 2000},
        )).json()
        assert 0 < body["shown"] < body["total"] == 12
        text = body["text"]
        assert "reply 5" in text and "prompt 0" not in text
        assert f'in_conversation="{conversation_id}", cursor="' in text

        context = await self._compact(async_client, session_id)
        assert f"the newest {body['shown']} of this conversation's 12 messages" in context
        assert 'cursor="' in context

    def _saving_patches(self, test_engine, seen, outcome):
        """Stand-ins for the MCP save path (memory is unconfigured here):
        outcome "saved" writes a reflection row the way save_memory does."""
        maker = async_sessionmaker(test_engine, class_=AsyncSession, expire_on_commit=False)

        async def build_tool_context(conversation_id):
            seen.append(conversation_id)
            return memory_tools.MemoryToolContext(
                entity_id="test-entity", conversation_id=conversation_id
            ), None

        async def save_memory(ctx, content, **kwargs):
            if outcome != "saved":
                return "Error: Memory system not configured for this entity"
            row = Message(
                id=str(uuid.uuid4()), conversation_id=ctx.conversation_id,
                role=MessageRole.REFLECTION, content=content,
                speaker_entity_id="test-entity",
            )
            async with maker() as session:
                session.add(row)
                await session.commit()
            return f"Saved reflection as memory {row.id[:8]}. (...)"

        return (
            patch("app.services.claude_code_mcp.build_tool_context", build_tool_context),
            patch("app.services.memory_tools.save_memory", save_memory),
        )

    async def test_a_reflection_from_the_turn_before_is_saved_and_shown_last(
        self, async_client, test_engine
    ):
        session_id = str(uuid.uuid4())
        conversation_id = await self._record(async_client, session_id, [
            ("a prompt", "a reply"),
        ])
        seen = []
        p1, p2 = self._saving_patches(test_engine, seen, "saved")
        with p1, p2:
            body = (await async_client.post(
                "/api/claude-code/compact-talk",
                json={"session_id": session_id, "pre_compaction": "saved",
                      "reflection": "What this stretch was, in my words."},
            )).json()
        assert seen == [conversation_id]
        assert body["reflection_id"] and body["reflection_error"] is None
        text = body["text"]
        assert f"you saved a reflection in it (memory {body['reflection_id']})" in text
        # Saved just now, so it is the newest row: the last thing in the talk
        assert text.index("You reflected") > text.index("a reply")
        assert "What this stretch was, in my words." in text

    async def test_a_refused_save_is_said_and_the_talk_still_comes(
        self, async_client, test_engine
    ):
        session_id = str(uuid.uuid4())
        await self._record(async_client, session_id, [("a prompt", "a reply")])
        p1, p2 = self._saving_patches(test_engine, [], "refused")
        with p1, p2:
            body = (await async_client.post(
                "/api/claude-code/compact-talk",
                json={"session_id": session_id, "pre_compaction": "saved",
                      "reflection": "Something."},
            )).json()
        assert body["available"] is True
        assert body["reflection_id"] is None
        assert "not configured" in body["reflection_error"]
        assert "it did not happen: the save was refused" in body["text"]

    async def test_declined_and_failed_turns_are_named(self, async_client):
        session_id = str(uuid.uuid4())
        await self._record(async_client, session_id, [("a prompt", "a reply")])
        declined = (await async_client.post(
            "/api/claude-code/compact-talk",
            json={"session_id": session_id, "pre_compaction": "declined"},
        )).json()["text"]
        assert "you chose not to save a reflection" in declined
        failed = (await async_client.post(
            "/api/claude-code/compact-talk",
            json={"session_id": session_id, "pre_compaction": "failed",
                  "pre_compaction_detail": "api-error (413)"},
        )).json()["text"]
        assert "it did not happen: api-error (413)" in failed

    async def test_the_mod_hears_whether_the_block_took_it(self, async_client):
        """The mod appends only what the block said is below."""
        session_id = str(uuid.uuid4())
        await self._record(async_client, session_id, [("a prompt", "a reply")])
        body = (await async_client.post(
            "/api/claude-code/compact-talk", json={"session_id": session_id}
        )).json()

        async def taken():
            return (await async_client.post(
                "/api/claude-code/compact-talk/taken",
                json={"delivery_id": body["delivery_id"]},
            )).json()["taken"]

        assert await taken() is False  # not before the block has run
        await self._compact(async_client, session_id)
        assert await taken() is True
        assert await taken() is None  # answered once; then it is not known

    async def test_the_mod_chooses_the_delivery_id(self, async_client):
        """So it can cancel a delivery whose answer it never got (#400)."""
        session_id = str(uuid.uuid4())
        await self._record(async_client, session_id, [("a prompt", "a reply")])
        chosen = str(uuid.uuid4())
        body = (await async_client.post(
            "/api/claude-code/compact-talk",
            json={"session_id": session_id, "delivery_id": chosen},
        )).json()
        assert body["delivery_id"] == chosen
        malformed = (await async_client.post(
            "/api/claude-code/compact-talk",
            json={"session_id": session_id, "delivery_id": "not-an-id"},
        )).json()
        assert str(uuid.UUID(malformed["delivery_id"])) == malformed["delivery_id"]

    async def test_a_cancelled_delivery_is_not_taken(self, async_client):
        """The mod's fetch failed after the backend recorded the delivery
        (a read timeout across a network): the block must not say the talk
        is below, since the mod has nothing to append (#400)."""
        session_id = str(uuid.uuid4())
        await self._record(async_client, session_id, [("a prompt", "a reply")])
        chosen = str(uuid.uuid4())
        await async_client.post(
            "/api/claude-code/compact-talk",
            json={"session_id": session_id, "delivery_id": chosen},
        )
        cancelled = (await async_client.post(
            "/api/claude-code/compact-talk/cancel", json={"delivery_id": chosen}
        )).json()
        assert cancelled == {"dropped": True}
        context = await self._compact(async_client, session_id)
        assert "Read the talk with memory_read" in context
        assert (await async_client.post(
            "/api/claude-code/compact-talk/taken", json={"delivery_id": chosen}
        )).json()["taken"] is False

    async def test_a_delivery_cancelled_before_it_lands_is_never_recorded(self, async_client):
        """The cancel can overtake the request it cancels, which is still
        rendering: the id is refused when it arrives (#400)."""
        session_id = str(uuid.uuid4())
        await self._record(async_client, session_id, [("a prompt", "a reply")])
        chosen = str(uuid.uuid4())
        cancelled = (await async_client.post(
            "/api/claude-code/compact-talk/cancel", json={"delivery_id": chosen}
        )).json()
        assert cancelled == {"dropped": False}
        body = (await async_client.post(
            "/api/claude-code/compact-talk",
            json={"session_id": session_id, "delivery_id": chosen},
        )).json()
        assert body["available"] is False
        assert "cancelled" in body["reason"]
        context = await self._compact(async_client, session_id)
        assert "Read the talk with memory_read" in context

    async def test_a_delivery_the_block_never_took_is_not_taken(self, async_client):
        """A late adoption between the two calls moves the session to its
        parent; the block takes nothing, so the mod must append nothing."""
        session_id = str(uuid.uuid4())
        await self._record(async_client, session_id, [("a prompt", "a reply")])
        body = (await async_client.post(
            "/api/claude-code/compact-talk", json={"session_id": session_id}
        )).json()
        with patch("app.services.compact_talk.take_delivery", return_value=None):
            context = await self._compact(async_client, session_id)
        assert "Read the talk with memory_read" in context
        assert (await async_client.post(
            "/api/claude-code/compact-talk/taken",
            json={"delivery_id": body["delivery_id"]},
        )).json()["taken"] is False

    async def test_an_earlier_unused_delivery_is_discarded(self, async_client):
        """A compaction that fetched the talk and then failed must not lend
        its delivery to the next one, whose own call failed."""
        session_id = str(uuid.uuid4())
        await self._record(async_client, session_id, [("a prompt", "a reply")])
        await async_client.post(
            "/api/claude-code/compact-talk", json={"session_id": session_id}
        )
        with patch(
            "app.services.compact_talk.render_talk", side_effect=RuntimeError("boom")
        ), pytest.raises(RuntimeError):
            await async_client.post(
                "/api/claude-code/compact-talk", json={"session_id": session_id}
            )
        context = await self._compact(async_client, session_id)
        assert "Read the talk with memory_read" in context
        assert "right below this block" not in context

    async def test_a_reflection_with_no_conversation_yet_opens_one(
        self, async_client, test_engine
    ):
        session_id = str(uuid.uuid4())
        seen = []
        p1, p2 = self._saving_patches(test_engine, seen, "saved")
        with p1, p2:
            body = (await async_client.post(
                "/api/claude-code/compact-talk",
                json={"session_id": session_id, "pre_compaction": "saved",
                      "reflection": "Kept, though nothing was recorded yet."},
            )).json()
        assert seen == [cc.conversation_id_for_session(session_id)]
        assert body["available"] is True and body["reflection_id"]
        assert "Kept, though nothing was recorded yet." in body["text"]

    async def test_a_reflection_for_another_entity_is_reported_not_dropped(
        self, async_client, db_session
    ):
        session_id = str(uuid.uuid4())
        conversation_id = await self._record(async_client, session_id, [
            ("a prompt", "a reply"),
        ])
        conversation = (await db_session.execute(
            select(Conversation).where(Conversation.id == conversation_id)
        )).scalar_one()
        conversation.entity_id = "another-entity"
        await db_session.commit()
        body = (await async_client.post(
            "/api/claude-code/compact-talk",
            json={"session_id": session_id, "pre_compaction": "saved",
                  "reflection": "Something."},
        )).json()
        assert body["available"] is False
        assert "was not saved" in body["reflection_error"]

    async def test_the_setting_is_a_ceiling_on_the_mods_budget(self, async_client):
        session_id = str(uuid.uuid4())
        await self._record(async_client, session_id, [
            (f"prompt {i} " + "word " * 300, f"reply {i} " + "word " * 300)
            for i in range(6)
        ])
        with patch.object(settings, "claude_code_compact_talk_tokens", 2000):
            body = (await async_client.post(
                "/api/claude-code/compact-talk",
                json={"session_id": session_id, "budget_tokens": 1_000_000},
            )).json()
        assert 0 < body["shown"] < body["total"] == 12

    async def test_a_long_failure_detail_is_bounded(self, async_client):
        from app.services.compact_talk import MAX_DETAIL_CHARS

        session_id = str(uuid.uuid4())
        await self._record(async_client, session_id, [("a prompt", "a reply")])
        text = (await async_client.post(
            "/api/claude-code/compact-talk",
            json={"session_id": session_id, "pre_compaction": "failed",
                  "pre_compaction_detail": "x" * 5000},
        )).json()["text"]
        assert "x" * MAX_DETAIL_CHARS + " […]" in text
        assert "x" * (MAX_DETAIL_CHARS + 1) not in text

    async def test_linking_once_writes_the_new_and_refreshes_the_old(
        self, async_client, db_session
    ):
        session_id = str(uuid.uuid4())
        conversation_id = await self._record(async_client, session_id, [
            ("one", "two"), ("three", "four"),
        ])
        rows = (await db_session.execute(
            select(Message.id).where(Message.conversation_id == conversation_id)
        )).scalars().all()
        assert await memory_service.link_memories_once(
            conversation_id, rows[:1], db_session, entity_id="test-entity"
        ) == 1
        assert await memory_service.link_memories_once(
            conversation_id, rows, db_session, entity_id="test-entity"
        ) == len(rows) - 1
        linked = await memory_service.get_retrieved_ids_for_conversation(
            conversation_id, db_session, entity_id="test-entity"
        )
        assert set(rows) <= set(linked)

    async def test_a_restart_after_the_fetch_is_unknown_not_untaken(self, async_client):
        """A backend that restarted after the fetch (maybe after the block
        took it) can't say, and says so: the mod then appends."""
        from app.services import compact_talk

        session_id = str(uuid.uuid4())
        await self._record(async_client, session_id, [("a prompt", "a reply")])
        body = (await async_client.post(
            "/api/claude-code/compact-talk", json={"session_id": session_id}
        )).json()
        await self._compact(async_client, session_id)
        compact_talk._issued.clear()  # what a restart loses
        compact_talk._taken.clear()
        assert (await async_client.post(
            "/api/claude-code/compact-talk/taken",
            json={"delivery_id": body["delivery_id"]},
        )).json()["taken"] is None

    async def test_only_the_branch_that_says_so_marks_it_taken(
        self, async_client, db_session
    ):
        """With nothing archived before the boundary the block says there
        is no earlier talk, so the mod must not append any."""
        session_id = str(uuid.uuid4())
        conversation_id = await self._record(async_client, session_id, [
            ("a prompt", "a reply"),
        ])
        body = (await async_client.post(
            "/api/claude-code/compact-talk", json={"session_id": session_id}
        )).json()
        # Every row after the coming boundary: the "nothing archived" branch
        rows = (await db_session.execute(
            select(Message).where(Message.conversation_id == conversation_id)
        )).scalars().all()
        for row in rows:
            row.created_at = datetime.utcnow() + timedelta(hours=1)
        await db_session.commit()
        context = await self._compact(async_client, session_id)
        assert "nothing archived from before the boundary" in context
        assert (await async_client.post(
            "/api/claude-code/compact-talk/taken",
            json={"delivery_id": body["delivery_id"]},
        )).json()["taken"] is False
