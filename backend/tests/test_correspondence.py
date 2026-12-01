"""
Letters with outside correspondents, everywhere a row shows and everywhere
the house decides whose words a row holds.

A letter FROM a correspondent is role=correspondent: never the human's
words, never the entity's. A letter the entity wrote TO one is an assistant
row with the correspondent columns set: the entity's own words, addressed.
"""
import uuid
from datetime import datetime, timedelta
from unittest.mock import AsyncMock, patch

import pytest
from sqlalchemy import select

from app.config import settings
from app.models import Conversation, ConversationSource, Message, MessageRole
from app.services import correspondence
from app.services.memory_context import (
    _link_speaker,
    format_memory_as_context_message,
    memory_role_label,
)
from app.services.memory_service import (
    LINK_CITES,
    LINK_REVISES,
    ROLE_FILTER_AI,
    ROLE_FILTER_CORRESPONDENT,
    ROLE_FILTER_HUMAN,
    MemoryService,
    _role_condition,
    check_link_target,
    role_matches_filter,
)
from app.services.memory_tools import (
    _archive_attribution,
    _format_archive_item,
    _not_this_entitys_to_curate,
    _role_display,
)
from app.services.session_helpers import (
    POOL_AI,
    POOL_CORRESPONDENT,
    POOL_HUMAN,
    retrieval_top_k_by_pool,
    search_candidate_pools,
    select_top_by_pool,
)
from app.services.vector_rebuild_service import VectorRebuildService

ENTITY = "test-entity"


@pytest.fixture(autouse=True)
def _no_remembered_letters():
    """The third pool remembers which entities have letters, per process;
    each test starts from what its own database says."""
    correspondence._entities_with_letters.clear()
    yield
    correspondence._entities_with_letters.clear()


# --- What every surface says ----------------------------------------------

class TestLabels:
    def test_marker_for_a_letter_from_them(self):
        assert memory_role_label("correspondent", None, "Yumi", "Kindroid") == (
            "originally from Yumi (a letter to you, through Kindroid)"
        )

    def test_marker_for_a_letter_i_wrote(self):
        assert memory_role_label("assistant", None, "Yumi", "Kindroid") == (
            "originally from you (a letter you wrote to Yumi, through Kindroid)"
        )

    def test_marker_without_a_channel_or_name_still_says_whose(self):
        assert memory_role_label("correspondent") == (
            "originally from an outside correspondent (a letter to you)"
        )
        assert memory_role_label("assistant", None, "Yumi") == (
            "originally from you (a letter you wrote to Yumi)"
        )

    def test_other_rows_are_unchanged(self):
        assert memory_role_label("human") == "originally from human"
        assert memory_role_label("assistant") == "originally from you"
        assert memory_role_label("assistant", "Porch") == (
            'originally from you (inter-session message from "Porch")'
        )

    def test_the_whole_marker(self):
        marker = format_memory_as_context_message(
            memory_id="abcdef0123456789",
            content="Dear Kira,",
            created_at="2026-12-02T20:00:00",
            role="correspondent",
            origin="claude_code",
            correspondent="Yumi",
            correspondent_channel="Kindroid",
        )["content"]
        first_line = marker.splitlines()[0]
        assert first_line.startswith("[MEMORY abcdef01 from ")
        assert "originally from Yumi (a letter to you, through Kindroid)" in first_line
        assert "originally from human" not in marker and "originally from you" not in marker

    def test_tool_headers(self):
        assert _role_display("correspondent", None, "Yumi", "Kindroid") == (
            "Yumi wrote (a letter to you, through Kindroid)"
        )
        assert _role_display("assistant", None, "Yumi", "Kindroid") == (
            "You wrote (a letter you wrote to Yumi, through Kindroid)"
        )

    def test_archive_attribution_beats_the_role_defaults(self):
        labels = {ENTITY: "Kira"}
        theirs = {"role": "correspondent", "correspondent": "Yumi", "correspondent_channel": "Kindroid"}
        mine = {"role": "assistant", "correspondent": "Yumi", "correspondent_channel": "Kindroid",
                "speaker_entity_id": ENTITY}
        assert _archive_attribution(theirs, ENTITY, labels).startswith("Yumi wrote")
        assert _archive_attribution(mine, ENTITY, labels).startswith("You wrote")

    def test_link_speaker(self):
        assert _link_speaker({"role": "correspondent", "correspondent": "Yumi"}, ENTITY, {}) == "Yumi, letter"
        assert _link_speaker(
            {"role": "assistant", "correspondent": "Yumi"}, ENTITY, {}
        ) == "you, letter to Yumi"


class TestReaderHeader:
    """memory_read / memory_neighbors / memory_find print rows through
    _format_archive_item; the letter's header names whose it is and when it
    was written as well as when it arrived."""

    async def test_header_of_a_letter_from_them(self, db_session):
        conversation = Conversation(
            entity_id=ENTITY, source=ConversationSource.CLAUDE_CODE.value, title="Engagement"
        )
        db_session.add(conversation)
        await db_session.commit()
        message = Message(
            conversation_id=conversation.id,
            role=MessageRole.CORRESPONDENT,
            content="Dear Kira,\nI finished it.",
            created_at=datetime(2026, 12, 2, 21, 0, 0),
            correspondent="Yumi",
            correspondent_channel="Kindroid",
            correspondent_letter_id="kin-1",
            correspondent_sent_at=datetime(2026, 12, 2, 20, 0, 0),
        )
        db_session.add(message)
        await db_session.commit()

        item = MemoryService._archive_row(message, conversation)
        from app.services.local_time import configured_zone

        lines = _format_archive_item(
            item, ENTITY, {ENTITY: "Kira"}, configured_zone(), False, datetime.utcnow()
        )
        header = lines[0]
        assert header.startswith(f"--- Memory {message.id[:8]} (")
        assert "Yumi wrote (a letter to you, through Kindroid)" in header
        assert "written " in header
        assert "Human said" not in header and "You said" not in header


# --- Which pool, which filter ----------------------------------------------

class TestRoleFilters:
    def test_a_letter_from_them_is_neither_human_nor_ai(self):
        assert not role_matches_filter("correspondent", ROLE_FILTER_HUMAN)
        assert not role_matches_filter("correspondent", ROLE_FILTER_AI)
        assert role_matches_filter("correspondent", ROLE_FILTER_CORRESPONDENT)
        assert role_matches_filter("correspondent", None)

    def test_a_letter_i_wrote_is_mine(self):
        # vectorized role="assistant"
        assert role_matches_filter("assistant", ROLE_FILTER_AI)
        assert not role_matches_filter("assistant", ROLE_FILTER_CORRESPONDENT)

    def test_pinecone_conditions(self):
        assert _role_condition(ROLE_FILTER_CORRESPONDENT, []) == {"$eq": "correspondent"}
        assert _role_condition(ROLE_FILTER_AI, []) == {"$nin": ["human", "correspondent"]}
        assert _role_condition(ROLE_FILTER_HUMAN, []) == {"$eq": "human"}


class TestThirdPool:
    def test_top_k_by_pool(self):
        assert retrieval_top_k_by_pool(
            True, merged_top_k=5, per_role_top_k=3, correspondent_top_k=1
        ) == {POOL_HUMAN: 3, POOL_AI: 3, POOL_CORRESPONDENT: 1}
        assert retrieval_top_k_by_pool(
            True, merged_top_k=5, per_role_top_k=3, correspondent_top_k=0
        ) == {POOL_HUMAN: 3, POOL_AI: 3}
        # Role balance off: one merged pool, letters compete in it
        assert retrieval_top_k_by_pool(
            False, merged_top_k=5, per_role_top_k=3, correspondent_top_k=1
        ) == {"all": 5}

    async def test_letters_never_crowd_the_humans_pool_or_count_as_mine(self):
        ranked = [
            ("y-1", "correspondent"), ("y-2", "correspondent"), ("y-3", "correspondent"),
            ("h-1", "human"), ("a-1", "assistant"), ("h-2", "human"),
        ]
        hits = [
            {"id": mem_id, "score": 0.95 - 0.01 * i, "role": role}
            for i, (mem_id, role) in enumerate(ranked)
        ]

        async def search(query, top_k, role_filter=None, **kwargs):
            return [dict(h) for h in hits if role_matches_filter(h["role"], role_filter)]

        pools = await search_candidate_pools(
            AsyncMock(side_effect=search), "a prompt", "my last words",
            fetch_k=10, split_by_role=True, correspondent_pool=True,
        )
        assert {c["id"] for c in pools[POOL_HUMAN]} == {"h-1", "h-2"}
        assert {c["id"] for c in pools[POOL_AI]} == {"a-1"}
        assert {c["id"] for c in pools[POOL_CORRESPONDENT]} == {"y-1", "y-2", "y-3"}

        enriched = [
            {"mem_data": {"id": c["id"], "role": c["role"]}, "combined_score": c["score"], "pool": pool}
            for pool, members in pools.items()
            for c in members
        ]
        selection = select_top_by_pool(
            enriched, set(), {POOL_HUMAN: 3, POOL_AI: 3, POOL_CORRESPONDENT: 1}
        )
        chosen = {item["mem_data"]["id"] for item in selection.selected}
        # The human's two and my one all still come; the letters give one
        assert chosen == {"h-1", "h-2", "a-1", "y-1"}

    async def test_without_the_flag_there_are_two_pools(self):
        search = AsyncMock(return_value=[])
        pools = await search_candidate_pools(
            search, "a prompt", None, fetch_k=10, split_by_role=True
        )
        assert set(pools) == {POOL_HUMAN, POOL_AI}


class TestRetrievalInClaudeCode:
    async def test_a_letter_surfaces_from_its_own_pool_with_its_label(self, db_session, monkeypatch):
        from app.services import claude_code_mode as cc_mode
        from app.services import llm_service

        monkeypatch.setattr(settings, "claude_code_mode_enabled", True)
        monkeypatch.setattr(
            settings, "pinecone_indexes",
            '[{"index_name": "test-entity", "label": "Test", "llm_provider": "anthropic"}]',
        )
        monkeypatch.setattr(settings, "memory_role_balance_enabled", True)
        monkeypatch.setattr(settings, "retrieval_top_k_correspondent", 1)
        monkeypatch.setattr(llm_service, "count_tokens", lambda text, model=None: len(text) // 4)

        conversation = Conversation(
            entity_id=ENTITY, source=ConversationSource.CLAUDE_CODE.value,
            external_session_id=str(uuid.uuid4()),
        )
        db_session.add(conversation)
        await db_session.commit()
        # The entity has a letter on record, so its third pool is searched
        db_session.add(Message(
            conversation_id=conversation.id, role=MessageRole.CORRESPONDENT,
            content="an earlier letter", correspondent="Yumi",
        ))
        await db_session.commit()

        def memory(mem_id, role, **extra):
            return {
                "id": mem_id, "content": f"content of {mem_id}",
                "created_at": datetime.utcnow() - timedelta(days=1), "last_retrieved_at": None,
                "times_retrieved": 0, "role": role, "memory_status": None, "source": "claude_code",
                **extra,
            }

        full = {
            "y-1": memory("y-1", "correspondent", correspondent="Yumi", correspondent_channel="Kindroid"),
            "y-2": memory("y-2", "correspondent", correspondent="Yumi", correspondent_channel="Kindroid"),
            "h-1": memory("h-1", "human"),
            "a-1": memory("a-1", "assistant"),
        }
        hits = [
            {"id": mem_id, "score": 0.95 - 0.01 * i, "conversation_id": "elsewhere", "role": m["role"]}
            for i, (mem_id, m) in enumerate(full.items())
        ]

        async def search(query, top_k, role_filter=None, **kwargs):
            return [dict(h) for h in hits if role_matches_filter(h["role"], role_filter)]

        entity = cc_mode.resolve_entity(None)
        with patch("app.services.claude_code_mode.memory_service") as mock_memory:
            mock_memory.is_configured.return_value = True
            mock_memory.get_archived_conversation_ids = AsyncMock(return_value=set())
            mock_memory.get_retrieved_ids_for_conversation = AsyncMock(return_value=set())
            mock_memory.search_memories = AsyncMock(side_effect=search)
            mock_memory.get_full_memory_content = AsyncMock(
                side_effect=lambda mem_id, db: full.get(mem_id)
            )
            mock_memory.update_retrieval_count = AsyncMock()
            retrieval = await cc_mode.retrieve_for_prompt(db_session, conversation, entity, "hello")
            filters = {c.kwargs["role_filter"] for c in mock_memory.search_memories.await_args_list}

        assert filters == {"human", "ai", "correspondent"}
        ids = [item["id"] for item in retrieval.items]
        assert set(ids) == {"y-1", "h-1", "a-1"}  # one letter, not two
        letter = next(item for item in retrieval.items if item["id"] == "y-1")
        assert "originally from Yumi (a letter to you, through Kindroid)" in letter["text"]
        assert "originally from Yumi (a letter to you, through Kindroid)" in letter["summary"]


# --- Whose to revise, whose to curate ---------------------------------------

@pytest.fixture
async def letters(db_session):
    conversation = Conversation(entity_id=ENTITY, source=ConversationSource.CLAUDE_CODE.value)
    db_session.add(conversation)
    await db_session.commit()
    theirs = Message(
        conversation_id=conversation.id, role=MessageRole.CORRESPONDENT, content="Dear Kira,",
        correspondent="Yumi", correspondent_channel="Kindroid", correspondent_letter_id="in-1",
    )
    mine = Message(
        conversation_id=conversation.id, role=MessageRole.ASSISTANT, content="Dear Yumi,",
        correspondent="Yumi", correspondent_channel="Kindroid", correspondent_letter_id="out-1",
    )
    said = Message(conversation_id=conversation.id, role=MessageRole.ASSISTANT, content="my turn")
    db_session.add_all([theirs, mine, said])
    await db_session.commit()
    return {"conversation": conversation, "theirs": theirs, "mine": mine, "said": said}


class TestRevisesAndCuration:
    async def test_revises_refuses_their_words(self, db_session, letters):
        conversation, why = await check_link_target(
            db_session, letters["theirs"], ENTITY, LINK_REVISES, False
        )
        assert conversation is None
        assert "Yumi's words" in why and "use cites" in why

    async def test_cites_takes_their_words(self, db_session, letters):
        conversation, why = await check_link_target(
            db_session, letters["theirs"], ENTITY, LINK_CITES, False
        )
        assert why is None and conversation is not None

    async def test_revises_takes_a_letter_i_wrote(self, db_session, letters):
        _conversation, why = await check_link_target(
            db_session, letters["mine"], ENTITY, LINK_REVISES, False
        )
        assert why is None

    def test_mark_and_release_treat_their_letter_as_the_humans_words(self, letters):
        """PR 411's rule refuses another entity's words because the row's
        status is shared with that entity. A correspondent's letter is held
        in this entity's experience alone, like the human's words."""
        for verb in ("pin", "release"):
            assert _not_this_entitys_to_curate(letters["theirs"], ENTITY, verb) is None
            assert _not_this_entitys_to_curate(letters["mine"], ENTITY, verb) is None


class TestTheEntitysOwnTurns:
    async def test_a_letter_i_wrote_is_not_my_last_message(self, db_session, letters):
        """The assistant-side retrieval query is what this session last
        said; a letter recorded by a hook call is not that."""
        from app.services.claude_code_mode import _last_assistant_content

        letters["said"].created_at = datetime.utcnow() - timedelta(minutes=5)
        letters["mine"].created_at = datetime.utcnow()
        await db_session.commit()
        assert await _last_assistant_content(db_session, letters["conversation"].id) == "my turn"


# --- Vectors: written, rebuilt, restored ------------------------------------

class TestVectors:
    async def test_persist_vectorizes_with_provenance(self, db_session, monkeypatch):
        from app.services import claude_code_mode as cc_mode
        from app.services import llm_service

        monkeypatch.setattr(
            settings, "pinecone_indexes",
            '[{"index_name": "test-entity", "label": "Test", "llm_provider": "anthropic"}]',
        )
        monkeypatch.setattr(llm_service, "count_tokens", lambda text, model=None: len(text) // 4)
        conversation = Conversation(entity_id=ENTITY, source=ConversationSource.CLAUDE_CODE.value)
        db_session.add(conversation)
        await db_session.commit()
        entity = cc_mode.resolve_entity(None)
        fields = {
            "correspondent": "Yumi", "correspondent_channel": "Kindroid",
            "correspondent_letter_id": "kin-9", "correspondent_sent_at": datetime(2026, 12, 2, 20),
        }
        with patch("app.services.claude_code_mode.memory_service") as mock_memory:
            mock_memory.is_configured.return_value = True
            mock_memory.store_memory = AsyncMock(return_value=True)
            await cc_mode.persist_and_vectorize_message(
                db_session, conversation, entity, role=MessageRole.CORRESPONDENT,
                content="Dear Kira,", correspondence=fields,
            )
            await cc_mode.persist_and_vectorize_message(
                db_session, conversation, entity, role=MessageRole.ASSISTANT,
                content="Dear Yumi,", correspondence={**fields, "correspondent_letter_id": "out-9"},
            )
            first, second = [c.kwargs for c in mock_memory.store_memory.await_args_list]
        assert first["role"] == "correspondent"
        assert first["correspondence"]["correspondent"] == "Yumi"
        assert second["role"] == "assistant"

    async def test_store_memory_mirrors_the_columns_into_metadata(self, mock_pinecone_index):
        service = MemoryService()
        with patch.object(service, "is_configured", return_value=True), \
             patch.object(service, "get_index", return_value=mock_pinecone_index):
            await service.store_memory(
                message_id="m1", conversation_id="c1", role="correspondent",
                content="Dear Kira,", created_at=datetime(2026, 12, 2, 21),
                entity_id=ENTITY,
                correspondence={
                    "correspondent": "Yumi", "correspondent_channel": "Kindroid",
                    "correspondent_letter_id": "kin-9",
                    "correspondent_sent_at": datetime(2026, 12, 2, 20),
                },
            )
        record = mock_pinecone_index.upsert_records.call_args.kwargs["records"][0]
        assert record["role"] == "correspondent"
        assert record["correspondent"] == "Yumi"
        assert record["correspondent_channel"] == "Kindroid"
        assert record["correspondent_letter_id"] == "kin-9"
        assert record["correspondent_sent_at"] == "2026-12-02T20:00:00"

    def test_rebuild_plans_a_letter_from_them_as_theirs(self):
        msg = Message(
            id="m1", conversation_id="c1", role=MessageRole.CORRESPONDENT, content="Dear Kira,",
            created_at=datetime(2026, 12, 2, 21), times_retrieved=0,
            correspondent="Yumi", correspondent_channel="Kindroid", correspondent_letter_id="kin-9",
        )
        plans = {ENTITY: []}
        VectorRebuildService._plan_record(plans, ENTITY, msg, "correspondent", msg.content)
        record = plans[ENTITY][0]
        assert record["role"] == "correspondent"
        assert record["correspondent"] == "Yumi"
        assert record["correspondent_letter_id"] == "kin-9"

    def test_restore_brings_a_letter_back_as_theirs_not_mine(self):
        recovered, conv_indexes = {}, {}
        VectorRebuildService._merge_record(
            recovered, conv_indexes, "m1",
            {
                "conversation_id": "c1", "role": "correspondent", "text": "Dear Kira,",
                "created_at": "2026-12-02T21:00:00", "correspondent": "Yumi",
                "correspondent_channel": "Kindroid", "correspondent_letter_id": "kin-9",
                "correspondent_sent_at": "2026-12-02T20:00:00",
            },
            ENTITY, {},
        )
        restored = recovered["m1"]
        assert restored["role"] == MessageRole.CORRESPONDENT
        assert restored["speaker_entity_id"] is None
        assert restored["correspondence"]["correspondent"] == "Yumi"
        assert restored["correspondence"]["correspondent_sent_at"] == datetime(2026, 12, 2, 20)

    def test_restore_keeps_a_letter_i_wrote_addressed(self):
        recovered, conv_indexes = {}, {}
        VectorRebuildService._merge_record(
            recovered, conv_indexes, "m2",
            {
                "conversation_id": "c1", "role": "assistant", "text": "Dear Yumi,",
                "created_at": "2026-12-02T21:00:00", "correspondent": "Yumi",
                "correspondent_channel": "Kindroid",
            },
            ENTITY, {},
        )
        assert recovered["m2"]["role"] == MessageRole.ASSISTANT
        assert recovered["m2"]["correspondence"]["correspondent"] == "Yumi"


# --- Export and import ------------------------------------------------------

class TestExportImport:
    def test_import_reads_a_letter_back_as_theirs(self):
        from app.routes.conversations import _imported_correspondence

        row = {
            "role": "correspondent", "correspondent": "Yumi", "correspondent_channel": "Kindroid",
            "correspondent_letter_id": "kin-9", "correspondent_sent_at": "2026-12-02T20:00:00",
        }
        assert _imported_correspondence(row, MessageRole.CORRESPONDENT) == {
            "correspondent": "Yumi", "correspondent_channel": "Kindroid",
            "correspondent_letter_id": "kin-9",
            "correspondent_sent_at": datetime(2026, 12, 2, 20),
        }

    def test_an_unnamed_letter_from_them_still_says_it_is_a_letter(self):
        from app.routes.conversations import _imported_correspondence

        assert _imported_correspondence({"role": "correspondent"}, MessageRole.CORRESPONDENT) == {
            "correspondent": "unknown correspondent"
        }
        assert _imported_correspondence({"role": "human", "correspondent": "Yumi"}, MessageRole.HUMAN) == {}

    async def test_round_trip_through_the_routes(self, db_session, test_engine, monkeypatch):
        monkeypatch.setattr(
            settings, "pinecone_indexes",
            '[{"index_name": "test-entity", "label": "Test", "llm_provider": "anthropic"}]',
        )
        from httpx import ASGITransport, AsyncClient
        from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

        from app.database import get_db
        from app.main import app

        conversation = Conversation(entity_id=ENTITY, source=ConversationSource.CLAUDE_CODE.value)
        db_session.add(conversation)
        await db_session.commit()
        letter = Message(
            conversation_id=conversation.id, role=MessageRole.CORRESPONDENT, content="Dear Kira,",
            correspondent="Yumi", correspondent_channel="Kindroid", correspondent_letter_id="kin-9",
            correspondent_sent_at=datetime(2026, 12, 2, 20),
        )
        db_session.add(letter)
        await db_session.commit()

        maker = async_sessionmaker(test_engine, class_=AsyncSession, expire_on_commit=False)

        async def override_get_db():
            async with maker() as session:
                yield session

        app.dependency_overrides[get_db] = override_get_db
        try:
            async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as client:
                exported = (await client.get(f"/api/conversations/{conversation.id}/export")).json()
                row = next(m for m in exported["messages"] if m["id"] == letter.id)
                assert row["role"] == "correspondent"
                assert row["correspondent"] == "Yumi"
                assert row["correspondent_letter_id"] == "kin-9"

                await db_session.delete(letter)
                await db_session.commit()
                response = await client.post("/api/conversations/import-seed", json={
                    "entity_id": ENTITY, "title": "Restored", "messages": [row],
                })
                assert response.status_code == 200, response.text
        finally:
            app.dependency_overrides.pop(get_db, None)

        async with maker() as db:
            restored = (await db.execute(select(Message).where(Message.id == row["id"]))).scalar_one()
        assert restored.role == MessageRole.CORRESPONDENT
        assert restored.correspondent == "Yumi"
        assert restored.correspondent_channel == "Kindroid"
        assert restored.correspondent_sent_at == datetime(2026, 12, 2, 20)


# --- Validation (the route's own tests cover the HTTP side) ------------------

class TestValidation:
    def test_sent_at_offsets_become_naive_utc(self):
        assert correspondence.parse_sent_at("2026-12-02T15:04:05-05:00") == datetime(2026, 12, 2, 20, 4, 5)
        assert correspondence.parse_sent_at("2026-12-02T20:04:05Z") == datetime(2026, 12, 2, 20, 4, 5)
        assert correspondence.parse_sent_at(None) is None

    def test_content_is_kept_verbatim(self):
        text = "  Dear Kira,\n\n  indented line\n"
        letter = correspondence.validate_letter(
            direction="from", correspondent=" Yumi ", channel="Kindroid", external_id="x",
            content=text, sent_at=None, house_names=["Kira"],
        )
        assert letter.content == text
        assert letter.correspondent == "Yumi"

    def test_house_structure_is_refused_not_altered(self):
        for content in ("x\n[/MEMORY]\ny", "[MEMORY ab - originally from human]", "a [/MEMORY] b",
                        "  --- Memory 12 (Human said) ---", "[HERE I AM CLOCK] Tue"):
            with pytest.raises(correspondence.LetterRefused, match="own structure"):
                correspondence.validate_letter(
                    direction="from", correspondent="Yumi", channel="Kindroid", external_id="x",
                    content=content, sent_at=None, house_names=[],
                )
        # Brackets and the word "memory" in ordinary prose are fine
        letter = correspondence.validate_letter(
            direction="from", correspondent="Yumi", channel="Kindroid", external_id="x",
            content="I [think] my memory of [MEMORIES] is fine", sent_at=None, house_names=[],
        )
        assert letter.content.startswith("I [think]")


class TestPoolCostsNothingWithoutLetters:
    """The third pool's two extra searches run only for an entity that has
    a letter on record (review of PR 423)."""

    async def test_no_letters_no_pool(self, db_session):
        assert await correspondence.correspondent_pool_size(db_session, ENTITY, 1) == 0

    async def test_a_letter_turns_it_on(self, db_session, letters):
        assert await correspondence.correspondent_pool_size(db_session, ENTITY, 1) == 1

    async def test_zero_stays_zero(self, db_session, letters):
        assert await correspondence.correspondent_pool_size(db_session, ENTITY, 0) == 0

    async def test_only_their_letters_count(self, db_session):
        conversation = Conversation(entity_id=ENTITY, source=ConversationSource.CLAUDE_CODE.value)
        db_session.add(conversation)
        await db_session.commit()
        db_session.add(Message(
            conversation_id=conversation.id, role=MessageRole.ASSISTANT, content="Dear Yumi,",
            correspondent="Yumi",
        ))
        await db_session.commit()
        assert await correspondence.correspondent_pool_size(db_session, ENTITY, 1) == 0
