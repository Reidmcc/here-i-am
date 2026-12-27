"""
A store into the memory index must not fail silently or for good (issue #437).

On the laptop deployment the first Pinecone call after a couple of quiet
minutes failed with "Connection reset by peer" (a store) or "Failed to
connect; did you specify the correct index name?" (a search): a pooled
keep-alive connection the network had dropped while idle, used again. The
client's default urllib3 retry never repeats a POST after the request was
sent, and both calls are POSTs. A failed store was then lost from recall by
meaning with nothing saying so.

Covered here:
- the transport: a local server that resets every pooled connection on its
  second use reproduces the failure with the client's defaults, and the
  retry policy the app gives the client gets through it;
- the error text: a dropped connection is named as one;
- the queue: a failed store is kept and stored later, and dropped when the
  message is gone or has changed;
- the report: /retrieve says which of its rows missed the index and which
  earlier ones were repaired, and the hook prints it;
- the backfill: a rebuild limited to what the index lacks.
"""
import json
import os
import socket
import struct
import subprocess
import sys
import threading
import uuid
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timedelta
from pathlib import Path

import pytest
from httpx import ASGITransport, AsyncClient
from pinecone import Pinecone
from pinecone.exceptions import PineconeApiException, ServiceException
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from app.config import settings
from app.database import get_db
from app.main import app
from app.models import Conversation, Message, MessageRole, PendingMemoryStore
from app.services.memory_service import (
    MAX_STORE_REFUSALS,
    STORED_TOMBSTONE_DAYS,
    MemoryService,
    describe_pinecone_error,
    memory_service,
    pinecone_retry_policy,
)
from app.services.vector_rebuild_service import VectorRebuildService
from tests.hook_clock import PIN_CLOCK, without_clock

HOOKS_DIR = Path(__file__).resolve().parents[2] / "claude-code-mode" / "hooks"

TEST_ENTITY_INDEXES = (
    '[{"index_name": "test-entity", "label": "Test Entity", '
    '"description": "Test entity", "llm_provider": "anthropic"}]'
)


# ---------------------------------------------------------------------------
# The transport: connections the network forgot while idle
# ---------------------------------------------------------------------------


class ForgetfulServer:
    """Answers each connection's first request, then resets the connection
    when the next request arrives on it: what a client sees when a NAT or
    load balancer dropped an idle keep-alive connection without telling it
    (the reset comes only once the client sends again)."""

    def __init__(self):
        self.listener = socket.socket()
        self.listener.bind(("127.0.0.1", 0))
        self.listener.listen(64)
        self.resets = 0
        self._lock = threading.Lock()
        threading.Thread(target=self._serve, daemon=True).start()

    @property
    def host(self) -> str:
        return f"http://127.0.0.1:{self.listener.getsockname()[1]}"

    def _serve(self):
        while True:
            try:
                conn, _ = self.listener.accept()
            except OSError:
                return
            threading.Thread(target=self._handle, args=(conn,), daemon=True).start()

    @staticmethod
    def _read_request(conn):
        data = b""
        while b"\r\n\r\n" not in data:
            chunk = conn.recv(65536)
            if not chunk:
                return None
            data += chunk
        head, _, body = data.partition(b"\r\n\r\n")
        length = 0
        for line in head.split(b"\r\n"):
            if line.lower().startswith(b"content-length:"):
                length = int(line.split(b":")[1])
        while len(body) < length:
            body += conn.recv(65536)
        return head.split(b"\r\n")[0]

    def _handle(self, conn):
        line = self._read_request(conn)
        if line is None:
            conn.close()
            return
        if b"/search" in line:
            payload = json.dumps({"result": {"hits": []}, "usage": {"read_units": 1}}).encode()
            status = b"200 OK"
        else:
            payload = b"{}"
            status = b"201 Created"
        conn.sendall(
            b"HTTP/1.1 " + status + b"\r\nContent-Type: application/json\r\n"
            b"Content-Length: " + str(len(payload)).encode()
            + b"\r\nConnection: keep-alive\r\n\r\n" + payload
        )
        try:
            conn.recv(1)  # the next request on this connection
        except OSError:
            return
        with self._lock:
            self.resets += 1
        conn.setsockopt(socket.SOL_SOCKET, socket.SO_LINGER, struct.pack("ii", 1, 0))
        conn.close()

    def close(self):
        self.listener.close()


@pytest.fixture
def forgetful_server():
    server = ForgetfulServer()
    yield server
    server.close()


RECORD = {"_id": "a", "text": "hello"}


def _search(index):
    return index.search(namespace="", query={"inputs": {"text": "x"}, "top_k": 2})


def _fill_pool(index, n=4):
    """Open n pooled connections at once, each used once (and so each
    reset on its next use)."""
    with ThreadPoolExecutor(n) as pool:
        list(pool.map(lambda _: index.upsert_records(namespace="", records=[RECORD]), range(n)))


class TestTransportRetry:
    def test_the_default_client_fails_on_a_forgotten_connection(self, forgetful_server):
        # The reproduction: without the app's policy, the first call after
        # the connection was forgotten fails the way the journal showed
        index = Pinecone(api_key="test").Index(host=forgetful_server.host)
        index.upsert_records(namespace="", records=[RECORD])
        with pytest.raises(Exception) as store_error:
            index.upsert_records(namespace="", records=[RECORD])
        # "('Connection aborted.', ConnectionResetError(104, ...))" in the
        # journal; by timing the socket error may be RemoteDisconnected
        assert "Connection aborted." in str(store_error.value)

        index.upsert_records(namespace="", records=[RECORD])  # a fresh connection
        with pytest.raises(Exception) as search_error:
            _search(index)
        assert "did you specify the correct index name" in str(search_error.value)

    def test_the_app_client_gets_through_a_whole_pool_of_them(
        self, forgetful_server, monkeypatch
    ):
        monkeypatch.setattr(settings, "pinecone_api_key", "test")
        service = MemoryService()
        index = service.pc.Index(host=forgetful_server.host)
        _fill_pool(index)
        # Every pooled connection is now dead; a store and six searches at
        # once, as a recorded prompt makes, all land
        index.upsert_records(namespace="", records=[RECORD])
        with ThreadPoolExecutor(6) as pool:
            results = list(pool.map(lambda _: _search(index), range(6)))
        assert len(results) == 6
        assert forgetful_server.resets >= 4

    def test_the_policy_retries_any_verb_past_the_pool_size(self):
        policy = pinecone_retry_policy()
        assert policy.allowed_methods is None
        # One retry reaches a fresh connection for a lone call; the rest is a
        # margin for concurrent calls taking the fresh slot first
        assert policy.read >= 3
        assert policy.status == 0  # an HTTP error answer is not retried


class TestErrorText:
    def test_a_dropped_connection_is_named(self, forgetful_server):
        index = Pinecone(api_key="test").Index(host=forgetful_server.host)
        index.upsert_records(namespace="", records=[RECORD])
        try:
            _search(index)
        except Exception as e:
            text = describe_pinecone_error(e)
        assert text.startswith("connection to Pinecone dropped (")
        # Which one the client sees depends on timing (a reset that lands
        # before the response read, or after it began); both are a drop
        assert "ConnectionResetError" in text or "RemoteDisconnected" in text
        assert "index name" not in text

    def test_a_store_reset_is_named_too(self):
        from urllib3.exceptions import ProtocolError

        error = ProtocolError(
            "Connection aborted.", ConnectionResetError(104, "Connection reset by peer")
        )
        assert describe_pinecone_error(error).startswith("connection to Pinecone dropped")

    def test_other_errors_pass_through(self):
        assert describe_pinecone_error(ValueError("bad filter")) == "bad filter"


# ---------------------------------------------------------------------------
# The queue
# ---------------------------------------------------------------------------


class FakeIndex:
    """A Pinecone index whose upserts fail with a reset while `failures` is
    positive, and always refuse the ids in `refused` (as Pinecone answers a
    record over its size limit)."""

    def __init__(self, failures=0):
        self.failures = failures
        self.refused = set()
        self.status = None  # an HTTP status every upsert answers with
        self.records = {}
        self.upserts = 0

    def upsert_records(self, namespace, records):
        self.upserts += 1
        if self.failures > 0:
            self.failures -= 1
            raise ConnectionResetError(104, "Connection reset by peer")
        if self.status:
            # Pinecone answering about itself: an outage, a rate limit
            raise (ServiceException if self.status >= 500 else PineconeApiException)(
                status=self.status, reason="Service Unavailable"
            )
        for record in records:
            if record["_id"] in self.refused:
                raise PineconeApiException(
                    status=400, reason="Bad Request: metadata size exceeds the limit"
                )
        for record in records:
            self.records[record["_id"]] = dict(record)

    def delete(self, ids=None, delete_all=False, namespace=None):
        if delete_all:
            self.records.clear()
        for mid in ids or []:
            self.records.pop(mid, None)

    def search(self, namespace, query):
        class Result:
            class result:
                hits = []
        return Result()

    def fetch(self, ids, namespace=None):
        class Response:
            vectors = {i: object() for i in ids if i in self.records}
        return Response()


@pytest.fixture
def fake_index(monkeypatch):
    """memory_service configured with one entity whose index is a FakeIndex."""
    monkeypatch.setattr(settings, "pinecone_api_key", "test")
    monkeypatch.setattr(settings, "pinecone_indexes", TEST_ENTITY_INDEXES)
    monkeypatch.setattr(memory_service, "_pc", None)
    index = FakeIndex()
    monkeypatch.setattr(memory_service, "_indexes", {"test-entity": index})
    return index


async def _message(db, content="hello there"):
    conversation = Conversation(entity_id="test-entity")
    db.add(conversation)
    await db.flush()
    message = Message(
        conversation_id=conversation.id, role=MessageRole.HUMAN, content=content
    )
    db.add(message)
    await db.commit()
    return message


async def _store(db, message, **kwargs):
    return await memory_service.store_memory(
        message_id=str(message.id),
        conversation_id=str(message.conversation_id),
        role="human",
        content=message.content,
        created_at=message.created_at,
        entity_id="test-entity",
        db=db,
        **kwargs,
    )


async def _pending(db):
    return (await db.execute(select(PendingMemoryStore))).scalars().all()


class TestQueue:
    async def test_a_failed_store_is_queued_and_stored_later(self, db_session, fake_index):
        message = await _message(db_session)
        fake_index.failures = 1
        assert await _store(db_session, message) is False

        [row] = await _pending(db_session)
        assert row.message_id == str(message.id)
        assert row.entity_id == "test-entity"
        assert row.state == "pending"
        assert row.record["text"] == "hello there"
        assert "connection to Pinecone dropped" in row.last_error

        result = await memory_service.retry_pending_stores(db_session, "test-entity")
        assert result["stored"] == [str(message.id)]
        assert result["remaining"] == 0
        assert fake_index.records[str(message.id)]["role"] == "human"
        # A tombstone waits for a prompt to report it, holding no words
        [row] = await _pending(db_session)
        assert row.state == "stored"
        assert row.record == {}

        report = await memory_service.take_index_reports(db_session, "test-entity")
        assert report["repaired"] == [str(message.id)]
        assert await _pending(db_session) == []
        report = await memory_service.take_index_reports(db_session, "test-entity")
        assert report["repaired"] == []

    async def test_a_network_failure_stops_the_pass_and_the_row_goes_to_the_back(
        self, db_session, fake_index
    ):
        first = await _message(db_session, "first")
        second = await _message(db_session, "second")
        fake_index.failures = 3
        await _store(db_session, first)
        await _store(db_session, second)

        result = await memory_service.retry_pending_stores(db_session, "test-entity")
        # The next row would meet the same network
        assert result["failed"] == [str(first.id)]
        assert result["stored"] == []
        assert result["remaining"] == 2
        assert "Connection reset by peer" in result["error"]
        row = await db_session.get(PendingMemoryStore, (str(first.id), "test-entity"))
        assert row.attempts == 2

        # Least recently tried first: the one just tried waits its turn
        result = await memory_service.retry_pending_stores(db_session, "test-entity")
        assert result["stored"] == [str(second.id), str(first.id)]
        assert result["remaining"] == 0

    async def test_one_refused_record_never_blocks_the_rest(self, db_session, fake_index):
        refused = await _message(db_session, "the record Pinecone will never take")
        ordinary = await _message(db_session, "an ordinary message that hit a reset")
        fake_index.refused.add(str(refused.id))
        await _store(db_session, refused)
        fake_index.failures = 1
        await _store(db_session, ordinary)

        result = await memory_service.retry_pending_stores(db_session, "test-entity")
        assert result["failed"] == [str(refused.id)]
        assert result["stored"] == [str(ordinary.id)]
        assert str(ordinary.id) in fake_index.records

        # After MAX_STORE_REFUSALS it is given up on, and said once
        for _ in range(MAX_STORE_REFUSALS):
            result = await memory_service.retry_pending_stores(db_session, "test-entity")
        row = await db_session.get(PendingMemoryStore, (str(refused.id), "test-entity"))
        assert row.state == "refused"
        assert row.refusals == MAX_STORE_REFUSALS
        assert row.record["text"] == "the record Pinecone will never take"
        assert await memory_service.count_pending_stores(db_session) == 0
        upserts = fake_index.upserts
        await memory_service.retry_pending_stores(db_session, "test-entity")
        assert fake_index.upserts == upserts  # no longer retried

        report = await memory_service.take_index_reports(db_session, "test-entity")
        assert report["refused"] == [str(refused.id)]
        assert "metadata size exceeds the limit" in report["refused_error"]
        assert report["repaired"] == [str(ordinary.id)]
        again = await memory_service.take_index_reports(db_session, "test-entity")
        assert again["refused"] == []

    @pytest.mark.parametrize("status", [503, 500, 429, 401, 403, 408])
    async def test_a_pinecone_incident_never_turns_rows_into_refused(
        self, db_session, fake_index, status
    ):
        message = await _message(db_session, "an ordinary message, stored during the incident")
        fake_index.status = status
        await _store(db_session, message)
        for _ in range(MAX_STORE_REFUSALS * 2):
            await memory_service.retry_pending_stores(db_session)
        row = await db_session.get(PendingMemoryStore, (str(message.id), "test-entity"))
        assert row.state == "pending"
        assert row.refusals == 0
        assert row.attempts == 1 + MAX_STORE_REFUSALS * 2

        fake_index.status = None  # Pinecone is back
        result = await memory_service.retry_pending_stores(db_session)
        assert result["stored"] == [str(message.id)]
        assert str(message.id) in fake_index.records

    async def test_an_incident_ends_the_pass(self, db_session, fake_index):
        first = await _message(db_session, "first")
        second = await _message(db_session, "second")
        fake_index.status = 503
        await _store(db_session, first)
        await _store(db_session, second)
        upserts = fake_index.upserts
        result = await memory_service.retry_pending_stores(db_session)
        assert result["failed"] == [str(first.id)]
        assert fake_index.upserts == upserts + 1  # the second was not tried

    async def test_an_index_that_wont_open_is_never_counted(
        self, db_session, fake_index, monkeypatch
    ):
        message = await _message(db_session)
        fake_index.failures = 1
        await _store(db_session, message)
        monkeypatch.setattr(memory_service, "get_index", lambda entity_id=None: None)
        for _ in range(MAX_STORE_REFUSALS * 2):
            await memory_service.retry_pending_stores(db_session)
        row = await db_session.get(PendingMemoryStore, (str(message.id), "test-entity"))
        assert row.state == "pending"
        assert row.refusals == 0
        assert row.last_error == "could not open the Pinecone index"

    def test_what_counts_as_the_records_fault(self):
        from app.services.memory_service import is_record_refusal

        assert is_record_refusal(PineconeApiException(status=400, reason="Bad Request"))
        assert is_record_refusal(PineconeApiException(status=413, reason="Too Large"))
        for status in (401, 403, 408, 429, 500, 503):
            assert not is_record_refusal(PineconeApiException(status=status, reason="x"))
        assert not is_record_refusal(ConnectionResetError(104, "reset"))

    async def test_a_deleted_message_is_dropped(self, db_session, fake_index):
        message = await _message(db_session)
        fake_index.failures = 1
        await _store(db_session, message)
        await db_session.delete(message)
        await db_session.commit()

        result = await memory_service.retry_pending_stores(db_session)
        assert result["dropped"] == [str(message.id)]
        assert fake_index.records == {}
        assert await _pending(db_session) == []

    async def test_a_deleted_message_does_not_wait_behind_a_failing_row(
        self, db_session, fake_index
    ):
        # The words of a message deleted while queued leave at once, even
        # when the pass never reaches its row
        blocker = await _message(db_session, "tried first, meets the outage")
        deleted = await _message(db_session, "deleted while it waited")
        fake_index.failures = 10
        await _store(db_session, blocker)
        await _store(db_session, deleted)
        await db_session.delete(deleted)
        await db_session.commit()

        result = await memory_service.retry_pending_stores(db_session, limit=1)
        assert result["dropped"] == [str(deleted.id)]
        assert [row.message_id for row in await _pending(db_session)] == [str(blocker.id)]

    async def test_a_refused_row_of_a_deleted_message_is_dropped(
        self, db_session, fake_index
    ):
        message = await _message(db_session)
        fake_index.refused.add(str(message.id))
        await _store(db_session, message)
        for _ in range(MAX_STORE_REFUSALS):
            await memory_service.retry_pending_stores(db_session)
        await db_session.delete(message)
        await db_session.commit()
        await memory_service.retry_pending_stores(db_session)
        assert await _pending(db_session) == []

    async def test_a_changed_message_is_not_stored_with_its_old_text(
        self, db_session, fake_index
    ):
        message = await _message(db_session, "the old words")
        fake_index.failures = 1
        await _store(db_session, message)
        message.content = "the edited words"
        await db_session.commit()

        result = await memory_service.retry_pending_stores(db_session)
        assert result["dropped"] == [str(message.id)]
        assert fake_index.records == {}

    async def test_a_later_failed_store_replaces_the_record(self, db_session, fake_index):
        message = await _message(db_session, "the old words")
        fake_index.failures = 2
        await _store(db_session, message)
        message.content = "the edited words"
        await db_session.commit()
        await _store(db_session, message)

        [row] = await _pending(db_session)
        assert row.record["text"] == "the edited words"
        assert row.attempts == 2
        result = await memory_service.retry_pending_stores(db_session)
        assert result["stored"] == [str(message.id)]
        assert fake_index.records[str(message.id)]["text"] == "the edited words"

    async def test_without_a_session_nothing_is_queued(self, db_session, fake_index):
        message = await _message(db_session)
        fake_index.failures = 1
        assert await memory_service.store_memory(
            message_id=str(message.id),
            conversation_id=str(message.conversation_id),
            role="human",
            content=message.content,
            created_at=message.created_at,
            entity_id="test-entity",
        ) is False
        assert await _pending(db_session) == []


class TestSweep:
    async def test_one_pass_stores_every_entitys_queue(
        self, db_session, test_engine, fake_index
    ):
        from app.main import repair_memory_index_once

        message = await _message(db_session)
        fake_index.failures = 1
        await _store(db_session, message)
        maker = async_sessionmaker(test_engine, class_=AsyncSession, expire_on_commit=False)

        result = await repair_memory_index_once(maker)
        assert result["stored"] == [str(message.id)]
        assert str(message.id) in fake_index.records

    async def test_an_uncollected_tombstone_goes_after_a_week(
        self, db_session, test_engine, fake_index
    ):
        from app.main import repair_memory_index_once

        message = await _message(db_session)
        fake_index.failures = 1
        await _store(db_session, message)
        await memory_service.retry_pending_stores(db_session)
        [row] = await _pending(db_session)
        row.state_at = datetime.utcnow() - timedelta(days=STORED_TOMBSTONE_DAYS + 1)
        await db_session.commit()

        maker = async_sessionmaker(test_engine, class_=AsyncSession, expire_on_commit=False)
        await repair_memory_index_once(maker)
        db_session.expire_all()
        assert await _pending(db_session) == []


class TestNativeWiring:
    """The native routes hand store_memory their session, so a failed
    store there is queued like a Claude Code one."""

    @pytest.fixture
    async def native_client(self, test_engine, fake_index, monkeypatch):
        from app.services import llm_service

        monkeypatch.setattr(llm_service, "count_tokens", lambda text, model=None: len(text) // 4)
        maker = async_sessionmaker(test_engine, class_=AsyncSession, expire_on_commit=False)

        async def override_get_db():
            async with maker() as session:
                yield session

        app.dependency_overrides[get_db] = override_get_db
        async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as c:
            yield c
        app.dependency_overrides.clear()

    async def test_a_failed_store_in_chat_send_is_queued(
        self, native_client, db_session, fake_index, monkeypatch
    ):
        from unittest.mock import AsyncMock, MagicMock

        from app.routes import chat as chat_routes

        conversation = Conversation(entity_id="test-entity")
        db_session.add(conversation)
        await db_session.commit()

        session = MagicMock(entity_id="test-entity", model="test-model")
        monkeypatch.setattr(chat_routes.session_manager, "get_session", lambda _id: session)
        monkeypatch.setattr(
            chat_routes.session_manager,
            "process_message",
            AsyncMock(return_value={
                "content": "a reply", "model": "test-model", "usage": {},
                "new_memories_retrieved": [], "truncated": False,
                "total_memories_in_context": 0, "stop_reason": "end_turn",
            }),
        )
        fake_index.failures = 1  # the human message's store
        response = await native_client.post(
            "/api/chat/send",
            json={"conversation_id": str(conversation.id), "message": "hello"},
        )
        assert response.status_code == 200, response.text
        body = response.json()
        [row] = await _pending(db_session)
        assert row.message_id == str(body["human_message_id"])
        assert row.record["role"] == "human"
        assert str(body["message_id"]) in fake_index.records

    async def test_a_failed_store_in_a_message_edit_is_queued(
        self, native_client, db_session, fake_index
    ):
        message = await _message(db_session, "before the edit")
        fake_index.failures = 1
        response = await native_client.put(
            f"/api/messages/{message.id}", json={"content": "after the edit"}
        )
        assert response.status_code == 200, response.text
        [row] = await _pending(db_session)
        assert row.message_id == str(message.id)
        assert row.record["text"] == "after the edit"


# ---------------------------------------------------------------------------
# The report: /retrieve and the hook
# ---------------------------------------------------------------------------


@pytest.fixture
async def client(test_engine, fake_index, monkeypatch):
    monkeypatch.setattr(settings, "claude_code_mode_enabled", True)
    from app.services import llm_service

    monkeypatch.setattr(llm_service, "count_tokens", lambda text, model=None: len(text) // 4)
    maker = async_sessionmaker(test_engine, class_=AsyncSession, expire_on_commit=False)

    async def override_get_db():
        async with maker() as session:
            yield session

    app.dependency_overrides[get_db] = override_get_db
    async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as c:
        yield c
    app.dependency_overrides.clear()


class TestRetrieveReport:
    async def test_a_prompt_that_missed_the_index_says_so(self, client, fake_index):
        session_id = str(uuid.uuid4())
        fake_index.failures = 1
        body = (await client.post(
            "/api/claude-code/retrieve", json={"session_id": session_id, "prompt": "hello"}
        )).json()
        assert body["human_message_id"]
        assert body["index_store_failed"] == [body["human_message_id"]]
        assert body["index_pending"] == 1
        assert body["index_repaired"] == []

        # The next prompt stores it and says so; its own store lands
        second = (await client.post(
            "/api/claude-code/retrieve", json={"session_id": session_id, "prompt": "again"}
        )).json()
        assert second["index_store_failed"] == []
        assert second["index_repaired"] == [body["human_message_id"]]
        assert second["index_pending"] == 0
        assert body["human_message_id"] in fake_index.records
        assert second["human_message_id"] in fake_index.records

    async def test_a_tick_repairs_too(self, client, fake_index, db_session):
        session_id = str(uuid.uuid4())
        fake_index.failures = 1
        first = (await client.post(
            "/api/claude-code/retrieve", json={"session_id": session_id, "prompt": "hello"}
        )).json()
        tick = (await client.post(
            "/api/claude-code/retrieve", json={"session_id": session_id, "prompt": ""}
        )).json()
        assert tick["retrieval_status"] == "skipped"
        assert tick["index_repaired"] == [first["human_message_id"]]

    async def test_the_sweep_storing_it_first_still_gets_said(
        self, client, fake_index, test_engine
    ):
        from app.main import repair_memory_index_once

        session_id = str(uuid.uuid4())
        fake_index.failures = 1
        first = (await client.post(
            "/api/claude-code/retrieve", json={"session_id": session_id, "prompt": "hello"}
        )).json()
        maker = async_sessionmaker(test_engine, class_=AsyncSession, expire_on_commit=False)
        await repair_memory_index_once(maker)
        second = (await client.post(
            "/api/claude-code/retrieve", json={"session_id": session_id, "prompt": "again"}
        )).json()
        assert second["index_repaired"] == [first["human_message_id"]]

    async def test_a_refused_store_is_said_once(self, client, fake_index, db_session):
        message = await _message(db_session, "too large for the index")
        fake_index.refused.add(str(message.id))
        await _store(db_session, message)
        for _ in range(MAX_STORE_REFUSALS):
            await memory_service.retry_pending_stores(db_session)
        session_id = str(uuid.uuid4())
        body = (await client.post(
            "/api/claude-code/retrieve", json={"session_id": session_id, "prompt": "hello"}
        )).json()
        assert body["index_refused"] == [str(message.id)]
        assert "metadata size" in body["index_refused_error"]
        assert body["index_pending"] == 0
        again = (await client.post(
            "/api/claude-code/retrieve", json={"session_id": session_id, "prompt": "again"}
        )).json()
        assert again["index_refused"] == []

    async def test_a_store_that_lands_reports_nothing(self, client):
        body = (await client.post(
            "/api/claude-code/retrieve",
            json={"session_id": str(uuid.uuid4()), "prompt": "hello"},
        )).json()
        assert body["index_store_failed"] == []
        assert body["index_repaired"] == []
        assert body["index_pending"] == 0
        assert body["index_error"] == ""


def run_hook(body):
    stdin_payload = json.dumps({"session_id": "index-test", "prompt": "hello"})
    code = (
        "import io, json, sys\n"
        "import hook_util\n"
        + PIN_CLOCK
        + f"body = json.loads({json.dumps(json.dumps(body))})\n"
        "def stub(path, payload, timeout=30):\n"
        "    return body\n"
        "hook_util.post_backend = stub\n"
        f"sys.stdin = io.StringIO({json.dumps(stdin_payload)})\n"
        "import user_prompt_submit\n"
        "user_prompt_submit.main()\n"
    )
    env = {**os.environ}
    env.pop("HIM_DISABLE", None)
    result = subprocess.run(
        [sys.executable, "-c", code], capture_output=True, cwd=HOOKS_DIR, env=env, timeout=30
    )
    assert result.returncode == 0, result.stderr.decode()
    return without_clock(result.stdout.decode())


HUMAN_ID = "11111111-2222-3333-4444-555555555555"
EARLIER_ID = "99999999-8888-7777-6666-555555555555"


class TestHookLines:
    def test_a_failed_store_is_loud(self):
        out = run_hook({
            "context": "", "retrieval_status": "ran", "human_message_id": HUMAN_ID,
            "index_store_failed": [HUMAN_ID], "index_pending": 1,
        })
        assert "MEMORY INDEX STORE FAILED for this prompt (11111111)" in out
        assert "IS recorded in the archive" in out
        assert "still waiting" not in out  # the queued one is this prompt

    def test_a_repair_is_said(self):
        out = run_hook({
            "context": "", "retrieval_status": "ran", "human_message_id": HUMAN_ID,
            "index_repaired": [EARLIER_ID],
        })
        assert (
            "Memory index repaired: 1 earlier message that had missed it is "
            "stored now (99999999)." in out
        )

    def test_a_still_waiting_store_is_said_with_its_error(self):
        out = run_hook({
            "context": "", "retrieval_status": "ran", "human_message_id": HUMAN_ID,
            "index_pending": 2, "index_error": "connection to Pinecone dropped (x)",
        })
        assert "2 earlier messages are still waiting to be stored" in out
        assert "connection to Pinecone dropped (x)" in out

    def test_a_refused_store_is_loud(self):
        out = run_hook({
            "context": "", "retrieval_status": "ran", "human_message_id": HUMAN_ID,
            "index_refused": [EARLIER_ID], "index_refused_error": "400 Bad Request",
        })
        assert "MEMORY INDEX GAVE UP on 1 earlier message (99999999)" in out
        assert "(400 Bad Request)" in out
        assert "rebuild-vectors with message_ids" in out
        assert "worth telling the researcher" in out

    def test_a_clean_turn_says_nothing_about_the_index(self):
        out = run_hook({
            "context": "", "retrieval_status": "ran", "human_message_id": HUMAN_ID,
        })
        assert "index" not in out.lower()

    def test_a_failed_retrieval_says_where_the_turn_was_recorded(self):
        out = run_hook({
            "context": "", "retrieval_status": "failed", "human_message_id": HUMAN_ID,
            "retrieval_error": "CandidateSearchError: 2 of 6 memory searches failed",
        })
        assert "This turn's input was recorded in the archive" in out


# ---------------------------------------------------------------------------
# The backfill: what the index lacks
# ---------------------------------------------------------------------------


class TestOnlyMissing:
    async def test_the_gap_report_and_its_repair(self, db_session, fake_index):
        held = await _message(db_session, "already in the index")
        lost = await _message(db_session, "never reached it")
        fake_index.records[str(held.id)] = {"_id": str(held.id)}
        service = VectorRebuildService(memory_service=memory_service)

        report = await service.rebuild_vectors_from_database(
            db_session, dry_run=True, only_missing=True
        )
        [entity] = report["entities"]
        assert entity["missing_ids"] == [str(lost.id)]
        assert entity["records_upserted"] == 0

        result = await service.rebuild_vectors_from_database(
            db_session, dry_run=False, only_missing=True, message_ids=[str(lost.id)]
        )
        assert result["entities"][0]["records_upserted"] == 1
        assert fake_index.records[str(lost.id)]["text"] == "never reached it"

    async def test_created_after_bounds_the_plan(self, db_session, fake_index):
        old = await _message(db_session, "old")
        old.created_at = datetime(2026, 1, 1)
        await db_session.commit()
        new = await _message(db_session, "new")
        service = VectorRebuildService(memory_service=memory_service)
        report = await service.rebuild_vectors_from_database(
            db_session, dry_run=True, only_missing=True, created_after=datetime(2026, 6, 1)
        )
        assert report["entities"][0]["missing_ids"] == [str(new.id)]

    @pytest.mark.parametrize(
        "narrowing",
        [{"message_ids": ["x"]}, {"created_after": datetime(2026, 1, 1)}, {"only_missing": True}],
    )
    async def test_a_wipe_refuses_anything_that_narrows_the_plan(
        self, db_session, fake_index, narrowing
    ):
        held = await _message(db_session, "already in the index")
        fake_index.records[str(held.id)] = {"_id": str(held.id)}
        service = VectorRebuildService(memory_service=memory_service)
        result = await service.rebuild_vectors_from_database(
            db_session, dry_run=False, wipe_first=True, **narrowing
        )
        assert result["errors"] == [
            "wipe_first cannot be combined with message_ids, created_after "
            "or only_missing"
        ]
        assert str(held.id) in fake_index.records  # nothing was wiped

    async def test_a_rebuild_repair_clears_the_queue(self, db_session, fake_index):
        message = await _message(db_session, "refused, then repaired by hand")
        fake_index.refused.add(str(message.id))
        await _store(db_session, message)
        for _ in range(MAX_STORE_REFUSALS):
            await memory_service.retry_pending_stores(db_session)
        fake_index.refused.clear()  # the cause is fixed
        service = VectorRebuildService(memory_service=memory_service)
        await service.rebuild_vectors_from_database(
            db_session, dry_run=False, message_ids=[str(message.id)]
        )
        assert str(message.id) in fake_index.records
        assert await _pending(db_session) == []
