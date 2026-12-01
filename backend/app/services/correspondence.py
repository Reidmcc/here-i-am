"""
Letters with outside correspondents.

An outside correspondent is an AI entity who lives outside this house: a
Kin on another platform, say, with its own memory in its own home. Letters
between it and the entity are recorded into one of the entity's Claude Code
conversations by POST /api/claude-code/correspondence, which a channel-
specific Claude Code mod calls (the mod fetches and sends; this module only
records). Nothing here knows any channel: "Kindroid" is a string the mod
passes.

Two directions, two kinds of row:

- A letter FROM the correspondent is role=CORRESPONDENT. Their words are
  neither the human's nor the entity's, and every surface says whose they
  are ("originally from Yumi (a letter to you, through Kindroid)"). The
  reason this is a server endpoint rather than something the entity writes
  down itself: the record of what the correspondent said must reach the
  archive through something that isn't the entity.
- A letter the entity wrote TO the correspondent is role=ASSISTANT (its own
  words) with the same columns set ("originally from you (a letter you
  wrote to Yumi, ...)").

Recording is idempotent on (entity, channel, correspondent, direction,
external id), names compared without regard to case (casefold, in Python:
SQLite's lower() folds ASCII only), so a retried call or a second fetch of
the same letter returns the row already there.

A letter may not carry a line that would read as this house's own
structure: a memory marker's open or close, an archive reader's header, a
hook block's header. Markers paste a memory's text in raw, so such a line
in a letter could end the letter's marker early and make what follows read
as someone else's words (the human's, say). The letter is refused with the
reason, never altered: what is recorded is verbatim or nothing.
"""

import asyncio
import logging
import unicodedata
from dataclasses import dataclass
from datetime import datetime, timezone
from typing import Dict, Iterable, Optional

from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from app.config import EntityConfig
from app.models import Conversation, Message, MessageRole

logger = logging.getLogger(__name__)

DIRECTION_FROM = "from"  # the correspondent wrote it, to the entity
DIRECTION_TO = "to"  # the entity wrote it, to the correspondent
VALID_DIRECTIONS = (DIRECTION_FROM, DIRECTION_TO)

MAX_NAME_CHARS = 100
MAX_CHANNEL_CHARS = 100
MAX_EXTERNAL_ID_CHARS = 200
MAX_CONTENT_CHARS = 50_000

# Names a correspondent may not go by, because every renderer would then
# misattribute the letter ("originally from you", "Human said").
RESERVED_NAMES = frozenset({
    "you",
    "human",
    "the human",
    "researcher",
    "the researcher",
    "an outside correspondent",
    "unknown correspondent",
})

# Characters the memory markers use as structure ([MEMORY ... - label - ...],
# and the label's own parenthesis)
_STRUCTURAL_CHARS = set('[]()"')

# Line openings that read as the house's own structure (see the module
# docstring), checked on each line with leading whitespace removed, plus the
# marker's close anywhere in the text.
STRUCTURE_LINE_PREFIXES = ("[MEMORY ", "[/MEMORY]", "--- Memory ", "[HERE I AM")
STRUCTURE_ANYWHERE = ("[/MEMORY]",)

# Which entities have any letter from a correspondent, once seen: the third
# retrieval pool searches only for these, so a deployment that never had a
# correspondent pays nothing for it. Positive results only (letters are
# added, not removed, in ordinary use); a negative is checked again.
_entities_with_letters: set = set()

# One lock for every recording: the idempotency check and the insert must
# not interleave, and letters are few enough that one lock costs nothing.
_record_lock = asyncio.Lock()


class LetterRefused(ValueError):
    """A letter that can't be recorded as given; the message says why, in
    words the calling mod can show its user."""


class LetterAlreadyRecorded(Exception):
    """The external id is already recorded, with different words."""

    def __init__(self, message: Message):
        super().__init__(str(message.id))
        self.message = message


@dataclass
class LetterIn:
    direction: str
    correspondent: str
    channel: str
    external_id: str
    content: str
    sent_at: Optional[datetime]  # naive UTC


@dataclass
class LetterRecorded:
    message: Message
    created: bool  # False: this letter was already recorded, nothing written


def _clean_label(value: Optional[str], what: str, limit: int) -> str:
    text = unicodedata.normalize("NFC", (value or "").strip())
    if not text:
        raise LetterRefused(f"{what} is empty.")
    if len(text) > limit:
        raise LetterRefused(f"{what} is longer than {limit} characters.")
    if any(unicodedata.category(ch).startswith("C") for ch in text):
        raise LetterRefused(f"{what} contains a line break or control character.")
    if any(ch in _STRUCTURAL_CHARS for ch in text):
        raise LetterRefused(
            f"{what} contains one of [ ] ( ) \", which the memory markers use as structure."
        )
    return text


def parse_sent_at(value: Optional[str]) -> Optional[datetime]:
    """An ISO 8601 moment WITH an offset ('2026-12-02T15:04:05Z',
    '...-05:00'), as naive UTC; None for none. A moment without an offset is
    refused: the channel's clock is not this server's, and guessing a zone
    would put a wrong time on the record."""
    if value is None or not str(value).strip():
        return None
    raw = str(value).strip()
    if raw.endswith(("Z", "z")):
        raw = raw[:-1] + "+00:00"
    try:
        moment = datetime.fromisoformat(raw)
    except ValueError:
        raise LetterRefused(f"sent_at '{value}' is not an ISO 8601 moment.") from None
    if moment.tzinfo is None:
        raise LetterRefused(
            f"sent_at '{value}' has no offset; give one (e.g. 'Z' or '-05:00')."
        )
    return moment.astimezone(timezone.utc).replace(tzinfo=None)


def validate_letter(
    *,
    direction: str,
    correspondent: str,
    channel: str,
    external_id: str,
    content: str,
    sent_at: Optional[str],
    house_names: Iterable[str],
) -> LetterIn:
    """The letter as it will be recorded, or LetterRefused saying why not.

    house_names: the names of the entities that live in this house (labels
    and index names). A correspondent lives outside it, so a letter under
    one of those names would be another entity's words filed as a
    stranger's; refused."""
    direction = (direction or "").strip().lower()
    if direction not in VALID_DIRECTIONS:
        raise LetterRefused("direction must be 'from' (they wrote it) or 'to' (you wrote it).")
    name = _clean_label(correspondent, "correspondent", MAX_NAME_CHARS)
    folded = name.casefold()
    if folded in RESERVED_NAMES:
        raise LetterRefused(
            f"'{name}' can't be a correspondent's name: every surface would read it "
            "as someone in this house."
        )
    if folded in {n.casefold() for n in house_names if n}:
        raise LetterRefused(
            f"'{name}' is the name of an entity in this house; a correspondent "
            "lives outside it."
        )
    channel_name = _clean_label(channel, "channel", MAX_CHANNEL_CHARS)
    letter_id = (external_id or "").strip()
    if not letter_id:
        raise LetterRefused("external_id is empty; it is what makes recording idempotent.")
    if len(letter_id) > MAX_EXTERNAL_ID_CHARS:
        raise LetterRefused(f"external_id is longer than {MAX_EXTERNAL_ID_CHARS} characters.")
    if any(unicodedata.category(ch).startswith("C") for ch in letter_id):
        raise LetterRefused("external_id contains a line break or control character.")
    if not (content or "").strip():
        raise LetterRefused("The letter is empty.")
    structure = _structure_line(content)
    if structure:
        raise LetterRefused(
            f"The letter has a line that would read as this house's own structure "
            f"({structure!r}): inside a memory it could make what follows read as "
            "someone else's words."
        )
    if len(content) > MAX_CONTENT_CHARS:
        raise LetterRefused(f"The letter is longer than {MAX_CONTENT_CHARS} characters.")
    return LetterIn(
        direction=direction,
        correspondent=name,
        channel=channel_name,
        external_id=letter_id,
        content=content,
        sent_at=parse_sent_at(sent_at),
    )


def _structure_line(content: str):
    """The first piece of the letter that reads as house structure, or None."""
    for marker in STRUCTURE_ANYWHERE:
        if marker in content:
            return marker
    for line in content.splitlines():
        stripped = line.lstrip()
        for prefix in STRUCTURE_LINE_PREFIXES:
            if stripped.startswith(prefix):
                return prefix
    return None


def role_for(direction: str) -> MessageRole:
    return MessageRole.CORRESPONDENT if direction == DIRECTION_FROM else MessageRole.ASSISTANT


async def find_recorded_letter(
    db: AsyncSession, entity_id: str, letter: LetterIn
) -> Optional[Message]:
    """The row already recording this letter for this entity, in any of its
    conversations, or None. SQL narrows on what compares exactly (the
    letter id, which is indexed, the direction and the entity); the names
    are compared here with casefold(), since SQLite's lower() folds ASCII
    only and a stored "Élise" would never meet an incoming one."""
    result = await db.execute(
        select(Message)
        .join(Conversation, Conversation.id == Message.conversation_id)
        .where(
            Conversation.entity_id == entity_id,
            Message.correspondent_letter_id == letter.external_id,
            Message.role == role_for(letter.direction),
        )
        .order_by(Message.created_at)
    )
    channel = letter.channel.casefold()
    name = letter.correspondent.casefold()
    for message in result.scalars():
        if (
            (message.correspondent_channel or "").casefold() == channel
            and (message.correspondent or "").casefold() == name
        ):
            return message
    return None


async def entity_has_letters(db: AsyncSession, entity_id: Optional[str]) -> bool:
    """Whether any letter from a correspondent is recorded for this entity
    (unknown entity: True, so the pool is never turned off by a guess)."""
    if not entity_id:
        return True
    if entity_id in _entities_with_letters:
        return True
    found = (await db.execute(
        select(Message.id)
        .join(Conversation, Conversation.id == Message.conversation_id)
        .where(
            Conversation.entity_id == entity_id,
            Message.role == MessageRole.CORRESPONDENT,
        )
        .limit(1)
    )).first()
    if found:
        _entities_with_letters.add(entity_id)
    return bool(found)


async def correspondent_pool_size(
    db: AsyncSession, entity_id: Optional[str], configured: int
) -> int:
    """How many letters the third retrieval pool may give this entity:
    the configured number, or 0 when the entity has no letters at all (so
    its two extra searches are skipped)."""
    if configured <= 0:
        return 0
    return configured if await entity_has_letters(db, entity_id) else 0


async def record_letter(
    db: AsyncSession,
    conversation: Conversation,
    entity: EntityConfig,
    letter: LetterIn,
    persist,
    count_tokens,
) -> LetterRecorded:
    """Record `letter` into `conversation`, or return the row that already
    records it. `persist` is claude_code_mode.persist_and_vectorize_message
    (passed in so this module stays free of the Claude Code machinery).

    A letter already recorded with different words is refused rather than
    returned: the channel's id named one letter, and two texts under it
    means one of them is not that letter."""
    async with _record_lock:
        existing = await find_recorded_letter(db, entity.index_name, letter)
        if existing is not None:
            if existing.content != letter.content:
                raise LetterAlreadyRecorded(existing)
            return LetterRecorded(message=existing, created=False)
        correspondence: Dict[str, object] = {
            "correspondent": letter.correspondent,
            "correspondent_channel": letter.channel,
            "correspondent_letter_id": letter.external_id,
            "correspondent_sent_at": letter.sent_at,
        }
        message = await persist(
            db,
            conversation,
            entity,
            role=role_for(letter.direction),
            content=letter.content,
            token_count=count_tokens(letter.content),
            correspondence=correspondence,
        )
        if letter.direction == DIRECTION_FROM:
            _entities_with_letters.add(entity.index_name)
    logger.info(
        "[CORRESPONDENCE] Recorded a letter %s %s (%s, id %s) as message %s in "
        "conversation %s",
        "from" if letter.direction == DIRECTION_FROM else "to",
        letter.correspondent,
        letter.channel,
        letter.external_id[:40],
        message.id,
        str(conversation.id)[:8],
    )
    return LetterRecorded(message=message, created=True)
