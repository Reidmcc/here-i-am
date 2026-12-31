import re

from sqlalchemy import text
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker, create_async_engine
from sqlalchemy.orm import DeclarativeBase

from app.config import settings


class Base(DeclarativeBase):
    pass


engine = create_async_engine(
    settings.here_i_am_database_url,
    echo=False,  # SQL logging disabled; use logging config if needed
)

async_session_maker = async_sessionmaker(
    engine,
    class_=AsyncSession,
    expire_on_commit=False
)


async def get_db():
    async with async_session_maker() as session:
        try:
            yield session
        finally:
            await session.close()


async def _migrate_messages_role_enum(conn):
    """
    Migrate the messages.role enum to support TOOL_USE and TOOL_RESULT values.

    SQLite stores enums as VARCHAR with a CHECK constraint. To add new enum values,
    we need to recreate the table without the constraint (or with an updated constraint).

    This migration:
    1. Checks if the role column has a CHECK constraint that blocks new values
    2. If so, recreates the table with the updated enum values
    """
    # Check the table's SQL definition to see if there's a CHECK constraint
    result = await conn.execute(text(
        "SELECT sql FROM sqlite_master WHERE type='table' AND name='messages'"
    ))
    row = result.fetchone()
    if not row:
        print("Migration check: messages table not found (will be created)")
        return

    table_sql = row[0]
    print(f"Migration check: messages table schema: {table_sql[:200]}...")

    # Check if the CHECK constraint exists and doesn't include the new values
    # The constraint looks like: CHECK (role IN ('human', 'assistant', 'system'))
    has_check = 'CHECK' in table_sql.upper()
    has_new_roles = 'tool_use' in table_sql.lower() and 'reflection' in table_sql.lower()

    # Also check if role column is too narrow (VARCHAR(9) can't fit 'tool_result' which is 11 chars)
    # Look for patterns like "role VARCHAR(9)" or "role VARCHAR(10)"
    role_varchar_match = re.search(r'role\s+VARCHAR\((\d+)\)', table_sql, re.IGNORECASE)
    role_too_narrow = False
    if role_varchar_match:
        varchar_size = int(role_varchar_match.group(1))
        role_too_narrow = varchar_size < 11  # 'tool_result' is 11 chars
        print(f"Migration check: role column VARCHAR size: {varchar_size}, too narrow: {role_too_narrow}")

    print(f"Migration check: has CHECK constraint: {has_check}, has tool_use/reflection: {has_new_roles}")

    needs_migration = (has_check and not has_new_roles) or role_too_narrow

    if has_check and has_new_roles and 'correspondent' not in table_sql.lower():
        # A role CHECK constraint that predates the correspondent role would
        # refuse every letter from an outside correspondent. SQLAlchemy 2
        # creates no such constraint, and the recreation below (which runs
        # when the constraint lacks tool_use) removes it, so this should
        # never print; it is said rather than fixed because recreating the
        # table here would drop the columns added after it was written.
        print(
            "WARNING: messages.role has a CHECK constraint without "
            "'correspondent'; letters from outside correspondents will fail "
            "to record until it is removed."
        )

    if needs_migration:
        reason = "CHECK constraint" if (has_check and not has_new_roles) else "VARCHAR too narrow"
        print(f"Migrating: Updating messages table for tool_use/tool_result/reflection support (reason: {reason})...")

        # Check which columns exist in the old table
        result = await conn.execute(text("PRAGMA table_info(messages)"))
        existing_columns = [row[1] for row in result.fetchall()]
        has_speaker_entity_id = 'speaker_entity_id' in existing_columns
        has_memory_status = 'memory_status' in existing_columns

        # SQLite migration: recreate table with updated schema
        # Step 0: Clean up any leftover from failed migration
        await conn.execute(text("DROP TABLE IF EXISTS messages_new"))

        # Step 1: Create new table with wider role column (no CHECK constraint)
        # Multi-entity conversations can have speaker labels as roles (e.g., "Claude", "GPT")
        await conn.execute(text("""
            CREATE TABLE messages_new (
                id VARCHAR(36) PRIMARY KEY,
                conversation_id VARCHAR(36) NOT NULL REFERENCES conversations(id),
                role VARCHAR(50) NOT NULL,
                content TEXT NOT NULL,
                created_at DATETIME DEFAULT CURRENT_TIMESTAMP,
                token_count INTEGER,
                times_retrieved INTEGER DEFAULT 0,
                last_retrieved_at DATETIME,
                speaker_entity_id VARCHAR(100),
                memory_status VARCHAR(20)
            )
        """))

        # Step 2: Copy data from old table (only columns that exist in the old schema)
        copy_columns = [
            "id", "conversation_id", "role", "content", "created_at",
            "token_count", "times_retrieved", "last_retrieved_at",
        ]
        if has_speaker_entity_id:
            copy_columns.append("speaker_entity_id")
        if has_memory_status:
            copy_columns.append("memory_status")
        columns_sql = ", ".join(copy_columns)
        await conn.execute(text(
            f"INSERT INTO messages_new ({columns_sql}) SELECT {columns_sql} FROM messages"
        ))

        # Step 3: Drop old table
        await conn.execute(text("DROP TABLE messages"))

        # Step 4: Rename new table
        await conn.execute(text("ALTER TABLE messages_new RENAME TO messages"))

        # Step 5: Recreate indexes if any existed
        await conn.execute(text(
            "CREATE INDEX IF NOT EXISTS ix_messages_conversation_id ON messages(conversation_id)"
        ))

        print("  ✓ Updated messages table to support tool_use and tool_result roles")


async def _migrate_entity_settings(conn):
    """Add per-entity settings columns that postdate the table's creation."""
    result = await conn.execute(text(
        "SELECT name FROM sqlite_master WHERE type='table' AND name='entity_settings'"
    ))
    if not result.fetchone():
        # Table doesn't exist yet, will be created by create_all
        return

    result = await conn.execute(text("PRAGMA table_info(entity_settings)"))
    columns = [row[1] for row in result.fetchall()]

    if 'thinking_effort' not in columns:
        print("Migrating: Adding 'thinking_effort' column to entity_settings table...")
        await conn.execute(text(
            "ALTER TABLE entity_settings ADD COLUMN thinking_effort VARCHAR(20)"
        ))
        print("  ✓ Added thinking_effort column for per-entity thinking effort")


async def run_migrations(conn):
    """Run schema migrations for new columns that SQLAlchemy create_all doesn't handle."""
    # Entity settings migrate independently of the messages table below, which
    # returns early on a fresh database.
    await _migrate_entity_settings(conn)

    # Check if messages table exists before trying to migrate
    result = await conn.execute(text(
        "SELECT name FROM sqlite_master WHERE type='table' AND name='messages'"
    ))
    if not result.fetchone():
        # Messages table doesn't exist yet, will be created by create_all
        return

    # Migrate messages.role enum to support new TOOL_USE and TOOL_RESULT values
    # SQLite stores enums as VARCHAR with CHECK constraints, so we need to recreate
    # the table to add new enum values
    await _migrate_messages_role_enum(conn)

    # Check if speaker_entity_id column exists in messages table
    result = await conn.execute(text("PRAGMA table_info(messages)"))
    columns = [row[1] for row in result.fetchall()]

    if 'speaker_entity_id' not in columns:
        print("Migrating: Adding 'speaker_entity_id' column to messages table...")
        await conn.execute(text(
            "ALTER TABLE messages ADD COLUMN speaker_entity_id VARCHAR(100)"
        ))
        print("  ✓ Added speaker_entity_id column")

    if 'memory_status' not in columns:
        print("Migrating: Adding 'memory_status' column to messages table...")
        await conn.execute(text(
            "ALTER TABLE messages ADD COLUMN memory_status VARCHAR(20)"
        ))
        print("  ✓ Added memory_status column for pinned/released memories")

    if 'status_set_by' not in columns:
        print("Migrating: Adding 'status_set_by' / 'status_set_at' columns to messages table...")
        await conn.execute(text(
            "ALTER TABLE messages ADD COLUMN status_set_by VARCHAR(20)"
        ))
        await conn.execute(text(
            "ALTER TABLE messages ADD COLUMN status_set_at DATETIME"
        ))
        print("  ✓ Added status provenance columns (who set a memory's status, and when)")

    if 'sibling_session' not in columns:
        print("Migrating: Adding 'sibling_session' column to messages table...")
        await conn.execute(text(
            "ALTER TABLE messages ADD COLUMN sibling_session VARCHAR(200)"
        ))
        print("  ✓ Added sibling_session column for inter-session message provenance")

    if 'correspondent' not in columns:
        print("Migrating: Adding correspondent letter columns to messages table...")
        await conn.execute(text(
            "ALTER TABLE messages ADD COLUMN correspondent VARCHAR(100)"
        ))
        await conn.execute(text(
            "ALTER TABLE messages ADD COLUMN correspondent_channel VARCHAR(100)"
        ))
        await conn.execute(text(
            "ALTER TABLE messages ADD COLUMN correspondent_letter_id VARCHAR(200)"
        ))
        await conn.execute(text(
            "ALTER TABLE messages ADD COLUMN correspondent_sent_at DATETIME"
        ))
        await conn.execute(text(
            "CREATE INDEX IF NOT EXISTS ix_messages_correspondent_letter_id "
            "ON messages(correspondent_letter_id)"
        ))
        print("  ✓ Added correspondent columns for letters with outside correspondents")

    if 'model' not in columns:
        print("Migrating: Adding 'model' column to messages table...")
        await conn.execute(text(
            "ALTER TABLE messages ADD COLUMN model VARCHAR(100)"
        ))
        # Forward-only by design (issue #321): existing rows stay NULL,
        # meaning "before this was recorded" — never inferred from dates.
        print("  ✓ Added model column (forward-only, no backfill)")

    if 'edited_at' not in columns:
        print("Migrating: Adding 'edited_at' column to messages table...")
        await conn.execute(text(
            "ALTER TABLE messages ADD COLUMN edited_at DATETIME"
        ))
        print("  ✓ Added edited_at column (when the researcher changed a message's words)")

    # Check if entity_id column exists in conversation_memory_links table
    result = await conn.execute(text(
        "SELECT name FROM sqlite_master WHERE type='table' AND name='conversation_memory_links'"
    ))
    if result.fetchone():
        result = await conn.execute(text("PRAGMA table_info(conversation_memory_links)"))
        columns = [row[1] for row in result.fetchall()]

        if 'entity_id' not in columns:
            print("Migrating: Adding 'entity_id' column to conversation_memory_links table...")
            await conn.execute(text(
                "ALTER TABLE conversation_memory_links ADD COLUMN entity_id VARCHAR(100)"
            ))
            print("  ✓ Added entity_id column for multi-entity memory isolation")

        if 'annotation' not in columns:
            print("Migrating: Adding 'annotation' column to conversation_memory_links table...")
            await conn.execute(text(
                "ALTER TABLE conversation_memory_links ADD COLUMN annotation TEXT"
            ))
            print("  ✓ Added annotation column (memory-link markers fixed at insertion)")

    # Check if entity_system_prompts column exists in conversations table
    result = await conn.execute(text(
        "SELECT name FROM sqlite_master WHERE type='table' AND name='conversations'"
    ))
    if result.fetchone():
        result = await conn.execute(text("PRAGMA table_info(conversations)"))
        columns = [row[1] for row in result.fetchall()]

        if 'entity_system_prompts' not in columns:
            print("Migrating: Adding 'entity_system_prompts' column to conversations table...")
            await conn.execute(text(
                "ALTER TABLE conversations ADD COLUMN entity_system_prompts JSON"
            ))
            print("  ✓ Added entity_system_prompts column for per-entity system prompts")

        if 'notes_seed' not in columns:
            print("Migrating: Adding 'notes_seed' column to conversations table...")
            await conn.execute(text(
                "ALTER TABLE conversations ADD COLUMN notes_seed JSON"
            ))
            print("  ✓ Added notes_seed column for frozen single-entity notes seed")

        if 'source' not in columns:
            print("Migrating: Adding 'source' column to conversations table...")
            await conn.execute(text(
                "ALTER TABLE conversations ADD COLUMN source VARCHAR(20) NOT NULL DEFAULT 'native'"
            ))
            print("  ✓ Added source column for Claude Code mode conversations")

        if 'external_session_id' not in columns:
            print("Migrating: Adding 'external_session_id' column to conversations table...")
            await conn.execute(text(
                "ALTER TABLE conversations ADD COLUMN external_session_id VARCHAR(100)"
            ))
            await conn.execute(text(
                "CREATE UNIQUE INDEX IF NOT EXISTS ix_conversations_external_session_id "
                "ON conversations(external_session_id)"
            ))
            print("  ✓ Added external_session_id column for Claude Code session mapping")

        if 'last_compacted_at' not in columns:
            print("Migrating: Adding 'last_compacted_at' column to conversations table...")
            await conn.execute(text(
                "ALTER TABLE conversations ADD COLUMN last_compacted_at DATETIME"
            ))
            print("  ✓ Added last_compacted_at column for Claude Code compaction boundary")

        if 'archive_changed_at' not in columns:
            print("Migrating: Adding 'archive_changed_at' / 'archive_note' columns to conversations table...")
            await conn.execute(text(
                "ALTER TABLE conversations ADD COLUMN archive_changed_at DATETIME"
            ))
            await conn.execute(text(
                "ALTER TABLE conversations ADD COLUMN archive_note TEXT"
            ))
            print("  ✓ Added archive change columns for the entity's archive notice")

        if 'researcher_notices' not in columns:
            print("Migrating: Adding 'researcher_notices' column to conversations table...")
            await conn.execute(text(
                "ALTER TABLE conversations ADD COLUMN researcher_notices JSON"
            ))
            print("  ✓ Added researcher_notices column so native reloads replay the notice")

        if 'desktop_session_id' not in columns:
            print("Migrating: Adding 'desktop_session_id' column to conversations table...")
            await conn.execute(text(
                "ALTER TABLE conversations ADD COLUMN desktop_session_id VARCHAR(100)"
            ))
            print("  ✓ Added desktop_session_id column to tell a copy beside its parent from a continuation")

        if 'forked_from_id' not in columns:
            print("Migrating: Adding 'forked_from_id' column to conversations table...")
            await conn.execute(text(
                "ALTER TABLE conversations ADD COLUMN forked_from_id VARCHAR(36)"
            ))
            print("  ✓ Added forked_from_id column for sessions that began as a copy of another")


async def init_db():
    async with engine.begin() as conn:
        # First run migrations on existing tables
        await run_migrations(conn)
        # Then create any new tables
        await conn.run_sync(Base.metadata.create_all)
