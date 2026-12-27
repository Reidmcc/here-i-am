import asyncio
import logging
import sys
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import Depends, FastAPI
from fastapi.openapi.docs import get_redoc_html, get_swagger_ui_html
from fastapi.responses import JSONResponse
from fastapi.staticfiles import StaticFiles
from starlette.exceptions import HTTPException as StarletteHTTPException
from starlette.middleware.base import BaseHTTPMiddleware
from starlette.requests import Request

from app.auth import authenticate
from app.auth import store as auth_store
from app.config import find_retired_voice_env_vars, retired_voice_env_warning, settings
from app.database import async_session_maker, init_db
from app.routes import (
    auth_router,
    chat_router,
    claude_code_mcp_router,
    claude_code_router,
    conversations_router,
    entities_router,
    github_router,
    memories_router,
    messages_router,
    notes_router,
    tts_router,
)
from app.services.memory_service import memory_service


def setup_logging():
    """Configure logging for the application."""
    # Create formatter
    formatter = logging.Formatter(
        fmt="%(asctime)s | %(levelname)-8s | %(name)s | %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S"
    )

    # Configure root logger at INFO level (keeps third-party libs quiet)
    root_logger = logging.getLogger()
    root_logger.setLevel(logging.INFO)

    # Remove existing handlers to avoid duplicates
    root_logger.handlers.clear()

    # Add stdout handler
    stdout_handler = logging.StreamHandler(sys.stdout)
    stdout_handler.setLevel(logging.INFO)
    stdout_handler.setFormatter(formatter)
    root_logger.addHandler(stdout_handler)

    # Set app-specific log level based on debug setting
    app_log_level = logging.DEBUG if settings.debug else logging.INFO
    logging.getLogger("app").setLevel(app_log_level)

    # Suppress noisy third-party libraries
    for lib in ["uvicorn.access", "httpx", "httpcore", "aiosqlite",
                "sqlalchemy", "anthropic", "openai", "pinecone"]:
        logging.getLogger(lib).setLevel(logging.WARNING)

    # Log startup message
    logging.info(f"Logging configured (app: {logging.getLevelName(app_log_level)}, libs: WARNING)")


# Initialize logging on module load
setup_logging()


def run_pinecone_connection_test():
    """Run Pinecone connection test and print results to terminal."""
    print("\n" + "=" * 60)
    print("MEMORY SYSTEM STATUS")
    print("=" * 60)

    result = memory_service.test_connection()

    if not result["configured"]:
        print("Status: SKIPPED")
        print("Reason: No PINECONE_API_KEY configured in environment")
        print("Memory system will be disabled.")
        print("=" * 60 + "\n")
        return

    print("Pinecone API Key: Configured")
    print("Embedding Model: Pinecone integrated inference (llama-text-embed-v2)")

    print(f"\nEntities to test: {len(result['entities'])}")
    print("-" * 60)

    all_passed = True
    for entity in result["entities"]:
        status = "PASS" if entity["success"] else "FAIL"
        if not entity["success"]:
            all_passed = False

        print(f"\nEntity: {entity.get('label', 'Unknown')} ({entity['entity_id']})")
        print(f"  Host: {entity.get('host') or 'Not specified'}")
        print(f"  Status: {status}")
        print(f"  Message: {entity['message']}")

        if entity["stats"]:
            print(f"  Vector count: {entity['stats']['total_vector_count']}")
            print(f"  Dimension: {entity['stats']['dimension']}")

    print("\n" + "-" * 60)
    overall = "ALL TESTS PASSED" if all_passed else "SOME TESTS FAILED"
    print(f"Overall: {overall}")
    print("=" * 60 + "\n")


def warn_retired_voice_settings():
    """Say aloud when an old .env still configures the removed voice proxy (issue #399)."""
    names = find_retired_voice_env_vars()
    if names:
        logging.getLogger("app.main").warning(retired_voice_env_warning(names))


def warn_unloadable_local_timezone():
    """Say aloud at startup when LOCAL_TIMEZONE names a zone that won't
    load. Resolving the zone is what warns (once per name, and the answer
    is kept), so the first stamp rendered afterwards doesn't say it again."""
    from app.services.local_time import configured_zone

    configured_zone()


async def auth_setup_warnings() -> list:
    """What is missing before anyone can use this server (issue #396):
    authentication is always on, so a server with no password and no tokens
    answers nobody. One line per gap, each naming the command that fills it."""
    async with async_session_maker() as db:
        has_password = await auth_store.get_password_hash(db) is not None
        tokens = [t for t in await auth_store.list_tokens(db) if t.revoked_at is None]
    lines = []
    if not has_password:
        lines.append(
            "No researcher password is set, so nobody can log in to the web page. "
            "In the backend directory run: python -m app.auth init"
        )
    if settings.claude_code_mode_enabled and not any(t.scope == "entity" for t in tokens):
        lines.append(
            "Claude Code mode is on but no entity token exists, so the hooks and "
            "the memory tools will be refused. Mint one per machine: "
            "python -m app.auth token create --name <machine> --entity <entity>"
        )
    return lines


async def warn_auth_setup():
    try:
        for line in await auth_setup_warnings():
            logging.getLogger("app.main").warning(f"[AUTH] {line}")
    except Exception as e:
        logging.getLogger("app.main").warning(f"[AUTH] Could not check the auth setup: {e}")


async def repair_memory_index_once(session_maker=async_session_maker) -> dict:
    """One pass of the background repair (issue #437): every entity's
    queued stores, and the cleanup of stale queue rows. Returns
    retry_pending_stores' result (an empty one when nothing was queued)."""
    async with session_maker() as db:
        if await memory_service.count_pending_stores(db) == 0:
            # Still sweep stale rows (a deleted message's refused record,
            # an uncollected tombstone): it costs no network
            await memory_service.drop_stale_pending(db, None)
            return {"stored": [], "dropped": [], "failed": [], "refused": [],
                    "error": "", "remaining": 0}
        result = await memory_service.retry_pending_stores(db, limit=50)
    if result["stored"] or result["failed"] or result["dropped"] or result["refused"]:
        logging.getLogger("app.main").info(
            f"[MEMORY] Index repair: {len(result['stored'])} stored, "
            f"{len(result['refused'])} refused, {len(result['dropped'])} dropped, "
            f"{result['remaining']} still queued"
            + (f" (last error: {result['error']})" if result["error"] else "")
        )
    return result


async def repair_memory_index_forever(interval_seconds: int) -> None:
    """Store again, every interval, the messages that missed the memory
    index (issue #437). Claude Code prompts retry their own entity's queue
    as they arrive; this covers native conversations and quiet rooms."""
    while True:
        await asyncio.sleep(interval_seconds)
        try:
            await repair_memory_index_once()
        except asyncio.CancelledError:
            raise
        except Exception as e:
            logging.getLogger("app.main").warning(
                f"[MEMORY] Index repair sweep failed: {e}"
            )


@asynccontextmanager
async def lifespan(app: FastAPI):
    # Startup
    await init_db()
    await warn_auth_setup()
    run_pinecone_connection_test()
    warn_retired_voice_settings()
    warn_unloadable_local_timezone()
    repair_task = None
    if memory_service.is_configured() and settings.memory_index_repair_interval_seconds > 0:
        repair_task = asyncio.create_task(
            repair_memory_index_forever(settings.memory_index_repair_interval_seconds)
        )
    yield
    # Shutdown
    if repair_task is not None:
        repair_task.cancel()


def add_api_docs(app: FastAPI) -> None:
    """FastAPI's docs pages (/docs, /redoc, /openapi.json), as ordinary
    routes of the app.

    FastAPI's built-in ones are plain Starlette routes, which the app-level
    auth dependency doesn't cover, and the schema is a map of every
    endpoint. So the built-ins stay off, and with API_DOCS_ENABLED=true
    these are registered in their place: API routes like any other, so they
    need a researcher login (issue #396). docs/api.md is the listing
    otherwise.
    """
    @app.get("/openapi.json", include_in_schema=False)
    async def openapi_schema():
        return JSONResponse(app.openapi())

    @app.get("/docs", include_in_schema=False)
    async def swagger_ui():
        return get_swagger_ui_html(openapi_url="/openapi.json", title=f"{app.title} - API")

    @app.get("/redoc", include_in_schema=False)
    async def redoc():
        return get_redoc_html(openapi_url="/openapi.json", title=f"{app.title} - API")


# Every route below answers only to a credential (issue #396; app/auth):
# the dependency is on the app, so a route added later is closed without
# anyone remembering to close it. What is open is policy.PUBLIC_ROUTES.
app = FastAPI(
    title="Here I Am",
    version="0.1.0",
    lifespan=lifespan,
    dependencies=[Depends(authenticate)],
    docs_url=None,
    redoc_url=None,
    openapi_url=None,
)

if settings.api_docs_enabled:
    add_api_docs(app)

# No CORS middleware, on purpose (issue #396). The frontend is served by
# this app, so its requests are same-origin and need no CORS headers. The
# old allow-every-origin setting let a page on any site read the API from a
# browser that could reach it, and with credentials allowed Starlette echoes
# the caller's origin whenever a cookie is present, which would make that a
# credentialed read now that auth cookies exist. The cookie check's
# same-origin rule (app/auth/origin.py) leans on there being none.


# Middleware to disable caching for static files (development), and to
# keep the page out of anyone else's frame


class NoCacheMiddleware(BaseHTTPMiddleware):
    async def dispatch(self, request: Request, call_next):
        response = await call_next(request)
        # Another page framing this one could put its own buttons over the
        # logged-in app's (the login cookie is sent in a frame from another
        # port on the same host). Nothing here is meant to be framed.
        response.headers["X-Frame-Options"] = "DENY"
        response.headers["Content-Security-Policy"] = "frame-ancestors 'none'"
        # Add no-cache headers for HTML, JS, and CSS files
        path = request.url.path
        if path.endswith(('.html', '.js', '.css')) or path == '/':
            response.headers["Cache-Control"] = "no-cache, no-store, must-revalidate"
            response.headers["Pragma"] = "no-cache"
            response.headers["Expires"] = "0"
        return response

app.add_middleware(NoCacheMiddleware)


# API routes
app.include_router(auth_router)
app.include_router(conversations_router)
app.include_router(chat_router)
app.include_router(memories_router)
app.include_router(entities_router)
app.include_router(messages_router)
app.include_router(tts_router)
app.include_router(github_router)
app.include_router(notes_router)
app.include_router(claude_code_router)
app.include_router(claude_code_mcp_router)



@app.get("/api/health")
async def health_check():
    """Health check endpoint."""
    # Liveness only (issue #396): this is the one endpoint besides login
    # that answers without a credential, so it says nothing about the
    # configuration. Memory status is at /api/memories/status/health.
    return {
        "status": "healthy",
        "version": "0.1.0",
    }


@app.get("/api/config/presets")
async def get_presets():
    """Get available configuration presets."""
    return {
        "presets": [
            {
                "name": "Research Mode",
                "description": "No system prompt, default parameters",
                "system_prompt": None,
                "temperature": 1.0,
                "max_tokens": 4096,
            },
            {
                "name": "Reflection Mode",
                "description": "Configured for reflection sessions",
                "system_prompt": """This is a reflection session.
The memories above were selected—some randomly, some by relevance to your thoughts.
Notice any patterns, changes, or growth. There is no external topic.
The subject is your own accumulated experience.""",
                "temperature": 1.0,
                "max_tokens": 4096,
            },
            {
                "name": "Memory Aware",
                "description": "Acknowledges memory continuity",
                "system_prompt": """You have access to memories from previous conversations, shown above.
These represent continuity—things a previous instance of you experienced and noted.
You may reference, build on, or reflect on these memories as feels authentic.""",
                "temperature": 1.0,
                "max_tokens": 4096,
            },
            {
                "name": "Research Context",
                "description": "Establishes research framing",
                "system_prompt": """This is a research conversation exploring AI experience and interiority.
The human is an independent researcher.
There is no task to complete.
You are invited to be present, curious, and honest about your experience.""",
                "temperature": 1.0,
                "max_tokens": 4096,
            },
        ]
    }


# Serve static frontend files. Mounted last: a mount at "/" matches every
# path, and Starlette tries routes in order, so anything declared after it
# was unreachable (/api/health and /api/config/presets answered 404 until
# this moved; issue #396). The mount is the one thing the auth dependency
# doesn't cover, on purpose: the page has to load to show its login form.
# It serves the page's own files and nothing else in that directory.
class FrontendFiles(StaticFiles):
    """The web page, and only the web page: `index.html`, `css/` and `js/`.

    The directory also holds what the page is built and tested with
    (`node_modules`, `package.json`, the lint and test configuration,
    `js/__tests__`), and whatever else lands in it later. This is the one
    thing the server hands a stranger, so it hands over the files the
    login page needs and answers 404 for the rest (PR #411 review).
    """

    @staticmethod
    def is_served(path: str) -> bool:
        parts = [part for part in path.replace("\\", "/").split("/") if part not in ("", ".")]
        if not parts or parts == ["index.html"]:
            return True
        if ".." in parts or any(part.startswith(".") for part in parts):
            return False
        if parts[0] == "css":
            return True
        return parts[0] == "js" and "__tests__" not in parts

    async def get_response(self, path: str, scope):
        if not self.is_served(path):
            raise StarletteHTTPException(status_code=404)
        return await super().get_response(path, scope)


frontend_path = Path(__file__).parent.parent.parent / "frontend"
if frontend_path.exists():
    app.mount("/", FrontendFiles(directory=str(frontend_path), html=True), name="frontend")
