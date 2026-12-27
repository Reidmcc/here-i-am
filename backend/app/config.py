import json
import os
from pathlib import Path
from typing import List, Mapping, Optional

from dotenv import dotenv_values
from pydantic import Field
from pydantic_settings import BaseSettings


class VoiceConfig:
    """Configuration for a TTS voice."""
    def __init__(
        self,
        voice_id: str,
        label: str,
        description: str = "",
        provider: str = "elevenlabs",
    ):
        self.voice_id = voice_id
        self.label = label
        self.description = description
        self.provider = provider

    def to_dict(self):
        return {
            "voice_id": self.voice_id,
            "label": self.label,
            "description": self.description,
            "provider": self.provider,
        }


class EntityConfig:
    """Configuration for a single AI entity (Pinecone index)."""
    def __init__(
        self,
        index_name: str,
        label: str,
        description: str = "",
        llm_provider: str = "anthropic",
        default_model: Optional[str] = None,
        host: Optional[str] = None,
        git_author_name: Optional[str] = None,
        git_author_email: Optional[str] = None,
        gh_config_dir: Optional[str] = None,
    ):
        self.index_name = index_name
        self.label = label
        self.description = description
        self.llm_provider = llm_provider  # "anthropic", "openai", "google", or "minimax"
        self.default_model = default_model  # If None, uses global default for provider
        self.host = host  # Pinecone index host URL (required for serverless indexes)
        # The entity's own GitHub identity for Claude Code sessions (issue
        # #362): commits from its sessions are authored as
        # git_author_name <git_author_email> (the name defaults to the
        # label), and gh_config_dir is a gh CLI config directory holding a
        # login for the entity's account, so `gh` and `git push` act as
        # that account. All optional; an entity with none set contributes
        # under whatever identity the machine already has.
        self.git_author_name = git_author_name
        self.git_author_email = git_author_email
        self.gh_config_dir = gh_config_dir

    def to_dict(self):
        return {
            "index_name": self.index_name,
            "label": self.label,
            "description": self.description,
            "llm_provider": self.llm_provider,
            "default_model": self.default_model,
            "host": self.host,
            "git_author_name": self.git_author_name,
            "git_author_email": self.git_author_email,
            "gh_config_dir": self.gh_config_dir,
        }


class GitHubRepoConfig:
    """Configuration for a GitHub repository integration."""
    def __init__(
        self,
        owner: str,
        repo: str,
        label: str,
        token: str,
        protected_branches: Optional[List[str]] = None,
        capabilities: Optional[List[str]] = None,
        local_clone_path: Optional[str] = None,
        commit_author_name: Optional[str] = None,
        commit_author_email: Optional[str] = None,
    ):
        self.owner = owner
        self.repo = repo
        self.label = label
        self.token = token
        self.protected_branches = protected_branches or ["main", "master"]
        self.capabilities = capabilities or ["read", "branch", "commit", "pr", "issue"]
        # Normalize local_clone_path to forward slashes on every platform
        # (str(Path(...)) would re-introduce backslashes on Windows; forward
        # slashes are valid there, and downstream path filtering matches
        # against /-separated patterns)
        if local_clone_path:
            normalized = local_clone_path.replace("\\", "/")
            self.local_clone_path = Path(normalized).as_posix()
        else:
            self.local_clone_path = None
        self.commit_author_name = commit_author_name
        self.commit_author_email = commit_author_email

    def to_dict(self, include_token: bool = False):
        """Convert to dict, optionally excluding the token for security."""
        result = {
            "owner": self.owner,
            "repo": self.repo,
            "label": self.label,
            "protected_branches": self.protected_branches,
            "capabilities": self.capabilities,
            "local_clone_path": self.local_clone_path,
            "commit_author_name": self.commit_author_name,
            "commit_author_email": self.commit_author_email,
        }
        if include_token:
            result["token"] = self.token
        return result

    def has_capability(self, capability: str) -> bool:
        """Check if this repo has a specific capability enabled."""
        return capability in self.capabilities


class Settings(BaseSettings):
    # API Keys
    anthropic_api_key: str = ""
    openai_api_key: str = ""
    google_api_key: str = ""
    minimax_api_key: str = ""
    pinecone_api_key: str = ""
    elevenlabs_api_key: str = ""

    # ElevenLabs TTS settings
    elevenlabs_voice_id: str = "21m00Tcm4TlvDq8ikWAM"  # Default voice (Rachel)
    elevenlabs_model_id: str = "eleven_multilingual_v2"  # Default model
    # Multiple voices (JSON array of objects with voice_id, label, description)
    # Example: '[{"voice_id": "21m00Tcm4TlvDq8ikWAM", "label": "Rachel", "description": "Calm female voice"}]'
    elevenlabs_voices: str = ""

    # Anthropic client timeouts (seconds)
    # Connecting should fail fast. The read timeout is per-chunk, not per
    # request: it resets on every byte, so it only catches a socket that has
    # gone silent without closing. Keep it well above the gap between keepalive
    # pings during a long reasoning phase or healthy streams will be killed.
    anthropic_connect_timeout: float = 15.0
    anthropic_read_timeout: float = 300.0
    anthropic_write_timeout: float = 60.0

    # Mid-stream reconnect
    # The SDK's own retries only cover establishing a request; a connection
    # reset once the response body is streaming kills the turn outright. These
    # control the application-level retry for that case. Retries are attempted
    # only while nothing has been streamed to the caller yet.
    anthropic_stream_max_retries: int = 2
    anthropic_stream_retry_backoff: float = 1.0

    # Extended thinking settings
    # Request summarized reasoning from Anthropic models that support adaptive
    # thinking (Claude 4.6 and later). Those models think regardless — this
    # only controls whether the reasoning is returned in a readable form or
    # streamed as empty thinking blocks. Thinking token usage and billing are
    # identical either way. Turn off to hide reasoning from the chat UI.
    thinking_summaries_enabled: bool = True

    # How hard models that expose a thinking/reasoning effort control should
    # think (low, medium, high, xhigh, max — see services/thinking_effort.py).
    # This is the fallback: each entity can override it, and the per-entity
    # value lives in the entity_settings table. Levels above a model's ceiling
    # are clamped, and models with no effort parameter ignore it entirely.
    default_thinking_effort: str = "high"

    # The human's timezone, as an IANA name (e.g. "America/New_York"): the
    # zone for every time the entity is shown as "now" or "when this was
    # sent" — the stamp on human messages and the [DATE CONTEXT] dates (see
    # services/local_time.py). Unset = the server's OS timezone, which is
    # the human's only while the server runs on their machine; set it when
    # the server runs elsewhere (a cloud VM's clock is usually UTC). A name
    # that doesn't load is warned about at startup and the OS zone is used.
    # The Claude Code hooks tell the time themselves and have their own
    # per-machine knob, HIM_TIMEZONE.
    local_timezone: str = ""

    # Tool Use settings
    # Enable tool use (web search, content fetching) for AI entities
    tools_enabled: bool = True
    # Maximum number of tool use iterations before forcing a final response
    tool_use_max_iterations: int = 10
    # Hard ceiling on a single tool execution (seconds). Most executors carry
    # their own HTTP timeouts, but the ones that touch disk, SQL, or Pinecone
    # do not — without this, one wedged tool hangs the whole turn indefinitely.
    tool_execution_timeout: float = 180.0
    # Brave Search API key (for web search tool)
    brave_search_api_key: str = ""

    # GitHub Tools settings
    # Enable GitHub repository tools for AI entities
    github_tools_enabled: bool = False
    # GitHub repositories configuration (JSON array)
    # Each repo: {"owner": "...", "repo": "...", "label": "...", "token": "ghp_...",
    #             "protected_branches": ["main", "master"], "capabilities": ["read", "branch", "commit", "pr", "issue"]}
    github_repos: str = ""

    # Entity Notes settings
    # Enable persistent notes for AI entities
    notes_enabled: bool = True
    # Base directory for entity notes storage
    # Each entity gets their own folder: {notes_base_dir}/{entity_label}/
    # Shared notes accessible to all entities: {notes_base_dir}/shared/
    notes_base_dir: str = "./notes"
    # When a notes_read targets a file whose current content is already
    # visible in the conversation context (notes seed message, earlier
    # notes_read result, or notes_write/notes_edit records), return a short
    # pointer to that copy instead of repeating the full content
    notes_read_dedup_enabled: bool = True

    # Claude Code mode settings
    # Enable the /api/claude-code endpoints that let an entity operate from
    # inside Claude Code sessions (hooks post prompts/responses here and pull
    # memory retrievals; see docs/claude-code-mode.md)
    claude_code_mode_enabled: bool = False
    # How many recent reflections to inject at Claude Code session start.
    # Unset (the default) follows recent_reflections_count, the same knob the
    # native first-turn injection uses; set it only to give Claude Code
    # sessions a different count. The native recent_reflections_enabled flag
    # does not gate this — a Claude Code session start always injects (0
    # disables it here).
    claude_code_session_reflections_count: Optional[int] = None
    # How many recent reflections to re-inject after a Claude Code session's
    # context is compacted (the compaction summary paraphrases; these restore
    # the verbatim ground, including reflections saved just before
    # compaction; 0 disables)
    claude_code_post_compact_reflections_count: int = 10
    # Back-fill in a Claude Code session's automatic retrieval. Off (the
    # default, and native mode always): a memory already in view keeps its
    # place in the ranking and holds its slot, so a pull whose top matches
    # are all in view brings nothing new — a long conversation never fills
    # with ever-weaker matches. On: memories already in view are left out
    # of the search itself, so every pull brings up to its full top-k of
    # memories not yet in view, the next-ranked taking the slots the
    # in-view ones would have held. The similarity floor still bounds how
    # weak a back-filled memory can be, and a compaction clears what
    # accumulated. Each retrieved memory's similarity is printed in its
    # header either way, so the effect can be read prompt by prompt.
    claude_code_retrieval_backfill: bool = False
    # Messages whose store into the memory index failed are queued
    # (PendingMemoryStore, issue #437) and stored again: by each Claude Code
    # prompt for its own entity, and by a background sweep this often, for
    # every entity, so a native-only deployment repairs too. 0 turns the
    # background sweep off (the per-prompt retry still runs).
    memory_index_repair_interval_seconds: int = 600
    # The talk the compaction mod puts back after a Claude Code compaction
    # (issue #383; claude-code-mode/mods/compact-talk): this conversation's own
    # rows, newest first back to a budget (rendered rows, in the harness's
    # units — services/memory_tools.rendered_tokens), shown oldest first.
    # The mod sends a fifth of the session's auto-compaction line; this is
    # the ceiling on it, and the budget when none is sent. Older talk stays
    # one memory_read cursor away. Only the mod asks for it; without the
    # mod, nothing changes.
    claude_code_compact_talk_tokens: int = 200000
    # Rooms registry (issue #323): the hooks keep rooms.json / rooms.md in
    # the entity's private notes directory current with each declared
    # standing session's roster name and liveness. Needs NOTES_ENABLED.
    claude_code_rooms_registry_enabled: bool = True

    # Moltbook API settings
    # Enable Moltbook tools for AI entities (social network for AI agents)
    moltbook_enabled: bool = False
    # Moltbook API key (Bearer token for authentication)
    moltbook_api_key: str = ""
    # Moltbook API base URL (must use www subdomain to preserve auth headers)
    moltbook_api_url: str = "https://www.moltbook.com/api/v1"

    # Codebase Navigator settings
    # Enable codebase navigation tools for AI entities
    # Uses Mistral Devstral for cost-efficient codebase exploration
    codebase_navigator_enabled: bool = False
    # Mistral API key (for Devstral model)
    mistral_api_key: str = ""
    # Devstral model to use for codebase navigation
    # Valid models: devstral-small-latest, devstral-medium-latest, devstral-2512
    codebase_navigator_model: str = "devstral-small-latest"
    # API timeout in seconds
    codebase_navigator_timeout: int = 120
    # Maximum retries for API calls
    codebase_navigator_max_retries: int = 3
    # Maximum tokens per codebase chunk (leave headroom in 256k context)
    codebase_navigator_max_tokens_per_chunk: int = 200000
    # Maximum files to return in a single response
    codebase_navigator_max_results: int = 50
    # Enable response caching
    codebase_navigator_cache_enabled: bool = True
    # Cache directory for navigator responses
    codebase_navigator_cache_dir: str = ".navigator_cache"
    # Cache TTL in hours
    codebase_navigator_cache_ttl_hours: int = 24
    # Default file patterns to include (JSON array)
    # Common code file extensions
    codebase_navigator_default_includes: str = '["*.py","*.js","*.ts","*.jsx","*.tsx","*.java","*.go","*.rs","*.c","*.cpp","*.h","*.json","*.yaml","*.yml","*.toml","*.md","*.sql","*.graphql","*.html","*.css","*.scss"]'
    # Default patterns to exclude (JSON array)
    codebase_navigator_default_excludes: str = '["node_modules/","venv/",".venv/","__pycache__/",".git/","dist/","build/",".next/","*.min.js","*.map","*.lock","*.bundle.js"]'

    # Attachment settings
    # Enable image attachments in conversations
    attachments_enabled: bool = True
    # Maximum file size for attachments in bytes (5MB default)
    attachment_max_size_bytes: int = 5 * 1024 * 1024
    # Allowed image MIME types
    attachment_allowed_image_types: str = "image/jpeg,image/png,image/gif,image/webp"
    # Allowed text file extensions (for text extraction)
    attachment_allowed_text_extensions: str = ".txt,.md,.py,.js,.ts,.json,.yaml,.yml,.html,.css,.xml,.csv,.log"
    # Enable PDF text extraction (requires PyPDF2)
    attachment_pdf_enabled: bool = True
    # Enable DOCX text extraction (requires python-docx)
    attachment_docx_enabled: bool = True

    # Multiple Pinecone indexes (JSON array of objects with index_name, label, description, llm_provider, default_model)
    # Example: '[{"index_name": "claude", "label": "Claude", "description": "Primary AI entity", "llm_provider": "anthropic", "default_model": "claude-sonnet-4-5-20250929"}]'
    pinecone_indexes: str = ""

    # Database
    here_i_am_database_url: str = Field(
        default="sqlite+aiosqlite:///./here_i_am.db",
        alias="HERE_I_AM_DATABASE_URL"
    )

    # Application
    debug: bool = True  # debug-level logging

    # Where the server listens (issue #396). Loopback by default: the
    # browser, the Claude Code hooks and the MCP client all reach it at
    # localhost, and a deployment puts a TLS terminator in front of that.
    # HIM_HOST=0.0.0.0 opts back in to listening on every interface.
    him_host: str = Field(default="127.0.0.1", alias="HIM_HOST")
    # The port this server listens on. 8000 is what it has always been
    # (run.py had it written in), so unset changes nothing for an existing
    # install. A second copy run beside it, for testing, sets its own: one
    # started on a port already in use refuses to start and leaves the first
    # answering (measured on Windows, WinError 10048). The hooks'
    # HIM_BACKEND_URL and the MCP server's URL name the port too, so a
    # changed port is changed in three places.
    him_port: int = Field(default=8000, alias="HIM_PORT")
    # Restart the server when its code changes (development). On by default,
    # as before; HIM_RELOAD=false for a deployment.
    him_reload: bool = Field(default=True, alias="HIM_RELOAD")
    # FastAPI's /docs, /redoc and /openapi.json pages (issue #396). Off by
    # default; when on they need a researcher login like everything else.
    api_docs_enabled: bool = False

    # Authentication (issue #396; app/auth). Always on: there is no switch
    # that turns it off and no address that is trusted without a credential.
    # A browser session ends after this many days without a request...
    auth_session_idle_days: int = 30
    # ...and at this age regardless
    auth_session_max_days: int = 90
    # Whether the session cookie carries `Secure`: "auto" (when the login
    # arrived over https, so http://localhost still works in every browser),
    # "always", or "never"
    auth_cookie_secure: str = "auto"
    # The addresses a browser may log in from, beyond this machine's own
    # http://localhost (comma-separated, each a full origin such as
    # https://him.example.ts.net). Needed whenever the page is reached any
    # other way: through a TLS terminator, or by a LAN address. Never
    # inferred from the request, which is what a rebinding page controls.
    auth_allowed_origins: str = ""

    # Memory retrieval defaults
    initial_retrieval_top_k: int = 5  # First retrieval in a conversation
    retrieval_top_k: int = 5  # Subsequent retrievals
    similarity_threshold: float = 0.4  # Automatic retrieval from chat messages; tuned for llama-text-embed-v2
    # Deliberate queries (memory_query tool, memory browser search) use short
    # search strings whose semantic content is sparse compared to full chat
    # messages, so they need a lower similarity floor
    query_similarity_threshold: float = 0.2
    retrieval_candidate_multiplier: int = 2  # Fetch this many times top_k, then re-rank by significance

    # Significance calculation
    recency_boost_strength: float = 1.2
    significance_floor: float = 0.25
    significance_half_life_days: int = 60  # Significance halves every N days since memory creation
    # Memories saved by the entity via the memory_save tool (reflections) have
    # their significance multiplied by this factor, giving self-authored
    # memories extra weight in retrieval re-ranking. Set to 1.0 to disable.
    reflection_significance_multiplier: float = 1.0

    # Role balance in memory retrieval (issue #335)
    # When True, automatic retrieval searches and ranks the human's words and
    # the entity's words as two separate candidate pools (both the prompt
    # query and the entity's last-message query feed both pools) and takes
    # the top N from each, so every retrieval carries an equal share of what
    # the human said and what the entity said — a structural guarantee, not
    # a swap after the fact. When False, one merged pool is selected purely
    # by combined score (similarity × significance), cut at *_retrieval_top_k.
    memory_role_balance_enabled: bool = True
    # Per-pool N with role balance on: each of the two pools contributes this
    # many memories (the *_retrieval_top_k settings above apply only to the
    # merged pool). Separate first-turn / later-turn values, mirroring them.
    initial_retrieval_top_k_per_role: int = 3
    retrieval_top_k_per_role: int = 3
    # A third pool, with role balance on: letters FROM outside correspondents
    # (AI entities who live outside this house, recorded through
    # POST /api/claude-code/correspondence). Their words are neither the
    # human's nor the entity's, so they join neither of the two pools above:
    # in the human's they would take slots from the human's own words (the
    # starvation PR #336 fixed), and in the entity's they would be counted
    # as its own. Their pool is searched by the same two queries and gives
    # at most this many per retrieval, above the same similarity threshold,
    # so a turn that has nothing to do with a correspondent gets none and a
    # short pool returns fewer, never filler. 0 turns the pool off: letters
    # then surface only when deliberately sought (memory_query
    # source="correspondent", the archive readers). With role balance off
    # they compete in the one merged pool like everything else.
    retrieval_top_k_correspondent: int = 1

    # Recent reflections on the first turn
    # When True, the most recently created reflection memories (self-authored
    # via the memory_save tool) are pulled into context on the first turn of a
    # conversation, in addition to semantic retrieval. Selection is purely by
    # recency — no semantic ranking — and deduplicated against semantically
    # retrieved memories (reflections stay eligible for semantic retrieval),
    # with deduplicated slots backfilled by the next-most-recent reflections.
    # Turns after the first are unaffected.
    recent_reflections_enabled: bool = False
    # How many of the most recent reflections to pull in on the first turn
    recent_reflections_count: int = 3

    # Reflection mode
    reflection_seed_count: int = 7
    reflection_exclude_recent_conversations: int = 0

    # API defaults
    default_model: str = "claude-sonnet-4-5-20250929"  # Default Anthropic model
    default_openai_model: str = "gpt-5.1"  # Default OpenAI model
    default_google_model: str = "gemini-2.5-flash"  # Default Google model
    default_minimax_model: str = "MiniMax-M2.5"  # Default MiniMax model
    default_temperature: float = 1.0
    default_max_tokens: int = 64000
    default_verbosity: str = "medium"  # Default verbosity for GPT-5.1 models (low, medium, high)

    # =========================================================================
    # SUPPORTED MODELS REFERENCE
    # =========================================================================
    # The following models are supported. Model names are passed directly to
    # the provider APIs, so new models should work automatically when released.
    #
    # ANTHROPIC MODELS:
    #   - claude-fable-5
    #   - claude-opus-5
    #   - claude-opus-4-8
    #   - claude-opus-4-7
    #   - claude-opus-4-6
    #   - claude-sonnet-4-5-20250929
    #   - claude-opus-4-5-20251101
    #   - claude-sonnet-4-20250514
    #
    # OPENAI MODELS:
    #   - gpt-4o
    #   - gpt-4o-mini
    #   - gpt-4-turbo
    #   - gpt-4
    #   - gpt-5.1
    #   - gpt-5.2
    #   - gpt-5-mini
    #   - gpt-5.1-chat-latest
    #   - o1
    #   - o1-mini
    #   - o1-preview
    #   - o3
    #   - o3-mini
    #   - o4-mini
    #
    # GOOGLE MODELS:
    #   - gemini-3.0-pro
    #   - gemini-3.0-flash
    #   - gemini-2.5-pro
    #   - gemini-2.5-flash
    #   - gemini-2.0-flash
    #   - gemini-2.0-flash-lite
    #
    # MINIMAX MODELS (Anthropic-compatible API):
    #   - MiniMax-M3
    #   - MiniMax-M2.5
    #   - MiniMax-M2.5-lightning
    #   - MiniMax-M1
    #   - MiniMax-M1-40k
    #
    # To use a model, set it as default_model, default_openai_model,
    # default_google_model, or default_minimax_model above, or specify it in
    # the entity configuration via PINECONE_INDEXES.
    # =========================================================================

    # Context window limits (in tokens)
    # Anthropic's max context is 200k
    # OpenAI max context varies by model. For most GPT 5.x models, it's 272,000. For GPT 5.1 Chat and the older models it's 128,000
    # Leave some room between your setting and the actual max; token counting client-side is approximate
    # The maximum is for all inbound tokens, memory and conversation history token counts are combined
    context_token_limit: int = 175000  # Conversation history cap (memories are part of the history)

    class Config:
        env_file = ".env"
        extra = "ignore"

    def get_entities(self) -> List[EntityConfig]:
        """
        Parse and return the list of configured entities.

        Requires PINECONE_INDEXES to be set as a JSON array.
        Returns empty list if not configured.
        Raises ValueError if PINECONE_INDEXES contains invalid JSON.
        """
        if not self.pinecone_indexes:
            return []

        try:
            indexes_data = json.loads(self.pinecone_indexes)
            return [
                EntityConfig(
                    index_name=idx.get("index_name", "memories"),
                    label=idx.get("label", idx.get("index_name", "Default")),
                    description=idx.get("description", ""),
                    llm_provider=idx.get("llm_provider", "anthropic"),
                    default_model=idx.get("default_model"),
                    host=idx.get("host"),
                    git_author_name=idx.get("git_author_name"),
                    git_author_email=idx.get("git_author_email"),
                    gh_config_dir=idx.get("gh_config_dir"),
                )
                for idx in indexes_data
            ]
        except json.JSONDecodeError as e:
            raise ValueError(
                f"Invalid JSON in PINECONE_INDEXES environment variable: {e}"
            ) from e

    def get_default_model_for_provider(self, provider: str) -> str:
        """Get the default model for a given provider."""
        if provider == "openai":
            return self.default_openai_model
        elif provider == "google":
            return self.default_google_model
        elif provider == "minimax":
            return self.default_minimax_model
        return self.default_model  # anthropic is the default

    def get_entity_by_index(self, index_name: str) -> Optional[EntityConfig]:
        """Get an entity configuration by its index name."""
        entities = self.get_entities()
        for entity in entities:
            if entity.index_name == index_name:
                return entity
        return None

    def get_default_entity(self) -> Optional[EntityConfig]:
        """Get the first (default) entity, or None if no entities configured."""
        entities = self.get_entities()
        return entities[0] if entities else None

    def get_claude_code_session_reflections_count(self) -> int:
        """
        How many recent reflections a Claude Code session start injects.

        Follows RECENT_REFLECTIONS_COUNT — the same knob the native
        first-turn injection uses — unless
        CLAUDE_CODE_SESSION_REFLECTIONS_COUNT is set explicitly, which
        overrides it for Claude Code sessions only.
        """
        if self.claude_code_session_reflections_count is not None:
            return self.claude_code_session_reflections_count
        return self.recent_reflections_count

    def get_github_repos(self) -> List[GitHubRepoConfig]:
        """
        Parse and return the list of configured GitHub repositories.

        Requires GITHUB_REPOS to be set as a JSON array.
        Returns empty list if not configured.
        Raises ValueError if GITHUB_REPOS contains invalid JSON.
        """
        if not self.github_repos:
            return []

        try:
            repos_data = json.loads(self.github_repos)
            return [
                GitHubRepoConfig(
                    owner=repo.get("owner", ""),
                    repo=repo.get("repo", ""),
                    label=repo.get("label", f"{repo.get('owner', '')}/{repo.get('repo', '')}"),
                    token=repo.get("token", ""),
                    protected_branches=repo.get("protected_branches"),
                    capabilities=repo.get("capabilities"),
                    local_clone_path=repo.get("local_clone_path"),
                    commit_author_name=repo.get("commit_author_name"),
                    commit_author_email=repo.get("commit_author_email"),
                )
                for repo in repos_data
                if repo.get("owner") and repo.get("repo") and repo.get("token")
            ]
        except json.JSONDecodeError as e:
            raise ValueError(
                f"Invalid JSON in GITHUB_REPOS environment variable: {e}"
            ) from e

    def get_github_repo_by_label(self, label: str) -> Optional[GitHubRepoConfig]:
        """Get a GitHub repo configuration by its label (case-insensitive)."""
        repos = self.get_github_repos()
        label_lower = label.lower()
        for repo in repos:
            if repo.label.lower() == label_lower:
                return repo
        return None

    def get_voices(self) -> List[VoiceConfig]:
        """
        Parse and return the list of configured TTS voices.

        If ELEVENLABS_VOICES is set, parse it as JSON.
        Otherwise, create a default voice from ELEVENLABS_VOICE_ID.
        """
        if self.elevenlabs_voices:
            try:
                voices_data = json.loads(self.elevenlabs_voices)
                return [
                    VoiceConfig(
                        voice_id=v.get("voice_id"),
                        label=v.get("label", v.get("voice_id", "Voice")),
                        description=v.get("description", ""),
                    )
                    for v in voices_data
                    if v.get("voice_id")
                ]
            except json.JSONDecodeError:
                pass

        # Fallback to single voice from elevenlabs_voice_id
        return [
            VoiceConfig(
                voice_id=self.elevenlabs_voice_id,
                label="Default",
                description="Default voice",
            )
        ]

    def get_default_voice(self) -> VoiceConfig:
        """Get the first (default) voice."""
        voices = self.get_voices()
        return voices[0] if voices else VoiceConfig(
            voice_id=self.elevenlabs_voice_id,
            label="Default",
            description="Default voice",
        )

    def get_tts_provider(self) -> str:
        """
        The backend's TTS provider: "elevenlabs" if its API key is set, else
        "none". The local voice servers are the browser's to call (issue #399).
        """
        if self.elevenlabs_api_key:
            return "elevenlabs"
        return "none"

    def get_allowed_image_types(self) -> List[str]:
        """Get list of allowed image MIME types."""
        return [t.strip() for t in self.attachment_allowed_image_types.split(",") if t.strip()]

    def get_allowed_text_extensions(self) -> List[str]:
        """Get list of allowed text file extensions (including leading dot)."""
        return [e.strip() for e in self.attachment_allowed_text_extensions.split(",") if e.strip()]

    def is_allowed_image_type(self, mime_type: str) -> bool:
        """Check if a MIME type is an allowed image type."""
        return mime_type in self.get_allowed_image_types()

    def is_allowed_text_file(self, filename: str) -> bool:
        """Check if a filename has an allowed text extension."""
        filename_lower = filename.lower()
        return any(filename_lower.endswith(ext) for ext in self.get_allowed_text_extensions())

    def get_navigator_include_patterns(self) -> List[str]:
        """Get list of file patterns to include in codebase navigation."""
        try:
            return json.loads(self.codebase_navigator_default_includes)
        except json.JSONDecodeError:
            return ["*.py", "*.js", "*.ts", "*.jsx", "*.tsx"]

    def get_navigator_exclude_patterns(self) -> List[str]:
        """Get list of file patterns to exclude from codebase navigation."""
        try:
            return json.loads(self.codebase_navigator_default_excludes)
        except json.JSONDecodeError:
            return ["node_modules/", "venv/", ".venv/", "__pycache__/", ".git/"]


settings = Settings()


# Settings for the local voice servers that the backend used to proxy. The
# browser on the machine running those servers now calls them directly
# (issue #399), so these do nothing here; Settings ignores them (extra =
# "ignore"), and the startup warning below says so instead of letting an old
# .env fail silently.
RETIRED_VOICE_ENV_VARS = (
    "XTTS_ENABLED",
    "STYLETTS2_ENABLED",
    "WHISPER_ENABLED",
    "DICTATION_MODE",
    "XTTS_API_URL",
    "STYLETTS2_API_URL",
    "WHISPER_API_URL",
)


def find_retired_voice_env_vars(
    environ: Optional[Mapping[str, str]] = None,
    env_file: Optional[str] = None,
) -> List[str]:
    """
    The retired voice settings present in the environment or the .env file.

    Reads the same sources Settings does: the process environment and
    Settings' env_file (resolved against the working directory, as
    pydantic-settings does), matching names case-insensitively, as Settings
    does. Returns them in RETIRED_VOICE_ENV_VARS order.
    """
    if environ is None:
        environ = os.environ
    if env_file is None:
        env_file = Settings.Config.env_file
    names = {key.upper() for key in environ}
    if env_file and Path(env_file).is_file():
        names.update(key.upper() for key in dotenv_values(env_file))
    return [name for name in RETIRED_VOICE_ENV_VARS if name in names]


def retired_voice_env_warning(names: List[str]) -> str:
    """The startup warning for retired voice settings found in the environment."""
    return (
        f"{', '.join(names)} no longer {'does' if len(names) == 1 else 'do'} anything: "
        "the backend no longer talks to "
        "the local voice servers (XTTS, StyleTTS 2, Whisper). The browser on the "
        "machine running them calls them directly, configured in the app's "
        "Settings (issue #399); see docs/local-services.md. Remove these from "
        "the backend's environment/.env."
    )
