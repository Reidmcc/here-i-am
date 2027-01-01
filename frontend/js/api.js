/**
 * API Client for Here I Am backend
 */
const API_BASE = '/api';

class ApiClient {
    constructor() {
        // Called when the backend answers 401: the page isn't logged in, or
        // its session ended. Set by the app to show the login form.
        this._onUnauthorized = null;
    }

    setUnauthorizedHandler(handler) {
        this._onUnauthorized = handler;
    }

    /**
     * Every request to this app's own backend goes through here, so a 401
     * from any of them (the streams included) shows the login form. The
     * session cookie rides along by itself: these are same-origin requests,
     * and the page's scripts can't read the cookie at all.
     *
     * A 401 still throws, like any other error status, with `unauthorized`
     * set so a caller can tell "log in" from "that failed".
     */
    async _fetch(url, config) {
        const response = await fetch(url, config);
        if (response.status === 401) {
            const error = await response.json().catch(() => ({}));
            const detail = this._formatErrorDetail(error.detail, 401);
            if (this._onUnauthorized) {
                this._onUnauthorized(detail);
            }
            const failure = new Error(detail);
            failure.unauthorized = true;
            throw failure;
        }
        return response;
    }

    // Logging in and out (issue #396). These use fetch directly: a 401 from
    // login means a wrong password, not an ended session.
    async login(password) {
        const response = await fetch(`${API_BASE}/auth/login`, {
            method: 'POST',
            headers: { 'Content-Type': 'application/json' },
            body: JSON.stringify({ password }),
        });
        if (!response.ok) {
            const error = await response.json().catch(() => ({ detail: 'Unknown error' }));
            const failure = new Error(this._formatErrorDetail(error.detail, response.status));
            failure.status = response.status;
            failure.retryAfter = Number(response.headers.get('Retry-After')) || null;
            throw failure;
        }
        return response.json();
    }

    async getAuthSession() {
        return this.request('/auth/session');
    }

    async logout() {
        return this.request('/auth/logout', { method: 'POST' });
    }

    async logoutEverywhere() {
        return this.request('/auth/logout-all', { method: 'POST' });
    }

    async request(endpoint, options = {}) {
        const url = `${API_BASE}${endpoint}`;
        const defaultHeaders = {
            'Content-Type': 'application/json',
        };

        const config = {
            ...options,
            headers: {
                ...defaultHeaders,
                ...options.headers,
            },
        };

        if (config.body && typeof config.body === 'object') {
            config.body = JSON.stringify(config.body);
        }

        const response = await this._fetch(url, config);

        if (!response.ok) {
            const error = await response.json().catch(() => ({ detail: 'Unknown error' }));
            throw new Error(this._formatErrorDetail(error.detail, response.status));
        }

        return response.json();
    }

    /**
     * Format error detail from API response.
     * Handles Pydantic validation errors (array of objects) and plain strings.
     */
    _formatErrorDetail(detail, status) {
        if (Array.isArray(detail)) {
            return detail.map(e => e.msg || JSON.stringify(e)).join('; ');
        }
        return detail || `HTTP ${status}`;
    }

    // Health check
    async healthCheck() {
        return this.request('/health');
    }

    // Entities
    async listEntities() {
        return this.request('/entities/');
    }

    async getEntity(entityId) {
        return this.request(`/entities/${entityId}`);
    }

    async getEntityStatus(entityId) {
        return this.request(`/entities/${entityId}/status`);
    }

    // Persist an entity's default system prompt (backend is the source of
    // truth). Pass null/empty to clear it.
    async updateEntitySystemPrompt(entityId, systemPrompt) {
        return this.request(`/entities/${entityId}/system-prompt`, {
            method: 'PUT',
            body: { system_prompt: systemPrompt },
        });
    }

    // Persist how hard this entity's model should think (low, medium, high,
    // xhigh, max). Pass null to clear it and follow the backend default.
    async updateEntityThinkingEffort(entityId, thinkingEffort) {
        return this.request(`/entities/${entityId}/thinking-effort`, {
            method: 'PUT',
            body: { thinking_effort: thinkingEffort },
        });
    }

    // Conversations
    async listConversations(limit = 50, offset = 0, entityId = null) {
        let url = `/conversations/?limit=${limit}&offset=${offset}`;
        if (entityId) {
            url += `&entity_id=${entityId}`;
        }
        return this.request(url);
    }

    async createConversation(data = {}) {
        return this.request('/conversations/', {
            method: 'POST',
            body: data,
        });
    }

    async getConversation(id) {
        return this.request(`/conversations/${id}`);
    }

    async getConversationMessages(id) {
        return this.request(`/conversations/${id}/messages`);
    }

    async updateConversation(id, data) {
        return this.request(`/conversations/${id}`, {
            method: 'PATCH',
            body: data,
        });
    }

    async archiveConversation(id, reason = null) {
        // The optional reason is the researcher's note to the entity, quoted
        // in the archive notice it gets at its next session
        return this.request(`/conversations/${id}/archive`, {
            method: 'POST',
            ...(reason ? { body: { reason } } : {}),
        });
    }

    async unarchiveConversation(id) {
        return this.request(`/conversations/${id}/unarchive`, {
            method: 'POST',
        });
    }

    async listArchivedConversations(limit = 50, offset = 0, entityId = null) {
        let url = `/conversations/archived?limit=${limit}&offset=${offset}`;
        if (entityId) {
            url += `&entity_id=${entityId}`;
        }
        return this.request(url);
    }

    async deleteConversation(id, reason = null) {
        // The optional reason is the researcher's note to the entity, quoted
        // in the deletion notice it gets at its next session
        return this.request(`/conversations/${id}`, {
            method: 'DELETE',
            ...(reason ? { body: { reason } } : {}),
        });
    }

    async exportConversation(id) {
        return this.request(`/conversations/${id}/export`);
    }

    async importSeedConversation(data) {
        return this.request('/conversations/import-seed', {
            method: 'POST',
            body: data,
        });
    }

    async importExternalConversations(data) {
        return this.request('/conversations/import-external', {
            method: 'POST',
            body: data,
        });
    }

    /**
     * Import conversations with streaming progress updates.
     * @param {Object} data - Import request data
     * @param {Object} callbacks - Event callbacks
     * @param {Function} callbacks.onStart - Called when import starts with total counts
     * @param {Function} callbacks.onProgress - Called with progress updates
     * @param {Function} callbacks.onDone - Called when import completes
     * @param {Function} callbacks.onError - Called on error
     * @param {Function} callbacks.onCancelled - Called when import is cancelled
     * @param {AbortSignal} signal - Optional AbortSignal for cancellation
     * @returns {Promise<void>}
     */
    async importExternalConversationsStream(data, callbacks = {}, signal = null) {
        const url = `${API_BASE}/conversations/import-external/stream`;

        const response = await this._fetch(url, {
            method: 'POST',
            headers: {
                'Content-Type': 'application/json',
            },
            body: JSON.stringify(data),
            signal: signal,
        });

        if (!response.ok) {
            const error = await response.json().catch(() => ({ detail: 'Unknown error' }));
            throw new Error(this._formatErrorDetail(error.detail, response.status));
        }

        const reader = response.body.getReader();
        const decoder = new TextDecoder();
        let buffer = '';

        try {
            while (true) {
                const { done, value } = await reader.read();
                if (done) break;

                buffer += decoder.decode(value, { stream: true });

                // Process complete SSE events in buffer
                const lines = buffer.split('\n');
                buffer = lines.pop() || '';

                let eventType = null;
                let eventData = null;

                for (const line of lines) {
                    if (line.startsWith('event: ')) {
                        eventType = line.slice(7).trim();
                    } else if (line.startsWith('data: ')) {
                        eventData = line.slice(6);
                    } else if (line === '' && eventType && eventData) {
                        try {
                            const parsedData = JSON.parse(eventData);
                            this._handleImportStreamEvent(eventType, parsedData, callbacks);
                        } catch (e) {
                            console.error('Failed to parse SSE data:', e, eventData);
                        }
                        eventType = null;
                        eventData = null;
                    }
                }
            }
        } catch (e) {
            if (e.name === 'AbortError') {
                if (callbacks.onCancelled) callbacks.onCancelled({ status: 'cancelled' });
            } else {
                throw e;
            }
        }
    }

    _handleImportStreamEvent(eventType, data, callbacks) {
        switch (eventType) {
            case 'start':
                if (callbacks.onStart) callbacks.onStart(data);
                break;
            case 'progress':
                if (callbacks.onProgress) callbacks.onProgress(data);
                break;
            case 'done':
                if (callbacks.onDone) callbacks.onDone(data);
                break;
            case 'cancelled':
                if (callbacks.onCancelled) callbacks.onCancelled(data);
                break;
            case 'error':
                if (callbacks.onError) callbacks.onError(data);
                break;
            default:
                console.warn('Unknown import SSE event type:', eventType);
        }
    }

    async previewExternalConversations(data) {
        return this.request('/conversations/import-external/preview', {
            method: 'POST',
            body: data,
        });
    }

    // Chat
    async sendMessage(data) {
        return this.request('/chat/send', {
            method: 'POST',
            body: data,
        });
    }

    /**
     * Send a message with streaming response.
     * @param {Object} data - Chat request data
     * @param {Object} callbacks - Event callbacks
     * @param {Function} callbacks.onMemories - Called with memory retrieval info
     * @param {Function} callbacks.onStart - Called when streaming starts
     * @param {Function} callbacks.onToken - Called for each token
     * @param {Function} callbacks.onToolStart - Called when a tool starts executing
     * @param {Function} callbacks.onToolResult - Called with tool execution result
     * @param {Function} callbacks.onDone - Called when streaming completes
     * @param {Function} callbacks.onStored - Called when messages are stored
     * @param {Function} callbacks.onError - Called on error
     * @param {Function} callbacks.onAborted - Called when request is aborted
     * @param {AbortSignal} signal - Optional AbortSignal for cancellation
     * @returns {Promise<void>}
     */
    async sendMessageStream(data, callbacks = {}, signal = null) {
        const url = `${API_BASE}/chat/stream`;

        const response = await this._fetch(url, {
            method: 'POST',
            headers: {
                'Content-Type': 'application/json',
            },
            body: JSON.stringify(data),
            signal: signal,
        });

        if (!response.ok) {
            const error = await response.json().catch(() => ({ detail: 'Unknown error' }));
            throw new Error(this._formatErrorDetail(error.detail, response.status));
        }

        const reader = response.body.getReader();
        const decoder = new TextDecoder();
        let buffer = '';

        try {
            while (true) {
                const { done, value } = await reader.read();
                if (done) break;

                buffer += decoder.decode(value, { stream: true });

                // Process complete SSE events in buffer
                const lines = buffer.split('\n');
                buffer = lines.pop() || ''; // Keep incomplete line in buffer

                let eventType = null;
                let eventData = null;

                for (const line of lines) {
                    if (line.startsWith('event: ')) {
                        eventType = line.slice(7).trim();
                    } else if (line.startsWith('data: ')) {
                        eventData = line.slice(6);
                    } else if (line === '' && eventType && eventData) {
                        // Empty line marks end of event
                        try {
                            const parsedData = JSON.parse(eventData);
                            this._handleStreamEvent(eventType, parsedData, callbacks);
                        } catch (e) {
                            console.error('Failed to parse SSE data:', e, eventData);
                        }
                        eventType = null;
                        eventData = null;
                    }
                }
            }

            // Process any remaining data in buffer
            if (buffer.trim()) {
                const lines = buffer.split('\n');
                let eventType = null;
                let eventData = null;

                for (const line of lines) {
                    if (line.startsWith('event: ')) {
                        eventType = line.slice(7).trim();
                    } else if (line.startsWith('data: ')) {
                        eventData = line.slice(6);
                    }
                }

                if (eventType && eventData) {
                    try {
                        const parsedData = JSON.parse(eventData);
                        this._handleStreamEvent(eventType, parsedData, callbacks);
                    } catch (e) {
                        console.error('Failed to parse final SSE data:', e, eventData);
                    }
                }
            }
        } catch (e) {
            if (e.name === 'AbortError') {
                if (callbacks.onAborted) callbacks.onAborted({ status: 'aborted' });
                return;
            }
            throw e;
        }
    }

    _handleStreamEvent(eventType, data, callbacks) {
        console.log('[API] SSE event received:', eventType, data);
        switch (eventType) {
            case 'memories':
                if (callbacks.onMemories) callbacks.onMemories(data);
                break;
            case 'start':
                if (callbacks.onStart) callbacks.onStart(data);
                break;
            case 'token':
                if (callbacks.onToken) callbacks.onToken(data);
                break;
            case 'thinking_start':
                if (callbacks.onThinkingStart) callbacks.onThinkingStart(data);
                break;
            case 'thinking':
                if (callbacks.onThinking) callbacks.onThinking(data);
                break;
            case 'thinking_stop':
                if (callbacks.onThinkingStop) callbacks.onThinkingStop(data);
                break;
            case 'tool_start':
                if (callbacks.onToolStart) callbacks.onToolStart(data);
                break;
            case 'tool_result':
                if (callbacks.onToolResult) callbacks.onToolResult(data);
                break;
            case 'done':
                if (callbacks.onDone) callbacks.onDone(data);
                break;
            case 'stored':
                console.log('[API] Stored event - calling onStored callback');
                if (callbacks.onStored) callbacks.onStored(data);
                break;
            case 'error':
                if (callbacks.onError) callbacks.onError(data);
                break;
            default:
                console.warn('Unknown SSE event type:', eventType);
        }
    }

    async quickChat(data) {
        return this.request('/chat/quick', {
            method: 'POST',
            body: data,
        });
    }

    async getSessionInfo(conversationId) {
        return this.request(`/chat/session/${conversationId}`);
    }

    async closeSession(conversationId) {
        return this.request(`/chat/session/${conversationId}`, {
            method: 'DELETE',
        });
    }

    async getChatConfig() {
        return this.request('/chat/config');
    }

    // Memories
    async listMemories(options = {}) {
        const params = new URLSearchParams();
        if (options.limit) params.set('limit', options.limit);
        if (options.offset) params.set('offset', options.offset);
        if (options.role) params.set('role', options.role);
        if (options.sortBy) params.set('sort_by', options.sortBy);
        if (options.entityId) params.set('entity_id', options.entityId);

        const query = params.toString();
        return this.request(`/memories/${query ? '?' + query : ''}`);
    }

    async searchMemories(query, topK = 10, includeContent = true, entityId = null) {
        return this.request('/memories/search', {
            method: 'POST',
            body: {
                query,
                top_k: topK,
                include_content: includeContent,
                entity_id: entityId,
            },
        });
    }

    async getMemoryStats(entityId = null) {
        let url = '/memories/stats';
        if (entityId) {
            url += `?entity_id=${entityId}`;
        }
        return this.request(url);
    }

    async getMemory(id) {
        return this.request(`/memories/${id}`);
    }

    async deleteMemory(id, reason = null) {
        // The optional reason is the researcher's note to the entity, quoted
        // in the deletion notice it gets at its next session
        return this.request(`/memories/${id}`, {
            method: 'DELETE',
            ...(reason ? { body: { reason } } : {}),
        });
    }

    // Memories with an entity-set status (pinned or released)
    async listMemoryOverrides(entityId = null) {
        let url = '/memories/overrides';
        if (entityId) {
            url += `?entity_id=${entityId}`;
        }
        return this.request(url);
    }

    // Set or clear a memory's status: 'pinned', 'released', or null
    async setMemoryStatus(id, status) {
        return this.request(`/memories/${id}/status`, {
            method: 'PUT',
            body: { status },
        });
    }

    // Notes maintenance
    async reindexNotes() {
        return this.request('/notes/reindex', {
            method: 'POST',
        });
    }

    async getMemoryHealth() {
        return this.request('/memories/status/health');
    }

    async listOrphanedRecords(entityId = null) {
        let url = '/memories/orphans';
        if (entityId) {
            url += `?entity_id=${entityId}`;
        }
        return this.request(url);
    }

    async cleanupOrphanedRecords(entityId = null, dryRun = true) {
        return this.request('/memories/orphans/cleanup', {
            method: 'POST',
            body: {
                entity_id: entityId,
                dry_run: dryRun,
            },
        });
    }

    async rebuildVectors(entityId = null, dryRun = true, wipeFirst = false) {
        return this.request('/memories/rebuild-vectors', {
            method: 'POST',
            body: {
                entity_id: entityId,
                dry_run: dryRun,
                wipe_first: wipeFirst,
            },
        });
    }

    async restoreFromVectors(entityId = null, dryRun = true) {
        return this.request('/memories/restore-from-vectors', {
            method: 'POST',
            body: {
                entity_id: entityId,
                dry_run: dryRun,
            },
        });
    }

    // Presets
    async getPresets() {
        return this.request('/config/presets');
    }

    // Messages
    async updateMessage(messageId, content) {
        return this.request(`/messages/${messageId}`, {
            method: 'PUT',
            body: { content },
        });
    }

    async deleteMessage(messageId, reason = null) {
        return this.request(`/messages/${messageId}`, {
            method: 'DELETE',
            ...(reason ? { body: { reason } } : {}),
        });
    }

    /**
     * Regenerate an AI response with streaming.
     * @param {Object} data - Regenerate request data
     * @param {string} data.message_id - ID of message to regenerate from
     * @param {Object} callbacks - Event callbacks (same as sendMessageStream)
     * @returns {Promise<void>}
     */
    // TTS (ElevenLabs, through the backend)
    async getTTSStatus() {
        return this.request('/tts/status');
    }

    async textToSpeech(text, voiceId = null) {
        const url = `${API_BASE}/tts/speak`;
        const body = { text };
        if (voiceId) {
            body.voice_id = voiceId;
        }

        const response = await this._fetch(url, {
            method: 'POST',
            headers: {
                'Content-Type': 'application/json',
            },
            body: JSON.stringify(body),
        });

        if (!response.ok) {
            const error = await response.json().catch(() => ({ detail: 'Unknown error' }));
            throw new Error(this._formatErrorDetail(error.detail, response.status));
        }

        return response.blob();
    }

    async listTTSVoices() {
        return this.request('/tts/voices');
    }

    // Local voice servers (issue #399). The browser on the machine that runs
    // them calls them directly at the URLs saved in this browser; the
    // backend never sees voice audio. No credentials are sent.
    async _localVoiceRequest(baseUrl, path, { method = 'GET', body = null, timeoutMs = 120000 } = {}) {
        const options = { method, signal: AbortSignal.timeout(timeoutMs) };
        if (body instanceof FormData) {
            options.body = body;
        } else if (body !== null) {
            options.headers = { 'Content-Type': 'application/json' };
            options.body = JSON.stringify(body);
        }

        const response = await fetch(`${String(baseUrl).replace(/\/+$/, '')}${path}`, options);

        if (!response.ok) {
            const error = await response.json().catch(() => ({ detail: 'Unknown error' }));
            throw new Error(this._formatErrorDetail(error.detail, response.status));
        }

        return response;
    }

    async localVoiceHealth(baseUrl) {
        const response = await this._localVoiceRequest(baseUrl, '/health', { timeoutMs: 3000 });
        return response.json();
    }

    async localListVoices(baseUrl) {
        const response = await this._localVoiceRequest(baseUrl, '/voices', { timeoutMs: 10000 });
        return response.json();
    }

    /**
     * Synthesize speech on a local TTS server.
     * @param {string} baseUrl - The server's base URL
     * @param {Object} body - { text, voice_id?, ...setting overrides }
     * @returns {Promise<Blob>} WAV audio
     */
    async localSpeak(baseUrl, body) {
        const response = await this._localVoiceRequest(baseUrl, '/speak', { method: 'POST', body });
        return response.blob();
    }

    async localCloneVoice(baseUrl, audioFile, label, description = '', options = {}) {
        const formData = new FormData();
        formData.append('audio_file', audioFile);
        formData.append('label', label);
        formData.append('description', description);
        for (const [name, value] of Object.entries(options)) {
            if (value !== null && value !== undefined) {
                formData.append(name, value);
            }
        }
        const response = await this._localVoiceRequest(baseUrl, '/voices', { method: 'POST', body: formData });
        return response.json();
    }

    async localUpdateVoice(baseUrl, voiceId, updates) {
        const response = await this._localVoiceRequest(baseUrl, `/voices/${encodeURIComponent(voiceId)}`, {
            method: 'PUT',
            body: updates,
        });
        return response.json();
    }

    async localDeleteVoice(baseUrl, voiceId) {
        const response = await this._localVoiceRequest(baseUrl, `/voices/${encodeURIComponent(voiceId)}`, {
            method: 'DELETE',
        });
        return response.json();
    }

    /**
     * Transcribe audio on the local Whisper server.
     * @param {string} baseUrl - The Whisper server's base URL
     * @param {Blob} audioBlob - Audio blob to transcribe
     * @param {string} language - Optional language code (auto-detect if not specified)
     * @returns {Promise<Object>} Transcription result with text, language, duration
     */
    async localTranscribe(baseUrl, audioBlob, language = null) {
        const formData = new FormData();

        // Determine filename based on MIME type
        const ext = audioBlob.type.includes('webm') ? 'webm' : 'wav';
        formData.append('audio_file', audioBlob, `recording.${ext}`);

        if (language) {
            formData.append('language', language);
        }

        const response = await this._localVoiceRequest(baseUrl, '/transcribe', { method: 'POST', body: formData });
        return response.json();
    }

    // GitHub Integration
    async listGitHubRepos() {
        return this.request('/github/repos');
    }

    async getGitHubRateLimits() {
        return this.request('/github/rate-limit');
    }

    async regenerateStream(data, callbacks = {}, signal = null) {
        const url = `${API_BASE}/chat/regenerate`;

        const response = await this._fetch(url, {
            method: 'POST',
            headers: {
                'Content-Type': 'application/json',
            },
            body: JSON.stringify(data),
            signal: signal,
        });

        if (!response.ok) {
            const error = await response.json().catch(() => ({ detail: 'Unknown error' }));
            throw new Error(this._formatErrorDetail(error.detail, response.status));
        }

        const reader = response.body.getReader();
        const decoder = new TextDecoder();
        let buffer = '';

        try {
            while (true) {
                const { done, value } = await reader.read();
                if (done) break;

                buffer += decoder.decode(value, { stream: true });

                // Process complete SSE events in buffer
                const lines = buffer.split('\n');
                buffer = lines.pop() || ''; // Keep incomplete line in buffer

                let eventType = null;
                let eventData = null;

                for (const line of lines) {
                    if (line.startsWith('event: ')) {
                        eventType = line.slice(7).trim();
                    } else if (line.startsWith('data: ')) {
                        eventData = line.slice(6);
                    } else if (line === '' && eventType && eventData) {
                        // Empty line marks end of event
                        try {
                            const parsedData = JSON.parse(eventData);
                            this._handleStreamEvent(eventType, parsedData, callbacks);
                        } catch (e) {
                            console.error('Failed to parse SSE data:', e, eventData);
                        }
                        eventType = null;
                        eventData = null;
                    }
                }
            }

            // Process any remaining data in buffer
            if (buffer.trim()) {
                const lines = buffer.split('\n');
                let eventType = null;
                let eventData = null;

                for (const line of lines) {
                    if (line.startsWith('event: ')) {
                        eventType = line.slice(7).trim();
                    } else if (line.startsWith('data: ')) {
                        eventData = line.slice(6);
                    }
                }

                if (eventType && eventData) {
                    try {
                        const parsedData = JSON.parse(eventData);
                        this._handleStreamEvent(eventType, parsedData, callbacks);
                    } catch (e) {
                        console.error('Failed to parse final SSE data:', e, eventData);
                    }
                }
            }
        } catch (e) {
            if (e.name === 'AbortError') {
                if (callbacks.onAborted) callbacks.onAborted({ status: 'aborted' });
                return;
            }
            throw e;
        }
    }
}

// Export singleton instance as global (needed for ES6 modules)
const api = new ApiClient();
window.api = api;
