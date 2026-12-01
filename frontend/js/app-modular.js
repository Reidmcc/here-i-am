/**
 * Here I Am - Main Application Entry Point
 * This file orchestrates all modules and serves as the central coordinator.
 */

// Import modules
import { state, resetMemoryState, loadEntityModelsFromStorage, loadSelectedVoiceFromStorage, loadResearcherName, loadEnterInsertsNewline, loadLocalVoiceSettings, loadMessageInputHeight, saveMessageInputHeight, getValidSavedEntityModel, LEGACY_ENTITY_PROMPTS_KEY } from './modules/state.js';
import { setToastContainer, showToast, escapeHtml } from './modules/utils.js';
import { loadTheme, getCurrentTheme } from './modules/theme.js';
import {
    setElements as setAuthElements,
    setCallbacks as setAuthCallbacks,
    showLogin,
    submitLogin,
    ensureLoggedIn,
    logOut
} from './modules/auth.js';
import { setElements as setModalElements, showModal, hideModal, closeActiveModal, closeAllDropdowns } from './modules/modals.js';
import {
    setElements as setEntityElements,
    setCallbacks as setEntityCallbacks,
    loadEntities,
    handleEntityChange,
    getEntityLabel,
    showMultiEntityModal,
    hideMultiEntityModal,
    confirmMultiEntitySelection,
    showEntityResponderSelector,
    hideEntityResponderSelector,
    selectResponder,
    cancelResponderSelection,
    updateModelSelectorForProvider,
    updateModelSelectorMultiEntityState
} from './modules/entities.js';
import {
    setElements as setConversationElements,
    setCallbacks as setConversationCallbacks,
    loadConversations,
    renderConversationList,
    toggleConversationDropdown,
    createNewConversation,
    loadConversation,
    showArchiveModalForConversation,
    archiveConversation,
    showRenameModalForConversation,
    renameConversation,
    showDeleteModal,
    deleteConversation,
    showArchivedModal,
    unarchiveConversation
} from './modules/conversations.js';
import {
    setElements as setMessageElements,
    setCallbacks as setMessageCallbacks,
    addMessage,
    addToolMessage,
    collectSavedReflections,
    clearMessages,
    copyMessage,
    isNearBottom,
    scrollToBottom
} from './modules/messages.js';
import {
    setElements as setAttachmentElements,
    setCallbacks as setAttachmentCallbacks,
    initDragAndDrop,
    handleFileSelect,
    removeAttachment,
    hasAttachments
} from './modules/attachments.js';
import {
    setElements as setChatElements,
    setCallbacks as setChatCallbacks,
    sendMessage,
    sendMessageWithResponder,
    stopGeneration,
    regenerateMessage,
    regenerateMessageWithEntity,
    startEditMessage,
    startContinuationMode,
    sendClosingTurn
} from './modules/chat.js';
import {
    setElements as setMemoryElements,
    updateMemoriesPanel,
    showMemoriesModal,
    searchMemories,
    checkForOrphans,
    cleanupOrphans,
    previewRebuildVectors,
    runRebuildVectors,
    previewRestoreDatabase,
    runRestoreDatabase
} from './modules/memories.js';
import {
    setElements as setVoiceElements,
    checkTTSStatus,
    speakMessage,
    showVoiceCloneModal,
    hideVoiceCloneModal,
    updateVoiceCloneButton,
    createVoiceClone,
    deleteVoice,
    showVoiceEditModal,
    hideVoiceEditModal,
    saveVoiceEdit,
    checkSTTStatus,
    toggleVoiceDictation
} from './modules/voice.js';
import {
    setElements as setSettingsElements,
    setCallbacks as setSettingsCallbacks,
    applySettings,
    loadPreset,
    loadPresets,
    updateTemperatureControlState,
    updateVerbosityControlState,
    updateThinkingEffortControlState,
    updateTemperatureRange,
    updateModelIndicator,
    initializeSettingsUI,
    updateLocalVoiceOptionsVisibility
} from './modules/settings.js';
import {
    setElements as setImportExportElements,
    setCallbacks as setImportExportCallbacks,
    exportConversation,
    handleImportFileChange,
    previewImportFile,
    toggleAllImportCheckboxes,
    importExternalConversations,
    cancelImport,
    resetImportModal
} from './modules/import-export.js';

// Reference to global API client
const api = window.api;

// Default auto-resize cap for the message textarea (matches the CSS max-height).
const DEFAULT_MESSAGE_INPUT_MAX_HEIGHT = 200;
// Smallest height the divider can shrink the message textarea to.
const MESSAGE_INPUT_MIN_HEIGHT = 44;
// Minimum slice of the conversation area kept visible so the end of the most
// recent message is never hidden behind an enlarged message-entry section.
const MIN_MESSAGES_VISIBLE_HEIGHT = 60;

/**
 * Main Application Class
 * Coordinates all modules and handles initialization
 */
class App {
    constructor() {
        this.cacheElements();
        this.initializeModules();
        this.bindEvents();
        this.initialize();
    }

    /**
     * Cache all DOM element references
     */
    cacheElements() {
        this.elements = {
            // Main layout
            sidebar: document.getElementById('sidebar'),
            mainContent: document.getElementById('main-content'),
            messagesContainer: document.getElementById('messages-container'),
            messages: document.getElementById('messages'),
            welcomeMessage: document.getElementById('welcome-message'),

            // Entity selector
            entitySelect: document.getElementById('entity-select'),
            entityDescription: document.getElementById('entity-description'),

            // Conversation list
            conversationList: document.getElementById('conversation-list'),
            newConversationBtn: document.getElementById('new-conversation'),
            conversationTitle: document.getElementById('conversation-title'),
            conversationMeta: document.getElementById('conversation-meta'),

            // Chat input
            messageInput: document.getElementById('message-input'),
            inputArea: document.querySelector('.input-area'),
            readonlyNotice: document.getElementById('readonly-notice'),
            inputResizer: document.getElementById('input-resizer'),
            sendBtn: document.getElementById('send-btn'),
            stopBtn: document.getElementById('stop-btn'),
            continueBtn: document.getElementById('continue-btn'),
            tokenCount: document.getElementById('token-count'),
            modelIndicator: document.getElementById('model-indicator'),

            // Attachments
            attachBtn: document.getElementById('attach-btn'),
            fileInput: document.getElementById('file-input'),
            attachmentPreview: document.getElementById('attachment-preview'),
            attachmentList: document.getElementById('attachment-list'),

            // Voice / Dictation
            dictationBtn: document.getElementById('dictation-btn'),
            voiceBtn: document.getElementById('dictation-btn'),  // Alias for voice.js compatibility

            // Sidebar buttons
            settingsBtn: document.getElementById('settings-btn'),
            memoriesBtn: document.getElementById('memories-btn'),
            exportBtn: document.getElementById('export-btn'),
            closingTurnBtn: document.getElementById('closing-turn-btn'),
            archivedBtn: document.getElementById('archived-btn'),

            // Settings modal
            settingsModal: document.getElementById('settings-modal'),
            modelSelect: document.getElementById('model-select'),
            temperatureInput: document.getElementById('temperature-input'),
            temperatureNumber: document.getElementById('temperature-number'),
            maxTokensInput: document.getElementById('max-tokens-input'),
            conversationTypeSelect: document.getElementById('conversation-type-select'),
            systemPromptInput: document.getElementById('system-prompt-input'),
            systemPromptLabel: document.getElementById('system-prompt-label'),
            systemPromptHelp: document.getElementById('system-prompt-help'),
            presetSelect: document.getElementById('preset-select'),
            themeSelect: document.getElementById('theme-select'),

            // Login (issue #396)
            loginOverlay: document.getElementById('login-overlay'),
            loginForm: document.getElementById('login-form'),
            loginMessage: document.getElementById('login-message'),
            loginPassword: document.getElementById('login-password'),
            loginError: document.getElementById('login-error'),
            loginSubmit: document.getElementById('login-submit'),
            logoutBtn: document.getElementById('logout-btn'),
            logoutEverywhereBtn: document.getElementById('logout-everywhere-btn'),
            verbositySelect: document.getElementById('verbosity-select'),
            thinkingEffortSelect: document.getElementById('thinking-effort-select'),
            researcherNameInput: document.getElementById('researcher-name-input'),
            enterInsertsNewlineCheckbox: document.getElementById('enter-inserts-newline'),
            voiceSelect: document.getElementById('voice-select'),
            voiceSelectGroup: document.getElementById('voice-select-group'),

            // This browser's local voice servers (issue #399)
            localVoiceEnabled: document.getElementById('local-voice-enabled'),
            localVoiceOptions: document.getElementById('local-voice-options'),
            localVoiceStyletts2Url: document.getElementById('local-voice-styletts2-url'),
            localVoiceXttsUrl: document.getElementById('local-voice-xtts-url'),
            localVoiceWhisperUrl: document.getElementById('local-voice-whisper-url'),
            localDictationMode: document.getElementById('local-dictation-mode'),
            localVoiceStatus: document.getElementById('local-voice-status'),

            // TTS provider info
            ttsProviderGroup: document.getElementById('tts-provider-group'),
            ttsProviderName: document.getElementById('tts-provider-name'),
            ttsProviderStatus: document.getElementById('tts-provider-status'),

            // Voice cloning group
            voiceCloneGroup: document.getElementById('voice-clone-group'),

            // Voice management
            voiceManageGroup: document.getElementById('voice-manage-group'),
            voiceList: document.getElementById('voice-list'),

            // StyleTTS 2 parameters
            styletts2ParamsGroup: document.getElementById('styletts2-params-group'),
            styletts2Alpha: document.getElementById('styletts2-alpha'),
            styletts2Beta: document.getElementById('styletts2-beta'),
            styletts2DiffusionSteps: document.getElementById('styletts2-diffusion-steps'),
            styletts2EmbeddingScale: document.getElementById('styletts2-embedding-scale'),
            styletts2Speed: document.getElementById('styletts2-speed'),

            // GitHub settings
            githubReposContainer: document.getElementById('github-repos-container'),
            githubRateLimits: document.getElementById('github-rate-limits'),

            // Memories modal
            memoriesModal: document.getElementById('memories-modal'),

            // Memory panel (sidebar)
            memoriesPanel: document.getElementById('memories-panel'),
            memoriesToggle: document.getElementById('memories-toggle'),
            memoryCount: document.getElementById('memory-count'),
            memoriesContent: document.getElementById('memories-content'),

            // Archive modal
            archiveModal: document.getElementById('archive-modal'),
            archiveConversationTitle: document.getElementById('archive-conversation-title'),

            // Rename modal
            renameModal: document.getElementById('rename-modal'),
            renameInput: document.getElementById('rename-input'),

            // Delete modal
            deleteModal: document.getElementById('delete-modal'),
            deleteConversationTitle: document.getElementById('delete-conversation-title'),

            // Archived modal
            archivedModal: document.getElementById('archived-modal'),
            archivedList: document.getElementById('archived-list'),

            // Multi-entity modal
            multiEntityModal: document.getElementById('multi-entity-modal'),
            multiEntityList: document.getElementById('multi-entity-list'),
            confirmMultiEntity: document.getElementById('confirm-multi-entity'),

            // Entity responder selector
            entityResponderSelector: document.getElementById('entity-responder-selector'),
            entityResponderList: document.getElementById('entity-responder-list'),
            entityResponderPrompt: document.getElementById('entity-responder-prompt'),
            cancelResponderBtn: document.getElementById('cancel-responder-btn'),

            // Voice clone modal
            voiceCloneModal: document.getElementById('voice-clone-modal'),
            voiceCloneFile: document.getElementById('voice-clone-file'),
            voiceCloneName: document.getElementById('voice-clone-name'),
            voiceCloneDescription: document.getElementById('voice-clone-description'),
            voiceCloneTemperature: document.getElementById('voice-clone-temperature'),
            voiceCloneSpeed: document.getElementById('voice-clone-speed'),
            voiceCloneLengthPenalty: document.getElementById('voice-clone-length-penalty'),
            voiceCloneRepetitionPenalty: document.getElementById('voice-clone-repetition-penalty'),
            voiceCloneStatus: document.getElementById('voice-clone-status'),
            createVoiceCloneBtn: document.getElementById('create-voice-clone-btn'),

            // Voice edit modal
            voiceEditModal: document.getElementById('voice-edit-modal'),
            voiceEditId: document.getElementById('voice-edit-id'),
            voiceEditName: document.getElementById('voice-edit-name'),
            voiceEditDescription: document.getElementById('voice-edit-description'),
            voiceEditTemperature: document.getElementById('voice-edit-temperature'),
            voiceEditSpeed: document.getElementById('voice-edit-speed'),
            voiceEditLengthPenalty: document.getElementById('voice-edit-length-penalty'),
            voiceEditRepetitionPenalty: document.getElementById('voice-edit-repetition-penalty'),
            voiceEditAlpha: document.getElementById('voice-edit-alpha'),
            voiceEditBeta: document.getElementById('voice-edit-beta'),
            voiceEditDiffusionSteps: document.getElementById('voice-edit-diffusion-steps'),
            voiceEditEmbeddingScale: document.getElementById('voice-edit-embedding-scale'),
            voiceEditStatus: document.getElementById('voice-edit-status'),
            xttsParamsSection: document.getElementById('xtts-params-section'),
            styletts2ParamsSection: document.getElementById('styletts2-params-section'),
            saveVoiceEditBtn: document.getElementById('save-voice-edit'),
            deleteVoiceBtn: document.getElementById('delete-voice-btn'),

            // Import modal elements
            importModal: document.getElementById('import-modal'),
            importFile: document.getElementById('import-file'),
            importSource: document.getElementById('import-source'),
            importAllowReimport: document.getElementById('import-allow-reimport'),
            importPreviewBtn: document.getElementById('import-preview-btn'),
            importStatus: document.getElementById('import-status'),
            importStep1: document.getElementById('import-step-1'),
            importStep2: document.getElementById('import-step-2'),
            importPreviewInfo: document.getElementById('import-preview-info'),
            importConversationList: document.getElementById('import-conversation-list'),
            importBtn: document.getElementById('import-btn'),
            importCancelBtn: document.getElementById('import-cancel-btn'),
            importProgress: document.getElementById('import-progress'),
            importProgressBar: document.getElementById('import-progress-bar'),
            importProgressText: document.getElementById('import-progress-text'),

            // Toast container
            toastContainer: document.getElementById('toast-container'),
        };
    }

    /**
     * Initialize all modules with element references and callbacks
     */
    initializeModules() {
        // Set toast container for utils
        setToastContainer(this.elements.toastContainer);

        // Initialize modal module
        setModalElements(this.elements);

        // Login (issue #396): a 401 from any request shows the form. A
        // session that ends while the page is open says so.
        setAuthElements({
            overlay: this.elements.loginOverlay,
            message: this.elements.loginMessage,
            password: this.elements.loginPassword,
            error: this.elements.loginError,
            submit: this.elements.loginSubmit,
        });
        setAuthCallbacks({
            // Once the app has started, logging back in lifts the form and
            // leaves the page (and anything typed on it) as it is
            isRunning: () => this.started === true,
            onResumed: () => {
                this.loggedIn = true;
                showToast('Logged in again. Anything that failed while you were logged out can be retried.', 'success');
            },
        });
        window.api.setUnauthorizedHandler(() => showLogin(
            this.loggedIn ? 'Your login has ended. Log in again to continue.' : undefined
        ));

        // Initialize entity module
        setEntityElements(this.elements);
        setEntityCallbacks({
            onEntityLoaded: (entities) => this.onEntitiesLoaded(entities),
            onEntityChanged: (entityId) => this.onEntityChanged(entityId),
            onMultiEntityConfirmed: () => this.onMultiEntityConfirmed(),
            onResponderSelected: () => this.onResponderSelected(),
            loadConversations: () => loadConversations(),
        });

        // Initialize conversation module
        setConversationElements(this.elements);
        setConversationCallbacks({
            onConversationLoad: (conv, messages) => this.onConversationLoaded(conv, messages),
            onConversationCreated: (conv) => this.onConversationCreated(conv),
            renderMessages: (messages, latestAssistantId) => this.renderMessages(messages, latestAssistantId),
            updateHeader: (conv) => this.updateConversationHeader(conv),
            updateMemoriesPanel: () => updateMemoriesPanel(),
            clearMessages: () => clearMessages(),
            setReadOnlyMode: (readOnly) => this.setReadOnlyMode(readOnly),
        });

        // Initialize message module
        setMessageElements(this.elements);
        setMessageCallbacks({
            onEditMessage: (el, id, content) => startEditMessage(el, id, content),
            onRegenerateMessage: (id) => regenerateMessage(id),
            onSpeakMessage: (content, btn, id) => speakMessage(content, btn, id),
            scrollToBottom: () => scrollToBottom(),
        });

        // Initialize attachment module
        setAttachmentElements(this.elements);
        setAttachmentCallbacks({
            onAttachmentsChanged: () => this.handleInputChange(),
        });

        // Initialize chat module
        setChatElements(this.elements);
        setChatCallbacks({
            onConversationUpdate: (conv) => this.onConversationUpdate(conv),
            renderConversationList: () => renderConversationList(),
            getEntityLabel: (id) => getEntityLabel(id),
            showEntityResponderSelector: (mode) => showEntityResponderSelector(mode),
            hideEntityResponderSelector: () => hideEntityResponderSelector(),
            handleInputChange: () => this.handleInputChange(),
            createNewConversation: (skip) => createNewConversation(skip),
            showMultiEntityModal: () => showMultiEntityModal(),
            copyMessage: (content, btn) => copyMessage(content, btn),
            speakMessage: (content, btn, id) => speakMessage(content, btn, id),
        });

        // Initialize memory module
        setMemoryElements(this.elements);

        // Initialize voice module
        setVoiceElements(this.elements);

        // Initialize settings module
        setSettingsElements(this.elements);
        setSettingsCallbacks({
            updateModelIndicator: () => this.updateModelIndicator(),
            getMaxTemperatureForCurrentEntity: () => this.getMaxTemperatureForCurrentEntity(),
        });

        // Initialize import/export module
        setImportExportElements(this.elements);
        setImportExportCallbacks({
            loadConversations: () => loadConversations(),
        });
    }

    /**
     * Bind all event listeners
     */
    bindEvents() {
        // Login and logout
        this.elements.loginForm?.addEventListener('submit', (e) => submitLogin(e));
        const loggingOut = (everywhere) => logOut(everywhere).catch((error) => {
            showToast(`Could not log out: ${error.message}`, 'error');
        });
        this.elements.logoutBtn?.addEventListener('click', () => loggingOut(false));
        this.elements.logoutEverywhereBtn?.addEventListener('click', () => loggingOut(true));

        // Send message
        this.elements.sendBtn?.addEventListener('click', () => sendMessage());
        this.elements.messageInput?.addEventListener('keydown', (e) => {
            if (e.key === 'Enter' && !e.shiftKey && !state.settings.enterInsertsNewline) {
                e.preventDefault();
                sendMessage();
            }
        });
        this.elements.messageInput?.addEventListener('input', () => this.handleInputChange());

        // Draggable divider to resize the message-entry area
        this.setupInputResizer();

        // Stop generation
        this.elements.stopBtn?.addEventListener('click', () => stopGeneration());

        // Continue button (multi-entity)
        this.elements.continueBtn?.addEventListener('click', () => startContinuationMode());
        this.elements.closingTurnBtn?.addEventListener('click', () => sendClosingTurn());

        // New conversation
        this.elements.newConversationBtn?.addEventListener('click', () => createNewConversation());

        // Entity selector
        this.elements.entitySelect?.addEventListener('change', (e) => handleEntityChange(e.target.value));

        // Sidebar buttons
        this.elements.settingsBtn?.addEventListener('click', () => this.openSettings());
        this.elements.memoriesBtn?.addEventListener('click', () => showMemoriesModal());
        this.elements.exportBtn?.addEventListener('click', () => exportConversation());
        this.elements.archivedBtn?.addEventListener('click', () => showArchivedModal());

        // Memory panel toggle (in chat area)
        this.elements.memoriesToggle?.addEventListener('click', () => {
            this.elements.memoriesPanel?.classList.toggle('collapsed');
        });

        // Attachments
        this.elements.attachBtn?.addEventListener('click', () => this.elements.fileInput?.click());
        this.elements.fileInput?.addEventListener('change', (e) => handleFileSelect(e));
        initDragAndDrop();

        // Voice dictation
        this.elements.dictationBtn?.addEventListener('click', () => toggleVoiceDictation());

        // Settings modal
        document.getElementById('close-settings')?.addEventListener('click', () => hideModal('settingsModal'));
        document.getElementById('apply-settings')?.addEventListener('click', () => applySettings());
        this.elements.temperatureInput?.addEventListener('input', (e) => {
            if (this.elements.temperatureNumber) {
                this.elements.temperatureNumber.value = e.target.value;
            }
        });
        this.elements.temperatureNumber?.addEventListener('input', (e) => {
            let value = parseFloat(e.target.value);
            const maxTemp = this.getMaxTemperatureForCurrentEntity();
            if (isNaN(value)) value = 1.0;
            if (value < 0) value = 0;
            if (value > maxTemp) value = maxTemp;
            if (this.elements.temperatureInput) {
                this.elements.temperatureInput.value = value;
            }
        });
        this.elements.modelSelect?.addEventListener('change', () => {
            updateTemperatureControlState();
            updateVerbosityControlState();
            updateThinkingEffortControlState();
        });
        this.elements.presetSelect?.addEventListener('change', (e) => loadPreset(e.target.value));
        this.elements.localVoiceEnabled?.addEventListener('change', () => updateLocalVoiceOptionsVisibility());

        // Memories modal
        document.getElementById('close-memories')?.addEventListener('click', () => hideModal('memoriesModal'));
        document.getElementById('memory-search-btn')?.addEventListener('click', () => searchMemories());
        document.getElementById('memory-search-input')?.addEventListener('keydown', (e) => {
            if (e.key === 'Enter') {
                e.preventDefault();
                searchMemories();
            }
        });
        document.getElementById('check-orphans-btn')?.addEventListener('click', () => checkForOrphans());
        document.getElementById('cleanup-orphans-btn')?.addEventListener('click', () => cleanupOrphans());
        document.getElementById('preview-rebuild-vectors-btn')?.addEventListener('click', () => previewRebuildVectors());
        document.getElementById('run-rebuild-vectors-btn')?.addEventListener('click', () => runRebuildVectors());
        document.getElementById('preview-restore-db-btn')?.addEventListener('click', () => previewRestoreDatabase());
        document.getElementById('run-restore-db-btn')?.addEventListener('click', () => runRestoreDatabase());

        // Archive modal
        document.getElementById('close-archive')?.addEventListener('click', () => hideModal('archiveModal'));
        document.getElementById('cancel-archive')?.addEventListener('click', () => hideModal('archiveModal'));
        document.getElementById('confirm-archive')?.addEventListener('click', () => archiveConversation());

        // Rename modal
        document.getElementById('close-rename')?.addEventListener('click', () => hideModal('renameModal'));
        document.getElementById('cancel-rename')?.addEventListener('click', () => hideModal('renameModal'));
        document.getElementById('confirm-rename')?.addEventListener('click', () => renameConversation());
        this.elements.renameInput?.addEventListener('keydown', (e) => {
            if (e.key === 'Enter') {
                e.preventDefault();
                renameConversation();
            }
        });

        // Archived modal
        document.getElementById('close-archived')?.addEventListener('click', () => hideModal('archivedModal'));

        // Delete modal
        document.getElementById('close-delete')?.addEventListener('click', () => hideModal('deleteModal'));
        document.getElementById('cancel-delete')?.addEventListener('click', () => hideModal('deleteModal'));
        document.getElementById('confirm-delete')?.addEventListener('click', () => deleteConversation());

        // Import modal
        this.elements.importFile?.addEventListener('change', () => handleImportFileChange());
        this.elements.importPreviewBtn?.addEventListener('click', () => previewImportFile());
        this.elements.importBtn?.addEventListener('click', () => importExternalConversations());
        this.elements.importCancelBtn?.addEventListener('click', () => cancelImport());
        document.getElementById('import-select-all-memory')?.addEventListener('change', (e) => toggleAllImportCheckboxes('memory', e.target.checked));
        document.getElementById('import-select-all-history')?.addEventListener('change', (e) => toggleAllImportCheckboxes('history', e.target.checked));
        document.getElementById('import-back-btn')?.addEventListener('click', () => resetImportModal());

        // Multi-entity modal
        document.getElementById('close-multi-entity')?.addEventListener('click', () => hideMultiEntityModal());
        document.getElementById('cancel-multi-entity')?.addEventListener('click', () => hideMultiEntityModal());
        this.elements.confirmMultiEntity?.addEventListener('click', () => confirmMultiEntitySelection());

        // Entity responder selector
        this.elements.cancelResponderBtn?.addEventListener('click', () => cancelResponderSelection());

        // Voice clone modal
        document.getElementById('close-voice-clone')?.addEventListener('click', () => hideVoiceCloneModal());
        document.getElementById('cancel-voice-clone')?.addEventListener('click', () => hideVoiceCloneModal());
        this.elements.voiceCloneFile?.addEventListener('change', () => updateVoiceCloneButton());
        this.elements.voiceCloneName?.addEventListener('input', () => updateVoiceCloneButton());
        this.elements.createVoiceCloneBtn?.addEventListener('click', () => createVoiceClone());
        document.getElementById('clone-voice-btn')?.addEventListener('click', () => showVoiceCloneModal());

        // Voice edit modal
        document.getElementById('close-voice-edit')?.addEventListener('click', () => hideVoiceEditModal());
        document.getElementById('cancel-voice-edit')?.addEventListener('click', () => hideVoiceEditModal());
        this.elements.saveVoiceEditBtn?.addEventListener('click', () => saveVoiceEdit());
        this.elements.deleteVoiceBtn?.addEventListener('click', () => deleteVoice());
        document.getElementById('edit-voice-btn')?.addEventListener('click', () => showVoiceEditModal());

        // Global keyboard shortcuts
        document.addEventListener('keydown', (e) => {
            if (e.key === 'Escape') {
                closeActiveModal();
                closeAllDropdowns();
            }
        });

        // Click outside to close dropdowns
        document.addEventListener('click', (e) => {
            if (!e.target.closest('.conversation-dropdown') && !e.target.closest('.conversation-menu-btn')) {
                closeAllDropdowns();
            }
        });
    }

    /**
     * Initialize the application
     */
    async initialize() {
        // Load theme
        loadTheme();
        if (this.elements.themeSelect) {
            this.elements.themeSelect.value = getCurrentTheme();
        }

        // Everything below asks the backend for something, and the backend
        // answers only to a login (issue #396). Logged out, the form is
        // showing and the page starts over once it is submitted.
        const loggedIn = await ensureLoggedIn();
        if (loggedIn === false) {
            return;
        }
        // null: the backend didn't answer, which the calls below report
        this.loggedIn = loggedIn === true;
        this.started = true;

        // Load saved state from localStorage (system prompts are backend-owned)
        loadEntityModelsFromStorage();
        loadSelectedVoiceFromStorage();
        const savedResearcherName = loadResearcherName();
        if (savedResearcherName) {
            state.settings.researcherName = savedResearcherName;
        }
        loadEnterInsertsNewline();

        // Restore the user's chosen message-entry height (divider position)
        loadMessageInputHeight();
        this.resizeMessageInput();

        // Load chat config (available models)
        await this.loadChatConfig();

        // Load system-prompt presets from the backend (source of truth)
        await loadPresets();

        // Load entities and conversations
        await loadEntities();

        // One-time migration: lift any prompts a previous version stored in
        // localStorage up to the backend (now the source of truth).
        await this.migrateLegacyEntityPrompts();

        // Check TTS status (this browser's local voice servers first)
        loadLocalVoiceSettings();
        await checkTTSStatus();

        // Check STT status
        await checkSTTStatus();

        // Load GitHub repos info
        await this.loadGitHubReposInfo();
    }

    /**
     * One-time migration of per-entity system prompts from localStorage to the
     * backend. Earlier versions persisted prompts client-side, which lost them
     * across browsers/sessions. We push any locally-saved prompt the backend
     * doesn't already have, then clear the localStorage key. Runs after
     * loadEntities() so state.entitySystemPrompts reflects the backend.
     */
    async migrateLegacyEntityPrompts() {
        let legacy;
        try {
            const raw = localStorage.getItem(LEGACY_ENTITY_PROMPTS_KEY);
            if (!raw) return;
            legacy = JSON.parse(raw);
        } catch {
            localStorage.removeItem(LEGACY_ENTITY_PROMPTS_KEY);
            return;
        }
        if (!legacy || typeof legacy !== 'object') {
            localStorage.removeItem(LEGACY_ENTITY_PROMPTS_KEY);
            return;
        }

        for (const [entityId, prompt] of Object.entries(legacy)) {
            const isKnown = state.entities.some(e => e.index_name === entityId);
            const backendHasPrompt = state.entitySystemPrompts[entityId] != null;
            if (isKnown && !backendHasPrompt && prompt) {
                try {
                    await api.updateEntitySystemPrompt(entityId, prompt);
                    state.entitySystemPrompts[entityId] = prompt;
                } catch (e) {
                    console.error('Failed to migrate entity system prompt:', e);
                    // Leave the localStorage key intact to retry on next load.
                    return;
                }
            }
        }

        localStorage.removeItem(LEGACY_ENTITY_PROMPTS_KEY);

        // Re-apply the active entity's prompt in case it was just migrated.
        if (state.selectedEntityId && state.selectedEntityId !== 'multi-entity') {
            state.settings.systemPrompt = state.entitySystemPrompts[state.selectedEntityId] ?? null;
        }
    }

    /**
     * Load chat configuration including available models
     */
    async loadChatConfig() {
        try {
            const config = await api.getChatConfig();
            state.availableModels = config.available_models || [];
            state.providers = config.providers || [];
            state.attachmentConfig = config.attachments || null;

            // Apply backend-configured defaults. These are the backend's domain
            // (config.py), so we honor them rather than relying on hardcoded
            // frontend values. Runs before loadEntities(), so per-entity model
            // selection can still override the model afterwards.
            if (config.default_model) {
                state.settings.model = config.default_model;
            }
            if (config.default_temperature !== undefined && config.default_temperature !== null) {
                state.settings.temperature = config.default_temperature;
            }
            if (config.default_max_tokens) {
                state.settings.maxTokens = config.default_max_tokens;
            }
        } catch (error) {
            console.error('Failed to load chat config:', error);
        }
    }

    /**
     * Open settings modal
     */
    openSettings() {
        initializeSettingsUI();
        updateTemperatureRange();
        updateModelSelectorMultiEntityState();
        showModal('settingsModal');
    }

    /**
     * Handle input change (enable/disable send button)
     */
    handleInputChange() {
        const hasContent = this.elements.messageInput?.value.trim().length > 0;
        const hasAttachmentsFlag = hasAttachments();

        if (this.elements.sendBtn) {
            this.elements.sendBtn.disabled = state.isLoading || (!hasContent && !hasAttachmentsFlag);
        }

        // Auto-resize textarea (or hold the user-chosen height from the divider)
        this.resizeMessageInput();
    }

    /**
     * Size the message textarea. When the user has dragged the divider to fix a
     * height, hold that height; otherwise auto-grow with content up to the
     * default cap.
     */
    resizeMessageInput() {
        const input = this.elements.messageInput;
        if (!input) return;

        if (state.messageInputHeight) {
            // User fixed the entry height via the divider — keep it, but never
            // let it grow past the space the chat area can spare, so the end of
            // the most recent message stays visible. The stored value is left
            // untouched so a larger window can restore the full chosen height.
            const height = Math.min(state.messageInputHeight, this.getMaxMessageInputHeight());
            input.style.maxHeight = height + 'px';
            input.style.height = height + 'px';
        } else {
            // Default behavior: grow with content up to the CSS-defined cap.
            input.style.maxHeight = '';
            input.style.height = 'auto';
            input.style.height = Math.min(input.scrollHeight, DEFAULT_MESSAGE_INPUT_MAX_HEIGHT) + 'px';
        }
    }

    /**
     * Largest height the message textarea may take while keeping at least a
     * sliver of the conversation content visible (so the bottom of the latest
     * message can never be covered by the entry section). Derived from the live
     * layout, so it adapts to window size and the memories panel.
     */
    getMaxMessageInputHeight() {
        const input = this.elements.messageInput;
        const chatArea = document.querySelector('.chat-area');
        const inputArea = document.querySelector('.input-area');
        const messages = this.elements.messagesContainer || document.querySelector('.messages-container');
        if (!input || !chatArea || !inputArea || !messages) {
            return Math.max(DEFAULT_MESSAGE_INPUT_MAX_HEIGHT, Math.round(window.innerHeight * 0.6));
        }

        const chatRect = chatArea.getBoundingClientRect();
        const messagesRect = messages.getBoundingClientRect();
        // Chrome above the conversation area (header, memories panel).
        const topUsed = messagesRect.top - chatRect.top;
        // Fixed parts of the input area other than the textarea itself
        // (padding, attachment preview, meta row, and the resizer handle).
        const inputExtras = inputArea.getBoundingClientRect().height - input.getBoundingClientRect().height;
        const resizerH = this.elements.inputResizer
            ? this.elements.inputResizer.getBoundingClientRect().height
            : 0;

        const available = chatRect.height - topUsed - resizerH - inputExtras - MIN_MESSAGES_VISIBLE_HEIGHT;
        return Math.max(MESSAGE_INPUT_MIN_HEIGHT, Math.floor(available));
    }

    /**
     * Wire the draggable divider that resizes the message-entry area.
     * Dragging up enlarges the textarea; the chosen height persists.
     */
    setupInputResizer() {
        const resizer = this.elements.inputResizer;
        const input = this.elements.messageInput;
        if (!resizer || !input) return;

        let startY = 0;
        let startHeight = 0;
        let wasAtBottom = true;

        const onPointerMove = (e) => {
            // Dragging up (smaller clientY) increases the height, but never
            // beyond the space that keeps the last message visible.
            const delta = startY - e.clientY;
            const newHeight = Math.min(
                Math.max(startHeight + delta, MESSAGE_INPUT_MIN_HEIGHT),
                this.getMaxMessageInputHeight()
            );
            state.messageInputHeight = newHeight;
            this.resizeMessageInput();
            // Growing the entry section shrinks the conversation area from the
            // bottom up. If the latest message was in view, keep it pinned so
            // the entry section never rises over the end of the conversation.
            if (wasAtBottom) scrollToBottom();
        };

        const onPointerUp = (e) => {
            resizer.classList.remove('dragging');
            document.body.classList.remove('resizing-input');
            window.removeEventListener('pointermove', onPointerMove);
            window.removeEventListener('pointerup', onPointerUp);
            try {
                resizer.releasePointerCapture(e.pointerId);
            } catch (_) { /* ignore */ }
            // Persist the final height so it survives sends and restarts.
            saveMessageInputHeight(state.messageInputHeight);
        };

        resizer.addEventListener('pointerdown', (e) => {
            e.preventDefault();
            startY = e.clientY;
            wasAtBottom = isNearBottom();
            // Start from the current rendered height so the drag feels anchored.
            startHeight = state.messageInputHeight || input.getBoundingClientRect().height;
            resizer.classList.add('dragging');
            document.body.classList.add('resizing-input');
            try {
                resizer.setPointerCapture(e.pointerId);
            } catch (_) { /* ignore */ }
            window.addEventListener('pointermove', onPointerMove);
            window.addEventListener('pointerup', onPointerUp);
        });

        // Re-clamp the fixed height when the window (and thus available space)
        // shrinks, so an enlarged entry section can't start covering messages.
        window.addEventListener('resize', () => {
            if (!state.messageInputHeight) return;
            const atBottom = isNearBottom();
            this.resizeMessageInput();
            if (atBottom) scrollToBottom();
        });
    }

    /**
     * Get max temperature for current entity
     */
    getMaxTemperatureForCurrentEntity() {
        const entity = state.entities.find(e => e.index_name === state.selectedEntityId);
        // OpenAI supports temperature 0-2, Anthropic only 0-1
        if (entity && entity.llm_provider === 'openai') {
            return 2.0;
        }
        return 1.0;
    }

    /**
     * Update model indicator display
     */
    updateModelIndicator() {
        updateModelIndicator();
    }

    /**
     * Handle entities loaded callback
     */
    onEntitiesLoaded(entities) {
        // Update model selector for the selected entity's provider
        if (state.selectedEntityId && entities.length > 0) {
            const entity = entities.find(e => e.index_name === state.selectedEntityId);
            if (entity) {
                const provider = entity.llm_provider || 'anthropic';
                updateModelSelectorForProvider(provider);

                // Restore saved model for this entity, or use default. A saved
                // UI selection is honored only while valid AND saved against the
                // entity's current .env default_model; a changed default drops
                // the stale value so the new .env default wins.
                const savedModel = getValidSavedEntityModel(entity);
                if (savedModel) {
                    state.settings.model = savedModel;
                } else if (entity.default_model) {
                    state.settings.model = entity.default_model;
                }

                // Update the dropdown to reflect the selected model
                if (this.elements.modelSelect) {
                    this.elements.modelSelect.value = state.settings.model;
                }
            }
        }

        // Update model indicator display
        updateModelIndicator();

        // Entities loaded, load conversations for first entity
        if (entities.length > 0) {
            loadConversations();
        }
    }

    /**
     * Handle entity changed callback
     */
    onEntityChanged(_entityId) {
        // Clear current conversation
        state.currentConversationId = null;
        clearMessages();
        resetMemoryState();

        // Update UI
        if (this.elements.conversationTitle) {
            this.elements.conversationTitle.textContent = 'Select a conversation';
        }
        if (this.elements.conversationMeta) {
            this.elements.conversationMeta.textContent = '';
        }

        // Update model indicator and temperature range for new entity
        updateModelIndicator();
        updateTemperatureRange();

        // Load conversations for new entity
        loadConversations();
    }

    /**
     * Handle multi-entity selection confirmed
     */
    onMultiEntityConfirmed() {
        // Update model indicator to show per-entity models
        updateModelIndicator();

        // Handle pending conversation creation after entity selection
        if (state.pendingMultiEntityAction === 'createConversation') {
            state.pendingMultiEntityAction = null;
            createNewConversation(true);
            return;
        }

        // Handle pending action after entity selection
        if (state.pendingActionAfterEntitySelection === 'sendMessage') {
            const content = state.pendingMessageForEntitySelection;
            state.pendingActionAfterEntitySelection = null;
            state.pendingMessageForEntitySelection = null;
            state.pendingAttachmentsForEntitySelection = null;

            if (content) {
                this.elements.messageInput.value = content;
            }
            // Trigger send with skip flag
            sendMessage(true);
        }
    }

    /**
     * Handle responder selected callback
     */
    onResponderSelected() {
        if (state.responderSelectorMode === 'regenerate') {
            regenerateMessageWithEntity();
        } else {
            sendMessageWithResponder();
        }
    }

    /**
     * Handle conversation loaded callback
     */
    onConversationLoaded(_conversation, _messages) {
        // Update model indicator (may change between single/multi-entity)
        updateModelIndicator();
        // Handle input change to update button states
        this.handleInputChange();
        // Update model indicator (may have switched to/from multi-entity)
        updateModelIndicator();
    }

    /**
     * Handle conversation created callback
     */
    onConversationCreated(_conversation) {
        this.handleInputChange();
    }

    /**
     * Handle conversation update callback
     */
    onConversationUpdate(_conversation) {
        // Refresh conversation list if needed
        renderConversationList();
    }

    /**
     * Render messages from a loaded conversation
     * @param {Array} messages - Array of messages to render
     * @param {string|null} latestAssistantId - ID of latest assistant message
     */
    renderMessages(messages, latestAssistantId) {
        const savedReflections = collectSavedReflections(messages);

        messages.forEach(msg => {
            // Render persisted tool exchanges (stored as JSON content blocks) so
            // tool-call history survives a conversation reload.
            if (msg.role === 'tool_use') {
                try {
                    const contentBlocks = JSON.parse(msg.content);
                    for (const block of contentBlocks) {
                        if (block.type === 'tool_use') {
                            addToolMessage('start', block.name, {
                                tool_id: block.id,
                                input: block.input,
                            });
                        }
                    }
                } catch (e) {
                    console.error('Failed to parse tool_use content:', e);
                }
                return;
            }

            if (msg.role === 'tool_result') {
                try {
                    const contentBlocks = JSON.parse(msg.content);
                    for (const block of contentBlocks) {
                        if (block.type === 'tool_result') {
                            addToolMessage('result', '', {
                                tool_id: block.tool_use_id,
                                content: block.content,
                                is_error: block.is_error || false,
                            });
                        }
                    }
                } catch (e) {
                    console.error('Failed to parse tool_result content:', e);
                }
                return;
            }

            // Self-authored memories saved via memory_save render as a
            // distinct note (styled by .message.reflection) - but only when
            // the memory_save call that wrote them is not itself in the
            // transcript. Otherwise the same text appears twice: once as the
            // tool card's input, and once as a loose message in the
            // conversation flow, sitting above the call that produced it (the
            // reflection row is written while the tool runs, the exchange rows
            // only after the response completes). The tool card is the
            // faithful rendering - it is what the live stream showed.
            if (msg.role === 'reflection') {
                if (savedReflections.has((msg.content || '').trim())) {
                    return;
                }
                addMessage('reflection', msg.content, {
                    messageId: msg.id,
                    timestamp: msg.created_at,
                    showTimestamp: true,
                });
                return;
            }

            const options = {
                messageId: msg.id,
                speakerEntityId: msg.speaker_entity_id,
                // Preserve the original message time instead of defaulting to now.
                timestamp: msg.created_at,
                showTimestamp: true,
            };

            // For multi-entity, add the speaker label. Prefer the backend-supplied
            // label (authoritative); fall back to the in-memory entity list.
            if (msg.speaker_entity_id) {
                if (msg.speaker_label) {
                    options.speakerLabel = msg.speaker_label;
                } else {
                    const entity = state.currentConversationEntities.find(e => e.index_name === msg.speaker_entity_id);
                    if (entity) {
                        options.speakerLabel = entity.label;
                    }
                }
            }

            // Inter-session messages in Claude Code conversations: the
            // entity's own words, but sent from a sibling session — label
            // the bubble so the transcript shows the channel.
            if (msg.sibling_session) {
                options.speakerLabel = `From sibling session "${msg.sibling_session}"`;
            }

            // Letters exchanged with an outside correspondent (an AI entity
            // who lives outside this house): theirs arrive with a role of
            // their own, the entity's are assistant rows addressed to them.
            // Both are labelled with whose letter it is and its channel; a
            // letter from them is drawn on the AI side, never as the human's.
            let displayRole = msg.role;
            if (msg.correspondent) {
                const through = msg.correspondent_channel ? `, through ${msg.correspondent_channel}` : '';
                options.speakerLabel = msg.role === 'correspondent'
                    ? `Letter from ${msg.correspondent}${through}`
                    : `Letter to ${msg.correspondent}${through}`;
                displayRole = 'assistant';
            }

            // Only add actions to the latest assistant message
            if (msg.role === 'assistant' && msg.id === latestAssistantId) {
                options.isLatestAssistant = true;
            }

            addMessage(displayRole, msg.content, options);
        });

        scrollToBottom();
    }

    /**
     * Update the conversation header with conversation info
     * @param {Object} conversation - Conversation object
     */
    updateConversationHeader(conversation) {
        if (this.elements.conversationTitle) {
            this.elements.conversationTitle.textContent = conversation.title || 'Untitled Conversation';
        }

        const isClaudeCode = conversation.source === 'claude_code';

        if (this.elements.conversationMeta) {
            const date = new Date(conversation.created_at).toLocaleDateString();
            let meta = date;

            if (conversation.conversation_type === 'multi_entity' && conversation.entities) {
                const entityLabels = conversation.entities.map(e => e.label).join(' & ');
                meta = `${entityLabels} • ${date}`;
            }

            if (isClaudeCode) {
                meta = `Claude Code session • ${meta}`;
            }

            this.elements.conversationMeta.textContent = meta;
        }

        this.setReadOnlyMode(isClaudeCode);
    }

    /**
     * Toggle the read-only presentation for Claude Code conversations:
     * they are records of external sessions, only continuable from Claude
     * Code itself, so the input area (and the closing-turn action, which
     * sends a message) is replaced with a notice.
     */
    setReadOnlyMode(readOnly) {
        if (this.elements.inputArea) {
            this.elements.inputArea.style.display = readOnly ? 'none' : '';
        }
        if (this.elements.inputResizer) {
            this.elements.inputResizer.style.display = readOnly ? 'none' : '';
        }
        if (this.elements.closingTurnBtn) {
            this.elements.closingTurnBtn.style.display = readOnly ? 'none' : '';
        }
        if (this.elements.readonlyNotice) {
            this.elements.readonlyNotice.style.display = readOnly ? '' : 'none';
        }
    }

    /**
     * Load GitHub repos info for settings
     */
    async loadGitHubReposInfo() {
        if (!this.elements.githubReposContainer) return;

        try {
            const repos = await api.listGitHubRepos();
            if (repos && repos.length > 0) {
                this.elements.githubReposContainer.innerHTML = repos.map(repo => `
                    <div class="github-repo-item">
                        <span class="github-repo-label">${escapeHtml(repo.label)}</span>
                        <span class="github-repo-name">${escapeHtml(repo.owner)}/${escapeHtml(repo.repo)}</span>
                    </div>
                `).join('');
            } else {
                this.elements.githubReposContainer.innerHTML = '<p class="text-muted">No repositories configured</p>';
            }
        } catch (error) {
            console.error('Failed to load GitHub repos:', error);
            this.elements.githubReposContainer.innerHTML = '<p class="text-muted">Failed to load repositories</p>';
        }
    }
}

// Expose functions globally for onclick handlers
window.app = {
    removeAttachment: (type, index) => removeAttachment(type, index),
    toggleConversationDropdown: (id) => toggleConversationDropdown(id),
    showArchiveModalForConversation: (id, title) => showArchiveModalForConversation(id, title),
    showRenameModalForConversation: (id, title) => showRenameModalForConversation(id, title),
    showDeleteModal: (id, title) => showDeleteModal(id, title),
    loadConversation: (id) => loadConversation(id),
    unarchiveConversation: (id) => unarchiveConversation(id),
    selectResponder: (entityId) => selectResponder(entityId),
    showVoiceEditModal: (voiceId) => showVoiceEditModal(voiceId),
    deleteVoice: (voiceId) => deleteVoice(voiceId),
};

// Initialize app when DOM is ready
document.addEventListener('DOMContentLoaded', () => {
    new App();
});
