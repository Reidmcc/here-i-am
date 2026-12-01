/**
 * Unit Tests for Memories Module
 * Tests memory panel, search, and orphan handling
 */

import { describe, it, expect, beforeEach, vi, afterEach } from 'vitest';
import { state } from '../modules/state.js';
import {
    setElements,
    updateMemoriesPanel,
    handleMemoryUpdate,
    loadMemoryStats,
    loadMemoryList,
    loadReflections,
    searchMemories,
    checkForOrphans,
    cleanupOrphans,
    statusProvenance,
    memoryLinksLine,
    roleLabel,
} from '../modules/memories.js';

describe('Memories Module', () => {
    let mockElements;

    beforeEach(() => {
        // Reset state - memories is an array, not object
        state.retrievedMemories = [];
        state.retrievedMemoriesByEntity = {};
        state.expandedMemoryIds = new Set();
        state.selectedEntityId = 'entity-1';
        state._orphanData = null;

        // Create mock elements matching actual module usage
        mockElements = {
            memoriesContent: document.createElement('div'),
            memoryCount: document.createElement('span'),
        };

        // Create mock DOM elements for getElementById calls
        const memoryStats = document.createElement('div');
        memoryStats.id = 'memory-stats';
        document.body.appendChild(memoryStats);

        const memoryList = document.createElement('div');
        memoryList.id = 'memory-list';
        document.body.appendChild(memoryList);

        const memorySearchInput = document.createElement('input');
        memorySearchInput.id = 'memory-search-input';
        document.body.appendChild(memorySearchInput);

        const reflectionsList = document.createElement('div');
        reflectionsList.id = 'memory-reflections-list';
        document.body.appendChild(reflectionsList);

        const orphanStatus = document.createElement('div');
        orphanStatus.id = 'orphan-status';
        document.body.appendChild(orphanStatus);

        const orphanDetails = document.createElement('div');
        orphanDetails.id = 'orphan-details';
        document.body.appendChild(orphanDetails);

        const cleanupBtn = document.createElement('button');
        cleanupBtn.id = 'cleanup-orphans-btn';
        document.body.appendChild(cleanupBtn);

        const checkBtn = document.createElement('button');
        checkBtn.id = 'check-orphans-btn';
        document.body.appendChild(checkBtn);

        setElements(mockElements);

        vi.clearAllMocks();
    });

    afterEach(() => {
        vi.restoreAllMocks();
        // Clean up DOM elements
        document.body.innerHTML = '';
    });

    describe('updateMemoriesPanel', () => {
        it('should show empty state when no memories', () => {
            state.retrievedMemories = [];
            state.retrievedMemoriesByEntity = {};

            updateMemoriesPanel();

            expect(mockElements.memoriesContent.innerHTML).toContain('No memories retrieved');
        });

        it('should render memory items for single entity', () => {
            state.retrievedMemories = [
                {
                    id: 'mem-1',
                    content: 'Test memory content',
                    role: 'assistant',
                    times_retrieved: 5,
                    score: 0.85,
                },
            ];

            updateMemoriesPanel();

            expect(mockElements.memoriesContent.innerHTML).toContain('Test memory content');
        });

        it('should update memory count', () => {
            state.retrievedMemories = [
                { id: 'mem-1', content: 'Memory 1', role: 'human', score: 0.9 },
                { id: 'mem-2', content: 'Memory 2', role: 'assistant', score: 0.8 },
            ];

            updateMemoriesPanel();

            expect(mockElements.memoryCount.textContent).toBe('2');
        });

        it('should handle expanded memories', () => {
            state.retrievedMemories = [
                { id: 'mem-1', content: 'A'.repeat(500), role: 'human', score: 0.9 },
            ];
            state.expandedMemoryIds.add('mem-1');

            updateMemoriesPanel();

            const memoryItem = mockElements.memoriesContent.querySelector('.memory-item');
            expect(memoryItem.classList.contains('expanded')).toBe(true);
        });

        it('should display multi-entity memories grouped by entity', () => {
            state.retrievedMemoriesByEntity = {
                'entity-1': {
                    label: 'Claude',
                    memories: [
                        { id: 'mem-1', content: 'Claude memory', role: 'assistant', score: 0.9 },
                    ],
                },
                'entity-2': {
                    label: 'GPT',
                    memories: [
                        { id: 'mem-2', content: 'GPT memory', role: 'assistant', score: 0.8 },
                    ],
                },
            };

            updateMemoriesPanel();

            expect(mockElements.memoriesContent.innerHTML).toContain('Claude');
            expect(mockElements.memoriesContent.innerHTML).toContain('GPT');
        });
    });

    describe('handleMemoryUpdate', () => {
        it('should add new memories to state (single entity)', () => {
            const data = {
                new_memories: [
                    { id: 'mem-1', content: 'Memory 1', role: 'human', score: 0.9 },
                ],
            };

            handleMemoryUpdate(data);

            expect(state.retrievedMemories).toHaveLength(1);
            expect(state.retrievedMemories[0].id).toBe('mem-1');
        });

        it('should not duplicate existing memories', () => {
            state.retrievedMemories = [
                { id: 'mem-1', content: 'Original', role: 'human', score: 0.9 },
            ];

            handleMemoryUpdate({
                new_memories: [{ id: 'mem-1', content: 'Updated', role: 'human', score: 0.9 }],
            });

            expect(state.retrievedMemories).toHaveLength(1);
        });

        it('should handle trimmed memories', () => {
            state.retrievedMemories = [
                { id: 'mem-1', content: 'Memory 1', role: 'human', score: 0.9 },
                { id: 'mem-2', content: 'Memory 2', role: 'assistant', score: 0.8 },
            ];

            handleMemoryUpdate({
                trimmed_memory_ids: ['mem-1'],
            });

            expect(state.retrievedMemories).toHaveLength(1);
            expect(state.retrievedMemories[0].id).toBe('mem-2');
        });

        it('should handle multi-entity memory updates', () => {
            const data = {
                entity_id: 'entity-1',
                entity_label: 'Claude',
                new_memories: [
                    { id: 'mem-1', content: 'Memory', role: 'assistant', score: 0.9 },
                ],
            };

            handleMemoryUpdate(data);

            expect(state.retrievedMemoriesByEntity['entity-1']).toBeDefined();
            expect(state.retrievedMemoriesByEntity['entity-1'].memories).toHaveLength(1);
        });
    });

    describe('loadMemoryStats', () => {
        it('should call API to get stats', async () => {
            window.api.getMemoryStats = vi.fn(() => Promise.resolve({
                total_count: 100,
                human_count: 50,
                assistant_count: 50,
                avg_times_retrieved: 3,
            }));

            await loadMemoryStats();

            expect(window.api.getMemoryStats).toHaveBeenCalledWith('entity-1');
        });

        it('should display stats in UI', async () => {
            window.api.getMemoryStats = vi.fn(() => Promise.resolve({
                total_count: 100,
                human_count: 50,
                assistant_count: 50,
                avg_times_retrieved: 3,
            }));

            await loadMemoryStats();

            const statsEl = document.getElementById('memory-stats');
            expect(statsEl.innerHTML).toContain('100');
        });
    });

    describe('loadReflections', () => {
        it('should request reflection memories for the selected entity', async () => {
            window.api.listMemories = vi.fn(() => Promise.resolve([]));

            await loadReflections();

            expect(window.api.listMemories).toHaveBeenCalledWith({
                limit: 50,
                role: 'reflection',
                sortBy: 'created_at',
                entityId: 'entity-1',
            });
        });

        it('should show empty state when there are no reflections', async () => {
            window.api.listMemories = vi.fn(() => Promise.resolve([]));

            await loadReflections();

            const listEl = document.getElementById('memory-reflections-list');
            expect(listEl.innerHTML).toContain('No reflections saved yet');
        });

        it('should render reflection items', async () => {
            window.api.listMemories = vi.fn(() => Promise.resolve([
                {
                    id: 'ref-1',
                    content_preview: 'A saved reflection about memory',
                    role: 'reflection',
                    created_at: '2026-01-15T10:00:00Z',
                    times_retrieved: 3,
                    significance: 1.42,
                    memory_status: null,
                },
            ]));

            await loadReflections();

            const listEl = document.getElementById('memory-reflections-list');
            expect(listEl.innerHTML).toContain('A saved reflection about memory');
            expect(listEl.innerHTML).toContain('reflection');
        });

        it('should show a status badge on pinned reflections', async () => {
            window.api.listMemories = vi.fn(() => Promise.resolve([
                {
                    id: 'ref-1',
                    content_preview: 'Pinned reflection',
                    role: 'reflection',
                    created_at: '2026-01-15T10:00:00Z',
                    times_retrieved: 0,
                    significance: 1.0,
                    memory_status: 'pinned',
                },
            ]));

            await loadReflections();

            const listEl = document.getElementById('memory-reflections-list');
            expect(listEl.querySelector('.memory-status-badge.pinned')).not.toBeNull();
        });

        it('should show an error message when the API fails', async () => {
            window.api.listMemories = vi.fn(() => Promise.reject(new Error('boom')));

            await loadReflections();

            const listEl = document.getElementById('memory-reflections-list');
            expect(listEl.innerHTML).toContain('Failed to load reflections');
        });
    });

    describe('memory full text expansion', () => {
        const longContent = 'X'.repeat(500);
        const makeMemory = (id, extra = {}) => ({
            id,
            role: 'assistant',
            content: longContent,
            content_preview: longContent.substring(0, 200),
            times_retrieved: 1,
            significance: 1.0,
            memory_status: null,
            ...extra,
        });

        it('should mark truncated memories as expandable with a hint', async () => {
            window.api.listMemories = vi.fn(() => Promise.resolve([makeMemory('mem-long-1')]));

            await loadMemoryList();

            const item = document.querySelector('#memory-list .memory-list-item');
            expect(item.classList.contains('expandable')).toBe(true);
            expect(item.innerHTML).toContain('click for full text');
        });

        it('should not mark short memories as expandable', async () => {
            window.api.listMemories = vi.fn(() => Promise.resolve([
                makeMemory('mem-short-1', { content: 'Short', content_preview: 'Short' }),
            ]));

            await loadMemoryList();

            const item = document.querySelector('#memory-list .memory-list-item');
            expect(item.classList.contains('expandable')).toBe(false);
            expect(item.innerHTML).not.toContain('click for full text');
        });

        it('should show the full text on click without refetching when it came with the list', async () => {
            window.api.listMemories = vi.fn(() => Promise.resolve([makeMemory('mem-long-2')]));
            window.api.getMemory = vi.fn();

            await loadMemoryList();

            const item = document.querySelector('#memory-list .memory-list-item');
            item.click();
            await Promise.resolve();

            expect(item.classList.contains('expanded')).toBe(true);
            expect(item.querySelector('.memory-list-item-content').textContent).toBe(longContent);
            expect(window.api.getMemory).not.toHaveBeenCalled();
        });

        it('should collapse back to the preview on second click', async () => {
            window.api.listMemories = vi.fn(() => Promise.resolve([makeMemory('mem-long-3')]));

            await loadMemoryList();

            const item = document.querySelector('#memory-list .memory-list-item');
            item.click();
            await Promise.resolve();
            item.click();
            await Promise.resolve();

            expect(item.classList.contains('expanded')).toBe(false);
            expect(item.querySelector('.memory-list-item-content').textContent)
                .toBe(longContent.substring(0, 200));
        });

        it('should fetch the full text from the API when the list only had a preview', async () => {
            window.api.searchMemories = vi.fn(() => Promise.resolve([
                makeMemory('mem-preview-only', { content: undefined, score: 0.9 }),
            ]));
            window.api.getMemory = vi.fn(() => Promise.resolve(makeMemory('mem-preview-only')));

            const searchInput = document.getElementById('memory-search-input');
            searchInput.value = 'test';
            await searchMemories();

            const item = document.querySelector('#memory-list .memory-list-item');
            item.click();
            await vi.waitFor(() => {
                expect(item.classList.contains('expanded')).toBe(true);
            });

            expect(window.api.getMemory).toHaveBeenCalledWith('mem-preview-only');
            expect(item.querySelector('.memory-list-item-content').textContent).toBe(longContent);
        });
    });

    describe('searchMemories', () => {
        it('should not search with empty query', async () => {
            const searchInput = document.getElementById('memory-search-input');
            searchInput.value = '';

            await searchMemories();

            expect(window.api.searchMemories).not.toHaveBeenCalled();
        });

        it('should restore the default list when query is empty', async () => {
            const searchInput = document.getElementById('memory-search-input');
            searchInput.value = '';
            window.api.listMemories = vi.fn(() => Promise.resolve([]));

            await searchMemories();

            expect(window.api.listMemories).toHaveBeenCalled();
        });

        it('should not search in multi-entity mode', async () => {
            state.selectedEntityId = 'multi-entity';
            const searchInput = document.getElementById('memory-search-input');
            searchInput.value = 'test query';
            window.api.searchMemories = vi.fn(() => Promise.resolve([]));

            await searchMemories();

            expect(window.api.searchMemories).not.toHaveBeenCalled();
        });

        it('should call API with correct parameters', async () => {
            const searchInput = document.getElementById('memory-search-input');
            searchInput.value = 'test query';
            window.api.searchMemories = vi.fn(() => Promise.resolve([]));

            await searchMemories();

            expect(window.api.searchMemories).toHaveBeenCalledWith('test query', 10, true, 'entity-1');
        });

        it('should display search results', async () => {
            const searchInput = document.getElementById('memory-search-input');
            searchInput.value = 'test';
            window.api.searchMemories = vi.fn(() => Promise.resolve([
                { id: 'mem-1', content: 'Test result', role: 'human', score: 0.95, times_retrieved: 2 },
            ]));

            await searchMemories();

            const listEl = document.getElementById('memory-list');
            expect(listEl.innerHTML).toContain('Test result');
        });

        it('should show no results message', async () => {
            const searchInput = document.getElementById('memory-search-input');
            searchInput.value = 'test';
            window.api.searchMemories = vi.fn(() => Promise.resolve([]));

            await searchMemories();

            const listEl = document.getElementById('memory-list');
            expect(listEl.innerHTML).toContain('No matching memories');
        });
    });

    describe('checkForOrphans', () => {
        it('should call API to check orphans', async () => {
            window.api.listOrphanedRecords = vi.fn(() => Promise.resolve({
                orphans_found: 0,
                orphans: [],
            }));

            await checkForOrphans();

            expect(window.api.listOrphanedRecords).toHaveBeenCalledWith('entity-1');
        });

        it('should update orphan status when none found', async () => {
            window.api.listOrphanedRecords = vi.fn(() => Promise.resolve({
                orphans_found: 0,
                orphans: [],
            }));

            await checkForOrphans();

            const statusEl = document.getElementById('orphan-status');
            expect(statusEl.innerHTML).toContain('No orphaned records');
        });

        it('should enable cleanup button when orphans found', async () => {
            const cleanupBtn = document.getElementById('cleanup-orphans-btn');
            cleanupBtn.disabled = true;

            window.api.listOrphanedRecords = vi.fn(() => Promise.resolve({
                orphans_found: 3,
                orphans: [{ id: 'o1' }, { id: 'o2' }, { id: 'o3' }],
            }));

            await checkForOrphans();

            expect(cleanupBtn.disabled).toBe(false);
        });
    });

    describe('cleanupOrphans', () => {
        it('should not cleanup if no orphan data', async () => {
            state._orphanData = null;
            // Create the mock before testing that it wasn't called
            window.api.cleanupOrphanedRecords = vi.fn();

            await cleanupOrphans();

            expect(window.api.cleanupOrphanedRecords).not.toHaveBeenCalled();
        });

        it('should call API to cleanup orphans', async () => {
            state._orphanData = {
                orphans_found: 2,
                orphans: [{ id: 'o1' }, { id: 'o2' }],
            };
            window.api.cleanupOrphanedRecords = vi.fn(() => Promise.resolve({
                orphans_deleted: 2,
                errors: [],
            }));
            vi.spyOn(window, 'confirm').mockReturnValue(true);

            await cleanupOrphans();

            expect(window.api.cleanupOrphanedRecords).toHaveBeenCalledWith('entity-1', false);
        });
    });
});

describe('statusProvenance', () => {
    it('attributes a status to the entity with its time', () => {
        const text = statusProvenance({
            memory_status: 'released',
            status_set_by: 'entity',
            status_set_at: '2026-09-01T14:02:00',
        });
        expect(text).toMatch(/^released by the entity on /);
        expect(text).toContain(new Date('2026-09-01T14:02:00').toLocaleString());
    });

    it('names the researcher as you', () => {
        const text = statusProvenance({
            memory_status: 'pinned',
            status_set_by: 'researcher',
            status_set_at: '2026-09-02T09:30:00',
        });
        expect(text).toMatch(/^pinned by you \(researcher\) on /);
    });

    it('marks statuses that predate provenance', () => {
        expect(statusProvenance({ memory_status: 'released', status_set_by: null, status_set_at: null }))
            .toBe('released before provenance was recorded');
    });

    it('omits the time when only the setter is known', () => {
        expect(statusProvenance({ memory_status: 'pinned', status_set_by: 'entity', status_set_at: null }))
            .toBe('pinned by the entity');
    });
});

describe('memoryLinksLine', () => {
    it('renders nothing for a memory without links', () => {
        expect(memoryLinksLine({ links: null })).toBe('');
        expect(memoryLinksLine({ links: { revises: [], cites: [], revised_by: [], cited_by: [] } })).toBe('');
    });

    it('lists both directions by short id, with states that left view', () => {
        const html = memoryLinksLine({
            links: {
                revises: [{ id: '9f8e7d6c11112222', state: null }],
                cites: [{ id: '3f2a9c1d33334444', state: 'released' }],
                revised_by: [{ id: 'a1b2c3d455556666', state: null }],
                cited_by: [{ id: 'e5f6a7b877778888', state: 'withdrawn' }],
            },
        });
        expect(html).toContain('class="memory-list-item-links"');
        expect(html).toContain(
            'revises 9f8e7d6c · sources: 3f2a9c1d (released) · '
            + 'later revised by a1b2c3d4 · cited by e5f6a7b8 (withdrawn)'
        );
    });

    it('escapes what it prints', () => {
        const html = memoryLinksLine({ links: { cites: [{ id: '<img src=x>', state: '"><b>' }] } });
        expect(html).not.toContain('<img');
        expect(html).not.toContain('<b>');
    });
});

describe('roleLabel', () => {
    it('shows a plain role as it is', () => {
        expect(roleLabel({ role: 'human' })).toBe('human');
    });

    it('says whose letter a correspondent row is, either way', () => {
        expect(roleLabel({ role: 'correspondent', correspondent: 'Yumi', correspondent_channel: 'Kindroid' }))
            .toBe('letter from Yumi (Kindroid)');
        expect(roleLabel({ role: 'assistant', correspondent: 'Yumi' }))
            .toBe('letter to Yumi');
    });

    it('escapes a name that came from outside the house', () => {
        expect(roleLabel({ role: 'correspondent', correspondent: '<b>Yumi</b>' }))
            .not.toContain('<b>');
    });
});
