/* Undo for Review actions.
 *
 * On pages that offer Undo ([data-undo-last] or [data-undo-scope]) every
 * successful POST to /api/labels/answer, /api/trash/move or the owner's quiz
 * "No" (/api/review/quiz/not-species) is recorded, so
 * "Undo last action" always means the newest action, whichever control made
 * it. Callers may name the action first with wmUndo.label(message).
 *
 * Most Review actions reload the page, so the list lives in sessionStorage:
 * at most five entries, each undoable for 30 minutes. The newest entry is
 * announced once as a toast with an Undo button, after the reload or right
 * away when the page stays. The server refuses an undo when an object was
 * answered again since.
 */
(function () {
    'use strict';

    var STACK_KEY = 'wmbUndoStack';
    var FLASH_KEY = 'wmbUndoFlash';
    var MAX_ENTRIES = 5;
    var MAX_AGE_MS = 30 * 60 * 1000;
    var TOAST_MS = 10000;
    var STAY_MS = 700;
    var busy = false;
    var unloading = false;
    var expiryTimer = null;
    var pendingLabel = null;
    var undoneHandler = null;

    function readStack() {
        try {
            var raw = JSON.parse(window.sessionStorage.getItem(STACK_KEY) || '[]');
            if (!Array.isArray(raw)) return [];
            var now = Date.now();
            return raw.filter(function (entry) {
                return entry && typeof entry.at === 'number' && now - entry.at < MAX_AGE_MS
                    && (entry.kind === 'answer' || entry.kind === 'not_species'
                        ? typeof entry.ref === 'string'
                            && (entry.refs === undefined || (Array.isArray(entry.refs)
                                && entry.refs.every(function (ref) { return typeof ref === 'string'; })))
                        : entry.kind === 'trash' && Array.isArray(entry.ids) && entry.ids.length);
            });
        } catch (error) {
            return [];
        }
    }

    function writeStack(stack) {
        try {
            window.sessionStorage.setItem(STACK_KEY, JSON.stringify(stack.slice(-MAX_ENTRIES)));
        } catch (error) {
            /* Private mode or full storage: Undo stays unavailable, Review still works. */
        }
    }

    function removeEntry(id) {
        writeStack(readStack().filter(function (entry) { return entry.id !== id; }));
    }

    // A joined entry that fails halfway keeps only the answers still in place.
    function dropRef(id, ref) {
        writeStack(readStack().map(function (entry) {
            if (entry.id !== id || !Array.isArray(entry.refs)) return entry;
            var refs = entry.refs.filter(function (other) { return other !== ref; });
            return Object.assign({}, entry, { refs: refs, ref: refs[0] || entry.ref });
        }));
    }

    function objects(count) {
        return count === 1 ? '1 object' : count + ' objects';
    }

    function describeAnswer(body) {
        var count = Array.isArray(body.detection_ids) ? body.detection_ids.length : 1;
        if (body.retract) return 'Answer withdrawn for ' + objects(count);
        if (body.image_bird_presence === 'absent') return 'Photo marked No birds in full image';
        if (body.object_bird_presence === 'absent') return objects(count) + ' marked No bird';
        if (body.species_identity === 'unknown') return objects(count) + ' marked Bird · species unknown';
        if (typeof body.species_key === 'string' && body.species_key) {
            return objects(count) + ' set to ' + body.species_key.replace(/_/g, ' ');
        }
        if (body.bbox_correction) return 'Box corrected';
        if (body.bbox_quality) return 'Box marked ' + body.bbox_quality;
        return 'Answer saved';
    }

    function push(entry, defer, join) {
        var stack = readStack();
        var refs;
        var top = stack[stack.length - 1];
        // A follow-up answer joins the not yet announced answer it extends
        // (the quiz photo and the rest of its visit): one toast, one Undo.
        if (join && entry.kind === 'answer' && top && top.kind === 'answer' && !top.announced) {
            stack.pop();
            refs = [entry.ref].concat(top.refs || [top.ref]);
        }
        stack.push({
            id: Date.now().toString(36) + Math.random().toString(36).slice(2, 8),
            kind: entry.kind,
            ref: entry.ref,
            refs: refs,
            ids: entry.ids,
            message: String(entry.message || 'Last action'),
            at: Date.now(),
            announced: false
        });
        writeStack(stack);
        syncButtons();
        // Actions that reload announce after the reload; others right away,
        // unless the caller announces later (e.g. after closing a dialog).
        if (!defer) setTimeout(function () { if (!unloading) announce(); }, STAY_MS);
    }

    function record(kind, body, data, label) {
        var message = label && label.message;
        var defer = !!(label && label.defer);
        var join = !!(label && label.join);
        if (kind === 'not_species') {
            // Only the owner's quiz "No" comes back with a reference.
            if (!data || typeof data.rejection_ref !== 'string') return;
            push({ kind: 'not_species', ref: data.rejection_ref, message: message || '1 photo: not this species' }, defer);
            return;
        }
        if (kind === 'answer') {
            if (!data || typeof data.answer_ref !== 'string') return;
            push({ kind: 'answer', ref: data.answer_ref, message: message || describeAnswer(body || {}) }, defer, join);
            return;
        }
        var ids = body && Array.isArray(body.detection_ids) ? body.detection_ids : [];
        // Whole-photo moves cannot be restored by object IDs; leave them out.
        if (!ids.length || (body.image_filenames && body.image_filenames.length)) return;
        push({ kind: 'trash', ids: ids.slice(), message: message || objects(ids.length) + ' moved to Trash' }, defer);
    }

    function captureActive() {
        return !!document.querySelector('[data-undo-last], [data-undo-scope]');
    }

    var originalFetch = window.fetch;
    if (typeof originalFetch === 'function') {
        window.fetch = function (input, init) {
            var url = typeof input === 'string' ? input : (input && input.url) || '';
            var method = String((init && init.method) || (input && input.method) || 'GET').toUpperCase();
            var path = '';
            try { path = new URL(url, window.location.href).pathname; } catch (error) { path = url; }
            var kind = method !== 'POST' ? null
                : path === '/api/labels/answer' ? 'answer'
                : path === '/api/trash/move' ? 'trash'
                : path === '/api/review/quiz/not-species' ? 'not_species' : null;
            if (!kind || !captureActive()) return originalFetch.apply(this, arguments);
            var label = pendingLabel;
            pendingLabel = null;
            var body = null;
            try { body = JSON.parse(init && typeof init.body === 'string' ? init.body : 'null'); } catch (error) { body = null; }
            return originalFetch.apply(this, arguments).then(function (response) {
                if (!response.ok) return response;
                // Record before the caller sees the response: it may reload at once.
                return response.clone().json().then(function (data) {
                    if (!data || data.status !== 'error') record(kind, body, data, label);
                    return response;
                }, function () { return response; });
            });
        };
    }

    function csrfHeaders() {
        var headers = { 'Content-Type': 'application/json' };
        var input = document.querySelector('input[name="_csrf_token"]');
        if (input && input.value) headers['X-CSRF-Token'] = input.value;
        return headers;
    }

    function request(entry) {
        // Joined answers are undone newest first; each undo is its own request.
        if (entry.kind === 'answer' && Array.isArray(entry.refs) && entry.refs.length > 1) {
            return entry.refs.reduce(function (previous, ref) {
                return previous.then(function () {
                    return requestOne({ kind: 'answer', ref: ref }).then(function () {
                        dropRef(entry.id, ref);
                    });
                });
            }, Promise.resolve());
        }
        return requestOne(entry);
    }

    function requestOne(entry) {
        var url = entry.kind === 'trash' ? '/api/trash/restore'
            : entry.kind === 'not_species' ? '/api/review/quiz/not-species/undo' : '/api/labels/undo';
        var body = entry.kind === 'trash' ? { detection_ids: entry.ids }
            : entry.kind === 'not_species' ? { rejection_ref: entry.ref } : { answer_ref: entry.ref };
        return originalFetch(url, {
            method: 'POST',
            credentials: 'same-origin',
            headers: csrfHeaders(),
            body: JSON.stringify(body)
        }).then(function (res) {
            return res.json().catch(function () { return {}; }).then(function (data) {
                if (!res.ok || data.status === 'error') {
                    var err = new Error(data.message || ('HTTP ' + res.status));
                    err.status = res.status;
                    throw err;
                }
                return data;
            });
        });
    }

    function undo(entry) {
        if (busy || !entry) return;
        busy = true;
        syncButtons();
        request(entry).then(function () {
            removeEntry(entry.id);
            busy = false;
            // A handler that returns false leaves the refresh to a reload.
            if (typeof undoneHandler === 'function' && undoneHandler(entry) !== false) {
                syncButtons();
                if (window.wmToast) window.wmToast('Undone: ' + entry.message, 'success', 4000);
                return;
            }
            try {
                window.sessionStorage.setItem(FLASH_KEY, 'Undone: ' + entry.message);
            } catch (error) { /* reload still shows the restored state */ }
            window.location.reload();
        }).catch(function (error) {
            busy = false;
            // A refused undo stays refused; keep the list honest.
            if (error.status === 409) removeEntry(entry.id);
            syncButtons();
            if (window.wmToast) {
                window.wmToast(error.message || 'Unable to undo', 'error', 8000);
            }
        });
    }

    function undoLast() {
        var stack = readStack();
        undo(stack[stack.length - 1]);
    }

    function syncButtons() {
        var stack = readStack();
        var top = stack[stack.length - 1];
        document.querySelectorAll('[data-undo-last]').forEach(function (button) {
            button.hidden = !top;
            button.disabled = busy;
            button.title = top ? 'Undo: ' + top.message : '';
        });
        clearTimeout(expiryTimer);
        if (top) {
            expiryTimer = setTimeout(syncButtons, Math.max(1000, top.at + MAX_AGE_MS - Date.now()));
        }
    }

    function announce() {
        var flash = null;
        try {
            flash = window.sessionStorage.getItem(FLASH_KEY);
            window.sessionStorage.removeItem(FLASH_KEY);
        } catch (error) { /* ignore */ }
        if (flash && window.wmToast) {
            window.wmToast(flash, 'success', 4000);
            return;
        }
        var stack = readStack();
        var top = stack[stack.length - 1];
        if (!top || top.announced) return;
        top.announced = true;
        writeStack(stack);
        if (window.wmToast) {
            window.wmToast(top.message, 'success', TOAST_MS, {
                actionLabel: 'Undo',
                onAction: function () { undo(top); }
            });
        }
    }

    window.wmUndo = {
        /* Names the next recorded action, e.g. "3 objects confirmed as Blaumeise".
         * options.defer: do not announce yet; the caller calls announce().
         * options.join: merge with the newest answer if it was not announced yet. */
        label: function (message, options) {
            pendingLabel = message ? {
                message: String(message),
                defer: !!(options && options.defer),
                join: !!(options && options.join)
            } : null;
        },
        announce: function () { announce(); },
        /* Pages that stay after an undo (no reload) refresh themselves here. */
        /* handler(entry) refreshes the page part itself; return false to reload instead. */
        onUndone: function (handler) { undoneHandler = handler; },
        undoLast: undoLast
    };

    window.addEventListener('pagehide', function () { unloading = true; });
    window.addEventListener('beforeunload', function () { unloading = true; });

    document.addEventListener('click', function (event) {
        var button = event.target.closest('[data-undo-last]');
        if (!button) return;
        event.preventDefault();
        undoLast();
    });

    function init() {
        writeStack(readStack());
        syncButtons();
        announce();
    }

    if (document.readyState === 'loading') {
        document.addEventListener('DOMContentLoaded', init);
    } else {
        init();
    }
})();
