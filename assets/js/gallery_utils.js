/**
 * Shared Gallery Navigation Logic for WatchMyBirds
 * Handles modal navigation, keyboard shortcuts, deletion, relabeling, and favorites.
 */

/* =========================================
   Auth Redirect Detection (Session Expiry)
   =========================================
   When a session expires, fetch() follows the 302 to /login transparently
   and returns the login HTML with status 200. We detect this by checking
   resp.redirected + URL containing '/login', or content-type is text/html.
*/
function isAuthRedirect(resp) {
    if (resp.redirected && resp.url && resp.url.includes('/login')) return true;
    const ct = resp.headers.get('content-type');
    if (resp.ok && ct && ct.includes('text/html')) return true;
    return false;
}

// Return a same-origin relative path or '' — rejects cross-origin, non-http(s)
// protocols, and any pathname outside the safe charset. CodeQL barrier for DOM
// XSS / open redirect. Shared so tile_actions.js (loaded after) can reuse it.
function safeSameOriginPath(rawUrl) {
    try {
        const parsed = new URL(rawUrl, window.location.origin);
        if (parsed.origin !== window.location.origin) return '';
        if (parsed.protocol !== 'http:' && parsed.protocol !== 'https:') return '';
        const pathname = parsed.pathname || '';
        if (pathname[0] !== '/') return '';
        if (!/^[A-Za-z0-9_\-./]+$/.test(pathname)) return '';
        return pathname + parsed.search + parsed.hash;
    } catch (e) {
        return '';
    }
}

function getViewerScope(el) {
    if (!el || !el.closest) return null;
    return el.closest('.wm-viewer-scope')
        || el.closest('.modal')
        || el.closest('.wm-box-walkthrough');
}

function getViewerHost(el) {
    if (!el || !el.closest) return null;
    return el.closest('.wm-toolbox-host');
}

function resolveViewerHost(scope, el) {
    const directHost = getViewerHost(el);
    if (directHost) return directHost;
    if (!scope || !scope.querySelectorAll) return null;

    const viewerHosts = Array.from(scope.querySelectorAll('.wm-toolbox-host')).filter(function (host) {
        return host.querySelector('.wm-image-viewer');
    });
    if (viewerHosts.length === 1) return viewerHosts[0];

    return viewerHosts.find(function (host) {
        const viewer = host.querySelector('.wm-image-viewer');
        return viewer && viewer.offsetParent !== null;
    }) || viewerHosts[0] || null;
}

function resolveViewerToolButton(host, scope, selector) {
    const hostBtn = host && host.querySelector ? host.querySelector(selector) : null;
    if (hostBtn) return hostBtn;
    if (!scope || !scope.querySelector) return null;
    return scope.querySelector('.wm-bird-editor ' + selector)
        || scope.querySelector('.modal-action-bar ' + selector);
}

function isReviewViewerScope(scope) {
    return Boolean(scope && scope.classList && scope.classList.contains('wm-viewer-scope'));
}

/**
 * Read viewer preference keys from scope element's data attributes.
 * Review scopes set data-bbox-pref-key / data-zoom-pref-key explicitly;
 * gallery modals fall back to the default modal keys.
 */
function getViewerPrefKeys(scope) {
    var isReview = isReviewViewerScope(scope);
    return {
        bbox: (scope && scope.dataset && scope.dataset.bboxPrefKey) || (isReview ? 'wmb_review_bbox_pref' : 'wmb_modal_bbox_pref'),
        bboxDefault: isReview ? 'on' : 'off',
        zoom: (scope && scope.dataset && scope.dataset.zoomPrefKey) || (isReview ? 'wmb_review_zoom_pref' : 'wmb_modal_zoom_pref'),
    };
}

function redirectToLogin() {
    if (window.wmToast) window.wmToast('Session expired. Please log in.', 'error');
    window.location.href = '/login?next=' + encodeURIComponent(
        window.location.pathname + window.location.search + window.location.hash
    );
}

/* =========================================
   Favorite Toggle (Modal Action Bar & Badges)
   ========================================= */

// Intercept all mouse events on the favorite badge early in the capture phase.
// This guarantees that Bootstrap modals or parent <a> tags are never triggered.
['mousedown', 'mouseup', 'click'].forEach(eventType => {
    document.addEventListener(eventType, function (event) {
        const favBtn = event.target.closest('.wm-tile__fav-badge');
        if (favBtn) {
            // Completely swallow the event before it bubbles or captures further down
            event.preventDefault();
            event.stopPropagation();

            if (eventType === 'click') {
                const tile = favBtn.closest('[data-detection-id]');
                if (tile) {
                    const detId = tile.getAttribute('data-detection-id');
                    if (detId) {
                        toggleFavorite(null, detId, favBtn);
                    }
                }
            }
        }
    }, true); // `true` ensures it runs in the capture phase, before any targets
});

function setToolboxFavoriteState(btn, isFav) {
    if (!btn || !btn.classList) return;
    btn.classList.toggle('wm-toolbox__fav--active', isFav);
    const icon = btn.querySelector('[data-favorite-icon]');
    const label = btn.querySelector('[data-favorite-label]');
    if (icon) icon.textContent = isFav ? '⭐' : '☆';
    else if (!label) btn.textContent = isFav ? '⭐' : '☆';
    if (label) label.textContent = isFav ? 'Unfavorite' : 'Favorite';
    btn.setAttribute('aria-pressed', isFav ? 'true' : 'false');
    btn.setAttribute('aria-label', isFav ? 'Remove from favorites' : 'Add to favorites');
    btn.setAttribute('title', isFav ? 'Unfavorite' : 'Favorite');
}

function setLegacyTileBadgeState(btn, isFav) {
    if (!btn || !btn.classList || !btn.classList.contains('wm-tile__fav-badge')) return;
    btn.classList.toggle('wm-tile__fav-badge--active', isFav);
    btn.textContent = isFav ? '⭐' : '☆';
}

function setModalFavoriteState(btn, isFav) {
    if (!btn || !btn.classList || !btn.classList.contains('fav-btn')) return;
    btn.classList.toggle('fav-btn--active', isFav);
    btn.textContent = isFav ? '⭐' : '☆';
}

async function toggleFavorite(event, detectionId, btn) {
    if (event) {
        event.preventDefault();
        event.stopPropagation();
    }

    try {
        const resp = await fetch('/api/detections/favorite', {
            method: 'POST',
            headers: { 'Content-Type': 'application/json' },
            body: JSON.stringify({ detection_id: Number(detectionId) })
        });
        if (isAuthRedirect(resp)) {
            redirectToLogin();
            return;
        }
        if (resp.ok) {

            const data = await resp.json();
            const isFav = Boolean(data.is_favorite);
            document.dispatchEvent(new CustomEvent('wmb:favorite-updated', {
                detail: { detectionId: Number(detectionId), isFavorite: isFav }
            }));

            // Update the button in the modal or the hovered badge
            if (btn && btn.classList) {
                setToolboxFavoriteState(btn, isFav);
                setLegacyTileBadgeState(btn, isFav);
                setModalFavoriteState(btn, isFav);
            }

            try {
                // Keep every rendered instance of the same detection in sync.
                document.querySelectorAll(`.wm-toolbox__fav[data-detection-id="${detectionId}"]`).forEach(function (toolboxBtn) {
                    if (toolboxBtn !== btn) setToolboxFavoriteState(toolboxBtn, isFav);
                });

                document.querySelectorAll(`.wm-tile[data-detection-id="${detectionId}"] .wm-tile__fav-badge`).forEach(function (tileBadge) {
                    if (tileBadge !== btn) setLegacyTileBadgeState(tileBadge, isFav);
                });

                document.querySelectorAll(`.gallery-modal[data-detection-id="${detectionId}"] .fav-btn`).forEach(function (modalBtn) {
                    if (modalBtn !== btn) setModalFavoriteState(modalBtn, isFav);
                });
            } catch (domErr) {
                console.warn('DOM update error ignored:', domErr);
            }

            // Toast feedback
            if (window.wmToast) {
                window.wmToast(isFav ? '⭐ Favorite added' : '☆ Favorite removed', isFav ? 'success' : 'info', 2000);
            }
        } else {
            const errText = await resp.text().catch(function () { return ''; });
            console.error('Favorite API error:', resp.status, errText);
            if (window.wmToast) {
                window.wmToast('Favorite error: ' + resp.status + ' ' + errText.slice(0, 80), 'error', 5000);
            }
        }
    } catch (err) {
        console.error('Favorite toggle error:', err);
        if (window.wmToast) {
            window.wmToast('Favorite failed: ' + (err.message || String(err)), 'error', 5000);
        }
    }
}

/* =========================================
   Modal Navigation (Simple, Fast)
   ========================================= */
let modalNavigationInFlight = false;

function showModalTransition(currentModalEl, nextModalEl) {
    if (!currentModalEl || !nextModalEl || currentModalEl === nextModalEl || modalNavigationInFlight) return;

    modalNavigationInFlight = true;

    const unlockNavigation = function () {
        modalNavigationInFlight = false;
    };

    const showNextModal = function () {
        currentModalEl.removeEventListener('hide.bs.modal', detectPreventedHide);
        const nextInstance = bootstrap.Modal.getOrCreateInstance
            ? bootstrap.Modal.getOrCreateInstance(nextModalEl)
            : new bootstrap.Modal(nextModalEl);

        nextModalEl.addEventListener('shown.bs.modal', unlockNavigation, { once: true });
        nextInstance.show();
    };

    const detectPreventedHide = function (event) {
        queueMicrotask(function () {
            if (!event.defaultPrevented || currentModalEl.dataset.birdEditorDiscardAccepted === 'true') return;
            currentModalEl.removeEventListener('hidden.bs.modal', showNextModal);
            unlockNavigation();
        });
    };

    const currentInstance = bootstrap.Modal.getInstance(currentModalEl);
    if (currentInstance && currentModalEl.classList.contains('show')) {
        currentModalEl.addEventListener('hidden.bs.modal', showNextModal, { once: true });
        currentModalEl.addEventListener('hide.bs.modal', detectPreventedHide, { once: true });
        currentInstance.hide();
        return;
    }

    showNextModal();
}

function navigateModal(btn, direction) {
    const currentModalEl = btn.closest('.modal');
    if (!currentModalEl) return;

    if (currentModalEl.dataset.reviewLazy && window.WmReviewModal) {
        window.WmReviewModal.navigate(currentModalEl, direction);
        return;
    }

    const navScope = currentModalEl.getAttribute('data-nav-scope');
    if (navScope) {
        const scopedModals = Array.from(
            document.querySelectorAll(`.gallery-modal[data-nav-scope="${navScope}"]`)
        ).sort(function (a, b) {
            return Number(a.getAttribute('data-nav-index')) - Number(b.getAttribute('data-nav-index'));
        });

        const currentIndex = scopedModals.indexOf(currentModalEl);
        if (currentIndex === -1 || scopedModals.length <= 1) return;

        const step = direction === 'next' ? 1 : -1;
        let nextIndex = currentIndex + step;

        if (nextIndex >= scopedModals.length) nextIndex = 0;
        if (nextIndex < 0) nextIndex = scopedModals.length - 1;

        showModalTransition(currentModalEl, scopedModals[nextIndex]);
        return;
    }

    const group = currentModalEl.getAttribute('data-modal-group');
    if (!group) return;

    // Get current image path to skip siblings (multiple detections on same image)
    // For observation groups (obs*), do NOT skip — all detections must be reachable
    const isObservationGroup = group.startsWith('obs');
    const currentImagePath = isObservationGroup ? null : currentModalEl.getAttribute('data-image-path');

    // Find all modals in this group
    const allModals = Array.from(document.querySelectorAll(`.gallery-modal[data-modal-group="${group}"]`));
    const currentIndex = allModals.indexOf(currentModalEl);

    if (currentIndex === -1) return;

    // Find next modal with a DIFFERENT image path (skip siblings)
    let nextIndex = currentIndex;
    const step = direction === 'next' ? 1 : -1;
    const totalModals = allModals.length;

    // Loop through modals until we find one with a different image
    for (let i = 0; i < totalModals; i++) {
        nextIndex = nextIndex + step;
        // Wrap around
        if (nextIndex >= totalModals) nextIndex = 0;
        if (nextIndex < 0) nextIndex = totalModals - 1;

        const candidateModal = allModals[nextIndex];
        const candidateImagePath = candidateModal.getAttribute('data-image-path');

        // If different image (or no image path set), use this modal
        if (candidateImagePath !== currentImagePath || !currentImagePath) {
            break;
        }

        // Safety: if we've checked all modals without finding different image, stop
        if (nextIndex === currentIndex) return;
    }

    const nextModalEl = allModals[nextIndex];
    showModalTransition(currentModalEl, nextModalEl);
}


/* =========================================
   Deletion Logic
   ========================================= */
function updateStationReportObject(id, updates) {
    const report = document.querySelector('[data-report-state]');
    if (!report) return false;
    const tile = report.querySelector('article[data-detection-id="' + id + '"]');
    if (!tile) return false;
    const modal = document.getElementById('modal-station_report-' + id);
    const viewer = modal && modal.querySelector('.wm-image-viewer');
    if (!viewer) return false;
    const current = JSON.parse(viewer.dataset.currentDetection || '{}');
    const siblings = JSON.parse(viewer.dataset.siblings || '[]');
    const objects = new Map();
    [current].concat(siblings).forEach(function (item) {
        if (Number(item.detection_id) === id) Object.assign(item, updates);
        objects.set(item.object_key || 'detection:' + item.detection_id, item);
    });
    viewer.dataset.currentDetection = JSON.stringify(current);
    viewer.dataset.siblings = JSON.stringify(Array.from(objects.values()));
    document.dispatchEvent(new CustomEvent('wmb:bird-objects-updated', {
        detail: {filename: tile.dataset.imageFilename, objects: Array.from(objects.values())}
    }));
    return true;
}

async function deleteDetection(event, id) {
    if (event) {
        event.preventDefault();
        event.stopPropagation();
    }
    if (!confirm('Move this detection to trash?')) return;

    try {
        const response = await fetch('/api/trash/move', {
            method: 'POST',
            headers: {
                'Content-Type': 'application/json'
            },
            body: JSON.stringify({ ids: [id] })
        });

        if (isAuthRedirect(response)) {
            redirectToLogin();
            return;
        }
        if (response.ok) {
            // Check if this is a sibling card delete (inside an open modal)
            const openModal = document.querySelector('.gallery-modal.show');
            if (openModal) {
                const siblingCard = openModal.querySelector(`.sibling-card[data-detection-id="${id}"]`);
                const allSiblingCards = openModal.querySelectorAll('.sibling-card');

                if (siblingCard && allSiblingCards.length > 1) {
                    // Remove just the sibling card with a fade-out
                    siblingCard.style.transition = 'opacity 0.25s, transform 0.25s';
                    siblingCard.style.opacity = '0';
                    siblingCard.style.transform = 'scale(0.8)';
                    setTimeout(() => siblingCard.remove(), 260);

                    // Also hide the bbox overlay if it was showing this detection
                    const canvas = openModal.querySelector('.bbox-overlay');
                    if (canvas) {
                        canvas.style.display = 'none';
                    }
                    return; // Don't reload — modal stays open
                }
            }

            if (updateStationReportObject(id, {object_status: 'rejected'})) return;
            // Fallback: main detection deleted or last one — reload page
            location.reload();
        } else {
            const data = await response.json();
            alert('Failed to delete: ' + (data.error || 'Unknown error'));
        }
    } catch (error) {
        console.error('Error:', error);
        alert('An error occurred while deleting.');
    }
}

/* =========================================
   Relabel Logic — uses WmSpeciesPicker for UI
   ========================================= */

async function relabelDetection(event, detectionId, currentSpecies) {
    if (event) {
        event.preventDefault();
        event.stopPropagation();
    }

    if (typeof WmSpeciesPicker === 'undefined') {
        alert('Species picker not available.');
        return;
    }

    // Determine mount element (inside open modal or body)
    const openModal = document.querySelector('.gallery-modal.show');
    const mountEl = openModal || document.body;

    // Open the shared species picker
    const choice = await WmSpeciesPicker.pickSpecies({
        currentSpecies: currentSpecies,
        detectionId: detectionId,
        mountEl: mountEl,
        title: '🏷️ Relabel Species'
    });

    // User cancelled
    if (!choice) return;

    // Perform the single-item relabel POST
    try {
        const resp = await fetch('/api/labels/answer', {
            method: 'POST',
            headers: { 'Content-Type': 'application/json' },
            body: JSON.stringify({ detection_id: detectionId, species_identity: 'corrected', species_key: choice.scientific })
        });
        if (isAuthRedirect(resp)) {
            redirectToLogin();
            return;
        }
        if (resp.ok) {
            if (updateStationReportObject(detectionId, {
                species_key: choice.scientific,
                human_species_key: choice.scientific,
                human_species_source: 'manual',
                human_review_state: 'corrected',
                provenance: 'manually_identified',
                common_name: choice.common,
                needs_review: false
            })) return;
            // Species changed — reload to get correct groupings and status
            location.reload();
            return;
        } else {
            const data = await resp.json();
            alert('Relabel failed: ' + (data.error || data.message || 'Unknown error'));
        }
    } catch (err) {
        console.error('Relabel error:', err);
        alert('Error relabeling detection.');
    }
}

/* =========================================
   Keyboard Shortcuts
   ========================================= */
document.addEventListener('keydown', function (event) {
    // Check if any modal is open
    const openModal = document.querySelector('.gallery-modal.show');
    if (!openModal) return;

    if (event.key === 'ArrowLeft') {
        const prevBtn = openModal.querySelector('.prev-btn');
        if (prevBtn) navigateModal(prevBtn, 'prev');
    } else if (event.key === 'ArrowRight') {
        const nextBtn = openModal.querySelector('.next-btn');
        if (nextBtn) navigateModal(nextBtn, 'next');
    }
});

/* =========================================
   Bounding Box Visualization
   ========================================= */

// Wong (2011) colour-blind-friendly palette mirrored from
// :root --species-colour-N tokens in design-system.css. The palette is
// read live from CSS custom properties so canvas bbox strokes follow
// the active theme without duplicating color logic in JavaScript.
const SPECIES_COLOURS_FALLBACK = [
    '#0072B2', // 0 blue
    '#E69F00', // 1 orange
    '#009E73', // 2 green
    '#CC79A7', // 3 pink
    '#56B4E9', // 4 sky
    '#D55E00', // 5 vermilion
    '#F0E442', // 6 yellow (non-text only — light theme constraint)
    '#4B3F2E', // 7 dark umber (replaces earlier #000000 which rendered as unreadable all-black bbox borders/labels when a species landed on slot 7 alphabetically; must stay in sync with --species-colour-7 in design-system.css)
];

let _speciesColoursCache = null;

function getSpeciesColours() {
    if (_speciesColoursCache) return _speciesColoursCache;
    // SSR / detached-node safety net — if document.documentElement is
    // not available (unlikely in a browser) or the computed style has
    // no custom property set, fall back to the light Wong palette.
    try {
        const rootStyle = getComputedStyle(document.documentElement);
        const resolved = SPECIES_COLOURS_FALLBACK.map(function (fallback, idx) {
            const value = rootStyle.getPropertyValue('--species-colour-' + idx).trim();
            return value || fallback;
        });
        _speciesColoursCache = resolved;
        return resolved;
    } catch (err) {
        return SPECIES_COLOURS_FALLBACK;
    }
}

// Backwards-compatibility: the old static SPECIES_COLOURS constant is
// still referenced by tests and potentially by other scripts. Expose it
// as a read-only getter-like binding that always returns the currently
// resolved palette.
const SPECIES_COLOURS = new Proxy([], {
    get: function (_target, prop) {
        const palette = getSpeciesColours();
        if (prop === 'length') return palette.length;
        if (typeof prop === 'string' && /^\d+$/.test(prop)) {
            return palette[Number(prop)];
        }
        return palette[prop];
    },
});

// Invalidate the cache when the OS theme preference changes so the
// next canvas draw picks up the new Wong palette variant. Guarded so
// the test-jsdom environment (which may not implement matchMedia)
// stays happy.
try {
    if (typeof window !== 'undefined' && typeof window.matchMedia === 'function') {
        const darkMql = window.matchMedia('(prefers-color-scheme: dark)');
        const invalidate = function () { _speciesColoursCache = null; };
        if (typeof darkMql.addEventListener === 'function') {
            darkMql.addEventListener('change', invalidate);
        } else if (typeof darkMql.addListener === 'function') {
            // Legacy Safari fallback.
            darkMql.addListener(invalidate);
        }
    }
} catch (err) {
    /* no-op */
}

/**
 * Drop label text gracefully when the bbox is too narrow.
 *
 * Priority order: full common name → first 4 chars + ".'" → first
 * letter → empty string. The container border + species colour still
 * carry the species identity even when the text is dropped.
 */
function truncateBboxLabel(text, maxPx, ctx) {
    if (!text) return '';
    if (ctx.measureText(text).width <= maxPx) return text;
    const abbr = text.slice(0, 4) + '.';
    if (ctx.measureText(abbr).width <= maxPx) return abbr;
    const initial = text.charAt(0);
    if (ctx.measureText(initial).width <= maxPx) return initial;
    return '';
}

/**
 * Resolve a species colour for a bbox draw call. Reads
 * ``box.speciesColour`` (numeric slot 0..7) when present and falls back
 * to the legacy ``BBOX_COLORS`` rotation otherwise.
 */
function resolveBboxColour(box, idx) {
    const slot = Number(box && box.speciesColour);
    if (Number.isFinite(slot) && slot >= 0 && slot < SPECIES_COLOURS.length) {
        return SPECIES_COLOURS[slot];
    }
    return box && box.isCurrent
        ? BBOX_COLORS[0]
        : BBOX_COLORS[(idx % (BBOX_COLORS.length - 1)) + 1];
}

// Color palette for bounding boxes (distinct colors for multiple detections)
const BBOX_COLORS = [
    '#FF6B6B', // coral red
    '#4ECDC4', // teal
    '#FFE66D', // yellow
    '#95E1D3', // mint
    '#F38181', // salmon
    '#AA96DA', // purple
    '#FCBAD3', // pink
    '#A8D8EA', // light blue
];

function objectPositionTokenToFraction(token, fallback) {
    if (!token) return fallback;
    if (token === 'left' || token === 'top') return 0;
    if (token === 'center') return 0.5;
    if (token === 'right' || token === 'bottom') return 1;
    if (/%$/.test(token)) {
        const parsed = parseFloat(token);
        if (Number.isFinite(parsed)) return parsed / 100;
    }
    return fallback;
}

function getObjectPositionFractions(img) {
    let raw = '50% 50%';
    try {
        raw = getComputedStyle(img).objectPosition || raw;
    } catch (err) {
        return { x: 0.5, y: 0.5 };
    }

    const tokens = raw.trim().toLowerCase().split(/\s+/).filter(Boolean);
    let xToken = null;
    let yToken = null;

    tokens.forEach(function (token) {
        if (token === 'left' || token === 'right') {
            xToken = token;
        } else if (token === 'top' || token === 'bottom') {
            yToken = token;
        } else if (token === 'center') {
            if (xToken === null) xToken = token;
            else if (yToken === null) yToken = token;
        } else if (/%$/.test(token)) {
            if (xToken === null) xToken = token;
            else if (yToken === null) yToken = token;
        }
    });

    return {
        x: objectPositionTokenToFraction(xToken, 0.5),
        y: objectPositionTokenToFraction(yToken, 0.5)
    };
}

/**
 * Return the rendered bitmap rect inside an <img> element.
 *
 * Bbox coordinates are frame-fractions. They must be mapped to the
 * visible bitmap, not blindly to the element box, because Review and
 * modal surfaces may use object-fit: cover/contain or centered image
 * layouts.
 */
function getWmRenderedImageGeometry(img) {
    const elementW = img.clientWidth;
    const elementH = img.clientHeight;
    const fallback = {
        elementW,
        elementH,
        contentX: 0,
        contentY: 0,
        contentW: elementW,
        contentH: elementH
    };

    if (elementW <= 0 || elementH <= 0 || !img.naturalWidth || !img.naturalHeight) {
        return fallback;
    }

    let objectFit = 'fill';
    try {
        objectFit = getComputedStyle(img).objectFit || 'fill';
    } catch (err) {
        return fallback;
    }

    const imageRatio = img.naturalWidth / img.naturalHeight;
    const elementRatio = elementW / elementH;
    let contentW = elementW;
    let contentH = elementH;

    if (objectFit === 'contain' || objectFit === 'scale-down') {
        if (imageRatio > elementRatio) {
            contentW = elementW;
            contentH = elementW / imageRatio;
        } else {
            contentH = elementH;
            contentW = elementH * imageRatio;
        }

        if (objectFit === 'scale-down'
                && img.naturalWidth <= contentW
                && img.naturalHeight <= contentH) {
            contentW = img.naturalWidth;
            contentH = img.naturalHeight;
        }
    } else if (objectFit === 'cover') {
        if (imageRatio > elementRatio) {
            contentH = elementH;
            contentW = elementH * imageRatio;
        } else {
            contentW = elementW;
            contentH = elementW / imageRatio;
        }
    } else if (objectFit === 'none') {
        contentW = img.naturalWidth;
        contentH = img.naturalHeight;
    }

    const position = getObjectPositionFractions(img);
    return {
        elementW,
        elementH,
        contentX: (elementW - contentW) * position.x,
        contentY: (elementH - contentH) * position.y,
        contentW,
        contentH
    };
}

window.getWmRenderedImageGeometry = getWmRenderedImageGeometry;

/* =========================================
   Direct-on-image bounding-box correction
   ========================================= */

function _readViewerBbox(viewer) {
    if (!viewer) return null;
    const box = {
        x: parseFloat(viewer.dataset.bboxX),
        y: parseFloat(viewer.dataset.bboxY),
        w: parseFloat(viewer.dataset.bboxW),
        h: parseFloat(viewer.dataset.bboxH)
    };
    if (!Object.values(box).every(Number.isFinite) || box.w <= 0 || box.h <= 0) return null;
    return box;
}

function _replaceDetectionBbox(items, detectionId, box) {
    if (!Array.isArray(items)) return [];
    return items.map(function (item) {
        if (Number(item.detection_id) !== detectionId) return item;
        return Object.assign({}, item, {
            bbox_x: box.x,
            bbox_y: box.y,
            bbox_w: box.w,
            bbox_h: box.h
        });
    });
}

function _applyCorrectedBbox(host, detectionId, box) {
    const viewer = host.querySelector('.wm-image-viewer');
    const img = viewer && viewer.querySelector('.wm-image-viewer__img');
    if (!viewer || !img) return;

    viewer.dataset.bboxX = String(box.x);
    viewer.dataset.bboxY = String(box.y);
    viewer.dataset.bboxW = String(box.w);
    viewer.dataset.bboxH = String(box.h);
    img.dataset.detectionId = String(detectionId);

    let siblings = [];
    try { siblings = JSON.parse(viewer.dataset.siblings || '[]'); } catch (e) { /* ignore */ }
    if (siblings.length) {
        siblings = _replaceDetectionBbox(siblings, detectionId, box);
        viewer.dataset.siblings = JSON.stringify(siblings);
    }

    const modal = host.closest('.gallery-modal');
    const bboxToggle = modal && modal.querySelector('.bbox-toggle');
    if (bboxToggle) {
        let current = {};
        try { current = JSON.parse(bboxToggle.dataset.currentBbox || '{}'); } catch (e) { /* ignore */ }
        Object.assign(current, box, { id: detectionId });
        bboxToggle.dataset.currentBbox = JSON.stringify(current);
        if (siblings.length) bboxToggle.dataset.siblings = JSON.stringify(siblings);
    }

    const siblingCard = modal && modal.querySelector(
        '.sibling-card[data-detection-id="' + detectionId + '"]'
    );
    if (siblingCard) {
        siblingCard.dataset.bboxX = String(box.x);
        siblingCard.dataset.bboxY = String(box.y);
        siblingCard.dataset.bboxW = String(box.w);
        siblingCard.dataset.bboxH = String(box.h);
    }

    host.dispatchEvent(new CustomEvent('wmb:bbox-correction-saved', {
        detail: { detectionId: detectionId, bbox: box },
        bubbles: true
    }));
}

function startWmBboxEditor(actionEl) {
    const host = actionEl && actionEl.closest('.wm-toolbox-host');
    const viewer = host && host.querySelector('.wm-image-viewer');
    const img = viewer && viewer.querySelector('.wm-image-viewer__img');
    const detectionId = Number(actionEl && actionEl.dataset.detectionId);
    const filename = actionEl && actionEl.dataset.filename;
    const initialBox = _readViewerBbox(viewer);
    const math = window.WmBboxMath;

    if (!host || !viewer || !img || !Number.isFinite(detectionId) || !filename || !initialBox || !math) {
        if (window.wmToast) window.wmToast('This box cannot be adjusted here.', 'error', 3200);
        return;
    }

    const existing = viewer.querySelector('.wm-bbox-editor');
    if (existing) existing.remove();

    const scope = getViewerScope(viewer);
    const zoomButton = resolveViewerToolButton(host, scope, '.smart-zoom-toggle');
    const canvas = viewer.querySelector('.bbox-overlay');
    const canvasDisplay = canvas ? canvas.style.display : '';
    resetSmartZoomViewer(viewer, img);
    if (zoomButton) {
        applySmartZoomToggleState(zoomButton, false, true);
    }
    if (canvas) canvas.style.display = 'none';

    const editor = document.createElement('div');
    editor.className = 'wm-bbox-editor';
    editor.setAttribute('aria-label', 'Adjust bounding box');

    const boxEl = document.createElement('div');
    boxEl.className = 'wm-bbox-editor__box';
    boxEl.dataset.bboxHandle = 'move';
    boxEl.tabIndex = 0;
    boxEl.setAttribute('role', 'group');
    boxEl.setAttribute('aria-label', 'Bounding box. Drag inside to move; drag an edge or corner to resize.');

    ['n', 'e', 's', 'w'].forEach(function (handle) {
        const edge = document.createElement('span');
        edge.className = 'wm-bbox-editor__edge wm-bbox-editor__edge--' + handle;
        edge.dataset.bboxHandle = handle;
        edge.setAttribute('aria-hidden', 'true');
        boxEl.appendChild(edge);
    });
    ['nw', 'ne', 'se', 'sw'].forEach(function (handle) {
        const corner = document.createElement('span');
        corner.className = 'wm-bbox-editor__corner wm-bbox-editor__corner--' + handle;
        corner.dataset.bboxHandle = handle;
        corner.setAttribute('aria-hidden', 'true');
        boxEl.appendChild(corner);
    });

    const controls = document.createElement('div');
    controls.className = 'wm-bbox-editor__controls';
    const hint = document.createElement('span');
    hint.className = 'wm-bbox-editor__hint';
    hint.textContent = 'Drag a side or corner · drag inside to move';
    const cancelButton = document.createElement('button');
    cancelButton.type = 'button';
    cancelButton.className = 'wm-bbox-editor__button';
    cancelButton.textContent = 'Cancel';
    const saveButton = document.createElement('button');
    saveButton.type = 'button';
    saveButton.className = 'wm-bbox-editor__button wm-bbox-editor__button--save';
    saveButton.textContent = 'Save box';
    controls.append(hint, cancelButton, saveButton);
    editor.append(boxEl, controls);
    viewer.appendChild(editor);
    host.classList.add('is-bbox-editing');

    let currentBox = Object.assign({}, initialBox);
    let drag = null;
    let saving = false;

    function geometry() {
        const rendered = getWmRenderedImageGeometry(img);
        return Object.assign({}, rendered, {
            left: (img.offsetLeft || 0) + rendered.contentX,
            top: (img.offsetTop || 0) + rendered.contentY
        });
    }

    function render() {
        const g = geometry();
        boxEl.style.left = (g.left + currentBox.x * g.contentW) + 'px';
        boxEl.style.top = (g.top + currentBox.y * g.contentH) + 'px';
        boxEl.style.width = (currentBox.w * g.contentW) + 'px';
        boxEl.style.height = (currentBox.h * g.contentH) + 'px';
    }

    function finish() {
        window.removeEventListener('resize', render);
        document.removeEventListener('keydown', onDocumentKeydown, true);
        host.classList.remove('is-bbox-editing');
        editor.remove();
        if (canvas) canvas.style.display = canvasDisplay;
        applySmartZoomPreferenceToScope(scope);
        const activeToggle = scope && scope.querySelector('.bbox-toggle.active');
        if (activeToggle) requestAnimationFrame(function () { redrawBboxOverlay(activeToggle); });
    }

    function onDocumentKeydown(event) {
        if (event.key !== 'Escape' || saving) return;
        event.preventDefault();
        finish();
    }

    editor.addEventListener('pointerdown', function (event) {
        const handleEl = event.target.closest('[data-bbox-handle]');
        if (!handleEl || saving) return;
        event.preventDefault();
        event.stopPropagation();
        const g = geometry();
        drag = {
            pointerId: event.pointerId,
            handle: handleEl.dataset.bboxHandle,
            startX: event.clientX,
            startY: event.clientY,
            startBox: Object.assign({}, currentBox),
            contentW: g.contentW,
            contentH: g.contentH
        };
        editor.setPointerCapture(event.pointerId);
        boxEl.classList.add('is-dragging');
    });

    editor.addEventListener('pointermove', function (event) {
        if (!drag || drag.pointerId !== event.pointerId) return;
        event.preventDefault();
        const minSize = Math.max(8 / drag.contentW, 8 / drag.contentH, 0.002);
        currentBox = math.resizeBox(
            drag.startBox,
            drag.handle,
            (event.clientX - drag.startX) / drag.contentW,
            (event.clientY - drag.startY) / drag.contentH,
            minSize
        );
        render();
    });

    function endDrag(event) {
        if (!drag || drag.pointerId !== event.pointerId) return;
        drag = null;
        boxEl.classList.remove('is-dragging');
    }
    editor.addEventListener('pointerup', endDrag);
    editor.addEventListener('pointercancel', endDrag);

    boxEl.addEventListener('keydown', function (event) {
        if (!['ArrowLeft', 'ArrowRight', 'ArrowUp', 'ArrowDown'].includes(event.key)) return;
        event.preventDefault();
        event.stopPropagation();
        const step = event.shiftKey ? 0.01 : 0.002;
        const dx = event.key === 'ArrowLeft' ? -step : event.key === 'ArrowRight' ? step : 0;
        const dy = event.key === 'ArrowUp' ? -step : event.key === 'ArrowDown' ? step : 0;
        currentBox = math.resizeBox(currentBox, 'move', dx, dy, 0.002);
        render();
    });

    cancelButton.addEventListener('click', function (event) {
        event.preventDefault();
        event.stopPropagation();
        if (!saving) finish();
    });

    saveButton.addEventListener('click', async function (event) {
        event.preventDefault();
        event.stopPropagation();
        if (saving) return;
        saving = true;
        saveButton.disabled = true;
        cancelButton.disabled = true;
        saveButton.textContent = 'Saving…';
        try {
            const response = await fetch('/api/labels/answer', {
                method: 'POST',
                headers: { 'Content-Type': 'application/json' },
                body: JSON.stringify({
                    filename: filename,
                    detection_id: detectionId,
                    bbox_correction: currentBox
                })
            });
            const payload = await response.json();
            if (!response.ok || payload.status !== 'success') {
                throw new Error(payload.message || 'Unable to save box');
            }
            _applyCorrectedBbox(host, detectionId, currentBox);
            finish();
            if (window.wmToast) window.wmToast('Box saved', 'success', 2200);
        } catch (error) {
            saving = false;
            saveButton.disabled = false;
            cancelButton.disabled = false;
            saveButton.textContent = 'Save box';
            if (window.wmToast) {
                window.wmToast(error.message || 'Unable to save box', 'error', 4200);
            }
        }
    });

    window.addEventListener('resize', render);
    document.addEventListener('keydown', onDocumentKeydown, true);
    render();
    boxEl.focus({ preventScroll: true });
}

window.startWmBboxEditor = startWmBboxEditor;

/**
 * Initialize bbox overlay canvas when image loads
 */
function initBboxOverlay(img) {
    const container = img.closest('.modal-image-viewer');
    if (!container) return;
    const scope = getViewerScope(img);
    const host = resolveViewerHost(scope, img);

    const canvas = container.querySelector('.bbox-overlay');
    if (!canvas) return;
    if (container.querySelector('[data-bird-editor-layer]')) {
        canvas.style.display = 'none';
        return;
    }

    const apply = function () {
        // Canvas backing store sizing is now owned entirely by
        // drawBoundingBoxes (hi-DPI + smart-zoom-aware). initBboxOverlay
        // no longer sets canvas.width / canvas.height to avoid a brief
        // window where the canvas is dimensioned at raw CSS pixels
        // before the first draw upgrades it. We still cache the natural
        // dimensions for coordinate calculations that happen before the
        // first draw.
        canvas.dataset.naturalWidth = img.naturalWidth;
        canvas.dataset.naturalHeight = img.naturalHeight;

        const prefs = getViewerPrefKeys(scope);
        if (localStorage.getItem(prefs.bbox) !== 'off' && localStorage.getItem(prefs.bbox) !== 'on') {
            localStorage.setItem(prefs.bbox, prefs.bboxDefault);
        }

        // The detail modal must show every active companion detection
        // on the frame. When `data-siblings` is present and
        // contains > 1 box, force-on the overlay regardless of the saved
        // pref so the user does not need to discover the toggle.
        let multiBird = false;
        try {
            const sibsRaw = container.dataset.siblings;
            if (sibsRaw) {
                const sibs = JSON.parse(sibsRaw);
                if (Array.isArray(sibs) && sibs.length > 1) multiBird = true;
            }
        } catch (e) { /* ignore */ }

        const interactiveLabels = container.dataset.interactiveLabels === 'true';
        if (multiBird || interactiveLabels || localStorage.getItem(prefs.bbox) === 'on') {
            const btn = resolveViewerToolButton(host, scope, '.bbox-toggle');
            if (btn) {
                if (!btn.classList.contains('active')) toggleBboxOverlay(btn);
                else redrawBboxOverlay(btn);
            } else if (host?.dataset.contextOnly === '1') {
                const x = parseFloat(container.dataset.bboxX);
                const y = parseFloat(container.dataset.bboxY);
                const w = parseFloat(container.dataset.bboxW);
                const h = parseFloat(container.dataset.bboxH);
                const detectionId = Number(img.dataset.detectionId || 0);
                const speciesColour = host.dataset.speciesColour !== undefined
                    ? Number(host.dataset.speciesColour)
                    : undefined;

                let boxes = null;
                try {
                    const sibsRaw = container.dataset.siblings;
                    if (sibsRaw) {
                        const sibs = JSON.parse(sibsRaw);
                        if (Array.isArray(sibs) && sibs.length > 0) {
                            boxes = sibs.map(function (sib) {
                                return {
                                    x: sib.bbox_x, y: sib.bbox_y,
                                    w: sib.bbox_w, h: sib.bbox_h,
                                    name: sib.common_name || 'Detection',
                                    id: sib.detection_id,
                                    speciesColour: speciesColour,
                                    isCurrent: sib.detection_id === detectionId
                                };
                            });
                        }
                    }
                } catch (e) { /* fall through to single-box path */ }

                if (!boxes && !isNaN(x) && !isNaN(y) && !isNaN(w) && !isNaN(h) && w > 0 && h > 0) {
                    boxes = [{
                        x: x, y: y, w: w, h: h,
                        name: img.alt || 'Detection',
                        id: detectionId,
                        speciesColour: speciesColour,
                        isCurrent: true
                    }];
                }

                if (boxes && boxes.length) {
                    canvas.style.display = 'block';
                    drawBoundingBoxes(canvas, img, boxes, detectionId || null);
                }
            }
        }
    };

    // Defer until image has layout dimensions (may be 0 during modal transition)
    if (img.clientWidth > 0) {
        apply();
    } else {
        requestAnimationFrame(function () { requestAnimationFrame(apply); });
    }
}

/**
 * Toggle bounding box overlay visibility
 */
function toggleBboxOverlay(btn) {
    const scope = getViewerScope(btn);
    const host = resolveViewerHost(scope, btn);
    if (!scope) return;
    const prefs = getViewerPrefKeys(scope);

    const container = host?.querySelector('.modal-image-viewer');
    const canvas = container?.querySelector('.bbox-overlay');
    const img = container?.querySelector('.bbox-base-image');

    if (!canvas || !img) return;

    const isVisible = btn.classList.contains('active');

    if (isVisible) {
        // Hide overlay
        canvas.style.display = 'none';
        const labelLayer = container.querySelector('.wm-bbox-label-layer');
        if (labelLayer) labelLayer.hidden = true;
        btn.textContent = 'Boxes';
        btn.classList.remove('active', 'btn-secondary', 'btn--secondary');
        btn.classList.add('btn-outline-secondary', 'btn--outline-secondary');
        localStorage.setItem(prefs.bbox, 'off');
    } else {
        // Show and draw overlay
        canvas.style.display = 'block';
        btn.textContent = 'Boxes ✓';
        btn.classList.add('active', 'btn-secondary', 'btn--secondary');
        btn.classList.remove('btn-outline-secondary', 'btn--outline-secondary');
        localStorage.setItem(prefs.bbox, 'on');

        // Collect all bounding boxes
        const currentBbox = JSON.parse(btn.dataset.currentBbox || '{}');
        let siblings = [];
        try {
            siblings = JSON.parse(btn.dataset.siblings || '[]');
        } catch (e) {
            console.error('Failed to parse siblings:', e);
        }

        // Build box list: use siblings if available (includes current), else just current
        let boxes = [];
        if (siblings && siblings.length > 0) {
            boxes = siblings.map((sib, idx) => ({
                x: sib.bbox_x,
                y: sib.bbox_y,
                w: sib.bbox_w,
                h: sib.bbox_h,
                name: sib.common_name,
                id: sib.detection_id,
                isCurrent: sib.detection_id === currentBbox.id,
                reviewState: sib.human_review_state,
                speciesKey: sib.human_species_key || sib.species_key,
                filename: sib.image_filename
            }));
        } else if (currentBbox.x !== undefined) {
            boxes = [_enrichInteractiveBox(container, {
                x: currentBbox.x,
                y: currentBbox.y,
                w: currentBbox.w,
                h: currentBbox.h,
                name: currentBbox.name,
                id: currentBbox.id,
                isCurrent: true
            })];
        }

        drawBoundingBoxes(canvas, img, boxes, currentBbox.id);
    }
}

/**
 * Redraw bounding boxes on an already-active overlay (e.g. after image load or navigation).
 */
function redrawBboxOverlay(btn) {
    const scope = getViewerScope(btn);
    const host = resolveViewerHost(scope, btn);
    if (!scope) return;

    const container = host?.querySelector('.modal-image-viewer');
    const canvas = container?.querySelector('.bbox-overlay');
    const img = container?.querySelector('.bbox-base-image');
    if (!canvas || !img) return;

    // Do NOT set canvas.width / canvas.height here. The hi-DPI +
    // zoom-aware setup lives entirely in drawBoundingBoxes so there is
    // one source of truth for the backing-store size. Resetting the
    // size to clientWidth/clientHeight would stomp on that and
    // reintroduce the blurry CSS-pixel backing.
    canvas.dataset.naturalWidth = img.naturalWidth;
    canvas.dataset.naturalHeight = img.naturalHeight;

    const currentBbox = JSON.parse(btn.dataset.currentBbox || '{}');
    let siblings = [];
    try { siblings = JSON.parse(btn.dataset.siblings || '[]'); } catch (e) { /* ignore */ }

    // Propagate the workspace-scoped species slot from the host element
    // through to each draw call so resolveBboxColour() prefers the
    // Wong token over the legacy fallback rotation.
    const hostEl = btn.closest('[data-species-colour]');
    const hostSlot = hostEl ? Number(hostEl.dataset.speciesColour) : NaN;
    const fallbackSlot = Number.isFinite(hostSlot) ? hostSlot : undefined;
    const currentSlot = currentBbox && currentBbox.speciesColour !== undefined
        ? Number(currentBbox.speciesColour)
        : fallbackSlot;

    let boxes = [];
    if (siblings && siblings.length > 0) {
        boxes = siblings.map(function (sib) {
            const sibSlot = sib && sib.species_colour !== undefined
                ? Number(sib.species_colour)
                : fallbackSlot;
            return { x: sib.bbox_x, y: sib.bbox_y, w: sib.bbox_w, h: sib.bbox_h,
                     name: sib.human_common_name || sib.common_name, id: sib.detection_id,
                     speciesColour: sibSlot,
                     reviewState: sib.human_review_state,
                     speciesKey: sib.human_species_key || sib.species_key,
                     filename: sib.image_filename,
                     isCurrent: sib.detection_id === currentBbox.id };
        });
    } else if (currentBbox.x !== undefined) {
        boxes = [_enrichInteractiveBox(container, { x: currentBbox.x, y: currentBbox.y, w: currentBbox.w, h: currentBbox.h,
                   name: currentBbox.name, id: currentBbox.id,
                   speciesColour: currentSlot,
                   isCurrent: true })];
    }

    drawBoundingBoxes(canvas, img, boxes, currentBbox.id);
}

function _interactiveDetectionData(viewer, detectionId) {
    if (!viewer) return null;
    let current = null;
    let siblings = [];
    try { current = JSON.parse(viewer.dataset.currentDetection || 'null'); } catch (e) { /* ignore */ }
    try { siblings = JSON.parse(viewer.dataset.siblings || '[]'); } catch (e) { /* ignore */ }
    return siblings.find(function (item) {
        return Number(item.detection_id) === Number(detectionId);
    }) || (current && Number(current.detection_id) === Number(detectionId) ? current : null);
}

function _enrichInteractiveBox(viewer, box) {
    const data = _interactiveDetectionData(viewer, box.id) || {};
    return Object.assign({}, box, {
        name: data.human_common_name || data.common_name || box.name || 'Detection',
        reviewState: data.human_review_state || box.reviewState || 'unreviewed',
        speciesKey: data.human_species_key || data.species_key || box.speciesKey || '',
        filename: data.image_filename || box.filename || '',
        speciesColour: data.species_colour !== undefined
            ? data.species_colour
            : box.speciesColour
    });
}

function _setInteractiveReviewState(viewer, detectionId, state, speciesKey) {
    if (!viewer) return;
    let current = null;
    let siblings = [];
    try { current = JSON.parse(viewer.dataset.currentDetection || 'null'); } catch (e) { /* ignore */ }
    try { siblings = JSON.parse(viewer.dataset.siblings || '[]'); } catch (e) { /* ignore */ }

    if (current && Number(current.detection_id) === Number(detectionId)) {
        current.human_review_state = state;
        current.human_species_key = speciesKey;
        viewer.dataset.currentDetection = JSON.stringify(current);
    }
    if (Array.isArray(siblings)) {
        siblings.forEach(function (item) {
            if (Number(item.detection_id) !== Number(detectionId)) return;
            item.human_review_state = state;
            item.human_species_key = speciesKey;
        });
        if (siblings.length) viewer.dataset.siblings = JSON.stringify(siblings);
    }
}

async function confirmBboxSpecies(event, viewer, box) {
    event.preventDefault();
    event.stopPropagation();
    const button = event.currentTarget;
    if (!box.filename || !box.speciesKey || button.disabled) return;
    button.disabled = true;

    try {
        const response = await fetch('/api/labels/answer', {
            method: 'POST',
            headers: { 'Content-Type': 'application/json' },
            body: JSON.stringify({
                filename: box.filename,
                detection_id: box.id,
                object_bird_presence: 'present',
                species_identity: 'confirmed',
                species_key: box.speciesKey
            })
        });
        const payload = await response.json();
        if (!response.ok || payload.status !== 'success') {
            throw new Error(payload.message || 'Unable to confirm species');
        }
        _setInteractiveReviewState(
            viewer, box.id, payload.review_state?.state || 'confirmed', box.speciesKey
        );
        const toggle = viewer.closest('.wm-toolbox-host')?.querySelector('.bbox-toggle.active')
            || viewer.closest('.wm-modal')?.querySelector('.bbox-toggle.active');
        if (toggle) redrawBboxOverlay(toggle);
        if (window.wmToast) window.wmToast('Species confirmed', 'success', 2200);
    } catch (error) {
        button.disabled = false;
        if (window.wmToast) {
            window.wmToast(error.message || 'Unable to confirm species', 'error', 4200);
        }
    }
}

function _positionInteractiveBboxLabel(label, layer, viewer, boxRect) {
    const viewport = viewer.getBoundingClientRect();
    const layerRect = layer.getBoundingClientRect();
    const labelRect = label.getBoundingClientRect();
    const gap = 10;
    const inset = 6;
    const box = {
        left: layerRect.left + boxRect.x,
        top: layerRect.top + boxRect.y,
        right: layerRect.left + boxRect.x + boxRect.w,
        bottom: layerRect.top + boxRect.y + boxRect.h
    };
    const placements = [
        {
            name: 'above',
            space: box.top - viewport.top,
            fits: box.top - viewport.top >= labelRect.height + gap + inset,
            left: box.left + ((box.right - box.left) - labelRect.width) / 2,
            top: box.top - labelRect.height - gap
        },
        {
            name: 'below',
            space: viewport.bottom - box.bottom,
            fits: viewport.bottom - box.bottom >= labelRect.height + gap + inset,
            left: box.left + ((box.right - box.left) - labelRect.width) / 2,
            top: box.bottom + gap
        },
        {
            name: 'right',
            space: viewport.right - box.right,
            fits: viewport.right - box.right >= labelRect.width + gap + inset,
            left: box.right + gap,
            top: box.top + ((box.bottom - box.top) - labelRect.height) / 2
        },
        {
            name: 'left',
            space: box.left - viewport.left,
            fits: box.left - viewport.left >= labelRect.width + gap + inset,
            left: box.left - labelRect.width - gap,
            top: box.top + ((box.bottom - box.top) - labelRect.height) / 2
        }
    ];
    const maxLeft = Math.max(viewport.left + inset, viewport.right - labelRect.width - inset);
    const maxTop = Math.max(viewport.top + inset, viewport.bottom - labelRect.height - inset);
    const otherLabels = Array.from(layer.querySelectorAll('.wm-bbox-label')).filter(function (other) {
        return other !== label;
    });
    const positioned = placements.map(function (candidate) {
        const screenLeft = Math.min(Math.max(candidate.left, viewport.left + inset), maxLeft);
        const screenTop = Math.min(Math.max(candidate.top, viewport.top + inset), maxTop);
        const bounds = {
            left: screenLeft,
            top: screenTop,
            right: screenLeft + labelRect.width,
            bottom: screenTop + labelRect.height
        };
        const overlapsBox = bounds.left < box.right + gap
            && bounds.right > box.left - gap
            && bounds.top < box.bottom + gap
            && bounds.bottom > box.top - gap;
        const overlapsLabel = otherLabels.some(function (other) {
            const otherRect = other.getBoundingClientRect();
            return bounds.left < otherRect.right + 4
                && bounds.right > otherRect.left - 4
                && bounds.top < otherRect.bottom + 4
                && bounds.bottom > otherRect.top - 4;
        });
        return Object.assign({}, candidate, {
            screenLeft: screenLeft,
            screenTop: screenTop,
            overlapsBox: overlapsBox,
            overlapsLabel: overlapsLabel
        });
    });
    const placement = positioned.find(function (candidate) {
        return candidate.fits && !candidate.overlapsBox && !candidate.overlapsLabel;
    }) || positioned.find(function (candidate) {
        return candidate.fits && !candidate.overlapsBox;
    }) || positioned.find(function (candidate) {
        return !candidate.overlapsBox && !candidate.overlapsLabel;
    }) || positioned.reduce(function (best, candidate) {
            return candidate.space > best.space ? candidate : best;
        });

    label.dataset.placement = placement.name;
    label.style.left = (placement.screenLeft - layerRect.left) + 'px';
    label.style.top = (placement.screenTop - layerRect.top) + 'px';
}

function _renderInteractiveBboxLabels(img, boxes, geometry) {
    const viewer = img.closest('.wm-image-viewer');
    const layer = viewer?.querySelector('.wm-bbox-label-layer');
    if (!layer || viewer.dataset.interactiveLabels !== 'true') return;

    layer.replaceChildren();
    layer.hidden = false;
    layer.style.left = '0';
    layer.style.top = '0';
    layer.style.width = viewer.clientWidth + 'px';
    layer.style.height = viewer.clientHeight + 'px';
    layer.style.transformOrigin = '0 0';
    layer.style.transform = '';

    const canModerate = viewer.dataset.canModerate === 'true';
    const imageRect = img.getBoundingClientRect();
    const layerRect = layer.getBoundingClientRect();
    const renderedScaleX = imageRect.width / geometry.elementW;
    const renderedScaleY = imageRect.height / geometry.elementH;
    boxes.forEach(function (rawBox, index) {
        const box = _enrichInteractiveBox(viewer, rawBox);
        if (!box.w || !box.h) return;
        const x = imageRect.left - layerRect.left
            + (geometry.contentX + box.x * geometry.contentW) * renderedScaleX;
        const y = imageRect.top - layerRect.top
            + (geometry.contentY + box.y * geometry.contentH) * renderedScaleY;
        const w = box.w * geometry.contentW * renderedScaleX;
        const h = box.h * geometry.contentH * renderedScaleY;
        const label = document.createElement('div');
        const state = box.reviewState || 'unreviewed';
        const reviewed = state !== 'unreviewed';
        label.className = 'wm-bbox-label' + (reviewed ? ' is-reviewed' : '')
            + (state === 'corrected' ? ' is-corrected' : '')
            + (box.isCurrent ? ' is-current' : '');
        label.dataset.detectionId = String(box.id || '');
        label.dataset.reviewState = state;
        label.style.setProperty('--bbox-label-colour', resolveBboxColour(box, index));

        const statusText = state === 'reviewed_negative'
            ? 'No bird'
            : state === 'reviewed_unknown'
                ? 'Species unknown'
                : box.name;
        if (!reviewed && canModerate && box.speciesKey && box.filename) {
            const confirmButton = document.createElement('button');
            confirmButton.type = 'button';
            confirmButton.className = 'wm-bbox-label__confirm';
            confirmButton.textContent = statusText;
            confirmButton.setAttribute('aria-label', 'Confirm species: ' + statusText);
            confirmButton.title = 'Confirm this species';
            confirmButton.addEventListener('click', function (event) {
                confirmBboxSpecies(event, viewer, box);
            });
            label.appendChild(confirmButton);
        } else {
            const status = document.createElement('span');
            status.className = 'wm-bbox-label__status';
            status.textContent = (reviewed ? '✓ ' : '') + statusText;
            label.appendChild(status);
        }

        if (canModerate) {
            const pickerButton = document.createElement('button');
            pickerButton.type = 'button';
            pickerButton.className = 'wm-bbox-label__picker';
            pickerButton.textContent = '▾';
            pickerButton.setAttribute('aria-label', 'Change species for ' + statusText);
            pickerButton.title = 'Choose a different species';
            pickerButton.addEventListener('click', function (event) {
                relabelDetection(event, box.id, box.speciesKey || '');
            });
            label.appendChild(pickerButton);
        }
        layer.appendChild(label);
        _positionInteractiveBboxLabel(label, layer, viewer, {
            x: x,
            y: y,
            w: w,
            h: h
        });
    });
}

/**
 * Draw bounding boxes on canvas
 */
function drawBoundingBoxes(canvas, img, boxes, currentDetectionId) {
    const ctx = canvas.getContext('2d');

    // ──────────────────────────────────────────────────────────────
    // Hi-DPI + zoom-aware canvas setup
    //
    // Before this fix the canvas was set up with the raw CSS pixel
    // dimensions of the image, which caused two compounding quality
    // issues:
    //
    //  1. On Retina displays (DPR ≥ 2) every drawn pixel was
    //     upsampled by the browser to 4-9 physical screen pixels,
    //     which blurred strokes and text.
    //  2. Smart Zoom scales the canvas with CSS `transform: scale()`
    //     — that multiplies every already-rasterised pixel by the
    //     zoom factor. Combined with DPR on Retina the effective
    //     upsample hit ~8x at 4x zoom, which is exactly the
    //     "pixelated text at crop zoom" symptom.
    //
    // Fix:
    //  • Read devicePixelRatio.
    //  • Detect whether the viewer is currently smart-zoomed and
    //    extract the scale factor from the image's inline transform.
    //  • Allocate the canvas backing store at
    //    `clientSize * DPR * zoomScale`, capped at 4× total density
    //    so large zooms on Retina don't explode RAM.
    //  • Keep the canvas CSS size at `clientSize` so the layout and
    //    the CSS transform keep working unchanged.
    //  • Pre-scale the 2d context so the draw code below can stay in
    //    CSS-pixel coordinates (12px font stays 12 CSS pixels, etc.)
    //    but render into the higher-density backing store.
    //  • Finally, divide every visual dimension (font size, stroke
    //    width, padding) by the zoomScale at draw time, because the
    //    CSS transform applied by Smart Zoom enlarges the already-
    //    rendered output. Without that division a 12px label would
    //    balloon to 12 * zoomScale on screen and overwhelm the cell.
    // ──────────────────────────────────────────────────────────────
    const geometry = getWmRenderedImageGeometry(img);
    const cssW = geometry.elementW;
    const cssH = geometry.elementH;
    if (cssW <= 0 || cssH <= 0) return;

    const dpr = Math.max(1, window.devicePixelRatio || 1);

    // Detect current Smart Zoom factor by inspecting the image's
    // inline transform. The transform is set by applySmartZoom as
    // `scale(${scale.toFixed(3)}) translate(...)`. When no zoom is
    // active the transform is empty and zoomScale stays at 1.
    let zoomScale = 1;
    const viewer = img.closest('.wm-image-viewer');
    if (viewer && viewer.classList.contains('wm-image-viewer--zoomed')) {
        const tf = img.style.transform || '';
        const m = tf.match(/scale\(([0-9.]+)\)/);
        if (m) {
            const parsed = parseFloat(m[1]);
            if (Number.isFinite(parsed) && parsed > 0) zoomScale = parsed;
        }
    }

    // Cap effective backing density at 4× so a 5x zoom on a Retina
    // display doesn't allocate a 100-megapixel canvas. 4× is enough
    // oversampling to keep strokes and text crisp at any practical
    // viewport size.
    const MAX_DENSITY = 4;
    const density = Math.min(dpr * zoomScale, MAX_DENSITY);

    canvas.width = Math.round(cssW * density);
    canvas.height = Math.round(cssH * density);
    canvas.style.left = (img.offsetLeft || 0) + 'px';
    canvas.style.top = (img.offsetTop || 0) + 'px';
    canvas.style.width = cssW + 'px';
    canvas.style.height = cssH + 'px';

    // Reset any prior transform, then scale so (density) backing px
    // = 1 CSS px. Draw code below can now pretend it's drawing at
    // CSS pixel resolution.
    ctx.setTransform(1, 0, 0, 1, 0, 0);
    ctx.scale(density, density);
    ctx.clearRect(0, 0, cssW, cssH);

    // Quality hints — not all browsers honour these on every pass,
    // but they're cheap and nudge stroke / text rasterisation toward
    // the sharper end when honoured.
    ctx.imageSmoothingEnabled = true;
    ctx.imageSmoothingQuality = 'high';

    // Scale factors (bbox coords are normalized 0-1). Now in CSS px,
    // anchored to the rendered bitmap inside the image element.
    const scaleX = geometry.contentW;
    const scaleY = geometry.contentH;

    // Visual dimensions compensate for Smart Zoom's CSS transform so
    // the label and stroke look the same size on screen regardless
    // of zoom level. On zoomScale=1 (no zoom) these collapse to the
    // legacy values.
    const inv = 1 / zoomScale;
    const fontPx = 12 * inv;
    const labelHeight = 18 * inv;
    const labelPadX = 4 * inv;
    const labelPadY = 2 * inv;
    const strokeCurrent = 1 * inv;
    const strokeOther = 0.75 * inv;

    // Collect CSS-pixel rects keyed by detection id so the click handler
    // below can hit-test without recomputing. Stored on the canvas DOM
    // node; replaced on every draw.
    const hitTestBoxes = [];

    const interactiveLabels = viewer?.dataset.interactiveLabels === 'true';
    boxes.forEach((box, idx) => {
        if (!box.x && !box.y && !box.w && !box.h) return; // Skip empty boxes

        // Calculate pixel coordinates
        const x = geometry.contentX + box.x * scaleX;
        const y = geometry.contentY + box.y * scaleY;
        const w = box.w * scaleX;
        const h = box.h * scaleY;

        if (box.id !== undefined && box.id !== null) {
            hitTestBoxes.push({
                cssX: x, cssY: y, cssW: w, cssH: h,
                area: w * h,
                id: box.id,
                bbox: { x: box.x, y: box.y, w: box.w, h: box.h, name: box.name, id: box.id },
                isCurrent: !!box.isCurrent
            });
        }

        // Prefer the species-colour slot when present so every frame of
        // the same species shares one bbox stroke colour.
        const color = resolveBboxColour(box, idx);

        // Draw rectangle
        ctx.strokeStyle = color;
        ctx.lineWidth = box.isCurrent ? strokeCurrent : strokeOther;
        ctx.strokeRect(x, y, w, h);

        // Responsive label: shrink the text by step rather than the
        // font. On narrow viewports start at the abbreviated level so
        // labels never dominate touch.
        const fullLabel = box.name || 'Detection';
        ctx.font = 'bold ' + fontPx + 'px system-ui, -apple-system, sans-serif';
        const labelMaxWidth = Math.max(0, w - labelPadX * 2);
        const isNarrowViewport = window.innerWidth < 640;
        const startingLabel = isNarrowViewport && fullLabel.length > 4
            ? fullLabel.slice(0, 4) + '.'
            : fullLabel;
        const label = truncateBboxLabel(startingLabel, labelMaxWidth, ctx);

        if (label && !interactiveLabels) {
            const textMetrics = ctx.measureText(label);
            const labelWidth = textMetrics.width + labelPadX * 2;

            // Position label above box, or below if too close to top
            let labelY = y - labelHeight - labelPadY;
            if (labelY < 0) labelY = y + h + labelPadY;

            ctx.fillStyle = color;
            ctx.fillRect(x, labelY, labelWidth, labelHeight);

            // Yellow (slot 6) has insufficient contrast against the
            // black default text fill. Switch to white-on-black for
            // that one slot. Every other slot keeps the legacy
            // black-on-fill treatment.
            ctx.fillStyle = '#000';
            // Baseline offset tracks the label height so the text
            // still sits vertically centred inside the scaled label
            // box. 13/18 ≈ 0.72.
            ctx.fillText(label, x + labelPadX, labelY + labelHeight * (13 / 18));
        }
    });

    // Expose CSS-pixel rects so the canvas click handler can hit-test
    // against the just-drawn boxes. Sorted by area ascending so
    // overlapping companions resolve foreground-first.
    canvas._hitTestBoxes = hitTestBoxes.slice().sort(function (a, b) {
        return a.area - b.area;
    });
    _renderInteractiveBboxLabels(img, boxes, geometry);
}

// Re-draw boxes on window resize
window.addEventListener('resize', function () {
    const openModal = document.querySelector('.gallery-modal.show');
    if (!openModal) return;

    const canvas = openModal.querySelector('.bbox-overlay');
    if (!canvas || canvas.style.display === 'none') return;

    const btn = openModal.querySelector('.bbox-toggle.active');
    if (btn) {
        redrawBboxOverlay(btn);
    }
});

/* =========================================
   Hover Bounding Box Preview
   ========================================= */

/**
 * Show bounding box overlay when hovering over a detection card
 */
function showHoverBbox(cardEl) {
    const modal = cardEl.closest('.modal');
    if (!modal) return;

    // Add visual highlight to card
    cardEl.style.background = 'rgba(13, 110, 253, 0.1)';
    cardEl.style.borderColor = '#0d6efd';

    const container = modal.querySelector('.modal-image-viewer');
    const canvas = container?.querySelector('.bbox-overlay');
    const img = container?.querySelector('.bbox-base-image');

    if (!canvas || !img) return;

    // Get bbox data from card
    const x = parseFloat(cardEl.dataset.bboxX) || 0;
    const y = parseFloat(cardEl.dataset.bboxY) || 0;
    const w = parseFloat(cardEl.dataset.bboxW) || 0;
    const h = parseFloat(cardEl.dataset.bboxH) || 0;
    const name = cardEl.dataset.bboxName || 'Detection';

    if (!w && !h) return; // No valid bbox

    // Show canvas and draw single bbox
    canvas.style.display = 'block';

    const box = { x, y, w, h, name, isCurrent: true };
    drawBoundingBoxes(canvas, img, [box], null);
}

/**
 * Hide bounding box overlay when mouse leaves detection card
 */
function hideHoverBbox(cardEl) {
    const modal = cardEl.closest('.modal');
    if (!modal) return;

    // Remove visual highlight from card
    cardEl.style.background = '';
    cardEl.style.borderColor = '';

    const container = modal.querySelector('.modal-image-viewer');
    const canvas = container?.querySelector('.bbox-overlay');

    if (!canvas) return;

    // Check if the "Boxes" toggle is active - if so, don't hide
    const btn = modal.querySelector('.bbox-toggle.active');
    if (btn) {
        // Redraw all boxes instead of hiding
        toggleBboxOverlay(btn);
        canvas.style.display = 'block';
        return;
    }

    // Hide canvas
    canvas.style.display = 'none';
}

/* =========================================
   Smart Zoom - Auto-zoom to Bird BBox
   ========================================= */

/**
 * Initialize smart zoom on image load.
 * Reads bbox data from the parent .wm-image-viewer container.
 * If bbox exists and is valid, auto-zooms to that region.
 */
function resetSmartZoomViewer(viewer, img) {
    if (!viewer || !img) return;
    viewer.classList.remove('wm-image-viewer--zoomed');
    img.style.transform = '';
    img.style.transformOrigin = '';

    const canvas = viewer.querySelector('.bbox-overlay');
    if (canvas) {
        canvas.style.transform = '';
        canvas.style.transformOrigin = '';
    }
    const labelLayer = viewer.querySelector('.wm-bbox-label-layer');
    if (labelLayer) {
        labelLayer.style.transform = '';
        labelLayer.style.transformOrigin = '';
    }
}

function getSmartZoomViewerState(viewer) {
    if (!viewer) {
        return { hasBbox: false, bx: NaN, by: NaN, bw: NaN, bh: NaN };
    }
    const bx = parseFloat(viewer.dataset.bboxX);
    const by = parseFloat(viewer.dataset.bboxY);
    const bw = parseFloat(viewer.dataset.bboxW);
    const bh = parseFloat(viewer.dataset.bboxH);
    const hasBbox = !isNaN(bx) && !isNaN(by) && !isNaN(bw) && !isNaN(bh) && bw > 0 && bh > 0;
    return { hasBbox, bx, by, bw, bh };
}

function applySmartZoomPreferenceToScope(scope) {
    if (!scope || !scope.querySelectorAll) return;
    const prefs = getViewerPrefKeys(scope);
    const storedPref = localStorage.getItem(prefs.zoom);
    const viewerHosts = Array.from(scope.querySelectorAll('.wm-toolbox-host')).filter(function (host) {
        return host.querySelector('.wm-image-viewer');
    });

    viewerHosts.forEach(function (host) {
        const viewer = host.querySelector('.wm-image-viewer');
        const img = host.querySelector('.wm-image-viewer__img');
        const zoomBtn = resolveViewerToolButton(host, scope, '.smart-zoom-toggle');
        if (!viewer || !img || !zoomBtn) return;

        const state = getSmartZoomViewerState(viewer);
        if (!state.hasBbox) {
            resetSmartZoomViewer(viewer, img);
            zoomBtn.style.display = 'none';
            return;
        }

        zoomBtn.style.display = '';
        if (storedPref === 'full') {
            resetSmartZoomViewer(viewer, img);
            applySmartZoomToggleState(zoomBtn, false, true);
        } else {
            applySmartZoom(viewer, img, state.bx, state.by, state.bw, state.bh);
            applySmartZoomToggleState(zoomBtn, true, true);
        }
    });
}

function initSmartZoom(img) {
    const viewer = img.closest('.wm-image-viewer');
    if (!viewer) return;
    const scope = getViewerScope(viewer);
    const host = resolveViewerHost(scope, viewer);
    const prefs = getViewerPrefKeys(scope);
    const zoomBtn = resolveViewerToolButton(host, scope, '.smart-zoom-toggle');
    const state = getSmartZoomViewerState(viewer);

    // Only zoom if we have valid bbox data
    if (!state.hasBbox) {
        // No bbox → hide zoom button
        if (zoomBtn) zoomBtn.style.display = 'none';
        return;
    }
    if (zoomBtn) zoomBtn.style.display = '';

    // Respect stored zoom preference: if user chose 'full', skip auto-zoom
    if (localStorage.getItem(prefs.zoom) !== 'full' && localStorage.getItem(prefs.zoom) !== 'zoom') {
        localStorage.setItem(prefs.zoom, 'zoom');
    }
    const storedPref = localStorage.getItem(prefs.zoom);
    if (storedPref === 'full') {
        // Ensure full-image state
        resetSmartZoomViewer(viewer, img);
        if (zoomBtn) {
            applySmartZoomToggleState(zoomBtn, false, true);
        }
        return;
    }

    // Default behavior (or storedPref === 'zoom'): auto-zoom to bbox
    applySmartZoom(viewer, img, state.bx, state.by, state.bw, state.bh);
    if (zoomBtn) applySmartZoomToggleState(zoomBtn, true, true);
}

/**
 * Apply CSS transform to zoom into the bbox region.
 * Replicates server-side CropService.create_thumbnail_crop() logic:
 * - Square side = max(bbox_w, bbox_h) * (1 + expansion)
 * - Centered on bbox center
 * - Edge-shift clamping (shift instead of clip at edges)
 *
 * Uses transform-origin: 0 0 with scale() + translate() to correctly
 * pan and zoom so the crop region fills the visible container.
 *
 * bbox values are fractional (0-1) relative to image dimensions.
 * Expansion is 80% (larger than server 50%) to show more context.
 */
function applySmartZoom(viewer, img, bx, by, bw, bh) {
    // Match CropService logic: square side = max(w,h) * (1 + expansion)
    const EXPANSION = 0.80; // 80% expansion for comfortable zoom level
    const side = Math.max(bw, bh) * (1 + EXPANSION);

    if (side >= 0.80) {
        // Bird already fills most of the frame, no zoom needed
        viewer.classList.remove('wm-image-viewer--zoomed');
        img.style.transform = '';
        img.style.transformOrigin = '';
        return;
    }

    // Center of bbox (fractional)
    let cx = bx + bw / 2;
    let cy = by + bh / 2;

    // Compute square crop region (fractional 0-1)
    let sqX1 = cx - side / 2;
    let sqY1 = cy - side / 2;
    let sqX2 = sqX1 + side;
    let sqY2 = sqY1 + side;

    // Edge-shift clamping (same as CropService)
    if (sqX1 < 0) { sqX2 -= sqX1; sqX1 = 0; }
    if (sqY1 < 0) { sqY2 -= sqY1; sqY1 = 0; }
    if (sqX2 > 1) { sqX1 -= (sqX2 - 1); }
    if (sqY2 > 1) { sqY1 -= (sqY2 - 1); }
    sqX1 = Math.max(0, sqX1);
    sqY1 = Math.max(0, sqY1);

    // Scale factor: how much to zoom in
    const scale = 1 / side;

    // Use transform-origin: 0 0 with scale + translate.
    // CSS transforms apply right-to-left:
    //   1. translate: moves image so crop top-left (sqX1, sqY1) is at (0, 0)
    //   2. scale: zooms from (0, 0), making the crop fill the entire container
    const tx = -(sqX1 * 100);  // percentage of element width
    const ty = -(sqY1 * 100);  // percentage of element height

    const transformCSS = `scale(${scale.toFixed(3)}) translate(${tx.toFixed(2)}%, ${ty.toFixed(2)}%)`;
    img.style.transformOrigin = '0 0';
    img.style.transform = transformCSS;
    viewer.classList.add('wm-image-viewer--zoomed');

    // Sync bbox overlay canvas with the same transform so boxes stay aligned
    const canvas = viewer.querySelector('.bbox-overlay');
    if (canvas) {
        canvas.style.transformOrigin = '0 0';
        canvas.style.transform = transformCSS;
    }
    const labelLayer = viewer.querySelector('.wm-bbox-label-layer');
    if (labelLayer) {
        labelLayer.style.transformOrigin = '0 0';
        labelLayer.style.transform = '';
    }

}

/**
 * Reflect the current zoom state on either the direct Focus/Full segmented
 * control or a legacy `.smart-zoom-toggle` button.
 *
 * Contract:
 *   - aria-pressed mirrors the viewer's zoomed state
 *   - wm-toolbox__btn--toggled carries the pressed-state CSS hook
 *   - title is state-aware:
 *       "Zoom into bird"              — when the next click will zoom in
 *       "Show full image"             — when the next click will zoom out
 *       "No bounding box — zoom unavailable for this frame" — when the
 *         persisted intent is 'zoom' but the current viewer has no bbox
 *
 * `hasBbox` distinguishes "truly zoomable" (real bbox data on the
 * viewer) from "no bbox visible, button stays pressed as intent".
 */
function applySmartZoomToggleState(btn, isZoomed, hasBbox) {
    if (!btn) return;

    if (btn.classList.contains('wm-view-mode-toggle')) {
        btn.dataset.viewMode = isZoomed ? 'focus' : 'full';
        btn.querySelectorAll('[data-view-mode]').forEach(function (option) {
            const isActive = option.dataset.viewMode === (isZoomed ? 'zoom' : 'full');
            option.classList.toggle('is-active', isActive);
            option.setAttribute('aria-pressed', String(isActive));
        });
        return;
    }

    btn.classList.toggle('wm-toolbox__btn--toggled', isZoomed);
    btn.classList.toggle('active', isZoomed);
    btn.setAttribute('aria-pressed', String(isZoomed));
    btn.textContent = isZoomed ? '🖼 Full' : '🔍 Zoom';
    if (isZoomed && !hasBbox) {
        btn.title = 'No bounding box — zoom unavailable for this frame';
    } else if (isZoomed) {
        btn.title = 'Show full image';
    } else {
        btn.title = 'Zoom into bird';
    }
}

function safeSameOriginImagePath(rawUrl) {
    try {
        const parsed = new URL(rawUrl, window.location.origin);
        if (parsed.origin !== window.location.origin) return '';
        if (parsed.protocol !== 'http:' && parsed.protocol !== 'https:') return '';
        const pathname = parsed.pathname || '';
        if (pathname[0] !== '/') return '';
        if (!/^[A-Za-z0-9_\-./]+$/.test(pathname)) return '';
        return pathname + parsed.search + parsed.hash;
    } catch (e) {
        return '';
    }
}

function loadDeferredViewerImages(scope) {
    if (!scope || !scope.querySelectorAll) return;
    scope.querySelectorAll('.wm-image-viewer__img[data-deferred-src]').forEach(function (img) {
        const target = img.getAttribute('data-deferred-src');
        if (!target) return;
        const safeTarget = safeSameOriginImagePath(target);
        if (!safeTarget) return;
        // Re-assert the same-origin shape next to the .src assignment;
        // mirrors safeSameOriginImagePath's regex contract.
        if (safeTarget.charAt(0) !== '/'
            || !/^[A-Za-z0-9_\-./?&=#]+$/.test(safeTarget)) {
            return;
        }
        // Opening the view again is a fresh try for a photo that failed.
        const failed = img.complete && img.naturalWidth === 0;
        if (failed) {
            const viewer = img.closest('.wm-image-viewer');
            if (viewer) viewer.classList.remove('wm-image-viewer--failed');
            // WebKit sends no request when a failed image gets the same URL again.
            img.removeAttribute('src');
        }
        if (img.getAttribute('src') !== safeTarget) {
            img.src = safeTarget;
        }
    });
}

/**
 * Toggle between zoomed (bbox close-up) and full image view.
 */
function toggleSmartZoom(btn) {
    const scope = getViewerScope(btn);
    if (!scope) return;

    const prefs = getViewerPrefKeys(scope);
    const nextPref = localStorage.getItem(prefs.zoom) === 'zoom' ? 'full' : 'zoom';
    setSmartZoomMode(btn, nextPref);
}

/**
 * Select an explicit image-view mode from the direct Focus/Full control.
 */
function setSmartZoomMode(btn, mode) {
    const scope = getViewerScope(btn);
    if (!scope) return;

    const prefs = getViewerPrefKeys(scope);
    const nextPref = mode === 'full' ? 'full' : 'zoom';
    localStorage.setItem(prefs.zoom, nextPref);
    applySmartZoomPreferenceToScope(scope);

    // Redraw every active bbox overlay in the shared workbench after the
    // zoom preference changed so canvases stay aligned with their cells.
    scope.querySelectorAll('.bbox-toggle.active').forEach(function (bboxBtn) {
        requestAnimationFrame(function () { redrawBboxOverlay(bboxBtn); });
    });
}

document.addEventListener('show.bs.modal', function (event) {
    const modal = event.target;
    if (!modal.classList.contains('gallery-modal')) return;
    loadDeferredViewerImages(modal);
});

/* =========================================
   Lazy-load deferred images on viewport entry
   =========================================
   Used by review event grids that may contain hundreds of cells
   (e.g. flock-burst Passer events). Browser only fetches thumbs
   that scroll into view (± 200px buffer).
*/
const wmDeferredImageObserver = (typeof IntersectionObserver === 'function')
    ? new IntersectionObserver(function (entries, observer) {
        entries.forEach(function (entry) {
            if (!entry.isIntersecting) return;
            loadDeferredViewerImages(entry.target);
            observer.unobserve(entry.target);
        });
    }, { rootMargin: '200px 0px' })
    : null;

function observeDeferredViewers(scope) {
    if (!wmDeferredImageObserver || !scope || !scope.querySelectorAll) {
        // No IntersectionObserver — degrade to immediate load.
        if (scope) loadDeferredViewerImages(scope);
        return;
    }
    scope.querySelectorAll('.wm-image-viewer__img[data-deferred-src]').forEach(function (img) {
        const viewer = img.closest('.wm-image-viewer');
        if (viewer) wmDeferredImageObserver.observe(viewer);
    });
}
window.observeDeferredViewers = observeDeferredViewers;

// Reset zoom state when navigating between modals
document.addEventListener('shown.bs.modal', function (event) {
    const modal = event.target;
    if (!modal.classList.contains('gallery-modal')) return;

    // The img onload handler will take care of applying zoom
    // But if image is already cached, we may need to trigger manually
    const img = modal.querySelector('.wm-image-viewer__img');
    if (img && img.complete && img.naturalWidth > 0) {
        if (typeof initSmartZoom === 'function') initSmartZoom(img);
        if (typeof initBboxOverlay === 'function') initBboxOverlay(img);
    }
});

/* =========================================
   Image Viewer Init (replaces inline onload)
   ========================================= */

// Delegated load handler for modal image viewers
document.addEventListener('load', function (event) {
    const img = event.target;
    if (!img.classList || !img.classList.contains('wm-image-viewer__img')) return;
    const deferredSrc = img.getAttribute('data-deferred-src');
    const safeDeferredSrc = deferredSrc ? safeSameOriginImagePath(deferredSrc) : '';
    if (deferredSrc && img.getAttribute('src') !== safeDeferredSrc) return;
    if (deferredSrc) {
        const viewer = img.closest('.wm-image-viewer');
        if (viewer) viewer.classList.remove('wm-image-viewer--loading');
    }
    if (typeof initBboxOverlay === 'function') initBboxOverlay(img);
    if (typeof initSmartZoom === 'function') initSmartZoom(img);
}, true);

/* =========================================
   Delegated Sibling Card Handlers
   ========================================= */

// Delegated click handler for sibling-card data-action buttons
document.addEventListener('click', function (event) {
    const btn = event.target.closest('[data-action]');
    if (!btn) return;
    const card = btn.closest('.sibling-card');
    if (!card) return;

    const action = btn.dataset.action;
    const detectionId = parseInt(btn.dataset.detectionId, 10);

    if (action === 'change-species') {
        const currentSpecies = btn.dataset.currentSpecies || '';
        relabelDetection(event, detectionId, currentSpecies);
    } else if (action === 'move-trash') {
        deleteDetection(event, detectionId);
    }
});

// Delegated hover handlers for sibling-card bbox preview
document.addEventListener('mouseenter', function (event) {
    if (!(event.target instanceof Element)) return;
    const card = event.target.closest('.sibling-card');
    if (card && typeof showHoverBbox === 'function') showHoverBbox(card);
}, true);

document.addEventListener('mouseleave', function (event) {
    if (!(event.target instanceof Element)) return;
    const card = event.target.closest('.sibling-card');
    if (card && typeof hideHoverBbox === 'function') hideHoverBbox(card);
}, true);

/* =========================================
   Canvas-Click Active-Detection Switch (2026-05-23)

   On multi-bird frames, clicking a companion bbox on the overlay canvas
   switches it to the active detection: the modal's action buttons
   (Trash, Boxes, Zoom) and the smart-zoom target retarget the clicked
   detection. Sibling-strip chips dispatch the same event.
   ========================================= */

function _findHitDetection(canvas, evt) {
    const boxes = canvas._hitTestBoxes;
    if (!boxes || boxes.length === 0) return null;
    const rect = canvas.getBoundingClientRect();
    if (rect.width <= 0 || rect.height <= 0) return null;
    const cssX = (evt.clientX - rect.left) * (canvas.clientWidth / rect.width);
    const cssY = (evt.clientY - rect.top) * (canvas.clientHeight / rect.height);
    for (let i = 0; i < boxes.length; i++) {
        const b = boxes[i];
        if (cssX >= b.cssX && cssX <= b.cssX + b.cssW &&
            cssY >= b.cssY && cssY <= b.cssY + b.cssH) {
            return b;
        }
    }
    return null;
}

// Delegated click handler on bbox overlay canvases. Fires only when the
// canvas is visible and the modal has more than one detection.
document.addEventListener('click', function (event) {
    if (!(event.target instanceof Element)) return;
    const canvas = event.target.closest('.bbox-overlay');
    if (!canvas || canvas.style.display === 'none') return;

    const modal = canvas.closest('.gallery-modal');
    if (!modal) return;

    const container = canvas.closest('.modal-image-viewer');
    if (!container) return;

    // Single-detection modals: no switch path.
    let siblings = [];
    try { siblings = JSON.parse(container.dataset.siblings || '[]'); } catch (e) { /* ignore */ }
    if (!Array.isArray(siblings) || siblings.length <= 1) return;

    const hit = _findHitDetection(canvas, event);
    if (!hit) return;

    event.preventDefault();
    event.stopPropagation();

    // Resolve the matching sibling so we have full metadata (name, species).
    const sib = siblings.find(function (s) { return s.detection_id === hit.id; });
    if (!sib) return;

    modal.dispatchEvent(new CustomEvent('wmb:active-detection-change', {
        detail: {
            detectionId: hit.id,
            bbox: hit.bbox,
            sibling: sib
        },
        bubbles: false
    }));
});

// Cursor: when the cursor is over a drawn box on a multi-bird overlay,
// turn it into a pointer so the click affordance is discoverable.
document.addEventListener('mousemove', function (event) {
    if (!(event.target instanceof Element)) return;
    const canvas = event.target.closest('.bbox-overlay');
    if (!canvas || canvas.style.display === 'none') return;

    const boxes = canvas._hitTestBoxes;
    if (!boxes || boxes.length <= 1) {
        if (canvas.style.cursor) canvas.style.cursor = '';
        return;
    }
    const hit = _findHitDetection(canvas, event);
    canvas.style.cursor = hit && !hit.isCurrent ? 'pointer' : '';
});

// Central handler for the active-detection switch. Updates the modal's
// state to point at the new detection and redraws everything that
// reads it.
function _handleActiveDetectionChange(modal, detail) {
    const detectionId = detail.detectionId;
    const bbox = detail.bbox;
    const sib = detail.sibling;
    if (!detectionId || !bbox) return;

    // 1) Update .wm-image-viewer data-bbox-* so smart-zoom + auto-render
    //    pick up the new target. Keep data-siblings unchanged — the
    //    population of detections on this frame did not change.
    const viewer = modal.querySelector('.wm-image-viewer');
    if (viewer) {
        viewer.dataset.bboxX = String(bbox.x);
        viewer.dataset.bboxY = String(bbox.y);
        viewer.dataset.bboxW = String(bbox.w);
        viewer.dataset.bboxH = String(bbox.h);
        const img = viewer.querySelector('.wm-image-viewer__img');
        if (img) img.dataset.detectionId = String(detectionId);
    }

    // 2) Update bbox-toggle data so a subsequent toggle redraws against
    //    the new current detection.
    const bboxToggle = modal.querySelector('.bbox-toggle');
    if (bboxToggle) {
        bboxToggle.dataset.detectionId = String(detectionId);
        try {
            const cur = JSON.parse(bboxToggle.dataset.currentBbox || '{}');
            cur.x = bbox.x; cur.y = bbox.y; cur.w = bbox.w; cur.h = bbox.h;
            cur.id = detectionId; cur.name = sib && sib.common_name ? sib.common_name : (cur.name || 'Detection');
            bboxToggle.dataset.currentBbox = JSON.stringify(cur);
        } catch (e) { /* ignore */ }
    }

    // 3) Every object action in the image toolbox follows the selected box.
    // Viewer utilities in the header are intentionally detection-neutral,
    // apart from the bbox toggle updated above.
    const objectActions = modal.querySelectorAll(
        '.wm-modal__image .wm-toolbox [data-detection-id]'
    );
    objectActions.forEach(function (action) {
        action.dataset.detectionId = String(detectionId);
        if (sib && action.hasAttribute('data-current-species')) {
            action.dataset.currentSpecies = sib.species_key
                || sib.cls_class_name
                || sib.od_class_name
                || '';
        }
    });

    // 4) Redraw the canvas with the new current id so the stroke
    //    treatment updates.
    if (bboxToggle) {
        redrawBboxOverlay(bboxToggle);
    }

    // 5) Re-apply the stored view intent. In Focus mode this centres the
    //    newly active bird; in Full mode it keeps the complete frame visible.
    applySmartZoomPreferenceToScope(modal);

    // 6) Mark the active sibling-card in the strip (recovery read it).
    const cards = modal.querySelectorAll('.sibling-card');
    cards.forEach(function (card) {
        const id = parseInt(card.dataset.detectionId, 10);
        if (id === detectionId) {
            card.dataset.isCurrent = 'true';
        } else {
            delete card.dataset.isCurrent;
        }
    });
}

document.addEventListener('wmb:active-detection-change', function (event) {
    const modal = event.target.closest ? event.target.closest('.gallery-modal') : null;
    if (modal && event.detail) _handleActiveDetectionChange(modal, event.detail);
}, true);

// Click on a sibling-card body (outside the per-card action buttons)
// dispatches the same switch event so the chip-strip stays in sync
// with the canvas. The per-card action buttons (recovery removes them)
// still go through the existing delegated handler above.
document.addEventListener('click', function (event) {
    if (!(event.target instanceof Element)) return;
    if (event.target.closest('[data-action]')) return;
    const card = event.target.closest('.sibling-card');
    if (!card) return;
    const modal = card.closest('.gallery-modal');
    if (!modal) return;

    const detectionId = parseInt(card.dataset.detectionId, 10);
    if (!Number.isFinite(detectionId)) return;

    const bbox = {
        x: parseFloat(card.dataset.bboxX),
        y: parseFloat(card.dataset.bboxY),
        w: parseFloat(card.dataset.bboxW),
        h: parseFloat(card.dataset.bboxH),
        name: card.dataset.bboxName || 'Detection',
        id: detectionId
    };
    if (!Number.isFinite(bbox.x) || !Number.isFinite(bbox.w) || bbox.w <= 0) return;

    // Resolve sibling metadata from the viewer's data-siblings.
    let sib = null;
    const viewer = modal.querySelector('.wm-image-viewer');
    if (viewer) {
        try {
            const sibs = JSON.parse(viewer.dataset.siblings || '[]');
            sib = sibs.find(function (s) { return s.detection_id === detectionId; }) || null;
        } catch (e) { /* ignore */ }
    }

    modal.dispatchEvent(new CustomEvent('wmb:active-detection-change', {
        detail: { detectionId: detectionId, bbox: bbox, sibling: sib },
        bubbles: false
    }));
});

/* =========================================
   Maximize-Toggle

   The ⛶ button in the header action group toggles a .wm-modal--maximized
   modifier on the dialog root. Maximized = dialog fills the viewport
   edge-to-edge, header subtitle and sibling-strip hide, only the image
   + toolbox-in-image + small close button remain. State is per-modal-
   open; the next time the modal opens it starts non-maximized.
   ========================================= */

function toggleModalMaximize(btn) {
    if (!btn) return;
    const modal = btn.closest('.wm-modal');
    if (!modal) return;
    const wasMaximized = modal.classList.toggle('wm-modal--maximized');
    btn.setAttribute('aria-pressed', wasMaximized ? 'true' : 'false');
    btn.title = wasMaximized ? 'Restore (toggle)' : 'Maximize image (toggle)';

    // Bbox overlay needs a redraw because the image dimensions changed.
    // Defer one frame so the new layout settles before we re-rasterise.
    requestAnimationFrame(function () {
        const activeToggle = modal.querySelector('.bbox-toggle.active');
        if (activeToggle && typeof redrawBboxOverlay === 'function') {
            redrawBboxOverlay(activeToggle);
        }
    });
}

// Reset maximize-state on modal close so the next open is non-maximized.
document.addEventListener('hidden.bs.modal', function (event) {
    const modal = event.target;
    if (!modal || !modal.classList || !modal.classList.contains('wm-modal')) return;
    modal.classList.remove('wm-modal--maximized');
    const btn = modal.querySelector('.wm-modal__maximize-btn');
    if (btn) {
        btn.setAttribute('aria-pressed', 'false');
        btn.title = 'Maximize image (toggle)';
    }
});
