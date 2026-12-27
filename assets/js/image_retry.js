/* A stored photo that fails to load is tried again a few times and then
   replaced by a clear placeholder. Loaded in <head>: "error" does not bubble
   and is not repeated, so the listener must exist before the first photo.
   Images with their own fallback opt out with data-no-retry. */
(function () {
    'use strict';

    const RETRY_DELAYS_MS = [2000, 5000, 15000];
    const PHOTO_PATHS = ['/uploads/derivatives/', '/uploads/originals/', '/api/review-thumb/'];
    // Inline, because the server may be the reason the photo is missing.
    const PLACEHOLDER = 'data:image/svg+xml,' + encodeURIComponent(
        '<svg xmlns="http://www.w3.org/2000/svg" width="512" height="512" viewBox="0 0 512 512">'
        + '<rect width="512" height="512" fill="#e6e9e7"/>'
        + '<g fill="none" stroke="#5c6b64" stroke-width="14" stroke-linecap="round" stroke-linejoin="round">'
        + '<rect x="156" y="136" width="200" height="150" rx="16"/><circle cx="212" cy="184" r="16"/>'
        + '<path d="M164 268l58-52 38 34 34-30 54 48M136 306L376 116"/></g>'
        + '<g fill="#46534d" font-family="system-ui,sans-serif" font-size="34" text-anchor="middle">'
        + '<text x="256" y="360">Photo could not</text><text x="256" y="402">be loaded</text></g></svg>'
    );
    const states = new WeakMap();

    function isPhoto(img) {
        return img instanceof HTMLImageElement && !!img.src && !('noRetry' in img.dataset)
            && new URL(img.src).origin === window.location.origin
            && PHOTO_PATHS.some(function (path) {
                return new URL(img.src).pathname.startsWith(path);
            });
    }

    function showFailed(img) {
        const viewer = img.closest('.wm-image-viewer');
        // The large view keeps its own area and says so in place of the spinner.
        if (viewer) viewer.classList.add('wm-image-viewer--failed');
        else img.src = PLACEHOLDER;
    }

    document.addEventListener('error', function (event) {
        const img = event.target;
        if (!isPhoto(img)) return;
        // The attribute, not img.src: other code compares it with the relative path.
        const src = img.getAttribute('src');
        let state = states.get(img);
        if (!state || state.src !== src) {
            if (state) clearTimeout(state.timer);
            state = { src: src, attempts: 0, timer: null };
            states.set(img, state);
        }
        if (state.attempts >= RETRY_DELAYS_MS.length) {
            states.delete(img);
            showFailed(img);
            return;
        }
        // Spread retries so a page full of failed photos does not come back at once.
        const delay = RETRY_DELAYS_MS[state.attempts] + Math.random() * 1000;
        state.attempts += 1;
        clearTimeout(state.timer);
        state.timer = setTimeout(function () {
            // Skip when the photo left the page or shows another image by now.
            if (!img.isConnected || img.getAttribute('src') !== src) return;
            // Reopening the large view may have started the next try already.
            if (!img.complete) return;
            // WebKit sends no request when a failed image gets the same URL again.
            img.removeAttribute('src');
            img.src = src;
        }, delay);
    }, true);

    document.addEventListener('load', function (event) {
        const img = event.target;
        if (!isPhoto(img)) return;
        const state = states.get(img);
        if (state) clearTimeout(state.timer);
        states.delete(img);
        const viewer = img.closest('.wm-image-viewer');
        if (viewer) viewer.classList.remove('wm-image-viewer--failed');
    }, true);
})();
