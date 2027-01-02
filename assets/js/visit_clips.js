/* Plays the clip of a visit in place of its photo, inside the detail view.
   Nothing is loaded before the first press. The photo stays underneath, so
   the view keeps its size and the boxes, which only fit the photo, are covered. */
(() => {
    'use strict';

    const SEEK_SECONDS = 5;
    // Main profile, the least any camera sends.
    const HEVC_TYPE = 'video/mp4; codecs="hvc1.1.6.L120.90"';

    const playerIn = modal => modal && modal.querySelector('.wm-clip-player');

    function setButton(modal, playing) {
        modal.querySelectorAll('.wm-bird-editor [data-action="play-clip"]').forEach(button => {
            button.setAttribute('aria-pressed', String(playing));
            button.textContent = playing ? 'Show photo' : '▶\uFE0E Play clip';
            button.title = playing ? 'Return to the photo' : 'Play the video of this visit';
        });
    }

    function stop(modal) {
        const player = playerIn(modal);
        if (!player) return;
        const video = player.querySelector('video');
        if (video) {
            video.pause();
            // Ends the download as well.
            video.removeAttribute('src');
            video.load();
        }
        player.remove();
        modal.classList.remove('is-playing-clip');
        setButton(modal, false);
    }

    function explain(player, button) {
        const note = document.createElement('div');
        note.className = 'wm-clip-player__note';
        note.setAttribute('role', 'alert');
        const text = document.createElement('p');
        text.textContent = button.dataset.clipCodec === 'hevc'
            ? 'This browser cannot play the camera\u2019s H.265 video. Download the clip or open it in another browser.'
            : 'The clip could not be played. It may have been deleted.';
        const link = document.createElement('a');
        link.className = 'btn btn--secondary btn--sm';
        link.href = button.dataset.clipUrl;
        link.download = '';
        link.textContent = 'Download clip';
        note.append(text, link);
        player.replaceChildren(note);
    }

    function start(modal, button) {
        const viewer = modal.querySelector('.wm-image-viewer');
        if (!viewer || playerIn(modal)) return;
        if (modal.querySelector('.is-editing')) {
            if (window.wmToast) window.wmToast('Save or cancel the box first.', 'info', 2500);
            return;
        }
        const player = document.createElement('div');
        player.className = 'wm-clip-player';
        const video = document.createElement('video');
        video.controls = true;
        video.playsInline = true;
        // Clips have no sound; muted lets every browser start them.
        video.muted = true;
        video.setAttribute('aria-label', 'Clip of this visit');
        player.append(video);
        viewer.append(player);
        modal.classList.add('is-playing-clip');
        setButton(modal, true);
        if (button.dataset.clipCodec === 'hevc' && !video.canPlayType(HEVC_TYPE)) {
            explain(player, button);
            return;
        }
        video.addEventListener('error', () => {
            if (player.isConnected && video.hasAttribute('src')) explain(player, button);
        });
        video.src = button.dataset.clipUrl;
        video.focus({preventScroll: true});
        video.play().catch(() => { /* The controls remain usable. */ });
    }

    function play(button) {
        const open = button.closest('.gallery-modal');
        if (open) {
            if (playerIn(open)) stop(open);
            else start(open, button);
            return;
        }
        const modal = document.querySelector(button.dataset.modalTarget);
        if (!modal || typeof bootstrap === 'undefined') return;
        modal.addEventListener('shown.bs.modal', () => start(modal, button), {once: true});
        bootstrap.Modal.getOrCreateInstance(modal).show();
    }

    async function remove(button) {
        if (!confirm('Delete this clip? Its photos stay.')) return;
        try {
            const response = await fetch('/api/v1/visit-clips/' + button.dataset.clipId, {method: 'DELETE'});
            if (isAuthRedirect(response)) {
                redirectToLogin();
                return;
            }
            if (!response.ok) throw new Error('HTTP ' + response.status);
        } catch (error) {
            console.error('Clip deletion failed:', error);
            if (window.wmToast) window.wmToast('The clip could not be deleted.', 'error', 3500);
            return;
        }
        stop(button.closest('.gallery-modal'));
        document.querySelectorAll('[data-clip-id="' + button.dataset.clipId + '"]').forEach(item => item.remove());
        if (window.wmToast) window.wmToast('Clip deleted.', 'success', 2500);
    }

    window.WmVisitClips = {play, remove};

    document.addEventListener('hide.bs.modal', event => stop(event.target));

    // Working on the photo needs the photo.
    document.addEventListener('click', event => {
        const control = event.target.closest(
            '.wm-bird-editor [data-editor-action]:not([data-editor-action="menu"]),'
            + '.wm-bird-editor [data-action="set-smart-zoom"],'
            + '.wm-bird-editor [data-action="toggle-bbox-overlay"]'
        );
        if (control) stop(control.closest('.gallery-modal'));
    }, true);
    document.addEventListener('change', event => {
        const select = event.target.closest('[data-editor-object-select]');
        if (select) stop(select.closest('.gallery-modal'));
    }, true);

    // The arrow keys change the photo; during playback they seek instead.
    document.addEventListener('keydown', event => {
        if (event.key !== 'ArrowLeft' && event.key !== 'ArrowRight') return;
        const player = playerIn(document.querySelector('.gallery-modal.show'));
        if (!player || event.target.closest('select, input, textarea')) return;
        event.preventDefault();
        event.stopImmediatePropagation();
        const video = player.querySelector('video');
        if (!video || !Number.isFinite(video.duration)) return;
        const step = event.key === 'ArrowLeft' ? -SEEK_SECONDS : SEEK_SECONDS;
        video.currentTime = Math.min(video.duration, Math.max(0, video.currentTime + step));
    }, true);
})();
