/* Camera map setup: live still picture and arrows to aim the camera. */
(function () {
    'use strict';
    const VIEW_MS = 1000;
    // Each move ends by itself after MOVE_MS, so a lost connection cannot leave
    // the camera turning; while a button is held, the next one overlaps it.
    const MOVE_MS = 300;
    const REPEAT_MS = 180;
    const SPEED = 0.5;

    const view = document.getElementById('mapBuildView');
    if (view) {
        const next = function () {
            window.setTimeout(function () {
                if (document.hidden) { next(); return; }
                view.src = '/camera-map/view.jpg?t=' + Date.now();
            }, VIEW_MS);
        };
        view.addEventListener('load', next);
        view.addEventListener('error', next);
        next();
    }

    document.querySelectorAll('form[data-confirm]').forEach(function (form) {
        form.addEventListener('submit', function (event) {
            if (!window.confirm(form.dataset.confirm)) event.preventDefault();
        });
    });

    const arrows = document.getElementById('mapBuildArrows');
    if (!arrows) return;
    const message = document.getElementById('mapBuildMessage');
    const base = '/api/v1/cameras/' + arrows.dataset.camera + '/ptz/';
    let timer = null;

    function send(button) {
        const body = { pan: 0, tilt: 0, zoom: 0, duration_ms: MOVE_MS };
        body[button.dataset.axis] = Number(button.dataset.dir) * SPEED;
        fetch(base + 'move', {
            method: 'POST',
            headers: { 'Content-Type': 'application/json' },
            body: JSON.stringify(body)
        })
            .then(function (r) {
                message.textContent = r.ok ? '' : 'The camera could not be moved.';
            })
            .catch(function () { message.textContent = 'WatchMyBirds does not answer.'; });
    }

    function release() {
        if (timer === null) return;
        window.clearInterval(timer);
        timer = null;
        fetch(base + 'stop', {
            method: 'POST',
            headers: { 'Content-Type': 'application/json' },
            body: JSON.stringify({ release: true })
        }).catch(function () { /* ends by itself */ });
    }

    arrows.addEventListener('pointerdown', function (event) {
        const button = event.target.closest('button');
        if (!button || event.button !== 0) return;
        release();
        send(button);
        timer = window.setInterval(function () { send(button); }, REPEAT_MS);
    });
    ['pointerup', 'pointercancel', 'blur'].forEach(function (name) {
        window.addEventListener(name, release);
    });
    arrows.addEventListener('pointerleave', release);
    document.addEventListener('visibilitychange', release);
    arrows.addEventListener('contextmenu', function (event) { event.preventDefault(); });
    // A keyboard press is one short move.
    arrows.addEventListener('click', function (event) {
        const button = event.target.closest('button');
        if (button && event.detail === 0) send(button);
    });
})();
