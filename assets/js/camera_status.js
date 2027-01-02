/* What the camera map knows right now, for the page that shows it: the row on Live or
   the map on the camera page. Status requests read app state only; they send nothing
   to the camera. */
(function () {
    'use strict';
    const initial = document.getElementById('cameraStatusInitial');
    if (!initial) return;

    const FAST_POLL_MS = 1000;
    const DRIVE_POLL_MS = 500;  // what is shown travels with the camera
    const WATCH_POLL_MS = 2000; // a bird may take the camera, and Stop has to be ready
    // The camera stands, often for minutes. Another program or following without the map
    // may turn it at any time, and nobody tells this page.
    const REST_POLL_MS = 5000;
    const listeners = [];
    let timer = null;
    let soon = null;
    let loading = false;
    let sending = 0;
    let actions = 0;          // a status asked for before an action is outdated
    let latest = null;
    let driving = false;

    function isBusy(status) {
        const reason = status.position.reason;
        return reason === 'moving' || reason === 'waiting' || !!(status.drive && status.drive.active);
    }

    function pollDelay(status) {
        const drive = status.drive;
        if (!isBusy(status)) return status.follows_birds ? WATCH_POLL_MS : REST_POLL_MS;
        // The position is measured once per second while a bird is followed.
        if (!drive || !drive.active || drive.kind === 'follow') return FAST_POLL_MS;
        return drive.step === 'dwelling' ? REST_POLL_MS : DRIVE_POLL_MS;
    }

    function show(status) {
        latest = status;
        driving = !!(status.available && status.drive && status.drive.active);
        listeners.forEach(function (listener) { listener(status); });
        window.clearTimeout(timer);
        timer = null;
        if (status.available && !document.hidden) timer = window.setTimeout(load, pollDelay(status));
    }

    function load() {
        if (loading || sending || document.hidden) return;
        loading = true;
        const asked = actions;
        fetch('/api/v1/ptz-map/status', { cache: 'no-store' })
            .then(function (r) { return r.ok ? r.json() : null; })
            .then(function (status) {
                if (status && asked === actions) show(status);
                else if (!status) throw new Error('no status');
            })
            .catch(function () {
                // A lost answer must not end the watch over a running drive.
                if (driving) timer = window.setTimeout(load, 3 * FAST_POLL_MS);
            })
            .finally(function () {
                loading = false;
                if (asked !== actions) load();
            });
    }

    /* Resolves to '' when the request was accepted, else to what is wrong. */
    function send(action, body, method) {
        const asked = actions += 1;
        sending += 1;
        return fetch('/api/v1/ptz-map/' + action, {
            method: method || 'POST',
            headers: { 'Content-Type': 'application/json' },
            body: JSON.stringify(body || {}),
        })
            .then(function (r) {
                if (r.redirected && r.url.includes('/login')) {
                    window.redirectToLogin();
                    return null;
                }
                return r.json().catch(function () {
                    throw new Error(r.status === 403
                        ? 'Not sent: this page is too old. Reload it and try again.' : '');
                });
            })
            .finally(function () { sending -= 1; })
            .then(function (result) {
                if (!result) return '';
                if (result.status !== 'success') throw new Error(result.message);
                if (asked === actions) show(result);
                else load();  // the newest one may have been refused, and this one drives
                return '';
            })
            .catch(function (error) {
                load();
                return error.message || 'The camera could not be reached.';
            });
    }

    // The live picture asks for the PTZ status every 15 seconds and after a hidden
    // tab returns; this follows that rhythm.
    window.addEventListener('wmb:ptz-status', load);
    // Arrows, Aim and the home button of the live picture.
    window.addEventListener('wmb:camera-moved', function () {
        if (soon !== null) return;  // a held arrow says so again and again
        soon = window.setTimeout(function () { soon = null; load(); }, FAST_POLL_MS);
    });

    window.wmCameraStatus = {
        initial: JSON.parse(initial.textContent),
        send: send,
        show: show,
        load: load,
        refresh: function () { show(latest); },
        onStatus: function (listener) { listeners.push(listener); },
    };
})();
