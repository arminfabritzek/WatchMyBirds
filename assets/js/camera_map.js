/* The map on the camera page: draws where the camera looks and sends it to a tapped
   spot. camera_status.js asks for the status and sends. */
(function () {
    'use strict';
    const card = document.getElementById('cameraMap');
    const camera = window.wmCameraStatus;
    if (!card || !camera) return;

    const KEY_STEP = 0.02;
    const stateEl = document.getElementById('cameraMapState');
    const picture = document.getElementById('cameraMapPicture');
    const targetEl = document.getElementById('cameraMapTarget');
    const messageEl = document.getElementById('cameraMapMessage');
    const stopButton = document.getElementById('cameraMapStop');
    const homeButton = document.getElementById('cameraMapHome');
    const frameEls = [
        document.getElementById('cameraMapFrameEdge'),
        document.getElementById('cameraMapFrame'),
    ];
    let target = null;        // chosen spot, fractions of the picture
    let position = null;
    let lastDriveKey = null;
    let picker = null;        // while a place is drawn, a tap does not drive
    const listeners = [];

    function clock(iso) {
        const time = new Date(iso);
        return Number.isNaN(time.getTime()) ? ''
            : time.toLocaleTimeString([], { hour: '2-digit', minute: '2-digit' });
    }

    function setText(el, text) {
        // Unchanged text is not announced again by screen readers.
        if (el.textContent !== text) el.textContent = text;
    }

    function placeTarget(point) {
        target = point;
        targetEl.hidden = !point;
        if (!point) return;
        targetEl.style.left = (point.x * 100) + '%';
        targetEl.style.top = (point.y * 100) + '%';
    }

    function paint(status) {
        position = status.position;
        const points = (position.outline || [])
            .map(function (p) { return p[0].toFixed(5) + ',' + p[1].toFixed(5); })
            .join(' ');
        frameEls.forEach(function (el) {
            el.setAttribute('points', points);
            el.dataset.state = position.state;
        });
        setText(stateEl, position.state === 'known'
            ? 'Seen ' + clock(position.seen_at) : position.text);
        stateEl.dataset.state = position.state;

        const drive = status.drive;
        const active = !!(drive && drive.active);
        stopButton.disabled = !active;
        if (!drive) return;
        const key = drive.id + ':' + drive.text;
        if (key !== lastDriveKey) {
            // A finished drive found on page load is history, not news.
            if (active || lastDriveKey !== null) setText(messageEl, drive.text);
            lastDriveKey = key;
        }
        // While a bird is followed there is no target, and a chosen spot stays.
        if (active && drive.kind !== 'follow') {
            placeTarget(drive.target ? { x: drive.target[0], y: drive.target[1] } : null);
        } else if (document.activeElement !== picture) {
            placeTarget(null);
        }
    }

    camera.onStatus(function (status) {
        card.hidden = !status.available;
        if (!status.available) return;
        if (status.map.id !== card.dataset.mapId) {
            // Another map was taken over: its picture has another shape.
            window.location.reload();
            return;
        }
        paint(status);
        listeners.forEach(function (listener) { listener(status); });
    });

    /* Resolves to true when the request was accepted. */
    function send(action, body, method) {
        return camera.send(action, body, method).then(function (wrong) {
            if (!wrong) return true;
            placeTarget(null);
            setText(messageEl, wrong);
            return false;
        });
    }

    /* Stop has to be ready before the answer comes. */
    function drive(body) {
        setText(messageEl, 'Finding position…');
        stopButton.disabled = false;
        body.map_id = card.dataset.mapId;
        return send('go', body);
    }

    function goToTarget() {
        if (!target) return;
        if (picker) {
            picker(target);
            return;
        }
        drive({ x: target.x, y: target.y });
    }

    picture.addEventListener('click', function (event) {
        if (picker) return;
        const box = picture.getBoundingClientRect();
        placeTarget({
            x: (event.clientX - box.left) / box.width,
            y: (event.clientY - box.top) / box.height,
        });
        goToTarget();
    });

    function centreOfView() {
        const outline = position && position.outline;
        if (!outline || !outline.length) return { x: 0.5, y: 0.5 };
        const sum = outline.reduce(function (s, p) { return [s[0] + p[0], s[1] + p[1]]; }, [0, 0]);
        return { x: sum[0] / outline.length, y: sum[1] / outline.length };
    }

    picture.addEventListener('keydown', function (event) {
        const step = {
            ArrowLeft: [-KEY_STEP, 0], ArrowRight: [KEY_STEP, 0],
            ArrowUp: [0, -KEY_STEP], ArrowDown: [0, KEY_STEP],
        }[event.key];
        if (step) {
            event.preventDefault();
            const from = target || centreOfView();
            const ratio = picture.clientWidth / Math.max(1, picture.clientHeight);
            placeTarget({
                x: Math.min(1, Math.max(0, from.x + step[0])),
                y: Math.min(1, Math.max(0, from.y + step[1] * ratio)),
            });
        } else if (event.key === 'Enter') {
            event.preventDefault();
            goToTarget();
        } else if (event.key === 'Escape') {
            if (!stopButton.disabled) send('stop');
            placeTarget(null);
            if (picker) picker(null);
        }
    });

    stopButton.addEventListener('click', function () { send('stop'); });
    homeButton.addEventListener('click', function () {
        placeTarget(null);
        send('home');
    });

    // For camera_map_places.js, which loads after this file.
    window.wmCameraMap = {
        mapId: card.dataset.mapId,
        refresh: camera.refresh,
        send: send,
        drive: drive,
        say: function (text) { setText(messageEl, text); },
        onStatus: function (listener) { listeners.push(listener); },
        setPicker: function (pick) {
            picker = pick;
            placeTarget(null);
        },
    };

    camera.show(camera.initial);
})();
