/* Places and patrol of the camera map: list, form, and drawing a rectangle. */
(function () {
    'use strict';
    const map = window.wmCameraMap;
    const form = document.getElementById('cameraMapForm');
    if (!map || !form) return;

    // A tap without a drag, and Enter on the keyboard, mean an area of this size.
    const TAP_AREA = 0.12;
    const HINT = 'Tap the map to turn the camera there.';
    const MOUSE_HINT = 'Click the map to turn the camera there, or drag a rectangle to zoom in.';
    const picture = document.getElementById('cameraMapPicture');
    const areaEl = document.getElementById('cameraMapArea');
    const marksEl = document.getElementById('cameraMapPlaceMarks');
    const listEl = document.getElementById('cameraMapPlaces');
    const addEl = document.getElementById('cameraMapAdd');
    const patrolSwitch = document.getElementById('cameraMapPatrol');
    const patrolText = document.getElementById('cameraMapPatrolText');
    const titleEl = document.getElementById('cameraMapFormTitle');
    const deleteButton = document.getElementById('cameraMapDelete');
    const fields = form.elements;
    let area = null;
    let editing = null;      // id of the place in the form; null for a new one
    let drawStart = null;
    let drawn = '';
    let closeUps = true;
    const zoomButton = document.getElementById('cameraMapZoom');
    // A rectangle needs two real sides; anything smaller is a click whose hand was not
    // quite still.
    const DRAG_PX = 12;
    const DRAG_SHARE = 0.01;
    let zoomStart = null;    // a drag with the mouse outside the drawing mode
    let dragEnded = false;   // the click that follows a drag is none

    function element(tag, className, text) {
        const el = document.createElement(tag);
        if (className) el.className = className;
        if (text) el.textContent = text;
        return el;
    }

    function hint() {
        return closeUps && window.matchMedia('(hover: hover) and (pointer: fine)').matches ? MOUSE_HINT : HINT;
    }

    function clock(seconds) {
        return new Date(seconds * 1000).toLocaleTimeString([], { hour: '2-digit', minute: '2-digit' });
    }

    function when(seconds) {
        const date = new Date(seconds * 1000);
        const today = date.toDateString() === new Date().toDateString();
        return (today ? '' : date.toLocaleDateString([], { day: 'numeric', month: 'short' }) + ' ') + clock(seconds);
    }

    function every(minutes) {
        if (minutes === null) return 'Only when I ask';
        if (minutes === 60) return 'Every hour';
        if (minutes === 1440) return 'Once a day';
        return minutes % 60 ? 'Every ' + minutes + ' minutes' : 'Every ' + minutes / 60 + ' hours';
    }

    function facts(place) {
        if (place.blocked_text) return place.blocked_text;
        const parts = [every(place.interval_min)];
        if (place.window && place.interval_min !== null) parts.push(place.window.join('–'));
        if (place.last_ok) parts.push('last there ' + when(place.last_ok));
        if (place.last_attempt && place.last_attempt - (place.last_ok || 0) > 1) parts.push('last visit missed it');
        return parts.join(' · ');
    }

    function row(place) {
        const item = element('li');
        const text = element('div');
        text.append(element('div', '', place.name), element('div', 'camera-map__facts', facts(place)));
        const go = element('button', 'btn btn--secondary', 'Go');
        go.type = 'button';
        go.disabled = !!place.blocked;
        go.setAttribute('aria-label', 'Go to ' + place.name);
        go.addEventListener('click', function () { map.send('places/' + place.id + '/visit'); });
        const edit = element('button', 'btn btn--secondary', 'Edit');
        edit.type = 'button';
        edit.setAttribute('aria-label', 'Edit ' + place.name);
        edit.addEventListener('click', function () { openForm(place); });
        item.append(text, go, edit);
        return item;
    }

    // ------------------------------------------------------------ Home
    const CURRENT_VIEW = ':current-view';  // no place can have this id
    const NOT_CHOSEN = ':not-chosen';
    const waitingSelect = document.getElementById('cameraMapWaiting');
    const homeHint = document.getElementById('cameraMapHomeHint');
    const homePresets = document.getElementById('cameraMapHomePresets');
    let waitingPlace = '';
    let waitingDrawn = '';

    function earlierHomes(numbers) {
        // Without a number nobody knows whose view it is, so nothing is to be deleted.
        if (!numbers.length) return 'There is no fast preset left for it.';
        const noticed = 'It can take about a day until this is noticed.';
        if (numbers.length === 1) {
            return `The camera’s fast preset ${numbers[0]} was stored for an earlier Home. `
                + `Look at it in the camera first, and delete it only if you do not need it. ${noticed}`;
        }
        return `The camera’s fast presets ${numbers.join(', ')} were stored for earlier Homes. `
            + `Look at them in the camera first, and delete one only if you do not need it. ${noticed}`;
    }

    function drawWaiting(status) {
        waitingPlace = status.home_chosen ? status.waiting_place || '' : NOT_CHOSEN;
        homeHint.hidden = status.home_chosen;
        const numbers = status.presets_of_earlier_homes;
        homePresets.hidden = !numbers;
        const text = 'This Home is reached by the map. ' + earlierHomes(numbers || []);
        if (homePresets.textContent !== text) homePresets.textContent = text;
        const now = JSON.stringify([waitingPlace, status.places.map(function (p) { return [p.id, p.name, p.blocked]; })]);
        // An open list must not change under the finger.
        if (now === waitingDrawn) return;
        waitingDrawn = now;
        const options = status.places.map(function (place) {
            const option = new Option(place.name, place.id);
            option.disabled = !!place.blocked;
            return option;
        });
        const none = new Option('Not chosen', NOT_CHOSEN);
        none.disabled = true;
        waitingSelect.replaceChildren(...(status.home_chosen ? [] : [none]),
            new Option('Wide view of the map', ''), ...options,
            new Option('Use the current view', CURRENT_VIEW));
        waitingSelect.value = waitingPlace;
    }

    waitingSelect.addEventListener('change', function () {
        const chosen = waitingSelect.value;
        const current = chosen === CURRENT_VIEW;
        if (current) map.say('Finding position…');
        map.send('waiting-place', current
            ? { current_view: true, map_id: map.mapId } : { place: chosen || null, map_id: map.mapId })
            .then(function (ok) {
                // Only what is saved is shown; the current view is still being saved.
                waitingSelect.value = waitingPlace;
                if (ok && !current) {
                    map.say('Saved. The camera goes there on its next way back. Press Home to go now.');
                }
            });
    });

    map.onStatus(function (status) {
        drawWaiting(status);
        const patrol = status.patrol;
        closeUps = status.close_ups;
        patrolSwitch.checked = patrol.enabled;
        const text = patrol.text.replace('{time}', patrol.next_at ? when(patrol.next_at) : 'later');
        if (patrolText.textContent !== text) patrolText.textContent = text;
        // Rebuilding would take the focus away from a button once per second.
        const now = JSON.stringify(status.places);
        if (now === drawn) return;
        const focused = listEl.contains(document.activeElement)
            ? document.activeElement.getAttribute('aria-label') : null;
        drawn = now;
        listEl.replaceChildren.apply(listEl, status.places.map(row));
        marksEl.replaceChildren.apply(marksEl, status.places.map(function (place) {
            const mark = element('span', 'camera-map__place');
            mark.style.left = (place.x * 100) + '%';
            mark.style.top = (place.y * 100) + '%';
            return mark;
        }));
        listEl.querySelectorAll('button').forEach(function (button) {
            if (focused && button.getAttribute('aria-label') === focused) button.focus();
        });
    });

    function choose(select, value, label) {
        // A setup from elsewhere may hold values the lists do not offer.
        const text = value === null ? '' : String(value);
        if (!Array.from(select.options).some(function (o) { return o.value === text; })) {
            select.add(new Option(label, text));
        }
        select.value = text;
    }

    function openForm(place) {
        editing = place ? place.id : null;
        titleEl.textContent = place ? 'Edit ' + place.name : (area ? 'New place in the drawn area' : 'New place: the view right now');
        fields.name.value = place ? place.name : '';
        fields.name.disabled = !!place;
        choose(fields.interval_min, place ? place.interval_min : 60, place ? every(place.interval_min) : '');
        choose(fields.dwell_s, place ? Math.round(place.dwell_s) : 60, place ? Math.round(place.dwell_s) + ' seconds' : '');
        fields.from.value = place && place.window ? place.window[0].padStart(5, '0') : '';
        fields.to.value = place && place.window ? place.window[1].padStart(5, '0') : '';
        deleteButton.hidden = !place;
        zoomButton.hidden = !!place || !area || !closeUps;
        deleteButton.textContent = 'Delete';
        addEl.hidden = true;
        form.hidden = false;
        (place ? fields.interval_min : fields.name).focus();
    }

    function closeForm() {
        form.hidden = true;
        addEl.hidden = false;
        editing = null;
        stopDrawing();
        showArea(null);
    }

    function showArea(rect) {
        area = rect;
        areaEl.hidden = !rect;
        if (!rect) return;
        areaEl.style.left = (rect[0] * 100) + '%';
        areaEl.style.top = (rect[1] * 100) + '%';
        areaEl.style.width = ((rect[2] - rect[0]) * 100) + '%';
        areaEl.style.height = ((rect[3] - rect[1]) * 100) + '%';
    }

    // ------------------------------------------------------------ drawing
    function clamp(value) { return Math.min(1, Math.max(0, value)); }

    function pointOf(event) {
        const box = picture.getBoundingClientRect();
        return [clamp((event.clientX - box.left) / box.width), clamp((event.clientY - box.top) / box.height)];
    }

    function between(a, b) {
        return [Math.min(a[0], b[0]), Math.min(a[1], b[1]), Math.max(a[0], b[0]), Math.max(a[1], b[1])];
    }

    function around(point) {
        const ratio = picture.clientWidth / Math.max(1, picture.clientHeight);
        const height = TAP_AREA * ratio * 9 / 16;
        return [clamp(point[0] - TAP_AREA / 2), clamp(point[1] - height / 2),
            clamp(point[0] + TAP_AREA / 2), clamp(point[1] + height / 2)];
    }

    function startDrawing() {
        picture.classList.add('is-drawing');
        map.setPicker(function (point) {
            if (!point) {
                closeForm();
                map.say(hint());
                return;
            }
            finishDrawing(around([point.x, point.y]));
        });
        map.say(closeUps
            ? 'Drag a rectangle on the map around the place. The camera zooms in until it fits.'
            : 'Drag a rectangle on the map around the place. This computer uses the widest view.');
        picture.focus();
    }

    function stopDrawing() {
        drawStart = null;
        picture.classList.remove('is-drawing');
        map.setPicker(null);
    }

    function finishDrawing(rect) {
        stopDrawing();
        showArea(rect);
        map.say('Give the place a name. The camera drives there to save it.');
        openForm(null);
    }

    picture.addEventListener('pointerdown', function (event) {
        if (!picture.classList.contains('is-drawing')) return;
        event.preventDefault();
        picture.setPointerCapture(event.pointerId);
        drawStart = pointOf(event);
    });
    picture.addEventListener('pointermove', function (event) {
        if (drawStart) showArea(between(drawStart, pointOf(event)));
    });
    picture.addEventListener('pointercancel', function () {
        drawStart = null;
        showArea(null);
    });
    picture.addEventListener('pointerup', function (event) {
        if (!drawStart) return;
        const end = pointOf(event);
        const rect = between(drawStart, end);
        const dragged = rect[2] - rect[0] > DRAG_SHARE && rect[3] - rect[1] > DRAG_SHARE;
        // The click that follows this event must not start a drive.
        window.setTimeout(function () { finishDrawing(dragged ? rect : around(end)); }, 0);
        drawStart = null;
    });

    // ------------------------------------------------ zooming in with the mouse
    // Only the mouse: a finger that drags scrolls the page, and has the button instead.
    function dragged(event) {
        const box = picture.getBoundingClientRect();
        const rect = between(zoomStart.point, pointOf(event));
        const wide = (rect[2] - rect[0]) * box.width;
        const high = (rect[3] - rect[1]) * box.height;
        const real = wide >= Math.max(DRAG_PX, DRAG_SHARE * box.width)
            && high >= Math.max(DRAG_PX, DRAG_SHARE * box.height);
        return real ? rect : null;
    }

    function endZoomDrag() {
        zoomStart = null;
        if (form.hidden) showArea(null);
    }

    picture.addEventListener('pointerdown', function (event) {
        dragEnded = false;
        zoomStart = null;
        if (event.pointerType !== 'mouse' || event.button !== 0) return;
        if (picture.classList.contains('is-drawing')) return;
        // With the form open a drag does nothing: it must not turn the camera either.
        zoomStart = { point: pointOf(event), idle: !form.hidden };
    });
    // On the document: the mouse may leave the picture before it is let go.
    document.addEventListener('pointermove', function (event) {
        if (!zoomStart || zoomStart.cancelled) return;
        if (!(event.buttons & 1)) {
            endZoomDrag();
            return;
        }
        if (!zoomStart.idle) showArea(dragged(event));
    });
    document.addEventListener('pointerup', function (event) {
        if (!zoomStart) return;
        if (zoomStart.cancelled) {
            endZoomDrag();
            dragEnded = true;
            window.setTimeout(function () { dragEnded = false; }, 0);
            return;
        }
        const rect = dragged(event);
        const idle = zoomStart.idle;
        endZoomDrag();
        if (!rect) return;
        dragEnded = true;
        window.setTimeout(function () { dragEnded = false; }, 0);
        if (!idle) map.drive({ area: rect });
    });
    document.addEventListener('pointercancel', function () { if (zoomStart) endZoomDrag(); });
    document.addEventListener('keydown', function (event) {
        if (zoomStart && event.key === 'Escape') {
            zoomStart.cancelled = true;  // letting go is no click either
            if (form.hidden) showArea(null);
        }
    });
    picture.addEventListener('click', function (event) {
        if (!dragEnded) return;
        dragEnded = false;
        event.stopImmediatePropagation();
    }, true);

    // ------------------------------------------------------------- buttons
    zoomButton.addEventListener('click', function () {
        const rect = area;
        closeForm();
        map.drive({ area: rect });
    });
    document.getElementById('cameraMapSaveView').addEventListener('click', function () {
        showArea(null);
        openForm(null);
    });
    document.getElementById('cameraMapDraw').addEventListener('click', startDrawing);
    document.getElementById('cameraMapCancel').addEventListener('click', function () {
        closeForm();
        map.say(hint());
    });
    deleteButton.addEventListener('click', function () {
        if (deleteButton.textContent === 'Delete') {
            deleteButton.textContent = 'Really delete?';
            return;
        }
        map.send('places/' + editing, {}, 'DELETE').then(function (ok) { if (ok) closeForm(); });
    });
    form.addEventListener('submit', function (event) {
        event.preventDefault();
        const body = {
            interval_min: fields.interval_min.value ? Number(fields.interval_min.value) : null,
            dwell_s: Number(fields.dwell_s.value),
            from: fields.from.value,
            to: fields.to.value,
        };
        if (!editing) {
            body.map_id = map.mapId;
            body.name = fields.name.value;
            if (area) body.area = area;
        }
        map.send(editing ? 'places/' + editing : 'places', body).then(function (ok) { if (ok) closeForm(); });
    });
    patrolSwitch.addEventListener('change', function () {
        map.send('patrol', { enabled: patrolSwitch.checked });
    });

    map.refresh();
    if (document.getElementById('cameraMapMessage').textContent === HINT) map.say(hint());
})();
