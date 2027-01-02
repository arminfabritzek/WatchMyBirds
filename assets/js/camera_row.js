/* The row below the live picture: Home, the saved places, and Stop while the camera
   drives. The filled button is the one where the camera is. */
(function () {
    'use strict';
    const camera = window.wmCameraStatus;
    const row = document.getElementById('cameraRow');
    if (!camera || !row) return;
    // Until 0.5.20 development versions had the map on Live, at these addresses.
    if (['#cameraMap', '#cameraMapBirds'].includes(window.location.hash)) {
        window.location.replace(row.querySelector('.camera-row__map').href + window.location.hash);
        return;
    }

    const HOME = '';
    const homeButton = row.querySelector('.camera-row__home');
    const placesEl = document.getElementById('cameraRowPlaces');
    const stopButton = document.getElementById('cameraRowStop');
    const stateEl = document.getElementById('cameraRowState');
    const wrapper = row.closest('.stream-wrapper');
    let drawn = null;
    let pressed = null;      // sent, and no answer yet
    let presses = 0;         // an answer to an older press says nothing about the newest
    let trouble = '';        // read aloud, and kept until something new is done
    let seenDrive = null;    // only a drive seen on its way is news when it ends
    let shownFor = null;     // the button last brought into sight

    function setText(el, text) {
        // Unchanged text is not announced again by screen readers.
        if (el.textContent !== text) el.textContent = text;
    }

    function buttons() {
        return [homeButton, ...placesEl.querySelectorAll('button')];
    }

    function placeButton(place) {
        const button = document.createElement('button');
        const name = document.createElement('span');
        name.textContent = place.name;
        button.type = 'button';
        button.className = 'btn btn--secondary camera-row__button';
        button.dataset.place = place.id;
        button.title = place.blocked_text || place.name;
        button.disabled = !!place.blocked;
        button.append(name);
        return button;
    }

    function drawPlaces(status) {
        // The place chosen as Home has its button already.
        const places = status.places.filter(function (p) { return p.id !== status.waiting_place; });
        const now = JSON.stringify(places.map(function (p) { return [p.id, p.name, p.blocked_text]; }));
        if (now === drawn) return;
        const first = drawn === null;
        drawn = now;
        if (first) return;  // as the page came
        const focused = placesEl.contains(document.activeElement) ? document.activeElement.dataset.place : null;
        const label = document.createElement('span');
        label.className = 'camera-row__label';
        label.textContent = 'Places';
        placesEl.replaceChildren(...(places.length ? [label] : []), ...places.map(placeButton));
        if (focused === null) return;
        (buttons().find(function (b) { return b.dataset.place === focused; }) || homeButton).focus();
    }

    function goalOf(status) {
        const drive = status.drive;
        if (pressed !== null) return pressed;
        if (!drive || !drive.active) return null;
        if (drive.to_home) return HOME;
        if (!drive.to_place) return null;
        return drive.to_place === status.waiting_place ? HOME : drive.to_place;
    }

    function paint(status) {
        row.hidden = !status.available;
        wrapper.classList.toggle('stream-wrapper--row', status.available);
        if (!status.available) return;
        drawPlaces(status);
        const drive = status.drive;
        const active = pressed !== null || !!(drive && drive.active);
        const goal = goalOf(status);
        const here = active && goal !== null ? null : (status.at_home ? HOME : status.at_place);
        let said = '';
        buttons().forEach(function (button) {
            const place = button.dataset.place;
            const name = button.textContent.replace('⌂', '').trim();
            if (place === goal) said = 'Driving to ' + name;
            else if (place === here) said = 'The camera is at ' + name;
            button.toggleAttribute('data-going', place === goal);
            if (place === here) button.setAttribute('aria-current', 'true');
            else button.removeAttribute('aria-current');
        });
        if (active) trouble = '';
        setText(stateEl, trouble || said);

        if (!active && document.activeElement === stopButton) homeButton.focus();
        stopButton.hidden = !active;
        bringIntoSight(goal !== null ? goal : here);
        if (drive && drive.active) {
            seenDrive = drive.id;
        } else if (drive && drive.id === seenDrive) {
            seenDrive = null;
            if (drive.failed) complain(drive.text);
        }
    }

    function complain(text) {
        if (!text) return;
        trouble = text;
        window.wmToast(text, 'error', 7000);
        setText(stateEl, text);  // the message above is not read aloud
    }

    /* A long row scrolls: on a phone all of it, below Home and Stop, else the places. */
    function bringIntoSight(place) {
        if (place === shownFor) return;
        shownFor = place;
        const button = placesEl.querySelector('[data-going], [aria-current]');
        if (!button) return;
        const whole = row.scrollWidth > row.clientWidth;
        const box = button.getBoundingClientRect();
        const from = whole ? homeButton.getBoundingClientRect().right : placesEl.getBoundingClientRect().left;
        const to = !whole ? placesEl.getBoundingClientRect().right
            : stopButton.hidden ? row.getBoundingClientRect().right : stopButton.getBoundingClientRect().left;
        const way = box.left < from ? box.left - from - 8 : box.right > to ? box.right - to + 8 : 0;
        if (way) (whole ? row : placesEl).scrollLeft += way;
    }

    function send(action) {
        const press = presses += 1;
        trouble = '';
        camera.refresh();
        camera.send(action).then(function (wrong) {
            if (press !== presses) return;
            pressed = null;
            camera.refresh();
            complain(wrong);
        });
    }

    row.addEventListener('click', function (event) {
        const button = event.target.closest('.camera-row__button');
        if (!button) return;
        const place = button.dataset.place;
        pressed = place;
        send(place === HOME ? 'home' : 'places/' + encodeURIComponent(place) + '/visit');
    });
    stopButton.addEventListener('click', function () { send('stop'); });

    camera.onStatus(paint);
    camera.show(camera.initial);
})();
