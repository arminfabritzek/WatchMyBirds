/* False-alarm areas: spots where the owner often answered "No bird".
   Suggestions wait for a decision; nothing changes without one. */
(function () {
    'use strict';
    const card = document.getElementById('cameraMapBirds');
    const section = document.getElementById('mapAreas');
    if (!card || !section) return;

    const SVG = 'http://www.w3.org/2000/svg';
    const URL_BASE = '/api/v1/ptz-map/areas';
    const list = section.querySelector('ol');
    const message = document.getElementById('mapAreasMessage');
    const outlines = document.getElementById('mapAreaOutlines');
    const waiting = document.getElementById('mapAreasWaiting');
    const TITLES = { suggestion: 'Suggested', active: 'Active', paused: 'Paused', off: 'Off' };

    function count(value, one, many) {
        return value.toLocaleString() + ' ' + (value === 1 ? one : many);
    }

    function facts(area, state) {
        if (state === 'suggestion') {
            return count(area.no_bird, 'answer', 'answers') + ' "No bird" on ' + count(area.days, 'day', 'days')
                + (area.birds ? ', ' + area.birds + ' with a bird' : '') + '.'
                + (area.unanswered ? ' ' + count(area.unanswered, 'photo', 'photos')
                    + ' without your answer ' + (area.unanswered === 1 ? 'counts as a bird.' : 'count as birds.') : '')
                + ' Check every new photo here first?';
        }
        const since = new Date(area.changed_at).toLocaleDateString();
        const sent = count(area.hits, 'photo', 'photos') + ' sent to Review';
        if (state === 'paused') return 'Since ' + since + ', because you confirmed a bird here. ' + sent + ' so far.';
        if (state === 'off') return 'Since ' + since + '. New photos here are treated like any other.';
        return 'Since ' + since + '. ' + sent + '.'
            + (area.stale ? ' No false alarm confirmed here for half a year. You can probably switch it off.' : '');
    }

    function button(text, label, path, body) {
        const el = document.createElement('button');
        el.type = 'button';
        el.className = 'btn btn--secondary';
        el.textContent = text;
        el.setAttribute('aria-label', label);
        el.addEventListener('click', function () { change(path, body); });
        return el;
    }

    function outline(area, state, name) {
        ['edge', state].forEach(function (kind) {
            const ellipse = document.createElementNS(SVG, 'ellipse');
            ellipse.setAttribute('class', 'map-area map-area--' + kind);
            ellipse.setAttribute('cx', area.x);
            ellipse.setAttribute('cy', area.y);
            ellipse.setAttribute('rx', area.radius_x);
            ellipse.setAttribute('ry', area.radius_y);
            outlines.append(ellipse);
        });
        const mark = document.createElement('span');
        mark.className = 'map-area__name';
        mark.textContent = name;
        mark.style.left = (area.x * 100) + '%';
        mark.style.top = ((area.y - area.radius_y) * 100) + '%';
        outlines.parentElement.append(mark);
    }

    function row(area, state, name) {
        const item = document.createElement('li');
        item.className = 'map-area__row';
        if (area.thumbnail) {
            const image = document.createElement('img');
            image.className = 'map-area__photo';
            image.src = area.thumbnail;
            image.alt = '';
            image.loading = 'lazy';
            image.addEventListener('error', function () { image.remove(); });
            item.append(image);
        }
        const text = document.createElement('div');
        const title = document.createElement('strong');
        title.textContent = name + ' · ' + TITLES[state];
        const line = document.createElement('div');
        line.className = 'camera-map__facts';
        line.textContent = facts(area, state);
        text.append(title, line);
        const actions = document.createElement('span');
        actions.className = 'map-area__actions';
        if (state === 'suggestion') {
            const path = '/suggestions/' + area.key;
            actions.append(
                button('Check here', 'Check every new photo in area ' + name, path, { accept: true }),
                button('No', 'Dismiss the suggestion for area ' + name, path, { accept: false }));
        } else {
            if (state !== 'active') {
                actions.append(button(state === 'paused' ? 'Resume' : 'Switch on',
                    'Switch area ' + name + ' on', '/' + area.id, { on: true }));
            }
            if (state !== 'off') {
                actions.append(button('Switch off', 'Switch area ' + name + ' off', '/' + area.id, { on: false }));
            }
        }
        item.append(text, actions);
        list.append(item);
        if (state !== 'off') outline(area, state, name);
    }

    function draw(result) {
        list.replaceChildren();
        outlines.replaceChildren();
        outlines.parentElement.querySelectorAll('.map-area__name').forEach(function (el) { el.remove(); });
        const suggestions = result.available ? result.suggestions : [];
        const areas = result.available ? result.areas : [];
        const order = ['paused', 'active', 'off'];
        const rows = suggestions.map(function (area) { return [area, 'suggestion']; }).concat(
            areas.slice().sort(function (a, b) { return order.indexOf(a.state) - order.indexOf(b.state); })
                .map(function (area) { return [area, area.state]; }));
        // An area keeps its number for good; suggestions have letters until then.
        rows.forEach(function (entry, index) {
            row(entry[0], entry[1], entry[0].id ? String(entry[0].id) : String.fromCharCode(65 + index % 26));
        });
        section.hidden = !rows.length;
        const open = rows.filter(function (entry) { return entry[1] === 'suggestion' || entry[1] === 'paused'; }).length;
        waiting.hidden = !open;
        waiting.textContent = count(open, 'question', 'questions') + ' for you';
    }

    function read(response) {
        return response.json().then(function (result) {
            if (!response.ok) throw new Error(result.message);
            return result;
        });
    }

    function change(path, body) {
        list.querySelectorAll('button').forEach(function (el) { el.disabled = true; });
        message.textContent = '';
        const token = document.querySelector('meta[name="csrf-token"]');
        fetch(URL_BASE + path, {
            method: 'POST',
            headers: { 'Content-Type': 'application/json', 'X-CSRF-Token': token ? token.content : '' },
            body: JSON.stringify(body),
        }).then(read).then(function (result) {
            draw(result);
            message.textContent = 'Saved.';
        }).catch(function (error) {
            const problem = error.message || 'This could not be saved. Try again.';
            load().then(function () { message.textContent = problem; });
        });
    }

    function load() {
        return fetch(URL_BASE, { cache: 'no-store' }).then(read).then(draw).catch(function () {
            section.hidden = false;
            message.textContent = 'False-alarm areas could not be loaded. Close and open this card to try again.';
        });
    }

    card.addEventListener('toggle', function () { if (card.open) load(); });
    if (card.open) load();
})();
