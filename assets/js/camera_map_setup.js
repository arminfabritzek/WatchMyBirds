/* Settings → Camera: take over a finished camera map from the inbox folder. */
(function () {
    'use strict';
    const box = document.getElementById('cameraMapSettings');
    if (!box) return;

    function element(tag, className, text) {
        const el = document.createElement(tag);
        if (className) el.className = className;
        if (text) el.textContent = text;
        return el;
    }

    function plural(count, word) {
        return count + ' ' + word + (count === 1 ? '' : 's');
    }

    function use(data, entry, button, message) {
        button.disabled = true;
        message.className = 'small text-muted mt-1';
        message.textContent = 'Checking whether the current camera view is on this map…';
        fetch('/api/v1/ptz-map/setups/use', {
            method: 'POST',
            headers: { 'Content-Type': 'application/json' },
            body: JSON.stringify({ camera_id: data.camera_id, name: entry.name })
        })
            .then(function (r) { return r.json(); })
            .then(function (result) {
                if (result.status !== 'success') throw new Error(result.message);
                if (window.wmToast) window.wmToast('Camera map is in use.', 'success', 4000);
                load();
            })
            .catch(function (error) {
                button.disabled = false;
                message.className = 'small text-danger mt-1';
                message.textContent = error.message || 'The camera map could not be taken over.';
            });
    }

    function row(data, entry) {
        const item = element('div', 'list-group-item');
        const line = element('div', 'd-flex justify-content-between align-items-center gap-2');
        const facts = element('div');
        facts.append(element('div', 'fw-bold', entry.name));
        facts.append(element('div', 'text-muted small', entry.problem_text
            || plural(entry.keyframes, 'view') + ', ' + plural(entry.places, 'place')
            + (entry.created_utc ? ', made ' + entry.created_utc.slice(0, 10) : '')));
        const message = element('div', 'small');
        message.setAttribute('role', 'status');
        line.append(facts);
        if (entry.in_use) {
            line.append(element('span', 'badge bg-success', 'In use'));
        } else if (!entry.problem_text) {
            const button = element('button', 'btn btn--secondary btn--sm', 'Use this map');
            button.type = 'button';
            button.addEventListener('click', function () { use(data, entry, button, message); });
            line.append(button);
        }
        item.append(line, message);
        return item;
    }

    function paint(data) {
        // Without a PTZ camera there is nothing a map could be used for.
        box.hidden = data.camera_id === null || data.camera_id === undefined;
        if (box.hidden) return;
        const list = element('div', 'list-group');
        data.waiting.forEach(function (entry) { list.append(row(data, entry)); });
        const state = data.problem_text
            || (data.in_use ? 'A map with ' + plural(data.in_use.keyframes, 'view') + ' is in use.'
                : 'No camera map yet.');
        const now = element('p', 'small text-muted mb-2', state);
        const hint = element('p', 'small text-muted mt-2 mb-0',
            'A map made on another computer can be copied to ptz_map/inbox in the output folder.');
        const create = element('a', 'btn btn--secondary btn--sm mb-2',
            data.in_use ? 'Create a new map' : 'Create camera map');
        create.href = '/camera-map/setup';
        const links = element('div', 'd-flex flex-wrap gap-2');
        if (data.in_use) {
            const open = element('a', 'btn btn--secondary btn--sm mb-2', 'Open the camera map');
            open.href = '/camera-map';
            links.append(open);
        }
        links.append(create);
        box.replaceChildren(element('strong', 'd-block mb-1', 'Camera map'), now, links, list, hint);
    }

    function load() {
        fetch('/api/v1/ptz-map/setups', { cache: 'no-store' })
            .then(function (r) { return r.ok ? r.json() : null; })
            .then(function (data) { if (data) paint(data); })
            .catch(function () { box.hidden = true; });
    }
    load();
})();
