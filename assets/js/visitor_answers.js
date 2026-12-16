/* Visitor answers: Accept writes one visitor's quiz answer as the owner's own
 * answer through /api/labels/answer, so the shared Undo list records it like
 * any answer. One photo at a time, and only once its photo is shown; there is
 * no Accept all. Undo reloads the page (the shared default), which lists the
 * reopened photo's visitor answers again. A visitor's "Not …" note goes to
 * /api/review/quiz/not-species instead: the photo stays open, so other
 * answers on it keep waiting. */
(function () {
    'use strict';

    var root = document.querySelector('[data-visitor-answers]');
    if (!root) return;
    var count = root.querySelector('[data-visitor-count]');

    function itemOf(node) { return node.closest('[data-visitor-answer]'); }
    function statusOf(item) { return item.querySelector('[data-visitor-status]'); }

    function close(item, message) {
        item.classList.add('visitor-answers__item--accepted');
        item.querySelectorAll('input, button').forEach(function (control) { control.disabled = true; });
        statusOf(item).textContent = message;
        if (count) count.textContent = String(Math.max(0, Number(count.textContent) - 1));
    }

    function watchPhoto(img) {
        var button = itemOf(img).querySelector('.visitor-answers__accept');
        function ready() {
            if (img.naturalWidth > 0 && !itemOf(img).classList.contains('visitor-answers__item--accepted')) {
                button.disabled = false;
            }
        }
        img.addEventListener('load', ready);
        img.addEventListener('error', function () {
            var fallback = img.dataset.fallback;
            if (fallback && img.getAttribute('src') !== fallback) {
                img.src = fallback;
                return;
            }
            statusOf(itemOf(img)).textContent = 'Photo unavailable: answer this one in Review.';
        });
        if (img.complete) ready();
    }

    function accept(button) {
        var item = itemOf(button);
        var status = statusOf(item);
        var body = JSON.parse(button.dataset.accept);
        button.disabled = true;
        status.textContent = 'Saving…';
        var note = button.hasAttribute('data-not-species');
        if (window.wmUndo) {
            window.wmUndo.label(note ? '1 photo: ' + button.dataset.label + ' (visitor answer)'
                : '1 photo set to ' + button.dataset.label + ' (visitor answer)');
        }
        fetch(note ? '/api/review/quiz/not-species' : '/api/labels/answer', {
            method: 'POST',
            credentials: 'same-origin',
            headers: { 'Content-Type': 'application/json' },
            body: JSON.stringify(body)
        }).then(function (res) {
            return res.json().catch(function () { return {}; }).then(function (data) {
                if (res.status === 409) {
                    close(item, 'This photo was answered in the meantime.');
                    return;
                }
                if (!res.ok || data.status === 'error') throw new Error(data.message || 'HTTP ' + res.status);
                if (note) {
                    close(item, 'Accepted. The photo stays open in Review.');
                    return;
                }
                close(item, 'Accepted as your answer.');
                // Other visitors' answers on the same photo wait no longer.
                root.querySelectorAll('[data-visitor-answer][data-detection-id="' + item.dataset.detectionId + '"]')
                    .forEach(function (other) {
                        if (other !== item) close(other, 'This photo is answered now.');
                    });
            });
        }).catch(function () {
            button.disabled = false;
            status.textContent = 'Unable to accept. Please try again.';
        });
    }

    root.querySelectorAll('[data-visitor-photo]').forEach(watchPhoto);
    root.addEventListener('click', function (event) {
        var button = event.target.closest('.visitor-answers__accept');
        if (button) accept(button);
    });
})();
