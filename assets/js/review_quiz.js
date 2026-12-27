/* Homepage Review quiz (owner only).
 *
 * Asks about one open Review series at a time. The answer is saved for the
 * shown photo first; then the series dialog offers the same answer for the
 * other open photos of that visit. A photo starts selected only where the
 * server found it clearly the answered species (``precheck_species``);
 * photos whose own likely species differs are marked. Nothing is
 * ever applied to the series without "Apply to N photos". Recent topics,
 * series and "Not sure" photos are kept in localStorage and sent along, so
 * the next question varies.
 */
(function () {
    'use strict';

    var root = document.getElementById('reviewQuiz');
    if (!root) return;

    var HISTORY_KEY = 'wmbQuizHistory';
    var VISIBLE_SERIES = 24;
    var MAX_TOPICS = 10;
    var MAX_SERIES = 3;
    var MAX_EXCLUDED = 500;

    var el = function (selector) { return root.querySelector(selector); };
    var photo = el('[data-quiz-photo]');
    var compare = el('[data-quiz-compare]');
    var zoomDialog = el('[data-quiz-zoom-dialog]');
    var zoomGrid = el('[data-quiz-zoom-grid]');
    var prompt = el('[data-quiz-prompt]');
    var options = el('[data-quiz-options]');
    var meta = el('[data-quiz-meta]');
    var neither = el('[data-quiz-neither]');
    var questionBox = el('[data-quiz-question]');
    var followup = el('[data-quiz-followup]');
    var followupPrompt = el('[data-quiz-followup-prompt]');
    var status = el('[data-quiz-status]');
    var dialog = el('[data-quiz-series]');
    var grid = el('[data-series-grid]');
    var more = el('[data-series-more]');
    var moreText = el('[data-series-more-text]');
    var showAll = el('[data-series-show-all]');
    var applyButton = el('[data-series-apply]');
    var seriesHint = el('[data-series-hint]');

    // Logged-out visitors answer one photo at a time; their answer is a note
    // for the station owner and changes nothing until the owner answers.
    var guest = root.hasAttribute('data-quiz-guest');
    var question = null;
    var busy = false;
    var series = null;

    function readHistory() {
        try {
            var raw = JSON.parse(window.localStorage.getItem(HISTORY_KEY) || '{}');
            return {
                topics: Array.isArray(raw.topics) ? raw.topics.slice(-MAX_TOPICS) : [],
                series: Array.isArray(raw.series) ? raw.series.slice(-MAX_SERIES) : [],
                exclude: Array.isArray(raw.exclude) ? raw.exclude.slice(-MAX_EXCLUDED) : []
            };
        } catch (error) {
            return { topics: [], series: [], exclude: [] };
        }
    }

    function writeHistory(history) {
        try {
            window.localStorage.setItem(HISTORY_KEY, JSON.stringify({
                topics: history.topics.slice(-MAX_TOPICS),
                series: history.series.slice(-MAX_SERIES),
                exclude: history.exclude.slice(-MAX_EXCLUDED)
            }));
        } catch (error) { /* the quiz still works, only with less variety */ }
    }

    function remember(current, skipped) {
        var history = readHistory();
        history.topics.push(current.topic);
        history.series.push(current.cover.detection_id);
        if (skipped) history.exclude.push(current.cover.detection_id);
        writeHistory(history);
    }

    function time(stamp) {
        var digits = String(stamp || '').replace(/[^0-9]/g, '');
        return digits.length >= 12 ? digits.slice(8, 10) + ':' + digits.slice(10, 12) : '';
    }

    function photos(count) {
        return count === 1 ? '1 photo' : count + ' photos';
    }

    function setStatus(text) {
        status.textContent = text || '';
    }

    function guestBody(payload) {
        if (payload.species_identity === 'corrected') return { answer: 'species', species_key: payload.species_key };
        if (payload.species_identity === 'unknown') return { answer: 'unknown' };
        if (payload.object_bird_presence === 'absent') return { answer: 'no_bird' };
        return null;
    }

    function guestAnswer(payload) {
        var body = guestBody(payload);
        if (!body) return;
        busy = true;
        var current = question;
        body.detection_id = current.cover.detection_id;
        setStatus('Sending…');
        fetch('/api/review/quiz/guest-answer', {
            method: 'POST',
            credentials: 'same-origin',
            headers: { 'Content-Type': 'application/json' },
            body: JSON.stringify(body)
        }).then(function (res) {
            busy = false;
            if (res.status === 429) {
                setStatus('Too many answers for now. Please try again later.');
                return;
            }
            if (!res.ok && res.status !== 409) {
                setStatus('Unable to send the answer.');
                return;
            }
            // Like Not sure, so this visitor is not asked the same photo again.
            remember(current, true);
            var thanks = res.ok
                ? 'Thank you! The station owner will check your answer.'
                : 'This photo was already answered.';
            load().then(function () { setStatus(thanks); });
        }).catch(function () {
            busy = false;
            setStatus('Unable to send the answer.');
        });
    }

    function postAnswer(body) {
        return fetch('/api/labels/answer', {
            method: 'POST',
            credentials: 'same-origin',
            headers: { 'Content-Type': 'application/json' },
            body: JSON.stringify(body)
        }).then(function (res) {
            return res.json().catch(function () { return {}; }).then(function (data) {
                if (!res.ok || data.status === 'error') {
                    var err = new Error(data.message || ('HTTP ' + res.status));
                    err.status = res.status;
                    throw err;
                }
                return data;
            });
        });
    }

    // Retention may have removed a favourite's file: then show the name only.
    function exampleImage(url, alt, onMissing) {
        var img = document.createElement('img');
        img.src = url;
        img.alt = alt;
        img.loading = 'lazy';
        img.dataset.noRetry = '';
        img.addEventListener('error', function () { onMissing(img); });
        return img;
    }

    function link(text, href) {
        var anchor = document.createElement('a');
        anchor.href = href;
        anchor.target = '_blank';
        anchor.rel = 'noopener noreferrer';
        anchor.textContent = text;
        return anchor;
    }

    /* Licensed reference photos name photographer and licence, both linked. */
    function creditLine(credit) {
        var line = document.createElement('p');
        line.className = 'review-quiz__credit';
        line.appendChild(document.createTextNode('Photo: '));
        line.appendChild(link(credit.artist, credit.source_url));
        line.appendChild(document.createTextNode(' · '));
        var license = credit.license_url
            ? link(credit.license, credit.license_url)
            : document.createElement('span');
        if (!credit.license_url) license.textContent = credit.license;
        license.className = 'review-quiz__license';
        line.appendChild(license);
        return line;
    }

    /* An example as large as the station photo: caption, zoomable image and,
     * for licensed photos, the credit line below (links never sit inside a
     * button). Without its file the figure is removed and the name remains. */
    function exampleFigure(option, caption) {
        var figure = document.createElement('figure');
        figure.className = 'review-quiz__figure';
        var label = document.createElement('figcaption');
        label.className = 'review-quiz__label';
        label.textContent = caption;
        var zoom = document.createElement('button');
        zoom.type = 'button';
        zoom.className = 'review-quiz__zoom';
        zoom.setAttribute('aria-label', 'Enlarge photos');
        zoom.appendChild(exampleImage(option.example.url, 'Example: ' + option.name, function () {
            figure.remove();
        }));
        zoom.addEventListener('click', openZoom);
        figure.appendChild(label);
        figure.appendChild(zoom);
        if (option.example.credit) figure.appendChild(creditLine(option.example.credit));
        return figure;
    }

    function optionButton(option) {
        var choice = document.createElement('div');
        choice.className = 'review-quiz__choice';
        if (option.example) choice.appendChild(exampleFigure(option, option.example.label));
        var button = document.createElement('button');
        button.type = 'button';
        button.className = 'review-quiz__option';
        button.dataset.species = option.species_key;
        button.textContent = option.name;
        button.addEventListener('click', function () {
            answer({ species_identity: 'corrected', species_key: option.species_key },
                'set to ' + option.name);
        });
        choice.appendChild(button);
        return choice;
    }

    function showZoom() {
        zoomGrid.dataset.count = String(zoomGrid.children.length);
        if (typeof zoomDialog.showModal !== 'function') return;
        zoomDialog.showModal();
        // Start at the photos, not at the first link further down.
        zoomDialog.querySelector('.review-quiz-zoom__actions .btn').focus({ preventScroll: true });
        zoomDialog.scrollTop = 0;
    }

    /* The zoom dialog repeats every photo of the question, large, with its
     * caption and credit, so the field marks can be compared. */
    function openZoom() {
        zoomGrid.textContent = '';
        compare.querySelectorAll('.review-quiz__figure').forEach(function (figure) {
            var img = figure.querySelector('img');
            if (!img || !img.getAttribute('src')) return;
            var large = document.createElement('figure');
            large.className = 'review-quiz-zoom__figure';
            var caption = document.createElement('figcaption');
            caption.className = 'review-quiz__label';
            caption.textContent = figure.querySelector('.review-quiz__label').textContent;
            var copy = document.createElement('img');
            copy.src = img.currentSrc || img.src;
            copy.alt = img.alt;
            large.appendChild(caption);
            large.appendChild(copy);
            var credit = figure.querySelector('.review-quiz__credit');
            if (credit) large.appendChild(credit.cloneNode(true));
            zoomGrid.appendChild(large);
        });
        showZoom();
    }

    /* One photo of the visit, large (crop, else thumbnail), with its own
     * selection, so a doubtful tile can be checked without guessing. */
    function openMemberZoom(member, box) {
        zoomGrid.textContent = '';
        var large = document.createElement('figure');
        large.className = 'review-quiz-zoom__figure';
        var caption = document.createElement('figcaption');
        caption.className = 'review-quiz__label';
        caption.textContent = 'Photo · ' + time(member.timestamp)
            + (otherSpecies(member) ? ' · Model: other species' : '');
        var img = document.createElement('img');
        img.src = member.photo_url || member.thumbnail_url;
        img.alt = 'Photo from ' + time(member.timestamp);
        img.addEventListener('error', function () {
            if (member.thumbnail_url && img.src.indexOf(member.thumbnail_url) === -1) img.src = member.thumbnail_url;
        }, { once: true });
        // A small crop is shown at most 1.5× its size, never blown up blurred.
        img.addEventListener('load', function () {
            img.style.maxWidth = Math.round(img.naturalWidth * 1.5) + 'px';
        });
        var include = document.createElement('label');
        include.className = 'review-quiz-zoom__include';
        var check = document.createElement('input');
        check.type = 'checkbox';
        check.checked = member.checked;
        check.addEventListener('change', function () {
            member.checked = check.checked;
            box.checked = check.checked;
            syncSeries();
        });
        include.appendChild(check);
        include.appendChild(document.createTextNode(' Include this photo'));
        large.appendChild(caption);
        large.appendChild(img);
        large.appendChild(include);
        zoomGrid.appendChild(large);
        showZoom();
    }

    /* The stored thumbnail shows at once, so the previous question's photo
     * never stays up; the larger crop replaces it once it has loaded. It
     * needs the original or the optimized frame: without either the route
     * answers 404 and the thumbnail stays. */
    function showStationPhoto(cover) {
        photo.src = cover.thumbnail_url || '/assets/static_placeholder.jpg';
        if (!cover.photo_url) return;
        var sharp = new Image();
        sharp.onload = function () {
            if (question && question.cover === cover) photo.src = sharp.src;
        };
        sharp.src = cover.photo_url;
    }

    function textButton(label, onClick) {
        var button = document.createElement('button');
        button.type = 'button';
        button.className = 'review-quiz__option review-quiz__option--text';
        button.textContent = label;
        button.addEventListener('click', onClick);
        return button;
    }

    function render(next) {
        question = next;
        followup.hidden = true;
        questionBox.hidden = false;
        setStatus('');
        showStationPhoto(next.cover);
        compare.querySelectorAll('.review-quiz__figure:not(.review-quiz__figure--own), .review-quiz__choice')
            .forEach(function (node) { node.remove(); });
        compare.dataset.kind = next.kind;
        var count = next.visit_photos || next.others.length + 1;
        meta.textContent = next.day + ' · ' + time(next.start) + '–' + time(next.end) + ' · ' + photos(count) + ' in this visit';
        options.textContent = '';
        if (next.kind === 'pair') {
            prompt.textContent = 'Which bird is this?';
            // Without any example picture the names sit below the photo like Yes / No.
            var pictured = next.options.some(function (option) { return option.example; });
            next.options.forEach(function (option) {
                (pictured ? compare : options).appendChild(optionButton(option));
            });
            neither.textContent = 'Neither';
            followupPrompt.textContent = 'What is it?';
        } else {
            var asked = next.options[0];
            prompt.textContent = 'Is this a ' + asked.name + '?';
            if (asked.example) {
                compare.appendChild(exampleFigure(asked, asked.example.label + ' · ' + asked.name));
            }
            // Yes and No look the same, so Yes is not the easy click.
            options.appendChild(textButton('Yes', function () {
                answer({ species_identity: 'corrected', species_key: asked.species_key },
                    'set to ' + asked.name);
            }));
            options.appendChild(textButton('No', function () { notSpecies(); }));
            neither.textContent = 'No';
            followupPrompt.textContent = 'What is it?';
        }
        neither.hidden = next.kind !== 'pair';
        root.hidden = false;
        root.setAttribute('aria-busy', 'false');
    }

    function load() {
        var history = readHistory();
        var url = new URL(root.dataset.quizUrl, window.location.href);
        if (history.topics.length) url.searchParams.set('recent', history.topics.join(','));
        if (history.series.length) url.searchParams.set('recent_series', history.series.join(','));
        if (history.exclude.length) url.searchParams.set('exclude', history.exclude.join(','));
        root.setAttribute('aria-busy', 'true');
        return fetch(url.toString(), { credentials: 'same-origin' })
            .then(function (res) { return res.ok ? res.json() : Promise.reject(new Error('HTTP ' + res.status)); })
            .then(function (data) {
                if (!data.question) {
                    question = null;
                    root.hidden = true;
                    return;
                }
                render(data.question);
            })
            .catch(function () {
                root.hidden = true;
            });
    }

    function openFollowup() {
        if (!question) return;
        questionBox.hidden = true;
        followup.hidden = false;
        el('[data-quiz-pick]').focus();
    }

    function closeFollowup() {
        followup.hidden = true;
        questionBox.hidden = false;
    }

    /* No / Neither: the photo is not the asked species, nothing more. It stays
     * open in Review; the quiz stops asking this visit about them. */
    function notSpecies() {
        if (busy || !question) return;
        busy = true;
        var current = question;
        var names = current.options.map(function (option) { return option.name; });
        var noted = 'Noted: not ' + names.join(' and not ') + '. The photo stays open in Review.';
        setStatus('Saving…');
        if (!guest && window.wmUndo) window.wmUndo.label('1 photo: not ' + names.join(', not '));
        fetch('/api/review/quiz/not-species', {
            method: 'POST',
            credentials: 'same-origin',
            headers: { 'Content-Type': 'application/json' },
            body: JSON.stringify({
                detection_id: current.cover.detection_id,
                species_keys: current.options.map(function (option) { return option.species_key; })
            })
        }).then(function (res) {
            busy = false;
            if (res.status === 429) {
                setStatus('Too many answers for now. Please try again later.');
                return;
            }
            if (!res.ok && res.status !== 409) {
                setStatus('Unable to save the answer.');
                return;
            }
            remember(current, false);
            var done = !res.ok ? 'This photo was answered in the meantime.'
                : guest ? 'Thank you! The station owner will check your answer.' : noted;
            load().then(function () { setStatus(done); });
        }).catch(function () {
            busy = false;
            setStatus('Unable to save the answer.');
        });
    }

    function answer(payload, phrase) {
        if (busy || !question) return;
        if (guest) { guestAnswer(payload); return; }
        busy = true;
        var current = question;
        setStatus('Saving…');
        var label = '1 photo ' + phrase;
        if (window.wmUndo) window.wmUndo.label(label, { defer: current.others.length > 0 });
        postAnswer(Object.assign({
            detection_ids: [current.cover.detection_id],
            review_only: true,
            origin: 'quiz'
        }, payload)).then(function (result) {
            busy = false;
            remember(current, false);
            if (current.others.length) {
                openSeries(current, payload, phrase, result.answer_ref);
            } else {
                setStatus('');
                load();
            }
        }).catch(function (error) {
            busy = false;
            setStatus('');
            if (window.wmToast) {
                window.wmToast(error.status === 409
                    ? 'This photo was answered in the meantime.'
                    : (error.message || 'Unable to save the answer'), 'error', 5000);
            }
            load();
        });
    }

    /* ── Series dialog ─────────────────────────────────── */

    function checkedIds() {
        return series.members.filter(function (member) { return member.checked; })
            .map(function (member) { return member.detection_id; });
    }

    function syncSeries() {
        var count = checkedIds().length;
        applyButton.textContent = 'Apply to ' + photos(count);
        applyButton.disabled = count === 0;
        var hidden = series.members.length - grid.children.length;
        more.hidden = hidden <= 0;
        if (hidden > 0) {
            var hiddenChecked = series.members.slice(grid.children.length)
                .filter(function (member) { return member.checked; }).length;
            moreText.textContent = '+' + hidden + ' more, '
                + (hiddenChecked === hidden ? 'all selected'
                    : hiddenChecked === 0 ? 'none selected' : hiddenChecked + ' selected');
            showAll.textContent = 'Show all ' + series.members.length;
        }
    }

    // The photo's own most likely species differs from the given answer.
    function otherSpecies(member) {
        return Boolean(series.species && member.likely_species
            && member.likely_species !== series.species);
    }

    function tile(member) {
        var item = document.createElement('li');
        item.className = 'review-quiz-series__tile';
        var label = document.createElement('label');
        var box = document.createElement('input');
        box.type = 'checkbox';
        box.checked = member.checked;
        box.setAttribute('aria-label', 'Include photo from ' + time(member.timestamp));
        box.addEventListener('change', function () {
            member.checked = box.checked;
            syncSeries();
        });
        var img = document.createElement('img');
        img.src = member.thumbnail_url || '/assets/static_placeholder.jpg';
        img.alt = '';
        img.loading = 'lazy';
        var caption = document.createElement('span');
        caption.className = 'review-quiz-series__time';
        caption.textContent = time(member.timestamp);
        label.appendChild(box);
        label.appendChild(img);
        label.appendChild(caption);
        if (member.birds_in_photo > 1) {
            var flag = document.createElement('span');
            flag.className = 'review-quiz-series__flag';
            flag.textContent = member.birds_in_photo + ' birds';
            label.appendChild(flag);
        }
        if (otherSpecies(member)) {
            var other = document.createElement('span');
            other.className = 'review-quiz-series__flag review-quiz-series__flag--other';
            other.textContent = 'Model: other species';
            label.appendChild(other);
        }
        item.appendChild(label);
        // Outside the label, so enlarging never toggles the selection.
        var enlarge = document.createElement('button');
        enlarge.type = 'button';
        enlarge.className = 'review-quiz-series__enlarge';
        enlarge.setAttribute('aria-label', 'Enlarge photo from ' + time(member.timestamp));
        enlarge.textContent = '⤢';
        enlarge.addEventListener('click', function () { openMemberZoom(member, box); });
        item.appendChild(enlarge);
        return item;
    }

    function renderTiles(limit) {
        grid.textContent = '';
        series.members.slice(0, limit).forEach(function (member) { grid.appendChild(tile(member)); });
        syncSeries();
    }

    function openSeries(current, payload, phrase, quizRef) {
        // Answers without a species (unknown, no bird) keep every photo selected.
        var species = payload.species_key || null;
        series = {
            payload: payload,
            phrase: phrase,
            quizRef: quizRef,
            species: species,
            members: current.others.map(function (member) {
                return Object.assign({}, member, {
                    checked: !species || member.precheck_species === species
                });
            }),
            done: false
        };
        var unsure = series.members.filter(function (member) { return !member.checked; });
        var mixedUp = unsure.some(function (member) { return member.often_confused; });
        seriesHint.hidden = unsure.length === 0;
        seriesHint.textContent = unsure.length === 0 ? ''
            : (mixedUp
                ? 'Mixed visits are common for these species – check each photo. '
                : 'Some photos may show another species – check them. ')
                + (unsure.length === series.members.length
                    ? 'None is selected yet.'
                    : 'Only clear matches are selected.');
        el('[data-series-title]').textContent = 'Same visit · ' + time(current.start) + '–' + time(current.end);
        el('[data-series-question]').textContent = 'Saved for this photo. Apply the same answer ('
            + phrase.replace(/^(set to|marked) /, '') + ') to the other ' + photos(series.members.length) + '?';
        renderTiles(VISIBLE_SERIES);
        setStatus('');
        if (typeof dialog.showModal === 'function') {
            dialog.showModal();
        } else {
            dialog.setAttribute('open', '');
        }
        if (applyButton.disabled) {
            var first = grid.querySelector('input[type=checkbox]');
            if (first) first.focus({ preventScroll: true });
        } else {
            applyButton.focus();
        }
    }

    function finishSeries(applied) {
        if (!series || series.done) return;
        series.done = true;
        if (dialog.open) dialog.close();
        // The single answer's Undo toast waited for the dialog to close.
        if (!applied && window.wmUndo) window.wmUndo.announce();
        load();
    }

    function applySeries() {
        if (!series || busy) return;
        var ids = checkedIds();
        if (!ids.length) return;
        busy = true;
        applyButton.disabled = true;
        // The toast and its Undo cover the asked photo too: it was saved first.
        if (window.wmUndo) window.wmUndo.label(photos(ids.length + 1) + ' ' + series.phrase, { join: true });
        postAnswer(Object.assign({
            detection_ids: ids,
            review_only: true,
            origin: 'quiz_series',
            quiz_answer_ref: series.quizRef
        }, series.payload)).then(function () {
            busy = false;
            finishSeries(true);
        }).catch(function (error) {
            busy = false;
            applyButton.disabled = false;
            if (window.wmToast) {
                window.wmToast(error.status === 409
                    ? 'Some photos of this visit were answered in the meantime. Nothing was applied.'
                    : (error.message || 'Unable to save the answers'), 'error', 6000);
            }
            finishSeries(false);
        });
    }

    el('[data-series-all]').addEventListener('click', function () {
        series.members.forEach(function (member) { member.checked = true; });
        grid.querySelectorAll('input[type=checkbox]').forEach(function (box) { box.checked = true; });
        syncSeries();
    });
    el('[data-series-none]').addEventListener('click', function () {
        series.members.forEach(function (member) { member.checked = false; });
        grid.querySelectorAll('input[type=checkbox]').forEach(function (box) { box.checked = false; });
        syncSeries();
    });
    showAll.addEventListener('click', function () { renderTiles(series.members.length); });
    applyButton.addEventListener('click', applySeries);
    el('[data-series-only]').addEventListener('click', function () { finishSeries(false); });
    // Escape or closing the dialog means "Only this photo": nothing more is saved.
    dialog.addEventListener('close', function () { finishSeries(false); });

    /* ── Question buttons ──────────────────────────────── */

    el('[data-quiz-zoom]').addEventListener('click', openZoom);
    // A tap on the dark backdrop closes the enlarged photos too.
    zoomDialog.addEventListener('click', function (event) {
        if (event.target === zoomDialog) zoomDialog.close();
    });

    // The species list behind Choose species… needs the login.
    if (guest) el('[data-quiz-pick]').hidden = true;
    neither.addEventListener('click', function () { notSpecies(); });
    el('[data-quiz-more]').addEventListener('click', openFollowup);
    el('[data-quiz-back]').addEventListener('click', closeFollowup);
    el('[data-quiz-skip]').addEventListener('click', function () {
        if (!question || busy) return;
        remember(question, true);
        load();
    });
    el('[data-quiz-unknown]').addEventListener('click', function () {
        answer({ species_identity: 'unknown' }, 'marked Bird · species unknown');
    });
    el('[data-quiz-nobird]').addEventListener('click', function () {
        answer({ object_bird_presence: 'absent' }, 'marked No bird');
    });
    el('[data-quiz-pick]').addEventListener('click', function () {
        if (!question || !window.WmSpeciesPicker) return;
        // No detectionId: the plain list, without the model's ranked guesses.
        window.WmSpeciesPicker.pickSpecies({
            currentSpecies: '',
            title: 'What bird is this?'
        }).then(function (chosen) {
            if (!chosen || !chosen.scientific) return;
            answer({ species_identity: 'corrected', species_key: chosen.scientific },
                'set to ' + (chosen.common || chosen.scientific));
        });
    });

    if (window.wmUndo) {
        // An undone quiz answer reopens its photos: ask again without a reload.
        // Answers from other homepage controls reload as elsewhere.
        window.wmUndo.onUndone(function (entry) {
            if (entry.kind === 'not_species') { setStatus(''); load(); return true; }
            if (entry.kind !== 'answer' || String(entry.ref).indexOf('|quiz') === -1) return false;
            load();
            return true;
        });
    }

    load();
})();
