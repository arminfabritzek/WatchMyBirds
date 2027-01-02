/* Birds on the camera map: how many minutes of an hour watched had a bird.
   Nothing is asked for before the card is opened. */
(function () {
    'use strict';
    const card = document.getElementById('cameraMapBirds');
    if (!card) return;

    const SVG = 'http://www.w3.org/2000/svg';
    const LEVELS = 5;
    const TOUCH_PX = 24;      // spots are small on a phone: take the nearest bird
    const filters = document.getElementById('mapBirdsFilters');
    const picture = document.getElementById('mapBirdsPicture');
    const svg = document.getElementById('mapBirdsSpots');
    const legend = document.getElementById('mapBirdsLegend');
    const message = document.getElementById('mapBirdsMessage');
    const photos = document.getElementById('mapBirdsPhotos');
    const best = document.getElementById('mapBirdsBest');
    const notes = document.getElementById('mapBirdsNotes');
    let data = null;
    let spots = new Map();
    let chosen = null;
    let asked = 0;

    function number(value) {
        return value.toLocaleString([], { maximumFractionDigits: value < 10 ? 1 : 0 });
    }

    function count(value, one, many) {
        return number(value) + ' ' + (value === 1 ? one : many);
    }

    function rate(spot) {
        // A value that rounds to nothing still means that birds came.
        return (spot.rate > 0 && spot.rate < 0.05 ? 'under 0.1' : number(spot.rate)) + ' min per hour';
    }

    function hours(spot) {
        return spot.hours > 0 && spot.hours < 0.05 ? 'a few minutes' : number(spot.hours) + ' h';
    }

    function value(spot) {
        return filters.elements.layer.value === 'rate' ? spot.rate : spot.visits;
    }

    /* Squares: most spots see few birds, and a feeder must not turn them all dark. */
    function level(amount, highest) {
        return Math.min(LEVELS, Math.ceil(LEVELS * Math.sqrt(amount / highest)));
    }

    function make(name, attributes) {
        const el = document.createElementNS(SVG, name);
        Object.keys(attributes).forEach(function (key) { el.setAttribute(key, attributes[key]); });
        return el;
    }

    function speciesText(spot, withNumbers) {
        const named = spot.species.reduce(function (sum, s) { return sum + s.visits; }, 0);
        return spot.species.map(function (s) { return s.name + (withNumbers ? ' ' + number(s.visits) : ''); })
            .concat(named < spot.visits ? ['others'] : []).join(', ');
    }

    function describe(spot) {
        if (!spot) return 'Not watched in this period.';
        const parts = [];
        if (spot.rate !== null) {
            parts.push(rate(spot) + ': a bird was here in ' + count(spot.minutes, 'minute', 'minutes')
                + ' of ' + hours(spot) + ' watched.');
        } else {
            parts.push('Not watched enough to compare: ' + (spot.hours > 0 ? hours(spot) : 'under a minute') + '.');
        }
        if (spot.visits) {
            parts.push(count(spot.visits, 'visit', 'visits') + ' in all: ' + speciesText(spot, true) + '.');
        }
        return parts.join(' ');
    }

    /* ``joined`` is one of the best spots: up to two by two squares as one. */
    function choose(column, row, joined) {
        chosen = { column: column, row: row, joined: joined };
        const spot = joined || spots.get(column + ',' + row);
        const columns = joined ? joined.columns : 1;
        const rows = joined ? joined.rows : 1;
        message.textContent = describe(spot);
        photos.hidden = !spot || !spot.visits;
        if (!photos.hidden) {
            photos.href = '/gallery/map-spot?' + new URLSearchParams({
                map: data.map_id, column: column, row: row, columns: columns, rows: rows,
                period: filters.elements.period.value, species: filters.elements.species.value,
            });
        }
        const old = svg.querySelector('.map-spot--chosen');
        if (old) old.remove();
        svg.append(make('rect', {
            class: 'map-spot--chosen', x: column, y: row, width: columns, height: rows,
        }));
    }

    function draw() {
        svg.setAttribute('viewBox', '0 0 ' + data.columns + ' ' + data.rows);
        svg.replaceChildren();
        const pattern = make('pattern', {
            id: 'mapBirdsHatch', width: 0.25, height: 0.25, patternUnits: 'userSpaceOnUse',
            patternTransform: 'rotate(45)',
        });
        pattern.append(make('rect', { class: 'map-spot__hatch', width: 0.07, height: 0.25 }));
        svg.append(pattern);
        const highest = data.spots.reduce(function (most, spot) { return Math.max(most, value(spot) || 0); }, 0);
        data.spots.forEach(function (spot) {
            const amount = value(spot);
            const few = amount === null;
            svg.append(make('rect', {
                class: few ? 'map-spot map-spot--few' : 'map-spot',
                'data-level': amount ? level(amount, highest) : 0,
                x: spot.column + 0.04, y: spot.row + 0.04, width: 0.92, height: 0.92,
                rx: 0.08,
            }));
        });
        drawLegend(highest);
        drawBest();
    }

    function drawLegend(highest) {
        legend.hidden = !data.spots.length;
        legend.replaceChildren();
        function entry(kind, text) {
            const item = document.createElement('span');
            const swatch = document.createElement('i');
            swatch.dataset.level = kind;
            item.append(swatch, text);
            legend.append(item);
        }
        entry('0', 'no bird');
        if (highest) {
            const unit = filters.elements.layer.value === 'rate' ? ' min per hour' : ' visits';
            for (let step = 1; step <= LEVELS; step += 1) {
                const upTo = highest * Math.pow(step / LEVELS, 2);
                entry(String(step), step === LEVELS ? 'up to ' + number(upTo) + unit : '');
            }
        }
        if (filters.elements.layer.value === 'rate') {
            entry('few', 'under ' + count(data.min_hours, 'hour', 'hours') + ' watched');
        }
        entry('never', 'never watched');
    }

    function drawBest() {
        const ranked = data.best[filters.elements.layer.value];
        best.hidden = !ranked.length;
        const list = best.querySelector('ol');
        list.replaceChildren();
        ranked.forEach(function (spot) {
            const item = document.createElement('li');
            const text = document.createElement('div');
            const name = document.createElement('strong');
            name.textContent = filters.elements.layer.value === 'rate' ? rate(spot) : count(spot.visits, 'visit', 'visits');
            const facts = document.createElement('div');
            facts.className = 'camera-map__facts';
            facts.textContent = speciesText(spot, false)
                + ' · ' + count(spot.visits, 'visit', 'visits') + ' · ' + hours(spot) + ' watched';
            text.append(name, facts);
            const button = document.createElement('button');
            button.type = 'button';
            button.className = 'btn btn--secondary';
            button.textContent = 'Show';
            button.setAttribute('aria-label', 'Show ' + name.textContent + ' on the map');
            button.addEventListener('click', function () {
                choose(spot.column, spot.row, spot);
                picture.scrollIntoView({ block: 'nearest' });
            });
            item.append(text, button);
            list.append(item);
        });
    }

    function drawNotes() {
        const lines = ['Of every hour the camera watched a spot: how many minutes had a bird. So a spot it rarely visits is compared fairly. Looks of about a minute can read a little high. The time it follows a bird is left out.'];
        if (data.short_looks) {
            lines.push(count(data.short_looks, 'look', 'looks') + ' under a minute ' + (data.short_looks === 1 ? 'is' : 'are')
                + ' left out too. To compare a place on the patrol, let the camera stay there for 1 minute or more.');
        }
        const left = data.photos.without + data.photos.estimated;
        if (left) {
            lines.push(number(left) + ' of ' + count(data.photos.total, 'photo is', 'photos are')
                + ' left out, because the camera position was not certain.');
        }
        if (data.since) {
            lines.push('Watched since ' + new Date(data.since).toLocaleDateString() + '.');
        }
        notes.textContent = lines.join(' ');
    }

    function drawSpecies() {
        const select = filters.elements.species;
        const current = select.value;
        select.length = 1;
        data.species.forEach(function (species) { select.add(new Option(species.name, species.key)); });
        if (current && !data.species.some(function (s) { return s.key === current; })) {
            select.add(new Option(select.dataset.name || current, current));
        }
        select.value = current;
    }

    function load() {
        const request = asked += 1;
        picture.setAttribute('aria-busy', 'true');
        const query = new URLSearchParams({
            period: filters.elements.period.value, species: filters.elements.species.value,
        });
        fetch('/api/v1/ptz-map/birds?' + query, { cache: 'no-store' })
            .then(function (r) {
                if (!r.ok) throw new Error();
                return r.json();
            })
            .then(function (result) {
                if (request !== asked) return;
                if (!result.available || result.map_id !== card.dataset.mapId) {
                    // The map was replaced: the picture on this page is the old one.
                    message.textContent = 'The camera map has changed. Reload the page.';
                    return;
                }
                data = result;
                spots = new Map(data.spots.map(function (s) { return [s.column + ',' + s.row, s]; }));
                chosen = null;
                photos.hidden = true;
                drawSpecies();
                draw();
                drawNotes();
                message.textContent = data.spots.some(function (s) { return s.visits; })
                    ? 'Tap a spot to see its birds.'
                    : 'No birds with a known position in this period yet. New photos are added by themselves.';
            })
            .catch(function () {
                if (request === asked) message.textContent = 'The numbers could not be loaded. Close and open this card to try again.';
            })
            .finally(function () {
                if (request === asked) picture.removeAttribute('aria-busy');
            });
    }

    function spotAt(event) {
        const box = picture.getBoundingClientRect();
        const wide = box.width / data.columns;
        const high = box.height / data.rows;
        const x = event.clientX - box.left;
        const y = event.clientY - box.top;
        const hit = [Math.min(data.columns - 1, Math.floor(x / wide)), Math.min(data.rows - 1, Math.floor(y / high))];
        const direct = spots.get(hit.join(','));
        if (direct && direct.visits) return hit;
        let nearest = null;
        data.spots.forEach(function (spot) {
            if (!spot.visits) return;
            const far = Math.hypot((spot.column + 0.5) * wide - x, (spot.row + 0.5) * high - y);
            if (far <= TOUCH_PX && (!nearest || far < nearest.far)) nearest = { far: far, spot: spot };
        });
        return nearest ? [nearest.spot.column, nearest.spot.row] : hit;
    }

    picture.addEventListener('click', function (event) {
        if (data) choose.apply(null, spotAt(event));
    });
    picture.addEventListener('pointermove', function (event) {
        if (!data || event.pointerType !== 'mouse') return;
        picture.title = describe(spots.get(spotAt(event).join(',')));
    });
    picture.addEventListener('keydown', function (event) {
        const step = {
            ArrowLeft: [-1, 0], ArrowRight: [1, 0], ArrowUp: [0, -1], ArrowDown: [0, 1],
        }[event.key];
        if (!data) return;
        if (step) {
            event.preventDefault();
            const from = chosen || { column: Math.floor(data.columns / 2), row: Math.floor(data.rows / 2) };
            choose(Math.min(data.columns - 1, Math.max(0, from.column + step[0])),
                Math.min(data.rows - 1, Math.max(0, from.row + step[1])));
        } else if (event.key === 'Enter' && !photos.hidden) {
            photos.click();
        }
    });
    filters.addEventListener('submit', function (event) { event.preventDefault(); });
    filters.addEventListener('change', function (event) {
        const select = filters.elements.species;
        select.dataset.name = select.selectedOptions[0].textContent;
        if (event.target.name !== 'layer') load();
        else if (data) {
            const keep = chosen;
            draw();
            if (keep) choose(keep.column, keep.row, keep.joined);
        }
    });
    card.addEventListener('toggle', function () { if (card.open) load(); });
    if (window.location.hash === '#cameraMapBirds') card.open = true;
})();
