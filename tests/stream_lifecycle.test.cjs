const {test} = require('node:test');
const assert = require('node:assert/strict');
const fs = require('node:fs');
const vm = require('node:vm');
const path = require('node:path');

const template = fs.readFileSync(path.join(__dirname, '../templates/partials/live_picture.html'), 'utf8');
// Plain index scanning, not a tag regexp: this only has to split a known
// local template, and every regexp shape trips CodeQL's bad-tag-filter rule.
function extractScripts(html) {
    const blocks = [];
    for (let cursor = 0; ; ) {
        const open = html.indexOf('<script', cursor);
        if (open < 0) break;
        const bodyStart = html.indexOf('>', open);
        if (bodyStart < 0) break;
        const close = html.indexOf('</script', bodyStart);
        if (close < 0) break;
        blocks.push(html.slice(bodyStart + 1, close));
        cursor = close + '</script'.length;
    }
    return blocks;
}

const scripts = extractScripts(template);

function setup(relay = true) {
    const elements = {};
    function element() {
        const listeners = {};
        const classes = new Set();
        let source = '';
        const sourceWrites = [];
        return {style: {setProperty(key, value) { this[key] = value; }}, dataset: {},
            naturalWidth: 0, naturalHeight: 0, complete: false, listeners, sourceWrites,
            get src() { return source; },
            set src(value) { source = value; sourceWrites.push(value); },
            lastElementChild: {}, classList: {
                add: name => classes.add(name), remove: name => classes.delete(name),
                contains: name => classes.has(name)},
            addEventListener(name, callback) { listeners[name] = callback; },
            removeAttribute(name) { this[name] = ''; }, getContext() { return null; }};
    }
    for (const id of ['go2rtc-frame', 'video-feed-fallback', 'stream-loading-static', 'stream-loading-status']) {
        elements[id] = element();
    }
    const embed = element();
    const container = element();
    container.getBoundingClientRect = () => ({top: 100});
    const wrapper = element();
    wrapper.style.getPropertyValue = key => wrapper.style[key] || '';
    const timers = new Map();
    let sequence = 0;
    const documentEvents = {};
    const windowEvents = {};
    const document = {hidden: false, fullscreenElement: null, getElementById: id => elements[id],
        body: {}, querySelector: selector => ({'.stream-embed': embed, '.stream-wrapper': wrapper})[selector] || container,
        addEventListener: (name, cb) => documentEvents[name] = cb};
    const stored = {};
    const window = {location: {hostname: 'camera.local'}, scrollY: 20,
        localStorage: {getItem: key => stored[key] ?? null, setItem: (key, value) => { stored[key] = value; }},
        requestAnimationFrame: cb => cb(),
        addEventListener: (name, cb) => windowEvents[name] = cb,
        setInterval: () => ++sequence, clearInterval() {}};
    const probes = [];
    const context = {window, document, console, AbortController, Date,
        setTimeout: cb => { timers.set(++sequence, cb); return sequence; },
        clearTimeout: id => timers.delete(id),
        fetch: async () => ({ok: true, json: async () => ({healthy: true})}),
        ResizeObserver: class { observe() {} },
        Image: function () { probes.push(this); }};
    const source = scripts.find(script => script.includes('function reconnectStream'))
        .replace(/{% if stream_source_mode[\s\S]*?%}([\s\S]*?){% else %}([\s\S]*?){% endif %}/,
            (_, yes, no) => relay ? yes : no);
    vm.runInNewContext(source, context);
    return {elements, windowEvents, documentEvents, document, probes, wrapper, stored, context,
        flush() { const pending = [...timers.values()]; timers.clear(); pending.forEach(cb => cb()); }};
}

test('initial pageshow and visibility during preflight cannot load the parent URL', async () => {
    const state = setup();
    state.windowEvents.pageshow({persisted: false});
    state.documentEvents.visibilitychange();
    state.flush();
    assert.equal(state.elements['go2rtc-frame'].src, '');
    await new Promise(resolve => setImmediate(resolve));
    assert.match(state.elements['go2rtc-frame'].src, /:1984\/stream.html\?src=camera/);
    assert.ok(state.elements['stream-loading-static'].classList.contains('is-hidden'));
});

test('restored go2rtc page reconnects to the configured player', async () => {
    const state = setup();
    await new Promise(resolve => setImmediate(resolve));
    state.elements['go2rtc-frame'].src = 'about:blank';
    state.windowEvents.pageshow({persisted: true});
    state.flush();
    assert.match(state.elements['go2rtc-frame'].src, /:1984\/stream.html/);
});

test('go2rtc visibility changes preserve the loaded player and fullscreen', async () => {
    const state = setup();
    await new Promise(resolve => setImmediate(resolve));
    const frame = state.elements['go2rtc-frame'];
    assert.equal(frame.sourceWrites.length, 1);
    for (const fullscreen of [null, frame]) {
        state.document.fullscreenElement = fullscreen;
        for (const hidden of [false, true, false]) {
            state.document.hidden = hidden;
            state.documentEvents.visibilitychange();
            state.flush();
        }
    }
    assert.equal(frame.sourceWrites.length, 1, 'the embedded player owns visibility recovery');
});

test('a restored page does not navigate a fullscreen player', async () => {
    const state = setup();
    await new Promise(resolve => setImmediate(resolve));
    const frame = state.elements['go2rtc-frame'];
    state.document.fullscreenElement = frame;
    state.windowEvents.pageshow({persisted: true});
    state.flush();
    assert.equal(frame.sourceWrites.length, 1);
});

test('fullscreen entered after scheduling a reconnect cancels the navigation', async () => {
    const state = setup();
    await new Promise(resolve => setImmediate(resolve));
    const frame = state.elements['go2rtc-frame'];
    state.windowEvents.pageshow({persisted: true});
    state.document.fullscreenElement = frame;
    state.flush();
    assert.equal(frame.sourceWrites.length, 1);
});

test('MJPEG reconnects after returning to a visible page', () => {
    const state = setup(false);
    const fallback = state.elements['video-feed-fallback'];
    state.document.hidden = true;
    state.documentEvents.visibilitychange();
    state.flush();
    assert.equal(fallback.sourceWrites.length, 1);
    state.document.hidden = false;
    state.documentEvents.visibilitychange();
    state.flush();
    assert.equal(fallback.sourceWrites.length, 2);
    assert.match(fallback.src, /^\/video_feed\?reconnect=/);
});

test('MJPEG overlay waits for an image and reconnect is cancelled on pagehide', () => {
    const state = setup(false);
    const fallback = state.elements['video-feed-fallback'];
    const overlay = state.elements['stream-loading-static'];
    fallback.listeners.load();
    assert.equal(overlay.classList.contains('is-hidden'), false);
    fallback.naturalWidth = 640;
    fallback.listeners.load();
    assert.equal(overlay.classList.contains('is-hidden'), true);
    state.windowEvents.pageshow({persisted: true});
    state.flush();
    assert.match(fallback.src, /^\/video_feed\?reconnect=/);
    assert.equal(overlay.classList.contains('is-hidden'), false);
    const source = fallback.src;
    state.documentEvents.visibilitychange();
    state.windowEvents.pagehide();
    state.flush();
    assert.equal(fallback.src, source);
});

const sizing = scripts.find(script => script.includes('function placeStreamPane'));

test('snapshot sets a 4:3 aspect ratio even when MJPEG never loads', () => {
    const state = setup();
    vm.runInNewContext(sizing, state.context);
    assert.match(state.probes[0].src, /^\/api\/snapshot\?aspect_probe=/);
    Object.assign(state.probes[0], {naturalWidth: 640, naturalHeight: 480});
    state.probes[0].onload();
    assert.equal(state.wrapper.style['--stream-aspect'], String(4 / 3));
    assert.equal(state.wrapper.style['--stream-top'], '120px', 'its place on the page, not on the screen');
});

test('the format is asked for until the first frame exists', () => {
    const state = setup();
    vm.runInNewContext(sizing, state.context);
    for (let tries = 1; tries < 6; tries++) {
        assert.equal(state.probes.length, tries);
        state.probes[tries - 1].onerror();
        state.flush();
    }
    Object.assign(state.probes[5], {naturalWidth: 640, naturalHeight: 480});
    state.probes[5].onload();
    assert.equal(state.wrapper.style['--stream-aspect'], String(4 / 3));
    state.probes[5].onerror();
    state.flush();
    assert.equal(state.probes.length, 6, 'no further probe once an aspect is known');
});

test('a format the server knows is not asked for again', () => {
    const state = setup();
    state.wrapper.style['--stream-aspect'] = '1.3333';
    vm.runInNewContext(sizing, state.context);
    assert.equal(state.probes.length, 0);
    assert.equal(state.wrapper.style['--stream-aspect'], '1.3333');
});

test('without a frame the page opens with the last known format', () => {
    const state = setup();
    state.stored['wmb.streamAspect'] = '1.3333';
    vm.runInNewContext(sizing, state.context);
    assert.equal(state.wrapper.style['--stream-aspect'], '1.3333');
    assert.equal(state.probes.length, 1, 'and still asks');
});
