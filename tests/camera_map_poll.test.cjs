const {test} = require('node:test');
const assert = require('node:assert/strict');
const fs = require('node:fs');
const path = require('node:path');
const vm = require('node:vm');

const source = ['camera_status.js', 'camera_map.js']
    .map(name => fs.readFileSync(path.join(__dirname, '../assets/js', name), 'utf8')).join('\n');

/* The card after its first status: how long it waits before it asks again (null:
   until the next PTZ status), its elements, and a way to send it a key. */
function open(drive, reason, more) {
    const delays = [];
    const keys = [];
    const status = {
        available: true, map: {id: 'm'}, drive,
        position: {state: 'known', reason, text: '', outline: null, seen_at: null},
        ...more,
    };
    const element = id => ({
        id, hidden: false, dataset: {mapId: 'm'}, style: {}, textContent: JSON.stringify(status),
        setAttribute() {},
        addEventListener(type, handler) { if (type === 'keydown') keys.push(handler); },
    });
    const elements = {};
    const document = {
        hidden: false, activeElement: null, addEventListener() {},
        getElementById: id => (elements[id] ||= element(id)),
    };
    const window = {
        addEventListener() {}, clearTimeout() {},
        setTimeout(_callback, delay) { delays.push(delay); return 1; },
    };
    vm.runInNewContext(source, {window, document, fetch: () => new Promise(() => {})});
    assert.ok(delays.length <= 1);
    return {
        delay: delays.length ? delays[0] : null, elements, document, show: window.wmCameraMap.refresh,
        press: key => keys.forEach(handler => handler({key, preventDefault() {}})),
    };
}

const delayFor = (drive, reason, more) => open(drive, reason, more).delay;

const patrol = step => ({id: 'd', kind: 'patrol', active: true, target: null, text: '', step});

test('the frame follows a moving camera twice per second', () => {
    assert.equal(delayFor(patrol('visiting'), 'moving'), 500);
    assert.equal(delayFor(patrol('going_home'), 'moving'), 500);
});

test('a camera that rests at a place is asked rarely, but its leaving is seen', () => {
    const delay = delayFor(patrol('dwelling'), '');
    assert.ok(delay >= 5000 && delay <= 10000, String(delay));
    assert.equal(delayFor(patrol('dwelling'), 'moving'), delay);
});

test('a camera at rest is asked rarely: somebody else may turn it', () => {
    assert.equal(delayFor(null, ''), 5000);
    assert.equal(delayFor(null, 'waiting'), 1000);
});

const follow = (step, active = true) => ({id: 'f', kind: 'follow', active, target: null, text: step, step});

test('Stop can be pressed while a bird is followed and on the way home', () => {
    for (const step of ['following', 'returning', 'stopping']) {
        const {elements} = open(follow(step), '');
        assert.equal(elements.cameraMapStop.disabled, false, step);
        assert.equal(elements.cameraMapMessage.textContent, step);
    }
    assert.equal(open(follow('', false), '').elements.cameraMapStop.disabled, true);
    assert.equal(open(null, '').elements.cameraMapStop.disabled, true);
});

test('a bird that takes the camera is noticed soon', () => {
    assert.equal(delayFor(null, '', {follows_birds: true}), 2000);
    assert.equal(delayFor(null, '', {follows_birds: false}), 5000);
    assert.equal(delayFor(follow('following'), '', {follows_birds: true}), 1000);
});

test('a spot chosen with the keyboard stays while a bird is followed', () => {
    const card = open(follow('following'), '');
    const picture = card.elements.cameraMapPicture;
    Object.assign(picture, {clientWidth: 200, clientHeight: 100});
    card.document.activeElement = picture;
    card.press('ArrowLeft');
    assert.equal(card.elements.cameraMapTarget.hidden, false);
    card.show();
    assert.equal(card.elements.cameraMapTarget.hidden, false);
});
