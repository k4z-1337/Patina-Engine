import assert from 'node:assert/strict';
import test from 'node:test';
import {fireflies, probes} from './crossing.mjs';

const meadow = Buffer.from([96, 135, 72, 255]);
const still = () => Buffer.alloc(320 * 180 * 4, meadow);
const offset = (x, y) => (y * 320 + x) * 4;

test('the porch check rejects an absent or offset lantern and checks outside its radius', () => {
    const {lantern} = probes(Buffer.alloc(512 * 256 * 4, meadow));
    assert.throws(() => lantern(still()), /Porch lantern/);
    // Five reference swatches over flat ground, ordered from the outer edge in.
    const colors = [[96, 135, 72], [109, 144, 76], [122, 153, 80], [134, 162, 84], [147, 171, 88]];
    function porch(cx) {
        const frame = still();
        for (let y = 74; y < 90; y++) for (let x = 304; x < 320; x++) {
            const radius = Math.hypot(x + .5 - cx, y + .5 - 74);
            const swatch = [28, 24.5, 21, 17.5].filter(limit => radius < limit).length;
            frame.set(colors[swatch], offset(x, y));
        }
        return frame;
    }
    assert.throws(() => lantern(porch(287)), /Porch lantern/);
    const frame = porch(288);
    assert.deepEqual(lantern(frame), {lit: 114, bands: [14, 28, 44, 36, 6]});
    frame.set(colors[1], offset(318, 81));
    assert.throws(() => lantern(frame), /Porch lantern/);
});

test('both banks need new additive glints, not static bright art, alpha tint or off-bank light', () => {
    const spawn = still(), idle = still();
    const flash = (x, y) => idle.set([255, 255, 147, 255, 255, 255, 147, 255], offset(x, y));
    flash(145, 75);
    idle.set([255, 237, 117, 255], offset(63, 92)); // opaque emitter tint
    assert.deepEqual(fireflies(spawn, idle), {oaks: 0, reeds: 0});
    flash(69, 89);
    assert.deepEqual(fireflies(spawn, idle), {oaks: 2, reeds: 0});
    flash(218, 131);
    assert.deepEqual(fireflies(spawn, idle), {oaks: 2, reeds: 2});
    assert.deepEqual(fireflies(idle, idle), {oaks: 0, reeds: 0});
    assert.throws(() => fireflies(spawn, Buffer.alloc(spawn.length, 255)), /broad changes/);
});
