import assert from 'node:assert/strict';
import test from 'node:test';
import {camera, fireflies, probes, sampleCenters} from './crossing.mjs';

test('read the centre of every 3x3 cell and keep the original atlas pixels', () => {
    const data = Uint8ClampedArray.from({length: 6 * 6 * 4}, (_, i) => i);
    const frame = {width: 6, height: 6, data};
    assert.deepEqual(sampleCenters(frame, {width: 2, height: 2, scale: 3}), [
        28, 29, 30, 31, 40, 41, 42, 43,
        100, 101, 102, 103, 112, 113, 114, 115,
    ]);
    assert.deepEqual(sampleCenters(frame, {width: 6, height: 6, scale: 1}), Array.from(data));
    assert.throws(() => sampleCenters(frame, {width: 3, height: 2, scale: 3}), /expected 9x6/);
    assert.throws(() => sampleCenters(frame, {width: 3, height: 3, scale: 2}), /got 2x/);
    assert.throws(() => sampleCenters({...frame, data: data.slice(1)}, {width: 2, height: 2, scale: 3}),
        /144 RGBA bytes, got 143/);
});

test('a 266-pixel camera shift in a 3x screenshot moves all reference stripes by 89 cells', () => {
    // At this phase the left pixel of a cell shows the previous stripe.
    // Mixing left and centre samples broke camera matching on the creek.
    function stripes(shift) {
        const width = 960, height = 540;
        const row = new Uint8Array(width * 4);
        for (let x = 0; x < width; x++) {
            const stripe = Math.floor((x + shift) / 3);
            row[x * 4] = (stripe % 32) * 8;
            row[x * 4 + 1] = Math.floor(stripe / 32) * 8;
            row[x * 4 + 3] = 255;
        }
        const data = new Uint8Array(row.length * height);
        for (let y = 0; y < height; y++) data.set(row, y * row.length);
        return sampleCenters({data, width, height}, {width: 320, height: 180, scale: 3});
    }
    assert.deepEqual(camera(stripes(266), stripes(0)), {dx: 89, score: 1});
});

const meadow = Buffer.from([96, 135, 72, 255]);
const still = () => Buffer.alloc(320 * 180 * 4, meadow);
const offset = (x, y) => (y * 320 + x) * 4;

test('feet compare the soles to the atlas and the exposed path to its later location', () => {
    const atlas = Buffer.alloc(512 * 256 * 4, meadow);
    const shoe = [241, 170, 44, 255];
    const sand = [244, 195, 158, 255];
    for (let y = 157; y < 162; y++) atlas.fill(0, 4 * 512 * y, 4 * (512 * y + 31));
    atlas.set(shoe, 4 * (512 * 161 + 4));
    const {feet} = probes(atlas);
    const initial = still(), held = still();
    initial.set(shoe, offset(149, 89));
    initial.set(sand, offset(152, 90));
    held.set(sand, offset(48, 90));
    assert.deepEqual(feet(initial, held, 104), {soles: 1, ground: 185});
    assert.throws(() => feet(initial, held, 103), /Ground/);
    initial.set([18, 56, 26, 255], offset(158, 88));
    assert.throws(() => feet(initial, held, 104), /Ground/);
    initial.set(meadow, offset(158, 88));
    initial.set(meadow, offset(149, 89));
    assert.throws(() => feet(initial, held, 104), /Shoe/);
});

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
