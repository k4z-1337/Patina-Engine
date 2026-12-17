import test from 'node:test';
import assert from 'node:assert/strict';
import {surfaceInfo} from './authored.mjs';
import {checkStaticLight, checkPixels} from './resolve.mjs';

test('the configured surface and the stationary lit camera are required', () => {
    const surface = surfaceInfo('[INFO] engine_render surface: Bgra8Unorm 960x540 (AutoVsync)');
    assert.deepEqual(surface, {format: 'Bgra8Unorm', initial_size: [960, 540], present_mode: 'AutoVsync'});
    const markers = [64, 125].map(presented => ({
        presented, actors: 1, active: true, projection: 'orthogonal',
        output_size: [960, 540], camera: [96, 128], sprites_drawn: 200,
    }));
    const check = surface => checkStaticLight({surface, markers});
    check(surface);
    check(surfaceInfo('engine_render surface: Rgba8Unorm 320x180 (AutoNoVsync)'));
    assert.throws(() => check(surfaceInfo('engine_render adapter: test (Gl, Cpu)')), /Missing/);
    assert.throws(() => check({...surface, format: 'Rgba8UnormSrgb'}), /raw lights/);
    markers[1].camera[1] += .25;
    assert.throws(() => check(surface), /camera/);
});

test('only the old build may drift one f32 step on the lit camera x axis', () => {
    const surface = surfaceInfo('engine_render surface: Rgba8Unorm 960x540 (AutoVsync)');
    const markers = [64, 125].map(presented => ({
        presented, actors: 1, active: true, projection: 'orthogonal',
        output_size: [960, 540], camera: [96, 128], sprites_drawn: 200,
    }));
    const check = label => checkStaticLight({surface, markers}, label);
    markers[0].camera[0] = 96.00000762939453;
    markers[1].camera[0] = 96 - 2 ** -17;
    check('before');
    assert.throws(() => check('after'), /camera/);
    assert.throws(() => check(), /camera/);
    for (const camera of [[96 + 2 ** -16, 128], [96 + 2 ** -18, 128], [96, 128 + 2 ** -16]]) {
        markers[1].camera = camera;
        assert.throws(() => check('before'), /camera/);
    }
});

test('one changed byte anywhere in a full frame fails, including alpha', () => {
    const a = Buffer.alloc(960 * 540 * 4, 64);
    assert.throws(() => checkPixels(a, a), /contrast/);
    for (let y = 106 * 3; y < 138 * 3; y++) {
        const start = (960 * y + 112 * 3) * 4;
        a.fill(128, start, start + 96 * 4);
    }
    const b = Buffer.from(a);
    assert.equal(checkPixels(a, b).pixels, 518400);
    b[b.length - 1]++;
    assert.throws(() => checkPixels(a, b), /959, 539.*A changed/);
    b[0]++;
    assert.throws(() => checkPixels(a, b), /0, 0.*R changed/);
    assert.throws(() => checkPixels(a, b.subarray(1)));
});
