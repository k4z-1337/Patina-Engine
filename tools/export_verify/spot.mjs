// A Web export with authored spot lights glows only inside each light's cone, on the ground
// under it, as the CPU mirror of PostLights (engine_render::light_glow) says.
// Usage: node tools/export_verify/spot.mjs <exported web dir> <webgpu|webgl2>
// Given a directory that is not an export (CI passes the built player), it reads the export's
// path from PATINA_SPOT_EXPORT or target/spot-export-path.txt.
// The scene (build_scenes.py spot) is flat grey (90, 90, 90); its first entity places the
// camera at the origin, so world (x, y) is drawn at screen (x + 160, y + 90) of the 320 x 180 frame.
// Its torch lies on the ground at (-80, 40) aimed along +X; its lamp stands 24 px above (80, -60),
// aimed straight down, so it lights a pool around the ground point (80, -36) no wider than
// 24 tan 30° ≈ 13.9 px, though its radius is 64.
import assert from 'node:assert/strict';
import {existsSync} from 'node:fs';
import {readFile} from 'node:fs/promises';
import {openGame} from '../browser_verify/game.mjs';

const FLAT = [90, 90, 90];
const [given, backend] = process.argv.slice(2);
const bundle = existsSync(given + '/assets/scene.json') ? given
    : (await readFile(process.env.PATINA_SPOT_EXPORT || 'target/spot-export-path.txt', 'utf8')).trim();
const document = JSON.parse(await readFile(bundle + '/assets/scene.json', 'utf8'));
const files = {'/assets/scene.json': 'application/json'};
for (const path of Object.keys(document.manifest.files))
    files['/assets/' + path] = path.endsWith('.png') ? 'image/png' : 'application/octet-stream';

// The exported lights, placed as the game places them: a spot drawn at (x, y) with height h
// stands over the ground point (x, y + h).
const lights = Object.values(document.scene.entities)
    .filter(e => e.components['engine.spot_light2d'])
    .map(e => {
        const c = e.components['engine.spot_light2d'];
        const [x, y] = e.components['engine.transform'].xy;
        const n = Math.hypot(...c.direction);
        return {ground: [x, y + c.height], height: c.height, axis: c.direction.map(v => v / n),
                cosInner: Math.cos(c.inner_deg * Math.PI / 180),
                cosOuter: Math.cos(c.outer_deg * Math.PI / 180), radius: c.radius, bands: c.bands};
    });
assert.equal(lights.length, 2, 'the export carries both spot lights');

// engine_render::light_glow for a spot light at the ground point (wx, wy).
const glow = (wx, wy, l) => {
    const d = [l.ground[0] - wx, l.ground[1] - wy, l.height];
    const dist = Math.hypot(...d);
    const t = Math.min(Math.max(1 - dist / Math.max(l.radius, 1e-4), 0), 1);
    const band = Math.ceil(t * l.bands) / l.bands;
    if (band <= 0) return 0;
    const cos = -(d[0] * l.axis[0] + d[1] * l.axis[1] + d[2] * l.axis[2]) / Math.max(dist, 1e-6);
    if (l.cosInner <= l.cosOuter + 1e-5) return cos >= l.cosOuter ? band : 0;
    const s = Math.min(Math.max((cos - l.cosOuter) / (l.cosInner - l.cosOuter), 0), 1);
    return band * s * s * (3 - 2 * s);
};
// The least and most any light gives the texel at screen (x, y) and its neighbours, so a
// texel the snap could shift by one is judged by what it might be.
const around = (x, y) => {
    let lo = Infinity, hi = 0;
    for (let dy = -1; dy <= 1; dy++)
        for (let dx = -1; dx <= 1; dx++) {
            const g = lights.reduce((sum, l) => sum + glow(x + dx - 159.5, y + dy - 89.5, l), 0);
            lo = Math.min(lo, g);
            hi = Math.max(hi, g);
        }
    return [lo, hi];
};

const {browser, adapter, read, errors, logs} = await openGame(
    'authored_scene', [320, 180], bundle, backend, undefined, files);
let why = 'nothing read';
try {
    const report = await read([0, 0, 320, 180], p => {
        let dark = 0, lit = 0, behind = 0, pool = 0, ring = 0;
        for (let y = 0; y < 180; y++)
            for (let x = 0; x < 320; x++) {
                const i = (y * 320 + x) * 4;
                const rise = [0, 1, 2].map(k => p[i + k] - FLAT[k]);
                const raised = rise.some(r => r > 2);
                const [lo, hi] = around(x, y);
                if (hi === 0 && rise.some(r => Math.abs(r) > 2)) {
                    why = `screen (${x}, ${y}) is ${p.slice(i, i + 3)} where no light reaches`;
                    return false;
                }
                if (lo >= 0.25 && !(rise.every(r => r >= 0) && rise.reduce((a, b) => a + b) >= 20)) {
                    why = `screen (${x}, ${y}) is ${p.slice(i, i + 3)} where the lights give ${lo}`;
                    return false;
                }
                dark += hi === 0;
                lit += raised;
                const [wx, wy] = [x - 159.5, y - 89.5];
                // Nothing behind the torch, nor around the lamp's pool within its radius.
                if (wx < -82) {
                    behind += 1;
                    if (raised) {
                        why = `lit behind the torch at ${wx}, ${wy}`;
                        return false;
                    }
                }
                const fromPool = Math.hypot(wx - 80, wy + 36);
                if (fromPool < 10) pool += raised;
                // Above y = -20 the torch's wedge (25° about +X from (-80, 40), radius 120)
                // never reaches.
                if (fromPool > 16 && fromPool < 60 && wy < -20) {
                    ring += 1;
                    if (raised) {
                        why = `lit outside the lamp's cone at ${wx}, ${wy}`;
                        return false;
                    }
                }
            }
        if (lit < 1000 || pool < 200 || behind < 5000 || ring < 2000) {
            why = `lit ${lit}, pool ${pool}, behind ${behind}, ring ${ring}`;
            return false;
        }
        return {dark, lit, pool, behind, ring};
    }, 'spot-cones');
    assert.deepEqual(errors, []);
    console.log(JSON.stringify({backend, adapter: await adapter(), ...report}));
} catch (error) {
    console.error(why, logs.slice(-20));
    throw error;
} finally {
    await browser.close();
}
