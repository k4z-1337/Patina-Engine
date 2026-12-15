// A Web export whose Aseprite tilemap carries a surface material and a tile surface filter
// shades only the tiles the filter selects, as the game binds them: on the tilemap of the
// filter's own entity. Usage: node tools/export_verify/tilefilter.mjs <exported web dir> <webgpu|webgl2>
// Given a directory that is not an export (CI passes the built player), it reads the export's
// path from PATINA_TILEFILTER_EXPORT or target/tilefilter-export-path.txt.
// The scene (build_scenes.py tilefilter) keeps the camera on the player at (64, 96). It draws
// testdata's 2 x 2 tilemap of 16 px tiles (IDs 1, 2 above 3, 4) plain at screen (186..217,
// 22..53), clear of the player, and again 64 px right, where the ground repeats every 32 px,
// with ink dyed (0.1, 0.6, 0.7) on tile 3 only. So the dyed copy's bottom-left tile is the plain copy's
// bytes times the dye, and its other three tiles are the plain copy's bytes.
import assert from 'node:assert/strict';
import {existsSync} from 'node:fs';
import {readFile} from 'node:fs/promises';
import {openGame} from '../browser_verify/game.mjs';

const DYE = [0.1, 0.6, 0.7];
const PLAIN = [186, 22];
const SHIFT = 64;
const [given, backend] = process.argv.slice(2);
const bundle = existsSync(given + '/assets/scene.json') ? given
    : (await readFile(process.env.PATINA_TILEFILTER_EXPORT || 'target/tilefilter-export-path.txt', 'utf8')).trim();
const document = JSON.parse(await readFile(bundle + '/assets/scene.json', 'utf8'));
const dyed = Object.values(document.scene.entities)
    .find(e => e.components['engine.tile_surface_filter']);
assert.deepEqual(dyed.components['engine.tile_surface_filter'], {layer: '', tile_id: 3});
assert.ok(dyed.components['engine.aseprite_tilemap'], 'the filter is on the tilemap\'s own entity');
const files = {'/assets/scene.json': 'application/json'};
for (const path of Object.keys(document.manifest.files))
    files['/assets/' + path] = path.endsWith('.png') ? 'image/png' : 'application/octet-stream';

const {browser, adapter, read, errors, logs} = await openGame(
    'authored_scene', [320, 180], bundle, backend, undefined, files);
let why = 'nothing read';
try {
    const report = await read([0, 0, 320, 180], p => {
        // Per tile (1, 2, 3, 4): pixels where the dyed copy differs from the plain one.
        const changed = [0, 0, 0, 0];
        for (let ty = 0; ty < 2; ty++)
            for (let tx = 0; tx < 2; tx++)
                for (let y = 0; y < 16; y++)
                    for (let x = 0; x < 16; x++) {
                        const sx = PLAIN[0] + tx * 16 + x, sy = PLAIN[1] + ty * 16 + y;
                        const i = (sy * 320 + sx) * 4, j = i + SHIFT * 4;
                        const plain = [0, 1, 2].map(k => p[i + k]);
                        const got = [0, 1, 2].map(k => p[j + k]);
                        if (plain.every((v, k) => v === got[k])) continue;
                        const tile = ty * 2 + tx;
                        changed[tile]++;
                        if (tile !== 2) {
                            why = `tile ${tile + 1} changed at screen (${sx + SHIFT}, ${sy}): ${got} for ${plain}`;
                            return false;
                        }
                        if (!plain.every((v, k) => Math.abs(got[k] - v * DYE[k]) <= 2)) {
                            why = `tile 3 at screen (${sx + SHIFT}, ${sy}) is ${got}, not ${plain} dyed`;
                            return false;
                        }
                    }
        // About 222 of tile 3's 256 pixels are opaque.
        if (changed[2] < 150) {
            why = `tile 3 changed in ${changed[2]} pixels`;
            return false;
        }
        return {changed};
    }, 'tile-filter');
    assert.deepEqual(errors, []);
    console.log(JSON.stringify({backend, adapter: await adapter(), ...report}));
} catch (error) {
    console.error(why, logs.slice(-20));
    throw error;
} finally {
    await browser.close();
}
