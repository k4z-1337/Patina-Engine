// A Web export of testdata's crate yard runs with the dynamics player and steps its bodies as
// Studio's Play and MCP's debug_session do: each of its ten PATINA_DYNAMICS lines (one a second
// of 60 Hz solver steps) carries the digest testdata/dynamics/yard/digests.json pins, and the
// bodies are drawn where the solver puts them. Usage:
// node tools/export_verify/yard.mjs <exported web dir> <webgpu|webgl2>
// Given a directory that is not an export (CI passes the built player), it reads the export's
// path from PATINA_YARD_EXPORT or target/yard-export-path.txt.
// The camera stands on the View entity at world (160, 90), so the 320 x 180 view shows world
// (0, 0) to (320, 180): the floor's top at y 160, the pin at (240, 40).
import assert from 'node:assert/strict';
import {existsSync} from 'node:fs';
import {readFile} from 'node:fs/promises';
import {openGame, count} from '../browser_verify/game.mjs';

const FLOOR = [90, 70, 50];
const CRATE = [200, 150, 60];
const BALL = [220, 60, 60];
const BOB = [60, 120, 220];

const [given, backend] = process.argv.slice(2);
const bundle = existsSync(given + '/assets/scene.json') ? given
    : (await readFile(process.env.PATINA_YARD_EXPORT || 'target/yard-export-path.txt', 'utf8')).trim();
const pins = JSON.parse(await readFile(new URL('../../testdata/dynamics/yard/digests.json', import.meta.url), 'utf8')).digests;
const document = JSON.parse(await readFile(bundle + '/assets/scene.json', 'utf8'));
const files = {'/assets/scene.json': 'application/json'};
for (const path of Object.keys(document.manifest.files))
    files['/assets/' + path] = path.endsWith('.png') ? 'image/png' : 'application/octet-stream';
const steps = new Map();
const {browser, page, adapter, read, errors, logs} = await openGame(
    'authored_scene_dynamics', [320, 180], bundle, backend,
    page => page.on('console', m => {
        const line = /PATINA_DYNAMICS steps=(\d+) bodies=(\d+) digest=(0x[0-9a-f]{16})/.exec(m.text());
        if (line) steps.set(line[1], {bodies: Number(line[2]), digest: line[3]});
    }), files);
try {
    const deadline = Date.now() + 60_000;
    while (!steps.has('600') && Date.now() < deadline && !errors.length) await page.waitForTimeout(100);
    assert.deepEqual(errors, []);
    for (const [at, digest] of Object.entries(pins))
        assert.deepEqual(steps.get(at), {bodies: 6, digest}, `the solver's digest after ${at} steps`);
    // Settled: the floor, the crates and the ball on it; the bob still swinging under the pin.
    const floor = await read([0, 161, 320, 14], p => count(p, FLOOR) >= 4000 && count(p, FLOOR), 'floor');
    const fallen = await read([0, 100, 320, 60], p => {
        const crates = count(p, CRATE), ball = count(p, BALL);
        return crates >= 250 && ball >= 120 && {crates, ball};
    }, 'fallen');
    const bob = await read([202, 2, 76, 76], p => count(p, BOB) >= 100 && count(p, BOB), 'bob');
    console.log(JSON.stringify({backend, adapter: await adapter(), steps: steps.size, floor, fallen, bob}));
} catch (error) {
    console.error(logs.slice(-20));
    throw error;
} finally {
    await browser.close();
}
