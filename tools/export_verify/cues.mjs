// A Web export whose script commits every built-in effect: the player presses E beside the
// signpost bell, its tween moves it up on screen through the same shared tween host as Studio's
// Play, the scene's camera shake moves the view and then lets it go, and what the game cannot
// play is reported once each, never dropped. Usage:
// node tools/export_verify/cues.mjs <exported web dir> <webgpu|webgl2>
// Given a directory that is not an export (CI passes the built player), it reads the export's
// path from PATINA_CUES_EXPORT or target/cues-export-path.txt.
// The scene (build_scenes.py cues) keeps the camera on the player at (64, 96), so the bell at
// world (32, 96) is drawn at about (101..121, 60..86) and its clip moves it 64 px up, to the
// top of the view. Its wood (184, 144, 94) is drawn nowhere else. The scene's "tremor" kick holds
// the camera 4 px right for 160 script ticks (8 s), so the wood is drawn 4 px left, then back.
// The hold outlasts the 1 s swing by 7 s, so a slow software GPU, whose frame reads can take a
// second or more, still sees the swung bell while the view is shaken.
import assert from 'node:assert/strict';
import {existsSync} from 'node:fs';
import {readFile} from 'node:fs/promises';
import {openGame, count, annotate} from '../browser_verify/game.mjs';

const WOOD = [184, 144, 94];
const STANDING = [96, 56, 32, 36];
const SWUNG = [96, 0, 32, 28];
const CODES = ['script.message_unlocalized', 'script.haptic_not_played', 'script.runtime_error'];

const [given, backend] = process.argv.slice(2);
const bundle = existsSync(given + '/assets/scene.json') ? given
    : (await readFile(process.env.PATINA_CUES_EXPORT || 'target/cues-export-path.txt', 'utf8')).trim();
const document = JSON.parse(await readFile(bundle + '/assets/scene.json', 'utf8'));
assert.ok(document.scripts['behaviors/bell.pscript'].includes('patina.play_tween'));
assert.ok(document.scene.entities['2'].components['engine.tweens'].clips.swing, 'the export carries the clip');
const files = {'/assets/scene.json': 'application/json'};
for (const path of Object.keys(document.manifest.files))
    files['/assets/' + path] = path.endsWith('.png') ? 'image/png' : 'application/octet-stream';
const {browser, page, canvas, adapter, read, errors, logs} = await openGame(
    'authored_scene', [320, 180], bundle, backend, undefined, files);

// Wood pixels where the bell stands and where its swing ends, and the leftmost wood column.
let last = null;
function bell(p) {
    let standing = 0, swung = 0, left = 320;
    const inside = (b, x, y) => x >= b[0] && x < b[0] + b[2] && y >= b[1] && y < b[1] + b[3];
    for (let i = 0; i < p.length; i += 4) {
        if (!WOOD.every((v, k) => Math.abs(v - p[i + k]) <= 2)) continue;
        const j = i / 4, x = j % 320, y = Math.floor(j / 320);
        left = Math.min(left, x);
        if (inside(STANDING, x, y)) standing++;
        else if (inside(SWUNG, x, y)) swung++;
    }
    last = {standing, swung, left, wood: count(p, WOOD), reported: reported().length};
    return last;
}
const reported = () => logs.filter(l => l.includes('PATINA_SCRIPT_NOT_PLAYED'));
try {
    const before = await read([0, 0, 320, 180], p => {
        const b = bell(p);
        return b.standing >= 150 && b.swung === 0 && b; // about 189 when whole
    }, 'bell-standing');
    assert.deepEqual(reported(), [], 'nothing is reported before E');
    await canvas.click();
    await page.keyboard.press('e');
    // While the view shakes, the swung bell is drawn 4 px left of where it stood...
    const after = await read([0, 0, 320, 180], p => {
        const b = bell(p);
        return reported().length >= CODES.length && b.swung >= 150 && b.standing === 0
            && b.left === before.left - 4 && b;
    }, 'bell-swung-shaken');
    const shakes = logs.filter(l => l.includes('PATINA_CAMERA_SHAKE'));
    assert.equal(shakes.length, 1, 'one shake');
    assert.ok(/entity=2 preset=tremor start=started/.test(shakes[0]), shakes[0]);
    // ...and once the kick ends, back where the camera follows.
    const settled = await read([0, 0, 320, 180], p => {
        const b = bell(p);
        return b.swung >= 150 && b.left === before.left && b;
    }, 'bell-swung-settled');
    const codes = reported().map(l => l.match(/code=(\S+):/)[1]);
    assert.deepEqual(codes, CODES, 'each unplayed effect once, in order');
    assert.ok(logs.some(l => l.includes('PATINA_DIALOGUE Bell: Bong')));
    assert.ok(!reported().some(l => l.includes('script.tween_failed')), 'the tween played');
    assert.deepEqual(errors, []);
    console.log(JSON.stringify({backend, adapter: await adapter(), before, after, settled, codes}));
} catch (error) {
    console.error(logs.slice(-20));
    if (process.env.GITHUB_ACTIONS) annotate('cues ' + backend, {error: error.message, last, logs: logs.slice(-12)});
    throw error;
} finally {
    await browser.close();
}
