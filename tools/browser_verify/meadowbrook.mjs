// Walk the exported starter up to the cottage and talk to Rowan twice.
// node tools/browser_verify/meadowbrook.mjs <web export directory> webgpu|webgl2
import assert from 'node:assert/strict';
import {count, openGame} from './game.mjs';

const [bundle, backend] = process.argv.slice(2);
const {browser, page, canvas, read, logs, errors, selected} = await openGame(
    'authored_scene', [320, 180], bundle, backend, undefined, {
        '/assets/scene.json': 'application/json',
        '/assets/patina/starter_atlas.png': 'image/png',
    });

// Let real animation frames deliver each input and present it, advancing the browser
// clock in steps below the engine's 250 ms frame clamp. Screenshot latency must not
// decide how far the player walks or how long a line of dialogue stays visible.
const advance = steps => page.evaluate(async steps => {
    const frame = () => new Promise(resolve => requestAnimationFrame(resolve));
    for (let i = 0; i < steps; ++i) {
        window.meadowTime += 150;
        await frame();
        await frame();
    }
}, steps);

// The player stops with its foot box against the south edge of the painted wall
// at world y=0. Its feet are then at y=24, Rowan's at y=64. With the camera on
// the player, Rowan's green coat is 40 pixels below its usual centred position.
async function atWall(label) {
    return read([85, 0, 110, 135], pixels => {
        const coat = count(pixels.slice(110 * 110 * 4, 120 * 110 * 4), [62, 145, 53]);
        const cottage = count(pixels, [251, 233, 198]);
        const hat = count(pixels, [68, 154, 150]);
        return coat > 80 && cottage > 250 && hat > 60 && {coat, cottage, hat};
    }, label);
}

// Counts of lit pixels in the proportional bitmap font distinguish the hint,
// the wrapped greeting and the returning visitor's line independently of the log.
const banner = (ink, label) => read([12, 144, 296, 25], pixels =>
    count(pixels, [255, 255, 255]) === ink, label);

try {
    await read([0, 0, 320, 180], pixels =>
        count(pixels, [176, 234, 105]) > 10000 && count(pixels, [231, 195, 130]) > 10000
        && count(pixels, [232, 186, 88]) > 150, 'meadowbrook-spawn');
    await canvas.click();
    await page.evaluate(() => {
        window.meadowTime = performance.now();
        performance.now = () => window.meadowTime;
    });
    // 1.35 seconds west at 144 px/s from (64,96) clears the signpost.
    await page.keyboard.down('a');
    await advance(9);
    await page.keyboard.up('a');
    await page.keyboard.down('w');
    await advance(7);
    const stopped = await atWall('meadowbrook-cottage');
    await advance(5);
    assert.deepEqual(await atWall('meadowbrook-blocked'), stopped);
    await page.keyboard.up('w');
    await banner(154, 'meadowbrook-prompt');
    await page.keyboard.press('e');
    await advance(2);
    await banner(633, 'meadowbrook-first-visit');
    await page.keyboard.press('Space');
    await advance(2);
    await banner(537, 'meadowbrook-second-visit');
    const said = logs.filter(line => line.includes('PATINA_DIALOGUE '))
        .map(line => line.split('PATINA_DIALOGUE ')[1]);
    assert.deepEqual(said, [
        'Rowan: Welcome to Meadowbrook! The old bridge is east of here.',
        'Rowan: Take care near the tall grass north of the path!',
    ]);
    assert.deepEqual(errors, []);
    console.log(JSON.stringify({selected, stopped, said}));
} finally {
    await browser.close();
}
