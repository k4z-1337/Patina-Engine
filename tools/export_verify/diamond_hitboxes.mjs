// Run after diamond_hitboxes.py. Use the same small map, actor, obstacles and
// atlas coordinates as Studio's diamond_tests/hitboxes.rs GPU proof.
// node tools/export_verify/diamond_hitboxes.mjs <proof directory> webgpu|webgl2
import assert from 'node:assert/strict';
import {readFile} from 'node:fs/promises';
import {resolve} from 'node:path';
import {pathToFileURL} from 'node:url';
import {openGame} from '../browser_verify/game.mjs';

const region = [136, 28, 88, 88];
const flag = [222, 47, 99];

async function explorer(page, bundle) {
    const atlas = await readFile(resolve(bundle, 'assets/patina/starter_atlas.png'));
    return page.evaluate(async b64 => {
        const image = await createImageBitmap(await (await fetch('data:image/png;base64,' + b64)).blob());
        const ctx = new OffscreenCanvas(image.width, image.height).getContext('2d');
        ctx.drawImage(image, 0, 0);
        image.close();
        return Array.from(ctx.getImageData(0, 96, 31, 66).data);
    }, atlas.toString('base64'));
}

// The 4x4 map pins logical (0,0) to (160,90). Right advances (x,-x),
// so horizontal motion in the image measures logical x directly.
export function inspect(pixels, hero, dx) {
    const [left, top, width, height] = region;
    assert.equal(pixels.length, width * height * 4);
    const counts = {dx, flag: 0, explorer: 0, overRear: 0};
    for (let y = top; y < top + height; y++) for (let x = left; x < left + width; x++) {
        const i = 4 * ((y - top) * width + x - left);
        const match = (ref, start) => [0, 1, 2].every(k => Math.abs(pixels[i + k] - ref[start + k]) <= 2);
        // The actor has a [16,56] pivot. In the paired case, flags occupy
        // two rectangles at (184,38) and (184,46) with feet behind and in
        // front of the explorer, respectively.
        const inside = hero ? x >= 184 && x < 216 && y >= 38 && y < 110 :
            x >= 144 + dx && x < 176 + dx && y >= 34 && y < 98;
        const u = x - 145 - dx, v = y - 32;
        if (hero && u >= 0 && u < 31 && v >= 0 && v < 66 && (!inside || y < 46)) {
            const j = 4 * (31 * v + u);
            if (hero[j + 3] === 255) {
                if (!match(hero, j)) return {wrong: 'explorer', x, y, got: pixels.slice(i, i + 3)};
                counts.explorer++;
                if (inside) counts.overRear++;
                continue;
            }
            if (hero[j + 3] !== 0) continue; // blended edge
        }
        if (match(flag, 0) !== inside) return {wrong: inside ? 'flag' : 'outside flag', x, y, got: pixels.slice(i, i + 3)};
        if (inside) counts.flag++;
    }
    if (hero) {
        assert.ok(counts.explorer > 50 && counts.flag >= 32 * 64);
        if (dx) assert.ok(counts.overRear > 0, 'No opaque explorer pixels over the rear flag');
    } else assert.equal(counts.flag, 32 * 64);
    return counts;
}

async function exercise(name, bundle, backend) {
    const {scene, manifest} = JSON.parse(await readFile(resolve(bundle, 'assets/scene.json'), 'utf8'));
    assert.equal(scene.properties.game_projection, 'isometric_2_to_1');
    assert.equal(scene.tile_size, 32);
    const files = {'/assets/scene.json': 'application/json'};
    for (const path of Object.keys(manifest.files))
        files['/assets/' + path] = path.endsWith('.png') ? 'image/png' : 'application/octet-stream';
    const {browser, page, canvas, read, selected, adapter, errors, logs} =
        await openGame('authored_scene', [320, 180], bundle, backend,
            page => page.setViewportSize({width: 960, height: 540}), files);
    let observed;
    try {
        const hero = name === 'obstacle' ? await explorer(page, bundle) : null;
        const prefix = 'diamond-' + name;
        const expect = dx => pixels => {
            observed = inspect(pixels, hero, dx);
            return !observed.wrong && observed;
        };
        await canvas.focus();
        const spawn = await read(region, expect(0), prefix + '-spawn');
        await page.keyboard.down('ArrowRight');
        try {
            const dx = hero ? 32 : 24;
            const stop = await read(region, expect(dx), prefix + '-corner');
            // A passing actor might cross the expected point for one frame.
            // Require the first later frame to agree while Right remains down.
            await page.waitForTimeout(550);
            const held = await read(region, pixels => inspect(pixels, hero, dx), prefix + '-held');
            assert.deepEqual(held, stop);
            assert.deepEqual(errors, []);
            console.log(JSON.stringify({name, backend, selected, adapter: await adapter(), spawn, stop, held}));
        } finally {
            await page.keyboard.up('ArrowRight');
        }
    } catch (error) {
        console.error(name, observed, logs.slice(-15));
        throw error;
    } finally {
        await browser.close();
    }
}

if (process.argv[1] && import.meta.url === pathToFileURL(process.argv[1]).href) {
    const [out, backend] = process.argv.slice(2);
    const bundles = JSON.parse(await readFile(resolve(out, 'web.json'), 'utf8'));
    for (const name of ['actor', 'obstacle']) await exercise(name, resolve(out, bundles[name]), backend);
}
