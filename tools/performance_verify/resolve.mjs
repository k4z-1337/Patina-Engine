// Compare two profiled builds of build_scenes.py lit on one real browser backend.
// node tools/performance_verify/resolve.mjs <before web dir> <after web dir> webgpu|webgl2 <out>
import assert from 'node:assert/strict';
import {createHash} from 'node:crypto';
import {mkdir, readFile, writeFile} from 'node:fs/promises';
import {resolve} from 'node:path';
import {pathToFileURL} from 'node:url';
import {browserName} from '../browser_verify/engines.mjs';
import {webPlayer} from './authored.mjs';

const width = 960, height = 540;
const sha256 = bytes => createHash('sha256').update(bytes).digest('hex');

export function checkStaticLight({surface, markers}, label = 'after') {
    assert.ok(surface, 'Missing engine_render surface format');
    assert.match(surface.format, /^(Bgra|Rgba)8Unorm$/, 'This surface does not use raw lights resolve');
    assert.deepEqual(markers.map(m => m.presented), [64, 125]);
    for (const marker of markers) {
        assert.equal(marker.projection, 'orthogonal');
        assert.ok(marker.active && marker.actors === 1 && marker.sprites_drawn > 0);
        assert.deepEqual(marker.output_size, [width, height]);
        // The old weighted lerp could move the stationary x by one f32 step.
        // Only that build may report an adjacent x. Every captured byte must match.
        const step = 2 ** -17; // spacing of f32 values at 96
        const x = marker.camera?.[0];
        const expected = label === 'before' && (x === 96 - step || x === 96 + step) ? x : 96;
        assert.deepEqual(marker.camera, [expected, 128], 'Unexpected lit meadow camera');
    }
}

// The same two patches as export_verify/lit.mjs, at physical resolution.
export function checkPixels(before, after) {
    assert.equal(before.length, width * height * 4);
    assert.equal(after.length, before.length);
    const i = before.findIndex((byte, i) => byte !== after[i]);
    if (i >= 0) {
        const p = Math.floor(i / 4);
        assert.fail(`Pixel (${p % width}, ${Math.floor(p / width)}) ${'RGBA'[i % 4]} changed from ${before[i]} to ${after[i]}`);
    }
    const luma = (x, y) => {
        let sum = 0;
        for (let row = y * 3; row < (y + 32) * 3; row++) {
            for (let col = x * 3; col < (x + 32) * 3; col++) {
                const i = (row * width + col) * 4;
                sum += .299 * before[i] + .587 * before[i + 1] + .114 * before[i + 2];
            }
        }
        return sum / (96 * 96);
    };
    const near = luma(112, 106), far = luma(272, 8);
    assert.ok(far > 40 && near > far * 1.1, 'Missing lit meadow contrast');
    return {pixels: width * height, near, far, rgba_sha256: sha256(before)};
}

// Decode the original canvas screenshot at its own dimensions, with no resampling.
// Encode in the page to transfer a single string instead of two million JS numbers.
async function rgba(page, png) {
    const encoded = await page.evaluate(async ({png, width, height}) => {
        const image = await createImageBitmap(await (await fetch('data:image/png;base64,' + png)).blob());
        if (image.width !== width || image.height !== height) throw Error('Unexpected canvas dimensions');
        const ctx = new OffscreenCanvas(width, height).getContext('2d');
        ctx.drawImage(image, 0, 0);
        image.close();
        const bytes = ctx.getImageData(0, 0, width, height).data;
        let text = '';
        for (let i = 0; i < bytes.length; i += 16384)
            text += String.fromCharCode(...bytes.subarray(i, i + 16384));
        return btoa(text);
    }, {png: png.toString('base64'), width, height});
    return Buffer.from(encoded, 'base64');
}

async function main([before, after, backend, output]) {
    assert.ok(before && after && ['webgpu', 'webgl2'].includes(backend) && output,
        'Supply before and after lit web exports, webgpu or webgl2, and a results directory');
    assert.equal(browserName(), 'chromium');
    const prefix = resolve(output, 'resolve-' + backend);
    const hash = async (dir, file) => sha256(await readFile(resolve(dir, file)));
    const scene = await readFile(resolve(before, 'assets/scene.json'));
    const {scene: doc, manifest} = JSON.parse(scene);
    assert.equal(doc.name, 'Lit');
    assert.equal(sha256(scene), await hash(after, 'assets/scene.json'), 'Different scenes or manifests');
    const wasm = 'authored_scene_bg.wasm';
    const baseline = await hash(before, wasm), candidate = await hash(after, wasm);
    assert.notEqual(baseline, candidate, 'Identical player binaries');
    await mkdir(output, {recursive: true});
    async function frame(dir, label) {
        let pixels;
        const run = await webPlayer(dir, backend, manifest, false, async ({canvas, page}, capture) => {
            checkStaticLight(capture, label);
            if (backend === 'webgpu') {
                const format = await canvas.evaluate(c => c.getContext('webgpu').getConfiguration().format);
                assert.equal(format, capture.surface.format.toLowerCase());
            }
            const png = await canvas.screenshot();
            await writeFile(prefix + '-' + label + '.png', png);
            pixels = await rgba(page, png);
        });
        return {pixels, browser: run.browser, surface: run.surface, cameras: run.markers.map(m => m.camera)};
    }
    const a = await frame(before, 'before'), b = await frame(after, 'after');
    assert.deepEqual(a.browser, b.browser);
    assert.equal(a.surface.format, b.surface.format);
    const summary = {backend, browser: b.browser, surface: b.surface, camera: b.cameras.at(-1),
        camera_markers: {baseline: a.cameras, candidate: b.cameras},
        scene_sha256: sha256(scene), wasm_sha256: {baseline, candidate}, ...checkPixels(a.pixels, b.pixels)};
    await writeFile(prefix + '.json', JSON.stringify(summary, null, 2) + '\n');
    console.log(JSON.stringify(summary));
}

if (process.argv[1] && import.meta.url === pathToFileURL(process.argv[1]).href)
    await main(process.argv.slice(2));
