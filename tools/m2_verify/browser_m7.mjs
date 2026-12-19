// Exercise the real First Light canvas. Build first_light_3d with mesh3d for
// wasm32-unknown-unknown, then run wasm-bindgen --target web --no-typescript.
// node tools/m2_verify/browser_m7.mjs <bindgen-directory> <evidence-directory> webgpu|webgl2
import assert from 'node:assert/strict';
import {createHash} from 'node:crypto';
import {copyFile, mkdir, mkdtemp, rm, writeFile} from 'node:fs/promises';
import {join, resolve} from 'node:path';
import {openGame} from '../browser_verify/game.mjs';
import {watchDevice} from '../browser_verify/engines.mjs';

const [bundle, out, backend] = process.argv.slice(2);
assert.ok(bundle && out && ['webgpu', 'webgl2'].includes(backend),
    'Expected a wasm-bindgen directory, an output directory and webgpu or webgl2');
const dir = resolve(out, backend);
await mkdir(dir, {recursive: true});
const web = await mkdtemp(join(dir, 'serve-'));
const name = 'first_light_3d';
const html = `<!doctype html><meta charset="utf-8"><title>Patina First Light</title>
<style>html,body {margin:0; overflow:hidden} canvas {display:block;width:100vw;height:100vh;outline:none}</style>
<canvas id="engine-canvas" tabindex="0"></canvas>
<script type="module">
import init from "./first_light_3d.js";
history.replaceState({}, "", "/?smoke_clock=9.5");
init().catch(e => { if (!String(e).includes("Using exceptions for control flow")) throw e; });
</script>`;

let game;
const evidence = {backend, frames: []};
async function untilLog(pattern, after = 0) {
    const deadline = Date.now() + 60000;
    for (;;) {
        assert.deepEqual(game.errors, []);
        const line = game.logs.slice(after).find(text => pattern.test(text));
        if (line) return line;
        if (Date.now() > deadline) throw Error('Missing ' + pattern + '\n' + game.logs.slice(-15).join('\n'));
        await game.page.waitForTimeout(75);
    }
}
async function sample(label, mode, requested, action, {scale=1, overlay=0, grade=false}={}) {
    const {page, canvas, logs, errors, selected} = game;
    const offset = action ? logs.length : 0;
    if (action) await action();
    const line = await untilLog(/\[first_light_resolution\]/, offset);
    const fields = Object.fromEntries([...line.matchAll(/(\w+)=([^\s]+)/g)].map(m => [m[1], m[2]]));
    console.log(label, line);
    assert.equal(fields.mode, mode);
    assert.equal(Number(fields.requested), requested);
    assert.equal(fields.backend, 'Some(' + selected.backend + ')');
    assert.equal(fields.sky, 'true');
    assert.equal(Number(fields.shadows), 2);
    assert.ok(Number(fields.bloom) > 0);
    const fallback = requested !== 4 ? 'none' : fields.color4 !== 'true'
        ? 'msaa4_color_unsupported' : fields.depth4 !== 'true' ? 'msaa4_depth_unsupported' : 'none';
    assert.equal(fields.fallback, fallback);
    assert.equal(Number(fields.samples), fallback === 'none' ? requested : 1);
    const dimensions = fields.output.split('x').map(Number);
    const pixels = dimensions.map(n => Math.max(1, Math.round(n * scale))).join('x');
    assert.equal(fields.pixels, mode === 'pixel' ? '320x180' : pixels);
    assert.equal(fields.overlay, String(overlay));
    assert.equal(fields.grade, String(grade));
    if (backend === 'webgpu') await watchDevice(canvas);
    // Wait for presentation, then inspect the screenshot, not the GPU buffer.
    await page.evaluate(() => new Promise(done => requestAnimationFrame(() => requestAnimationFrame(() => done()))));
    const png = await canvas.screenshot({timeout: 60000});
    const facts = await page.evaluate(async encoded => {
        const bitmap = await createImageBitmap(await (await fetch('data:image/png;base64,' + encoded)).blob());
        const {width, height} = bitmap;
        const ctx = new OffscreenCanvas(width, height).getContext('2d');
        ctx.drawImage(bitmap, 0, 0);
        const pixels = ctx.getImageData(0, 0, width, height).data;
        const colors = new Set();
        let variation = 0;
        for (let i = 0; i < pixels.length; i += 4) {
            colors.add(pixels[i] * 65536 + pixels[i+1] * 256 + pixels[i+2]);
            if (i >= 4 && Math.abs(pixels[i] - pixels[i-4]) > 3) variation++;
        }
        const bars = [];
        const step = Math.min(Math.floor(width / 320), Math.floor(height / 180));
        const left = Math.floor((width - step*320)/2);
        const top = Math.floor((height - step*180)/2);
        for (let i = 0; i < width*height; i++) {
            const x = i % width, y = Math.floor(i / width);
            if (x >= left && x < left+step*320 && y >= top && y < top+step*180) continue;
            const [r,g,b,a] = pixels.subarray(i*4,i*4+4);
            if (r!==14 || g!==18 || b!==28 || a!==255) {
                bars.push({x,y,r,g,b,a});
                if (bars.length===5) break;
            }
        }
        const barPixels = width * height - step * step * 320 * 180;
        return {width, height, colors: colors.size, variation, bars, barPixels};
    }, png.toString('base64'));
    await writeFile(join(dir, label + '.png'), png);
    assert.deepEqual(facts.bars, [], 'A world or grade pass leaked into the letterbox');
    assert.equal(facts.width + 'x' + facts.height, fields.output);
    assert.ok(facts.colors > 256 && facts.variation > facts.width * 2, JSON.stringify(facts));
    const sha256 = createHash('sha256').update(png).digest('hex');
    evidence.frames.push({label, fields, ...facts, sha256});
    assert.deepEqual(errors, []);
    return sha256;
}

try {
    await writeFile(join(web, 'index.html'), html);
    for (const ext of ['.js', '_bg.wasm']) await copyFile(join(bundle, name + ext), join(web, name + ext));
    game = await openGame(name, [320, 180], web, backend);
    const {page, canvas, browser, errors, selected} = game;
    evidence.adapter = await game.adapter();
    evidence.wgpu = selected;
    evidence.browser = browser.version();
    console.log(JSON.stringify(evidence));
    await untilLog(/\[first_light_3d_ready\]/);
    await canvas.focus();
    await page.keyboard.press('Space');
    await untilLog(/clock paused = true, frozen_hour = 9.5000/);
    const cycle = () => page.keyboard.press('r');
    const pixel = await sample('pixel', 'pixel', 1);
    const native = await sample('native', 'native', 1, cycle);
    const four = await sample('native4', 'native', 4, cycle);
    assert.notEqual(pixel, native, 'Native route still shows pixel image');
    if (evidence.frames.at(-1).fields.samples === '4') assert.notEqual(native, four, 'No visible MSAA change');
    const scale = () => page.keyboard.press('t');
    const badge = () => page.keyboard.press('o');
    const grade = () => page.keyboard.press('g');
    const half = await sample('half', 'native', 4, scale, {scale:0.5});
    const large = await sample('supersampled', 'native', 4, scale, {scale:1.5});
    assert.notEqual(half, four);
    assert.notEqual(large, four);
    assert.equal(await sample('full', 'native', 4, scale), four);
    const overlay = await sample('overlay', 'native', 4, badge, {overlay:1});
    assert.notEqual(overlay, four);
    const both = {overlay:1, grade:true};
    const graded = await sample('graded', 'native', 4, grade, both);
    assert.notEqual(graded, overlay);
    await sample('resized-graded', 'native', 4, () => page.setViewportSize({width: 773, height: 437}), both);
    await sample('resized-overlay', 'native', 4, grade, {overlay:1});
    await sample('resized', 'native', 4, badge);
    const restored = await sample('restored', 'native', 4, () => page.setViewportSize({width: 640, height: 360}));
    assert.equal(restored, four, 'Resize changed the frozen native frame');
    assert.equal(await sample('pixel-again', 'pixel', 1, cycle), pixel, 'Round trip changed the pixel route');
    assert.deepEqual(errors, []);
    await writeFile(join(dir, 'receipt.json'), JSON.stringify(evidence, null, 2) + '\n');
    console.log('M7_BROWSER_PASS', selected.backend);
} finally {
    if (game) {
        await writeFile(join(dir, 'console.log'), [...game.logs, ...game.errors].join('\n') + '\n');
        await game.browser.close();
    }
    await rm(web, {recursive: true, force: true});
}
