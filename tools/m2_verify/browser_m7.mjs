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
<link rel="icon" href="data:,">
<style>html,body {margin:0; overflow:hidden} canvas {display:block;width:100vw;height:100vh;outline:none}</style>
<canvas id="engine-canvas" tabindex="0"></canvas>
<script type="module">
import init from "./first_light_3d.js";
history.replaceState({}, "", "/?smoke_clock=9.5&smoke_transition=1");
init().catch(e => { if (!String(e).includes("Using exceptions for control flow")) throw e; });
</script>`;

const fullSize = {width:640, height:360};
const oddSize = {width:773, height:437};
let game, apertures;
const evidence = {backend, frames: [], apertureDeltas: []};
const transitions = {backend, frames: [], apertureDeltas: []};
const transitionDir = join(dir, 'transitions');

// openGame keeps a rolling diagnostic tail. Cursor positions for proof events
// must survive unrelated driver output and the initial load.
const markers = [];
let consoleFailure;
function beforeLoad(page) {
    page.on('console', message => {
        const text = message.text();
        // The example can still reach READY after omitting a failed GLB.
        if (message.type() === 'error' || text.includes('first_light_3d: failed to decode in-memory astrolabe .glb')) {
            consoleFailure ??= 'console.' + message.type() + ': ' + text;
        }
        if (/\[first_light_(?:3d_ready|resolution)\]|first_light_3d: clock paused =/.test(text)) {
            markers.push(text);
        }
    });
}
function assertHealthy() {
    if (consoleFailure) throw Error(consoleFailure);
    assert.deepEqual(game.errors, []);
}
function fieldsOf(line) {
    return Object.fromEntries([...line.matchAll(/(\w+)=([^\s]+)/g)].map(m => [m[1], m[2]]));
}
function checkReady(line, selected) {
    const fields = fieldsOf(line);
    const expected = {
        backend: 'Some(' + selected.backend + ')', scene: '320x180x2',
        submeshes: '27', local_lights: '5', shadow_passes: '2',
        atlas_bytes: String(8 * 1024 * 1024), bloom_levels: '3', sky_drawn: 'true',
    };
    for (const [key, value] of Object.entries(expected)) {
        assert.equal(fields[key], value, 'Unexpected READY ' + key + ' in ' + line);
    }
    // Batching can change the number of draws without changing the courtyard.
    // Preserve the exact counters in the receipt and require work in both passes.
    for (const key of ['draws_3d', 'shadow_draws']) {
        assert.match(fields[key], /^[1-9]\d*$/, 'Expected a positive READY ' + key + ' in ' + line);
    }
    return fields;
}
async function untilLog(pattern, after = 0) {
    const deadline = Date.now() + 60000;
    for (;;) {
        assertHealthy();
        const line = markers.slice(after).find(text => pattern.test(text));
        if (line) return line;
        if (Date.now() > deadline) throw Error('Missing ' + pattern + '\n' + game.logs.slice(-15).join('\n'));
        await game.page.waitForTimeout(75);
    }
}
async function sample(label, mode, requested, action, {
    scale=1, overlay=0, grade=false, size=fullSize, probe=false, phase='open', after=0,
}={}) {
    const {page, canvas, selected} = game;
    const offset = action ? markers.length : after;
    if (action) await action();
    const pattern = phase === 'held' ? /\[first_light_resolution\].* phase=held / : /\[first_light_resolution\]/;
    const line = await untilLog(pattern, offset);
    const {phase:actualPhase, frame, ...fields} = fieldsOf(line);
    assert.equal(actualPhase, phase);
    console.log(label, line);
    assert.equal(fields.mode, mode);
    assert.equal(fields.requested, String(requested));
    assert.equal(fields.scale, mode === 'pixel' ? '0' : String(scale));
    assert.equal(fields.output, size.width + 'x' + size.height);
    assert.equal(fields.backend, 'Some(' + selected.backend + ')');
    assert.equal(fields.sky, 'true');
    assert.equal(Number(fields.shadows), 2);
    assert.ok(Number(fields.bloom) > 0);
    for (const key of ['color4', 'depth4']) {
        assert.ok(['true', 'false'].includes(fields[key]), label + ' missing or invalid ' + key);
    }
    if (mode === 'native') {
        const support = {color4:fields.color4, depth4:fields.depth4};
        evidence.nativeSupport ??= support;
        assert.deepEqual(support, evidence.nativeSupport, 'MSAA capabilities changed between frames');
    }
    const fallback = requested !== 4 ? 'none' : fields.color4 === 'false'
        ? 'msaa4_color_unsupported' : fields.depth4 === 'false' ? 'msaa4_depth_unsupported' : 'none';
    assert.equal(fields.fallback, fallback);
    assert.equal(fields.samples, fallback === 'none' ? String(requested) : '1');
    const dimensions = [size.width, size.height];
    const pixels = dimensions.map(n => Math.max(1, Math.round(n * scale))).join('x');
    assert.equal(fields.pixels, mode === 'pixel' ? '320x180' : pixels);
    assert.equal(fields.overlay, String(overlay));
    assert.equal(fields.grade, String(grade));
    if (backend === 'webgpu') await watchDevice(canvas);
    if (probe) {
        assert.equal(fields.samples, '4');
        assert.equal(fields.fallback, 'none');
        assert.match(frame, /^[1-9][0-9]*$/);
        assert.ok(BigInt(frame) > BigInt(transitions.frames.at(-1)?.frame ?? '0'), 'Stale draw for ' + label);
        assert.ok(await canvas.evaluate((c, backend) => {
            if (backend === 'webgl2') return c.getContext('webgl2')?.isContextLost() === false;
            const device = c.getContext('webgpu')?.getConfiguration()?.device;
            return !!device && device === c.__patinaObservedDevice;
        }, backend), 'Lost or unobserved game device');
    }
    // Wait for presentation, then inspect the screenshot, not the GPU buffer.
    await page.evaluate(() => new Promise(done => requestAnimationFrame(() => requestAnimationFrame(() => done()))));
    assert.deepEqual(await canvas.evaluate(c => [c.width, c.height]), dimensions);
    const png = await canvas.screenshot({timeout: 60000});
    const facts = await apertures.evaluate(async (frames, {label, encoded, covered}) => {
        const bitmap = await createImageBitmap(await (await fetch('data:image/png;base64,' + encoded)).blob());
        const {width, height} = bitmap;
        const ctx = new OffscreenCanvas(width, height).getContext('2d');
        ctx.drawImage(bitmap, 0, 0);
        bitmap.close();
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
        const aperture = [left, top, step*320, step*180];
        const image = ctx.getImageData(...aperture);
        frames.set(label, image);
        const center = (40 * image.width + 40) * 4;
        const badgeCenter = Array.from(image.data.subarray(center, center+3));
        const facts = {width, height, colors: colors.size, variation, bars, barPixels, aperture, badgeCenter};
        if (covered) {
            const p = image.data;
            facts.coverPixels = 0;
            for (let i = 0; i < p.length; i += 4) {
                if (p[i] === 42 && p[i+1] === 82 && p[i+2] === 162 && p[i+3] === 255) facts.coverPixels++;
            }
        }
        return facts;
    }, {label, encoded:png.toString('base64'), covered:phase !== 'open'});
    await writeFile(join(probe ? transitionDir : dir, label + '.png'), png);
    assert.deepEqual(facts.bars, [], 'A world or grade pass leaked into the letterbox');
    assert.deepEqual([facts.width, facts.height], dimensions);
    assert.deepEqual(facts.aperture, size === oddSize ? [66, 38, 640, 360] : [0, 0, 640, 360]);
    assert.equal(facts.barPixels, size.width * size.height - 640 * 360);
    if (phase === 'open') {
        if (overlay) {
            const [r,g,b] = facts.badgeCenter;
            assert.ok(r >= 230 && g >= 220 && b >= 150, label + ' missing bright sun ' + facts.badgeCenter);
        }
        assert.ok(facts.colors > 256 && facts.variation > facts.width * 2, JSON.stringify(facts));
    } else {
        assert.ok(probe);
        assert.equal(facts.coverPixels, 640 * 360, JSON.stringify(facts));
        assert.equal(facts.colors, 2);
    }
    const sha256 = createHash('sha256').update(png).digest('hex');
    const shot = {label, fields, ...facts, sha256};
    if (probe) transitions.frames.push({...shot, frame, phase});
    else evidence.frames.push(shot);
    assertHealthy();
    return sha256;
}

// Count visible changes in the decoded, aligned 640×360 aperture. An eight-level
// channel delta ignores rounding noise. The sun is a 21×21 sprite at (10,10)
// on the 320×180 grid, so its footprint at 2× is [20,62) in each direction.
async function checkChange(from, to, effect, receipt=evidence) {
    const delta = await apertures.evaluate((frames, [from, to]) => {
        const a = frames.get(from).data;
        const b = frames.get(to).data;
        let badge = 0, world = 0;
        for (let i = 0; i < a.length; i += 4) {
            if (Math.max(Math.abs(a[i]-b[i]), Math.abs(a[i+1]-b[i+1]), Math.abs(a[i+2]-b[i+2])) < 8) continue;
            const x = (i/4) % 640, y = Math.floor(i/(4*640));
            if (x >= 20 && x < 62 && y >= 20 && y < 62) badge++;
            else world++;
        }
        return {from, to, minChannelDelta:8, badge, world};
    }, [from, to]);
    receipt.apertureDeltas.push(delta);
    const detail = JSON.stringify(delta);
    if (effect === 'overlay') {
        assert.ok(delta.badge >= 512 && delta.world < 128, 'Expected a localized sun ' + detail);
    } else if (effect === 'grade') {
        assert.ok(delta.badge >= 64 && delta.world >= 10000, 'Expected grading over sun and scene ' + detail);
    } else {
        assert.ok(delta.world >= 256, 'Expected a visible change in the scene ' + detail);
    }
}

// Start and finish on the original resized-half frame. Keep its receipt
// independent, including when a real adapter only supports one sample.
async function checkTransitions(badge, grade) {
    const half = evidence.frames.at(-1);
    assert.equal(half.label, 'resized-half');
    await mkdir(transitionDir, {recursive:true});
    Object.assign(transitions, {
        browser:evidence.browser, adapter:evidence.adapter, wgpu:evidence.wgpu,
        reference:{label:half.label, sha256:half.sha256},
    });
    if (half.fields.samples !== '4') {
        transitions.unavailable = half.fields.fallback;
        console.log('M7_TRANSITIONS_UNAVAILABLE', transitions.unavailable);
        return;
    }
    const opts = {probe:true, scale:0.5, size:oddSize, grade:true};
    const toggle = () => game.page.keyboard.press('v');
    const draw = (label, action, extra) => sample(label, 'native', 4, action, {...opts, ...extra});
    const run = async (name, action, overlay) => {
        const before = await draw(name + '-before', action, {overlay});
        // The second render marker can arrive during the first screenshot.
        const after = markers.length;
        const covered = await draw(name + '-cover', toggle, {overlay, phase:'cover'});
        const held = await draw(name + '-held', null, {overlay, phase:'held', after});
        assert.equal(held, covered, 'Completed cover changed without an input');
        assert.equal(await draw(name + '-restored', toggle, {overlay}), before, 'Cover did not clear');
        return {before, covered};
    };
    const world = await run('world', grade, 0);
    const sun = await run('badge', badge, 1);
    assert.notEqual(world.before, half.sha256, 'Grade left the plain world unchanged');
    assert.equal(sun.covered, world.covered, 'Sprite leaked through the cover');
    await draw('badge-ungraded', grade, {overlay:1, grade:false});
    assert.equal(await draw('plain-again', badge, {grade:false}), half.sha256);
    await checkChange('badge-ungraded', 'badge-before', 'grade', transitions);
    await checkChange('world-before', 'badge-before', 'overlay', transitions);
    await checkChange('plain-again', 'badge-ungraded', 'overlay', transitions);
}

try {
    await writeFile(join(web, 'index.html'), html);
    for (const ext of ['.js', '_bg.wasm']) await copyFile(join(bundle, name + ext), join(web, name + ext));
    game = await openGame(name, [320, 180], web, backend, beforeLoad);
    const {page, canvas, browser, selected} = game;
    apertures = await page.evaluateHandle(() => new Map());
    evidence.adapter = await game.adapter();
    evidence.wgpu = selected;
    evidence.browser = browser.version();
    evidence.ready = checkReady(await untilLog(/\[first_light_3d_ready\]/), selected);
    console.log(JSON.stringify(evidence));
    await canvas.focus();
    const pauseOffset = markers.length;
    await page.keyboard.press('Space');
    await untilLog(/clock paused = true, frozen_hour = 9.5000/, pauseOffset);
    const cycle = () => page.keyboard.press('r');
    const pixel = await sample('pixel', 'pixel', 1);
    const native = await sample('native', 'native', 1, cycle);
    const four = await sample('native4', 'native', 4, cycle);
    assert.notEqual(pixel, native, 'Native route still shows pixel image');
    await checkChange('pixel', 'native');
    if (evidence.frames.at(-1).fields.samples === '4') {
        assert.notEqual(native, four, 'No visible MSAA change');
        await checkChange('native', 'native4');
    } else {
        assert.equal(native, four, 'MSAA fallback changed the frozen single-sample frame');
    }
    const scale = () => page.keyboard.press('t');
    const badge = () => page.keyboard.press('o');
    const grade = () => page.keyboard.press('g');
    const half = await sample('half', 'native', 4, scale, {scale:0.5});
    const large = await sample('supersampled', 'native', 4, scale, {scale:1.5});
    assert.notEqual(half, four);
    assert.notEqual(large, four);
    await checkChange('native4', 'half');
    await checkChange('native4', 'supersampled');
    await checkChange('half', 'supersampled');
    assert.equal(await sample('full', 'native', 4, scale), four);
    const overlay = await sample('overlay', 'native', 4, badge, {overlay:1});
    assert.notEqual(overlay, four);
    const both = {overlay:1, grade:true};
    const graded = await sample('graded', 'native', 4, grade, both);
    assert.notEqual(graded, overlay);
    await checkChange('full', 'overlay', 'overlay');
    await checkChange('overlay', 'graded', 'grade');
    await sample('resized-graded', 'native', 4, () => page.setViewportSize(oddSize), {...both, size:oddSize});
    await sample('resized-overlay', 'native', 4, grade, {overlay:1, size:oddSize});
    const resized = await sample('resized', 'native', 4, badge, {size:oddSize});
    await checkChange('resized-graded', 'resized-overlay', 'grade');
    await checkChange('resized-overlay', 'resized', 'overlay');
    await sample('resized-half', 'native', 4, scale, {scale:0.5, size:oddSize});
    await checkTransitions(badge, grade);
    await sample('resized-supersampled', 'native', 4, scale, {scale:1.5, size:oddSize});
    await checkChange('resized', 'resized-half');
    await checkChange('resized', 'resized-supersampled');
    await checkChange('resized-half', 'resized-supersampled');
    assert.equal(await sample('resized-full', 'native', 4, scale, {size:oddSize}), resized,
        'Scale round trip changed the frozen letterboxed image');
    const restored = await sample('restored', 'native', 4, () => page.setViewportSize(fullSize));
    assert.equal(restored, four, 'Resize changed the frozen native frame');
    assert.equal(await sample('pixel-again', 'pixel', 1, cycle), pixel, 'Round trip changed the pixel route');
    assertHealthy();
    await writeFile(join(transitionDir, 'receipt.json'), JSON.stringify(transitions, null, 2) + '\n');
    if (!transitions.unavailable) console.log('M7_TRANSITIONS_PASS', selected.backend, transitions.frames.length);
    await writeFile(join(dir, 'receipt.json'), JSON.stringify(evidence, null, 2) + '\n');
    console.log('M7_BROWSER_PASS', selected.backend);
} finally {
    if (game) {
        const lines = [...game.logs, ...game.errors];
        if (consoleFailure) lines.push(consoleFailure);
        await writeFile(join(dir, 'console.log'), lines.join('\n') + '\n');
        await game.browser.close();
    }
    await rm(web, {recursive: true, force: true});
}
