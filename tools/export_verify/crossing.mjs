// Real presentations of the "crossing" MCP project. The screenshots have no overlays.
// node tools/export_verify/crossing.mjs <web export dir> webgpu|webgl2 [proof dir]
// node tools/export_verify/crossing.mjs <Linux exported executable> vulkan [proof dir]
import assert from 'node:assert/strict';
import {execFileSync, spawn} from 'node:child_process';
import {once} from 'node:events';
import {mkdir, readFile, writeFile} from 'node:fs/promises';
import {dirname, resolve} from 'node:path';
import {createInterface} from 'node:readline';
import {setTimeout as delay} from 'node:timers/promises';
import {fileURLToPath, pathToFileURL} from 'node:url';
import {openGame} from '../browser_verify/game.mjs';
import {browserName, watchDevice} from '../browser_verify/engines.mjs';

const [input, backend, output = process.env.PATINA_BROWSER_ARTIFACTS] = process.argv.slice(2);
const W = 320, H = 180, scale = 3;
const size = {width: W * scale, height: H * scale};
const proof = name => resolve(output, 'crossing-' + backend + '-' + name);

// Playwright also runs this function in the page. A moving camera can put a
// texel boundary inside a 3x3 cell. Even with smoothing disabled, drawImage
// can pick different neighbours when shrinking the screenshot. Read the
// centre of each cell explicitly on both browser and desktop.
export function sampleCenters({data, width, height}, {width: cols, height: rows, scale}) {
    if (scale !== 1 && scale !== 3) throw Error(`Expected 1x atlas or 3x screenshot, got ${scale}x`);
    if (width !== cols * scale || height !== rows * scale)
        throw Error(`Crossing image expected ${cols * scale}x${rows * scale}, got ${width}x${height}`);
    if (data.length !== width * height * 4)
        throw Error(`Expected ${width * height * 4} RGBA bytes, got ${data.length}`);
    if (scale === 1) return Array.from(data);
    const pixels = [];
    for (let y = 1; y < height; y += scale) for (let x = 1; x < width; x += scale) {
        const i = 4 * (y * width + x);
        pixels.push(data[i], data[i + 1], data[i + 2], data[i + 3]);
    }
    return pixels;
}

async function chromium(dir, manifest, atlasFile) {
    assert.equal(browserName(), 'chromium');
    const files = {'/assets/scene.json': 'application/json'};
    for (const name of Object.keys(manifest.files))
        files['/assets/' + name] = name.endsWith('.png') ? 'image/png' : 'application/octet-stream';
    const game = await openGame('authored_scene', [W, H], dir, backend, page => page.setViewportSize(size), files);
    const {page, browser, canvas, selected, logs, errors} = game;
    const decode = async (png, width, height, scale = 1) => {
        const rgba = await page.evaluateHandle(async b64 => {
            const image = await createImageBitmap(await (await fetch('data:image/png;base64,' + b64)).blob());
            try {
                const {width, height} = image;
                const ctx = new OffscreenCanvas(width, height).getContext('2d');
                ctx.drawImage(image, 0, 0);
                return ctx.getImageData(0, 0, width, height);
            } finally {
                image.close();
            }
        }, png.toString('base64'));
        try {
            return Buffer.from(await rgba.evaluate(sampleCenters, {width, height, scale}));
        } finally {
            await rgba.dispose();
        }
    };
    try {
        assert.equal(selected.backend, backend === 'webgpu' ? 'BrowserWebGpu' : 'Gl');
        if (backend === 'webgpu') await watchDevice(canvas);
        await canvas.focus();
        const clip = await canvas.boundingBox();
        assert.equal(clip.width, size.width);
        assert.equal(clip.height, size.height);
        return {
            selected, browser: browser.version(), adapter: await game.adapter(),
            atlas: await decode(await readFile(atlasFile), 512, 256),
            async frame() {
                const png = await page.screenshot({clip});
                assert.deepEqual(errors, [], logs.slice(-10).join('\n'));
                return {pixels: await decode(png, W, H, scale), png};
            },
            right: down => page.keyboard[down ? 'down' : 'up']('ArrowRight'),
            save: (frame, path) => writeFile(path, frame.png),
            close: () => browser.close(),
        };
    } catch (error) {
        await browser.close();
        throw error;
    }
}

export async function vulkan(atlasFile, executable = input) {
    const atlas = execFileSync('ffmpeg', ['-loglevel', 'error', '-i', atlasFile,
        '-pix_fmt', 'rgba', '-threads', '1', '-f', 'rawvideo', '-']);
    const helper = fileURLToPath(new URL('crossing_desktop.py', import.meta.url));
    const child = spawn('python3', ['-B', helper, resolve(executable)], {stdio: ['pipe', 'pipe', 'inherit']});
    const closed = once(child, 'close');
    const lines = createInterface({input: child.stdout})[Symbol.asyncIterator]();
    async function next(command) {
        if (command) child.stdin.write(command + '\n');
        const {value, done} = await lines.next();
        assert.ok(!done, 'The Vulkan window helper exited before returning a frame');
        return JSON.parse(value);
    }
    async function close() {
        child.stdin.end();
        const [status] = await closed;
        assert.equal(status, 0, 'Vulkan capture failed');
    }
    try {
        const selected = await next();
        assert.equal(selected.backend, 'Vulkan');
        return {
            selected, adapter: selected.adapter, atlas, close,
            async frame() {
                const {frame, elapsedMs, peakRssKiB} = await next('frame');
                const raw = Buffer.from(frame, 'base64');
                const pixels = Buffer.from(sampleCenters({...size, data: raw}, {width: W, height: H, scale}));
                return {pixels, raw, elapsedMs, peakRssKiB};
            },
            right: async down => assert.ok((await next(down ? 'down' : 'up')).ok),
            save(frame, path) {
                execFileSync('ffmpeg', ['-y', '-loglevel', 'error', '-f', 'rawvideo',
                    '-pix_fmt', 'rgba', '-video_size', '960x540', '-i', '-',
                    '-frames:v', '1', '-threads', '1', path], {input: frame.raw});
            },
        };
    } catch (error) {
        child.stdin.end();
        await closed;
        throw error;
    }
}

// An atlas texel and its expected screen location. All probes use fully opaque
// texels so premultiplication and transparent pixels do not affect the evidence.
const pixel = (x, y) => 4 * (W * y + x);
const texel = (x, y) => 4 * (512 * y + x);
function same(a, i, b, j, tolerance = 2) {
    return Math.abs(a[i] - b[j]) <= tolerance &&
        Math.abs(a[i + 1] - b[j + 1]) <= tolerance &&
        Math.abs(a[i + 2] - b[j + 2]) <= tolerance;
}

export function probes(atlas) {
    assert.equal(atlas.length, 512 * 256 * 4);
    function sprite(u, v, width, height, left, top) {
        const points = [];
        for (let y = 0; y < height; y++) for (let x = 0; x < width; x++) {
            const t = texel(u + x, v + y);
            if (atlas[t + 3] === 255) points.push({x: left + x, y: top + y, t});
        }
        return points;
    }
    // At pixel centres, the inverse of ((x-y)/2,(x+y)/4) lands exactly on
    // half-texels. Verify the edges of each diamond as well as its interior.
    function diamond(u, cx, cy, v = 64) {
        const points = [];
        for (let y = -8; y < 8; y++) for (let x = -16; x < 16; x++) {
            const sx = 17 + x + 2 * y, sy = 16 - x + 2 * y;
            if (sx < 0 || sy < 0 || sx >= 32 || sy >= 32) continue;
            const t = texel(u + sx, v + sy);
            if (atlas[t + 3] === 255) points.push({x: cx + x, y: cy + y, t});
        }
        return points;
    }
    // The right half of meadow (4,-5) is clear of the cottage, stones
    // and grass transitions. It spans four bands and the unlit outer edge.
    const meadow = diamond(192, 304, 82, 32).filter(p => p.x >= 304);
    function lantern(frame) {
        // World (112,-144) projects to (288,74) with the spawn camera.
        const bands = [0, 0, 0, 0, 0];
        for (const {x, y, t} of meadow) {
            const distance = Math.hypot(x + .5 - 288, y + .5 - 74);
            const band = Math.ceil(8 * Math.max(0, 1 - distance / 28));
            const gain = 255 * .4 * band / 8;
            const expected = [1, .71, .32].map((c, k) => Math.min(255, atlas[t + k] + Math.round(gain * c)));
            const i = pixel(x, y);
            assert.ok(same(frame, i, expected, 0),
                `Porch lantern at (${x},${y}) band ${band}, expected ${expected}, got ${frame.subarray(i, i + 3)}`);
            bands[band]++;
        }
        assert.deepEqual(bands, [14, 28, 44, 36, 6], 'Incomplete porch meadow');
        return {lit: meadow.length - bands[0], bands};
    }
    const hero = sprite(0, 96, 31, 66, 145, 24);
    const guide = sprite(64, 96, 27, 72, 195, 26);
    const villager = sprite(0, 96, 31, 66, 225, 16);
    const cottage = sprite(208, 96, 97, 91, 240, -17)
        .filter(p => p.x >= 260 && p.x < 311 && p.y >= 0 && p.y < 37);
    // Row 3 crosses both bridge planks and the open channel. The banks on
    // rows 2 and 4 also carry half-tile Wang transitions and foreground art.
    const landmarks = {hero, guide, cottage,
        planks: diamond(96, 112, 114), planksNext: diamond(96, 128, 122),
        waterEdge: diamond(32, 144, 130), water: diamond(32, 160, 138),
        waterNext: diamond(32, 176, 146)};
    for (const [name, points] of Object.entries(landmarks))
        assert.ok(points.length >= 100, 'Insufficient opaque ' + name + ' texels in the exported atlas');
    function start(frame) {
        const counts = {};
        for (const [name, points] of Object.entries(landmarks)) {
            const hits = points.filter(({x, y, t}) => same(frame, pixel(x, y), atlas, t)).length;
            counts[name] = [hits, points.length];
        }
        return counts;
    }
    // The idle villager uses a tinted copy of the hero. Take the actual presented
    // colour of each opaque NPC pixel at spawn as the reference for depth tests.
    const masks = [guide, villager].map(points => new Set(points.map(p => pixel(p.x, p.y))));
    function crossing(frame, initial, dx, index) {
        let best;
        // The camera eases after release. Find the hero's snapped position by
        // its exposed pixels, independently of which actor won the overlap.
        for (let offset = -2; offset <= 8; offset++) {
            let visible = 0, identified = 0, overlap = 0, correct = 0;
            for (const {x, y, t} of hero) {
                const i = pixel(x + offset, y);
                const world = i + 4 * dx;
                if (masks[index].has(world)) {
                    if (same(initial, world, atlas, t, 8)) continue;
                    overlap++;
                    // Guide (foot y=98) covers hero. Hero (y=90) covers villager (y=82).
                    if (index === 0 ? same(frame, i, initial, world) : same(frame, i, atlas, t)) correct++;
                } else if (!masks[1 - index].has(world)) {
                    visible++;
                    if (same(frame, i, atlas, t)) identified++;
                }
            }
            if (!best || identified > best.identified)
                best = {dx, offset, visible, identified, overlap, correct};
        }
        return best;
    }
    // The player reaches (104,-104) in logical pixels, with the leading edge
    // 24 px from the logical origin touching tile 4. Camera and player settle.
    function stopped(frame) {
        const head = hero.filter(p => p.y < 58);
        return head.filter(({x, y, t}) => same(frame, pixel(x, y), atlas, t)).length / head.length;
    }
    // The unshadowed starter has a five-row shoe band and clear ground
    // below it. After the walk the same path is 104 logical pixels left.
    function feet(initial, held, dx) {
        let soles = 0, ground = 0;
        for (let y = 85; y <= 90; y++) for (let x = 145; x < 176; x++) {
            const i = pixel(x, y);
            const t = texel(x - 145, 96 + y - 24);
            if (y < 90 && atlas[t + 3] === 255) {
                assert.ok(same(initial, i, atlas, t), `Shoe at (${x},${y}) differs from the atlas`);
                soles++;
            } else if (y === 90 || atlas[t + 3] === 0) {
                assert.ok(same(initial, i, held, pixel(x - dx, y)),
                    `Ground at (${x},${y}) differs after walking away`);
                ground++;
            }
        }
        return {soles, ground};
    }
    return {start, lantern, crossing, stopped, feet};
}

// Idle only. The two projected emitter origins are (64,98) and (224,146).
// Spread, lift and drift over 145 ticks fit within these separate windows.
// A normal alpha blend cannot raise green above .93 or blue above .46.
// Require both a local change and a rise above at least one of those maxima.
export function fireflies(initial, idle) {
    function pulses(cx, cy) {
        let count = 0;
        for (let y = cy - 28; y <= cy + 7; y++) for (let x = cx - 22; x <= cx + 22; x++) {
            const i = pixel(x, y);
            if (idle[i] >= initial[i] + 24 && idle[i + 1] >= initial[i + 1] + 16 &&
                idle[i + 2] >= initial[i + 2] + 8 && (idle[i + 1] >= 241 || idle[i + 2] >= 121)) count++;
        }
        // Even the opening burst plus periodic births fit nine 2x2 sprites.
        assert.ok(count <= 36, 'Unexpected broad changes during idle');
        return count;
    }
    return {oaks: pulses(64, 98), reeds: pulses(224, 146)};
}

// Match the creek and bridge in the lower strip against their presented positions
// at spawn. A horizontal shift with no vertical drift proves camera follow.
export function camera(frame, initial) {
    let best = {dx: -1, score: 0};
    for (let dx = 0; dx <= 120; dx++) {
        let hit = 0, count = 0;
        for (let y = 106; y < 176; y += 3) for (let x = 0; x < 196; x += 3) {
            if (same(frame, pixel(x, y), initial, pixel(x + dx, y))) hit++;
            count++;
        }
        if (hit / count > best.score) best = {dx, score: hit / count};
    }
    return best;
}

async function exercise(game) {
    const probe = probes(game.atlas);
    const sequence = [];
    let latest;
    async function frame() {
        latest = await game.frame();
        return latest.pixels;
    }
    async function keep(label, evidence) {
        if (output) await game.save(latest, proof(label + '.png'));
        sequence.push({label, ...evidence});
    }
    const report = {backend, selected: game.selected, adapter: game.adapter,
        browser: game.browser, viewport: size, sequence};
    let pressed = false;
    async function right(down) {
        await game.right(down);
        pressed = down;
    }
    try {
        const ready = Date.now() + 30_000;
        let initial, landmarks;
        do {
            initial = await frame();
            landmarks = probe.start(initial);
            if (Object.values(landmarks).every(([hits, total]) => hits >= total * .95)) break;
            assert.ok(Date.now() < ready, 'Missing spawn landmarks ' + JSON.stringify(landmarks));
            await delay(100);
        } while (true);
        await keep('01-spawn', {landmarks, lantern: probe.lantern(initial)});

        // Wait for the tiny additive quads to move before sending any input.
        // Keep the original spawn frame for the camera and depth checks below.
        const idleDeadline = Date.now() + 5000;
        while (true) {
            await delay(450);
            const idle = await frame();
            const flashes = fireflies(initial, idle);
            if (flashes.oaks >= 2 && flashes.reeds >= 2) {
                await keep('01-fireflies', {flashes, lantern: probe.lantern(idle)});
                break;
            }
            assert.ok(Date.now() < idleDeadline, 'Missing additive fireflies ' + JSON.stringify(flashes));
        }

        // Pulse Right, then measure displacement and occlusion after camera ease.
        // Movement is real keyboard input. Shorter pulses cover slow startup on
        // software adapters. No frame count, simulation time or renderer hook.
        let dx = 0;
        for (const [index, target] of [48, 80].entries()) {
            const label = index === 0 ? '02-behind-guide' : '03-in-front-of-villager';
            const deadline = Date.now() + 15_000;
            while (true) {
                const ms = (target - dx - 2) * 1000 / (2.5 * 32 / Math.SQRT2);
                await right(true);
                await delay(Math.max(60, Math.round(ms)));
                await right(false);
                await delay(650);
                const shot = await frame();
                const motion = camera(shot, initial);
                dx = motion.dx;
                assert.ok(motion.score >= .85, 'Expected horizontal camera follow ' + JSON.stringify(motion));
                if (dx < target - 10 && Date.now() < deadline) continue;
                const depth = probe.crossing(shot, initial, dx, index);
                await keep(label, {motion, depth});
                assert.ok(Math.abs(dx - target) <= 12, label + ' missed the crossing');
                assert.ok(depth.visible >= 30 && depth.identified >= depth.visible * .9,
                    label + ' missing the exposed player');
                assert.ok(depth.overlap >= 80 && depth.correct >= depth.overlap * .95,
                    label + ' missing the expected occlusion');
                break;
            }
        }

        // Keep pushing against the two perpendicular Collision cells. Require a
        // second settled presentation while the key is still held, then release.
        await right(true);
        await delay(220);
        const approach = camera(await frame(), initial);
        await keep('04-approach', {motion: approach});
        const deadline = Date.now() + 20_000;
        while (true) {
            const shot = await frame();
            const motion = camera(shot, initial);
            const player = probe.stopped(shot);
            if (motion.dx === 104 && motion.score >= .85 && player >= .95) {
                await keep('05-stopped', {motion, player});
                break;
            }
            assert.ok(Date.now() < deadline, 'Did not stop at the boulders ' + JSON.stringify({motion, player}));
            await delay(100);
        }
        await delay(750);
        const held = await frame();
        const motion = camera(held, initial);
        const player = probe.stopped(held);
        assert.ok(motion.dx === 104 && motion.score >= .85 && player >= .95, 'Moved past the corner');
        const feet = probe.feet(initial, held, motion.dx);
        assert.deepEqual(feet, {soles: 83, ground: 103}, 'Unexpected starter shoe coverage');
        await keep('06-held', {motion, player, feet});
        await right(false);
        if (output) await writeFile(proof('report.json'), JSON.stringify(report, null, 2) + '\n');
        console.log(JSON.stringify(report));
    } catch (error) {
        console.error(JSON.stringify(report));
        if (latest && output) await game.save(latest, proof('failed.png'));
        throw error;
    } finally {
        if (pressed) await right(false);
    }
}

if (process.argv[1] && import.meta.url === pathToFileURL(process.argv[1]).href) {
    assert.ok(input && ['webgpu', 'webgl2', 'vulkan'].includes(backend),
        'Supply a crossing web export and webgpu or webgl2, or its Linux executable and vulkan');
    const dir = backend === 'vulkan' ? dirname(resolve(input)) : input;
    const {scene, manifest} = JSON.parse(await readFile(resolve(dir, 'assets/scene.json'), 'utf8'));
    assert.equal(scene.properties.game_projection, 'isometric_2_to_1');
    assert.equal(scene.tile_size, 32);
    const atlasFile = resolve(dir, 'assets/patina/starter_atlas.png');
    if (output) await mkdir(output, {recursive: true});
    const game = backend === 'vulkan' ? await vulkan(atlasFile) : await chromium(dir, manifest, atlasFile);
    try {
        await exercise(game);
    } finally {
        await game.close();
    }
}
