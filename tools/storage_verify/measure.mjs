// Measure actual exported starters. No mocked responses or simulated clocks.
import assert from 'node:assert/strict';
import {execFileSync} from 'node:child_process';
import {readFile, writeFile} from 'node:fs/promises';
import {createServer} from 'node:http';
import {once} from 'node:events';
import {resolve} from 'node:path';
import {setTimeout as delay} from 'node:timers/promises';
import {browserName, browserType, launchOptions, selectedBackend, checkBackend} from '../browser_verify/engines.mjs';
import {canvasAdapter, count} from '../browser_verify/game.mjs';
import {probes, sampleCenters, vulkan} from '../export_verify/crossing.mjs';

const [folder, starter] = process.argv.slice(2);
const {linux, web} = JSON.parse(await readFile(resolve(folder, 'receipts.json'), 'utf8'));
const root = resolve(folder, 'web');
const atlas = resolve(root, 'assets/patina/starter_atlas.png');
const probe = probes(execFileSync('ffmpeg', ['-loglevel', 'error', '-i', atlas,
    '-pix_fmt', 'rgba', '-threads', '1', '-f', 'rawvideo', '-']));
const size = {width: 960, height: 540};
const results = [];

function spawned(pixels) {
    if (starter === 'Meadowbrook')
        return count(pixels, [176, 234, 105]) > 10000 && count(pixels, [231, 195, 130]) > 10000
            && count(pixels, [232, 186, 88]) > 150;
    assert.equal(starter, 'FireflyCrossing');
    return Object.values(probe.start(pixels)).every(([hits, total]) => hits >= total * .95);
}

async function measure(game, run) {
    async function until(predicate, label) {
        const deadline = Date.now() + 30_000;
        do {
            const shot = await game.frame();
            if (predicate(shot.pixels)) {
                await game.save(shot, resolve(folder, run + '-' + label + '.png'));
                return shot;
            }
            await delay(50);
        } while (Date.now() < deadline);
        throw Error('Missing ' + label + ' on ' + run);
    }
    const spawn = await until(spawned, 'spawn');
    // Static background translation moves thousands of pixels in both starters.
    // Require a visible response to Right, well beyond the few animated lights.
    await game.right(true);
    let changed = 0;
    try {
        await until(pixels => {
            changed = 0;
            for (let i = 0; i < pixels.length; i += 4)
                if (Math.abs(pixels[i] - spawn.pixels[i]) > 8) changed++;
            return changed > 4000;
        }, 'moved');
    } finally {
        await game.right(false);
    }
    const {elapsedMs, peakRssKiB} = spawn;
    return {run, ...game.selected, elapsedMs, peakRssKiB, changed};
}

for (const run of ['first', 'repeat']) {
    const game = await vulkan(atlas, resolve(folder, 'linux', linux.entry.slice(linux.directory.length + 1)));
    try {
        const row = await measure(game, 'vulkan-' + run);
        assert.ok(row.peakRssKiB > 0);
        results.push(row);
    } finally { await game.close(); }
}

// Serve only receipt entries. A second new page in the same context can use
// Chromium's ordinary HTTP cache. Intercepting requests would disable it.
const mime = {html: 'text/html', png: 'image/png', wasm: 'application/wasm',
    js: 'text/javascript', json: 'application/json', webmanifest: 'application/manifest+json'};
const files = new Map();
for (const path of Object.keys(web.files))
    files.set('/' + path, await readFile(resolve(root, path)));
const sent = [];
const server = createServer((req, res) => {
    const path = req.url === '/' ? '/index.html' : req.url;
    const data = files.get(path);
    if (!data) return res.writeHead(404).end();
    sent.push({path, bytes: data.length});
    res.writeHead(200, {'Content-Type': mime[path.split('.').pop()] ?? 'application/octet-stream',
        'Content-Length': data.length, 'Cache-Control': 'private, max-age=600'}).end(data);
});
server.listen(0, '127.0.0.1');
await once(server, 'listening');

async function webRun(context, backend, run) {
    const page = await context.newPage();
    const logs = [], errors = [];
    page.on('pageerror', error => errors.push(error.message));
    page.on('console', line => {
        logs.push(line.text());
        if (/device lost|GPU initialisation failed|uncaptured GPU error|GL_INVALID/i.test(line.text()))
            errors.push(line.text());
    });
    if (backend === 'webgl2')
        await page.addInitScript(() => Object.defineProperty(navigator, 'gpu', {value: undefined}));
    sent.length = 0;
    const start = performance.now();
    await page.goto('http://127.0.0.1:' + server.address().port);
    const selected = checkBackend(backend, await selectedBackend(page, logs, errors));
    await page.locator('canvas').focus();
    const row = await measure({
        selected,
        right: down => page.keyboard[down ? 'down' : 'up']('ArrowRight'),
        save: (shot, path) => writeFile(path, shot.png),
        async frame() {
            const png = await page.screenshot();
            const elapsedMs = Math.round((performance.now() - start) * 100) / 100;
            const raw = execFileSync('ffmpeg', ['-loglevel','error','-i','-','-pix_fmt','rgba',
                '-threads','1','-f','rawvideo','-'], {input: png, maxBuffer: 3 << 20});
            return {elapsedMs, png,
                pixels: sampleCenters({...size, data: raw}, {width: 320, height: 180, scale: 3})};
        },
    }, backend + '-' + run);
    // wasm-bindgen returns the running instance on the second call. Its linear
    // memory can only grow. Measure capacity after the movement, not JS heap.
    const wasmBytes = await page.evaluate(async () => {
        const {default: init} = await import('./authored_scene.js');
        return (await init()).memory.buffer.byteLength;
    });
    assert.ok(wasmBytes > 0);
    row.adapter = await canvasAdapter(page.locator('canvas'), backend, selected);
    assert.deepEqual(errors, []);
    const requests = sent.slice();
    await page.close();
    return {...row, wasmBytes, requests, bodyBytes: requests.reduce((n, item) => n + item.bytes, 0)};
}

try {
    assert.equal(browserName(), 'chromium');
    for (const backend of ['webgpu', 'webgl2']) {
        const browser = await browserType().launch(launchOptions(backend, process.env.PATINA_SOFTWARE_GPU === '1'));
        try {
            const context = await browser.newContext({viewport: size});
            const cold = await webRun(context, backend, 'cold');
            const warm = await webRun(context, backend, 'warm');
            assert.ok(cold.requests.some(r => r.path.endsWith('.wasm')));
            assert.ok(warm.bodyBytes < cold.bodyBytes);
            for (const row of [cold, warm]) results.push({...row, browser: browser.version()});
        } finally { await browser.close(); }
    }
} finally { server.close(); }
await writeFile(resolve(folder, 'launch.json'), JSON.stringify(results, null, 2) + '\n');
for (const r of results) console.log(starter, r.run, r.elapsedMs, 'ms', r.peakRssKiB ?? r.wasmBytes, r.bodyBytes ?? '');
