// Local launcher and two-window regression for the Patina Beacon Pair example.
import assert from 'node:assert/strict';
import {spawn} from 'node:child_process';
import {once} from 'node:events';
import {mkdir, readFile, writeFile} from 'node:fs/promises';
import http from 'node:http';
import {join} from 'node:path';
import {createInterface} from 'node:readline';
import {browserType, launchOptions, selectedBackend, checkBackend, watchDevice} from '../browser_verify/engines.mjs';

const [binary, bundle, mode = 'play'] = process.argv.slice(2);
assert(binary && bundle && ['play', 'webgpu', 'webgl2'].includes(mode),
    'usage: beacon_pair.mjs <patina-net-server> <wasm-bindgen dir> [play|webgpu|webgl2]');
const files = new Map();
for (const name of ['beacon_pair.js', 'beacon_pair_bg.wasm']) {
    files.set('/' + name, [name.endsWith('.js') ? 'text/javascript' : 'application/wasm', await readFile(join(bundle, name))]);
}
const host = http.createServer((req, res) => {
    const file = files.get(req.url);
    if (!file) return res.writeHead(404).end();
    res.writeHead(200, {'content-type': file[0], 'cache-control': 'no-store'}).end(file[1]);
});
host.listen(0, '127.0.0.1');
await once(host, 'listening');
const origin = 'http://127.0.0.1:' + host.address().port;
const server = spawn(binary, [
    '--bind', '127.0.0.1:0', '--dev-browser-cert', '--webtransport-path', '/patina',
    '--webtransport-origin', origin, '--ws-require-origin', '--ws-fallback-bind', '127.0.0.1:0',
    '--metrics-bind', '127.0.0.1:0', '--max-ticks', '0',
], {stdio: ['ignore', 'pipe', 'inherit']});

try {
    const ready = await new Promise((resolve, reject) => {
        server.once('error', reject);
        server.once('exit', code => reject(Error('Server exited before ready, code ' + code)));
        createInterface({input: server.stdout}).on('line', line => {
            let event;
            try { event = JSON.parse(line); } catch { return; }
            if (event.event === 'patina_dedicated_ready') resolve(event);
        });
    });
    const {schema_hash, content_hash, mode_id} = ready.session;
    const args = [Number(ready.quic_addr.split(':').at(-1)), ready.cert_sha256,
        Number(ready.ws_fallback_addr.split(':').at(-1)), schema_hash, content_hash, mode_id];
    files.set('/', ['text/html; charset=utf-8', `<!doctype html><title>Beacon Pair</title>
        <style>body{background:#0c1228;color:#fafaea;font:16px system-ui;text-align:center}
        canvas{width:min(640px,95vw);aspect-ratio:16/9;image-rendering:pixelated}</style>
        <h1>Beacon Pair</h1><canvas id="engine-canvas" tabindex="0" width="640" height="360"></canvas>
        <p>Click the board. Tap arrows to move the marked robot one tile.<br>
        Park both robots on their matching pads to light the diamond.</p>
        <script type="module">import init, {join} from './beacon_pair.js';
        await init(); join(...${JSON.stringify(args)});</script>`]);
    if (mode === 'play') {
        console.log('Open ' + origin + ' in two visible browser windows. Ctrl+C stops the server.');
        await Promise.race([once(process, 'SIGINT'), once(process, 'SIGTERM'), once(server, 'exit')]);
    } else {
        await verify(ready.metrics_addr);
    }
} finally {
    server.kill();
    host.close();
    host.closeAllConnections();
}

// Read only presented canvas pixels. The center of an empty pad has too few colored
// pixels to count as a robot. The white pointer must follow only this window's robot.
async function verify(metrics) {
    const browser = await browserType().launch(launchOptions(mode, process.env.PATINA_SOFTWARE_GPU === '1'));
    const errors = [];
    const output = join('target', 'beacon-proof', mode);
    await mkdir(output, {recursive: true});
    try {
        const open = async id => {
            const page = await browser.newPage({viewport: {width: 720, height: 540}});
            const logs = [];
            page.on('pageerror', error => errors.push(error.message));
            page.on('console', msg => {
                const line = msg.text();
                if (/engine_render adapter:|Beacon Pair joined/.test(line)) logs.push(line);
                if (/Beacon Pair stopped|GL_INVALID|uncaptured GPU error|GPU device lost|GPU initialisation failed/i.test(line)) errors.push(line);
            });
            if (mode === 'webgl2') await page.addInitScript(() => Object.defineProperty(navigator, 'gpu', {value: undefined}));
            await page.goto(origin);
            const selected = checkBackend(mode, await selectedBackend(page, logs, errors));
            const canvas = page.locator('canvas');
            await canvas.click();
            if (mode === 'webgpu') await watchDevice(canvas);
            const deadline = Date.now() + 12000;
            while (!logs.some(s => s.includes('Beacon Pair joined')) && !errors.length && Date.now() < deadline) {
                await page.waitForTimeout(50);
            }
            assert.deepEqual(errors, []);
            assert(logs.some(s => s.includes('Beacon Pair joined WebTransport as ' + id)), JSON.stringify(logs));
            return {page, canvas, selected, id};
        };
        const first = await open(1);
        const second = await open(2);
        const both = async (label, a, b, lit = false) => Promise.all([first, second].map(async ({page, canvas, id}) => {
            const deadline = Date.now() + 10000;
            let result, png;
            do {
                assert.deepEqual(errors, []);
                png = await canvas.screenshot();
                result = await page.evaluate(async ({base64, a, b}) => {
                    const bitmap = await createImageBitmap(await (await fetch('data:image/png;base64,' + base64)).blob());
                    const ctx = new OffscreenCanvas(320, 180).getContext('2d');
                    ctx.imageSmoothingEnabled = false;
                    ctx.drawImage(bitmap, 0, 0, 320, 180);
                    bitmap.close();
                    function count([x, y], color, r) {
                        const pixels = ctx.getImageData(x-r, y-r, 2*r+1, 2*r+1).data;
                        let n = 0;
                        for (let i = 0; i < pixels.length; i += 4) {
                            if (color.every((v, j) => Math.abs(pixels[i+j]-v) <= 3)) n++;
                        }
                        return n;
                    }
                    const pointer = ([x,y]) => count([x,y-11], [250,250,234], 3);
                    return [count(a,[56,224,207],5), count(b,[255,120,101],5), pointer(a), pointer(b), count([160,30],[255,208,57],12)];
                }, {base64: png.toString('base64'), a, b});
                const [cyan, coral, left, right, gold] = result;
                if (cyan >= 35 && coral >= 35 && (id === 1 ? left >= 12 && !right : right >= 12 && !left)
                    && (lit ? gold >= 200 : !gold)) {
                    await writeFile(join(output, label + '-' + id + '.png'), png);
                    return;
                }
            } while (Date.now() < deadline);
            await writeFile(join(output, 'failed-' + id + '.png'), png);
            throw Error(`Missing ${label} in window ${id}, pixel counts ${result}`);
        }));
        await both('start', [148,90], [172,90]);
        assert.match(await (await fetch('http://' + metrics + '/metrics')).text(), /^patina_net_active_peers 2$/m);
        for (const [player, key, a, b, lit] of [
            [first, 'Left', [124,90], [172,90]], [first, 'Left', [100,90], [172,90]],
            [first, 'Left', [76,90], [172,90]], [first, 'Up', [76,66], [172,90]],
            [second, 'Right', [76,66], [196,90]], [second, 'Right', [76,66], [220,90]],
            [second, 'Right', [76,66], [244,90]], [second, 'Down', [76,66], [244,114], true],
        ]) {
            await player.page.keyboard.press('Arrow' + key);
            await both('step-' + player.id + '-' + key + '-' + a[0] + '-' + b[0], a, b, lit);
        }
        assert.deepEqual(errors, []);
        console.log({version: browser.version(), views: [first.selected, second.selected], peers: 2, beaconLit: true});
    } finally {
        await browser.close();
    }
}
