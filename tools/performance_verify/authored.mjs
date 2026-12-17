// An exported, profiling-enabled authored_scene. No screenshots in the timed run.
// xvfb-run -a node tools/performance_verify/authored.mjs <Linux executable> vulkan <out>
// node tools/performance_verify/authored.mjs <web export> webgpu|webgl2 <out> [--right]
import assert from 'node:assert/strict';
import {spawn} from 'node:child_process';
import {once} from 'node:events';
import {mkdir, readFile, writeFile} from 'node:fs/promises';
import {dirname, resolve} from 'node:path';
import {createInterface} from 'node:readline';
import {setTimeout as delay} from 'node:timers/promises';
import {pathToFileURL} from 'node:url';
import {openGame} from '../browser_verify/game.mjs';
import {watchDevice} from '../browser_verify/engines.mjs';
import {checkBudget} from './browser_report.mjs';

const player = 'authored_scene';
const actual = {webgpu: 'BrowserWebGpu', webgl2: 'Gl', vulkan: 'Vulkan'};

// Keep the maximum paired with its own submission in readback order. Neither
// the latest completed query nor the sum of the per-phase tails is that maximum.
export function gpuSummary(receipt) {
    const window = receipt.gpu_window;
    if (!window?.samples) {
        return {samples: 0, p95_us: null, worst: null,
            gap: receipt.gpu_timestamp_available ? 'no completed queries' : 'timestamp queries unavailable'};
    }
    const {duration_ns, submitted_frame, readback_gap_frames, samples, p95_us} = window;
    for (const column of [duration_ns, submitted_frame, readback_gap_frames])
        assert.equal(column.length, samples, 'GPU timing columns differ in length');
    assert.ok(duration_ns.every(ns => Number.isSafeInteger(ns) && ns >= 0));
    const ordered = [...duration_ns].sort((a, b) => a - b);
    assert.equal(Math.ceil(ordered[Math.ceil(samples * .95) - 1] / 1000), p95_us);
    const i = duration_ns.indexOf(ordered.at(-1));
    return {samples, p95_us, limit_us: window.limit_us, readback_losses: window.readback_losses,
        worst: {elapsed_ns: duration_ns[i], submitted_frame: submitted_frame[i],
            readback_gap_frames: readback_gap_frames[i]}};
}

export function checkCapture(r, markers, backend, projection, moving) {
    assert.equal(r.scene, player);
    assert.equal(r.backend, actual[backend]);
    assert.deepEqual(r.frame.logical_size, [320, 180]);
    assert.ok(r.frame.draw_calls > 0 && r.frame.sprites_drawn > 0);
    assert.deepEqual(markers.map(m => m.presented), [64, 125]);
    for (const marker of markers) {
        assert.equal(marker.projection, projection);
        assert.ok(marker.actors === 1 && marker.active, 'Expected one active player');
        assert.ok(marker.sprites_drawn > 0, 'No sprite workload');
        assert.deepEqual(marker.output_size, [960, 540]);
        assert.ok(marker.camera.length === 2 && marker.camera.every(Number.isFinite));
    }
    const [start, end] = markers;
    if (moving) assert.ok(end.camera[0] > start.camera[0] + 1, 'Held Right did not scroll the camera');
    else assert.deepEqual(end.camera, start.camera, 'Camera moved during stationary capture');
    const worst = end.cpu_worst;
    assert.equal(r.cpu.frame.samples, 60);
    assert.equal(r.cpu.last_frame - r.cpu.first_frame, 59);
    assert.ok(worst.frame >= r.cpu.first_frame && worst.frame <= r.cpu.last_frame);
    assert.equal(Math.ceil(worst.elapsed_ns / 1000), r.cpu.frame.max_us);
    assert.equal(worst.omitted, 0, 'Incomplete CPU scope capture');
    const scope = worst.largest_scope;
    assert.ok(scope?.name && scope.calls > 0 && Number.isSafeInteger(scope.total_ns)
        && scope.total_ns >= 0, 'Missing largest CPU scope');
    const peak = gpuSummary(r).worst;
    if (peak) {
        const {intervals_ns, ...measured} = end.gpu_worst;
        assert.deepEqual(measured, peak, 'Wrong GPU submission or measurement');
        if (intervals_ns !== null) {
            const intervals = Object.values(intervals_ns);
            assert.ok(intervals.length > 0 && intervals.every(n => Number.isSafeInteger(n) && n >= 0));
            assert.equal(intervals.reduce((a, b) => a + b, 0), peak.elapsed_ns, 'Wrong GPU intervals');
        }
    } else {
        assert.equal(end.gpu_worst, null, 'GPU work reported without timestamp samples');
    }
    assert.ok(r.cpu.frame.p95_us <= r.cpu.frame.max_us);
    if (r.gpu_timestamp_available) assert.ok(r.gpu_window?.samples > 0, 'No completed GPU samples');
    if (backend === 'vulkan') {
        // Same limits as the existing desktop verifier.
        assert.equal(r.cpu.profile, 'desktop');
        if (r.gpu_timestamp_available) assert.ok(r.gpu_frame_ns > 0, 'GPU timestamp never completed');
        if (r.gpu_window) assert.ok(r.gpu_window.p95_us <= r.gpu_window.limit_us, 'Desktop GPU p95 over limit');
        assert.deepEqual(r.cpu.breaches, []);
    } else {
        checkBudget(r, player, backend);
    }
}

// Surface creation can predate a resize. The markers carry the actual sizes
// presented during the measurement, including the last frame of the window.
export function surfaceInfo(line) {
    const m = /engine_render surface: (\w+) (\d+)x(\d+) \((\w+)\)/.exec(line);
    return m && {format: m[1], initial_size: [Number(m[2]), Number(m[3])], present_mode: m[4]};
}

function capture() {
    const markers = [], recent = [];
    const run = {markers, recent, receipt: null, surface: null};
    run.read = line => {
        const data = prefix => JSON.parse(line.slice(line.indexOf(prefix) + prefix.length));
        if (line.includes('engine_render surface:')) run.surface = surfaceInfo(line);
        if (line.includes('PATINA_PLAYER_WINDOW ')) markers.push(data('PATINA_PLAYER_WINDOW '));
        if (line.includes('PATINA_FRAME_BUDGET ')) run.receipt = data('PATINA_FRAME_BUDGET ');
        recent.push(line);
        if (recent.length > 8) recent.shift();
    };
    return run;
}

async function desktop(exe) {
    assert.ok(process.env.DISPLAY, 'Run the Linux player under xvfb-run -a');
    const env = {...process.env, WGPU_BACKEND: 'vulkan', WINIT_X11_SCALE_FACTOR: '1',
        RUST_LOG: 'info,wgpu_core=warn,wgpu_hal=warn,naga=warn', RUST_LOG_STYLE: 'never'};
    delete env.WAYLAND_DISPLAY;
    delete env.WAYLAND_SOCKET;
    const child = spawn(resolve(exe), [], {env, stdio: ['ignore', 'ignore', 'pipe']});
    const closed = once(child, 'close');
    const timer = setTimeout(() => child.kill('SIGKILL'), 90_000);
    const run = capture();
    try {
        for await (const line of createInterface({input: child.stderr})) {
            run.read(line);
            if (run.receipt) break;
        }
        assert.ok(run.receipt, 'Missing desktop budget capture. ' + run.recent.join('\n'));
        return run;
    } finally {
        clearTimeout(timer);
        child.kill();
        const force = setTimeout(() => child.kill('SIGKILL'), 5000);
        try { await closed; } finally { clearTimeout(force); }
    }
}

export async function webPlayer(bundle, backend, manifest, moving, afterCapture) {
    const files = {'/assets/scene.json': 'application/json'};
    for (const path of Object.keys(manifest.files))
        files['/assets/' + path] = path.endsWith('.png') ? 'image/png' : 'application/octet-stream';
    const game = await openGame(
        player, [320, 180], bundle, backend,
        page => page.setViewportSize({width: 960, height: 540}), files);
    const {browser, page, errors, logs, adapter, canvas, selected} = game;
    const run = capture();
    let pressed = false;
    try {
        await canvas.focus();
        if (backend === 'webgpu') await watchDevice(canvas);
        const deadline = Date.now() + 90_000;
        while (Date.now() < deadline && !errors.length && !run.receipt) {
            for (const line of logs.splice(0)) run.read(line);
            if (moving && !pressed && run.markers.length === 1) {
                await page.keyboard.down('ArrowRight');
                pressed = true;
            }
            if (!run.receipt) await delay(20);
        }
        assert.deepEqual(errors, []);
        assert.ok(run.receipt, 'Missing browser budget capture. ' + run.recent.join('\n'));
        assert.equal(selected.backend, run.receipt.backend);
        run.browser = {version: browser.version(), adapter: await adapter(), selected};
        if (afterCapture) {
            await afterCapture(game, run);
            assert.deepEqual(errors, []);
        }
        return run;
    } finally {
        try { if (pressed) await page.keyboard.up('ArrowRight'); }
        finally { await browser.close(); }
    }
}

async function main([input, backend, output, ...flags]) {
    assert.ok(input && Object.hasOwn(actual, backend) && output,
        'Supply an authored_scene export, webgpu|webgl2|vulkan and a results directory');
    const moving = flags.length === 1 && flags[0] === '--right';
    assert.ok(!flags.length || (moving && backend !== 'vulkan'), 'Only browser runs accept --right');
    const dir = backend === 'vulkan' ? dirname(resolve(input)) : input;
    const {scene, manifest} = JSON.parse(await readFile(resolve(dir, 'assets/scene.json'), 'utf8'));
    const workload = moving ? 'held-right' : 'stationary';
    await mkdir(output, {recursive: true});
    const prefix = resolve(output, 'authored_scene-' + backend + '-' + workload);
    const {receipt, markers, browser, surface} = backend === 'vulkan'
        ? await desktop(input) : await webPlayer(input, backend, manifest, moving);
    // Retain the unmodified acceptance receipt even when a budget fails.
    await writeFile(prefix + '.json', JSON.stringify(receipt, null, 2) + '\n');
    const summary = {scene: scene.name, backend, selected: receipt.backend, adapter: receipt.adapter,
        browser, surface, workload, markers, cpu: receipt.cpu.frame, gpu: gpuSummary(receipt),
        breaches: receipt.cpu.breaches};
    await writeFile(prefix + '-summary.json', JSON.stringify(summary, null, 2) + '\n');
    console.log(JSON.stringify(summary));
    assert.ok(surface, 'Missing engine_render surface format');
    checkCapture(receipt, markers, backend, scene.properties?.game_projection ?? 'orthogonal', moving);
}

if (process.argv[1] && import.meta.url === pathToFileURL(process.argv[1]).href)
    await main(process.argv.slice(2));
