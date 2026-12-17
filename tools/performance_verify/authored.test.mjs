import test from 'node:test';
import assert from 'node:assert/strict';
import {checkCapture, gpuSummary} from './authored.mjs';

const projection = 'isometric_2_to_1';
function fixture(backend = 'webgpu') {
    const gl = backend === 'webgl2';
    const duration_ns = Array(20).fill(1200);
    duration_ns[3] = 9031;
    duration_ns[7] = 4999;
    const receipt = {
        scene: 'authored_scene', backend: {webgpu: 'BrowserWebGpu', webgl2: 'Gl', vulkan: 'Vulkan'}[backend],
        frame: {logical_size: [320, 180], draw_calls: 5, sprites_drawn: 123},
        cpu: {profile: backend === 'vulkan' ? 'desktop' : 'browser-' + backend,
            frame: {samples: 60, p95_us: 3, max_us: 7}, first_frame: 85, last_frame: 144, breaches: []},
        gpu_timestamp_available: !gl, gpu_frame_ns: gl ? null : duration_ns.at(-1),
        gpu_window: gl ? null : {
            duration_ns, submitted_frame: Array.from({length: 20}, (_, i) => 91 + i),
            readback_gap_frames: Array.from({length: 20}, (_, i) => i + 1),
            samples: 20, p95_us: 5, limit_us: 100,
        },
    };
    const markers = [64, 125].map(presented => ({
        presented, actors: 1, active: true, projection, output_size: [960, 540], sprites_drawn: 123,
        camera: [0, 8], cpu_worst: presented === 64 ? null : {frame: 102, elapsed_ns: 6001,
            omitted: 0, largest_scope: {name:'authored.follow_camera', calls: 1, total_ns: 4040}},
        gpu_worst: presented === 64 || gl ? null : {elapsed_ns: 9031, submitted_frame: 94,
            readback_gap_frames: 4, intervals_ns: {World2d: 9000, PostFog: 31}},
    }));
    return {receipt, markers};
}

test('asynchronous GPU worst retains its own submission, separate from p95 and latest', () => {
    const {receipt} = fixture();
    const summary = gpuSummary(receipt);
    assert.equal(summary.p95_us, 5);
    assert.deepEqual(summary.worst, {elapsed_ns: 9031, submitted_frame: 94, readback_gap_frames: 4});
    receipt.gpu_window.p95_us = 10;
    assert.throws(() => gpuSummary(receipt));
    receipt.gpu_window.duration_ns.pop();
    assert.throws(() => gpuSummary(receipt), /columns/);
});

test('a peak cannot inherit another GPU split or omit CPU systems', () => {
    const {receipt, markers} = fixture();
    const check = () => checkCapture(receipt, markers, 'webgpu', projection, false);
    check();
    markers[1].gpu_worst.intervals_ns.World2d--;
    assert.throws(check, /intervals/);
    markers[1].gpu_worst.intervals_ns = null;
    check();
    markers[1].gpu_worst.submitted_frame++;
    assert.throws(check, /submission/);
    markers[1].gpu_worst.submitted_frame--;
    markers[1].cpu_worst.omitted++;
    assert.throws(check, /Incomplete CPU/);
});

test('WebGL2 records a timing gap, granted-but-empty GPU timing fails', () => {
    const {receipt, markers} = fixture('webgl2');
    assert.deepEqual(gpuSummary(receipt),
        {samples: 0, p95_us: null, worst: null, gap: 'timestamp queries unavailable'});
    checkCapture(receipt, markers, 'webgl2', projection, false);
    receipt.gpu_timestamp_available = true;
    assert.equal(gpuSummary(receipt).gap, 'no completed queries');
    assert.throws(() => checkCapture(receipt, markers, 'webgl2', projection, false), /No completed/);
});

test('the actual worst CPU frame is in the capture and reconciles with rounded max_us', () => {
    const {receipt, markers} = fixture('vulkan');
    const check = () => checkCapture(receipt, markers, 'vulkan', projection, false);
    check();
    markers[1].cpu_worst.frame = 145;
    assert.throws(check);
    markers[1].cpu_worst.frame = 102;
    markers[1].cpu_worst.elapsed_ns = 6000;
    assert.throws(check);
    markers[1].cpu_worst.elapsed_ns = 6001;
    receipt.cpu.breaches.push('over');
    assert.throws(check);
});

test('held input requires real camera travel and an active, drawn player', () => {
    const {receipt, markers} = fixture();
    const check = moving => checkCapture(receipt, markers, 'webgpu', projection, moving);
    check(false);
    assert.throws(() => check(true), /did not scroll/);
    markers[1].camera[0] = 52;
    assert.throws(() => check(false), /stationary/);
    check(true);
    markers[0].active = false;
    assert.throws(() => check(true), /active player/);
    markers[0].active = true;
    markers[1].sprites_drawn = 0;
    assert.throws(() => check(true), /sprite workload/);
});
