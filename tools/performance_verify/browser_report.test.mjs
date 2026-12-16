import test from 'node:test';
import assert from 'node:assert/strict';
import {budgetSummary, checkBudget} from './browser_report.mjs';

function report(samples, p95_us) {
    const duration_ns = Array.from({length: samples}, (_, i) => p95_us * 1000 - i);
    return {
        scene: 'demo', backend: 'BrowserWebGpu', browser: {version: '159', adapter: 'SwiftShader'},
        cpu: {profile: 'browser-webgpu', frame: {p95_us: 1200}, breaches: []},
        frame: {draw_calls: 1}, gpu_timestamp_available: true, gpu_frame_ns: duration_ns.at(-1),
        gpu_window: {
            samples, p95_us, limit_us: 66667,
            duration_ns,
            submitted_frame: Array.from({length: samples}, (_, i) => 66 + i),
            readback_gap_frames: Array(samples).fill(1),
            phases: {
                samples, p95_us: {World2d: 400, CompositeUpscale: p95_us - 400},
                at_frame_p95_ns: {World2d: 400000, CompositeUpscale: p95_us * 1000 - 400000},
            },
        },
    };
}

test('WebGPU requires ten completed samples and accepts p95 exactly at the limit', () => {
    assert.throws(() => checkBudget(report(9, 1), 'demo', 'webgpu'), /too few completed/);
    const under = report(10, 66666);
    checkBudget(under, 'demo', 'webgpu');
    assert.deepEqual(budgetSummary(under, 'demo', 'webgpu').gpu_window, under.gpu_window);
    checkBudget(report(10, 66667), 'demo', 'webgpu');
    const r = report(60, 66668);
    assert.throws(() => checkBudget(r, 'demo', 'webgpu'), {message: 'GPU p95 66668 us exceeds 66667 us'});
    const summary = budgetSummary(r, 'demo', 'webgpu');
    assert.deepEqual(JSON.parse(JSON.stringify(summary)), {
        scene: 'demo', backend: 'webgpu', frame: r.cpu.frame, adapter: 'SwiftShader',
        actual_backend: 'BrowserWebGpu', browser_version: '159',
        gpu_frame_ns: r.gpu_frame_ns, gpu_window: r.gpu_window, breaches: [],
    });
});

test('an available timestamp must complete and CPU breaches still fail independently', () => {
    const r = report(10, 1000);
    assert.throws(() => checkBudget({...r, gpu_frame_ns: 0}, 'demo', 'webgpu'), /never completed/);
    r.cpu.breaches.push('frame');
    assert.throws(() => checkBudget(r, 'demo', 'webgpu'), assert.AssertionError);
    assert.deepEqual(budgetSummary(r, 'demo', 'webgpu').breaches, ['frame']);
});

test('WebGL2 reports no timing window and refuses GPU timestamps', () => {
    const r = report(10, 1000);
    r.backend = 'Gl';
    r.cpu.profile = 'browser-webgl2';
    r.gpu_timestamp_available = false;
    r.gpu_frame_ns = null;
    delete r.gpu_window;
    checkBudget(r, 'demo', 'webgl2');
    const summary = budgetSummary(r, 'demo', 'webgl2');
    assert.equal(summary.actual_backend, 'Gl');
    assert.equal(summary.gpu_window, null);
    r.gpu_frame_ns = 1;
    assert.throws(() => checkBudget(r, 'demo', 'webgl2'), assert.AssertionError);
});
