import assert from 'node:assert/strict';

// Keep the requested backend for existing log readers and the actual renderer for diagnosis.
// Forward each timing window intact so durations stay paired with their frame and readback gap,
// and the per-phase split stays with the samples it came from.
export function budgetSummary(r, scene, backend) {
    return {
        scene, backend, frame: r.cpu.frame, adapter: r.browser.adapter,
        actual_backend: r.backend, browser_version: r.browser.version,
        gpu_frame_ns: r.gpu_frame_ns, gpu_window: r.gpu_window ?? null, breaches: r.cpu.breaches,
    };
}

export function checkBudget(r, name, backend) {
    assert.equal(r.scene, name);
    assert.equal(r.cpu.profile, 'browser-' + backend);
    assert.ok(r.frame.draw_calls > 0);
    if (r.gpu_timestamp_available) assert.ok(r.gpu_frame_ns > 0, 'GPU timestamp never completed');
    // Keep errors short. The annotation includes the full window once, with a 4000-character cap.
    if (r.gpu_window) {
        const {samples, p95_us, limit_us} = r.gpu_window;
        assert.ok(samples >= 10, 'too few completed GPU samples: ' + samples);
        assert.ok(p95_us <= limit_us, `GPU p95 ${p95_us} us exceeds ${limit_us} us`);
    }
    if (backend === 'webgl2') assert.equal(r.gpu_frame_ns, null);
    assert.deepEqual(r.cpu.breaches, []);
}
