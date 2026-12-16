import assert from 'node:assert/strict';
import test from 'node:test';
import {checkListenSamples} from './listen_samples.mjs';

function fixture() {
    const start = {1: [0, 0], 2: [24, 0]};
    const server = {1: [60, 0], 2: [24, 60]};
    const tick = offset => String(2n ** 53n + BigInt(offset));
    const host = offset => ({
        serverTick: tick(offset), hostTick: tick(offset), marker: 11 + offset,
        peers: 2, start, host: server, server,
    });
    // Poll every other snapshot. Even a label shifted back one tick will still
    // name a fresh host report with identical positions.
    const samples = Array.from({length: 10}, (_, i) => {
        const report = host(2 * (i + 1));
        return {
            serverTick: report.serverTick, snapshots: String(50 + i),
            markers: {1: report.marker, 2: report.marker}, world: server,
            player: '202', entity: 2, security: 'encrypted_authenticated', connected: true,
        };
    });
    let offset = 0;
    const verify = () => checkListenSamples({entity: 1}, {start, samples}, host(0), () => {
        assert.ok(++offset <= 20, 'read past the last host witness');
        return host(offset);
    });
    return {samples, server, verify};
}

test('fresh browser samples may skip ticks without rounding the server clock', async () => {
    const {samples, verify} = fixture();
    assert.equal(await verify(), samples.at(-1));
});

test('ten copies of one sample do not prove ten ticks', async () => {
    const {samples, verify} = fixture();
    samples.fill(samples[0]);
    await assert.rejects(verify(), /stale or repeated browser tick/);
});

test('all ten samples must follow settlement and advance the applied snapshot count', async () => {
    const short = fixture();
    short.samples.pop();
    await assert.rejects(short.verify(), /expected ten browser samples/);
    const stale = fixture();
    stale.samples[0].serverTick = String(2n ** 53n);
    await assert.rejects(stale.verify(), /stale or repeated browser tick/);
    const stuck = fixture();
    stuck.samples[1].snapshots = stuck.samples[0].snapshots;
    await assert.rejects(stuck.verify(), /snapshot count did not advance/);
});

test('identical settled poses cannot hide a tick label one behind', async () => {
    const {samples, verify} = fixture();
    for (const state of samples) state.serverTick = String(BigInt(state.serverTick) - 1n);
    await assert.rejects(verify(), /browser ECS markers do not match/);
});

test('a lost movement fails even when both clients agree with the server', async () => {
    for (const [entity, axis] of [[1, 0], [2, 1]]) {
        const {server, verify} = fixture();
        server[entity][axis] -= 3;
        await assert.rejects(verify(), /unexpected settled positions/);
    }
});
