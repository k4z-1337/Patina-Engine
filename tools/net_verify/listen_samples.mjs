// Node verifies the page's claims against the live listen host, including when both avatars stand still.
import assert from 'node:assert/strict';

export async function checkListenSamples(ready, {start, samples}, end, nextWitness) {
    assert.equal(samples.length, 10, 'expected ten browser samples');
    const remote = samples.at(-1);
    assert.equal(end.peers, 2);
    assert.notEqual(ready.entity, remote.entity);
    for (const id of [ready.entity, remote.entity]) assert.ok(Number.isInteger(id) && id > 0);
    assert.deepEqual(start, end.start);
    assert.deepEqual(end.start, {[ready.entity]: [0, 0], [remote.entity]: [24, 0]});
    // This loopback fixture requires delivery of all 20 three-pixel moves.
    // A lost input on the unreliable lane must fail even when all worlds agree.
    assert.deepEqual(end.server, {[ready.entity]: [60, 0], [remote.entity]: [24, 60]},
        'unexpected settled positions after 20 moves');
    assert.deepEqual(end.host, end.server);
    assert.equal(end.hostTick, end.serverTick);

    let witness = end;
    let snapshots = 0n;
    for (const state of samples) {
        // A browser can skip snapshots. Every sample must still advance past
        // the previous matched tick, starting strictly after the settle signal.
        const tick = BigInt(state.serverTick);
        assert.ok(tick > BigInt(witness.serverTick), 'stale or repeated browser tick');
        const applied = BigInt(state.snapshots);
        assert.ok(applied > snapshots, 'browser snapshot count did not advance');
        snapshots = applied;
        while (BigInt(witness.serverTick) < tick) {
            const next = await nextWitness();
            assert.ok(BigInt(next.serverTick) > BigInt(witness.serverTick), 'stale host tick');
            assert.ok(next.marker > witness.marker, 'stale host marker');
            witness = next;
        }
        assert.equal(witness.serverTick, state.serverTick);
        assert.equal(witness.hostTick, state.serverTick);
        assert.deepEqual(witness.server, end.server);
        assert.deepEqual(witness.host, witness.server);
        assert.equal(state.connected, true);
        assert.equal(state.player, '202');
        assert.equal(state.entity, remote.entity);
        assert.equal(state.security, 'encrypted_authenticated');
        assert.deepEqual(state.world, end.server);
        assert.deepEqual(state.markers, {[ready.entity]: witness.marker, [remote.entity]: witness.marker},
            `browser ECS markers do not match server tick ${state.serverTick}`);
    }
    return remote;
}
