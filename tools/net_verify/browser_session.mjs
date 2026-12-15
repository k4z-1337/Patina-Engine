// Browser players on a Patina dedicated server or an ECS listen host, end to end.
// With --listen, use a WebTransport-only Wasm ECS player and compare both games to the host's
// authoritative positions. Otherwise exercise the dedicated server and fallback as follows.
//
// Starts `patina-net-server` with a browser development certificate, a WebTransport path and
// the loopback WebSocket fallback. Then, in each browser, two pages join at the same time
// through Patina's Wasm `SessionProbe` (`FallbackClient` + `SessionClient`):
//
// 1. A WebTransport player reaches the server over HTTP/3.
// 2. A player whose UDP is dropped: its WebTransport URL points at a UDP port that swallows
//    every packet and never answers, as a network that drops UDP would. After the probe's
//    deadline it falls back to the WebSocket path on its own.
//
// Each player must complete the session handshake (`Welcome` names its avatar), send move
// inputs, and see its own avatar move in the server's state. Each must also see the other
// player's avatar, and the server's /metrics must count both players at once.
//
// usage: node tools/net_verify/browser_session.mjs <patina-net-server> <probe dir> [chromium|firefox ...]
//        node tools/net_verify/browser_session.mjs --listen <net_listen> <probe dir> [chromium|firefox ...]
import assert from 'node:assert/strict';
import {spawn} from 'node:child_process';
import dgram from 'node:dgram';
import {once} from 'node:events';
import {readFile} from 'node:fs/promises';
import http from 'node:http';
import path from 'node:path';
import readline from 'node:readline';
import {createRequire} from 'node:module';

const require = createRequire(import.meta.url);
const pwRoot = process.env.PATINA_PLAYWRIGHT_ROOT || path.resolve('target/proxy-browser');
const playwright = require(path.join(pwRoot, 'node_modules/playwright'));

const listen = process.argv[2] === '--listen';
const [serverBinary, probeDir, ...requested] = process.argv.slice(listen ? 3 : 2);
assert.ok(serverBinary && probeDir, 'usage: browser_session.mjs [--listen] <server> <probe dir> [browsers]');
const browsers = requested.length ? requested : ['chromium', 'firefox'];
assert.equal(new Set(browsers).size, browsers.length, 'repeat runs in separate processes');
// How long the probe gives WebTransport before falling back.
const FALLBACK_DEADLINE_MS = 3000;

// Pages come from a real loopback HTTP server: Playwright interception aborts Firefox's
// WebTransport CONNECT.
const pages = http.createServer(async (req, res) => {
    const name = new URL(req.url, 'http://127.0.0.1').pathname;
    if (name === '/') {
        res.writeHead(200, {'content-type': 'text/html; charset=utf-8'});
        return res.end('<!doctype html><title>patina session</title>');
    }
    if (name === '/net_probe.js' || name === '/net_probe_bg.wasm') {
        res.writeHead(200, {'content-type': name.endsWith('.js') ? 'text/javascript' : 'application/wasm'});
        return res.end(await readFile(path.join(probeDir, name.slice(1))));
    }
    res.writeHead(404);
    res.end();
});
await new Promise(resolve => pages.listen(0, '127.0.0.1', resolve));
const ORIGIN = `http://127.0.0.1:${pages.address().port}`;

// A UDP port that receives and never answers.
const silent = listen ? null : dgram.createSocket('udp4');
let swallowed = 0;
if (silent) {
    silent.on('message', () => { swallowed += 1; });
    await new Promise(resolve => silent.bind(0, '127.0.0.1', resolve));
}
const SILENT_PORT = silent?.address().port;

const serverLines = [];
function startServer() {
    const child = spawn(serverBinary, [
        '--bind', '127.0.0.1:0',
        '--dev-browser-cert',
        '--webtransport-path', '/patina',
        '--webtransport-origin', ORIGIN,
        '--ws-fallback-bind', '127.0.0.1:0',
        '--metrics-bind', '127.0.0.1:0',
        '--max-ticks', '0',
    ], {stdio: ['ignore', 'pipe', 'inherit']});
    const ready = new Promise((resolve, reject) => {
        child.once('exit', code => reject(Error(`patina-net-server exited early with ${code}`)));
        readline.createInterface({input: child.stdout}).on('line', line => {
            let event;
            try { event = JSON.parse(line); } catch { serverLines.push(line); return; }
            if (event.event === 'patina_dedicated_ready') resolve(event);
            else serverLines.push(event);
        });
    });
    return {child, ready};
}

async function metrics(addr) {
    return await new Promise((resolve, reject) => {
        http.get(`http://${addr}/metrics`, res => {
            let body = '';
            res.on('data', chunk => { body += chunk; });
            res.on('end', () => resolve(body));
        }).on('error', reject);
    });
}

// Runs in the page: join, move right for at least `moveMs` and until another player's avatar has
// been seen, and report what happened. The page then keeps polling, as a game would, until the
// harness closes it.
async function playInPage({wtUrl, pin, wsUrl, session, deadlineMs, moveMs}) {
    const wasm = await import('/net_probe.js');
    await wasm.default();
    const sleep = ms => new Promise(r => setTimeout(r, ms));
    const started = performance.now();
    const probe = new wasm.SessionProbe(
        wtUrl, pin, wsUrl, session.schema_hash, session.content_hash, session.mode_id, deadlineMs);
    const out = {xs: [], others: [], states: 0};
    let tick = 0;
    let movingSince = null;
    while (performance.now() - started < deadlineMs + 15000) {
        for (const e of probe.poll(performance.now())) {
            if (e.kind === 'welcomed') {
                out.welcomedMs = Math.round(performance.now() - started);
                out.player = e.player;
                out.entity = e.entity;
                movingSince = performance.now();
            } else if (e.kind === 'state') {
                out.states += 1;
                if (e.x !== null) out.xs.push(e.x);
                for (const id of e.entities) {
                    if (id !== out.entity && !out.others.includes(id)) out.others.push(id);
                }
            } else if (e.kind === 'rejected' || e.kind === 'disconnected') {
                out[e.kind] = e.detail;
            }
        }
        if (out.rejected || out.disconnected) break;
        if (movingSince !== null) {
            tick += 1;
            try { probe.send_move(tick, 127); } catch (e) { out.sendError = String(e); }
            if (performance.now() - movingSince > moveMs && out.others.length) break;
        }
        await sleep(16);
    }
    out.usingFallback = probe.using_fallback();
    out.fallbackReason = probe.fallback_reason() ?? null;
    out.security = probe.security();
    out.firstX = out.xs[0] ?? null;
    out.lastX = out.xs.at(-1) ?? null;
    out.samples = out.xs.length;
    delete out.xs;
    // Keep playing until the harness has read the server's metrics.
    globalThis.patinaProbe = probe;
    globalThis.patinaLate = [];
    setInterval(() => {
        for (const e of probe.poll(performance.now())) {
            if (e.kind === 'disconnected' || e.kind === 'rejected') {
                globalThis.patinaLate.push(`${Math.round(performance.now() - started)} ms: ${e.kind}: ${e.detail}`);
            }
        }
        tick += 1;
        try { probe.send_move(tick, 0); } catch {}
    }, 16);
    return out;
}

function checkPlayer(result, wantFallback) {
    assert.equal(result.rejected, undefined, `rejected: ${result.rejected}`);
    assert.equal(result.disconnected, undefined, `disconnected: ${result.disconnected}`);
    assert.ok(result.player, 'never welcomed');
    assert.ok(Number.isInteger(result.entity) && result.entity > 0, 'Welcome named no avatar');
    assert.equal(result.usingFallback, wantFallback);
    if (wantFallback) {
        assert.match(result.fallbackReason, /did not connect within|primary transport failed/);
        assert.equal(result.security, 'unencrypted');
    } else {
        assert.equal(result.fallbackReason, null);
        assert.equal(result.security, 'encrypted_authenticated');
    }
    assert.ok(result.samples >= 10, `only ${result.samples} states named the avatar`);
    assert.ok(result.lastX > result.firstX, `avatar did not move: ${result.firstX} -> ${result.lastX}`);
    assert.equal(result.sendError, undefined, result.sendError);
}

// Runs in the page. The only signal back from the host is the tick after which to sample.
// Read the actual browser ECS on ten different server snapshots, never ten frames of one state.
async function playListen({webtransport_url, cert_sha256, session}) {
    const wasm = await import('/net_probe.js');
    await wasm.default();
    const probe = new wasm.ListenProbe(webtransport_url, cert_sha256,
        session.schema_hash, session.content_hash, session.mode_id);
    const deadline = performance.now() + 15000;
    const samples = [];
    let moves = 0;
    let start;
    let state;
    try {
        while (performance.now() < deadline) {
            const move = start !== undefined && moves < 20;
            state = probe.tick(move);
            if (state.rejected || state.disconnected) throw Error(JSON.stringify(state));
            if (move) moves++;
            if (!start && state.connected && BigInt(state.snapshots) >= 10n &&
                Object.keys(state.world).length === 2) start = state.world;
            if (moves === 20 && state.connected && globalThis.settledTick &&
                BigInt(state.serverTick) > BigInt(samples.at(-1)?.serverTick ?? globalThis.settledTick)) {
                samples.push(state);
                if (samples.length === 10) return {start, samples};
            }
            await new Promise(resolve => setTimeout(resolve, 16));
        }
        throw Error('Listen session did not settle: ' + JSON.stringify(state));
    } finally {
        probe.free();
    }
}

async function checkListen(page) {
    const child = spawn(serverBinary, [ORIGIN], {stdio: ['ignore', 'pipe', 'inherit'], timeout: 30000});
    const closed = new Promise(resolve => child.once('close', resolve));
    const lines = readline.createInterface({input: child.stdout})[Symbol.asyncIterator]();
    async function next(event) {
        const line = await lines.next();
        assert.ok(!line.done, 'listen host exited before ' + event);
        const report = JSON.parse(line.value);
        assert.equal(report.event, event);
        return report;
    }
    try {
        await once(child, 'spawn');
        const ready = await next('ready');
        // These IDs are assigned only by the fixture's authenticator for the expected links.
        assert.equal(ready.player, '101');
        assert.match(ready.webtransport_url, /^https:\/\/127\.0\.0\.1:\d+\/patina$/);
        const [{start, samples}, end] = await Promise.all([
            page.evaluate(playListen, ready),
            next('settled').then(async report => {
                await page.evaluate(tick => { globalThis.settledTick = tick; }, report.serverTick);
                return report;
            }),
        ]);
        const remote = samples.at(-1);
        assert.equal(end.peers, 2);
        assert.notEqual(ready.entity, remote.entity);
        assert.deepEqual(start, end.start);
        assert.deepEqual(end.host, end.server);
        assert.equal(Object.keys(end.server).length, 2);
        for (const [id, axis] of [[ready.entity, 0], [remote.entity, 1]]) {
            assert.ok(Number.isInteger(id) && id > 0);
            assert.ok(end.server[id][axis] > end.start[id][axis], 'avatar did not move');
            assert.equal(end.server[id][1 - axis], end.start[id][1 - axis]);
        }
        let witness = end;
        for (const state of samples) {
            while (BigInt(witness.serverTick) < BigInt(state.serverTick)) witness = await next('settled');
            assert.equal(witness.serverTick, state.serverTick);
            assert.equal(witness.hostTick, state.serverTick);
            assert.deepEqual(witness.server, end.server);
            assert.deepEqual(witness.host, witness.server);
            assert.equal(state.player, '202');
            assert.equal(state.entity, remote.entity);
            assert.equal(state.security, 'encrypted_authenticated');
            assert.deepEqual(state.world, end.server);
        }
        assert.equal(child.exitCode, null, 'host exited before verification');
        return {hostPlayer: ready.player, hostEntity: ready.entity, ...end, remote,
            matchingServerTicks: samples.map(sample => sample.serverTick)};
    } finally {
        child.kill();
        await closed;
    }
}

const results = {};
try {
    // A fresh server per browser, so no player from an earlier browser is still on it.
    for (const name of browsers) {
        const launchOptions = name === 'firefox' ? {firefoxUserPrefs: {
            'network.http.http3.enable': true,
            'network.webtransport.enabled': true,
            'network.webtransport.datagrams.enabled': true,
        }} : {};
        const browser = await playwright[name].launch({headless: true, ...launchOptions});
        const result = {version: browser.version()};
        results[name] = result;
        let server;
        try {
            const context = await browser.newContext();
            if (name === 'chromium') await context.grantPermissions(['local-network-access']).catch(() => {});
            const open = async () => {
                const page = await context.newPage();
                const errors = [];
                page.on('pageerror', e => errors.push(e.message));
                await page.goto(ORIGIN + '/');
                return {page, errors};
            };
            const direct = await open();
            if (listen) {
                result.listen = await checkListen(direct.page);
                assert.deepEqual(direct.errors, []);
                result.pass = true;
                continue;
            }
            server = startServer();
            const ready = await server.ready;
            const port = ready.quic_addr.split(':').at(-1);
            const common = {
                pin: ready.cert_sha256,
                wsUrl: `ws://${ready.ws_fallback_addr}/`,
                session: ready.session,
                deadlineMs: FALLBACK_DEADLINE_MS,
                moveMs: 2000,
            };
            results.server ??= {
                session: ready.session,
                authenticator: ready.authenticator,
                allowUnencrypted: ready.allow_unencrypted,
                silentPort: SILENT_PORT,
            };

            const dropped = await open();
            const swallowedBefore = swallowed;
            const [webtransport, fallback] = await Promise.all([
                direct.page.evaluate(playInPage, {...common, wtUrl: `https://127.0.0.1:${port}/patina`}),
                dropped.page.evaluate(playInPage, {...common, wtUrl: `https://127.0.0.1:${SILENT_PORT}/patina`}),
            ]);
            const scrapes = [];
            for (let i = 0; i < 3; i++) {
                const text = await metrics(ready.metrics_addr);
                scrapes.push(Number(/^patina_net_active_peers (\d+)/m.exec(text)?.[1]));
                await new Promise(r => setTimeout(r, 200));
            }
            result.activePeerScrapes = scrapes;
            result.lateEvents = {
                webtransport: await direct.page.evaluate(() => globalThis.patinaLate),
                fallback: await dropped.page.evaluate(() => globalThis.patinaLate),
            };
            result.webtransport = webtransport;
            result.fallback = fallback;
            result.activePeersWhileBothPlayed = Math.min(...scrapes);
            result.udpPacketsSwallowed = swallowed - swallowedBefore;
            result.pageErrors = [...direct.errors, ...dropped.errors];
            await context.close();

            checkPlayer(webtransport, false);
            checkPlayer(fallback, true);
            assert.notEqual(webtransport.player, fallback.player);
            assert.notEqual(webtransport.entity, fallback.entity);
            assert.ok(webtransport.others.includes(fallback.entity), 'the WebTransport player never saw the other avatar');
            assert.ok(fallback.others.includes(webtransport.entity), 'the fallback player never saw the other avatar');
            assert.equal(result.activePeersWhileBothPlayed, 2);
            assert.ok(result.udpPacketsSwallowed > 0, 'the dropped player never tried UDP');
            assert.deepEqual(result.pageErrors, []);
            result.pass = true;
        } catch (error) {
            result.pass = false;
            result.error = String(error?.stack || error);
        } finally {
            await browser.close();
            server?.child.kill();
        }
    }
} finally {
    pages.close();
    silent?.close();
}
results.serverLines = serverLines.slice(0, 50);
console.log(JSON.stringify(results, null, 2));
process.exit(browsers.every(name => results[name]?.pass) ? 0 : 1);
