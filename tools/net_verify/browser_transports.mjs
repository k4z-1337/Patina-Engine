// Real-browser check of Patina's browser transports. The page runs the Rust `WebTransportAdapter`
// and `WsFallbackAdapter` (compiled to wasm, `net_probe`) against the Rust echo server
// (`net_echo`): WebTransport on the shared QUIC endpoint and the loopback WebSocket fallback.
//
// Proves, per browser and transport:
// 1. A session opens. WebTransport pins a 7-day ECDSA development certificate
//    (serverCertificateHashes).
// 2. All four lanes round-trip byte for byte, including a 48 KiB reliable message.
// 3. A burst of 64 reliable messages sent right after connecting all arrive back, in order.
// 4. An oversized unreliable message is refused by the adapter instead of being truncated, and a
//    datagram flood is shed and counted rather than queued without bound. On the WebSocket, once
//    the socket holds its limit of unsent bytes, a state flood keeps only the newest states
//    (half the send queue) and sheds the stale ones; the ones that arrive are the newest, in
//    order.
// 5. A server-side disconnect reaches the page with its reason, a page-side close reaches the
//    server, and each side reports it exactly once.
// 6. Sessions release their browser objects: none stay open after a server close, a page close,
//    dropping the adapter without closing it, or a refused origin.
// 7. A page from an origin the server does not allow cannot connect over either transport: the
//    WebTransport CONNECT and the WebSocket upgrade both get 403.
// 8. WebTransport read deadlines: an idle lane stream survives past the deadline, and streams the
//    server stalls mid-message are cancelled (more than the stream slots), so the session goes
//    on working.
// 9. Sessions the page closes while their handshake is finishing leave no unhandled rejection
//    and no open handle.
// 10. An inbound flood while the page stops polling for 300 ms: the server sends 3000 datagrams
//     and eight 48 KiB reliable messages. No poll returns more datagrams than the queue holds,
//     every reliable message arrives whole and in order, readers waiting for queue room set
//     almost no timers, and the session goes on working.
// 11. A WebSocket page that stops polling while the server sends 4.7 MiB of reliable messages:
//     past its 4 MiB inbound queue the client closes with "inbound queue overflow" instead of
//     losing a message, with no page error and no open handle.
// 12. WebSocket reconnect: a client the server drops reconnects after its backoff and echoes
//     again; disconnecting while a reconnect is pending cancels its timer and frees everything.
//
// usage: node tools/net_verify/browser_transports.mjs <net_echo binary> <wasm-bindgen dir> [chromium|firefox ...]
// Set PATINA_EXPECT_WEBTRANSPORT_KX to X25519MLKEM768 or X25519 to require it on all three echo sessions per browser.
import assert from 'node:assert/strict';
import {spawn} from 'node:child_process';
import {readFile} from 'node:fs/promises';
import http from 'node:http';
import path from 'node:path';
import readline from 'node:readline';
import {createRequire} from 'node:module';

const require = createRequire(import.meta.url);
const pwRoot = process.env.PATINA_PLAYWRIGHT_ROOT || path.resolve('target/proxy-browser');
const playwright = require(path.join(pwRoot, 'node_modules/playwright'));

const [echoBinary, probeDir, ...requested] = process.argv.slice(2);
assert.ok(echoBinary && probeDir, 'usage: browser_transports.mjs <echo binary> <probe dir> [browsers]');
const browsers = requested.length ? requested : ['chromium', 'firefox'];
const expectedKx = process.env.PATINA_EXPECT_WEBTRANSPORT_KX;

// Pages come from real loopback HTTP servers, not Playwright request interception: in Firefox,
// interception also captures the WebTransport CONNECT channel and aborts it.
async function startPageServer(probe) {
    const server = http.createServer(async (req, res) => {
        const name = new URL(req.url, 'http://127.0.0.1').pathname;
        if (name === '/') {
            res.writeHead(200, {'content-type': 'text/html; charset=utf-8'});
            return res.end('<!doctype html><title>patina transports</title>');
        }
        if (name === '/net_probe.js' || name === '/net_probe_bg.wasm') {
            res.writeHead(200, {'content-type': name.endsWith('.js') ? 'text/javascript' : 'application/wasm'});
            return res.end(await readFile(path.join(probe, name.slice(1))));
        }
        res.writeHead(404);
        res.end();
    });
    await new Promise(resolve => server.listen(0, '127.0.0.1', resolve));
    return {server, origin: `http://127.0.0.1:${server.address().port}`};
}

const allowedPages = await startPageServer(probeDir);
const refusedPages = await startPageServer(probeDir);
const ALLOWED = allowedPages.origin;
const REFUSED = refusedPages.origin;

function startServer() {
    const child = spawn(echoBinary, [ALLOWED], {stdio: ['pipe', 'pipe', 'inherit']});
    const lines = [];
    let onReady;
    const ready = new Promise((resolve, reject) => {
        onReady = resolve;
        child.once('exit', code => reject(Error(`echo server exited early with ${code}`)));
    });
    readline.createInterface({input: child.stdout}).on('line', line => {
        const event = JSON.parse(line);
        lines.push(event);
        if (event.event === 'ready') onReady(event);
    });
    return {child, lines, ready};
}

async function waitFor(predicate, label, ms = 10_000) {
    const deadline = Date.now() + ms;
    while (Date.now() < deadline) {
        if (predicate()) return;
        await new Promise(r => setTimeout(r, 20));
    }
    throw Error('timed out waiting for ' + label);
}

async function openPage(browser, origin) {
    const context = await browser.newContext();
    const page = await context.newPage();
    const errors = [];
    page.on('pageerror', e => errors.push(e.message));
    await page.goto(origin + '/');
    return {context, page, errors};
}

// Runs in the page: drive one wasm adapter through a full session, then open and close a second.
async function sessionInPage({transport, port, wsPort, pin}) {
    const wasm = await import('/net_probe.js');
    await wasm.default();
    const open = () => transport === 'webtransport'
        ? new wasm.WtProbe(`https://127.0.0.1:${port}/patina`, pin)
        : new wasm.WsProbe(`ws://127.0.0.1:${wsPort}/`);
    const sleep = ms => new Promise(r => setTimeout(r, ms));
    const events = [];
    const pump = probe => { for (const e of probe.poll()) events.push(e); };
    const waitFor = async (predicate, label) => {
        for (let i = 0; i < 500; i++) {
            if (predicate()) return;
            await sleep(20);
        }
        throw Error('page timed out waiting for ' + label + ': ' + JSON.stringify(events.map(e => e.kind + ':' + (e.detail ?? e.lane))));
    };
    const messages = lane => events.filter(e => e.kind === 'message' && e.lane === lane);
    const out = {};

    const probe = open();
    const pumping = setInterval(() => pump(probe), 5);
    try {
        await waitFor(() => events.some(e => e.kind === 'connected'), 'connected');
        // Burst first, before the server has sent anything.
        const burst = Array.from({length: 64}, (_, i) => new TextEncoder().encode(`burst-${i}`));
        for (const message of burst) probe.send(0, message);
        await waitFor(() => messages(0).length >= 64, 'the reliable burst');
        const echoed = messages(0).map(e => new TextDecoder().decode(e.payload));
        out.burst = burst.filter(m => echoed.includes(new TextDecoder().decode(m))).length;
        out.burstInOrder = echoed.every((text, i) => text === `burst-${i}`);
        events.length = 0;

        const big = new Uint8Array(48 * 1024).map((_, i) => (i * 31 + 7) & 0xff);
        const sent = {
            0: new TextEncoder().encode('control-hello'),
            1: big,
            2: new TextEncoder().encode('state-datagram'),
            3: new TextEncoder().encode('input-datagram'),
        };
        for (const lane of [0, 1]) probe.send(lane, sent[lane]);
        // Unreliable lanes may drop by design, so resend until each has echoed once.
        for (let attempt = 0; attempt < 20; attempt++) {
            for (const lane of [2, 3]) {
                if (!messages(lane).length) probe.send(lane, sent[lane]);
            }
            await sleep(50);
            if ([0, 1, 2, 3].every(l => messages(l).length)) break;
        }
        await waitFor(() => [0, 1, 2, 3].every(l => messages(l).length), 'all four lanes');
        out.echoes = {};
        for (const lane of [0, 1, 2, 3]) {
            const echo = messages(lane)[0];
            out.echoes[lane] = {
                bytes: echo.payload.length,
                identical: echo.payload.length === sent[lane].length && echo.payload.every((b, i) => b === sent[lane][i]),
            };
        }
        try {
            probe.send(2, new Uint8Array(1201));
            out.oversized = 'accepted';
        } catch (e) {
            out.oversized = String(e);
        }
        // bytes_sent counts payload bytes, as the native adapters do, not lane framing.
        const beforeOne = JSON.parse(probe.stats()).bytes_sent;
        probe.send(0, new Uint8Array(100));
        out.bytesSentFor100 = JSON.parse(probe.stats()).bytes_sent - beforeOne;
        // 500 datagrams in one turn: no write can settle in between, so past the adapter's
        // in-flight limit each is shed as stale and counted, never queued without bound.
        const before = JSON.parse(probe.stats());
        out.flood = {errors: 0};
        for (let i = 0; i < 500; i++) {
            try { probe.send(2, new TextEncoder().encode(`flood-${i}`)); } catch { out.flood.errors += 1; }
        }
        const after = JSON.parse(probe.stats());
        out.flood.sent = after.packets_sent - before.packets_sent;
        out.flood.shed = after.packets_dropped_stale - before.packets_dropped_stale;
        await sleep(200);
        if (transport === 'websocket') {
            // Fill the socket past its unsent-byte limit, then flood states in the same turn.
            await sleep(300);
            events.length = 0;
            const start = JSON.parse(probe.stats());
            const big = new Uint8Array(48 * 1024).fill(7);
            for (let i = 0; i < 6; i++) probe.send(1, big);
            for (let i = 0; i < 500; i++) probe.send(2, new TextEncoder().encode(`stale-${i}`));
            const end = JSON.parse(probe.stats());
            out.congested = {
                sent: end.packets_sent - start.packets_sent - 6,
                shed: end.packets_dropped_stale - start.packets_dropped_stale,
            };
            await waitFor(() => messages(1).length >= 6, 'the reliable messages behind the flood');
            await sleep(300);
            const states = messages(2)
                .map(e => new TextDecoder().decode(e.payload))
                .filter(t => t.startsWith('stale-'))
                .map(t => Number(t.slice(6)));
            out.congested.arrived = states.length;
            out.congested.oldest = Math.min(...states);
            out.congested.newest = Math.max(...states);
            out.congested.inOrder = states.every((n, i) => i === 0 || n > states[i - 1]);
        }
        out.stats = JSON.parse(probe.stats());
        probe.send(1, new TextEncoder().encode('close'));
        await waitFor(() => events.some(e => e.kind === 'disconnected'), 'server-side disconnect');
        await sleep(100);
        out.serverClose = events.filter(e => e.kind === 'disconnected').map(e => e.detail);
        out.handlesAfterServerClose = wasm.open_handles();
        try {
            probe.send(0, new Uint8Array([1]));
            out.sendAfterClose = 'accepted';
        } catch (e) {
            out.sendAfterClose = String(e);
        }
    } finally {
        clearInterval(pumping);
    }

    events.length = 0;
    const second = open();
    const pumpingSecond = setInterval(() => pump(second), 5);
    try {
        await waitFor(() => events.some(e => e.kind === 'connected'), 'second session connected');
        second.disconnect();
        second.disconnect();
        await sleep(200);
        pump(second);
        out.pageClose = events.filter(e => e.kind === 'disconnected').length;
        out.handlesAfterPageClose = wasm.open_handles();
    } finally {
        clearInterval(pumpingSecond);
    }

    // A third session is dropped (freed) without a disconnect call.
    events.length = 0;
    const third = open();
    const pumpingThird = setInterval(() => pump(third), 5);
    try {
        await waitFor(() => events.some(e => e.kind === 'connected'), 'third session connected');
    } finally {
        clearInterval(pumpingThird);
    }
    third.free();
    await sleep(200);
    out.handlesAfterDrop = wasm.open_handles();
    return out;
}

// WebTransport read deadlines, with a 400 ms limit: a lane stream idle longer than that between
// messages lives on, while streams the server stalls partway through a message are cancelled,
// more of them than the eight incoming stream slots, and the session keeps working.
async function deadlineInPage({port, pin}) {
    const wasm = await import('/net_probe.js');
    await wasm.default();
    const sleep = ms => new Promise(r => setTimeout(r, ms));
    const events = [];
    const probe = wasm.WtProbe.new_with_stream_timeout(`https://127.0.0.1:${port}/patina`, pin, 400);
    const pumping = setInterval(() => { for (const e of probe.poll()) events.push(e); }, 5);
    const text = e => new TextDecoder().decode(e.payload);
    const waitFor = async (predicate, label) => {
        for (let i = 0; i < 300; i++) {
            if (predicate()) return;
            await sleep(20);
        }
        throw Error('page timed out waiting for ' + label);
    };
    const echoed = message => events.some(e => e.kind === 'message' && e.lane === 0 && text(e) === message);
    const out = {};
    try {
        await waitFor(() => events.some(e => e.kind === 'connected'), 'connected');
        probe.send(0, new TextEncoder().encode('idle-1'));
        await waitFor(() => echoed('idle-1'), 'the first echo');
        await sleep(600);
        probe.send(0, new TextEncoder().encode('idle-2'));
        await waitFor(() => echoed('idle-2'), 'an echo on the stream idle past the deadline');
        out.idleStreamSurvived = true;
        for (let i = 0; i < 10; i++) probe.send(0, new TextEncoder().encode('stall'));
        await sleep(2000);
        probe.send(0, new TextEncoder().encode('after-stalls'));
        await waitFor(() => echoed('after-stalls'), 'an echo after the stalled streams');
        out.echoAfterStalls = true;
    } finally {
        clearInterval(pumping);
        out.disconnects = events.filter(e => e.kind === 'disconnected').map(e => e.detail);
        out.stalledMessagesDelivered = events.filter(e => e.kind === 'message' && e.lane === 1).length;
        probe.disconnect();
    }
    return out;
}

// Sessions closed by the page while their handshake is finishing, at delays from 0 to 57 ms: none
// may leave an unhandled promise rejection or an open handle behind.
async function earlyCloseInPage({port, pin}) {
    const wasm = await import('/net_probe.js');
    await wasm.default();
    const sleep = ms => new Promise(r => setTimeout(r, ms));
    const out = {connectedBeforeClose: 0};
    for (let delay = 0; delay < 60; delay += 3) {
        const probe = new wasm.WtProbe(`https://127.0.0.1:${port}/patina`, pin);
        await sleep(delay);
        if (probe.poll().some(e => e.kind === 'connected')) out.connectedBeforeClose += 1;
        probe.disconnect();
        probe.free();
    }
    await sleep(1500);
    out.handles = wasm.open_handles();
    return out;
}

// An inbound flood the page does not poll for 300 ms; see item 10 above.
async function floodInPage({port, pin}) {
    const wasm = await import('/net_probe.js');
    await wasm.default();
    const realSetTimeout = globalThis.setTimeout.bind(globalThis);
    const sleep = ms => new Promise(r => realSetTimeout(r, ms));
    let timers = 0;
    globalThis.setTimeout = (...args) => { timers += 1; return realSetTimeout(...args); };
    const probe = new wasm.WtProbe(`https://127.0.0.1:${port}/patina`, pin);
    const text = e => new TextDecoder().decode(e.payload);
    const out = {datagrams: 0, maxDatagramsPerPoll: 0, reliable: [], done: false, echoed: false};
    const take = () => {
        let datagrams = 0;
        for (const e of probe.poll()) {
            if (e.kind === 'connected') out.connected = true;
            else if (e.kind === 'disconnected') out.disconnected = e.detail;
            else if (e.kind === 'message' && e.lane === 2) datagrams += 1;
            else if (e.kind === 'message' && e.lane === 1) {
                out.reliable.push({len: e.payload.length, byte: e.payload[0], whole: e.payload.every(b => b === e.payload[0])});
            } else if (e.kind === 'message' && e.lane === 0 && text(e) === 'flood-done') out.done = true;
            else if (e.kind === 'message' && e.lane === 0 && text(e) === 'after-flood') out.echoed = true;
        }
        out.datagrams += datagrams;
        out.maxDatagramsPerPoll = Math.max(out.maxDatagramsPerPoll, datagrams);
    };
    const until = async (predicate, label) => {
        for (let i = 0; i < 2000 && !predicate(); i++) { take(); await sleep(5); }
        if (!predicate()) throw Error('page timed out waiting for ' + label + ': ' + JSON.stringify(out));
    };
    try {
        await until(() => out.connected, 'connected');
        probe.send(0, new TextEncoder().encode('flood-in'));
        const before = timers;
        await sleep(300);
        out.timersWhilePaused = timers - before;
        await until(() => out.done && out.reliable.length === 8, 'the flood');
        probe.send(0, new TextEncoder().encode('after-flood'));
        await until(() => out.echoed, 'an echo after the flood');
        out.droppedStale = JSON.parse(probe.stats()).packets_dropped_stale;
    } finally {
        globalThis.setTimeout = realSetTimeout;
        probe.disconnect();
    }
    return out;
}

// See item 11 above.
async function wsOverflowInPage({wsPort}) {
    const wasm = await import('/net_probe.js');
    await wasm.default();
    const sleep = ms => new Promise(r => setTimeout(r, ms));
    const probe = new wasm.WsProbe(`ws://127.0.0.1:${wsPort}/`);
    const out = {events: []};
    const take = () => {
        for (const e of probe.poll()) {
            if (e.kind === 'message') out.messages = (out.messages ?? 0) + 1;
            else out.events.push(e.kind === 'disconnected' ? `disconnected: ${e.detail}` : e.kind);
        }
    };
    for (let i = 0; i < 500 && !out.events.includes('connected'); i++) { take(); await sleep(10); }
    probe.send(0, new TextEncoder().encode('flood-big'));
    // Not polling, as a game whose tab is in the background.
    await sleep(3000);
    for (let i = 0; i < 100 && !out.events.some(e => e.startsWith('disconnected')); i++) { take(); await sleep(10); }
    await sleep(200);
    out.handles = wasm.open_handles();
    probe.free();
    return out;
}

// WebSocket reconnect: a client the server drops reconnects after its backoff and echoes on the
// new session; a disconnect while a reconnect is pending cancels it and releases everything.
async function reconnectInPage({wsPort}) {
    const wasm = await import('/net_probe.js');
    await wasm.default();
    const sleep = ms => new Promise(r => setTimeout(r, ms));
    const url = `ws://127.0.0.1:${wsPort}/`;
    const out = {};
    const run = async (probe, events, label, predicate) => {
        for (let i = 0; i < 300; i++) {
            for (const e of probe.poll()) events.push(e);
            if (predicate()) return;
            await sleep(10);
        }
        throw Error('page timed out waiting for ' + label);
    };
    const text = e => new TextDecoder().decode(e.payload);
    const kinds = events => events.map(e => e.kind === 'message' ? 'message:' + text(e) : e.kind);

    // 1. Dropped by the server, back after the backoff.
    let events = [];
    let probe = wasm.WsProbe.new_with_reconnect(url, 50, 200);
    await run(probe, events, 'connected', () => events.some(e => e.kind === 'connected'));
    probe.send(0, new TextEncoder().encode('before'));
    await run(probe, events, 'the first echo', () => kinds(events).includes('message:before'));
    probe.send(0, new TextEncoder().encode('close'));
    let attempt = 0;
    await run(probe, events, 'a second connection', () => {
        attempt = Math.max(attempt, probe.reconnecting_attempt());
        return events.filter(e => e.kind === 'connected').length === 2;
    });
    out.reconnectAttemptSeen = attempt;
    out.attemptAfterReconnect = probe.reconnecting_attempt();
    probe.send(0, new TextEncoder().encode('after'));
    await run(probe, events, 'an echo after reconnecting', () => kinds(events).includes('message:after'));
    out.events = kinds(events);
    out.handlesWhileConnected = wasm.open_handles();
    probe.disconnect();
    probe.free();
    out.handlesAfterDisconnect = wasm.open_handles();

    // 2. Disconnected while the reconnect waits out a 1 s backoff.
    events = [];
    probe = wasm.WsProbe.new_with_reconnect(url, 1000, 1000);
    await run(probe, events, 'connected', () => events.some(e => e.kind === 'connected'));
    probe.send(0, new TextEncoder().encode('close'));
    await run(probe, events, 'a pending reconnect', () => probe.reconnecting_attempt() >= 1);
    out.handlesWhilePending = wasm.open_handles();
    probe.disconnect();
    out.handlesAfterCancel = wasm.open_handles();
    await sleep(1500);
    for (const e of probe.poll()) events.push(e);
    out.cancelledEvents = kinds(events);
    probe.free();
    return out;
}

// Both transports from a page whose origin the server does not allow.
async function refusedInPage({port, wsPort, pin}) {
    const wasm = await import('/net_probe.js');
    await wasm.default();
    const attempt = async probe => {
        for (let i = 0; i < 500; i++) {
            const events = probe.poll();
            if (events.length) {
                await new Promise(r => setTimeout(r, 100));
                return {events: [...events, ...probe.poll()].map(e => ({kind: e.kind, detail: e.detail}))};
            }
            await new Promise(r => setTimeout(r, 20));
        }
        return {events: []};
    };
    const webtransport = await attempt(new wasm.WtProbe(`https://127.0.0.1:${port}/patina`, pin));
    const websocket = await attempt(new wasm.WsProbe(`ws://127.0.0.1:${wsPort}/`));
    return {webtransport, websocket, handles: wasm.open_handles()};
}

function check(result, transport) {
    for (const lane of ['0', '1', '2', '3']) {
        assert.ok(result.echoes[lane].identical, `lane ${lane} echo differs`);
    }
    assert.equal(result.burst, 64);
    assert.ok(result.burstInOrder, 'reliable burst arrived out of order');
    assert.equal(result.echoes['1'].bytes, 48 * 1024);
    assert.equal(result.server.bigMessageBytes, 48 * 1024);
    assert.deepEqual(result.server.messageLanes, [0, 1, 2, 3]);
    assert.match(result.oversized, /exceeds/);
    assert.equal(result.flood.errors, 0, 'a datagram send threw under load');
    assert.equal(result.flood.sent + result.flood.shed, 500, `datagrams unaccounted for: ${JSON.stringify(result.flood)}`);
    if (transport === 'webtransport') {
        // WebTransportConfig::default().max_send_queue
        assert.ok(result.flood.sent <= 64 && result.flood.shed >= 436, JSON.stringify(result.flood));
    } else {
        // WsConfig::default().max_send_queue is 256, so 128 states wait and 372 are shed.
        const c = result.congested;
        assert.deepEqual([c.sent, c.shed], [128, 372], JSON.stringify(c));
        assert.ok(c.arrived > 0 && c.arrived <= 128 && c.oldest >= 372 && c.inOrder, JSON.stringify(c));
    }
    assert.match(result.sendAfterClose, /disconnect/i);
    assert.equal(result.serverClose.length, 1);
    if (transport === 'webtransport') {
        assert.equal(result.serverClose[0], 'WebTransport session closed: closed by the echo server');
    } else {
        assert.match(result.serverClose[0], /closed by the echo server/);
    }
    assert.equal(result.pageClose, 1);
    assert.equal(result.bytesSentFor100, 100, 'bytes_sent should count payload bytes');
    assert.equal(result.handlesAfterServerClose, 0, 'a server-closed session kept its handles');
    assert.equal(result.handlesAfterPageClose, 0, 'a page-closed session kept its handles');
    assert.equal(result.handlesAfterDrop, 0, 'a dropped adapter kept its session open');
    assert.equal(result.server.connected.length, 3);
    assert.equal(result.server.disconnected.length, 3);
    assert.equal(result.stats.degraded, transport === 'websocket');
    if (transport === 'webtransport') {
        assert.ok(result.server.connected.every(r => r.includes('webtransport /patina origin ' + ALLOWED)));
        for (const [index, group] of result.server.keyExchangeGroups.entries()) {
            assert.ok(group === 'X25519MLKEM768' || group === 'X25519',
                `Missing or unknown key exchange group on ${result.server.connected[index]}`);
            if (expectedKx !== undefined) assert.equal(group, expectedKx);
        }
        // The page's disconnect reason reaches the server in the session close.
        assert.ok(result.server.disconnected.some(r => r.includes('closed by the page')), JSON.stringify(result.server.disconnected));
    }
    assert.deepEqual(result.pageErrors, []);
}

const server = startServer();
const results = {};
try {
    const {port, ws_port: wsPort, cert_sha256: pin, not_after_unix: notAfter} = await server.ready;
    results.server = {port, wsPort, notAfterDays: (notAfter - Date.now() / 1000) / 86400};
    for (const name of browsers) {
        const launchOptions = name === 'firefox' ? {firefoxUserPrefs: {
            'network.http.http3.enable': true,
            'network.webtransport.enabled': true,
            'network.webtransport.datagrams.enabled': true,
        }} : {};
        const browser = await playwright[name].launch({headless: true, ...launchOptions});
        results[name] = {version: browser.version()};
        try {
            for (const transport of ['webtransport', 'websocket']) {
                const result = {};
                results[name][transport] = result;
                try {
                    const before = server.lines.length;
                    const seen = () => server.lines.slice(before).filter(e => e.transport === transport);
                    const allowed = await openPage(browser, ALLOWED);
                    Object.assign(result, await allowed.page.evaluate(sessionInPage, {transport, port, wsPort, pin}));
                    await waitFor(() => seen().filter(e => e.event === 'disconnected').length >= 3, 'the server to see all three sessions end');
                    await new Promise(r => setTimeout(r, 200));
                    result.server = {
                        connected: seen().filter(e => e.event === 'connected').map(e => e.remote),
                        messageLanes: [...new Set(seen().filter(e => e.event === 'message').map(e => e.lane))].sort(),
                        bigMessageBytes: seen().find(e => e.event === 'message' && e.lane === 1 && e.len > 1000)?.len,
                        disconnected: seen().filter(e => e.event === 'disconnected').map(e => e.reason),
                    };
                    if (transport === 'webtransport') {
                        // The echo server reports the negotiated TLS group for each accepted session.
                        result.server.keyExchangeGroups = result.server.connected.map(r => / kx=(\S+)$/.exec(r)?.[1] ?? null);
                    }
                    result.pageErrors = allowed.errors;
                    await allowed.context.close();
                    check(result, transport);
                    result.pass = true;
                } catch (error) {
                    result.pass = false;
                    result.error = String(error?.stack || error);
                    const tally = {};
                    for (const e of server.lines.filter(e => e.transport === transport)) {
                        const key = e.event + (e.lane === undefined ? '' : ':' + e.lane);
                        tally[key] = (tally[key] || 0) + 1;
                    }
                    result.serverEvents = tally;
                    result.serverErrors = server.lines.filter(e => e.event === 'send_failed').slice(0, 5);
                }
            }
            const deadline = {};
            results[name].readDeadline = deadline;
            try {
                const before = server.lines.length;
                const page = await openPage(browser, ALLOWED);
                Object.assign(deadline, await page.page.evaluate(deadlineInPage, {port, pin}));
                const stopped = () => Math.max(0, ...server.lines.slice(before).filter(e => e.event === 'stalled_stream_stopped').map(e => e.total));
                const startTotal = Math.max(0, ...server.lines.slice(0, before).filter(e => e.event === 'stalled_stream_stopped').map(e => e.total));
                await waitFor(() => stopped() - startTotal >= 10, 'the browser to stop all ten stalled streams').catch(() => {});
                deadline.stalledStreamsStopped = stopped() - startTotal;
                deadline.pageErrors = page.errors;
                await page.context.close();
                assert.ok(deadline.idleStreamSurvived);
                assert.ok(deadline.echoAfterStalls);
                assert.equal(deadline.stalledStreamsStopped, 10, 'stalled streams the browser kept');
                assert.equal(deadline.stalledMessagesDelivered, 0);
                assert.deepEqual(deadline.disconnects, []);
                assert.deepEqual(deadline.pageErrors, []);
                deadline.pass = true;
            } catch (error) {
                deadline.pass = false;
                deadline.error = String(error?.stack || error);
            }
            const early = {};
            results[name].earlyClose = early;
            try {
                const page = await openPage(browser, ALLOWED);
                Object.assign(early, await page.page.evaluate(earlyCloseInPage, {port, pin}));
                await new Promise(r => setTimeout(r, 300));
                early.pageErrors = page.errors;
                await page.context.close();
                assert.equal(early.handles, 0, 'a session closed early kept its handles');
                assert.deepEqual(early.pageErrors, []);
                early.pass = true;
            } catch (error) {
                early.pass = false;
                early.error = String(error?.stack || error);
            }
            const flood = {};
            results[name].inboundFlood = flood;
            const floodFrom = server.lines.length;
            try {
                const before = floodFrom;
                const page = await openPage(browser, ALLOWED);
                Object.assign(flood, await page.page.evaluate(floodInPage, {port, pin}));
                flood.server = server.lines.slice(before).find(e => e.event === 'flood_sent');
                flood.pageErrors = page.errors;
                await page.context.close();
                assert.equal(flood.disconnected, undefined, flood.disconnected);
                assert.equal(flood.server?.reliable_failed, 0, JSON.stringify(flood.server));
                assert.deepEqual(flood.reliable.map(m => m.byte), [0, 1, 2, 3, 4, 5, 6, 7]);
                assert.ok(flood.reliable.every(m => m.len === 48 * 1024 && m.whole), JSON.stringify(flood.reliable));
                assert.ok(flood.datagrams > 0, 'no datagram arrived');
                assert.ok(flood.maxDatagramsPerPoll <= 2048, `one poll returned ${flood.maxDatagramsPerPoll} datagrams`);
                // A reader waiting for room used to check every 4 ms (about 75 timers here).
                assert.ok(flood.timersWhilePaused <= 10, `${flood.timersWhilePaused} timers while the page was not polling`);
                assert.ok(flood.echoed);
                assert.deepEqual(flood.pageErrors, []);
                flood.pass = true;
            } catch (error) {
                flood.pass = false;
                flood.error = String(error?.stack || error);
                flood.serverLines = server.lines.slice(floodFrom).filter(e => e.event !== 'message').slice(0, 10);
            }
            const overflow = {};
            results[name].websocketOverflow = overflow;
            try {
                const before = server.lines.length;
                const page = await openPage(browser, ALLOWED);
                Object.assign(overflow, await page.page.evaluate(wsOverflowInPage, {wsPort}));
                await new Promise(r => setTimeout(r, 300));
                overflow.server = server.lines.slice(before).find(e => e.event === 'flood_big_sent');
                overflow.pageErrors = page.errors;
                await page.context.close();
                assert.equal(overflow.events[0], 'connected', JSON.stringify(overflow.events));
                assert.match(overflow.events[1] ?? '', /disconnected: inbound queue overflow/, JSON.stringify(overflow.events));
                assert.equal(overflow.events.length, 2, JSON.stringify(overflow.events));
                assert.ok(overflow.messages < 80, `${overflow.messages} messages kept`);
                assert.equal(overflow.handles, 0, 'the closed socket kept its handles');
                assert.deepEqual(overflow.pageErrors, []);
                overflow.pass = true;
            } catch (error) {
                overflow.pass = false;
                overflow.error = String(error?.stack || error);
            }
            const reconnect = {};
            results[name].websocketReconnect = reconnect;
            try {
                const before = server.lines.length;
                const seen = () => server.lines.slice(before).filter(e => e.transport === 'websocket');
                const page = await openPage(browser, ALLOWED);
                Object.assign(reconnect, await page.page.evaluate(reconnectInPage, {wsPort}));
                await new Promise(r => setTimeout(r, 300));
                reconnect.serverConnects = seen().filter(e => e.event === 'connected').length;
                reconnect.serverDisconnects = seen().filter(e => e.event === 'disconnected').length;
                reconnect.pageErrors = page.errors;
                await page.context.close();
                assert.deepEqual(reconnect.events, ['connected', 'message:before', 'disconnected', 'connected', 'message:after']);
                assert.ok(reconnect.reconnectAttemptSeen >= 1, 'no reconnect attempt was reported');
                assert.equal(reconnect.attemptAfterReconnect, 0);
                assert.equal(reconnect.handlesWhileConnected, 1);
                assert.equal(reconnect.handlesAfterDisconnect, 0);
                assert.equal(reconnect.handlesWhilePending, 1, 'the pending reconnect is not held');
                assert.equal(reconnect.handlesAfterCancel, 0, 'a cancelled reconnect kept its timer');
                assert.deepEqual(reconnect.cancelledEvents, ['connected', 'disconnected', 'disconnected']);
                // Two sessions in the first part and one in the second; none after the cancel.
                assert.equal(reconnect.serverConnects, 3);
                assert.equal(reconnect.serverDisconnects, 3);
                assert.deepEqual(reconnect.pageErrors, []);
                reconnect.pass = true;
            } catch (error) {
                reconnect.pass = false;
                reconnect.error = String(error?.stack || error);
            }
            const refusal = {};
            results[name].refusedOrigin = refusal;
            try {
                const before = server.lines.length;
                const refused = await openPage(browser, REFUSED);
                const refusedResult = await refused.page.evaluate(refusedInPage, {port, wsPort, pin});
                refusal.events = refusedResult.webtransport.events;
                refusal.websocketEvents = refusedResult.websocket.events;
                refusal.handles = refusedResult.handles;
                await new Promise(r => setTimeout(r, 200));
                refusal.serverConnects = server.lines.slice(before).filter(e => e.event === 'connected').length;
                await refused.context.close();
                assert.equal(refusal.events.length, 1);
                assert.equal(refusal.events[0].kind, 'disconnected');
                // The WebSocket upgrade gets 403: the page sees the socket fail, never open.
                assert.ok(refusal.websocketEvents.some(e => e.kind === 'disconnected'), JSON.stringify(refusal.websocketEvents));
                assert.ok(!refusal.websocketEvents.some(e => e.kind === 'connected'), JSON.stringify(refusal.websocketEvents));
                assert.equal(refusal.serverConnects, 0);
                refusal.websocketOriginRefusals = server.lines.slice(before).filter(e => e.event === 'origin_refused').length;
                assert.equal(refusal.websocketOriginRefusals, 1, 'the WebSocket server never refused the origin');
                assert.match(refusal.websocketEvents.find(e => e.kind === 'disconnected').detail, /failed to open/);
                assert.equal(refusal.handles, 0, 'a refused session kept its handles');
                refusal.pass = true;
            } catch (error) {
                refusal.pass = false;
                refusal.error = String(error?.stack || error);
            }
        } finally {
            await browser.close();
        }
    }
} finally {
    server.child.stdin.end();
    server.child.kill();
    allowedPages.server.close();
    refusedPages.server.close();
}
console.log(JSON.stringify(results, null, 2));
const passed = browsers.every(name => ['webtransport', 'websocket', 'readDeadline', 'earlyClose', 'inboundFlood', 'websocketOverflow', 'websocketReconnect', 'refusedOrigin'].every(k => results[name]?.[k]?.pass));
process.exit(passed ? 0 : 1);
