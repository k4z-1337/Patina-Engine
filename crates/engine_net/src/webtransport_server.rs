//! Server side of WebTransport over HTTP/3 for browsers, on the same QUIC endpoint and UDP socket
//! as native `patina-1` peers (`#![forbid(unsafe_code)]`, native only).
//!
//! A browser connection negotiates ALPN `h3`, opens one WebTransport session with an extended
//! CONNECT to the configured path from an allowed origin, and then becomes an ordinary peer:
//! - unreliable lanes travel as HTTP datagrams `[quarter session id][lane][payload]`;
//! - each reliable lane travels on one long-lived WebTransport unidirectional stream
//!   (`[0x54][session id]`, then `[lane u8][len u32 LE][payload]` messages in order), the same
//!   inner framing as `patina-1`.
//!
//! `web-transport-proto` (pinned) encodes SETTINGS and decodes the CONNECT request and capsules;
//! stream typing, session checks and limits live here. Chromium still negotiates WebTransport
//! draft-02, which the SETTINGS sent here also advertise.
#![forbid(unsafe_code)]

use crate::quic_adapter::{
    QuicClientAdapter, QuicClientConfig, QuicServerAdapter, QuicServerConfig,
};
use crate::traits::{Lane, MAX_DATAGRAM_BYTES, NetError, TransportAdapter, TransportEvent};
use crate::webtransport_adapter::CertSha256Pin;
use bytes::{BufMut, Bytes, BytesMut};
use serde::{Deserialize, Serialize};
use std::net::SocketAddr;
use std::time::Duration;
use web_transport_proto::http::StatusCode;
use web_transport_proto::{ConnectRequest, ConnectResponse, Settings, VarInt};

/// ALPN for HTTP/3.
pub const ALPN_H3: &[u8] = b"h3";

/// HTTP/3 control stream.
const STREAM_CONTROL: u64 = 0x00;
const STREAM_QPACK_ENCODER: u64 = 0x02;
const STREAM_QPACK_DECODER: u64 = 0x03;
/// WebTransport unidirectional stream.
pub(crate) const STREAM_WEBTRANSPORT_UNI: u64 = 0x54;
const H3_STREAM_CREATION_ERROR: u32 = 0x103;
/// RFC 9114 `H3_EXCESSIVE_LOAD`.
const H3_EXCESSIVE_LOAD: u32 = 0x107;
/// Most bytes a peer may send on its HTTP/3 control and QPACK streams over a connection. The
/// server allows no dynamic QPACK table, so browsers send only SETTINGS and a few small frames;
/// past this the connection is closed rather than read for free indefinitely.
pub(crate) const MAX_H3_CONTROL_STREAM_BYTES: u64 = 256 * 1024;
/// Unidirectional streams an HTTP/3 peer keeps open for itself: control and the two QPACK streams.
pub(crate) const H3_CONTROL_STREAMS: u32 = 3;
/// HTTP/3 application error codes used when closing browser connections.
const H3_NO_ERROR: u32 = 0x100;
pub(crate) const H3_REQUEST_REJECTED: u32 = 0x10b;
const H3_FRAME_DATA: u64 = 0x00;
/// The protocol's limit on a close reason.
const MAX_CLOSE_REASON_BYTES: usize = 1024;
/// Total budget to send the close capsule and let the peer end its side of CONNECT.
const CLOSE_DRAIN: std::time::Duration = std::time::Duration::from_millis(250);

/// Which browser sessions the server accepts.
#[derive(Clone, Debug)]
pub struct WebTransportServerConfig {
    /// Request path of the session, e.g. `/patina`.
    pub path: String,
    /// Page origins allowed to open a session, e.g. `https://game.example`. `*` allows any origin;
    /// use it only for local development.
    pub allowed_origins: Vec<String>,
}

impl WebTransportServerConfig {
    fn allows_origin(&self, origin: Option<&str>) -> bool {
        self.allowed_origins
            .iter()
            .any(|allowed| allowed == "*" || Some(allowed.as_str()) == origin)
    }
}

/// An accepted session. Dropping `connect_send` or `control` ends it; [`watch_session`] keeps
/// them for the session's life.
pub(crate) struct AcceptedSession {
    pub session_id: u64,
    pub origin: Option<String>,
    pub path: String,
    connect_send: quinn::SendStream,
    connect_recv: quinn::RecvStream,
    control: quinn::SendStream,
}

fn varint(value: u64) -> Result<VarInt, NetError> {
    VarInt::from_u64(value).map_err(|_| NetError::Malformed {
        reason: format!("{value} does not fit a QUIC varint"),
    })
}

/// Send SETTINGS, read the extended CONNECT, check path and origin, and answer it.
pub(crate) async fn accept_session(
    conn: &quinn::Connection,
    config: &WebTransportServerConfig,
) -> Result<AcceptedSession, NetError> {
    let mut control = conn.open_uni().await.map_err(|e| NetError::Rejected {
        code: "webtransport_control_stream",
        detail: e.to_string(),
    })?;
    let mut settings = Settings::default();
    settings.enable_webtransport(1);
    let mut buf = BytesMut::new();
    settings.encode(&mut buf);
    control
        .write_all(&buf)
        .await
        .map_err(|e| NetError::Rejected {
            code: "webtransport_settings",
            detail: e.to_string(),
        })?;

    let (mut send, mut recv) = conn.accept_bi().await.map_err(|e| NetError::Rejected {
        code: "webtransport_no_connect",
        detail: e.to_string(),
    })?;
    let request = ConnectRequest::read(&mut recv)
        .await
        .map_err(|e| NetError::Malformed {
            reason: format!("invalid WebTransport CONNECT: {e}"),
        })?;
    // A request with two `Origin` headers is refused: which one counts is ambiguous.
    let mut origins = request.headers.get_all("origin").iter();
    let origin = origins
        .next()
        .and_then(|v| v.to_str().ok())
        .map(str::to_owned);
    let duplicated_origin = origins.next().is_some();
    let path = request.url.path().to_owned();
    let refusal = if path != config.path {
        Some((StatusCode::NOT_FOUND, "webtransport_unknown_path"))
    } else if duplicated_origin || !config.allows_origin(origin.as_deref()) {
        Some((StatusCode::FORBIDDEN, "webtransport_origin_refused"))
    } else {
        None
    };
    let mut response = BytesMut::new();
    ConnectResponse::new(refusal.map_or(StatusCode::OK, |(status, _)| status))
        .encode(&mut response)
        .map_err(|e| NetError::Malformed {
            reason: format!("failed to encode CONNECT response: {e}"),
        })?;
    send.write_all(&response)
        .await
        .map_err(|e| NetError::Rejected {
            code: "webtransport_connect_response",
            detail: e.to_string(),
        })?;
    if let Some((_, code)) = refusal {
        // Let the refusal reach the browser before the caller closes the connection.
        let _ = send.finish();
        let _ = tokio::time::timeout(std::time::Duration::from_millis(500), send.stopped()).await;
        return Err(NetError::Rejected {
            code,
            detail: format!("path {path:?}, origin {origin:?}"),
        });
    }
    Ok(AcceptedSession {
        session_id: u64::from(recv.id()),
        origin,
        path,
        connect_send: send,
        connect_recv: recv,
        control,
    })
}

enum SessionEnd {
    Remote(String),
    Local(String),
}

/// Keep an accepted session open until either side ends it, then close the connection.
///
/// Sending a reason on the returned channel closes the session from the server: the browser
/// receives `CLOSE_WEBTRANSPORT_SESSION` with that reason before the connection closes. The
/// returned receiver holds why the session ended (the browser's close reason included) once it
/// has, before the connection is closed.
pub(crate) fn watch_session(
    conn: quinn::Connection,
    session: AcceptedSession,
) -> (
    tokio::sync::mpsc::Sender<String>,
    tokio::sync::watch::Receiver<Option<String>>,
) {
    let AcceptedSession {
        mut connect_send,
        connect_recv,
        control,
        ..
    } = session;
    let (local_tx, mut local_rx) = tokio::sync::mpsc::channel::<String>(1);
    let (end_tx, mut end_rx) = tokio::sync::mpsc::channel::<SessionEnd>(2);
    let (ended_tx, ended_rx) = tokio::sync::watch::channel(None::<String>);
    let remote_tx = end_tx.clone();
    let reader = tokio::spawn(async move {
        let reason = session_closed(connect_recv).await;
        let _ = remote_tx.send(SessionEnd::Remote(reason)).await;
    });
    let forward = tokio::spawn(async move {
        if let Some(reason) = local_rx.recv().await {
            let _ = end_tx.send(SessionEnd::Local(reason)).await;
        }
    });
    tokio::spawn(async move {
        let end = end_rx.recv().await;
        forward.abort();
        // The reader keeps the CONNECT stream's receive side open while the close drains;
        // dropping it earlier would send STOP_SENDING, which browsers treat as a lost session.
        let reason = match end {
            Some(SessionEnd::Local(reason)) => {
                let frame = close_capsule_frame(0, &reason);
                let _ = tokio::time::timeout(CLOSE_DRAIN, async {
                    if let Ok(frame) = frame
                        && connect_send.write_all(&frame).await.is_ok()
                        && connect_send.finish().is_ok()
                        && matches!(connect_send.stopped().await, Ok(None))
                    {
                        // A QUIC ACK only confirms delivery to the peer's transport.
                        // Closing the connection now can overtake the browser's
                        // processing of the capsule. Keep CONNECT alive until the
                        // reader sees the peer end it, within the same drain budget.
                        let _ = end_rx.recv().await;
                    }
                })
                .await;
                reason
            }
            Some(SessionEnd::Remote(reason)) => reason,
            None => "WebTransport session ended".into(),
        };
        ended_tx.send_replace(Some(reason.clone()));
        conn.close(H3_NO_ERROR.into(), reason.as_bytes());
        reader.abort();
        drop(control);
    });
    (local_tx, ended_rx)
}

/// A `CLOSE_WEBTRANSPORT_SESSION` capsule inside an HTTP/3 DATA frame, with the reason cut to the
/// protocol's 1024 bytes on a character boundary.
fn close_capsule_frame(code: u32, reason: &str) -> Result<BytesMut, NetError> {
    let mut end = reason.len().min(MAX_CLOSE_REASON_BYTES);
    while !reason.is_char_boundary(end) {
        end -= 1;
    }
    let mut capsule = BytesMut::new();
    web_transport_proto::Capsule::CloseWebTransportSession {
        code,
        reason: reason[..end].to_owned(),
    }
    .encode(&mut capsule);
    let mut frame = BytesMut::with_capacity(capsule.len() + 9);
    varint(H3_FRAME_DATA)?.encode(&mut frame);
    varint(
        u64::try_from(capsule.len()).map_err(|_| NetError::Malformed {
            reason: "close capsule length does not fit u64".into(),
        })?,
    )?
    .encode(&mut frame);
    frame.extend_from_slice(&capsule);
    Ok(frame)
}

/// Bytes a browser may send on the CONNECT stream over a whole session. It sends one close
/// capsule (at most about 1 KiB) and perhaps a few grease capsules; anything near this is abuse.
const MAX_CONNECT_STREAM_BYTES: u64 = 64 * 1024;

/// An `AsyncRead` that fails once its budget of bytes has been read, and records that it did.
struct ByteBudget<R> {
    inner: R,
    remaining: u64,
    exhausted: std::sync::Arc<std::sync::atomic::AtomicBool>,
}

impl<R: tokio::io::AsyncRead + Unpin> tokio::io::AsyncRead for ByteBudget<R> {
    fn poll_read(
        mut self: std::pin::Pin<&mut Self>,
        cx: &mut std::task::Context<'_>,
        buf: &mut tokio::io::ReadBuf<'_>,
    ) -> std::task::Poll<std::io::Result<()>> {
        if self.remaining == 0 {
            self.exhausted
                .store(true, std::sync::atomic::Ordering::Relaxed);
            return std::task::Poll::Ready(Err(std::io::Error::other(format!(
                "CONNECT stream exceeded its {MAX_CONNECT_STREAM_BYTES}-byte budget"
            ))));
        }
        let before = buf.filled().len();
        let poll = std::pin::Pin::new(&mut self.inner).poll_read(cx, buf);
        let read = u64::try_from(buf.filled().len() - before).unwrap_or(u64::MAX);
        self.remaining = self.remaining.saturating_sub(read);
        poll
    }
}

/// Wait until the browser closes the session (close capsule or end of the CONNECT stream), or
/// sends more than `MAX_CONNECT_STREAM_BYTES` on the CONNECT stream.
async fn session_closed<R: tokio::io::AsyncRead + Unpin>(recv: R) -> String {
    let exhausted = std::sync::Arc::new(std::sync::atomic::AtomicBool::new(false));
    let mut capsules = web_transport_proto::Http3CapsuleReader::new(ByteBudget {
        inner: recv,
        remaining: MAX_CONNECT_STREAM_BYTES,
        exhausted: std::sync::Arc::clone(&exhausted),
    });
    loop {
        match capsules.read().await {
            Ok(Some(web_transport_proto::Capsule::CloseWebTransportSession { code, reason })) => {
                return format!("WebTransport session closed ({code}: {reason})");
            }
            Ok(Some(_)) => {}
            Ok(None) => return "WebTransport CONNECT stream ended".into(),
            // The capsule reader reports a failed read as a short buffer; say which it was.
            Err(_) if exhausted.load(std::sync::atomic::Ordering::Relaxed) => {
                return format!(
                    "WebTransport CONNECT stream exceeded its {MAX_CONNECT_STREAM_BYTES}-byte budget"
                );
            }
            Err(e) => return format!("WebTransport capsule error: {e}"),
        }
    }
}

/// Strip the quarter-session-id prefix of an HTTP datagram belonging to `session_id`.
pub(crate) fn datagram_payload(datagram: &Bytes, session_id: u64) -> Option<Bytes> {
    let mut rest = &datagram[..];
    let quarter = VarInt::decode(&mut rest).ok()?.into_inner();
    if quarter.checked_mul(4)? != session_id {
        return None;
    }
    let offset = datagram.len() - rest.len();
    Some(datagram.slice(offset..))
}

/// Prefix `payload` (lane byte first) with the session's quarter id.
pub(crate) fn datagram_frame(session_id: u64, payload: &[u8]) -> Result<Bytes, NetError> {
    let mut frame = BytesMut::with_capacity(payload.len() + 8);
    varint(session_id / 4)?.encode(&mut frame);
    frame.put_slice(payload);
    Ok(frame.freeze())
}

/// Header of a server-opened WebTransport unidirectional stream for `session_id`.
pub(crate) fn uni_stream_header(session_id: u64) -> Result<BytesMut, NetError> {
    let mut header = BytesMut::with_capacity(16);
    varint(STREAM_WEBTRANSPORT_UNI)?.encode(&mut header);
    varint(session_id)?.encode(&mut header);
    Ok(header)
}

/// What an incoming unidirectional stream on an HTTP/3 connection carries.
pub(crate) enum IncomingUni {
    /// A WebTransport stream of this session, positioned at the Patina message.
    Message(quinn::RecvStream),
    /// HTTP/3 control or QPACK stream; read and discarded. The index (`0..H3_CONTROL_STREAMS`)
    /// says which: a peer may open each at most once (RFC 9114 section 6.2.1).
    Drain(quinn::RecvStream, usize),
    /// Anything else was refused.
    Refused,
}

/// Read a stream's type (and session id) and classify it.
pub(crate) async fn classify_uni(mut recv: quinn::RecvStream, session_id: u64) -> IncomingUni {
    let Ok(kind) = VarInt::read(&mut recv).await else {
        return IncomingUni::Refused;
    };
    match kind.into_inner() {
        STREAM_WEBTRANSPORT_UNI => match VarInt::read(&mut recv).await {
            Ok(id) if id.into_inner() == session_id => IncomingUni::Message(recv),
            _ => {
                let _ = recv.stop(quinn::VarInt::from_u32(H3_STREAM_CREATION_ERROR));
                IncomingUni::Refused
            }
        },
        STREAM_CONTROL => IncomingUni::Drain(recv, 0),
        STREAM_QPACK_ENCODER => IncomingUni::Drain(recv, 1),
        STREAM_QPACK_DECODER => IncomingUni::Drain(recv, 2),
        _ => {
            let _ = recv.stop(quinn::VarInt::from_u32(H3_STREAM_CREATION_ERROR));
            IncomingUni::Refused
        }
    }
}

/// Close a connection that opened a second HTTP/3 control or QPACK stream.
pub(crate) fn close_for_duplicate_stream(conn: &quinn::Connection) {
    conn.close(
        quinn::VarInt::from_u32(H3_STREAM_CREATION_ERROR),
        b"duplicate HTTP/3 control or QPACK stream",
    );
}

/// Discard a long-lived HTTP/3 stream's bytes without buffering them, closing `conn` once the
/// stream has carried more than [`MAX_H3_CONTROL_STREAM_BYTES`].
pub(crate) async fn drain(mut recv: quinn::RecvStream, conn: &quinn::Connection) {
    let mut sink = [0u8; 512];
    let mut total = 0u64;
    while let Ok(Some(read)) = recv.read(&mut sink).await {
        total = total.saturating_add(u64::try_from(read).unwrap_or(u64::MAX));
        if total > MAX_H3_CONTROL_STREAM_BYTES {
            conn.close(
                quinn::VarInt::from_u32(H3_EXCESSIVE_LOAD),
                b"HTTP/3 control or QPACK stream sent too much",
            );
            return;
        }
    }
}

/// A browser's side of a session, for the loopback check and tests: HTTP/3 SETTINGS, then an
/// extended CONNECT with an `Origin`.
pub(crate) struct ClientSession {
    #[allow(
        dead_code,
        reason = "held to keep the client session open; read only by tests"
    )]
    pub endpoint: quinn::Endpoint,
    pub conn: quinn::Connection,
    #[allow(
        dead_code,
        reason = "held to keep the client session open; read only by tests"
    )]
    pub control: quinn::SendStream,
    #[allow(
        dead_code,
        reason = "held to keep the client session open; read only by tests"
    )]
    pub connect_send: quinn::SendStream,
    pub connect_recv: quinn::RecvStream,
    pub status: u16,
}

fn client_error(code: &'static str) -> impl Fn(String) -> NetError {
    move |detail| NetError::Rejected { code, detail }
}

pub(crate) async fn open_client_session(
    addr: SocketAddr,
    pin: CertSha256Pin,
    path: &str,
    origin: &str,
) -> Result<ClientSession, NetError> {
    open_client_session_with_origins(addr, pin, path, &[origin]).await
}

/// Like [`open_client_session`], sending one `Origin` header per entry of `origins`.
pub(crate) async fn open_client_session_with_origins(
    addr: SocketAddr,
    pin: CertSha256Pin,
    path: &str,
    origins: &[&str],
) -> Result<ClientSession, NetError> {
    let mut endpoint =
        quinn::Endpoint::client(SocketAddr::from((std::net::Ipv4Addr::LOCALHOST, 0)))
            .map_err(|e| client_error("webtransport_client_bind")(e.to_string()))?;
    endpoint
        .set_default_client_config(crate::quic_adapter::pinned_client_config_for(pin, ALPN_H3)?);
    let conn = endpoint
        .connect(addr, "localhost")
        .map_err(|e| client_error("webtransport_client_connect")(e.to_string()))?
        .await
        .map_err(|e| client_error("webtransport_client_handshake")(e.to_string()))?;
    let mut control = conn
        .open_uni()
        .await
        .map_err(|e| client_error("webtransport_client_control")(e.to_string()))?;
    let mut settings = Settings::default();
    settings.enable_webtransport(1);
    let mut buf = BytesMut::new();
    settings.encode(&mut buf);
    control
        .write_all(&buf)
        .await
        .map_err(|e| client_error("webtransport_client_control")(e.to_string()))?;
    let (mut connect_send, mut connect_recv) = conn
        .open_bi()
        .await
        .map_err(|e| client_error("webtransport_client_connect_stream")(e.to_string()))?;
    let url = url::Url::parse(&format!("https://localhost:{}{path}", addr.port()))
        .map_err(|e| client_error("webtransport_client_url")(e.to_string()))?;
    let mut request = ConnectRequest::new(url);
    for origin in origins {
        let origin = web_transport_proto::http::HeaderValue::from_str(origin)
            .map_err(|e| client_error("webtransport_client_origin")(e.to_string()))?;
        request
            .headers
            .append(web_transport_proto::http::header::ORIGIN, origin);
    }
    let mut buf = BytesMut::new();
    request
        .encode(&mut buf)
        .map_err(|e| client_error("webtransport_client_request")(e.to_string()))?;
    connect_send
        .write_all(&buf)
        .await
        .map_err(|e| client_error("webtransport_client_request")(e.to_string()))?;
    let response = ConnectResponse::read(&mut connect_recv)
        .await
        .map_err(|e| client_error("webtransport_client_response")(e.to_string()))?;
    Ok(ClientSession {
        endpoint,
        conn,
        control,
        connect_send,
        connect_recv,
        status: response.status.as_u16(),
    })
}

/// Result of [`run_webtransport_loopback_check`].
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct WebTransportCheckReport {
    pub alpn: String,
    /// Validity of the generated development certificate; browsers accept at most 14 days.
    pub dev_cert_validity_secs: u64,
    /// QUIC handshake plus the extended CONNECT.
    pub session_open_ms: u64,
    pub connect_status: u16,
    pub datagram_round_trip: bool,
    pub reliable_round_trip: bool,
    /// The reason the client read from the server's session close.
    pub server_close_reason: Option<String>,
    pub unknown_path_status: u16,
    pub refused_origin_status: u16,
    /// The WebSocket fallback's upgrade status for a page from another origin (`403`), and for
    /// the allowed origin (`101`): the fallback guards origins as WebTransport does.
    #[serde(default)]
    pub ws_refused_origin_status: u16,
    #[serde(default)]
    pub ws_allowed_origin_status: u16,
    /// A native `patina-1` client connected to the same UDP port.
    pub native_client_on_same_port: bool,
    pub passed: bool,
}

const CHECK_PATH: &str = "/patina";
const CHECK_ORIGIN: &str = "https://check.patina.invalid";
const CHECK_CLOSE_REASON: &str = "webtransport check complete";
const CHECK_TIMEOUT: Duration = Duration::from_secs(5);

fn wait_for<T>(
    server: &mut QuicServerAdapter,
    mut found: impl FnMut(&TransportEvent) -> Option<T>,
    what: &'static str,
) -> Result<T, NetError> {
    let deadline = web_time::Instant::now() + CHECK_TIMEOUT;
    let mut events = Vec::new();
    while web_time::Instant::now() < deadline {
        server.poll(0, &mut events);
        if let Some(hit) = events.iter().find_map(&mut found) {
            return Ok(hit);
        }
        events.clear();
        std::thread::sleep(Duration::from_millis(2));
    }
    Err(NetError::Rejected {
        code: "webtransport_check_timeout",
        detail: format!("timed out waiting for {what}"),
    })
}

/// Bind a WebTransport server on loopback with a fresh development certificate and exercise it as
/// a browser would: open a session, round-trip a datagram and a reliable message, receive the
/// server's close reason, and confirm that an unknown path and an unlisted origin are refused and
/// that a native client shares the port.
pub fn run_webtransport_loopback_check() -> Result<WebTransportCheckReport, NetError> {
    let cert = crate::dev_cert::generate_browser_dev_certificate(3600)?;
    let pin = cert.pin;
    let dev_cert_validity_secs = cert.not_after_unix.saturating_sub(cert.not_before_unix);
    let mut server = QuicServerAdapter::bind_with_webtransport(
        QuicServerConfig {
            bind_addr: "127.0.0.1:0".into(),
            cert_der: cert.cert_der,
            key_der: cert.key_pkcs8_der,
            max_peers: 4,
            max_datagram_bytes: MAX_DATAGRAM_BYTES,
        },
        Some(WebTransportServerConfig {
            path: CHECK_PATH.into(),
            allowed_origins: vec![CHECK_ORIGIN.into()],
        }),
    )?;
    let addr = server.local_addr();
    let rt = tokio::runtime::Builder::new_current_thread()
        .enable_all()
        .build()
        .map_err(|e| client_error("webtransport_check_runtime")(e.to_string()))?;
    let settle = |rt: &tokio::runtime::Runtime| {
        rt.block_on(async { tokio::time::sleep(Duration::from_millis(100)).await });
    };

    let started = web_time::Instant::now();
    let mut session = rt.block_on(async {
        tokio::time::timeout(
            CHECK_TIMEOUT,
            open_client_session(addr, pin, CHECK_PATH, CHECK_ORIGIN),
        )
        .await
        .map_err(|_| client_error("webtransport_check_timeout")("session open".into()))?
    })?;
    let session_open_ms = u64::try_from(started.elapsed().as_millis()).unwrap_or(u64::MAX);
    let connect_status = session.status;
    let peer = wait_for(
        &mut server,
        |e| match e {
            TransportEvent::Connected { peer, .. } => Some(*peer),
            _ => None,
        },
        "the session to become a peer",
    )?;

    // Browser to server: one datagram and one reliable message.
    rt.block_on(async {
        let datagram = datagram_frame(0, &[Lane::InputUnreliable.to_wire(), b'u', b'p'])?;
        session
            .conn
            .send_datagram(datagram)
            .map_err(|e| client_error("webtransport_check_datagram")(e.to_string()))?;
        let mut stream = session
            .conn
            .open_uni()
            .await
            .map_err(|e| client_error("webtransport_check_stream")(e.to_string()))?;
        let mut message = uni_stream_header(0)?;
        message.extend_from_slice(&[Lane::ControlReliable.to_wire(), 2, 0, 0, 0, b'u', b'p']);
        stream
            .write_all(&message)
            .await
            .map_err(|e| client_error("webtransport_check_stream")(e.to_string()))?;
        let _ = stream.finish();
        tokio::time::sleep(Duration::from_millis(20)).await;
        Ok::<(), NetError>(())
    })?;
    let mut inbound_lanes = Vec::new();
    let _ = wait_for(
        &mut server,
        |e| {
            if let TransportEvent::Message { lane, payload, .. } = e
                && payload == b"up"
                && !inbound_lanes.contains(lane)
            {
                inbound_lanes.push(*lane);
            }
            (inbound_lanes.len() == 2).then_some(())
        },
        "both messages from the client",
    );

    // Server to browser.
    server.send(peer, Lane::StateUnreliable, b"down")?;
    server.send(peer, Lane::GameplayReliable, b"down")?;
    let (datagram_down, reliable_down) = rt.block_on(async {
        let datagram = tokio::time::timeout(CHECK_TIMEOUT, session.conn.read_datagram())
            .await
            .ok()
            .and_then(Result::ok)
            .and_then(|d| datagram_payload(&d, 0))
            .is_some_and(|p| p[..] == [Lane::StateUnreliable.to_wire(), b'd', b'o', b'w', b'n']);
        let reliable = tokio::time::timeout(CHECK_TIMEOUT, async {
            while let Ok(stream) = session.conn.accept_uni().await {
                let mut bytes = [0u8; 9];
                if let IncomingUni::Message(mut recv) = classify_uni(stream, 0).await
                    && recv.read_exact(&mut bytes).await.is_ok()
                {
                    return bytes[..]
                        == [
                            Lane::GameplayReliable.to_wire(),
                            4,
                            0,
                            0,
                            0,
                            b'd',
                            b'o',
                            b'w',
                            b'n',
                        ];
                }
            }
            false
        })
        .await
        .unwrap_or(false);
        (datagram, reliable)
    });

    // The server's close reaches the browser with its reason.
    server.disconnect(peer, CHECK_CLOSE_REASON);
    let server_close_reason = rt.block_on(async {
        let mut capsules = web_transport_proto::Http3CapsuleReader::new(&mut session.connect_recv);
        match tokio::time::timeout(CHECK_TIMEOUT, capsules.read()).await {
            Ok(Ok(Some(web_transport_proto::Capsule::CloseWebTransportSession {
                reason, ..
            }))) => Some(reason),
            _ => None,
        }
    });
    drop(session);

    // Refusals answer with HTTP status codes and never become peers.
    let refusal = |path: &str, origin: &str| -> Result<u16, NetError> {
        let refused = rt.block_on(open_client_session(addr, pin, path, origin))?;
        settle(&rt);
        Ok(refused.status)
    };
    let unknown_path_status = refusal("/elsewhere", CHECK_ORIGIN)?;
    let refused_origin_status = refusal(CHECK_PATH, "https://not-allowed.patina.invalid")?;

    // The WebSocket fallback, configured with the same origins, refuses the same page.
    let mut ws = crate::ws_adapter::WsServerAdapter::bind(crate::ws_adapter::WsServerConfig {
        allowed_origins: vec![CHECK_ORIGIN.into()],
        ..crate::ws_adapter::WsServerConfig::default()
    })?;
    let (ws_refused_origin_status, _) =
        crate::ws_adapter::probe_upgrade(&mut ws, Some("https://not-allowed.patina.invalid"))?;
    let (ws_allowed_origin_status, _) =
        crate::ws_adapter::probe_upgrade(&mut ws, Some(CHECK_ORIGIN))?;
    drop(ws);

    let native_client = QuicClientAdapter::connect(QuicClientConfig {
        server_addr: addr.to_string(),
        server_name: "localhost".into(),
        pinned_cert_sha256: pin,
        max_datagram_bytes: MAX_DATAGRAM_BYTES,
    })?;
    let native_client_on_same_port = wait_for(
        &mut server,
        |e| match e {
            TransportEvent::Connected { remote_label, .. }
                if !remote_label.contains("webtransport") =>
            {
                Some(())
            }
            _ => None,
        },
        "the native client",
    )
    .is_ok();
    drop(native_client);

    let datagram_round_trip = datagram_down && inbound_lanes.contains(&Lane::InputUnreliable);
    let reliable_round_trip = reliable_down && inbound_lanes.contains(&Lane::ControlReliable);
    let passed = connect_status == 200
        && datagram_round_trip
        && reliable_round_trip
        && server_close_reason.as_deref() == Some(CHECK_CLOSE_REASON)
        && unknown_path_status == 404
        && refused_origin_status == 403
        && ws_refused_origin_status == 403
        && ws_allowed_origin_status == 101
        && native_client_on_same_port
        && dev_cert_validity_secs <= crate::dev_cert::MAX_BROWSER_PIN_VALIDITY_SECS;
    Ok(WebTransportCheckReport {
        alpn: String::from_utf8_lossy(ALPN_H3).into_owned(),
        dev_cert_validity_secs,
        session_open_ms,
        connect_status,
        datagram_round_trip,
        reliable_round_trip,
        server_close_reason,
        unknown_path_status,
        refused_origin_status,
        ws_refused_origin_status,
        ws_allowed_origin_status,
        native_client_on_same_port,
        passed,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn server_close_keeps_connect_alive_while_the_peer_processes_the_capsule() {
        let cert = crate::dev_cert::generate_browser_dev_certificate(3600).unwrap();
        let mut server = QuicServerAdapter::bind_with_webtransport(
            QuicServerConfig {
                bind_addr: "127.0.0.1:0".into(),
                cert_der: cert.cert_der,
                key_der: cert.key_pkcs8_der,
                max_peers: 1,
                max_datagram_bytes: MAX_DATAGRAM_BYTES,
            },
            Some(WebTransportServerConfig {
                path: CHECK_PATH.into(),
                allowed_origins: vec![CHECK_ORIGIN.into()],
            }),
        )
        .unwrap();
        let rt = tokio::runtime::Builder::new_current_thread()
            .enable_all()
            .build()
            .unwrap();
        for peer_fin in [true, false] {
            let mut session = rt
                .block_on(open_client_session(
                    server.local_addr(),
                    cert.pin,
                    CHECK_PATH,
                    CHECK_ORIGIN,
                ))
                .unwrap();
            assert_eq!(session.status, 200);
            let peer = wait_for(
                &mut server,
                |event| match event {
                    TransportEvent::Connected { peer, .. } => Some(*peer),
                    _ => None,
                },
                "WebTransport peer",
            )
            .unwrap();
            server.disconnect(peer, CHECK_CLOSE_REASON);
            rt.block_on(async {
                // Drive QUIC (including ACKs) before the application consumes CONNECT.
                let early = tokio::time::timeout(CLOSE_DRAIN / 3, session.conn.closed()).await;
                assert!(
                    early.is_err(),
                    "QUIC closed ahead of the session: {early:?}"
                );
                let capsule =
                    tokio::time::timeout(CHECK_TIMEOUT, session.connect_recv.read_to_end(2048))
                        .await
                        .unwrap()
                        .unwrap();
                assert_eq!(capsule, close_capsule_frame(0, CHECK_CLOSE_REASON).unwrap());
                // A peer that never finishes CONNECT must still be released.
                if peer_fin {
                    session.connect_send.finish().unwrap();
                }
                let end = tokio::time::timeout(CHECK_TIMEOUT, session.conn.closed())
                    .await
                    .unwrap();
                assert!(
                    matches!(end, quinn::ConnectionError::ApplicationClosed(_)),
                    "{end:?}"
                );
            });
        }
    }

    #[test]
    fn datagram_prefix_round_trips_and_rejects_other_sessions() {
        let frame = datagram_frame(8, &[2, 7, 7]).unwrap();
        assert_eq!(&frame[..], &[2, 2, 7, 7]);
        assert_eq!(&datagram_payload(&frame, 8).unwrap()[..], &[2, 7, 7]);
        assert!(datagram_payload(&frame, 0).is_none());
        assert!(datagram_payload(&Bytes::new(), 0).is_none());
        // A two-byte varint quarter id (session 256 -> quarter 64).
        let wide = datagram_frame(256, &[3]).unwrap();
        assert_eq!(&wide[..], &[0x40, 64, 3]);
        assert_eq!(&datagram_payload(&wide, 256).unwrap()[..], &[3]);
    }

    #[test]
    fn origins_are_matched_exactly_unless_any_is_allowed() {
        let config = WebTransportServerConfig {
            path: "/patina".into(),
            allowed_origins: vec!["https://game.example".into()],
        };
        assert!(config.allows_origin(Some("https://game.example")));
        assert!(!config.allows_origin(Some("https://evil.example")));
        assert!(!config.allows_origin(None));
        let any = WebTransportServerConfig {
            allowed_origins: vec!["*".into()],
            ..config
        };
        assert!(any.allows_origin(None));
    }

    /// Endless empty DATA frames would keep the session watcher reading forever; the byte
    /// budget ends the session instead.
    #[test]
    fn connect_stream_byte_budget_ends_endless_capsule_traffic() {
        let rt = tokio::runtime::Builder::new_current_thread()
            .enable_all()
            .build()
            .unwrap();
        // 0x00 0x00 repeated is an endless run of empty HTTP/3 DATA frames.
        let reason = rt.block_on(async {
            tokio::time::timeout(Duration::from_secs(5), session_closed(tokio::io::repeat(0))).await
        });
        let reason = reason.expect("the watcher must stop at its byte budget");
        assert!(reason.contains("budget"), "{reason}");

        // A capsule declaring 1 MiB is refused at its header.
        let mut frame = vec![0x00, 0x08, 0x68, 0x43, 0x80, 0x10, 0x00, 0x00];
        frame.extend_from_slice(&[0, 0]);
        let reason = rt.block_on(session_closed(&frame[..]));
        assert!(reason.contains("capsule error"), "{reason}");

        // A browser's close capsule still closes with its reason.
        let close = close_capsule_frame(0, "bye").unwrap();
        let reason = rt.block_on(session_closed(&close[..]));
        assert_eq!(reason, "WebTransport session closed (0: bye)");
    }

    #[test]
    fn close_capsule_is_framed_as_http3_data_and_caps_the_reason() {
        let frame = close_capsule_frame(7, "bye").unwrap();
        // DATA frame of 10 bytes: capsule type 0x2843 (2-byte varint 0x6843), length 7, code, reason.
        assert_eq!(
            &frame[..],
            &[0x00, 10, 0x68, 0x43, 7, 0, 0, 0, 7, b'b', b'y', b'e']
        );
        let long = "\u{e9}".repeat(600); // 1200 bytes of two-byte characters
        let frame = close_capsule_frame(0, &long).unwrap();
        let mut rest = &frame[..];
        assert_eq!(
            VarInt::decode(&mut rest).unwrap().into_inner(),
            H3_FRAME_DATA
        );
        let len = VarInt::decode(&mut rest).unwrap().into_inner();
        assert_eq!(usize::try_from(len).unwrap(), rest.len());
        let capsule = web_transport_proto::Capsule::decode(&mut rest).unwrap();
        let web_transport_proto::Capsule::CloseWebTransportSession { reason, .. } = capsule else {
            panic!("expected a close capsule");
        };
        assert_eq!(reason.len(), 1024);
    }

    #[test]
    fn loopback_check_passes_every_step() {
        let report = run_webtransport_loopback_check().unwrap();
        assert!(report.passed, "{report:?}");
        assert_eq!(report.alpn, "h3");
        assert_eq!(report.ws_refused_origin_status, 403);
        assert_eq!(report.ws_allowed_origin_status, 101);
        assert_eq!(report.dev_cert_validity_secs, 3600);
    }

    #[test]
    fn uni_stream_header_carries_type_and_session() {
        assert_eq!(&uni_stream_header(0).unwrap()[..], &[0x40, 0x54, 0]);
    }
}
