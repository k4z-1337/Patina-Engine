#![forbid(unsafe_code)]
//! The browser half of the network checks. Exposes Patina's real [`WebTransportAdapter`] and
//! [`WsFallbackAdapter`] to page JavaScript for `tools/net_verify/browser_transports.mjs`, and a
//! full session client (`SessionProbe`: WebTransport with the WebSocket fallback, then the
//! session handshake) for `tools/net_verify/browser_session.mjs`. `ListenProbe` runs the remote
//! player's ECS world over WebTransport alone for the listen server check.
//!
//! Built as a `cdylib` for `wasm32-unknown-unknown` and passed through `wasm-bindgen --target web`.
//! On other targets it is empty.

#[cfg(all(target_family = "wasm", target_os = "unknown"))]
mod probe {
    use engine_core::{App, AppConfig, Transform};
    use engine_net::{
        CertSha256Pin, FallbackClient, Lane, MoveInput2d, Net, NetReplicationPlugin,
        NetReplicationResource, PeerId, Replicated, SessionClient, SessionEvent, SessionTarget,
        SnapshotDelta, TransportAdapter, TransportEvent, TransportSecurity, WebTransportAdapter,
        WebTransportConfig, WsConfig, WsFallbackAdapter,
    };
    use js_sys::{Array, Object, Reflect, Uint8Array};
    use wasm_bindgen::prelude::*;

    fn set(target: &Object, key: &str, value: &JsValue) {
        let _ = Reflect::set(target, &JsValue::from_str(key), value);
    }

    fn to_js(error: impl std::fmt::Display) -> JsValue {
        JsValue::from_str(&error.to_string())
    }

    fn send(adapter: &mut dyn TransportAdapter, lane: u8, payload: &[u8]) -> Result<(), JsValue> {
        let lane = Lane::from_wire(lane).ok_or_else(|| to_js("unknown lane"))?;
        adapter.send(PeerId(1), lane, payload).map_err(to_js)
    }

    /// Drain transport events as `{kind, lane?, payload?, detail?}` objects.
    fn poll(adapter: &mut dyn TransportAdapter) -> Array {
        let mut events = Vec::new();
        adapter.poll(0, &mut events);
        let out = Array::new();
        for event in events {
            let entry = Object::new();
            match event {
                TransportEvent::Connected { remote_label, .. } => {
                    set(&entry, "kind", &"connected".into());
                    set(&entry, "detail", &remote_label.into());
                }
                TransportEvent::Disconnected { reason, .. } => {
                    set(&entry, "kind", &"disconnected".into());
                    set(&entry, "detail", &reason.into());
                }
                TransportEvent::Message { lane, payload, .. } => {
                    set(&entry, "kind", &"message".into());
                    set(&entry, "lane", &JsValue::from(lane.to_wire()));
                    set(
                        &entry,
                        "payload",
                        &Uint8Array::from(payload.as_slice()).into(),
                    );
                }
            }
            out.push(&entry);
        }
        out
    }

    fn stats(adapter: &dyn TransportAdapter) -> String {
        serde_json::to_string(&adapter.stats()).unwrap_or_else(|e| format!("{{\"error\":\"{e}\"}}"))
    }

    /// Browser sessions and sockets still holding JavaScript objects; 0 once all are closed.
    #[wasm_bindgen]
    pub fn open_handles() -> u32 {
        let open = engine_net::webtransport_adapter::open_browser_sessions()
            .saturating_add(engine_net::open_browser_websockets());
        u32::try_from(open).unwrap_or(u32::MAX)
    }

    /// A WebTransport session, driven by page JavaScript.
    #[wasm_bindgen]
    pub struct WtProbe {
        adapter: WebTransportAdapter,
    }

    #[wasm_bindgen]
    impl WtProbe {
        /// Open a session to `url`, trusting the certificate with SHA-256 `pin_hex`.
        #[wasm_bindgen(constructor)]
        pub fn new(url: String, pin_hex: String) -> Result<WtProbe, JsValue> {
            let pin = CertSha256Pin::from_hex(&pin_hex).map_err(to_js)?;
            let adapter = WebTransportAdapter::connect(WebTransportConfig {
                url,
                cert_pins: vec![pin],
                ..WebTransportConfig::default()
            })
            .map_err(to_js)?;
            Ok(WtProbe { adapter })
        }

        /// Like `new`, with `stream_read_timeout_ms` for incoming reliable messages.
        pub fn new_with_stream_timeout(
            url: String,
            pin_hex: String,
            stream_read_timeout_ms: u32,
        ) -> Result<WtProbe, JsValue> {
            let pin = CertSha256Pin::from_hex(&pin_hex).map_err(to_js)?;
            let adapter = WebTransportAdapter::connect(WebTransportConfig {
                url,
                cert_pins: vec![pin],
                stream_read_timeout_ms: u64::from(stream_read_timeout_ms),
                ..WebTransportConfig::default()
            })
            .map_err(to_js)?;
            Ok(WtProbe { adapter })
        }

        /// Send `payload` on lane `lane` (0..=3) to the server.
        pub fn send(&mut self, lane: u8, payload: &[u8]) -> Result<(), JsValue> {
            send(&mut self.adapter, lane, payload)
        }

        pub fn poll(&mut self) -> Array {
            poll(&mut self.adapter)
        }

        /// Close the session from the page.
        pub fn disconnect(&mut self) {
            self.adapter.disconnect(PeerId(1), "closed by the page");
        }

        /// Transport statistics as JSON.
        pub fn stats(&self) -> String {
            stats(&self.adapter)
        }
    }

    /// A WebSocket fallback connection, driven by page JavaScript.
    #[wasm_bindgen]
    pub struct WsProbe {
        adapter: WsFallbackAdapter,
    }

    #[wasm_bindgen]
    impl WsProbe {
        /// Connect to `url` (`ws://` on loopback, `wss://` elsewhere) without reconnecting.
        #[wasm_bindgen(constructor)]
        pub fn new(url: String) -> WsProbe {
            WsProbe {
                adapter: WsFallbackAdapter::connect(
                    PeerId(1),
                    WsConfig {
                        url,
                        auto_reconnect: false,
                        ..WsConfig::default()
                    },
                ),
            }
        }

        /// Connect to `url`, reconnecting after a close with backoff from `initial_backoff_ms`
        /// up to `max_backoff_ms`.
        pub fn new_with_reconnect(
            url: String,
            initial_backoff_ms: u32,
            max_backoff_ms: u32,
        ) -> WsProbe {
            WsProbe {
                adapter: WsFallbackAdapter::connect(
                    PeerId(1),
                    WsConfig {
                        url,
                        auto_reconnect: true,
                        initial_backoff_ms: u64::from(initial_backoff_ms),
                        max_backoff_ms: u64::from(max_backoff_ms),
                        ..WsConfig::default()
                    },
                ),
            }
        }

        /// The reconnect attempt under way, or 0.
        pub fn reconnecting_attempt(&self) -> u32 {
            self.adapter.reconnecting_attempt().unwrap_or(0)
        }

        pub fn send(&mut self, lane: u8, payload: &[u8]) -> Result<(), JsValue> {
            send(&mut self.adapter, lane, payload)
        }

        pub fn poll(&mut self) -> Array {
            poll(&mut self.adapter)
        }

        pub fn disconnect(&mut self) {
            self.adapter.disconnect(PeerId(1), "closed by the page");
        }

        pub fn stats(&self) -> String {
            stats(&self.adapter)
        }
    }

    /// Milliseconds from page JavaScript (`performance.now()`) as a whole, non-negative count.
    fn clock_ms(now_ms: f64) -> u64 {
        if !now_ms.is_finite() || now_ms <= 0.0 {
            return 0;
        }
        // 2^53 ms is about 285,000 years; past it the clock saturates. Below it the float is an
        // exact integer after `floor`, so the conversion is lossless.
        if now_ms >= 9_007_199_254_740_992.0 {
            return 1 << 53;
        }
        now_ms.floor() as u64
    }

    fn parse_hash(hex: &str) -> Result<u64, JsValue> {
        u64::from_str_radix(hex, 16).map_err(|e| to_js(format!("bad hash {hex:?}: {e}")))
    }

    fn security_name(security: TransportSecurity) -> &'static str {
        match security {
            TransportSecurity::InProcess => "in_process",
            TransportSecurity::EncryptedAuthenticated { .. } => "encrypted_authenticated",
            TransportSecurity::DegradedEncrypted { .. } => "degraded_encrypted",
            TransportSecurity::Unencrypted { .. } => "unencrypted",
        }
    }

    /// A remote ECS player. A failed WebTransport connection must fail this check.
    #[wasm_bindgen]
    pub struct ListenProbe {
        app: App,
    }

    #[wasm_bindgen]
    impl ListenProbe {
        #[wasm_bindgen(constructor)]
        pub fn new(
            wt_url: String,
            pin_hex: String,
            schema_hash_hex: String,
            content_hash_hex: String,
            mode_id: u8,
        ) -> Result<ListenProbe, JsValue> {
            let target = SessionTarget {
                schema_hash: parse_hash(&schema_hash_hex)?,
                content_hash: parse_hash(&content_hash_hex)?,
                mode_id,
            };
            let transport = WebTransportAdapter::connect(WebTransportConfig {
                url: wt_url,
                cert_pins: vec![CertSha256Pin::from_hex(&pin_hex).map_err(to_js)?],
                ..WebTransportConfig::default()
            })
            .map_err(to_js)?;
            let mut app = App::new(AppConfig {
                fixed_hz: 60.0,
                worker_threads: Some(1),
                ..Default::default()
            });
            app.add_plugin(NetReplicationPlugin::remote_client(
                Net::coop(),
                Box::new(transport),
                SessionClient::new(target, b"browser-player".to_vec(), [0x22; 16]),
            ));
            Ok(Self { app })
        }

        /// Advance one fixed tick and report the transforms visible to the game in pixels.
        /// Player IDs, snapshot counts and server ticks travel as decimal strings.
        pub fn tick(&mut self, move_down: bool) -> Result<Object, JsValue> {
            self.app
                .resources
                .get_mut::<NetReplicationResource>()
                .ok_or_else(|| to_js("missing replication resource"))?
                .set_local_input(0, if move_down { 127 } else { 0 }, 0);
            self.app
                .tick_frame_with_dt(std::time::Duration::from_micros(16_667));
            let net = self
                .app
                .resources
                .get::<NetReplicationResource>()
                .ok_or_else(|| to_js("missing replication resource"))?;
            let remote = net
                .remote()
                .ok_or_else(|| to_js("missing remote session"))?;
            let world = Object::new();
            let markers = Object::new();
            for (rep, tf) in self.app.world.query::<(&Replicated, &Transform)>().iter() {
                let xy = Array::new();
                xy.push(&JsValue::from(tf.position.x));
                xy.push(&JsValue::from(tf.position.y));
                set(&world, &rep.id.0.to_string(), &xy.into());
                set(&markers, &rep.id.0.to_string(), &rep.flags.into());
            }
            let out = Object::new();
            set(&out, "connected", &net.is_connected().into());
            set(
                &out,
                "player",
                &net.client.local_player.0.to_string().into(),
            );
            set(
                &out,
                "entity",
                &net.controlled_entity.map_or(JsValue::NULL, |e| e.0.into()),
            );
            set(&out, "world", &world.into());
            set(&out, "markers", &markers.into());
            set(
                &out,
                "snapshots",
                &remote.snapshots_applied.to_string().into(),
            );
            set(
                &out,
                "serverTick",
                &net.client.latest_server_tick.to_string().into(),
            );
            for (key, detail) in [
                ("rejected", &remote.last_reject),
                ("disconnected", &remote.last_disconnect),
            ] {
                set(
                    &out,
                    key,
                    &detail.as_deref().map_or(JsValue::NULL, JsValue::from_str),
                );
            }
            set(
                &out,
                "security",
                &security_name(remote.transport().security()).into(),
            );
            Ok(out)
        }
    }

    /// A player: WebTransport first, the WebSocket fallback if it cannot connect in time, then
    /// the session handshake with a dedicated server, inputs and state.
    #[wasm_bindgen]
    pub struct SessionProbe {
        client: FallbackClient<WebTransportAdapter, WsFallbackAdapter>,
        session: SessionClient,
        controlled: Option<engine_net::ReplicatedId>,
    }

    #[wasm_bindgen]
    impl SessionProbe {
        /// Join the server at `wt_url` (pinned to `pin_hex`) or, failing that within
        /// `deadline_ms`, at `ws_url`. The hashes and mode come from the server's ready line.
        #[wasm_bindgen(constructor)]
        pub fn new(
            wt_url: String,
            pin_hex: String,
            ws_url: String,
            schema_hash_hex: String,
            content_hash_hex: String,
            mode_id: u8,
            deadline_ms: u32,
        ) -> Result<SessionProbe, JsValue> {
            let pin = CertSha256Pin::from_hex(&pin_hex).map_err(to_js)?;
            let target = SessionTarget {
                schema_hash: parse_hash(&schema_hash_hex)?,
                content_hash: parse_hash(&content_hash_hex)?,
                mode_id,
            };
            let primary = WebTransportAdapter::connect(WebTransportConfig {
                url: wt_url,
                cert_pins: vec![pin],
                ..WebTransportConfig::default()
            });
            let client = FallbackClient::new(
                primary,
                move || {
                    WsFallbackAdapter::connect(
                        PeerId(1),
                        WsConfig {
                            url: ws_url,
                            auto_reconnect: false,
                            ..WsConfig::default()
                        },
                    )
                },
                u64::from(deadline_ms),
            );
            let mut nonce = [0u8; 16];
            nonce[..8].copy_from_slice(&target.schema_hash.to_le_bytes());
            Ok(SessionProbe {
                client,
                session: SessionClient::new(target, b"browser-player".to_vec(), nonce),
                controlled: None,
            })
        }

        /// Poll at `now_ms` (`performance.now()`), returning `{kind, ...}` objects: `welcomed`
        /// (`player`, `entity`), `rejected` (`detail`), `state` (`tick`, `x`, `entities`) and
        /// `disconnected` (`detail`).
        pub fn poll(&mut self, now_ms: f64) -> Array {
            let mut events = Vec::new();
            self.session
                .poll(&mut self.client, clock_ms(now_ms), &mut events);
            let out = Array::new();
            for event in events {
                let entry = Object::new();
                match event {
                    SessionEvent::Welcomed {
                        player,
                        controlled_entity,
                        ..
                    } => {
                        self.controlled = controlled_entity;
                        set(&entry, "kind", &"welcomed".into());
                        // Player IDs are small counters; a string keeps all 64 bits for JS.
                        set(&entry, "player", &player.0.to_string().into());
                        set(
                            &entry,
                            "entity",
                            &controlled_entity.map_or(JsValue::NULL, |e| JsValue::from(e.0)),
                        );
                    }
                    SessionEvent::Rejected { code, detail } => {
                        set(&entry, "kind", &"rejected".into());
                        set(&entry, "detail", &format!("{code:?}: {detail}").into());
                    }
                    SessionEvent::Disconnected { reason } => {
                        set(&entry, "kind", &"disconnected".into());
                        set(&entry, "detail", &reason.into());
                    }
                    SessionEvent::State { tick, payload } => {
                        let Ok(delta) = SnapshotDelta::decode(&payload) else {
                            continue;
                        };
                        set(&entry, "kind", &"state".into());
                        set(&entry, "tick", &tick.to_string().into());
                        let own = delta.upserts.iter().find(|s| Some(s.id) == self.controlled);
                        set(
                            &entry,
                            "x",
                            &own.map_or(JsValue::NULL, |s| JsValue::from(s.pos_x_q64)),
                        );
                        let ids = Array::new();
                        for state in &delta.upserts {
                            ids.push(&JsValue::from(state.id.0));
                        }
                        set(&entry, "entities", &ids.into());
                    }
                }
                out.push(&entry);
            }
            out
        }

        /// Send a move input for `tick` once welcomed.
        pub fn send_move(&mut self, tick: u32, axis_x: i8) -> Result<(), JsValue> {
            let input = MoveInput2d {
                tick: u64::from(tick),
                axis_x,
                axis_y: 0,
                actions: 0,
            };
            let payload = input.encode().map_err(to_js)?;
            self.session
                .send_input(&mut self.client, u64::from(tick), payload)
                .map_err(to_js)
        }

        pub fn using_fallback(&self) -> bool {
            self.client.using_fallback()
        }

        pub fn fallback_reason(&self) -> Option<String> {
            self.client.fallback_reason().map(str::to_owned)
        }

        /// The connected path's security kind: `encrypted_authenticated`, `unencrypted`, ...
        pub fn security(&self) -> String {
            security_name(self.client.security()).into()
        }

        pub fn disconnect(&mut self) {
            self.client.disconnect(PeerId(1), "closed by the page");
        }
    }
}
