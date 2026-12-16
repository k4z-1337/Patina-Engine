//! Native half of the browser listen-server test. The sole argument is the allowed page origin.
#![forbid(unsafe_code)]

#[cfg(target_family = "wasm")]
fn main() {}

#[cfg(not(target_family = "wasm"))]
fn main() -> Result<(), Box<dyn std::error::Error>> {
    native::run()
}

#[cfg(not(target_family = "wasm"))]
mod native {
    use engine_core::{App, AppConfig, Transform};
    use engine_net::{
        AuthRefusal, Authenticator, ConnectionFacts, DedicatedServerHost, ListenServer,
        ListenServerPlugin, MAX_DATAGRAM_BYTES, Net, NetReplicationResource, PlayerId,
        QuicServerAdapter, QuicServerConfig, Replicated, TransportSecurity,
        WebTransportServerConfig, dev_cert::generate_browser_dev_certificate,
    };
    use serde_json::json;
    use std::{
        collections::BTreeMap,
        io::Write,
        time::{Duration, Instant},
    };

    const TICK: Duration = Duration::from_micros(16_667);
    const HOST: PlayerId = PlayerId(101);
    const BROWSER: PlayerId = PlayerId(202);
    type Positions = BTreeMap<u32, [f32; 2]>;

    // Distinct IDs outside the default authenticator's sequence prove that both players
    // reached the same game hook through their respective session handshakes.
    struct Players;
    impl Authenticator for Players {
        fn verify(
            &mut self,
            ticket: &[u8],
            facts: &ConnectionFacts,
        ) -> Result<PlayerId, AuthRefusal> {
            match (ticket, &facts.security) {
                (b"host-player", TransportSecurity::InProcess) => Ok(HOST),
                (b"browser-player", TransportSecurity::EncryptedAuthenticated { .. }) => {
                    Ok(BROWSER)
                }
                _ => Err(AuthRefusal {
                    code: "unexpected_listen_player",
                    message: "Expected the in-memory host or the WebTransport player.".into(),
                }),
            }
        }
    }

    fn net(app: &App) -> &NetReplicationResource {
        app.resources.get::<NetReplicationResource>().unwrap()
    }

    fn server(app: &App) -> &DedicatedServerHost {
        &app.resources.get::<ListenServer>().unwrap().host
    }

    fn positions(app: &App) -> Positions {
        let world = server(app).replication();
        world
            .entity_ids()
            .map(|id| (id.0, world.entity(id).unwrap().pos_px()))
            .collect()
    }

    fn emit(event: serde_json::Value) -> std::io::Result<()> {
        let mut out = std::io::stdout().lock();
        writeln!(out, "{event}")?;
        out.flush()
    }

    pub(super) fn run() -> Result<(), Box<dyn std::error::Error>> {
        let mut args = std::env::args().skip(1);
        let origin = args.next().ok_or("expected a loopback page origin")?;
        let page = url::Url::parse(&origin)?;
        if args.next().is_some()
            || page.scheme() != "http"
            || !matches!(page.host_str(), Some("127.0.0.1" | "localhost"))
            || page.origin().ascii_serialization() != origin
        {
            return Err("expected one HTTP loopback page origin".into());
        }
        let cert = generate_browser_dev_certificate(7 * 24 * 60 * 60)?;
        let pin: String = cert.pin.0.iter().map(|b| format!("{b:02x}")).collect();
        let preset = Net::coop();
        let remote = QuicServerAdapter::bind_with_webtransport(
            QuicServerConfig {
                bind_addr: "127.0.0.1:0".into(),
                cert_der: cert.cert_der,
                key_der: cert.key_pkcs8_der,
                max_peers: preset.max_players,
                max_datagram_bytes: MAX_DATAGRAM_BYTES,
            },
            Some(WebTransportServerConfig {
                path: "/patina".into(),
                allowed_origins: vec![origin],
            }),
        )?;
        let url = format!("https://{}/patina", remote.local_addr());
        let host = DedicatedServerHost::new("listen-browser", preset.clone())
            .with_authenticator(Box::new(Players));
        let target = host.session_target();
        let mut app = App::new(AppConfig {
            fixed_hz: 60.0,
            worker_threads: Some(1),
            ..Default::default()
        });
        app.add_plugin(ListenServerPlugin::new(
            preset,
            host,
            Box::new(remote),
            b"host-player".to_vec(),
            [0x11; 16],
        ));

        let deadline = Instant::now() + Duration::from_secs(45);
        let advance = |app: &mut App| {
            if Instant::now() >= deadline {
                return Err("listen fixture timed out");
            }
            app.tick_frame_with_dt(TICK);
            std::thread::sleep(TICK);
            Ok(())
        };
        while !net(&app).is_connected() {
            advance(&mut app)?;
        }
        let local = net(&app).controlled_entity.ok_or("missing host avatar")?;
        assert_eq!(net(&app).client.local_player, HOST);
        emit(json!({
            "event": "ready", "webtransport_url": url, "cert_sha256": pin,
            "player": net(&app).client.local_player.0.to_string(), "entity": local.0,
            "session": {
                "schema_hash": format!("{:016x}", target.schema_hash),
                "content_hash": format!("{:016x}", target.content_hash),
                "mode_id": target.mode_id,
            },
        }))?;

        while server(&app).peer_count() < 2 {
            advance(&mut app)?;
        }
        let world = server(&app).replication();
        let browser = world
            .entity_ids()
            .find(|&id| world.entity(id).is_some_and(|s| s.owner == Some(BROWSER)))
            .ok_or("missing authenticated browser avatar")?;
        assert_ne!(browser, local);
        assert_eq!(world.entity(local).unwrap().owner, Some(HOST));
        let start = positions(&app);
        // The browser waits for both starting transforms before it moves. Its first
        // input is the signal to move the host, so neither client can miss the start.
        while positions(&app)[&browser.0] == start[&browser.0] {
            advance(&mut app)?;
        }
        for _ in 0..20 {
            app.resources
                .get_mut::<NetReplicationResource>()
                .unwrap()
                .set_local_input(127, 0, 0);
            advance(&mut app)?;
        }
        app.resources
            .get_mut::<NetReplicationResource>()
            .unwrap()
            .set_local_input(0, 0, 0);

        let mut last_tick = net(&app).client.latest_server_tick;
        let mut previous = positions(&app);
        let mut stable = 0;
        let mut marker = 0_u16;
        loop {
            // Positions stop changing. Give each subsequent snapshot a distinct
            // game-defined marker in both avatars' existing replicated flags.
            // The browser reads these from its ECS independently of the tick label.
            marker = marker.checked_add(1).ok_or("listen marker exhausted")?;
            app.resources
                .get_mut::<ListenServer>()
                .unwrap()
                .host
                .edit_sim(|sim| {
                    for id in [local, browser] {
                        sim.replication_mut().entity_mut(id).unwrap().flags = marker;
                    }
                });
            advance(&mut app)?;
            if server(&app).peer_count() != 2 || !net(&app).is_connected() {
                return Err("a player left before the worlds settled".into());
            }
            let tick = net(&app).client.latest_server_tick;
            if tick <= last_tick {
                continue;
            }
            last_tick = tick;
            let truth = positions(&app);
            let seen: Positions = app
                .world
                .query::<(&Replicated, &Transform)>()
                .iter()
                .map(|(rep, tf)| (rep.id.0, [tf.position.x, tf.position.y]))
                .collect();
            if truth == previous
                && seen == truth
                && truth[&local.0][0] > start[&local.0][0]
                && truth[&local.0][1] == start[&local.0][1]
                && truth[&browser.0][1] > start[&browser.0][1]
                && truth[&browser.0][0] == start[&browser.0][0]
            {
                stable += 1;
                // Continue witnessing fresh ticks while the browser samples its world.
                if stable >= 10 {
                    for rep in app.world.query::<&Replicated>().iter() {
                        assert_eq!(rep.flags, marker, "stale host ECS snapshot");
                    }
                    emit(json!({
                        "event": "settled", "peers": u32::try_from(server(&app).peer_count())?,
                        "marker": marker,
                        "start": start, "server": truth, "host": seen,
                        "snapshots": net(&app).remote().unwrap().snapshots_applied.to_string(),
                        "serverTick": server(&app).tick.to_string(),
                        "hostTick": tick.to_string(),
                    }))?;
                }
            } else if stable >= 10 {
                return Err("the host diverged while the browser was sampling".into());
            } else {
                stable = 0;
            }
            previous = truth;
        }
    }
}
