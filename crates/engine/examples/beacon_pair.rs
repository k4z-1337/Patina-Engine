#![forbid(unsafe_code)]
//! Beacon Pair, a two-window game for the loopback dedicated server. See docs/networking.md.

#[cfg(not(target_family = "wasm"))]
fn main() {
    println!(
        "Open two browser windows using tools/net_verify/beacon_pair.mjs (see docs/networking.md)."
    );
}

#[cfg(target_family = "wasm")]
fn main() {}

#[cfg(target_family = "wasm")]
mod game {
    use engine::glam::{UVec2, Vec2};
    use engine::net::{
        CertSha256Pin, FallbackClient, MoveInput2d, PeerId, ReplicationClient, SessionClient,
        SessionEvent, SessionTarget, SnapshotDelta, WebTransportAdapter, WebTransportConfig,
        WsConfig, WsFallbackAdapter,
    };
    use engine::prelude::*;
    use engine::render::{Camera2d, RenderPlugin, Sprite};
    use wasm_bindgen::prelude::*;

    const SIZE: UVec2 = UVec2::new(320, 180);
    const ORIGIN: Vec2 = Vec2::new(148., 90.);
    const PADS: [Vec2; 2] = [Vec2::new(76., 66.), Vec2::new(244., 114.)];

    struct Pair {
        link: FallbackClient<WebTransportAdapter, WsFallbackAdapter>,
        session: SessionClient,
        view: Option<ReplicationClient>,
        tick: u64,
        stride: (i8, i8, u8),
        stopped: bool,
    }

    // Only the launcher supplies connection information. Neither endpoint can leave loopback.
    #[wasm_bindgen]
    pub fn join(
        port: u16,
        pin: &str,
        ws_port: u16,
        schema: &str,
        content: &str,
        mode_id: u8,
    ) -> Result<(), JsError> {
        let target = SessionTarget {
            schema_hash: u64::from_str_radix(schema, 16)?,
            content_hash: u64::from_str_radix(content, 16)?,
            mode_id,
        };
        let primary = WebTransportAdapter::connect(WebTransportConfig {
            url: format!("https://127.0.0.1:{port}/patina"),
            cert_pins: vec![CertSha256Pin::from_hex(pin)?],
            ..Default::default()
        });
        let link = FallbackClient::new(
            primary,
            move || {
                WsFallbackAdapter::connect(
                    PeerId(1),
                    WsConfig {
                        url: format!("ws://127.0.0.1:{ws_port}/"),
                        auto_reconnect: false,
                        ..Default::default()
                    },
                )
            },
            3000,
        );
        let mut app = App::new(AppConfig {
            title: "Beacon Pair".into(),
            viewport: ViewportConfig {
                internal_size: SIZE,
                ..Default::default()
            },
            ..Default::default()
        });
        app.insert_resource(Pair {
            link,
            // The development host admits every ticket.
            session: SessionClient::new(target, b"beacon-pair".to_vec(), [0; 16]),
            view: None,
            tick: 0,
            stride: (0, 0, 0),
            stopped: false,
        })
        .add_plugin(PlatformPlugin {
            window: WindowConfig {
                initial_size: SIZE * 2,
                ..Default::default()
            },
        })
        .add_plugin(AssetPlugin::default())
        .add_plugin(InputPlugin)
        .add_plugin(RenderPlugin::default())
        .add_system(Stage::Startup, setup)
        .add_system(Stage::PreUpdate, steer)
        .add_system(Stage::FixedUpdate, step);
        app.run();
        Ok(())
    }

    enum Piece {
        Robot(usize),
        Cursor,
        Beacon(ImageHandle, ImageHandle),
    }

    fn icon(rows: &[&str], tint: [u8; 4]) -> ImageAsset {
        let rgba8 = rows
            .iter()
            .flat_map(|row| row.bytes())
            .flat_map(|pixel| match pixel {
                b'#' => tint,
                b'+' => [250, 250, 234, 255],
                b'x' => [12, 18, 40, 255],
                _ => [0; 4],
            })
            .collect();
        ImageAsset {
            width: u32::try_from(rows[0].len()).expect("small icon"),
            height: u32::try_from(rows.len()).expect("small icon"),
            rgba8,
        }
    }

    fn setup(world: &mut World, res: &mut Resources) {
        world.spawn((Camera2d::new(SIZE.as_vec2() * 0.5),));
        let assets = res.get_mut::<AssetServer>().unwrap();
        let mut floor = ImageAsset::solid(320, 180, [24, 35, 61, 255]);
        for (i, pixel) in floor.rgba8.as_chunks_mut::<4>().0.iter_mut().enumerate() {
            let (x, y) = (i % 320, i / 320);
            if !(16..304).contains(&x) || !(6..174).contains(&y) {
                pixel.copy_from_slice(&[12, 18, 40, 255]);
            } else if x % 24 == 16 || y % 24 == 6 {
                pixel.copy_from_slice(&[32, 48, 75, 255]);
            }
        }
        world.spawn((
            Sprite::new(assets.insert(floor)).with_pivot(Vec2::ZERO),
            Transform::from_xy(0., 0.),
            RenderLayer::PARALLAX_BG,
        ));
        for (slot, color) in [[56, 224, 207, 255], [255, 120, 101, 255]]
            .into_iter()
            .enumerate()
        {
            let pad = assets.insert(icon(
                &[
                    "###...###",
                    "#.......#",
                    "#.......#",
                    ".........",
                    "....#....",
                    ".........",
                    "#.......#",
                    "#.......#",
                    "###...###",
                ],
                color,
            ));
            let mut tf = Transform::from_xy(PADS[slot].x, PADS[slot].y);
            tf.scale = Vec2::splat(2.).extend(1.);
            world.spawn((
                Sprite::new(pad).with_pivot(Vec2::splat(4.5)),
                tf,
                RenderLayer::GROUND,
            ));
            let robot = assets.insert(icon(
                &[
                    ".....+.....",
                    ".....#.....",
                    "..#######..",
                    ".#########.",
                    "##xx+++xx##",
                    "##x+x+x+x##",
                    ".#xxxxxxx#.",
                    "..#######..",
                    ".#########.",
                    ".x.#####.x.",
                    "...##.##...",
                ],
                color,
            ));
            world.spawn((
                Piece::Robot(slot),
                Sprite::new(robot).with_pivot(Vec2::splat(5.)),
                Transform::from_xy(-50., 0.),
                RenderLayer::ACTORS,
            ));
        }
        let cursor = assets.insert(icon(&["+++++++", "+++++++", "..+++..", "...+..."], [0; 4]));
        world.spawn((
            Piece::Cursor,
            Sprite::new(cursor).with_pivot(Vec2::new(3., 13.)),
            Transform::from_xy(-50., 0.),
            RenderLayer::OVERHEAD,
        ));
        let bulb = [
            "....#....",
            "...###...",
            "..#####..",
            ".###+###.",
            "###+++###",
            ".###+###.",
            "..#####..",
            "...###...",
            "....#....",
        ];
        let off = assets.insert(icon(&bulb, [77, 94, 127, 255]));
        let on = assets.insert(icon(&bulb, [255, 208, 57, 255]));
        let mut tf = Transform::from_xy(160., 30.);
        tf.scale = Vec2::splat(3.).extend(1.);
        world.spawn((
            Piece::Beacon(off.clone(), on),
            Sprite::new(off).with_pivot(Vec2::splat(4.5)),
            tf,
            RenderLayer::GROUND,
        ));
    }

    // Latch a tap even on a frame without a fixed tick. Eight full-speed inputs move one tile.
    fn steer(_: &mut World, res: &mut Resources) {
        let keys = res.get::<InputState>().unwrap();
        let direction = [
            (KeyCode::ArrowLeft, -127, 0),
            (KeyCode::ArrowRight, 127, 0),
            (KeyCode::ArrowUp, 0, -127),
            (KeyCode::ArrowDown, 0, 127),
        ]
        .into_iter()
        .find(|(k, _, _)| keys.key_just_pressed(*k));
        let game = res.get_mut::<Pair>().unwrap();
        if let Some((_, x, y)) = direction
            && game.stride.2 == 0
            && game.view.is_some()
        {
            game.stride = (x, y, 8);
        }
    }

    impl Pair {
        fn advance(&mut self) -> Result<(), String> {
            self.tick += 1;
            let mut events = Vec::new();
            self.session
                .poll(&mut self.link, self.tick * 1000 / 60, &mut events);
            for event in events {
                match event {
                    SessionEvent::Welcomed {
                        player,
                        controlled_entity,
                        ..
                    } => {
                        let id = controlled_entity.ok_or("no avatar")?;
                        let path = if self.link.using_fallback() {
                            "degraded loopback WebSocket"
                        } else {
                            "WebTransport"
                        };
                        engine::log::info!("Beacon Pair joined {path} as {}", id.0);
                        self.view = Some(ReplicationClient::new(player, Some(id)));
                    }
                    SessionEvent::State { payload, .. } => {
                        let snap = SnapshotDelta::decode(&payload).map_err(|e| e.to_string())?;
                        if let Some(view) = &mut self.view {
                            view.apply_snapshot(&snap);
                        }
                    }
                    SessionEvent::Rejected { detail, .. } => return Err(detail),
                    SessionEvent::Disconnected { reason } => return Err(reason),
                }
            }
            if let Some(view) = &self.view {
                let tick = self.tick;
                let mut input = MoveInput2d {
                    tick,
                    axis_x: 0,
                    axis_y: 0,
                    actions: 0,
                };
                if self.stride.2 > 0
                    && let Some(me) = view.controlled_entity.and_then(|id| view.entities.get(&id))
                {
                    let position = ORIGIN + Vec2::from_array(me.pos_px());
                    let (x, y, _) = self.stride;
                    if (x < 0 && position.x > 28.)
                        || (x > 0 && position.x < 292.)
                        || (y < 0 && position.y > 18.)
                        || (y > 0 && position.y < 162.)
                    {
                        input.axis_x = x;
                        input.axis_y = y;
                    }
                    self.stride.2 -= 1;
                }
                let bytes = input.encode().map_err(|e| e.to_string())?;
                self.session
                    .send_input(&mut self.link, tick, bytes)
                    .map_err(|e| e.to_string())?;
            }
            Ok(())
        }
    }

    fn step(world: &mut World, res: &mut Resources) {
        let game = res.get_mut::<Pair>().unwrap();
        if game.stopped {
            return;
        }
        if let Err(error) = game.advance() {
            game.stopped = true;
            engine::log::error!("Beacon Pair stopped: {error}");
            game.view = None;
        }
        // No local prediction. Only the server's latest ordered view moves pieces or lights the beacon.
        let hidden = Vec2::splat(-50.);
        let mut positions = [hidden; 2];
        let mut mine = hidden;
        if let Some(view) = &game.view {
            for (slot, state) in view.entities.values().take(2).enumerate() {
                positions[slot] = ORIGIN + Vec2::from_array(state.pos_px());
                if Some(state.id) == view.controlled_entity {
                    mine = positions[slot];
                }
            }
        }
        let lit = positions
            .into_iter()
            .zip(PADS)
            .all(|(pos, pad)| pos.distance(pad) <= 8.);
        for (piece, tf, sprite) in world
            .query::<(&Piece, &mut Transform, &mut Sprite)>()
            .iter()
        {
            match piece {
                Piece::Robot(slot) => tf.position = positions[*slot].extend(0.),
                Piece::Cursor => tf.position = mine.extend(0.),
                Piece::Beacon(off, on) => sprite.image = if lit { on } else { off }.clone(),
            }
        }
    }
}
