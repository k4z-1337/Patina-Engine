//! A listen server: the game hosts the authoritative [`DedicatedServerHost`] in its own process
//! and plays on it too. Remote players join over a real transport (native QUIC, WebTransport,
//! the WebSocket fallback or a game's own); the host's own player joins through a
//! [`memory_pair`], with the same session handshake, inputs and snapshots, so the host plays by
//! the same rules and timing as everyone else.
//!
//! One line in code: `app.add_plugin(ListenServerPlugin::new(Net::coop(), host, remote,
//! ticket, resume_secret))`. The host steps once per fixed tick, before the local player's
//! [`NetReplicationPlugin`] step.
#![forbid(unsafe_code)]

use crate::dedicated::DedicatedServerHost;
use crate::ecs_bridge::{NetReplicationPlugin, NetReplicationResource};
use crate::memory_transport::{MemoryServerEnd, memory_pair};
use crate::multi_transport::MultiTransportAdapter;
use crate::presets::NetPresetConfig;
use crate::session_client::SessionClient;
use crate::sim_hook::{BuiltInMoveSim, DedicatedSimHook};
use crate::traits::{NetError, TransportAdapter};
use engine_core::{App, Plugin, Resources, Stage, World};
use std::sync::Mutex;

/// The transport a listen server's host serves: its remote players' transport, and the local
/// player's in-memory end.
pub type ListenTransport = MultiTransportAdapter<Box<dyn TransportAdapter>, MemoryServerEnd>;

/// The hosted server, held as a resource: the host, its transport and its clock.
pub struct ListenServer<S: DedicatedSimHook = BuiltInMoveSim> {
    pub host: DedicatedServerHost<S>,
    pub transport: ListenTransport,
    /// Milliseconds since the server started, advanced one fixed tick per step.
    pub now_ms: u64,
    tick_ms: u64,
}

impl<S: DedicatedSimHook> ListenServer<S> {
    /// Run one server tick: take connections and inputs, step the simulation, send snapshots.
    pub fn step(&mut self) {
        self.now_ms = self.now_ms.saturating_add(self.tick_ms);
        self.host.step(&mut self.transport, self.now_ms);
    }
}

/// Host a listen server and play on it; see the [module docs](self).
pub struct ListenServerPlugin<S: DedicatedSimHook + Sync + 'static = BuiltInMoveSim> {
    config: NetPresetConfig,
    /// Taken when the plugin is added.
    parts: Mutex<Option<ListenParts<S>>>,
}

struct ListenParts<S: DedicatedSimHook> {
    host: DedicatedServerHost<S>,
    remote: Box<dyn TransportAdapter>,
    ticket: Vec<u8>,
    resume_secret: [u8; 16],
}

impl<S: DedicatedSimHook + Sync + 'static> ListenServerPlugin<S> {
    /// Host `host` for remote players on `remote` and join it as the local player with the
    /// game's `ticket` (checked by the host's authenticator like anyone's) and `resume_secret`.
    #[must_use]
    pub fn new(
        config: NetPresetConfig,
        host: DedicatedServerHost<S>,
        remote: Box<dyn TransportAdapter>,
        ticket: Vec<u8>,
        resume_secret: [u8; 16],
    ) -> Self {
        Self {
            config,
            parts: Mutex::new(Some(ListenParts {
                host,
                remote,
                ticket,
                resume_secret,
            })),
        }
    }
}

fn step_listen_server<S: DedicatedSimHook + Sync + 'static>(
    _world: &mut World,
    res: &mut Resources,
) {
    if let Some(server) = res.get_mut::<ListenServer<S>>() {
        server.step();
    }
}

impl<S: DedicatedSimHook + Sync + 'static> Plugin for ListenServerPlugin<S> {
    fn build(&self, app: &mut App) {
        let Some(parts) = self
            .parts
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .take()
        else {
            return;
        };
        let (server_end, client_end) = memory_pair("host-player");
        let session = SessionClient::new(
            parts.host.session_target(),
            parts.ticket,
            parts.resume_secret,
        );
        let tick_ms = 1000 / u64::from(self.config.sim_tick_hz.max(1));
        app.insert_resource(ListenServer {
            host: parts.host,
            transport: MultiTransportAdapter::new(parts.remote, Some(server_end)),
            now_ms: 0,
            tick_ms: tick_ms.max(1),
        });
        // Added first, so the host steps before the local player in each fixed tick.
        app.add_system(Stage::FixedUpdate, step_listen_server::<S>);
        NetReplicationPlugin::remote_client(self.config.clone(), Box::new(client_end), session)
            .build(app);
    }
}

/// What [`run_listen_server_check`] saw, for Studio, MCP and CI.
#[derive(Clone, Debug, PartialEq, serde::Serialize, serde::Deserialize)]
pub struct ListenServerReport {
    /// Players the host admitted: its own and the remote one.
    pub players: u32,
    /// Fixed ticks each game ran.
    pub ticks: u32,
    /// How far the server moved each avatar while its player held right (host) or down
    /// (remote), in pixels.
    pub host_moved_px: [f32; 2],
    pub remote_moved_px: [f32; 2],
    /// Snapshots each game applied.
    pub host_snapshots: u64,
    pub remote_snapshots: u64,
    /// Both games' worlds showed both avatars exactly where the server had them at the end.
    pub worlds_match_server: bool,
    pub passed: bool,
    /// SHA-256 of the end state in a fixed-width encoding (`listen_state_digest`): the
    /// server's replicated entities and what each game showed. The same on every target.
    pub state_digest: String,
}

/// Where one game showed the two avatars, if it showed them.
type AvatarView = [Option<[f32; 2]>; 2];

/// SHA-256 over a fixed-width, little-endian encoding of the listen check's end state: the
/// tick counts, every replicated entity on the server in ID order, both games' views of the
/// two avatars (as `f32` bits) and the snapshots each applied. No `usize` is encoded, so the
/// digest is the same on 64-bit native and `wasm32`.
fn listen_state_digest(
    ticks: u32,
    server: &crate::ReplicationServer,
    views: [AvatarView; 2],
    snapshots: [u64; 2],
) -> String {
    use crate::replication::InterestScope;
    let mut raw = b"patina.listen_check.v1".to_vec();
    raw.extend_from_slice(&ticks.to_le_bytes());
    raw.extend_from_slice(&server.tick.to_le_bytes());
    let ids: Vec<_> = server.entity_ids().collect();
    let count = u64::try_from(ids.len()).unwrap_or(u64::MAX);
    raw.extend_from_slice(&count.to_le_bytes());
    for e in ids.into_iter().filter_map(|id| server.entity(id)) {
        raw.extend_from_slice(&e.id.0.to_le_bytes());
        raw.extend_from_slice(&e.pos_x_q64.to_le_bytes());
        raw.extend_from_slice(&e.pos_y_q64.to_le_bytes());
        raw.extend_from_slice(&e.vel_x_q16.to_le_bytes());
        raw.extend_from_slice(&e.vel_y_q16.to_le_bytes());
        raw.extend_from_slice(&e.health.to_le_bytes());
        raw.extend_from_slice(&e.flags.to_le_bytes());
        match e.owner {
            Some(p) => {
                raw.push(1);
                raw.extend_from_slice(&p.0.to_le_bytes());
            }
            None => raw.push(0),
        }
        match e.scope {
            InterestScope::SpatialPublic => raw.push(0),
            InterestScope::OwnerOnly { owner } => {
                raw.push(1);
                raw.extend_from_slice(&owner.0.to_le_bytes());
            }
            InterestScope::TeamOnly { team_id } => {
                raw.push(2);
                raw.extend_from_slice(&team_id.to_le_bytes());
            }
            InterestScope::Global => raw.push(3),
        }
    }
    for view in views {
        for avatar in view {
            match avatar {
                Some([x, y]) => {
                    raw.push(1);
                    raw.extend_from_slice(&x.to_bits().to_le_bytes());
                    raw.extend_from_slice(&y.to_bits().to_le_bytes());
                }
                None => raw.push(0),
            }
        }
    }
    for n in snapshots {
        raw.extend_from_slice(&n.to_le_bytes());
    }
    engine_core::digest::sha256_hex(&raw)
}

fn net(app: &App) -> Option<&NetReplicationResource> {
    app.resources.get::<NetReplicationResource>()
}

/// Host a listen server for `preset` in memory, join it from a second game, hold the host's
/// player right and the remote player down for 20 ticks, and report what each world showed.
/// No sockets are opened, so this runs anywhere, Wasm included.
pub fn run_listen_server_check(preset: &NetPresetConfig) -> Result<ListenServerReport, NetError> {
    use crate::{Replicated, replication::ReplicatedId};
    use engine_core::{AppConfig, Transform};
    use std::time::Duration;

    const MAX_TICKS: u32 = 3000;
    let tick = Duration::from_micros(16_667);
    let new_app = || {
        App::new(AppConfig {
            fixed_hz: 60.0,
            worker_threads: Some(1),
            ..Default::default()
        })
    };
    let server = DedicatedServerHost::new("listen-check", preset.clone());
    let target = server.session_target();
    let (remote_server, remote_client) = memory_pair("remote");
    let mut host = new_app();
    host.add_plugin(ListenServerPlugin::new(
        preset.clone(),
        server,
        Box::new(remote_server),
        b"local-dev".to_vec(),
        [0x11; 16],
    ));
    let mut remote = new_app();
    remote.add_plugin(NetReplicationPlugin::remote_client(
        preset.clone(),
        Box::new(remote_client),
        SessionClient::new(target, b"local-dev".to_vec(), [0x22; 16]),
    ));

    let failure = |detail: String| NetError::Rejected {
        code: "listen_check_failed",
        detail,
    };
    let mut ticks = 0u32;
    let mut step = |host: &mut App, remote: &mut App| -> Result<(), NetError> {
        ticks += 1;
        if ticks > MAX_TICKS {
            return Err(failure(format!("no result after {MAX_TICKS} ticks")));
        }
        host.tick_frame_with_dt(tick);
        remote.tick_frame_with_dt(tick);
        Ok(())
    };
    let connected = |app: &App| net(app).is_some_and(NetReplicationResource::is_connected);
    while !(connected(&host) && connected(&remote)) {
        step(&mut host, &mut remote).map_err(|_| {
            let why = |app: &App| {
                net(app)
                    .and_then(|n| n.remote())
                    .and_then(|r| r.last_reject.clone().or_else(|| r.last_disconnect.clone()))
            };
            failure(format!(
                "a player was not welcomed: host {:?}, remote {:?}",
                why(&host),
                why(&remote)
            ))
        })?;
    }
    let avatar = |app: &App| net(app).and_then(|n| n.controlled_entity);
    let (Some(host_avatar), Some(remote_avatar)) = (avatar(&host), avatar(&remote)) else {
        return Err(failure("a Welcome named no avatar".into()));
    };
    let ecs_pos = |app: &App, id: ReplicatedId| {
        app.world
            .query::<(&Replicated, &Transform)>()
            .iter()
            .find(|(rep, _)| rep.id == id)
            .map(|(_, tf)| [tf.position.x, tf.position.y])
    };
    let server_pos = |host: &App, id: ReplicatedId| {
        host.resources
            .get::<ListenServer>()
            .and_then(|s| s.host.replication().entity(id).map(|e| e.pos_px()))
    };
    let visible =
        |app: &App| ecs_pos(app, host_avatar).is_some() && ecs_pos(app, remote_avatar).is_some();
    while !(visible(&host) && visible(&remote)) {
        step(&mut host, &mut remote)?;
    }
    let start = [
        server_pos(&host, host_avatar).unwrap_or_default(),
        server_pos(&host, remote_avatar).unwrap_or_default(),
    ];
    for _ in 0..20 {
        for (app, axis) in [(&mut host, (127, 0)), (&mut remote, (0, 127))] {
            if let Some(n) = app.resources.get_mut::<NetReplicationResource>() {
                n.set_local_input(axis.0, axis.1, 0);
            }
        }
        step(&mut host, &mut remote)?;
    }
    // Let the last inputs and snapshots land; the worlds match once they agree for 10 ticks.
    let mut agreed = 0;
    let mut truth = start;
    for _ in 0..600 {
        step(&mut host, &mut remote)?;
        truth = [
            server_pos(&host, host_avatar).unwrap_or_default(),
            server_pos(&host, remote_avatar).unwrap_or_default(),
        ];
        let want = [Some(truth[0]), Some(truth[1])];
        let seen = |app: &App| [ecs_pos(app, host_avatar), ecs_pos(app, remote_avatar)];
        agreed = if seen(&host) == want && seen(&remote) == want {
            agreed + 1
        } else {
            0
        };
        if agreed == 10 {
            break;
        }
    }
    let moved = |i: usize| [truth[i][0] - start[i][0], truth[i][1] - start[i][1]];
    let snapshots = |app: &App| {
        net(app)
            .and_then(|n| n.remote())
            .map_or(0, |r| r.snapshots_applied)
    };
    let players = host.resources.get::<ListenServer>().map_or(0, |s| {
        u32::try_from(s.host.peer_count()).unwrap_or(u32::MAX)
    });
    let (host_moved_px, remote_moved_px) = (moved(0), moved(1));
    let worlds_match_server = agreed == 10;
    let view = |app: &App| [ecs_pos(app, host_avatar), ecs_pos(app, remote_avatar)];
    let snapshot_counts = [snapshots(&host), snapshots(&remote)];
    let state_digest = host
        .resources
        .get::<ListenServer>()
        .map(|s| {
            listen_state_digest(
                ticks,
                s.host.replication(),
                [view(&host), view(&remote)],
                snapshot_counts,
            )
        })
        .unwrap_or_default();
    Ok(ListenServerReport {
        players,
        ticks,
        host_moved_px,
        remote_moved_px,
        host_snapshots: snapshots(&host),
        remote_snapshots: snapshots(&remote),
        worlds_match_server,
        passed: players == 2
            && worlds_match_server
            && host_moved_px[0] > 0.0
            && host_moved_px[1] == 0.0
            && remote_moved_px[1] > 0.0
            && remote_moved_px[0] == 0.0,
        state_digest,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_listen_check_passes_for_coop() {
        let report = run_listen_server_check(&crate::Net::coop()).unwrap();
        assert!(report.passed, "{report:?}");
        assert_eq!(report.players, 2);
        assert!(
            report.host_snapshots > 20 && report.remote_snapshots > 20,
            "{report:?}"
        );
        // Pinned on 64-bit native and on wasm32-wasip1 under wasmtime: the same inputs give
        // the same end state on both, so a divergence fails here.
        assert_eq!(report.state_digest, GOLDEN_LISTEN_DIGEST, "{report:?}");
    }

    const GOLDEN_LISTEN_DIGEST: &str =
        "4419e0228edcb5516c7022d133c97631e8c32995e4b69346b53d7444bbd587eb";
}
