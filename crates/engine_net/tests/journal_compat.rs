//! SHA-256 of the complete exported JSON, captured on 0e40730 before journal recovery.
#![forbid(unsafe_code)]

use engine_core::digest::sha256_hex;
use engine_net::{
    BuiltInMoveSim, DedicatedServerHost, InterestScope, Net, NetReplayJournal, ReplayEvent,
    ReplicatedId, ReplicatedState2d, memory_pair, verify_and_bisect_replay,
};

fn record_health_edit(entities: u32, version: u16) -> String {
    let mut sim = BuiltInMoveSim::new(128.0, 64);
    for id in 1..=entities {
        sim.replication_mut()
            .upsert_entity(ReplicatedState2d::from_pixels(
                ReplicatedId(id),
                [8.0, 24.0],
                [0.0, 0.0],
                100,
                0,
                None,
                InterestScope::SpatialPublic,
            ));
    }
    let mut host = DedicatedServerHost::with_sim("compat", Net::coop().dedicated(), sim);
    let (mut server, _client) = memory_pair("compat");
    host.step(&mut server, 16);
    host.edit_sim(|sim| {
        let target = sim.replication_mut().entity_mut(ReplicatedId(1)).unwrap();
        target.health = 87;
    });
    host.step(&mut server, 32);
    host.step(&mut server, 48);
    assert_eq!(host.journal_error(), None);
    assert_eq!(host.journal_restarts(), 0);

    let json = host.journal.to_json_string().unwrap();
    let loaded = NetReplayJournal::from_json_str(&json).unwrap();
    assert_eq!(loaded.format_version, version);
    assert_eq!(loaded.frames.len(), 3);
    assert!(matches!(
        (version, loaded.frames[1].events.as_slice()),
        (3, [ReplayEvent::Restore { .. }]) | (4, [ReplayEvent::Patch { .. }])
    ));
    assert_eq!(loaded.to_json_string().unwrap(), json);
    let replay = verify_and_bisect_replay(&loaded);
    assert!(replay.verified && replay.ticks_verified == 3, "{replay:?}");
    let digest = sha256_hex(json.as_bytes());
    eprintln!("v{version} bytes={} sha256={digest}", json.len());
    digest
}

#[test]
fn v3_full_restore_export_bytes() {
    // A one-entity checkpoint is smaller than a single patch run with its header.
    assert_eq!(
        record_health_edit(1, 3),
        "49d6bf0d62bd4aea87ba35c4febb72d1db025e9c3c24d7cfa8451b4b9165b270"
    );
}

#[test]
fn v4_sparse_patch_export_bytes() {
    // The same health change in a larger world fits the ordinary sparse encoding.
    assert_eq!(
        record_health_edit(4, 4),
        "7ac0133ea95560c2028783b28671006461c8f978483df3ad719621f2ed94bd7d"
    );
}
