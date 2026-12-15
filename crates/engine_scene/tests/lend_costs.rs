//! What one agent edit costs Studio's UI thread when Studio hosts the shared session (ADR-0014
//! Phase 2, measurement S0): an agent's `transaction_apply` stages the whole map on a copy, and
//! a drag frame edits it in place. Ignored; run with
//! `cargo test --release -p engine_scene --test lend_costs -- --ignored --nocapture`.
#![cfg(not(target_family = "wasm"))]
use engine_scene::{
    ComponentRegistry, PrefabRegistry, SceneDocument, UndoStack,
    command_bus::{SceneEdit, SceneTransaction},
};
use glam::IVec2;
use std::time::Instant;

const MIB: u64 = 1024 * 1024;

/// A map whose saved text is at least `bytes` long: its Ground layer painted in a square.
fn map_of(bytes: u64) -> (SceneDocument, u64) {
    let mut side: i32 = 64;
    loop {
        let mut doc = SceneDocument::new_template("Large", 16);
        let layer = doc.layer_mut("Ground").unwrap();
        for y in 0..side {
            for x in 0..side {
                layer
                    .set_tile(IVec2::new(x, y), 1 + (x ^ y).rem_euclid(9))
                    .unwrap();
            }
        }
        let len = u64::try_from(doc.to_json_pretty().unwrap().len()).unwrap();
        if len >= bytes {
            return (doc, len);
        }
        // The text grows with the painted area: scale the side by the square root of what is
        // missing, a tenth more, and try again.
        let wider = u64::try_from(side).unwrap() * (bytes * 121 / len).isqrt() / 10;
        side = i32::try_from(wider).unwrap().max(side + 16);
    }
}

/// The 50th and 95th percentiles of `samples` microseconds.
fn percentiles(mut samples: Vec<u64>) -> (u64, u64) {
    samples.sort_unstable();
    let at = |q: usize| samples[(samples.len() - 1) * q / 100];
    (at(50), at(95))
}

#[test]
#[ignore = "a measurement, not a check; see the module docs"]
fn agent_transaction_and_drag_frame_costs_by_map_size() {
    let (registry, prefabs) = (ComponentRegistry::new(), PrefabRegistry::new());
    const RUNS: u32 = 21;
    for mib in [1_u64, 8, 32] {
        let (mut doc, len) = map_of(mib * MIB);
        let mut history = UndoStack::new();
        let mut transaction = Vec::new();
        let mut frame = Vec::new();
        for i in 0..RUNS {
            let edits = [SceneEdit::Paint {
                layer: "Ground".into(),
                cell: [-1, i32::try_from(i).unwrap()],
                tile: 3,
            }];
            let t = SceneTransaction {
                expected_revision: history.revision(),
                label: "Paint",
                edits: &edits,
            };
            let start = Instant::now();
            t.run(&mut doc, &mut history, &registry, &prefabs, false)
                .unwrap();
            transaction.push(u64::try_from(start.elapsed().as_micros()).unwrap());

            let edit = SceneEdit::Paint {
                layer: "Ground".into(),
                cell: [-2, i32::try_from(i).unwrap()],
                tile: 4,
            };
            let start = Instant::now();
            edit.execute(&mut history, &mut doc, &registry, &prefabs, Some(7))
                .unwrap();
            frame.push(u64::try_from(start.elapsed().as_micros()).unwrap());
        }
        let (t50, t95) = percentiles(transaction);
        let (f50, f95) = percentiles(frame);
        println!(
            "map {len} bytes: agent transaction p50 {t50} us p95 {t95} us; drag frame p50 {f50} us p95 {f95} us ({RUNS} runs)"
        );
    }
}
