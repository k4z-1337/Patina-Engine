//! A journey's slot lives only inside its own temporary directory. A freshly opened
//! Play world restores game-owned state from an ordinary checksummed engine_save archive.
use super::{StudioState, live};
use engine_core::Transform;
use engine_ecs::physics2d::{Character2d, CharacterCarry};
use engine_playtest::journey::issue;
use engine_save::{
    LoadOutcome, Migrations, NativeSlots, SaveArchive, SaveHeader, SaveSlot, StorageBackend,
    WorldSnapshot,
};
use engine_scene::SceneEntityId;
use engine_scene::starter::platformer::Checkpoint;
use engine_script::RuntimeCheckpoint;
use serde::{Deserialize, Serialize};
use serde_json::Value;
use std::{collections::BTreeMap, path::Path};

const GAME: &str = "patina.journey";
const VERSION: u32 = 3;

fn migrations() -> Result<Migrations, engine_save::SaveError> {
    let mut steps = Migrations::new(GAME, VERSION);
    steps.register(1, |world| {
        // v1 had no jumping controller. Its absent field is also the canonical
        // encoding of a v2 walk-only world, preserving its existing digest.
        if world.state.get("platformer").is_some() {
            return Err("unexpected platformer state in a version 1 Play slot".into());
        }
        Ok(())
    })?;
    steps.register(2, |world| {
        // Older diamond walks restarted on the snapped grid. Accept only
        // that representation. A v2 platformer already owns its carry.
        if world.state.get("character_carry").is_some() {
            return Err("unexpected character carry in a version 2 Play slot".into());
        }
        Ok(())
    })?;
    Ok(steps)
}

#[test]
fn old_slots_upgrade_without_changing_the_world_or_source_bytes() {
    // The runner owns temporary slots, so these are constructed payloads.
    for (version, payload) in [
        (
            1,
            include_str!("../../../../testdata/upgrade/constructed/journey-slot-v1.json"),
        ),
        (
            2,
            include_str!("../../../../testdata/upgrade/constructed/journey-slot-v2.json"),
        ),
    ] {
        let mut old = SaveArchive {
            header: SaveHeader {
                game_id: GAME.into(),
                game_version: "0.1.0".into(),
                schema_version: version,
                label: "Journey".into(),
                saved_unix_seconds: 0,
            },
            world: WorldSnapshot {
                ticks: 0,
                active_area: "scenes/main.scene.json".into(),
                state: serde_json::from_str(payload).unwrap(),
                areas: Default::default(),
            },
            thumbnail: None,
        };
        let bytes = old.encode().unwrap();
        let steps = migrations().unwrap();
        let upgraded = steps.load(&bytes).unwrap();
        let decoded: State = serde_json::from_value(upgraded.world.state.clone()).unwrap();
        assert_eq!(decoded.player, 4_294_967_297);
        assert_eq!(decoded.platformer.is_some(), version == 2);
        assert!(decoded.character_carry.is_none());
        assert_eq!(serde_json::to_value(decoded).unwrap(), old.world.state);
        assert_eq!(upgraded.header.schema_version, VERSION);
        assert_eq!(
            upgraded.world.digest().unwrap(),
            old.world.digest().unwrap()
        );
        assert_eq!(steps.load(&upgraded.encode().unwrap()).unwrap(), upgraded);
        assert_eq!(SaveArchive::decode(&bytes).unwrap(), old);
        old.header.schema_version = VERSION + 1;
        assert!(steps.load(&old.encode().unwrap()).is_err());
        old.header.schema_version = version;
        old.world.state["character_carry"] = serde_json::json!(Character2d::default().carry());
        assert!(steps.load(&old.encode().unwrap()).is_err());
    }
}

pub(super) fn failure(reason: impl std::fmt::Display) -> Value {
    issue(
        "journey_restore",
        "journey.slot",
        "a matching primary Play snapshot",
        reason.to_string(),
        "Use the same saved scene, scripts and actor set. Check temporary storage and try again.",
    )
}

// Float bits preserve sub-pixel movement and signed zero across JSON round trips.
#[derive(Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct Pose {
    position: [u32; 3],
    rotation: [u32; 4],
    scale: [u32; 3],
}

impl From<&Transform> for Pose {
    fn from(t: &Transform) -> Self {
        Self {
            position: t.position.to_array().map(f32::to_bits),
            rotation: t.rotation.to_array().map(f32::to_bits),
            scale: t.scale.to_array().map(f32::to_bits),
        }
    }
}

#[derive(Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct State {
    content_digest: String,
    player: u64,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    platformer: Option<Checkpoint>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    character_carry: Option<CharacterCarry>,
    actors: BTreeMap<u64, Pose>,
    patrols: BTreeMap<u64, [u32; 3]>,
    script: RuntimeCheckpoint,
    script_tick: u64,
    next_intent: u64,
    elapsed: u32,
    fixed_accumulator: u32,
    rig_accumulator: u32,
    active_interaction: Option<(String, String)>,
    dialogue: Option<(String, String)>,
    camera: [u32; 2],
}

impl StudioState {
    fn journey_snapshot(&self, scene: &str, content: &str) -> Result<WorldSnapshot, Value> {
        let pie = live(self)?;
        let player = pie
            .session
            .map
            .ecs_to_scene
            .get(&pie.player_entity)
            .ok_or_else(|| failure("missing player"))?
            .0;
        let mut actors = BTreeMap::new();
        for (&id, &e) in &pie.session.map.scene_to_ecs {
            if let Ok(t) = pie.session.world().get::<&Transform>(e) {
                actors.insert(id.0, Pose::from(&*t));
            }
        }
        let platformer = Checkpoint::capture(pie.session.world(), pie.player_entity);
        // The pose alone loses the fraction of a collision-grid unit left
        // over from diagonal steps. Jump checkpoints already include it.
        let character_carry = if platformer.is_none() {
            pie.session
                .world()
                .get::<&Character2d>(pie.player_entity)
                .ok()
                .map(|body| body.carry())
                .filter(|carry| *carry != Character2d::default().carry())
        } else {
            None
        };
        let state = State {
            content_digest: content.to_owned(),
            player,
            platformer,
            character_carry,
            actors,
            patrols: pie.patrol_checkpoint(),
            script: pie.script_runtime.checkpoint(),
            script_tick: pie.script_tick,
            next_intent: pie.next_intent_seq,
            elapsed: pie.elapsed_secs.to_bits(),
            fixed_accumulator: pie.fixed_tick_accum.to_bits(),
            rig_accumulator: pie.rig_accum.to_bits(),
            active_interaction: pie.active_interaction.clone(),
            dialogue: pie.scripted_dialogue.clone(),
            camera: self.camera_center().to_array().map(f32::to_bits),
        };
        Ok(WorldSnapshot {
            ticks: pie.world_tick,
            active_area: scene.to_owned(),
            state: serde_json::to_value(state).map_err(failure)?,
            areas: Default::default(),
        })
    }

    pub(super) fn save_journey(
        &self,
        directory: &Path,
        scene: &str,
        content: &str,
    ) -> Result<String, Value> {
        let slot = SaveSlot::new("journey").map_err(failure)?;
        let storage = NativeSlots::open(directory).map_err(failure)?;
        let observed = pollster::block_on(storage.read(&slot)).map_err(failure)?;
        let world = self.journey_snapshot(scene, content)?;
        let digest = world.digest().map_err(failure)?;
        let archive = SaveArchive {
            header: SaveHeader {
                game_id: GAME.into(),
                game_version: env!("CARGO_PKG_VERSION").into(),
                schema_version: VERSION,
                label: "Journey".into(),
                saved_unix_seconds: 0,
            },
            world,
            thumbnail: None,
        };
        pollster::block_on(storage.save(&slot, &observed, &archive)).map_err(failure)?;
        Ok(digest)
    }

    pub(super) fn restore_journey(
        &mut self,
        directory: &Path,
        scene: &str,
        content: &str,
        expected: &str,
    ) -> Result<(), Value> {
        let slot = SaveSlot::new("journey").map_err(failure)?;
        let storage = NativeSlots::open(directory).map_err(failure)?;
        let copies = pollster::block_on(storage.read(&slot)).map_err(failure)?;
        let LoadOutcome::Primary(archive) = copies
            .load(&migrations().map_err(failure)?)
            .map_err(failure)?
        else {
            return Err(failure("missing or damaged primary"));
        };
        let snapshot = archive.world;
        if snapshot.active_area != scene || snapshot.digest().map_err(failure)? != expected {
            return Err(failure("saved world digest or scene differs"));
        }
        let state: State = serde_json::from_value(snapshot.state).map_err(failure)?;
        let pie = self.pie.as_mut().ok_or_else(|| failure("Play is closed"))?;
        if state.content_digest != content
            || pie.session.map.ecs_to_scene.get(&pie.player_entity)
                != Some(&SceneEntityId(state.player))
        {
            return Err(failure("the saved project or player differs"));
        }
        // Only the freshly constructed isolated fork is changed. Any error discards it.
        pie.script_runtime.restore(state.script).map_err(failure)?;
        pie.restore_journey_patrols(&state.patrols)
            .map_err(failure)?;
        for (id, pose) in state.actors {
            let &actor = pie
                .session
                .map
                .scene_to_ecs
                .get(&SceneEntityId(id))
                .ok_or_else(|| failure(format!("missing actor {id}")))?;
            let mut t = pie
                .session
                .world()
                .get::<&mut Transform>(actor)
                .map_err(failure)?;
            t.position = glam::Vec3::from_array(pose.position.map(f32::from_bits));
            t.rotation = glam::Quat::from_array(pose.rotation.map(f32::from_bits));
            t.scale = glam::Vec3::from_array(pose.scale.map(f32::from_bits));
        }
        if let Some(checkpoint) = state.platformer {
            if state.character_carry.is_some() {
                return Err(failure("duplicate character carry in the Play slot"));
            }
            checkpoint
                .restore(pie.session.world_mut(), pie.player_entity)
                .map_err(failure)?;
        } else if let Some(carry) = state.character_carry {
            let body = Character2d::from_carry(carry)
                .ok_or_else(|| failure("invalid subpixel carry in the Play slot"))?;
            pie.session
                .world_mut()
                .insert_one(pie.player_entity, body)
                .map_err(failure)?;
        }
        pie.world_tick = snapshot.ticks;
        pie.script_tick = state.script_tick;
        pie.next_intent_seq = state.next_intent;
        pie.elapsed_secs = f32::from_bits(state.elapsed);
        pie.fixed_tick_accum = f32::from_bits(state.fixed_accumulator);
        pie.rig_accum = f32::from_bits(state.rig_accumulator);
        pie.active_interaction = state.active_interaction;
        pie.scripted_dialogue = state.dialogue;
        self.set_camera_center(glam::Vec2::from_array(state.camera.map(f32::from_bits)))
            .map_err(|e| failure(format!("{e:?}")))?;
        if self
            .journey_snapshot(scene, content)?
            .digest()
            .map_err(failure)?
            != expected
        {
            return Err(failure("world differs after restoration"));
        }
        Ok(())
    }
}
