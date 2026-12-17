//! Animated tiles from tileset `customData`.
//!
//! LDtk has no native animated-tile field, so a tile's custom data string carries a small JSON
//! object. With the default [`TileAnimationSchema`]:
//!
//! ```json
//! {"anim": {"frames": [16, 17, 18, 19], "fps": 6}}
//! {"anim": {"frames": [16, 17], "fps": 2, "sync": true}}
//! ```
//!
//! - `frames`: tile ids of the same tileset, played in order and looping.
//! - `fps`: frames per second; each frame lasts `round(fixed_hz / fps)` whole fixed ticks (at
//!   least one), like sprite frames.
//! - `sync` (optional, default `false`): when `true` every placed copy animates in phase;
//!   otherwise each copy starts at a phase hashed from its world cell, so large water areas do
//!   not pulse in lockstep.
//!
//! Every key name is configurable, and the object may sit next to other game data in the same
//! custom data string (unknown keys are ignored).

use serde_json::Value;

/// Key names of the animated-tile object inside tile custom data.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct TileAnimationSchema {
    /// Object holding the animation (default `"anim"`).
    pub root_key: String,
    /// Array of frame tile ids (default `"frames"`).
    pub frames_key: String,
    /// Frames per second (default `"fps"`).
    pub fps_key: String,
    /// Optional boolean disabling the per-tile random phase (default `"sync"`).
    pub sync_key: String,
}

impl Default for TileAnimationSchema {
    fn default() -> Self {
        Self {
            root_key: "anim".to_owned(),
            frames_key: "frames".to_owned(),
            fps_key: "fps".to_owned(),
            sync_key: "sync".to_owned(),
        }
    }
}

/// A tile animation read from custom data.
#[derive(Debug, Clone, PartialEq)]
pub struct TileAnimation {
    /// Frame tile ids.
    pub frames: Vec<i32>,
    /// Frames per second (`> 0`).
    pub fps: f32,
    /// All copies in phase.
    pub sync: bool,
}

// Keep both public tilemap paths for the rule shared with palette strips.
pub use engine_render::palette::whole_ticks_per_frame;

impl TileAnimation {
    /// Whole fixed ticks per frame at `fixed_hz`.
    pub fn ticks_per_frame(&self, fixed_hz: f32) -> u32 {
        whole_ticks_per_frame(self.fps, fixed_hz)
    }

    /// Index into `frames` at fixed tick `tick`, offset by `phase_hash` (ignored when synced).
    pub fn frame_at(&self, tick: u64, fixed_hz: f32, phase_hash: u32) -> usize {
        let n = self.frames.len().max(1) as u64;
        let per_frame = u64::from(self.ticks_per_frame(fixed_hz));
        let phase = if self.sync {
            0
        } else {
            u64::from(phase_hash) % (n * per_frame)
        };
        (((tick + phase) / per_frame) % n) as usize
    }
}

impl TileAnimationSchema {
    /// Reads an animation from a custom data string; `None` when the string is not a JSON
    /// object with a valid animation under [`root_key`](Self::root_key).
    pub fn parse(&self, custom_data: &str) -> Option<TileAnimation> {
        let value: Value = serde_json::from_str(custom_data).ok()?;
        let anim = value.get(&self.root_key)?;
        let frames: Vec<i32> = anim
            .get(&self.frames_key)?
            .as_array()?
            .iter()
            .map(|v| v.as_i64().and_then(|i| i32::try_from(i).ok()))
            .collect::<Option<_>>()?;
        let fps = anim.get(&self.fps_key)?.as_f64()? as f32;
        if frames.is_empty() || !(fps.is_finite() && fps > 0.0) {
            return None;
        }
        let sync = anim
            .get(&self.sync_key)
            .and_then(Value::as_bool)
            .unwrap_or(false);
        Some(TileAnimation { frames, fps, sync })
    }
}

/// Deterministic hash of a world cell (and a per-layer `salt`) for animation phases.
pub fn tile_phase_hash(cell_x: i32, cell_y: i32, salt: u32) -> u32 {
    let mut h = (cell_x as u32).wrapping_mul(0x9E37_79B1)
        ^ (cell_y as u32).wrapping_mul(0x85EB_CA77)
        ^ salt.wrapping_mul(0xC2B2_AE3D);
    h ^= h >> 15;
    h = h.wrapping_mul(0x2C1B_3C6D);
    h ^= h >> 12;
    h = h.wrapping_mul(0x297A_2D39);
    h ^= h >> 15;
    h
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_the_default_and_custom_schemas() {
        let schema = TileAnimationSchema::default();
        let anim = schema
            .parse(r#"{"anim": {"frames": [4, 5, 6, 7], "fps": 10}, "solid": false}"#)
            .unwrap();
        assert_eq!(anim.frames, vec![4, 5, 6, 7]);
        assert_eq!((anim.fps, anim.sync), (10.0, false));
        assert!(schema.parse(r#"{"solid": true}"#).is_none());
        assert!(schema.parse("not json").is_none());
        assert!(
            schema
                .parse(r#"{"anim": {"frames": [], "fps": 3}}"#)
                .is_none()
        );
        assert!(
            schema
                .parse(r#"{"anim": {"frames": [1], "fps": 0}}"#)
                .is_none()
        );

        let custom = TileAnimationSchema {
            root_key: "a".into(),
            frames_key: "ids".into(),
            fps_key: "rate".into(),
            sync_key: "lockstep".into(),
        };
        let anim = custom
            .parse(r#"{"a": {"ids": [1, 2], "rate": 4, "lockstep": true}}"#)
            .unwrap();
        assert_eq!((anim.frames.len(), anim.fps, anim.sync), (2, 4.0, true));
    }

    #[test]
    fn frames_advance_on_whole_ticks_with_a_hashed_phase() {
        let anim = TileAnimation {
            frames: vec![4, 5, 6, 7],
            fps: 10.0,
            sync: false,
        };
        assert_eq!(anim.ticks_per_frame(60.0), 6);
        let frames: Vec<usize> = (0..24).map(|t| anim.frame_at(t, 60.0, 0)).collect();
        assert_eq!(&frames[..7], &[0, 0, 0, 0, 0, 0, 1]);
        assert_eq!(frames[23], 3);
        // A phase of 13 ticks starts two frames and one tick in.
        assert_eq!(anim.frame_at(0, 60.0, 13), 2);
        assert_eq!(anim.frame_at(5, 60.0, 13), 3);
        // Synced tiles ignore the phase.
        let synced = TileAnimation { sync: true, ..anim };
        assert_eq!(synced.frame_at(0, 60.0, 13), 0);
    }

    #[test]
    fn phase_hash_is_deterministic_and_spread() {
        assert_eq!(tile_phase_hash(3, -7, 1), tile_phase_hash(3, -7, 1));
        let phases: std::collections::HashSet<u32> = (-8..8)
            .flat_map(|x| (-8..8).map(move |y| tile_phase_hash(x, y, 0) % 24))
            .collect();
        // 256 cells cover nearly every one of 24 phases.
        assert!(phases.len() >= 20, "{}", phases.len());
        assert_ne!(tile_phase_hash(1, 0, 0), tile_phase_hash(0, 1, 0));
    }
}
