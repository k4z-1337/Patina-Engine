//! Named camera shakes for a host that moves its own camera, such as Studio's Play and the
//! exported scene player, with the rig's own kicks, rumbles, start limit, cap and hold.
//!
//! A [`ShakeProfile`] names shakes as data (the scene property `camera_shakes`); a script plays
//! one by name (`patina.camera_shake`). [`ScreenShake`] runs them on the host's tick clock and
//! returns a whole-quantum offset to add to the camera. It is presentation only: nothing reads
//! the offset back into simulation.
use crate::{
    CameraRigConfig, KickEvent, KickPreset, MAX_KICK_LEN, MIN_KICK_HOLD_TICKS,
    MIN_RUMBLE_STEP_TICKS, RumbleEvent, RumblePreset, ShakeConfig, ShakeLevel,
    shake::{ShakeOutcome, ShakeState, StartGate},
};
use glam::{IVec2, Vec2};
use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;

/// Most named shakes in one profile.
pub const MAX_NAMED_SHAKES: usize = 32;
/// Longest shake name, in bytes.
pub const MAX_SHAKE_NAME_BYTES: usize = 64;
/// Largest rumble offset per axis, in world px.
pub const MAX_RUMBLE_OFFSET_PX: f32 = 64.0;
/// Largest rumble trauma exponent.
pub const MAX_RUMBLE_EXPONENT: u8 = 4;

/// One named shake.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case", deny_unknown_fields)]
pub enum NamedShake {
    /// Authored whole-quantum offsets, each held `hold_ticks`.
    Kick {
        /// X offsets in quanta (at most [`MAX_KICK_LEN`]).
        #[serde(default)]
        x: Vec<i8>,
        /// Y offsets in quanta (at most [`MAX_KICK_LEN`]).
        #[serde(default)]
        y: Vec<i8>,
        /// Ticks each offset is held (at least [`MIN_KICK_HOLD_TICKS`]).
        hold_ticks: u8,
    },
    /// Noise that decays from `trauma` to nothing.
    Rumble {
        /// Starting trauma, in `(0, 1]`.
        trauma: f32,
        /// Per-axis largest offset in world px, in `[0, MAX_RUMBLE_OFFSET_PX]`.
        max_offset_px: [f32; 2],
        /// Trauma lost per tick, in `(0, 1]`.
        decay_per_tick: f32,
        /// Ticks per noise knot (at least [`MIN_RUMBLE_STEP_TICKS`]).
        step_ticks: u8,
        /// Integer trauma exponent, at most [`MAX_RUMBLE_EXPONENT`].
        #[serde(default = "one")]
        exponent: u8,
    },
}

fn one() -> u8 {
    1
}

impl NamedShake {
    /// Why this shake cannot be played as written: values are refused, never clamped.
    ///
    /// # Errors
    /// The first field out of range, naming it, what it is and what is allowed.
    pub fn check(&self) -> Result<(), String> {
        match self {
            Self::Kick { x, y, hold_ticks } => {
                for (axis, v) in [("x", x), ("y", y)] {
                    if v.len() > MAX_KICK_LEN {
                        return Err(format!(
                            "{axis} has {} offsets; expected at most {MAX_KICK_LEN}",
                            v.len()
                        ));
                    }
                }
                if x.is_empty() && y.is_empty() {
                    return Err("x and y are both empty; expected at least one offset".to_owned());
                }
                if *hold_ticks < MIN_KICK_HOLD_TICKS {
                    return Err(format!(
                        "hold_ticks is {hold_ticks}; expected at least {MIN_KICK_HOLD_TICKS}"
                    ));
                }
            }
            Self::Rumble {
                trauma,
                max_offset_px,
                decay_per_tick,
                step_ticks,
                exponent,
            } => {
                let unit = |name: &str, v: f32| {
                    if v.is_finite() && v > 0.0 && v <= 1.0 {
                        Ok(())
                    } else {
                        Err(format!("{name} is {v}; expected more than 0 and at most 1"))
                    }
                };
                unit("trauma", *trauma)?;
                unit("decay_per_tick", *decay_per_tick)?;
                for v in max_offset_px {
                    if !(v.is_finite() && (0.0..=MAX_RUMBLE_OFFSET_PX).contains(v)) {
                        return Err(format!(
                            "max_offset_px has {v}; expected 0 to {MAX_RUMBLE_OFFSET_PX}"
                        ));
                    }
                }
                if max_offset_px.iter().all(|v| *v == 0.0) {
                    return Err("max_offset_px is [0, 0]; expected a nonzero offset".to_owned());
                }
                if *step_ticks < MIN_RUMBLE_STEP_TICKS {
                    return Err(format!(
                        "step_ticks is {step_ticks}; expected at least {MIN_RUMBLE_STEP_TICKS}"
                    ));
                }
                if *exponent > MAX_RUMBLE_EXPONENT {
                    return Err(format!(
                        "exponent is {exponent}; expected at most {MAX_RUMBLE_EXPONENT}"
                    ));
                }
            }
        }
        Ok(())
    }
}

/// Shakes by name.
#[derive(Debug, Clone, PartialEq, Default, Serialize, Deserialize)]
#[serde(transparent)]
pub struct ShakeProfile(pub BTreeMap<String, NamedShake>);

impl ShakeProfile {
    /// Why this profile cannot be played as written.
    ///
    /// # Errors
    /// Too many shakes, an empty or overlong name, or the first shake [`NamedShake::check`]
    /// refuses, named.
    pub fn check(&self) -> Result<(), String> {
        if self.0.len() > MAX_NAMED_SHAKES {
            return Err(format!(
                "{} shakes; expected at most {MAX_NAMED_SHAKES}",
                self.0.len()
            ));
        }
        for (name, shake) in &self.0 {
            if name.trim().is_empty() || name.len() > MAX_SHAKE_NAME_BYTES {
                return Err(format!(
                    "shake name {name:?} is empty or longer than {MAX_SHAKE_NAME_BYTES} bytes"
                ));
            }
            shake.check().map_err(|e| format!("shake {name:?}: {e}"))?;
        }
        Ok(())
    }

    /// The shake called `name`.
    #[must_use]
    pub fn get(&self, name: &str) -> Option<&NamedShake> {
        self.0.get(name)
    }
}

/// What became of a shake request.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ShakeStart {
    /// It plays as a new source.
    Started,
    /// The start limit or the source cap merged it into a playing shake of its kind.
    Merged,
    /// Nothing of its kind was playing to merge into, so it does nothing.
    Dropped,
}

impl ShakeStart {
    /// `started`, `merged` or `dropped`.
    #[must_use]
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Started => "started",
            Self::Merged => "merged",
            Self::Dropped => "dropped",
        }
    }
}

/// Shakes playing on one camera, without a rig.
#[derive(Debug, Clone)]
pub struct ScreenShake {
    state: ShakeState,
    config: ShakeConfig,
    ticks_per_s: u64,
    next_id: u32,
    /// The last tick evaluated and its offset in quanta.
    last: Option<(u64, IVec2)>,
}

impl ScreenShake {
    /// Shakes with the rig's `config` limits (sanitized as the rig sanitizes them), on a clock
    /// of `ticks_per_s` ticks per second (at least 1).
    #[must_use]
    pub fn new(config: ShakeConfig, ticks_per_s: u32) -> Self {
        let config = CameraRigConfig {
            shake: config,
            ..CameraRigConfig::default()
        }
        .sanitized()
        .shake;
        Self {
            state: ShakeState::default(),
            config,
            ticks_per_s: u64::from(ticks_per_s.max(1)),
            next_id: 0,
            last: None,
        }
    }

    /// Start `shake` on `tick`. A rumble's noise comes from `seed` (data, such as a cue's
    /// delivery ID). Values are sanitized as the rig sanitizes them; check a profile first to
    /// refuse them instead.
    pub fn start(&mut self, shake: &NamedShake, tick: u64, seed: u64) -> ShakeStart {
        let gate = StartGate {
            tick,
            max_starts: self.config.max_starts_per_s,
            ticks_per_s: self.ticks_per_s,
        };
        let id = self.next_id;
        self.next_id = self.next_id.wrapping_add(1);
        let outcome = match shake {
            NamedShake::Kick { x, y, hold_ticks } => self.state.kick(
                KickEvent {
                    preset: KickPreset {
                        x: x.clone(),
                        y: y.clone(),
                        hold_ticks: *hold_ticks,
                    },
                    mirror_x: false,
                },
                id,
                &gate,
            ),
            NamedShake::Rumble {
                trauma,
                max_offset_px,
                decay_per_tick,
                step_ticks,
                exponent,
            } => self.state.rumble(
                RumbleEvent {
                    preset: RumblePreset {
                        max_offset_px: Vec2::from(*max_offset_px),
                        decay_per_tick: *decay_per_tick,
                        bias: Vec2::ONE,
                        step_ticks: *step_ticks,
                        exponent: *exponent,
                    },
                    trauma: *trauma,
                    seed,
                },
                id,
                &gate,
            ),
        };
        match outcome {
            ShakeOutcome::Started => ShakeStart::Started,
            ShakeOutcome::Merged => ShakeStart::Merged,
            ShakeOutcome::Dropped => ShakeStart::Dropped,
        }
    }

    /// The camera offset at `tick`, in world px: whole quanta, capped and held as the rig does.
    /// Ticks never go back; asking again on the same tick gives the same offset.
    pub fn offset(&mut self, tick: u64, level: ShakeLevel) -> Vec2 {
        let quanta = match self.last {
            Some((t, q)) if t == tick => q,
            _ => {
                let q = if level == ShakeLevel::Off {
                    self.state.clear();
                    IVec2::ZERO
                } else {
                    self.state
                        .evaluate(tick, level, self.config.quantum_px, self.config.cap_px)
                };
                self.last = Some((tick, q));
                q
            }
        };
        quanta.as_vec2() * self.config.quantum_px
    }

    /// No shake is playing.
    #[must_use]
    pub fn is_still(&self) -> bool {
        self.state.source_count() == 0 && self.last.is_none_or(|(_, q)| q == IVec2::ZERO)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn kick(x: &[i8], hold_ticks: u8) -> NamedShake {
        NamedShake::Kick {
            x: x.to_vec(),
            y: Vec::new(),
            hold_ticks,
        }
    }

    fn tremor() -> NamedShake {
        NamedShake::Rumble {
            trauma: 1.0,
            max_offset_px: [3.0, 2.0],
            decay_per_tick: 0.05,
            step_ticks: 4,
            exponent: 1,
        }
    }

    #[test]
    fn a_kick_plays_its_offsets_and_ends() {
        let mut shake = ScreenShake::new(ShakeConfig::default(), 20);
        assert_eq!(shake.start(&kick(&[3, -2], 2), 10, 0), ShakeStart::Started);
        let xs: Vec<f32> = (10..16)
            .map(|t| shake.offset(t, ShakeLevel::Full).x)
            .collect();
        assert_eq!(xs, [3.0, 3.0, -2.0, -2.0, 0.0, 0.0]);
        assert!(shake.is_still());
        // The same tick again gives the same offset.
        assert_eq!(shake.offset(15, ShakeLevel::Full), Vec2::ZERO);
    }

    #[test]
    fn a_rumble_stays_inside_the_cap_and_repeats_from_its_seed() {
        let run = |seed| {
            let mut shake = ScreenShake::new(ShakeConfig::default(), 20);
            assert_eq!(shake.start(&tremor(), 0, seed), ShakeStart::Started);
            (0..40)
                .map(|t| shake.offset(t, ShakeLevel::Full))
                .collect::<Vec<_>>()
        };
        let a = run(7);
        assert_eq!(a, run(7));
        assert_ne!(a, run(8));
        assert!(a.iter().any(|v| *v != Vec2::ZERO));
        assert!(a.iter().all(|v| v.x.abs() <= 4.0 && v.y.abs() <= 4.0));
        // Trauma 1 decays by 0.05 a tick, so it is still after 20 ticks.
        assert!(a[20..].iter().all(|v| *v == Vec2::ZERO));
    }

    #[test]
    fn off_shows_nothing_and_the_start_limit_merges() {
        let mut shake = ScreenShake::new(ShakeConfig::default(), 20);
        shake.start(&kick(&[4], 8), 0, 0);
        assert_eq!(shake.offset(0, ShakeLevel::Off), Vec2::ZERO);
        // Three starts a second by default: the fourth within 20 ticks merges.
        let mut shake = ScreenShake::new(ShakeConfig::default(), 20);
        let outcomes: Vec<ShakeStart> = (0..4).map(|t| shake.start(&kick(&[1], 8), t, 0)).collect();
        assert_eq!(
            outcomes,
            [
                ShakeStart::Started,
                ShakeStart::Started,
                ShakeStart::Started,
                ShakeStart::Merged
            ]
        );
    }

    #[test]
    fn a_profile_refuses_values_it_would_clamp() {
        let refused = |shake: NamedShake| {
            ShakeProfile(BTreeMap::from([("s".to_owned(), shake)]))
                .check()
                .unwrap_err()
        };
        assert!(refused(kick(&[1], 1)).contains("hold_ticks is 1; expected at least 2"));
        assert!(refused(kick(&[], 2)).contains("both empty"));
        assert!(refused(kick(&[1; 17], 2)).contains("x has 17 offsets"));
        let rumble = |trauma, offset: [f32; 2], step_ticks| NamedShake::Rumble {
            trauma,
            max_offset_px: offset,
            decay_per_tick: 0.1,
            step_ticks,
            exponent: 1,
        };
        assert!(refused(rumble(0.0, [1.0, 1.0], 4)).contains("trauma is 0"));
        assert!(refused(rumble(f32::NAN, [1.0, 1.0], 4)).contains("trauma is NaN"));
        assert!(refused(rumble(1.0, [0.0, 0.0], 4)).contains("nonzero"));
        assert!(refused(rumble(1.0, [65.0, 1.0], 4)).contains("max_offset_px has 65"));
        assert!(refused(rumble(1.0, [1.0, 1.0], 3)).contains("step_ticks is 3"));
        let named = |name: &str| {
            ShakeProfile(BTreeMap::from([(name.to_owned(), tremor())]))
                .check()
                .map_err(|e| e.contains("empty or longer"))
        };
        assert_eq!(named(" "), Err(true));
        assert_eq!(named(&"n".repeat(65)), Err(true));
        assert_eq!(named("tremor"), Ok(()));
        let many = ShakeProfile((0..33).map(|i| (format!("s{i}"), tremor())).collect());
        assert!(many.check().unwrap_err().contains("33 shakes"));
    }

    #[test]
    fn a_profile_reads_its_json_and_refuses_unknown_fields() {
        let profile: ShakeProfile = serde_json::from_str(
            r#"{"tremor":{"kind":"rumble","trauma":1,"max_offset_px":[3,2],"decay_per_tick":0.05,"step_ticks":4},
                "bump":{"kind":"kick","x":[2,-1],"hold_ticks":2}}"#,
        )
        .unwrap();
        assert_eq!(profile.get("tremor"), Some(&tremor()));
        assert_eq!(profile.get("bump"), Some(&kick(&[2, -1], 2)));
        let typo = serde_json::from_str::<ShakeProfile>(
            r#"{"bump":{"kind":"kick","x":[2],"hold_tick":2}}"#,
        );
        assert!(typo.unwrap_err().to_string().contains("hold_tick"));
    }
}
