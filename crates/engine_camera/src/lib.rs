#![forbid(unsafe_code)]
//! Deterministic, GPU-free and ECS-free camera rig (ADR-0009).
//!
//! `engine_camera` depends only on `glam`, `serde` and `libm`, so it builds for every engine
//! target including `wasm32-wasip1`, where CI replays its traces and compares them with the
//! native ones. `engine_render` adds the ECS adapter (`CameraRigPlugin`) and the
//! `ViewportLayout` zoom maths; games may also own a [`CameraRig`] directly.
//!
//! # Model
//!
//! One [`CameraRig::step`] per fixed tick computes, in order:
//!
//! ```text
//! commands ─► preference gates ─► zoom step (integer S' with D | S')
//! targets ─► focus (primary or weighted blend, screen point (X, Y − H)) ─► + lead (slew-limited)
//!         ─► dead zone ─► follow (Lock | critically damped spring, speed cap)
//!         ─► bounds limits (exact half extents; Spring state clamp) ─► top shot (cut/ease/spring)
//!         ─► soft band ─► quantize (rest snap | SubPixel | SceneTexel | WholePx; inward-rounded limits)
//!         ─► + shake (whole-quantum kicks and held rumbles, cap, R-HOLD + 0-room mirror / room clamp, centre-0 overrun) ─► CameraPose
//! ```
//!
//! The output [`CameraPose`] carries the raw `focus`, the clamped and quantized `look_at` in
//! (X, Y, H), its plane `center`, the integer `shake` and the zoom steps. A 2.5D renderer uses
//! [`CameraPose::position`] (`center + shake`) as `Camera2d.position`.
//!
//! # Determinism
//!
//! - Only `+ - * /`, `min`/`max`/`floor`/`ceil`/`round`/`sqrt` and `libm::expf` (spring
//!   coefficients, on configuration changes) are used; integer powers are repeated multiplies.
//! - No hash maps, no clocks, no random sources: rumble noise is an integer hash of
//!   `(seed, axis, knot)`.
//! - Non-finite inputs are rejected: a target is treated as absent; a shot with a non-finite
//!   point or offset is dropped (`RigStats::commands_dropped`); a cut to a non-finite focus is
//!   ignored; configuration and view fields are sanitized (also when a rig is read back with
//!   serde); an overflowing blend, follow or quantized centre holds the last focus or centre,
//!   so every field of a pose (and of an interpolated sample) is always finite.
//! - [`RecordedRig`] records non-finite values in a canonical finite form the rig treats the
//!   same way, so every recorded session can be saved as JSON lines and replayed.
//! - Traces compare quantized values ([`CameraTrace`]), identical across frame pacings,
//!   native targets and `wasm32-wasip1`.
//!
//! # Timing
//!
//! Commands are kept until due ([`StampedCommand::at_tick`]): unstamped commands apply at the
//! next step, stamped ones at the first step whose tick reaches the stamp. `Cut`,
//! `SetBounds { transition: Cut }` and `SetView` apply at once and re-evaluate the current
//! pose; once the rig has stepped, due queued `SetBounds`, `PushShot` and `ReleaseShot`
//! commands sent before them apply first, in insertion order. Before the first step the rig
//! has no motion preferences yet, so queued commands wait for that step (see
//! [`CameraRig::command`]).

mod bounds;
mod command;
mod config;
mod input;
mod lookahead;
pub mod num;
mod pose;
mod replay;
mod rig;
mod screen_shake;
mod shake;
mod shot;
mod trace;
mod zoom;

pub use command::{
    BoundsTransition, CameraCommand, EaseCurve, KickEvent, KickPreset, RumbleEvent, RumblePreset,
    Shot, ShotFocus, ShotHold, ShotId, ShotMove, ShotReduced, StampedCommand, ZoomMode,
    ZoomRequest, ZoomStop,
};
pub use config::{
    BoundsConfig, BoundsExtents, CameraRigConfig, Engage, FocusMode, FollowConfig, FollowMode,
    LookaheadConfig, MovingQuantize, QuantizeConfig, ShakeConfig, StopPolicy, ZoomConfig,
};
pub use input::{
    CameraMotionPrefs, CameraTarget, RigInput, RigInputRecord, ShakeLevel, ViewCrop, ViewInfo,
};
pub use pose::CameraPose;
pub use replay::{
    REPLAY_FORMAT, REPLAY_VERSION, RecordedRig, ReplayEvent, ReplayHeader, ReplayLog, replay,
};
pub use rig::{CameraRig, RigSnapshot, RigStats};
pub use screen_shake::{
    MAX_NAMED_SHAKES, MAX_RUMBLE_EXPONENT, MAX_RUMBLE_OFFSET_PX, MAX_SHAKE_NAME_BYTES, NamedShake,
    ScreenShake, ShakeProfile, ShakeStart,
};
pub use trace::{CameraTrace, TraceParseError, TraceRecord, records_to_text};
pub use zoom::{
    ZoomResolution, ZoomScales, allowed_zoom_scales, resolve_zoom, zoom_step_count, zoomed_scale,
};

/// Most simultaneous shake sources (kicks and rumbles; the rumble floor is extra).
pub const MAX_SHAKE_SOURCES: usize = 8;
/// Most shots on the stack.
pub const MAX_SHOTS: usize = 8;
/// Most queued commands; more are dropped and counted.
pub const MAX_PENDING_COMMANDS: usize = 64;
/// Longest kick sequence per axis.
pub const MAX_KICK_LEN: usize = 16;
/// Shortest kick hold, and the hold of the summed shake: a summed value is never shown for a
/// single tick (overlapping sources included), so the shake changes at most 30 times per second
/// at 60 Hz before the room clamp.
pub const MIN_KICK_HOLD_TICKS: u8 = 2;
/// Shortest rumble knot (photosensitivity guard: one rumble source changes at most 15 times per
/// second at 60 Hz).
pub const MIN_RUMBLE_STEP_TICKS: u8 = 4;
/// Upper bound of `ShakeConfig::max_starts_per_s`.
pub const MAX_STARTS_PER_S_CAP: u8 = 8;
/// The `SubPixel` grid (1/256 world px).
pub const SUBPIXEL_GRID: u32 = num::SUBPIXEL_GRID;
