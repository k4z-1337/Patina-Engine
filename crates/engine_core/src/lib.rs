#![forbid(unsafe_code)]
//! Core application building blocks: plugins, resources, double-buffered events,
//! fixed/variable timestep `Time`, `DebugPause`, `SceneStack`, 3D-ready `Transform`, the (X, Y, H)
//! world-space contract (`world_space`), a deterministic `WorldClock`, the shared `Environment`
//! resource, render-facing viewport/layer primitives, logging, and cross-platform local
//! key-value storage.

#[cfg(feature = "accessibility")]
pub mod accessible_menu;
#[cfg(feature = "animator")]
pub mod animator;
pub mod app;
pub mod atmosphere;
pub mod audio_emitter;
pub mod color;
pub mod debug_pause;
pub mod digest;
pub mod editor_camera3d;
pub mod environment;
pub mod events;
pub mod game_pause;
pub mod jobs;
pub mod lights2d;
pub mod logging;
pub mod message;
pub mod particles;
#[cfg(feature = "profiling")]
pub mod profiling;
pub mod projection;
#[cfg(feature = "mesh3d")]
pub mod render_order3d;
pub mod render_types;
pub mod resources;
pub mod rig2d;
pub mod scene;
pub mod spline_terrain;
pub mod sprite_hitboxes;
pub mod storage;
pub mod time;
pub mod transform;
pub mod tween;
pub mod world_clock;
pub mod world_space;

pub use app::{App, AppConfig, ExtractSystem, Plugin, RenderSystem, RunnerFn, SimSystem, Stage};
pub use atmosphere::{Atmosphere, AtmospherePlugin, WeatherFront};
pub use audio_emitter::{
    AudioBusKind, AudioEmitterConfig2d, AudioListener2d, MAX_AUDIO_EMITTER_POLYPHONY,
};
pub use color::Color;
pub use debug_pause::DebugPause;
pub use environment::{
    ClockSnapshot, ClockTick, Environment, EnvironmentPlugin, PrecipitationKind, WeatherState,
    advance_environment,
};
pub use events::{
    EventReader, EventSeq, EventSeqGenerator, Events, SeqDeduper, SequencedEvent, SimTick,
};
pub use game_pause::GamePause;
pub use hecs::{Entity, World};
pub use jobs::{
    AccessFootprint, DeterministicBatchReport, JobCancelToken, JobError, JobHandle, JobPool,
    MainThreadQueue, StagedBatch, VersionedState, WasmThreadingCapability, WorkerBackendKind,
    execute_deterministic_handlers,
};
pub use logging::init_logging;
pub use particles::{
    MAX_EMITTER_INITIAL_BURST, MAX_EMITTER_INTERVAL_TICKS, MAX_EMITTER_PER_INTERVAL,
    ParticleBlendMode, ParticleEmitterConfig2d, PreviewParticle2d,
};
pub use projection::GridProjection;
#[cfg(feature = "mesh3d")]
pub use render_order3d::{
    RenderOrderAudit3d, RenderOrderContract3d, RenderOrderError3d, RenderOrderKey3d,
};
pub use render_types::{
    ComputedViewport, EffectPreferences, InheritedVisibility, MAX_MASK_CHANNEL, MaskInteraction,
    RenderLayer, ScalingMode, SortingGroup, SpriteMask, SpriteMaskInteraction, ViewportConfig,
    Visibility, YSort,
};
pub use resources::Resources;
pub use rig2d::{
    Affine2d, Bone2d, BoneKey2d, BonePose2d, IkConstraint2d, IkKey2d, ResolvedAttachment2d,
    ResolvedIk2d, ResolvedSkinMesh2d, Rig2dConfig, RigClip2d, RigPose2d, RigSlot2d, SkinMesh2d,
    SkinVertex2d, SkinnedVertex2d, SlotKey2d, SpriteAttachment2d,
};
pub use scene::{Scene, SceneCommand, SceneStack};
pub use spline_terrain::{
    EvaluatedSplineTerrain2d, SplineMeshVertex2d, SplinePoint2d, SplineSample2d, SplineTangentMode,
    SplineTerrain2dConfig,
};
pub use storage::{LocalStorage, StorageError};
pub use time::Time;
pub use transform::{GlobalTransform, PreviousTransform, Transform};
pub use web_time;
pub use world_clock::{
    ClockSyncOutcome, ClockSyncSettings, SeasonPosition, WorldClock, WorldClockState, WorldTime,
};
