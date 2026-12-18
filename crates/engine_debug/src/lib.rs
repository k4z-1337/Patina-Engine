#![forbid(unsafe_code)]
//! Developer overlay telemetry, wireframe gizmo channels, and `ADR-0011` `S1` local-only
//! in-context debugger & world-comment pinning (`--features debug`).
//! Never compiled into production release builds unless explicitly enabled.

#[cfg(not(target_family = "wasm"))]
pub mod crash;
pub mod debug_pins;
pub mod replay;
#[cfg(not(target_family = "wasm"))]
pub mod studio_stats;

use std::collections::VecDeque;

use engine_core::{App, Color, Plugin, Resources, Stage, Time, Transform};
use engine_ecs::Name;
use glam::Vec2;

pub use debug_pins::{
    ALLOWED_BUNDLE_FILENAMES, AnnotationSpec, BuildProvenanceV1, BundleArtifactV1,
    CameraSnapshotV1, ClipboardProvider, CommentJsonV1, DebugPinsConfig, DebugPinsController,
    DebugPinsPlugin, HAssumptionSource, MemoryClipboard, PinCategory, PinCoordinatesV1,
    PinDescriber, PinDescriberResource, PinDescription, PinKind, PinQuery, PinSpace, ResolvedPin2d,
    RgbaImage, SavedPinReceipt, SpriteHitInfo, SystemClipboard, ZipExportReceipt,
    annotate_clean_frame, export_bundle_zip, generate_comment_id, inspect_zip_entries,
    is_valid_comment_id, redact_save_json, sha256_bytes, sha256_hex, unproject_2d_pin,
};

/// Per-frame rendering counters populated by `engine_render` during `Stage::Render`.
#[derive(Debug, Clone, Copy, Default)]
pub struct RenderStats {
    /// Total GPU draw calls submitted in the last frame.
    pub draw_calls: u32,
    /// Total batched sprite instances rendered.
    pub sprite_count: u32,
    /// Total visible tilemap chunks drawn.
    pub tile_chunks: u32,
}

/// Rolling frame-time and entity diagnostics stored in `Resources` when `DebugPlugin` is active.
#[derive(Debug)]
pub struct FrameDiagnostics {
    frame_times_ms: VecDeque<f32>,
    capacity: usize,
    /// Smoothed frames per second.
    pub fps: f32,
    /// Latest frame delta in milliseconds.
    pub last_frame_ms: f32,
    /// 95th-percentile frame time in milliseconds over the rolling window.
    pub p95_frame_ms: f32,
    /// Largest sampled Wasm linear memory in 64 KiB pages. Native processes report None.
    pub peak_wasm_pages: Option<usize>,
    /// Live ECS entity count.
    pub entity_count: usize,
    /// Snapshot of up to 64 named entities for quick scene inspection.
    pub inspected_entities: Vec<(u32, String, [f32; 3])>,
    /// Whether collision / `IntGrid` wireframe gizmos should be drawn.
    pub show_collision_gizmos: bool,
}

impl Default for FrameDiagnostics {
    fn default() -> Self {
        Self::new(120)
    }
}

impl FrameDiagnostics {
    /// Creates a `FrameDiagnostics` collector with `capacity` rolling samples.
    pub fn new(capacity: usize) -> Self {
        Self {
            frame_times_ms: VecDeque::with_capacity(capacity.max(16)),
            capacity: capacity.max(16),
            fps: 60.0,
            last_frame_ms: 16.67,
            p95_frame_ms: 16.67,
            peak_wasm_pages: None,
            entity_count: 0,
            inspected_entities: Vec::new(),
            show_collision_gizmos: true,
        }
    }

    /// Records a frame duration in milliseconds and updates `p95_frame_ms`.
    pub fn push_frame_ms(&mut self, ms: f32, fps: f32) {
        // `target_arch`, not `target_family`: `core::arch::wasm32::memory_size` exists only on
        // wasm32 (wasm64 has its own `core::arch::wasm64`).
        #[cfg(target_arch = "wasm32")]
        {
            let pages = core::arch::wasm32::memory_size::<0>();
            self.peak_wasm_pages = Some(self.peak_wasm_pages.unwrap_or_default().max(pages));
        }
        self.last_frame_ms = ms;
        self.fps = fps;
        if self.frame_times_ms.len() >= self.capacity {
            self.frame_times_ms.pop_front();
        }
        self.frame_times_ms.push_back(ms);

        let mut sorted: Vec<f32> = self.frame_times_ms.iter().copied().collect();
        sorted.sort_by(|a, b| a.total_cmp(b));
        if !sorted.is_empty() {
            // Nearest rank, ceil(0.95 * n) - 1, using integer arithmetic at every width.
            let idx = sorted.len() - sorted.len() / 20 - 1;
            self.p95_frame_ms = sorted[idx];
        }
    }
}

/// Immediate-mode wireframe debug primitive queued for collision / `IntGrid` / pivot visualization.
#[derive(Debug, Clone, Copy)]
pub enum DebugGizmo {
    /// Axis-aligned rectangle in world pixel space.
    Rect {
        /// Top-left corner in world pixels.
        min: Vec2,
        /// Width and height in world pixels.
        size: Vec2,
        /// Outline / fill tint.
        color: Color,
    },
    /// Line segment in world pixel space.
    Line {
        /// Start point.
        start: Vec2,
        /// End point.
        end: Vec2,
        /// Line colour.
        color: Color,
    },
}

/// Per-frame gizmo buffer extracted into `RenderWorld` so `engine_render` can draw overlays.
#[derive(Debug, Clone, Default)]
pub struct DebugGizmos {
    /// Queued gizmo primitives for the current frame.
    pub primitives: Vec<DebugGizmo>,
}

impl DebugGizmos {
    /// Queues a world-space debug rectangle.
    pub fn rect(&mut self, min: Vec2, size: Vec2, color: Color) {
        self.primitives.push(DebugGizmo::Rect { min, size, color });
    }

    /// Queues a world-space debug line segment.
    pub fn line(&mut self, start: Vec2, end: Vec2, color: Color) {
        self.primitives.push(DebugGizmo::Line { start, end, color });
    }

    /// Clears queued primitives at the end of a frame.
    pub fn clear(&mut self) {
        self.primitives.clear();
    }
}

/// Plugin registering `FrameDiagnostics`, `RenderStats`, and `DebugGizmos` extraction.
#[derive(Debug, Default)]
pub struct DebugPlugin;

impl Plugin for DebugPlugin {
    fn build(&self, app: &mut App) {
        app.insert_resource(FrameDiagnostics::default());
        app.insert_resource(DebugGizmos::default());
        app.insert_render_resource(RenderStats::default());

        app.add_system(Stage::PostUpdate, |world, res: &mut Resources| {
            let (dt_ms, fps) = res
                .get::<Time>()
                .map(|t| (t.delta_secs() * 1000.0, t.fps()))
                .unwrap_or((16.67, 60.0));

            let total_entities = world.len() as usize;
            let mut sample = Vec::with_capacity(total_entities.min(64));
            for (entity, transform) in world
                .query::<(engine_core::Entity, &Transform)>()
                .iter()
                .take(64)
            {
                let label = world
                    .get::<&Name>(entity)
                    .map(|n| n.0.clone())
                    .unwrap_or_else(|_| format!("entity_{}", entity.id()));
                sample.push((entity.id(), label, transform.position.to_array()));
            }

            if let Some(diag) = res.get_mut::<FrameDiagnostics>() {
                diag.push_frame_ms(dt_ms, fps);
                diag.entity_count = total_entities;
                diag.inspected_entities = sample;
            }
        });

        app.add_extract_system(|_world, res, render_world| {
            if let Some(gizmos) = res.get::<DebugGizmos>() {
                render_world.insert(gizmos.clone());
            }
        });

        // Mirror `engine_render::RenderFrameStats` into `RenderStats` cleanly (`#155` item 4)!
        app.add_render_system(|_render_world, _res, render_res| {
            if let Some(frame_stats) = render_res.get::<engine_render::RenderFrameStats>().copied()
                && let Some(out) = render_res.get_mut::<RenderStats>()
            {
                out.draw_calls = frame_stats.draw_calls;
                out.sprite_count = frame_stats.sprites.drawn;
            }
        });

        app.add_system(Stage::Last, |_world, res| {
            if let Some(gizmos) = res.get_mut::<DebugGizmos>() {
                gizmos.clear();
            }
        });
    }
}

#[cfg(test)]
mod diagnostics_tests {
    use super::FrameDiagnostics;

    #[test]
    fn p95_uses_nearest_rank_even_at_whole_percentiles() {
        let mut diagnostics = FrameDiagnostics::new(20);
        for millis in 1_u16..=20 {
            diagnostics.push_frame_ms(f32::from(millis), 60.);
        }
        assert_eq!(diagnostics.p95_frame_ms, 19.);
        diagnostics.push_frame_ms(21., 60.);
        assert_eq!(diagnostics.p95_frame_ms, 20.);
    }

    #[test]
    fn frame_diagnostics_report_linear_memory_pages_only_on_wasm() {
        let mut diagnostics = FrameDiagnostics::default();
        diagnostics.push_frame_ms(16., 60.);
        // On `target_arch` to match `push_frame_ms`, which reads wasm32's `memory_size`.
        #[cfg(not(target_arch = "wasm32"))]
        assert_eq!(diagnostics.peak_wasm_pages, None);
        #[cfg(target_arch = "wasm32")]
        {
            let pages = core::arch::wasm32::memory_size::<0>();
            assert_eq!(diagnostics.peak_wasm_pages, Some(pages));
            assert_ne!(core::arch::wasm32::memory_grow::<0>(1), usize::MAX);
            diagnostics.push_frame_ms(16., 60.);
            assert!(diagnostics.peak_wasm_pages.is_some_and(|p| p > pages));
        }
    }
}
