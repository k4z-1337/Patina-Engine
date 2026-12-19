//! Nonblocking primary-window GPU measurements. Timestamp pairs bracket the
//! scene (including the optional copy and glow), egui's display pass, and
//! any earlier material-page submission. Queue writes, egui mesh upload,
//! capture, secondary windows and presentation are outside these intervals.
use crate::viewport_gpu::ViewportStats;
use std::collections::VecDeque;
use std::sync::{
    Arc,
    atomic::{AtomicU8, Ordering},
};

const IN_FLIGHT: usize = 3;
const MAIN_QUERIES: u32 = 4;
const ALL_QUERIES: u32 = 6;
const PENDING: u8 = 0;
const READY: u8 = 1;
const FAILED: u8 = 2;
pub(super) type Sample = (u64, Option<f64>, Option<f64>);

/// Only resolve slots written this frame. When the project launcher or script
/// workspace replaces the scene we still time the interface on its own.
#[derive(Clone, Copy, PartialEq, Eq)]
enum Passes {
    Interface,
    Scene,
    SceneAndMaterials,
}

impl Passes {
    fn for_frame(viewport: Option<&ViewportStats>) -> Self {
        match viewport {
            None => Self::Interface,
            Some(v) if v.surface_submission => Self::SceneAndMaterials,
            Some(_) => Self::Scene,
        }
    }

    fn range(self) -> std::ops::Range<u32> {
        match self {
            Self::Interface => 2..MAIN_QUERIES,
            Self::Scene => 0..MAIN_QUERIES,
            Self::SceneAndMaterials => 0..ALL_QUERIES,
        }
    }

    fn bytes(self) -> u64 {
        let range = self.range();
        u64::from(range.end - range.start) * 8
    }
}

/// Record pass timestamps directly on the primary scene and UI. Only
/// multi-pass work or a trailing copy needs separate boundary markers.
pub(crate) struct Markers(wgpu::QuerySet);

impl Markers {
    fn stamp(&self, encoder: &mut wgpu::CommandEncoder, index: u32) {
        let _pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
            label: Some("Studio GPU timestamp"),
            timestamp_writes: Some(wgpu::ComputePassTimestampWrites {
                query_set: &self.0,
                beginning_of_pass_write_index: (index.is_multiple_of(2)).then_some(index),
                end_of_pass_write_index: (!index.is_multiple_of(2)).then_some(index),
            }),
        });
    }

    pub(crate) fn viewport_writes(
        &self,
        trailing_work: bool,
    ) -> wgpu::RenderPassTimestampWrites<'_> {
        wgpu::RenderPassTimestampWrites {
            query_set: &self.0,
            beginning_of_pass_write_index: Some(0),
            end_of_pass_write_index: (!trailing_work).then_some(1),
        }
    }

    pub(crate) fn end_viewport(&self, encoder: &mut wgpu::CommandEncoder) {
        self.stamp(encoder, 1);
    }

    pub(crate) fn begin_surfaces(&self, encoder: &mut wgpu::CommandEncoder) {
        self.stamp(encoder, 4);
    }

    pub(crate) fn end_surfaces(&self, encoder: &mut wgpu::CommandEncoder) {
        self.stamp(encoder, 5);
    }
}

struct Slot {
    markers: Markers,
    resolve: wgpu::Buffer,
    readback: wgpu::Buffer,
    state: Arc<AtomicU8>,
}

impl Slot {
    fn new(device: &wgpu::Device) -> Self {
        let buffer = |label, usage| {
            device.create_buffer(&wgpu::BufferDescriptor {
                label: Some(label),
                size: Passes::SceneAndMaterials.bytes(),
                usage,
                mapped_at_creation: false,
            })
        };
        let queries = device.create_query_set(&wgpu::QuerySetDescriptor {
            label: Some("Studio primary viewport and UI"),
            ty: wgpu::QueryType::Timestamp,
            count: ALL_QUERIES,
        });
        Self {
            markers: Markers(queries),
            resolve: buffer(
                "Studio timestamp resolve",
                wgpu::BufferUsages::QUERY_RESOLVE | wgpu::BufferUsages::COPY_SRC,
            ),
            readback: buffer(
                "Studio timestamp readback",
                wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
            ),
            state: Arc::new(AtomicU8::new(PENDING)),
        }
    }
}

/// A frame holds one slot through its asynchronous readback. If all are
/// occupied the next frame simply draws without issuing timestamp commands.
#[derive(Default)]
pub(super) struct GpuTiming {
    free: Vec<Slot>,
    pending: VecDeque<(u64, Passes, Slot)>,
}

impl GpuTiming {
    pub(super) fn new(device: &wgpu::Device) -> Self {
        if !device.features().contains(wgpu::Features::TIMESTAMP_QUERY)
            || device.adapter_info().backend == wgpu::Backend::Gl
            || device.limits().max_compute_workgroups_per_dimension == 0
            || device.limits().max_buffer_size < Passes::SceneAndMaterials.bytes()
        {
            return Self::default();
        }
        Self {
            free: (0..IN_FLIGHT).map(|_| Slot::new(device)).collect(),
            pending: VecDeque::with_capacity(IN_FLIGHT),
        }
    }

    /// Poll once before encoding the primary viewport. Only report a source
    /// frame when at least one of its passes has a measurable duration.
    pub(super) fn poll(&mut self, device: &wgpu::Device, queue: &wgpu::Queue) -> Option<Sample> {
        let (_, _, first) = self.pending.front()?;
        // A previous submission may already have delivered the map callback.
        if first.state.load(Ordering::Acquire) == PENDING {
            let _ = device.poll(wgpu::PollType::Poll);
        }
        let status = first.state.swap(PENDING, Ordering::AcqRel);
        if status == PENDING {
            return None;
        }
        let (frame, passes, slot) = self.pending.pop_front()?;
        let result = completed_sample(frame, status, || {
            let sample = slot
                .readback
                .get_mapped_range(..passes.bytes())
                .map_or((None, None), |mapped| {
                    decode(&mapped, passes, queue.get_timestamp_period())
                });
            slot.readback.unmap();
            sample
        });
        self.free.push(slot);
        result
    }

    pub(super) fn markers(&self) -> Option<&Markers> {
        self.free.last().map(|slot| &slot.markers)
    }

    pub(super) fn ui_writes(&self) -> Option<wgpu::RenderPassTimestampWrites<'_>> {
        self.markers()
            .map(|markers| wgpu::RenderPassTimestampWrites {
                query_set: &markers.0,
                beginning_of_pass_write_index: Some(2),
                end_of_pass_write_index: Some(3),
            })
    }

    /// Immediately after egui draws the primary window, before any captures.
    pub(super) fn resolve(
        &self,
        encoder: &mut wgpu::CommandEncoder,
        viewport: Option<&ViewportStats>,
    ) {
        if let Some(slot) = self.free.last() {
            let passes = Passes::for_frame(viewport);
            encoder.resolve_query_set(&slot.markers.0, passes.range(), &slot.resolve, 0);
            encoder.copy_buffer_to_buffer(&slot.resolve, 0, &slot.readback, 0, passes.bytes());
        }
    }

    /// Called only after the command buffers containing the resolve have
    /// been submitted. An abandoned encoder leaves the slot reusable.
    pub(super) fn submitted(&mut self, frame: u64, viewport: Option<&ViewportStats>) {
        let Some(slot) = self.free.pop() else { return };
        let passes = Passes::for_frame(viewport);
        let state = Arc::clone(&slot.state);
        slot.readback
            .map_async(wgpu::MapMode::Read, ..passes.bytes(), move |result| {
                state.store(
                    if result.is_ok() { READY } else { FAILED },
                    Ordering::Release,
                );
            });
        self.pending.push_back((frame, passes, slot));
    }
}

fn completed_sample(
    frame: u64,
    status: u8,
    read: impl FnOnce() -> (Option<f64>, Option<f64>),
) -> Option<Sample> {
    if status != READY {
        return None;
    }
    let (viewport, ui) = read();
    (viewport.is_some() || ui.is_some()).then_some((frame, viewport, ui))
}

fn delta(pair: &[u8; 16]) -> Option<u64> {
    let (begin, end) = pair.split_at(8);
    let begin = u64::from_ne_bytes(begin.try_into().ok()?);
    let end = u64::from_ne_bytes(end.try_into().ok()?);
    // Equal timestamps cannot distinguish work below the timer's resolution.
    end.checked_sub(begin).filter(|ticks| *ticks > 0)
}

fn decode(bytes: &[u8], passes: Passes, period_ns: f32) -> (Option<f64>, Option<f64>) {
    if u64::try_from(bytes.len()) != Ok(passes.bytes())
        || !period_ns.is_normal()
        || period_ns <= 0.0
    {
        return (None, None);
    }
    let pairs = bytes.as_chunks::<16>().0;
    let milliseconds = |ticks: u64| {
        // Subtract the raw u64 endpoints before converting the delta.
        std::time::Duration::from_nanos(ticks).as_secs_f64() * 1_000.0 * f64::from(period_ns)
    };
    if passes == Passes::Interface {
        return (None, delta(&pairs[0]).map(milliseconds));
    }
    let mut viewport = delta(&pairs[0]);
    if passes == Passes::SceneAndMaterials {
        // The surface encoder was submitted separately. Do not include the
        // CPU gap between submissions or stale queries from a prior frame.
        viewport = viewport.and_then(|base| base.checked_add(delta(&pairs[2])?));
    }
    (
        viewport.map(milliseconds),
        delta(&pairs[1]).map(milliseconds),
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    fn bytes(ticks: &[u64]) -> Vec<u8> {
        ticks.iter().flat_map(|t| t.to_ne_bytes()).collect()
    }

    #[test]
    fn only_measured_passes_identify_a_source_frame() {
        let frame = 1_u64 << 32;
        assert_eq!(
            completed_sample(frame, FAILED, || panic!("unmapped buffer")),
            None
        );
        let sample = |ticks: &[u64]| {
            completed_sample(frame, READY, || decode(&bytes(ticks), Passes::Scene, 1.))
        };
        assert_eq!(sample(&[7, 7, 2, 1]), None);
        assert_eq!(sample(&[7, 7, 0, 1_000_000]), Some((frame, None, Some(1.))));
        assert_eq!(sample(&[0, 1_000_000, 2, 1]), Some((frame, Some(1.), None)));
    }

    #[test]
    fn sums_only_the_submitted_material_pass_without_the_submission_gap() {
        let base = u64::MAX - 10_000_000;
        let ticks = bytes(&[
            base,
            base + 4_000_000,
            base + 6_000_000,
            base + 8_000_000,
            1,
            2_000_001,
        ]);
        assert_eq!(
            decode(&ticks, Passes::SceneAndMaterials, 0.5),
            (Some(3.0), Some(1.0))
        );
        assert_eq!(
            decode(&ticks[..32], Passes::Scene, 0.5),
            (Some(2.0), Some(1.0))
        );
        assert_eq!(decode(&ticks, Passes::Scene, 0.5), (None, None));
        let wide = bytes(&[1, (1_u64 << 32) + 1, 10, 20]);
        let viewport = decode(&wide, Passes::Scene, 1.0).0.unwrap();
        assert!((viewport - 4294.967296).abs() < 1e-9);
    }

    #[test]
    fn primary_viewport_counts_material_draws_and_returns_only_submitted_samples() {
        use crate::viewport_gpu::{
            StudioAtlasData, ViewportRenderTarget, WgpuViewportRenderer, test_gpu,
        };
        let expected = std::env::var("PATINA_EXPECT_GPU_TIMESTAMPS").ok();
        let Some((_guard, gpu)) = test_gpu() else {
            assert!(
                expected.is_none(),
                "a GPU was required for timestamp checks"
            );
            return;
        };
        let (device, queue) = (&gpu.device, &gpu.queue);
        let mut timing = GpuTiming::new(device);
        let supported = device.features().contains(wgpu::Features::TIMESTAMP_QUERY)
            && device.adapter_info().backend != wgpu::Backend::Gl
            && device.limits().max_compute_workgroups_per_dimension > 0
            && device.limits().max_buffer_size >= Passes::SceneAndMaterials.bytes();
        if let Some(expected) = expected {
            assert_eq!(expected, if supported { "1" } else { "0" });
        }
        let dir = tempfile::tempdir().unwrap();
        let mut studio = crate::StudioState::new_with_sample();
        studio
            .bootstrap_and_open_sample_project(dir.path())
            .unwrap();
        let sign = studio
            .doc
            .entities
            .values()
            .find(|e| e.prefab.as_deref() == Some("prop.signpost"))
            .unwrap()
            .id;
        std::fs::write(
            dir.path().join("ink.material.json"),
            include_bytes!("../../../../testdata/materials/ink.material.json"),
        )
        .unwrap();
        std::fs::write(
            dir.path().join("ink.wgsl"),
            include_bytes!("../../../../testdata/materials/ink.wgsl"),
        )
        .unwrap();
        studio
            .set_entity_property(
                sign,
                engine_scene::material::COMPONENT,
                "material",
                serde_json::json!("ink.material.json"),
                None,
            )
            .unwrap();

        let mut renderer = WgpuViewportRenderer::new(device, queue, &StudioAtlasData::build());
        let mut ui =
            egui_wgpu::Renderer::new(device, wgpu::TextureFormat::Rgba8Unorm, Default::default());
        let mut scene = ViewportRenderTarget::new(device, &mut ui, 640, 360);
        let window = ViewportRenderTarget::new(device, &mut ui, 640, 360);
        let ctx = egui::Context::default();
        let mut output = ctx.run_ui(Default::default(), |panel| {
            panel.painter().image(
                scene.egui_texture_id,
                egui::Rect::from_min_size(egui::Pos2::ZERO, egui::vec2(640., 360.)),
                egui::Rect::from_min_size(egui::Pos2::ZERO, egui::vec2(1., 1.)),
                egui::Color32::WHITE,
            );
        });
        output.textures_delta.clear();
        let jobs = ctx.tessellate(output.shapes, output.pixels_per_point);
        assert!(!jobs.is_empty());
        let screen = egui_wgpu::ScreenDescriptor {
            size_in_pixels: [640, 360],
            pixels_per_point: 1.,
        };
        let mut submit = |timing: &mut GpuTiming,
                          ui: &mut egui_wgpu::Renderer,
                          scene: &ViewportRenderTarget,
                          studio: &crate::StudioState,
                          id: u64| {
            let mut encoder = device.create_command_encoder(&Default::default());
            let viewport = renderer.render_profiled(
                device,
                queue,
                &mut encoder,
                scene,
                studio,
                None,
                timing.markers(),
            );
            let mut buffers = ui.update_buffers(device, queue, &mut encoder, &jobs, &screen);
            super::super::paint_window(
                &mut encoder,
                &window.egui_view,
                ui,
                &jobs,
                &screen,
                timing.ui_writes(),
            );
            timing.resolve(&mut encoder, Some(&viewport));
            buffers.push(encoder.finish());
            queue.submit(buffers);
            timing.submitted(id, Some(&viewport));
            viewport
        };
        let base = 1_u64 << 32;
        let mut counts = Vec::new();
        for index in 0..=IN_FLIGHT {
            // No intervening poll. The final frame must run without a slot.
            assert_eq!(timing.markers().is_some(), supported && index < IN_FLIGHT);
            let id = base + u64::try_from(index).unwrap();
            let viewport = submit(&mut timing, &mut ui, &scene, &studio, id);
            assert_eq!(viewport.surface_submission, index == 0);
            counts.push(viewport.counts.unwrap());
        }
        let (draws, instances) = counts[1];
        assert!(draws > 0 && instances > 0);
        assert_eq!(
            counts[0],
            (
                draws.checked_add(1).unwrap(),
                instances.checked_add(1).unwrap()
            )
        );
        assert!(counts[1..].iter().all(|c| *c == counts[1]));
        // The test's ordinary pixel readback also completes earlier work.
        let pixels = engine_render::read_texture_rgba8(&gpu, &window.texture).unwrap();
        assert!(pixels.as_chunks::<4>().0.iter().any(|px| px[1] > 100));
        if supported {
            for index in 0..IN_FLIGHT {
                let (id, viewport, ui) = timing.poll(device, queue).unwrap();
                assert_eq!(id, base + u64::try_from(index).unwrap());
                assert!(viewport.is_some_and(|ms| ms > 0. && ms.is_finite()));
                assert!(ui.is_some_and(|ms| ms > 0. && ms.is_finite()));
            }
        }
        assert_eq!(timing.poll(device, queue), None);
        assert_eq!(timing.markers().is_some(), supported);

        // Reuse a previously occupied scene slot on an interface-only frame.
        let mut encoder = device.create_command_encoder(&Default::default());
        super::super::paint_window(
            &mut encoder,
            &window.egui_view,
            &ui,
            &jobs,
            &screen,
            timing.ui_writes(),
        );
        timing.resolve(&mut encoder, None);
        queue.submit([encoder.finish()]);
        timing.submitted(base + 5, None);
        engine_render::read_texture_rgba8(&gpu, &window.texture).unwrap();
        if supported {
            let (id, scene, ui) = timing.poll(device, queue).unwrap();
            assert_eq!(id, base + 5);
            assert_eq!(scene, None);
            assert!(ui.is_some_and(|ms| ms > 0. && ms.is_finite()));
        }

        // GL takes the copy path naturally. Also force it on Vulkan so the
        // trailing marker is exercised with real timestamps and actual pixels.
        let plain = engine_render::read_texture_rgba8(&gpu, &scene.texture).unwrap();
        scene.split_for_test(device, &mut ui);
        for (id, glow) in [(base + 6, false), (base + 7, true)] {
            if glow {
                studio
                    .set_entity_property(
                        sign,
                        "engine.point_light2d",
                        "radius",
                        serde_json::json!(1024),
                        None,
                    )
                    .unwrap();
            }
            let viewport = submit(&mut timing, &mut ui, &scene, &studio, id);
            let extra = u32::from(glow);
            assert_eq!(
                viewport.counts,
                draws.checked_add(extra).zip(instances.checked_add(extra))
            );
            let pixels = engine_render::read_texture_rgba8(&gpu, &scene.texture).unwrap();
            assert_eq!(pixels != plain, glow);
            let sample = timing.poll(device, queue);
            if supported {
                let (source, scene_ms, ui_ms) = sample.unwrap();
                assert_eq!(source, id);
                assert!(scene_ms.is_some_and(|ms| ms > 0. && ms.is_finite()));
                assert!(ui_ms.is_some_and(|ms| ms > 0. && ms.is_finite()));
            } else {
                assert_eq!(sample, None);
            }
        }
    }

    #[test]
    fn bad_timestamp_pairs_do_not_invent_measurements() {
        let invalid = bytes(&[2, 1, 0, 1_000_000]);
        assert_eq!(decode(&invalid, Passes::Scene, 1.0), (None, Some(1.0)));
        let stale = bytes(&[1, 1_000_001, 5, 5, 1, 0]);
        assert_eq!(decode(&stale, Passes::SceneAndMaterials, 1.0), (None, None));
        assert_eq!(decode(&stale[..32], Passes::Scene, 1.0), (Some(1.0), None));
        let overflow = bytes(&[0, u64::MAX, 1, 1_000_001, 0, 1]);
        assert_eq!(
            decode(&overflow, Passes::SceneAndMaterials, 1.0),
            (None, Some(1.0))
        );
        for period in [0.0, -1.0, f32::NAN, f32::INFINITY] {
            assert_eq!(decode(&invalid, Passes::Scene, period), (None, None));
        }
        assert_eq!(decode(&[0; 31], Passes::Scene, 1.0), (None, None));
    }
}
