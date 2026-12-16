//! Instrumentation for the explicitly profiled acceptance games.
use engine::{
    core::profiling::{FrameProfiler, budget::CpuBudget},
    prelude::*,
    render::{
        ExtractedSprites, GPU_PHASES, GpuFrameSample, RenderFrameStats, RenderPhase, Renderer,
    },
};
use serde_json::{Value, json};
use std::collections::{BTreeMap, BTreeSet};

const WARM_UP_FRAMES: u32 = 65;

pub fn install(app: &mut App, scene: &'static str, required: &'static [&'static str]) {
    app.insert_resource(FrameProfiler::default());
    let mut presented = 0u32;
    app.add_render_system(move |world, resources, render| {
        let Some(stats) = render
            .get::<RenderFrameStats>()
            .filter(|stats| stats.rendered)
            .cloned()
        else {
            return;
        };
        presented = presented.saturating_add(1);
        // The CPU capture covers the last 60 of 125 presented frames. Restart the GPU window at
        // the same point so shader compilation and first uploads stay out of both measurements.
        if presented == WARM_UP_FRAMES
            && let Some(renderer) = render.get_mut::<Renderer>()
        {
            renderer.reset_gpu_window();
        }
        if presented == 125 {
            let record = receipt(scene, required, world, resources, render, &stats);
            engine::log::info!("PATINA_FRAME_BUDGET {record}");
        }
    });
}

/// The p95 at the same rank as the frame p95, from sorted values.
fn p95(mut values: Vec<u64>) -> Option<u64> {
    values.sort_unstable();
    let rank = (values.len() * 95).div_ceil(100).checked_sub(1)?;
    values.get(rank).copied()
}

/// Per-phase GPU time from the markers written before each `RenderPhase`. A phase entry is the
/// time between two markers, so the split shows where the frame's GPU time fell, not which
/// pass did the work. `p95_us` is each phase's own p95, so those do not add up to the frame;
/// `at_frame_p95_ns` is the split of the one sample at the frame p95 and sums to its duration.
fn phase_report<'a>(samples: impl Iterator<Item = &'a GpuFrameSample>) -> Value {
    let split: Vec<(u64, [u64; GPU_PHASES])> = samples
        .filter_map(|sample| Some((sample.duration_ns, sample.phase_ns?)))
        .collect();
    let Some(frame_p95) = p95(split.iter().map(|(ns, _)| *ns).collect()) else {
        return Value::Null;
    };
    let at_frame_p95 = split
        .iter()
        .find(|(ns, _)| *ns == frame_p95)
        .map(|(_, phases)| phases);
    let mut p95_us = serde_json::Map::new();
    let mut at_frame_p95_ns = serde_json::Map::new();
    for (i, phase) in RenderPhase::ORDERED.iter().enumerate() {
        let name = format!("{phase:?}");
        let ns = p95(split.iter().map(|(_, phases)| phases[i]).collect()).unwrap_or(0);
        p95_us.insert(name.clone(), json!(ns.div_ceil(1000)));
        if let Some(phases) = at_frame_p95 {
            at_frame_p95_ns.insert(name, json!(phases[i]));
        }
    }
    json!({
        "samples": u32::try_from(split.len()).expect("GPU window is capped at 60 samples"),
        "p95_us": p95_us,
        "at_frame_p95_ns": at_frame_p95_ns,
    })
}

fn receipt(
    scene: &str,
    required: &[&str],
    world: &Resources,
    resources: &Resources,
    render: &Resources,
    stats: &RenderFrameStats,
) -> Value {
    let renderer = render.get::<Renderer>().unwrap();
    let info = renderer.gpu().adapter.get_info();
    let backend = format!("{:?}", info.backend);
    let platform = match (cfg!(target_family = "wasm"), backend.as_str()) {
        (true, "Gl") => "browser-webgl2",
        (true, _) => "browser-webgpu",
        _ => "desktop",
    };
    let policies: Value =
        serde_json::from_str(include_str!("../../../../testdata/budgets/platforms.json")).unwrap();
    let policy = &policies[platform];
    let per_system = policy["system_p95_us"].as_u64().unwrap();
    let budget = CpuBudget {
        profile: platform.into(),
        min_frames: 60,
        frame_p95_us: policy["frame_p95_us"].as_u64().unwrap(),
        systems: required
            .iter()
            .map(|name| (name.to_string(), per_system))
            .collect::<BTreeMap<_, _>>(),
    };
    let reports = resources.get::<FrameProfiler>().unwrap().reports();
    let measured = budget.evaluate(reports).unwrap();
    let assets = resources.get::<AssetServer>().unwrap();
    let mut images = BTreeSet::new();
    let mut image_bytes = 0u64;
    let mut sprite_area = 0.0;
    if let Some(batch) = world.get::<ExtractedSprites>() {
        for sprite in &batch.sprites {
            let Some(image) = assets.get(&sprite.image) else {
                continue;
            };
            if images.insert(sprite.image.id().raw()) {
                image_bytes += u64::try_from(image.rgba8.len()).expect("image length fits u64");
            }
            let (width, height) = sprite
                .source_rect
                .map_or((image.width, image.height), |r| (r.width, r.height));
            sprite_area +=
                f64::from(width) * f64::from(height) * f64::from(sprite.linear.determinant().abs());
        }
    }
    let view_area = f64::from(stats.logical_size.x) * f64::from(stats.logical_size.y);
    #[cfg(feature = "audio")]
    let pcm = resources
        .get::<engine::audio::Audio>()
        .map(|audio| u64::try_from(audio.resident_decoded_bytes()).expect("audio length fits u64"));
    #[cfg(not(feature = "audio"))]
    let pcm: Option<u64> = None;
    let scene_rgba_bytes = renderer
        .scene_cache_stats()
        .slots
        .into_iter()
        .flatten()
        .map(|size| u64::from(size.x) * u64::from(size.y) * 4)
        .sum::<u64>();
    // Keep the annotation compact. Index i in each column describes the same
    // completed readback, in completion order (at most 60 entries).
    let gpu_window = renderer.gpu_p95_ns().map(|(samples, ns)| {
        let mut duration_ns = Vec::with_capacity(samples);
        let mut submitted_frame = Vec::with_capacity(samples);
        let mut readback_gap_frames = Vec::with_capacity(samples);
        for sample in renderer.gpu_samples() {
            duration_ns.push(sample.duration_ns);
            submitted_frame.push(sample.submitted_frame);
            readback_gap_frames.push(sample.readback_gap_frames);
        }
        json!({
            "samples": u32::try_from(samples).expect("GPU window is capped at 60 samples"),
            "p95_us": ns.div_ceil(1000),
            "limit_us": policy["gpu_p95_us"],
            "duration_ns": duration_ns,
            "submitted_frame": submitted_frame,
            "readback_gap_frames": readback_gap_frames,
            "phases": phase_report(renderer.gpu_samples()),
        })
    });
    json!({
        "version":1, "scene":scene, "adapter":info.name, "backend":backend, "target_os":std::env::consts::OS,
        "cpu":measured, "gpu_frame_ns":renderer.gpu_frame_ns(),
        "gpu_window":gpu_window,
        "gpu_timestamp_available": renderer.gpu().device.features().contains(engine::render::wgpu::Features::TIMESTAMP_QUERY),
        "frame":{
            "draw_calls":stats.draw_calls, "sprites_drawn":stats.sprites.drawn,"ui_quads":stats.ui.drawn,
            "submitted_rgba_sprite_area_per_view":sprite_area / view_area.max(1.), "logical_size":stats.logical_size.to_array()
        },
        "memory_bytes":{
            "submitted_rgba_sources":image_bytes, "cached_scene_rgba":scene_rgba_bytes,
            "proxy_occlusion":renderer.proxy_occlusion_texture_bytes(), "resident_decoded_audio":pcm
        }
    })
}
