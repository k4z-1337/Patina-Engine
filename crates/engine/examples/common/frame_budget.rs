//! Instrumentation for the explicitly profiled acceptance games.
use engine::{
    core::profiling::{FrameProfiler, budget::CpuBudget},
    prelude::*,
    render::{
        ExtractedSprites, GPU_PHASES, GpuFrameSample, GpuReadbackLosses, RenderFrameStats,
        RenderPhase, Renderer,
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

/// Each phase has its own p95 over the available splits. For the split at the frame
/// p95, use the full window's rank even if some frames lack usable interior markers.
fn phase_report(samples: &[&GpuFrameSample], frame_p95: u64) -> Value {
    let split: Vec<(u64, [u64; GPU_PHASES])> = samples
        .iter()
        .filter_map(|sample| Some((sample.duration_ns, sample.phase_ns?)))
        .collect();
    if split.is_empty() {
        return Value::Null;
    }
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
        "at_frame_p95_ns": at_frame_p95.map(|_| at_frame_p95_ns),
    })
}

// Keep the columns in completion order. Failed readbacks never occupy a sample slot.
fn gpu_window<'a>(
    timing: Option<(usize, u64)>,
    losses: GpuReadbackLosses,
    samples: impl Iterator<Item = &'a GpuFrameSample>,
    limit_us: &Value,
) -> Value {
    if timing.is_none() && losses == GpuReadbackLosses::default() {
        return Value::Null;
    }
    let count = timing.map_or(0, |(count, _)| count);
    let samples: Vec<_> = samples.collect();
    debug_assert_eq!(count, samples.len());
    json!({
        "samples": u32::try_from(count).expect("GPU window is capped at 60 samples"),
        "p95_us": timing.map(|(_, ns)| ns.div_ceil(1000)),
        "limit_us": limit_us,
        "readback_losses": {
            "mapping_failed": losses.mapping_failed,
            "range_unavailable": losses.range_unavailable,
            "reversed_timestamps": losses.reversed_timestamps,
            "invalid_conversion": losses.invalid_conversion,
        },
        "duration_ns": samples.iter().map(|s| s.duration_ns).collect::<Vec<_>>(),
        "submitted_frame": samples.iter().map(|s| s.submitted_frame).collect::<Vec<_>>(),
        "readback_gap_frames": samples.iter().map(|s| s.readback_gap_frames).collect::<Vec<_>>(),
        "phases": timing.map(|(_, ns)| phase_report(&samples, ns)),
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
    let gpu_window = gpu_window(
        renderer.gpu_p95_ns(),
        renderer.gpu_readback_losses(),
        renderer.gpu_samples(),
        &policy["gpu_p95_us"],
    );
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

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn receipt_keeps_losses_separate_from_completed_samples() {
        let losses = GpuReadbackLosses {
            mapping_failed: 1,
            range_unavailable: 2,
            reversed_timestamps: 3,
            invalid_conversion: 4,
        };
        let expected = json!({
            "mapping_failed": 1, "range_unavailable": 2,
            "reversed_timestamps": 3, "invalid_conversion": 4,
        });
        let limit = json!(66667);
        let sample = GpuFrameSample {
            duration_ns: 1001,
            phase_ns: None,
            submitted_frame: Some(87),
            readback_gap_frames: Some(2),
        };
        let report = gpu_window(Some((1, 1001)), losses, [&sample].into_iter(), &limit);
        assert_eq!(report["readback_losses"], expected);
        assert_eq!(report["samples"], 1);
        assert_eq!(report["p95_us"], 2);
        assert_eq!(report["limit_us"], limit);
        assert_eq!(report["duration_ns"], json!([1001]));
        assert_eq!(report["submitted_frame"], json!([87]));
        assert_eq!(report["readback_gap_frames"], json!([2]));

        let lost = gpu_window(None, losses, std::iter::empty(), &limit);
        assert_eq!(lost["readback_losses"], expected);
        assert_eq!(lost["samples"], 0);
        assert!(lost["p95_us"].is_null());
        assert_eq!(lost["duration_ns"], json!([]));
        assert_eq!(lost["submitted_frame"], json!([]));
        assert_eq!(lost["readback_gap_frames"], json!([]));
        assert!(lost["phases"].is_null());
        assert!(gpu_window(None, Default::default(), std::iter::empty(), &limit).is_null());
    }

    #[test]
    fn missing_phase_markers_never_move_the_reported_frame_percentile() {
        let mut samples: Vec<_> = (1..=20)
            .map(|ns| {
                let mut phases = [0; GPU_PHASES];
                phases[0] = ns;
                GpuFrameSample {
                    duration_ns: ns,
                    phase_ns: Some(phases),
                    submitted_frame: None,
                    readback_gap_frames: None,
                }
            })
            .collect();
        samples[0].phase_ns = None;
        let report = |samples: &[GpuFrameSample]| {
            gpu_window(
                Some((20, 19)),
                Default::default(),
                samples.iter(),
                &json!(66667),
            )
        };
        let window = report(&samples);
        assert_eq!(window["samples"], 20);
        assert_eq!(window["phases"]["samples"], 19);
        let split = window["phases"]["at_frame_p95_ns"].as_object().unwrap();
        assert_eq!(
            split.values().map(|ns| ns.as_u64().unwrap()).sum::<u64>(),
            19
        );
        samples[18].phase_ns = None;
        let window = report(&samples);
        assert_eq!(window["phases"]["samples"], 18);
        assert!(window["phases"]["at_frame_p95_ns"].is_null());
    }
}
