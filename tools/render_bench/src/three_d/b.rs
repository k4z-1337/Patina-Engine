//! Gate-only B client. Each invocation loads exactly one canonical input.
#![recursion_limit = "256"]
#[path = "../alloc.rs"]
mod alloc;
#[cfg(target_family = "wasm")]
mod browser;
mod common;
pub mod input;
mod lean;
#[cfg(not(target_family = "wasm"))]
mod native;

use common::{Request, Sample, elapsed};
use engine_gpu::{BackendKind, CapturedImageRgba8, CompletedCapture, GpuDevice, NegotiationPolicy};
use engine_gpu_3d::Frame3dStats;
use input::Fixture;
use lean::Lean;
use serde_json::{Value, json};
use std::sync::OnceLock;
use web_time::Instant;

#[global_allocator]
static ALLOCATOR: alloc::Counting = alloc::Counting;

struct Errors;
static ERROR: OnceLock<String> = OnceLock::new();
impl log::Log for Errors {
    fn enabled(&self, m: &log::Metadata<'_>) -> bool {
        m.level() <= log::Level::Error
    }
    fn log(&self, r: &log::Record<'_>) {
        if self.enabled(r.metadata())
            && (r.target().starts_with("engine_gpu") || r.target().starts_with("wgpu::backend"))
        {
            let _ = ERROR.set(format!("{}: {}", r.target(), r.args()));
        }
    }
    fn flush(&self) {}
}

fn monitor() -> Result<(), String> {
    log::set_logger(&Errors).map_err(|e| e.to_string())?;
    log::set_max_level(log::LevelFilter::Error);
    Ok(())
}

fn policy(request: &Request) -> NegotiationPolicy {
    NegotiationPolicy {
        request_timestamps: request.timestamps(),
        ..Default::default()
    }
}

fn check(gpu: &GpuDevice, request: &Request) -> Result<(), String> {
    if let Some(detail) = ERROR.get() {
        return Err(detail.clone());
    }
    if gpu.is_device_lost() {
        return Err("device lost during measurement".into());
    }
    let caps = gpu.capabilities();
    let backend = match caps.backend {
        BackendKind::Vulkan => "vulkan",
        BackendKind::Dx12 => "dx12",
        BackendKind::BrowserWebGpu => "webgpu",
        BackendKind::Gl if cfg!(target_family = "wasm") => "webgl2",
        BackendKind::Gl => "gl",
        _ => return Err(format!("unplanned backend {:?}", caps.backend)),
    };
    request.check_device(
        backend,
        &caps.adapter_name,
        &format!("{:?}", caps.device_kind),
    )
}

fn tagged(
    mut ready: Vec<CompletedCapture>,
    frame: u64,
    tick: u64,
    size: [u32; 2],
) -> Result<CapturedImageRgba8, String> {
    if ready.len() != 1 {
        return Err(format!(
            "expected one capture for {frame}, got {}",
            ready.len()
        ));
    }
    let item = ready.remove(0);
    if item.tag.origin != [0, 0]
        || item.tag.size != size
        || item.tag.frame_index != frame
        || item.tag.sim_tick != tick
        || [item.image.width, item.image.height] != size
    {
        return Err(format!(
            "wrong capture {:?} for frame {frame}, tick {tick}, size {size:?}",
            item.tag
        ));
    }
    Ok(item.image)
}

fn raw_digest(image: &CapturedImageRgba8) -> String {
    engine_core::digest::sha256_hex(&image.rgba8)
}

fn recovery(result: &engine_gpu::RecoveryReport, epoch: u32) -> Result<Value, String> {
    if Some(result.recovery_epoch) != epoch.checked_add(1) {
        return Err("recovery epoch did not advance exactly once".into());
    }
    Ok(
        json!({"simulated":true,"recreated_epoch":result.recovery_epoch,
       "restored_buffer_uploads":result.restored_buffer_uploads,"restored_texture_uploads":result.restored_texture_uploads,
       "recreated_buffers":result.recreated_buffers,"recreated_textures":result.recreated_textures}),
    )
}

fn counter(snapshot: u64, current: u64) -> Result<u64, String> {
    current
        .checked_sub(snapshot)
        .ok_or_else(|| "clock or counter moved backwards".to_owned())
}

fn draw(
    gpu: &mut GpuDevice,
    client: &mut Lean,
    fixture: &Fixture,
    frame: u32,
) -> Result<(Sample, Frame3dStats), String> {
    let initial = alloc::snapshot();
    let start = Instant::now();
    client.prepare(fixture)?;
    let prep_ns = elapsed(start)?;
    let mut encoder = gpu.create_encoder("B ordinary");
    let stats = client.encode(gpu, &mut encoder)?;
    let encoded = elapsed(start)?;
    gpu.try_submit(encoder).map_err(|e| e.to_string())?;
    let cpu_ns = elapsed(start)?;
    let (allocs, alloc_bytes) = {
        let end = alloc::snapshot();
        (
            Some(counter(initial.0, end.0)?),
            Some(counter(initial.1, end.1)?),
        )
    };
    Ok((
        Sample {
            frame,
            prep_ns,
            encode_ns: counter(prep_ns, encoded)?,
            submit_ns: counter(encoded, cpu_ns)?,
            cpu_ns,
            idle_ns: None,
            allocs,
            alloc_bytes,
        },
        stats,
    ))
}

fn evidence(
    request: &Request,
    gpu: &GpuDevice,
    fixture: &Fixture,
    client: &Lean,
    stats: &Frame3dStats,
    image: &CapturedImageRgba8,
) -> Result<Value, String> {
    check(gpu, request)?;
    let report = gpu.diagnostic_report();
    let name = &report.capabilities.adapter_name;
    let driver = format!("{} {}", report.driver, report.driver_info);
    let observed = json!({
        "schema":1,"side":"B",
        "revision":option_env!("PATINA_GATE_REVISION").unwrap_or("development"),
        "profile":if cfg!(debug_assertions) {"debug"}else{"release"},
        "warmup":request.counts().0,
        "width":image.width,"height":image.height,
        "input_sha256":fixture.digest,"rgba_sha256":raw_digest(image),"capture_sha256":image.sha256_hex(),
        "items":u32::try_from(fixture.items.len()).map_err(|_|"item count overflow")?,
        "triangles":fixture.triangles,
        "lights":u32::try_from(fixture.lights.len()).map_err(|_|"light count overflow")?,
        "adapter":if name.trim().is_empty(){"unexposed"}else{name.as_str()},
        "driver":if driver.trim().is_empty(){"unexposed"}else{driver.trim()},
        "software":request.device_class=="software",
        "capabilities":report,"stats":stats,
        "settings":client.settings(), "counters":client.counters(stats)?,
        "capture":"separate tagged offscreen frame, RGBA8",
    });
    let mut value = serde_json::to_value(request).map_err(|e| e.to_string())?;
    if let (Value::Object(fields), Value::Object(data)) = (&mut value, observed) {
        fields.extend(data)
    } else {
        return Err("invalid report fields".into());
    }
    Ok(value)
}

#[cfg(not(target_family = "wasm"))]
fn main() -> std::process::ExitCode {
    match native::run() {
        Ok(()) => std::process::ExitCode::SUCCESS,
        Err(e) => {
            eprintln!("3D benchmark B: {e}");
            std::process::ExitCode::FAILURE
        }
    }
}

#[cfg(target_family = "wasm")]
fn main() {}

#[cfg(test)]
mod tests {
    use super::*;
    use engine_gpu::CaptureFrameTag;
    #[test]
    fn rejects_stale_missing_duplicate_and_wrong_size_captures() {
        let make = || CompletedCapture {
            tag: CaptureFrameTag {
                frame_index: 3,
                sim_tick: 4,
                origin: [0, 0],
                size: [1, 1],
            },
            image: CapturedImageRgba8::new(1, 1, vec![0; 4]).unwrap(),
        };
        assert!(tagged(vec![make()], 3, 4, [1, 1]).is_ok());
        assert!(tagged(Vec::new(), 3, 4, [1, 1]).is_err());
        assert!(tagged(vec![make(), make()], 3, 4, [1, 1]).is_err());
        assert!(tagged(vec![make()], 2, 4, [1, 1]).is_err());
        assert!(tagged(vec![make()], 3, 5, [1, 1]).is_err());
        assert!(tagged(vec![make()], 3, 4, [2, 1]).is_err());
        assert_eq!(counter(5, (1u64 << 32) + 5), Ok(1u64 << 32));
        assert!(counter(10, 9).is_err());
    }
}
