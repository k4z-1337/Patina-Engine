//! Gate-only A client: `engine_render` with `mesh3d`, as a game drives it. Each invocation
//! loads exactly one canonical input. No renderer code changes for this client.
#![recursion_limit = "256"]
#[path = "../alloc.rs"]
mod alloc;
#[cfg(target_family = "wasm")]
#[path = "a/browser.rs"]
mod browser;
// B's per-stage sample and timestamp tag check are unused by A, whose renderer
// records and submits in one call and has no timestamp queries in this build.
#[allow(dead_code)]
mod common;
pub mod input;
#[path = "a/integrated.rs"]
mod integrated;
#[cfg(not(target_family = "wasm"))]
#[path = "a/native.rs"]
mod native;

use common::{Request, elapsed};
use engine_render::GpuContext;
use input::Fixture;
use integrated::{Frame, Integrated};
use serde::Serialize;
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
            && (r.target().starts_with("engine_render") || r.target().starts_with("wgpu"))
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

/// The planned backend label of the active device. GL on the web is the WebGL2 fallback.
fn backend_label(backend: wgpu::Backend) -> Result<&'static str, String> {
    Ok(match backend {
        wgpu::Backend::Vulkan => "vulkan",
        wgpu::Backend::Dx12 => "dx12",
        wgpu::Backend::BrowserWebGpu => "webgpu",
        wgpu::Backend::Gl if cfg!(target_family = "wasm") => "webgl2",
        wgpu::Backend::Gl => "gl",
        other => return Err(format!("unplanned backend {other:?}")),
    })
}

fn check(gpu: &GpuContext, lost: bool, request: &Request) -> Result<(), String> {
    if let Some(detail) = ERROR.get() {
        return Err(detail.clone());
    }
    if lost {
        return Err("device lost during measurement".into());
    }
    let info = gpu.adapter.get_info();
    request.check_device(
        backend_label(info.backend)?,
        &info.name,
        &format!("{:?}", info.device_type),
    )
}

fn raw_digest(rgba8: &[u8]) -> String {
    engine_core::digest::sha256_hex(rgba8)
}

fn counter(snapshot: u64, current: u64) -> Result<u64, String> {
    current
        .checked_sub(snapshot)
        .ok_or_else(|| "clock or counter moved backwards".to_owned())
}

/// One CPU frame. `Renderer::render_to_external` records and submits in a single call, so
/// A reports their sum as `render_ns` and leaves the two separate stages unavailable.
#[derive(Serialize, Debug)]
pub struct Sample {
    pub frame: u32,
    pub prep_ns: u64,
    pub encode_ns: Option<u64>,
    pub submit_ns: Option<u64>,
    pub render_ns: u64,
    pub cpu_ns: u64,
    pub idle_ns: Option<u64>,
    pub allocs: Option<u64>,
    pub alloc_bytes: Option<u64>,
}

/// Extract from the ECS world as a game frame does, then record and submit the frame.
fn draw(client: &mut Integrated, fixture: &Fixture, frame: u32) -> Result<(Sample, Frame), String> {
    let initial = alloc::snapshot();
    let start = Instant::now();
    client.prepare(fixture)?;
    let prep_ns = elapsed(start)?;
    let stats = client.render()?;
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
            encode_ns: None,
            submit_ns: None,
            render_ns: counter(prep_ns, cpu_ns)?,
            cpu_ns,
            idle_ns: None,
            allocs,
            alloc_bytes,
        },
        stats,
    ))
}

/// Adapter identity plus the selected backend where `browser.mjs` expects it.
fn capabilities(gpu: &GpuContext) -> Value {
    let info = gpu.adapter.get_info();
    let limits = gpu.device.limits();
    json!({
        "adapter":{"name":info.name,"vendor":info.vendor,"device":info.device,
            "device_type":format!("{:?}",info.device_type),"driver":info.driver,
            "driver_info":info.driver_info,"backend":format!("{:?}",info.backend)},
        "capabilities":{"backend":format!("{:?}",info.backend),
            "adapter_name":info.name,
            "device_kind":format!("{:?}",info.device_type),
            "max_texture_dimension_2d":limits.max_texture_dimension_2d,
            "max_storage_buffers_per_shader_stage":limits.max_storage_buffers_per_shader_stage,
            "features":format!("{:?}",gpu.device.features()),
            "sprite_arrays":gpu.supports_sprite_arrays()},
        "scope":"wgpu adapter information and the limits engine_render negotiated.",
    })
}

fn evidence(
    request: &Request,
    client: &Integrated,
    fixture: &Fixture,
    stats: &Frame,
    image: &[u8],
) -> Result<Value, String> {
    let gpu = client.renderer.gpu();
    check(gpu, client.renderer.is_device_lost(), request)?;
    let info = gpu.adapter.get_info();
    let driver = format!("{} {}", info.driver, info.driver_info);
    let [width, height] = client.size();
    let observed = json!({
        "schema":1,"side":"A",
        "revision":option_env!("PATINA_GATE_REVISION").unwrap_or("development"),
        "profile":if cfg!(debug_assertions) {"debug"}else{"release"},
        "warmup":request.counts().0,
        "width":width,"height":height,
        "input_sha256":fixture.digest,"rgba_sha256":raw_digest(image),
        "items":u32::try_from(fixture.items.len()).map_err(|_|"item count overflow")?,
        "triangles":fixture.triangles,
        "lights":u32::try_from(fixture.lights.len()).map_err(|_|"light count overflow")?,
        "adapter":if info.name.trim().is_empty(){"unexposed"}else{info.name.as_str()},
        "driver":if driver.trim().is_empty(){"unexposed"}else{driver.trim()},
        "software":request.device_class=="software",
        "capabilities":capabilities(gpu),"stats":stats.json(),
        "settings":client.settings(), "counters":client.counters(stats)?,
        "capture":"separate offscreen frame through render_to_external into Rgba8Unorm, copied after that frame",
    });
    let mut value = serde_json::to_value(request).map_err(|e| e.to_string())?;
    if let (Value::Object(fields), Value::Object(data)) = (&mut value, observed) {
        fields.extend(data)
    } else {
        return Err("invalid report fields".into());
    }
    Ok(value)
}

/// One RGBA8 PNG with only IHDR, IDAT and IEND, as `compare.py` and `pixels.py` read it.
fn encode_png(width: u32, height: u32, rgba8: &[u8]) -> Result<Vec<u8>, String> {
    let expected = u64::from(width)
        .checked_mul(u64::from(height))
        .and_then(|n| n.checked_mul(4))
        .ok_or("image size overflow")?;
    if u64::try_from(rgba8.len()).map_err(|_| "image too large")? != expected {
        return Err("image length differs from dimensions".into());
    }
    let mut out = Vec::new();
    let mut encoder = png::Encoder::new(&mut out, width, height);
    encoder.set_color(png::ColorType::Rgba);
    encoder.set_depth(png::BitDepth::Eight);
    let mut writer = encoder.write_header().map_err(|e| e.to_string())?;
    writer.write_image_data(rgba8).map_err(|e| e.to_string())?;
    writer.finish().map_err(|e| e.to_string())?;
    Ok(out)
}

#[cfg(not(target_family = "wasm"))]
fn main() -> std::process::ExitCode {
    match native::run() {
        Ok(()) => std::process::ExitCode::SUCCESS,
        Err(e) => {
            eprintln!("3D benchmark A: {e}");
            std::process::ExitCode::FAILURE
        }
    }
}

#[cfg(target_family = "wasm")]
fn main() {}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn counters_and_images_are_checked() {
        assert_eq!(counter(5, (1u64 << 32) + 5), Ok(1u64 << 32));
        assert!(counter(10, 9).is_err());
        assert!(encode_png(2, 1, &[0; 8]).is_ok());
        assert!(encode_png(2, 1, &[0; 7]).is_err());
        assert!(encode_png(u32::MAX, u32::MAX, &[]).is_err());
        assert_eq!(backend_label(wgpu::Backend::Vulkan), Ok("vulkan"));
        assert!(backend_label(wgpu::Backend::Metal).is_err());
    }
}
