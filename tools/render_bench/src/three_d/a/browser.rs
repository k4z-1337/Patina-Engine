//! Browser-only control for A. Offscreen CPU returns, rAF cadence, readbacks and presentation
//! are different observations, as for B. No inferred browser queue fence.
//!
//! engine_render creates browser devices only for a winit window. This client builds the
//! same `GpuContext` from the `#proof` canvas instead: WebGPU detection with WebGL2 fallback,
//! a surface-compatible high-performance adapter, no optional features, and the limits
//! engine_render requests per backend (all WebGPU limits, WebGL2 downlevel defaults).
use crate::{
    Sample, check,
    common::{Request, elapsed},
    draw, encode_png, evidence,
    input::Fixture,
    integrated::{Frame, Integrated},
    monitor, raw_digest,
};
use engine_render::{ExternalTarget, GpuContext, choose_surface_format};
use glam::UVec2;
use js_sys::{Object, Promise, Reflect, Uint8Array};
use serde_json::{Value, json};
use std::sync::{Arc, Mutex};
use wasm_bindgen::{JsCast, prelude::*};
use wasm_bindgen_futures::JsFuture;
use web_sys::{HtmlCanvasElement, VisibilityState};
use web_time::Instant;

fn visible() -> Result<web_sys::Window, String> {
    let w = web_sys::window().ok_or("no browser window")?;
    if w.document().ok_or("no document")?.visibility_state() != VisibilityState::Visible {
        return Err("hidden page".into());
    }
    Ok(w)
}

async fn next_frame() -> Result<(), String> {
    let w = visible()?;
    let p = Promise::new(&mut |resolve, reject| {
        if let Err(e) = w.request_animation_frame(&resolve) {
            let _ = reject.call1(&JsValue::UNDEFINED, &e);
        }
    });
    JsFuture::from(p)
        .await
        .map_err(|e| format!("requestAnimationFrame: {e:?}"))?;
    visible()?;
    Ok(())
}

fn linear_bytes() -> Result<u64, String> {
    // The JS reflection API exposes byteLength as a Number. Convert directly to a
    // checked integer. Never round-trip a pointer, an offset or a protocol field.
    let read = |source: &JsValue, key: &str| {
        Reflect::get(source, &JsValue::from_str(key)).map_err(|_| format!("missing {key}"))
    };
    let bytes = read(&read(&wasm_bindgen::memory(), "buffer")?, "byteLength")?;
    let size = js_sys::BigInt::new(&bytes).map_err(|_| "non-integral memory size")?;
    u64::try_from(size).map_err(|_| "linear memory size overflow".into())
}

async fn context(
    canvas: HtmlCanvasElement,
) -> Result<(GpuContext, wgpu::Surface<'static>), String> {
    let mut desc = wgpu::InstanceDescriptor::new_without_display_handle();
    desc.backends = wgpu::Backends::BROWSER_WEBGPU | wgpu::Backends::GL;
    let instance = wgpu::util::new_instance_with_webgpu_detection(desc).await;
    let surface = instance
        .create_surface(wgpu::SurfaceTarget::Canvas(canvas))
        .map_err(|e| format!("canvas surface: {e}"))?;
    let adapter = instance
        .request_adapter(&wgpu::RequestAdapterOptions {
            power_preference: wgpu::PowerPreference::HighPerformance,
            force_fallback_adapter: false,
            compatible_surface: Some(&surface),
            apply_limit_buckets: false,
        })
        .await
        .map_err(|e| format!("no adapter: {e}"))?;
    let available = adapter.limits();
    let required_limits = match adapter.get_info().backend {
        wgpu::Backend::BrowserWebGpu => available,
        wgpu::Backend::Gl => wgpu::Limits::downlevel_webgl2_defaults().using_resolution(available),
        _ => wgpu::Limits::downlevel_defaults().using_resolution(available),
    };
    let (device, queue) = adapter
        .request_device(&wgpu::DeviceDescriptor {
            label: Some("engine_render_device"),
            required_features: wgpu::Features::empty(),
            required_limits,
            experimental_features: wgpu::ExperimentalFeatures::disabled(),
            memory_hints: wgpu::MemoryHints::Performance,
            trace: wgpu::Trace::Off,
        })
        .await
        .map_err(|e| format!("request device: {e}"))?;
    Ok((
        GpuContext {
            instance,
            adapter,
            device,
            queue,
        },
        surface,
    ))
}

/// Copy the offscreen output and wait for the mapping on animation callbacks.
async fn read(gpu: &GpuContext, texture: &wgpu::Texture) -> Result<Vec<u8>, String> {
    let (width, height) = (texture.width(), texture.height());
    let unpadded = width.checked_mul(4).ok_or("row overflow")?;
    let padded = unpadded
        .div_ceil(wgpu::COPY_BYTES_PER_ROW_ALIGNMENT)
        .checked_mul(wgpu::COPY_BYTES_PER_ROW_ALIGNMENT)
        .ok_or("row overflow")?;
    let size = u64::from(padded)
        .checked_mul(u64::from(height))
        .ok_or("readback size overflow")?;
    let buffer = gpu.device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("render_bench_3d_a_readback"),
        size,
        usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
        mapped_at_creation: false,
    });
    let mut encoder = gpu
        .device
        .create_command_encoder(&wgpu::CommandEncoderDescriptor {
            label: Some("render_bench_3d_a_readback"),
        });
    encoder.copy_texture_to_buffer(
        wgpu::TexelCopyTextureInfo {
            texture,
            mip_level: 0,
            origin: wgpu::Origin3d::ZERO,
            aspect: wgpu::TextureAspect::All,
        },
        wgpu::TexelCopyBufferInfo {
            buffer: &buffer,
            layout: wgpu::TexelCopyBufferLayout {
                offset: 0,
                bytes_per_row: Some(padded),
                rows_per_image: Some(height),
            },
        },
        wgpu::Extent3d {
            width,
            height,
            depth_or_array_layers: 1,
        },
    );
    gpu.queue.submit(std::iter::once(encoder.finish()));
    let done = Arc::new(Mutex::new(None));
    let signal = Arc::clone(&done);
    buffer.map_async(wgpu::MapMode::Read, .., move |result| {
        if let Ok(mut slot) = signal.lock() {
            *slot = Some(result);
        }
    });
    for _ in 0..300 {
        let _ = gpu.device.poll(wgpu::PollType::Poll);
        let result = done.lock().map_err(|_| "readback lock poisoned")?.take();
        if let Some(result) = result {
            result.map_err(|e| format!("buffer map failed: {e}"))?;
            let (row, stride, rows) = (
                usize::try_from(unpadded).map_err(|_| "row exceeds memory")?,
                usize::try_from(padded).map_err(|_| "row exceeds memory")?,
                usize::try_from(height).map_err(|_| "image exceeds memory")?,
            );
            let mapped = buffer
                .get_mapped_range(..)
                .map_err(|e| format!("mapped range unavailable: {e:?}"))?;
            let mut out = Vec::with_capacity(row.checked_mul(rows).ok_or("image overflow")?);
            for chunk in mapped.chunks(stride).take(rows) {
                out.extend_from_slice(chunk.get(..row).ok_or("short readback row")?);
            }
            drop(mapped);
            buffer.unmap();
            return Ok(out);
        }
        next_frame().await?;
    }
    Err("readback not mapped after 300 callbacks".into())
}

async fn capture(client: &mut Integrated, f: &Fixture) -> Result<(Frame, Vec<u8>), String> {
    if f.tick != client.tick() {
        return Err(format!(
            "integrated prepared tick {}, requested {}",
            client.tick(),
            f.tick
        ));
    }
    client.prepare(f)?;
    let stats = client.render()?;
    let rgba = read(client.renderer.gpu(), client.texture()).await?;
    Ok((stats, rgba))
}

async fn proof(
    client: &mut Integrated,
    request: &Request,
    f: &Fixture,
) -> Result<(Frame, Vec<u8>, Value), String> {
    let (stats, image) = capture(client, f).await?;
    let mut detail = match request.scene.as_str() {
        "resize" => {
            client.resize(640, 360)?;
            let (_, large) = capture(client, f).await?;
            client.resize(f.width, f.height)?;
            json!({"large_sha256":raw_digest(&large),"intermediate":[640, 360],
                "intermediate_nonblank":large.as_chunks::<4>().0.iter().any(|px|px[..3]!=[0,0,0])})
        }
        "recovery" => {
            client.lose();
            for _ in 0..300 {
                if client.renderer.is_device_lost() {
                    break;
                }
                next_frame().await?;
            }
            client.recover().await?
        }
        _ => return Ok((stats, image, Value::Null)),
    };
    let (after_stats, after) = capture(client, f).await?;
    detail["before_sha256"] = json!(raw_digest(&image));
    detail["match"] = json!(after == image);
    detail["stats_match"] = json!(after_stats == stats);
    Ok((after_stats, after, detail))
}

/// One frame of the same renderer into the canvas surface, independent of offscreen costs.
async fn present(
    client: &mut Integrated,
    surface: &wgpu::Surface<'static>,
    f: &Fixture,
) -> Result<Value, String> {
    let gpu = client.renderer.gpu();
    let caps = surface.get_capabilities(&gpu.adapter);
    let format = choose_surface_format(&caps.formats, false).ok_or("no surface format")?;
    let alpha_mode = if caps.alpha_modes.contains(&wgpu::CompositeAlphaMode::Opaque) {
        wgpu::CompositeAlphaMode::Opaque
    } else {
        *caps.alpha_modes.first().ok_or("no surface alpha mode")?
    };
    let mut config = surface
        .get_default_config(&gpu.adapter, f.width, f.height)
        .ok_or("surface unsupported by the adapter")?;
    config.format = format;
    config.alpha_mode = alpha_mode;
    config.present_mode = wgpu::PresentMode::AutoVsync;
    surface.configure(&gpu.device, &config);
    next_frame().await?;
    let frame = match surface.get_current_texture() {
        wgpu::CurrentSurfaceTexture::Success(frame)
        | wgpu::CurrentSurfaceTexture::Suboptimal(frame) => frame,
        other => return Err(format!("surface not ready: {other:?}")),
    };
    let target = ExternalTarget {
        view: frame
            .texture
            .create_view(&wgpu::TextureViewDescriptor::default()),
        size: UVec2::new(f.width, f.height),
        format,
    };
    client.prepare(f)?;
    let stats = client.render_into(&target)?;
    client.renderer.gpu().queue.present(frame);
    next_frame().await?;
    Ok(
        json!({"size":[f.width,f.height],"format":format!("{format:?}"),"alpha":format!("{alpha_mode:?}"),
        "stats":stats.json(),
        "scope":"Independent surface frame from the same renderer, excluded from offscreen costs. Recovery presentation precedes device loss."}),
    )
}

async fn run(text: &str) -> Result<(Value, Vec<u8>, [u32; 2]), String> {
    monitor()?;
    let request = Request::parse(text)?;
    let linear_start = linear_bytes()?;
    let start = Instant::now();
    let f = request.fixture()?;
    let canvas = visible()?
        .document()
        .and_then(|d| d.get_element_by_id("proof"))
        .and_then(|x| x.dyn_into::<HtmlCanvasElement>().ok())
        .ok_or("expected #proof canvas")?;
    canvas.set_width(f.width);
    canvas.set_height(f.height);
    let (gpu, surface) = context(canvas).await?;
    check(&gpu, false, &request)?;
    let mut client = Integrated::new(gpu, &f)?;
    let startup = elapsed(start)?;
    let linear_upload = linear_bytes()?;
    let mut presentation = if request.scene == "recovery" {
        Some(present(&mut client, &surface, &f).await?)
    } else {
        None
    };
    let proof_start = Instant::now();
    let (stats, image, diagnostic) = proof(&mut client, &request, &f).await?;
    let proof_ns = elapsed(proof_start)?;
    let (warmup, count) = request.counts();
    let mut first = None;
    for i in 0..warmup {
        next_frame().await?;
        let (sample, _) = draw(&mut client, &f, i)?;
        if i == 0 {
            first = Some(sample.cpu_ns)
        }
    }
    let mut samples: Vec<Sample> = Vec::new();
    let mut cadence = Vec::new();
    let mut changed = 0u32;
    if count > 0 {
        next_frame().await?;
        let mut last = Instant::now();
        for i in 0..count {
            let (sample, current) = draw(&mut client, &f, i)?;
            samples.push(sample);
            if current != stats {
                changed = changed.checked_add(1).ok_or("frame count overflow")?
            }
            next_frame().await?;
            let now = Instant::now();
            cadence.push(
                u64::try_from(now.duration_since(last).as_nanos())
                    .map_err(|_| "callback interval overflow")?,
            );
            last = now;
        }
    }
    let linear_steady = linear_bytes()?;
    let mut record = evidence(&request, &client, &f, &stats, &image)?;
    if presentation.is_none() {
        presentation = Some(present(&mut client, &surface, &f).await?)
    }
    check(
        client.renderer.gpu(),
        client.renderer.is_device_lost(),
        &request,
    )?;
    let size = client.size();
    let teardown = client.destroy();
    next_frame().await?;
    if let Some(detail) = crate::ERROR.get() {
        return Err(detail.clone());
    }
    record["samples"] = json!(samples);
    record["stats_changed_frames"] = json!(changed);
    record["intervals_ns"] = json!([]);
    record["gpu"] = json!({"requested":false,"timestamps_requested_by_mode":request.timestamps(),
        "reason":"engine_render requests timestamp queries and runs its phase timer only in its profiling build. This client is unprofiled, so no A GPU durations exist."});
    record["startup_ns"] = json!(startup);
    record["proof_including_readback_ns"] = json!(proof_ns);
    record["first_warm_frame_ns"] = json!(first);
    record["diagnostic"] = diagnostic;
    record["memory"] = json!({"teardown":teardown,
        "wasm_bytes":{"start":linear_start,"uploaded":linear_upload,"steady":linear_steady,"high_water_before_export":linear_bytes()?},
        "scope":"Rust allocation requests only. No GPU allocator report in the browser. Process RSS and physical GPU residency not available."});
    record["environment"] = json!({"offscreen":true,"visible":true,"vsync_requested":true,"presentation":presentation,
        "callback_ns":cadence,"scope":"Offscreen CPU submit only. Animation callbacks are not a completion fence or presentation timing."});
    Ok((record, image, size))
}

#[wasm_bindgen]
pub async fn measure(text: &str) -> Result<JsValue, JsValue> {
    console_error_panic_hook::set_once();
    let (record, image, [width, height]) = run(text).await.map_err(|e| JsValue::from_str(&e))?;
    let result = Object::new();
    let report =
        serde_json::to_string_pretty(&record).map_err(|e| JsValue::from_str(&e.to_string()))?;
    let png = encode_png(width, height, &image).map_err(|e| JsValue::from_str(&e))?;
    Reflect::set(&result, &"report".into(), &report.into())?;
    Reflect::set(&result, &"rgba".into(), &Uint8Array::from(image.as_slice()))?;
    Reflect::set(&result, &"png".into(), &Uint8Array::from(png.as_slice()))?;
    Ok(result.into())
}
