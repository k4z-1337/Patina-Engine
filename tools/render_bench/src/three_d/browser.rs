//! Browser-only control. Offscreen CPU returns, rAF cadence, readbacks and presentation
//! are different observations. No wgpu interop or inferred browser queue fence.
use crate::{
    check,
    common::{Request, check_tags, elapsed},
    draw, evidence,
    input::Fixture,
    lean::Lean,
    monitor, policy, tagged,
};
use engine_gpu::{
    AsyncTimestampRing, CaptureRing, CapturedImageRgba8, GpuDevice, SurfaceConfig, SurfaceContext,
};
use engine_gpu_3d::Frame3dStats;
use js_sys::{Object, Promise, Reflect, Uint8Array};
use serde_json::{Value, json};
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

async fn capture(
    gpu: &mut GpuDevice,
    client: &mut Lean,
    tag: u64,
    tick: u64,
    size: [u32; 2],
) -> Result<(Frame3dStats, CapturedImageRgba8), String> {
    let mut ring = CaptureRing::new(1);
    let stats = client.capture(gpu, &mut ring, tag, tick)?;
    for _ in 0..300 {
        next_frame().await?;
        let ready = ring.poll_ready(gpu).map_err(|e| e.to_string())?;
        if !ready.is_empty() {
            ring.destroy(gpu);
            return Ok((stats, tagged(ready, tag, tick, size)?));
        }
    }
    ring.destroy(gpu);
    Err(format!(
        "capture {tag} at tick {tick} not ready after 300 callbacks"
    ))
}

async fn proof(
    gpu: &mut GpuDevice,
    client: &mut Lean,
    request: &Request,
    f: &Fixture,
) -> Result<(Frame3dStats, CapturedImageRgba8, Value), String> {
    let size = [f.width, f.height];
    let (stats, image) = capture(gpu, client, 1, f.tick, size).await?;
    let mut detail = match request.scene.as_str() {
        "resize" => {
            client.resize(gpu, 640, 360)?;
            let (_, large) = capture(gpu, client, 2, f.tick, [640, 360]).await?;
            client.resize(gpu, f.width, f.height)?;
            json!({"large_sha256":crate::raw_digest(&large),"intermediate":[large.width,large.height],"intermediate_nonblank":large.rgba8.as_chunks::<4>().0.iter().any(|px|px[..3]!=[0,0,0])})
        }
        "recovery" => {
            let previous = gpu.diagnostic_report().clone();
            let epoch = gpu.recovery_epoch();
            gpu.simulate_device_loss();
            if !gpu.is_device_lost() {
                return Err("loss was not observed".into());
            }
            let result = gpu.recreate_device().await.map_err(|e| e.to_string())?;
            if previous != *gpu.diagnostic_report() {
                return Err("adapter or capabilities changed on simulated recovery".into());
            }
            crate::recovery(&result, epoch)?
        }
        _ => return Ok((stats, image, Value::Null)),
    };
    client.prepare(f)?;
    let (after_stats, after) = capture(gpu, client, 3, f.tick, size).await?;
    detail["before_sha256"] = json!(crate::raw_digest(&image));
    detail["match"] = json!(after.rgba8 == image.rgba8);
    detail["stats_match"] = json!(after_stats == stats);
    Ok((after_stats, after, detail))
}

async fn present(
    gpu: &mut GpuDevice,
    surface: &mut SurfaceContext,
    f: &Fixture,
) -> Result<Value, String> {
    let mut client = Lean::new_for_surface(gpu, f, surface.format())?;
    next_frame().await?;
    let frame = surface
        .acquire(gpu)
        .map_err(|e| e.to_string())?
        .ok_or("surface not ready")?;
    let (stats, _) = client
        .renderer
        .render_frame(gpu, &client.scene, Some(&frame))
        .map_err(|e| e.to_string())?;
    gpu.present(frame);
    next_frame().await?;
    let freed = client.destroy(gpu)?;
    Ok(
        json!({"size":surface.size(),"format":format!("{:?}",surface.format()),"handles":freed,"stats":stats,
        "scope":"Independent surface frame, excluded from offscreen costs. Recovery presentation precedes simulated loss."}),
    )
}

async fn timestamps(
    gpu: &mut GpuDevice,
    client: &mut Lean,
    f: &Fixture,
    count: u32,
) -> Result<Value, String> {
    let mut ring = AsyncTimestampRing::new(8);
    let mut passes = Vec::new();
    let mut dropped = Vec::new();
    for i in 0..count {
        next_frame().await?;
        passes.extend(ring.poll_completed(gpu).map_err(|e| e.to_string())?);
        client.prepare(f)?;
        let mut encoder = gpu.create_encoder("B pass timing");
        client.encode(gpu, &mut encoder)?;
        if !ring
            .submit_timed_async(gpu, u64::from(i), encoder)
            .map_err(|e| e.to_string())?
        {
            dropped.push(i);
        }
    }
    for _ in 0..300 {
        next_frame().await?;
        passes.extend(ring.poll_completed(gpu).map_err(|e| e.to_string())?);
        if passes.len().checked_add(dropped.len()) == usize::try_from(count).ok() {
            break;
        }
    }
    ring.destroy();
    check_tags(count, passes.iter().map(|s| s.0), &dropped)?;
    Ok(
        json!({"requested":true,"passes":passes,"dropped":dropped,"spans_ns":null,
        "bracket_unavailable":"No whole-frame bracket or queue depth verification in the browser.",
        "scope":"AsyncTimestampRing only. CPU-only pass results have no GPU durations."}),
    )
}

async fn run(text: &str) -> Result<(Value, CapturedImageRgba8), String> {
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
    let config = SurfaceConfig {
        width: f.width,
        height: f.height,
        vsync: true,
        prefer_srgb: false,
    };
    let (mut gpu, mut surface) = GpuDevice::new_for_canvas(canvas, &config, &policy(&request))
        .await
        .map_err(|e| e.to_string())?;
    check(&gpu, &request)?;
    let mut presentation = if request.scene == "recovery" {
        Some(present(&mut gpu, &mut surface, &f).await?)
    } else {
        None
    };
    let baseline = gpu.memory_stats();
    let mut client = Lean::new(&mut gpu, &f)?;
    let uploaded = gpu.memory_stats();
    let startup = elapsed(start)?;
    let linear_upload = linear_bytes()?;
    let proof_start = Instant::now();
    let (stats, image, diagnostic) = proof(&mut gpu, &mut client, &request, &f).await?;
    let proof_ns = elapsed(proof_start)?;
    let (warmup, count) = request.counts();
    let mut first = None;
    for i in 0..warmup {
        next_frame().await?;
        let (sample, _) = draw(&mut gpu, &mut client, &f, i)?;
        if i == 0 {
            first = Some(sample.cpu_ns)
        }
    }
    let mut samples = Vec::new();
    let mut cadence = Vec::new();
    let mut changed = 0u32;
    if !request.timestamps() && count > 0 {
        next_frame().await?;
        let mut last = Instant::now();
        for i in 0..count {
            let (sample, current) = draw(&mut gpu, &mut client, &f, i)?;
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
    let timing = if request.timestamps() {
        timestamps(&mut gpu, &mut client, &f, count.max(1)).await?
    } else {
        json!({"requested":false,"reason":"unprofiled"})
    };
    let steady = gpu.memory_stats();
    let linear_steady = linear_bytes()?;
    let mut record = evidence(&request, &gpu, &f, &client, &stats, &image)?;
    let handles = client.destroy(&mut gpu)?;
    let after = gpu.memory_stats();
    if presentation.is_none() {
        presentation = Some(present(&mut gpu, &mut surface, &f).await?)
    }
    next_frame().await?;
    check(&gpu, &request)?;
    record["samples"] = json!(samples);
    record["stats_changed_frames"] = json!(changed);
    record["intervals_ns"] = json!([]);
    record["gpu"] = timing;
    record["startup_ns"] = json!(startup);
    record["proof_including_readback_ns"] = json!(proof_ns);
    record["first_warm_frame_ns"] = json!(first);
    record["diagnostic"] = diagnostic;
    record["memory"] = json!({"baseline":baseline,"uploaded":uploaded,"steady":steady,"after":after,"handles":handles,
        "wasm_bytes":{"start":linear_start,"uploaded":linear_upload,"steady":linear_steady,"high_water_before_export":linear_bytes()?},
        "scope":"Rust allocation requests only. GPU handles are estimates. Process RSS and physical GPU residency not available."});
    record["environment"] = json!({"offscreen":true,"visible":true,"vsync_requested":true,"presentation":presentation,
        "callback_ns":cadence,"scope":"Offscreen CPU submit only. Animation callbacks are not a completion fence or presentation timing."});
    Ok((record, image))
}

#[wasm_bindgen]
pub async fn measure(text: &str) -> Result<JsValue, JsValue> {
    console_error_panic_hook::set_once();
    let (record, image) = run(text).await.map_err(|e| JsValue::from_str(&e))?;
    let result = Object::new();
    let report =
        serde_json::to_string_pretty(&record).map_err(|e| JsValue::from_str(&e.to_string()))?;
    let png = image
        .encode_png_rgba8()
        .map_err(|e| JsValue::from_str(&e.to_string()))?;
    Reflect::set(&result, &"report".into(), &report.into())?;
    Reflect::set(
        &result,
        &"rgba".into(),
        &Uint8Array::from(image.rgba8.as_slice()),
    )?;
    Reflect::set(&result, &"png".into(), &Uint8Array::from(png.as_slice()))?;
    Ok(result.into())
}
