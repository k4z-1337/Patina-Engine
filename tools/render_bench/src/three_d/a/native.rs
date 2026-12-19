//! Native gate client. The wgpu device engine_render exposes is used only for completion
//! waits and the readback copy. Same loop structure and record fields as native B.
use crate::{
    Sample, check,
    common::{Request, elapsed},
    draw, encode_png, evidence,
    input::Fixture,
    integrated::{Frame, Integrated, allocator},
    monitor, raw_digest,
};
use engine_render::{GpuContext, RenderSettings, read_texture_rgba8};
use render_bench::{platform, report, suite::adapters};
use serde_json::{Value, json};
use std::{collections::VecDeque, io::Write, path::Path, time::Duration};
use web_time::Instant;

fn wait(gpu: &GpuContext, index: Option<wgpu::SubmissionIndex>) -> Result<(), String> {
    gpu.device
        .poll(wgpu::PollType::Wait {
            submission_index: index,
            timeout: Some(Duration::from_secs(60)),
        })
        .map_err(|e| format!("wait for queue: {e}"))?;
    Ok(())
}

/// A separate clean frame, waited for and read back, at the fixture's tick.
fn capture(client: &mut Integrated, f: &Fixture) -> Result<(Frame, Vec<u8>), String> {
    if f.tick != client.tick() {
        return Err(format!(
            "integrated prepared tick {}, requested {}",
            client.tick(),
            f.tick
        ));
    }
    client.prepare(f)?;
    let stats = client.render()?;
    wait(client.renderer.gpu(), None)?;
    let rgba = read_texture_rgba8(client.renderer.gpu(), client.texture())?;
    let [w, h] = client.size();
    let expected = u64::from(w)
        .checked_mul(u64::from(h))
        .and_then(|n| n.checked_mul(4))
        .ok_or("capture size overflow")?;
    if u64::try_from(rgba.len()).map_err(|_| "capture too large")? != expected {
        return Err(format!("capture of {} bytes for {w}×{h}", rgba.len()));
    }
    Ok((stats, rgba))
}

fn proof(
    client: &mut Integrated,
    request: &Request,
    f: &Fixture,
) -> Result<(Frame, Vec<u8>, Value), String> {
    let (stats, image) = capture(client, f)?;
    let mut detail = match request.scene.as_str() {
        "resize" => {
            client.resize(640, 360)?;
            let (_, large) = capture(client, f)?;
            client.resize(f.width, f.height)?;
            json!({"large_sha256":raw_digest(&large),"intermediate":[640, 360],
                "intermediate_nonblank":large.as_chunks::<4>().0.iter().any(|px|px[..3]!=[0,0,0])})
        }
        "recovery" => {
            client.lose();
            let _ = wait(client.renderer.gpu(), None);
            if !client.renderer.is_device_lost() {
                return Err("loss was not observed".into());
            }
            pollster::block_on(client.recover())?
        }
        _ => return Ok((stats, image, Value::Null)),
    };
    let (after_stats, after) = capture(client, f)?;
    detail["before_sha256"] = json!(raw_digest(&image));
    detail["match"] = json!(after == image);
    detail["stats_match"] = json!(after_stats == stats);
    Ok((after_stats, after, detail))
}

fn serialized(
    client: &mut Integrated,
    f: &Fixture,
    count: u32,
    reference: &Frame,
) -> Result<(Vec<Sample>, u32), String> {
    let mut samples =
        Vec::with_capacity(usize::try_from(count).map_err(|_| "frame buffer overflow")?);
    let mut changed = 0u32;
    for idx in 0..count {
        let start = Instant::now();
        let (mut sample, stats) = draw(client, f, idx)?;
        wait(client.renderer.gpu(), None)?;
        sample.idle_ns = Some(elapsed(start)?);
        if &stats != reference {
            changed = changed.checked_add(1).ok_or("frame count overflow")?
        }
        samples.push(sample);
    }
    Ok((samples, changed))
}

/// Back-to-back frames with at most two outstanding, as native B and the 2D suite run them.
/// engine_render asks for timestamp queries only in its profiling build, so A has no GPU
/// timing in this client.
fn continuous(
    client: &mut Integrated,
    f: &Fixture,
    count: u32,
    timed: bool,
) -> Result<(Vec<u64>, Value), String> {
    let mut intervals =
        Vec::with_capacity(usize::try_from(count).map_err(|_| "series exceeds capacity")?);
    let mut inflight = VecDeque::new();
    wait(client.renderer.gpu(), None)?;
    let mut last = Instant::now();
    for _ in 0..count {
        // Charge the oldest wait to this interval *before* submitting more work.
        if inflight.len() == 2 {
            wait(client.renderer.gpu(), inflight.pop_front())?
        }
        client.prepare(f)?;
        client.render()?;
        // Same submission-index convention as B and the 2D suite. Waits count in the interval.
        inflight.push_back(client.renderer.gpu().queue.submit(std::iter::empty()));
        let now = Instant::now();
        intervals.push(
            u64::try_from(now.duration_since(last).as_nanos()).map_err(|_| "interval overflow")?,
        );
        last = now;
    }
    wait(client.renderer.gpu(), None)?;
    let drain = elapsed(last)?;
    Ok((intervals, unprofiled(timed, Some(drain))))
}

fn unprofiled(requested: bool, drain: Option<u64>) -> Value {
    json!({"requested":false,"timestamps_requested_by_mode":requested,"drain_ns":drain,
        "reason":"engine_render requests timestamp queries and runs its phase timer only in its profiling build. This client is unprofiled, so no A GPU durations exist."})
}

fn write(base: &Path, ext: &str, bytes: &[u8]) -> Result<(), String> {
    let path = base.with_extension(ext);
    std::fs::OpenOptions::new()
        .write(true)
        .create_new(true)
        .open(&path)
        .and_then(|mut f| f.write_all(bytes))
        .map_err(|e| format!("{}: {e}", path.display()))
}

fn device() -> Result<GpuContext, String> {
    GpuContext::new_headless_blocking(&RenderSettings {
        present_to_window: false,
        ..RenderSettings::default()
    })
    .map_err(|e| e.to_string())
}

pub fn run() -> Result<(), String> {
    monitor()?;
    let args = std::env::args().skip(1).collect::<Vec<_>>();
    if args.as_slice() == ["--probe"] {
        let gpu = device()?;
        println!("{}", crate::capabilities(&gpu));
        return Ok(());
    }
    let [request, out] = args.as_slice() else {
        return Err("expected REQUEST_JSON OUTPUT_PATH_WITHOUT_EXTENSION or --probe".to_owned());
    };
    let output = Path::new(out);
    if output.extension().is_some() || output.file_name().is_none() {
        return Err("expected output stem without extension".into());
    }
    let request = Request::parse(request)?;
    let (_, selected) = adapters::probe(&request.backend)?;
    let selected = selected.ok_or("no matching native adapter")?;
    request.check_device(
        &selected.backend.to_ascii_lowercase(),
        &selected.name,
        &selected.device_type,
    )?;
    let start = Instant::now();
    let f = request.fixture()?;
    let gpu = device()?;
    check(&gpu, false, &request)?;
    let info = gpu.adapter.get_info();
    if selected.name != info.name
        || selected.driver != info.driver
        || selected.driver_info != info.driver_info
    {
        return Err("preflight and actual device disagree".into());
    }
    let baseline = allocator(&gpu);
    let mut client = Integrated::new(gpu, &f)?;
    wait(client.renderer.gpu(), None)?;
    let uploaded = allocator(client.renderer.gpu());
    let startup_ns = elapsed(start)?;
    let frame_start = Instant::now();
    let (stats, image, diagnostic) = proof(&mut client, &request, &f)?;
    let proof_ns = elapsed(frame_start)?;
    let (warmup, count) = request.counts();
    let mut first = None;
    for i in 0..warmup {
        let t = Instant::now();
        draw(&mut client, &f, i)?;
        wait(client.renderer.gpu(), None)?;
        if i == 0 {
            first = Some(elapsed(t)?)
        }
    }
    let (samples, changed) = if request.mode == "timed" {
        (Vec::new(), 0)
    } else {
        serialized(&mut client, &f, count, &stats)?
    };
    let (intervals, timing) = if matches!(request.mode.as_str(), "timed" | "ordinary") {
        continuous(&mut client, &f, count, request.timestamps())?
    } else {
        (Vec::new(), unprofiled(request.timestamps(), None))
    };
    let steady = allocator(client.renderer.gpu());
    let (rss, peak) = report::rss_bytes();
    let mut record = evidence(&request, &client, &f, &stats, &image)?;
    let [width, height] = client.size();
    let teardown = client.destroy();
    if let Some(detail) = crate::ERROR.get() {
        return Err(detail.clone());
    }
    record["samples"] = json!(samples);
    record["stats_changed_frames"] = json!(changed);
    record["intervals_ns"] = json!(intervals);
    record["gpu"] = timing;
    record["startup_ns"] = json!(startup_ns);
    record["proof_including_readback_ns"] = json!(proof_ns);
    record["first_warm_frame_ns"] = json!(first);
    record["diagnostic"] = diagnostic;
    record["memory"] = json!({"allocator_baseline":baseline,"allocator_uploaded":uploaded,"allocator_steady":steady,
        "teardown":teardown,"rss_bytes":(rss>0).then_some(rss),"peak_rss_bytes":(peak>0).then_some(peak),
        "scope":"wgpu allocator [allocated, reserved] bytes where reported, after the first frame's uploads. RSS covers the process. Physical GPU residency unavailable."});
    record["environment"] = json!({"adapter":selected,"os":platform::os_version(),"cpu":report::cpu_model(),"ram":platform::total_memory_bytes(),"offscreen":true});
    let png = encode_png(width, height, &image)?;
    write(output, "rgba", &image)?;
    write(output, "png", &png)?;
    write(
        output,
        "json",
        &serde_json::to_vec_pretty(&record).map_err(|e| e.to_string())?,
    )?;
    println!(
        "{} {} {} {}",
        request.backend,
        request.scene,
        request.mode,
        raw_digest(&image)
    );
    Ok(())
}
