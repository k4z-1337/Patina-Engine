//! Native gate client. raw-wgpu is used only for completion fencing and timing brackets.
use crate::{
    check,
    common::{Request, Sample, elapsed},
    draw, evidence,
    input::Fixture,
    lean::Lean,
    monitor, policy, tagged,
};
use engine_gpu::{AsyncTimestampRing, CaptureRing, CapturedImageRgba8, GpuDevice};
use engine_gpu_3d::Frame3dStats;
use render_bench::{gpu_time::Markers, platform, report, suite::adapters};
use serde_json::{Value, json};
use std::{collections::VecDeque, io::Write, path::Path, time::Duration};
use web_time::Instant;

fn wait(gpu: &GpuDevice, index: Option<wgpu::SubmissionIndex>) -> Result<(), String> {
    gpu.raw_wgpu()
        .device
        .poll(wgpu::PollType::Wait {
            submission_index: index,
            timeout: Some(Duration::from_secs(60)),
        })
        .map_err(|e| format!("wait for queue: {e}"))?;
    Ok(())
}

fn capture(
    gpu: &mut GpuDevice,
    client: &mut Lean,
    tag: u64,
    tick: u64,
    size: [u32; 2],
) -> Result<(Frame3dStats, CapturedImageRgba8), String> {
    let mut ring = CaptureRing::new(1);
    let stats = client.capture(gpu, &mut ring, tag, tick)?;
    wait(gpu, None)?;
    let ready = ring.flush_ready_blocking(gpu).map_err(|e| e.to_string())?;
    ring.destroy(gpu);
    Ok((stats, tagged(ready, tag, tick, size)?))
}

fn proof(
    gpu: &mut GpuDevice,
    client: &mut Lean,
    request: &Request,
    f: &Fixture,
) -> Result<(Frame3dStats, CapturedImageRgba8, Value), String> {
    let size = [f.width, f.height];
    let (stats, image) = capture(gpu, client, 1, f.tick, size)?;
    let mut detail = match request.scene.as_str() {
        "resize" => {
            client.resize(gpu, 640, 360)?;
            let (_, large) = capture(gpu, client, 2, f.tick, [640, 360])?;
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
            let result = gpu.recreate_device_blocking().map_err(|e| e.to_string())?;
            if previous != *gpu.diagnostic_report() {
                return Err("adapter or capabilities changed on simulated recovery".into());
            }
            crate::recovery(&result, epoch)?
        }
        _ => return Ok((stats, image, Value::Null)),
    };
    client.prepare(f)?;
    let (after_stats, after) = capture(gpu, client, 3, f.tick, size)?;
    detail["before_sha256"] = json!(crate::raw_digest(&image));
    detail["match"] = json!(after.rgba8 == image.rgba8);
    detail["stats_match"] = json!(after_stats == stats);
    Ok((after_stats, after, detail))
}

fn serialized(
    gpu: &mut GpuDevice,
    client: &mut Lean,
    f: &Fixture,
    count: u32,
    reference: &Frame3dStats,
) -> Result<(Vec<Sample>, u32), String> {
    let mut samples =
        Vec::with_capacity(usize::try_from(count).map_err(|_| "frame buffer overflow")?);
    let mut changed = 0u32;
    for idx in 0..count {
        let start = Instant::now();
        let (mut sample, stats) = draw(gpu, client, f, idx)?;
        wait(gpu, None)?;
        sample.idle_ns = Some(elapsed(start)?);
        if &stats != reference {
            changed = changed.checked_add(1).ok_or("frame count overflow")?
        }
        samples.push(sample);
    }
    Ok((samples, changed))
}

fn continuous(
    gpu: &mut GpuDevice,
    client: &mut Lean,
    f: &Fixture,
    count: u32,
    timed: bool,
) -> Result<(Vec<u64>, Value), String> {
    let mut markers = None;
    let mut reason = None;
    let mut ring = AsyncTimestampRing::new(8);
    if timed {
        if gpu.capabilities().has_compute && gpu.capabilities().has_timestamps {
            match Markers::new(gpu.raw_wgpu().device, count) {
                Ok(m) => markers = Some(m),
                Err(e) => reason = Some(e),
            }
        } else {
            reason = Some("compute timestamp brackets unavailable".to_owned())
        }
    } else {
        reason = Some("timestamps disabled in ordinary runs".into())
    }
    let mut intervals =
        Vec::with_capacity(usize::try_from(count).map_err(|_| "series exceeds capacity")?);
    let mut inflight = VecDeque::new();
    let mut pass_samples = Vec::new();
    let mut dropped = Vec::new();
    wait(gpu, None)?;
    let mut last = Instant::now();
    for i in 0..count {
        // Charge the oldest wait to this interval *before* submitting more work.
        if inflight.len() == 2 {
            wait(gpu, inflight.pop_front())?
        }
        if let Some(m) = &markers {
            let raw = gpu.raw_wgpu();
            m.begin(raw.device, raw.queue, i);
        }
        client.prepare(f)?;
        let mut encoder = gpu.create_encoder("B continuous");
        client.encode(gpu, &mut encoder)?;
        if timed {
            if !ring
                .submit_timed_async(gpu, u64::from(i), encoder)
                .map_err(|e| e.to_string())?
            {
                dropped.push(i);
            }
        } else {
            gpu.try_submit(encoder).map_err(|e| e.to_string())?;
        }
        let raw = gpu.raw_wgpu();
        if let Some(m) = &markers {
            m.end(raw.device, raw.queue, i)
        }
        // Same submission-index convention as the 2D suite. Waits count in the interval.
        inflight.push_back(raw.queue.submit(std::iter::empty()));
        if timed {
            pass_samples.extend(ring.poll_completed(gpu).map_err(|e| e.to_string())?)
        }
        let now = Instant::now();
        intervals.push(
            u64::try_from(now.duration_since(last).as_nanos()).map_err(|_| "interval overflow")?,
        );
        last = now;
    }
    wait(gpu, None)?;
    let drain = elapsed(last)?;
    if timed {
        pass_samples.extend(ring.flush_blocking(gpu).map_err(|e| e.to_string())?);
    }
    ring.destroy();
    let spans = if let Some(m) = markers {
        let raw = gpu.raw_wgpu();
        Some(m.read(raw.device, raw.queue)?)
    } else {
        None
    };
    if timed {
        crate::common::check_tags(count, pass_samples.iter().map(|s| s.0), &dropped)?
    }
    let timing = json!({"requested":timed,"bracket_unavailable":reason,"spans_ns":spans,
       "passes":pass_samples,"dropped":dropped,"drain_ns":drain,
       "scope":"Separate timestamp brackets include any queue idle time. CPU-only pass results have no GPU durations."});
    Ok((intervals, timing))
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

pub fn run() -> Result<(), String> {
    monitor()?;
    let args = std::env::args().skip(1).collect::<Vec<_>>();
    if args.as_slice() == ["--probe"] {
        let gpu =
            GpuDevice::new_headless_blocking(&Default::default()).map_err(|e| e.to_string())?;
        println!(
            "{}",
            serde_json::to_string(gpu.diagnostic_report()).map_err(|e| e.to_string())?
        );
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
    let mut gpu = GpuDevice::new_headless_blocking(&policy(&request)).map_err(|e| e.to_string())?;
    check(&gpu, &request)?;
    if selected.name != gpu.capabilities().adapter_name
        || selected.driver != gpu.diagnostic_report().driver
        || selected.driver_info != gpu.diagnostic_report().driver_info
    {
        return Err("preflight and actual device disagree".into());
    }
    let baseline = gpu.memory_stats();
    let mut client = Lean::new(&mut gpu, &f)?;
    let uploaded = gpu.memory_stats();
    let startup_ns = elapsed(start)?;
    let frame_start = Instant::now();
    let (stats, image, diagnostic) = proof(&mut gpu, &mut client, &request, &f)?;
    let proof_ns = elapsed(frame_start)?;
    let (warmup, count) = request.counts();
    let mut first = None;
    for i in 0..warmup {
        let t = Instant::now();
        draw(&mut gpu, &mut client, &f, i)?;
        wait(&gpu, None)?;
        if i == 0 {
            first = Some(elapsed(t)?)
        }
    }
    let (samples, changed) = if request.mode == "timed" {
        (Vec::new(), 0)
    } else {
        serialized(&mut gpu, &mut client, &f, count, &stats)?
    };
    let (intervals, timing) = if matches!(request.mode.as_str(), "timed" | "ordinary") {
        continuous(&mut gpu, &mut client, &f, count, request.timestamps())?
    } else if request.timestamps() {
        let (_, timing) = continuous(&mut gpu, &mut client, &f, 1, true)?;
        (Vec::new(), timing)
    } else {
        (Vec::new(), json!({"requested":false,"reason":"unprofiled"}))
    };
    let steady = gpu.memory_stats();
    let (rss, peak) = report::rss_bytes();
    let mut record = evidence(&request, &gpu, &f, &client, &stats, &image)?;
    let freed = client.destroy(&mut gpu)?;
    wait(&gpu, None)?;
    check(&gpu, &request)?;
    record["samples"] = json!(samples);
    record["stats_changed_frames"] = json!(changed);
    record["intervals_ns"] = json!(intervals);
    record["gpu"] = timing;
    record["startup_ns"] = json!(startup_ns);
    record["proof_including_readback_ns"] = json!(proof_ns);
    record["first_warm_frame_ns"] = json!(first);
    record["diagnostic"] = diagnostic;
    record["memory"] = json!({"baseline":baseline,"uploaded":uploaded,"steady":steady,"after":gpu.memory_stats(),
        "handles":freed,"rss_bytes":(rss>0).then_some(rss),"peak_rss_bytes":(peak>0).then_some(peak),
        "scope":"GPU handle estimates exclude opaque allocations. RSS covers the process. Physical GPU residency unavailable."});
    record["environment"] = json!({"adapter":selected,"os":platform::os_version(),"cpu":report::cpu_model(),"ram":platform::total_memory_bytes(),"offscreen":true});
    let png = image.encode_png_rgba8().map_err(|e| e.to_string())?;
    write(output, "rgba", &image.rgba8)?;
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
        crate::raw_digest(&image)
    );
    Ok(())
}
