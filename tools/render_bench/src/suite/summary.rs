//! `summary.md` and `summary.json`: medians across runs with their spread, the adapter proof,
//! pixel parity, and every refusal and cap the runs met, as results rather than failures. No
//! run is singled out as the best; no threshold decides a winner.

use std::collections::BTreeMap;
use std::fmt::Write as _;
use std::path::Path;

use serde::Serialize;
use serde_json::Value;

use super::{Entry, Log, Outcome, SuiteOptions, VARIANTS, gib, ms, selected};
use crate::compare;

/// The median, smallest and largest of one measurement across runs.
#[derive(Debug, Clone, Copy, Serialize, PartialEq, Eq)]
pub struct Spread {
    /// Median (the mean of the middle two when the count is even, rounded down).
    pub median: u64,
    /// Smallest.
    pub min: u64,
    /// Largest.
    pub max: u64,
    /// Runs.
    pub runs: u32,
}

impl Spread {
    /// The spread of `values`, or `None` when empty.
    #[must_use]
    pub fn of(values: &[u64]) -> Option<Self> {
        let mut v = values.to_vec();
        v.sort_unstable();
        let n = v.len();
        let (first, last) = (*v.first()?, *v.last()?);
        let median = if n % 2 == 1 {
            v[n / 2]
        } else {
            let sum = u128::from(v[n / 2 - 1]) + u128::from(v[n / 2]);
            u64::try_from(sum / 2).unwrap_or(u64::MAX)
        };
        Some(Self {
            median,
            min: first,
            max: last,
            runs: u32::try_from(n).unwrap_or(u32::MAX),
        })
    }
}

/// `report[a][b]...` as `u64`.
fn at(report: &Value, path: &[&str]) -> Option<u64> {
    let mut v = report;
    for key in path {
        v = v.get(key)?;
    }
    v.as_u64()
}

/// The measurements a row keeps: name, which runs, path in the report.
const METRICS: [(&str, &str, &[&str]); 20] = [
    (
        "cpu_submit_p50_ns",
        "timing",
        &["frames", "cpu_submit_ns", "p50"],
    ),
    (
        "cpu_submit_p95_ns",
        "timing",
        &["frames", "cpu_submit_ns", "p95"],
    ),
    (
        "wall_to_idle_p50_ns",
        "timing",
        &["frames", "wall_to_idle_ns", "p50"],
    ),
    (
        "wall_to_idle_p95_ns",
        "timing",
        &["frames", "wall_to_idle_ns", "p95"],
    ),
    (
        "pipelined_interval_p50_ns",
        "timing",
        &["pipelined", "frame_interval_ns", "p50"],
    ),
    (
        "pipelined_interval_p95_ns",
        "timing",
        &["pipelined", "frame_interval_ns", "p95"],
    ),
    ("pipelined_total_ns", "timing", &["pipelined", "total_ns"]),
    ("pipelined_frames", "timing", &["pipelined", "frames"]),
    ("draw_calls", "timing", &["frames", "draw_calls"]),
    ("sprites_drawn", "timing", &["frames", "sprites_drawn"]),
    (
        "heap_allocations_p50",
        "timing",
        &["frames", "heap_allocations", "p50"],
    ),
    ("heap_bytes_p50", "timing", &["frames", "heap_bytes", "p50"]),
    (
        "main_to_first_frame_ns",
        "timing",
        &["startup", "main_to_first_frame_ns"],
    ),
    ("device_ns", "timing", &["startup", "device_ns"]),
    ("rss_bytes", "timing", &["memory", "rss_bytes"]),
    ("peak_rss_bytes", "timing", &["memory", "peak_rss_bytes"]),
    (
        "gpu_allocated_bytes",
        "timing",
        &["memory", "gpu_allocated_bytes"],
    ),
    (
        "renderer_estimate_bytes",
        "timing",
        &["memory", "renderer_estimate_bytes"],
    ),
    (
        "gpu_span_p50_ns",
        "gpu-time",
        &["gpu_time", "frame_span_ns", "p50"],
    ),
    (
        "gpu_span_p95_ns",
        "gpu-time",
        &["gpu_time", "frame_span_ns", "p95"],
    ),
];

/// One backend, scene and variant.
#[derive(Debug, Clone, Serialize)]
pub struct Row {
    /// Backend.
    pub backend: String,
    /// Scene.
    pub scene: String,
    /// Variant.
    pub variant: String,
    /// `(finished, run)` timing processes.
    pub timing: (u32, u32),
    /// `(finished, run)` GPU-timed processes.
    pub gpu_timed: (u32, u32),
    /// The renderer's refusal, when it refused the scene.
    pub refused: Option<String>,
    /// Processes that broke (crash, timeout, missing report): not results.
    pub harness_failures: Vec<String>,
    /// Each measurement's spread across the finished runs; `None` when a run did not measure it.
    pub metrics: BTreeMap<String, Option<Spread>>,
    /// Why there is no GPU time, when there is none.
    pub gpu_time_unavailable: Option<String>,
    /// GPU-timed frames left out of the spans because their end timestamp came before their
    /// begin, summed over the finished GPU-timed runs.
    pub gpu_invalid_frames: u64,
    /// Distinct capture hashes across runs (more than one: the output varied).
    pub capture_hashes: Vec<String>,
    /// The scene as the report describes it.
    pub scene_summary: Option<Value>,
    /// Limits the renderer declares.
    pub limits: Option<Value>,
    /// Pixels against the current renderer, as generated.
    pub diff_vs_current: Option<Value>,
    /// Pixels against the current renderer, both handed presorted sprites.
    pub presorted_diff_vs_current: Option<Value>,
}

fn row(o: &Outcome, backend: &str, scene: &str, variant: &str) -> Row {
    let of = |kind: &str| -> Vec<&Entry> {
        o.entries
            .iter()
            .filter(|e| {
                e.kind == kind && e.backend == backend && e.scene == scene && e.variant == variant
            })
            .collect()
    };
    let (timing, timed) = (of("timing"), of("gpu-time"));
    let ok = |list: &[&Entry]| -> Vec<Value> {
        list.iter()
            .filter_map(|e| e.ok().then(|| e.report.clone()).flatten())
            .collect()
    };
    let (timing_ok, timed_ok) = (ok(&timing), ok(&timed));
    let mut metrics = BTreeMap::new();
    for (name, kind, path) in METRICS {
        let source = if kind == "timing" {
            &timing_ok
        } else {
            &timed_ok
        };
        let values: Option<Vec<u64>> = source.iter().map(|r| at(r, path)).collect();
        metrics.insert(name.to_owned(), values.and_then(|v| Spread::of(&v)));
    }
    // A refusal is the renderer's answer to the scene, so it holds only when no timing run of
    // the row finished. A refusal beside finished runs is inconsistent: a harness failure.
    let refused = if timing_ok.is_empty() {
        timing.iter().find(|e| e.refused()).map(|e| e.last_line())
    } else {
        None
    };
    let harness_failures = timing
        .iter()
        .chain(timed.iter())
        .chain(of("presorted").iter())
        .filter(|e| !e.ok() && !(refused.is_some() && e.refused()))
        .map(|e| {
            format!(
                "{} run {}: {}",
                e.kind,
                e.run,
                if e.timed_out {
                    "timed out".to_owned()
                } else {
                    format!("exit {:?}: {}", e.exit, e.last_line())
                }
            )
        })
        .collect();
    let gpu_time_unavailable = if timed.is_empty() {
        Some("no GPU-timed runs (--gpu-runs 0)".to_owned())
    } else if timed_ok.is_empty() {
        Some(
            timed
                .first()
                .map(|e| format!("the GPU-timed runs did not finish: {}", e.last_line()))
                .unwrap_or_default(),
        )
    } else {
        timed_ok
            .iter()
            .find_map(|r| r["gpu_time"]["unavailable"].as_str().map(str::to_owned))
    };
    let gpu_invalid_frames = timed_ok
        .iter()
        .filter_map(|r| r["gpu_time"]["invalid_frames"].as_u64())
        .sum();
    let mut hashes: Vec<String> = timing_ok
        .iter()
        .filter_map(|r| r["capture_fnv1a64"].as_str().map(str::to_owned))
        .collect();
    hashes.sort();
    hashes.dedup();
    let first = timing_ok.first().or(timed_ok.first());
    Row {
        backend: backend.to_owned(),
        scene: scene.to_owned(),
        variant: variant.to_owned(),
        timing: (count(timing_ok.len()), count(timing.len())),
        gpu_timed: (count(timed_ok.len()), count(timed.len())),
        refused,
        harness_failures,
        metrics,
        gpu_time_unavailable,
        gpu_invalid_frames,
        capture_hashes: hashes,
        scene_summary: first.map(|r| r["scene"].clone()),
        limits: first.and_then(|r| (!r["limits"].is_null()).then(|| r["limits"].clone())),
        diff_vs_current: None,
        presorted_diff_vs_current: None,
    }
}

fn count(n: usize) -> u32 {
    u32::try_from(n).unwrap_or(u32::MAX)
}

/// Diffs capture `b` against `a`, writing the diff image to `out`.
fn diff(a: &Path, b: &Path, out: &Path) -> Option<Value> {
    if !a.is_file() || !b.is_file() {
        return None;
    }
    let result = (|| -> Result<Value, String> {
        let (wa, ha, pa) = compare::read_png(&a.display().to_string())?;
        let (wb, hb, pb) = compare::read_png(&b.display().to_string())?;
        if (wa, ha) != (wb, hb) {
            return Err(format!("sizes differ: {wa}x{ha} and {wb}x{hb}"));
        }
        let (d, image) = compare::diff(wa, ha, &pa, &pb)?;
        if d.differing_pixels > 0 {
            compare::write_png(&out.display().to_string(), wa, ha, &image)?;
        }
        serde_json::to_value(d).map_err(|e| e.to_string())
    })();
    Some(result.unwrap_or_else(Value::String))
}

fn spread_ms(row: &Row, name: &str) -> String {
    row.metrics
        .get(name)
        .copied()
        .flatten()
        .map_or("-".to_owned(), |s| format!("{:.3}", ms(s.median)))
}

fn median(row: &Row, name: &str) -> Option<u64> {
    row.metrics.get(name).copied().flatten().map(|s| s.median)
}

fn pixels(d: Option<&Value>) -> String {
    match d {
        None => "-".to_owned(),
        Some(Value::String(e)) => format!("not compared: {e}"),
        Some(v) => match v["differing_pixels"].as_u64() {
            Some(0) => "same".to_owned(),
            Some(n) => format!("{n} px differ (max {})", v["max_channel_diff"]),
            None => "-".to_owned(),
        },
    }
}

/// Writes `summary.json`, `summary.md` and the diff images into the results folder.
///
/// # Errors
/// When a file cannot be written.
pub fn write(o: &SuiteOptions, outcome: &Outcome, log: &mut Log) -> Result<(), String> {
    let dir = &outcome.dir;
    let mut rows = Vec::new();
    for proof in &outcome.proofs {
        for scene in &o.scenes {
            for v in &VARIANTS {
                let mut r = row(outcome, &proof.backend, scene, v.name);
                if v.name != "current" {
                    let cap = |prefix: &str, variant: &str| {
                        dir.join("captures")
                            .join(format!("{prefix}{}-{scene}-{variant}.png", proof.backend))
                    };
                    r.diff_vs_current = diff(
                        &cap("", "current"),
                        &cap("", v.name),
                        &dir.join("diffs")
                            .join(format!("{}-{scene}-{}.png", proof.backend, v.name)),
                    );
                    r.presorted_diff_vs_current = diff(
                        &cap("presorted-", "current"),
                        &cap("presorted-", v.name),
                        &dir.join("diffs").join(format!(
                            "presorted-{}-{scene}-{}.png",
                            proof.backend, v.name
                        )),
                    );
                }
                if r.timing.1 > 0 || r.gpu_timed.1 > 0 {
                    rows.push(r);
                }
            }
        }
    }
    let json = serde_json::json!({
        "options": o,
        "adapters": outcome.proofs,
        "stopped": outcome.stopped,
        "exit_status": outcome.status,
        "rows": rows,
    });
    std::fs::write(
        dir.join("summary.json"),
        serde_json::to_string_pretty(&json).map_err(|e| e.to_string())?,
    )
    .map_err(|e| format!("summary.json: {e}"))?;
    let md = markdown(o, outcome, &rows);
    std::fs::write(dir.join("summary.md"), &md).map_err(|e| format!("summary.md: {e}"))?;
    log.line("");
    for line in md.lines().take_while(|l| !l.starts_with("## Method")) {
        log.line(line);
    }
    log.line(&format!(
        "(the full summary, with method, caps and caveats, is {})",
        dir.join("summary.md").display()
    ));
    Ok(())
}

fn ratio(lean: Option<u64>, current: Option<u64>) -> String {
    match (lean, current) {
        (Some(l), Some(c)) if c > 0 => {
            // Display only.
            #[allow(clippy::cast_precision_loss)]
            let r = l as f64 / c as f64;
            format!("{r:.2}x")
        }
        _ => "-".to_owned(),
    }
}

fn markdown(o: &SuiteOptions, outcome: &Outcome, rows: &[Row]) -> String {
    let machine: Value = std::fs::read_to_string(outcome.dir.join("machine.json"))
        .ok()
        .and_then(|t| serde_json::from_str(&t).ok())
        .unwrap_or(Value::Null);
    let mut s = String::new();
    let _ = writeln!(s, "# Patina renderer head-to-head: results\n");
    let _ = writeln!(
        s,
        "Current renderer (`engine_render`) against lean (`engine_gpu_2d`), offscreen and uncapped. Each number is the **median of every finished run**; the spread (min to max) of each is in `summary.json`. No run is picked as the best, and no threshold names a winner.\n"
    );
    if let Some(why) = &outcome.stopped {
        let _ = writeln!(s, "**The suite stopped early:**\n\n```\n{why}\n```\n");
    }
    let _ = writeln!(s, "## Machine\n");
    for (label, key) in [
        ("OS", "os"),
        ("CPU", "cpu"),
        ("Power", "power"),
        ("Package built from", "built_from"),
    ] {
        let _ = writeln!(
            s,
            "- **{label}:** {}",
            machine[key].as_str().unwrap_or("-").replace('\n', " ")
        );
    }
    let _ = writeln!(
        s,
        "- **Memory:** {:.1} GiB; {} logical CPUs",
        gib(machine["memory_bytes"].as_u64().unwrap_or(0)),
        machine["logical_cpus"]
    );
    let _ = writeln!(s, "\n## Adapter proof\n");
    for proof in &outcome.proofs {
        let chosen = proof
            .selected
            .as_ref()
            .map_or("none".to_owned(), super::adapters::AdapterRecord::line);
        let _ = writeln!(s, "- **{}:** {chosen}", proof.backend);
        if let Some(r) = &proof.refusal {
            let _ = writeln!(s, "  - **Refused:**\n\n```\n{r}\n```\n");
        }
        let _ = writeln!(
            s,
            "  - Listed: {}",
            proof
                .adapters
                .iter()
                .map(|a| a.name.as_str())
                .collect::<Vec<_>>()
                .join("; ")
        );
    }
    let _ = writeln!(
        s,
        "\nEvery run's report names its adapter; the suite stops if one differs from the adapter above."
    );
    for proof in &outcome.proofs {
        if !proof.selected.as_ref().is_some_and(|a| a.software) {
            continue;
        }
        let _ = writeln!(
            s,
            "\n**{}: a software rasterizer.** Every time on it is a CPU time of that rasterizer, not a GPU time.",
            proof.backend
        );
    }

    for proof in &outcome.proofs {
        let these: Vec<&Row> = rows.iter().filter(|r| r.backend == proof.backend).collect();
        if these.is_empty() {
            continue;
        }
        let _ = writeln!(
            s,
            "\n## {} on {}\n",
            proof.backend,
            selected(&outcome.proofs, &proof.backend).map_or("-", |a| a.name.as_str())
        );
        let _ = writeln!(
            s,
            "Times in ms. CPU submit: recording and submitting one frame. Wall to idle: one frame until the GPU is idle. Pipelined: one frame of a sustained, uncapped loop with 2 frames in flight (the slower of CPU and GPU). GPU span: timestamp markers around each pipelined frame (an upper bound on the frame's GPU work; see Method).\n"
        );
        let _ = writeln!(
            s,
            "| scene | variant | runs ok | CPU submit p50 / p95 | wall to idle p50 / p95 | pipelined p50 / p95 | GPU span p50 / p95 | draws | allocs/frame | main to first frame | RSS MiB | GPU alloc MiB | pixels vs current | presorted |"
        );
        let _ = writeln!(
            s,
            "|---|---|---|---|---|---|---|---|---|---|---|---|---|---|"
        );
        for r in &these {
            if let Some(why) = &r.refused {
                let _ = writeln!(
                    s,
                    "| {} | {} | refused | **refused:** {} |||||||||||",
                    r.scene, r.variant, why
                );
                continue;
            }
            let gpu = if median(r, "gpu_span_p50_ns").is_some() {
                format!(
                    "{} / {}",
                    spread_ms(r, "gpu_span_p50_ns"),
                    spread_ms(r, "gpu_span_p95_ns")
                )
            } else {
                "unavailable (below)".to_owned()
            };
            let mib = |name: &str| {
                median(r, name).map_or("-".to_owned(), |b| format!("{:.1}", gib(b) * 1024.0))
            };
            let _ = writeln!(
                s,
                "| {} | {} | {}/{} | {} / {} | {} / {} | {} / {} | {} | {} | {} | {} | {} | {} | {} | {} |",
                r.scene,
                r.variant,
                r.timing.0,
                r.timing.1,
                spread_ms(r, "cpu_submit_p50_ns"),
                spread_ms(r, "cpu_submit_p95_ns"),
                spread_ms(r, "wall_to_idle_p50_ns"),
                spread_ms(r, "wall_to_idle_p95_ns"),
                spread_ms(r, "pipelined_interval_p50_ns"),
                spread_ms(r, "pipelined_interval_p95_ns"),
                gpu,
                median(r, "draw_calls").map_or("-".to_owned(), |v| v.to_string()),
                median(r, "heap_allocations_p50").map_or("-".to_owned(), |v| v.to_string()),
                spread_ms(r, "main_to_first_frame_ns"),
                mib("rss_bytes"),
                mib("gpu_allocated_bytes"),
                if r.variant == "current" {
                    "-".to_owned()
                } else {
                    pixels(r.diff_vs_current.as_ref())
                },
                if r.variant == "current" {
                    "-".to_owned()
                } else {
                    pixels(r.presorted_diff_vs_current.as_ref())
                },
            );
        }
        let mut reasons: Vec<&str> = these
            .iter()
            .filter(|r| r.refused.is_none() && median(r, "gpu_span_p50_ns").is_none())
            .filter_map(|r| r.gpu_time_unavailable.as_deref())
            .collect();
        reasons.sort_unstable();
        reasons.dedup();
        for why in reasons {
            let _ = writeln!(s, "\nGPU span unavailable: {why}.");
        }
        for r in these.iter().filter(|r| r.gpu_invalid_frames > 0) {
            let _ = writeln!(
                s,
                "\nGPU span, {} / {}: {} frame(s) left out because their end timestamp came before their begin; the span spreads are over the rest.",
                r.scene, r.variant, r.gpu_invalid_frames
            );
        }
        let _ = writeln!(
            s,
            "\nLean against current, medians (below 1.00x: lean took less time):\n"
        );
        let _ = writeln!(
            s,
            "| scene | variant | CPU submit p50 | pipelined p50 | GPU span p50 |"
        );
        let _ = writeln!(s, "|---|---|---|---|---|");
        for scene in &o.scenes {
            let find = |v: &str| these.iter().find(|r| &r.scene == scene && r.variant == v);
            let Some(current) = find("current") else {
                continue;
            };
            for v in ["lean-native", "lean-bounded"] {
                let Some(lean) = find(v) else { continue };
                if lean.refused.is_some() || current.refused.is_some() {
                    let _ = writeln!(s, "| {scene} | {v} | refused ||| ");
                    continue;
                }
                let _ = writeln!(
                    s,
                    "| {scene} | {v} | {} | {} | {} |",
                    ratio(
                        median(lean, "cpu_submit_p50_ns"),
                        median(current, "cpu_submit_p50_ns")
                    ),
                    ratio(
                        median(lean, "pipelined_interval_p50_ns"),
                        median(current, "pipelined_interval_p50_ns")
                    ),
                    ratio(
                        median(lean, "gpu_span_p50_ns"),
                        median(current, "gpu_span_p50_ns")
                    ),
                );
            }
        }
    }

    let _ = writeln!(s, "\n## Caps and refusals (results, not failures)\n");
    let mut caps = Vec::new();
    for r in rows {
        if let Some(why) = &r.refused {
            caps.push(format!(
                "- **{} / {} / {}: refused.** {why}",
                r.backend, r.scene, r.variant
            ));
        }
        let scene = r.scene_summary.as_ref();
        if let (Some(limits), Some(scene)) = (r.limits.as_ref(), scene) {
            let pairs = [
                ("lights", "post_lights", "lights past its post-lights cap"),
                ("ui_quads", "ui_quads", "UI quads past its UI cap"),
            ];
            for (have, cap, what) in pairs {
                if let (Some(n), Some(c)) = (scene[have].as_u64(), limits[cap].as_u64())
                    && n > c
                {
                    caps.push(format!(
                        "- **{} / {} / {}: silent cap.** The scene has {n} {have}; lean draws {c} and drops the {} {what} without an error. Pixels vs current: {}.",
                        r.backend,
                        r.scene,
                        r.variant,
                        n - c,
                        pixels(r.diff_vs_current.as_ref())
                    ));
                }
            }
        }
        if r.variant != "current"
            && let (Some(a), Some(p)) = (
                r.diff_vs_current
                    .as_ref()
                    .and_then(|d| d["differing_pixels"].as_u64()),
                r.presorted_diff_vs_current
                    .as_ref()
                    .and_then(|d| d["differing_pixels"].as_u64()),
            )
            && a > 0
            && p == 0
        {
            caps.push(format!(
                "- **{} / {} / {}: tie order.** {a} px differ as generated and none when both get presorted sprites: lean breaks equal-foot ties another way.",
                r.backend, r.scene, r.variant
            ));
        }
        if r.capture_hashes.len() > 1 {
            caps.push(format!(
                "- **{} / {} / {}: output varied between runs** ({} different captures).",
                r.backend,
                r.scene,
                r.variant,
                r.capture_hashes.len()
            ));
        }
    }
    if let Some(limits) = rows.iter().find_map(|r| r.limits.as_ref()) {
        caps.push(format!(
            "- **Not exercised here:** lean's lit-sprite cap ({} instances) and UI cap ({} quads) drop work past them without an error. No scene in this suite reaches them; they are read in lean's code.",
            limits["lit_instances"], limits["ui_quads"]
        ));
    }
    if outcome.entries.is_empty() {
        caps.push("- No run was made.".to_owned());
    } else if caps.is_empty() {
        caps.push("- None met.".to_owned());
    }
    for c in caps {
        let _ = writeln!(s, "{c}");
    }

    let failures: Vec<String> = rows
        .iter()
        .flat_map(|r| {
            r.harness_failures
                .iter()
                .map(|f| format!("- {} / {} / {}: {f}", r.backend, r.scene, r.variant))
                .collect::<Vec<_>>()
        })
        .collect();
    let _ = writeln!(s, "\n## Harness failures\n");
    if outcome.entries.is_empty() {
        let _ = writeln!(s, "No run was made.");
    } else if failures.is_empty() {
        let _ = writeln!(
            s,
            "None. Every run either finished or was refused by its renderer."
        );
    } else {
        let _ = writeln!(
            s,
            "These runs broke (a crash, a timeout or no report): they are not results. Their logs are in `logs/`.\n"
        );
        for f in failures {
            let _ = writeln!(s, "{f}");
        }
    }

    let _ = writeln!(s, "\n## Method\n");
    let _ = writeln!(
        s,
        "- **Runs:** {} timing run(s) and {} GPU-timed run(s) of each variant, each its own process, interleaved (every variant runs before the next round). {} warm-up frames, then {} measured frames ({} on sprites-100k), then {} pipelined frames.{}",
        o.runs,
        o.gpu_runs,
        o.warmup,
        o.frames,
        o.frames_100k,
        o.pipelined_frames,
        if o.presorted {
            " One presorted run of each, for pixel parity only."
        } else {
            ""
        }
    );
    let _ = writeln!(
        s,
        "- **Variants:** `current`; `lean-native` (lean's best table mode on this adapter); `lean-bounded` (one draw per texture run, as the current renderer batches)."
    );
    let _ = writeln!(
        s,
        "- **GPU span:** before each pipelined frame the harness submits an empty compute pass that writes a timestamp, and after it another. When the GPU is the bottleneck the span is the frame's GPU time; when the CPU is, it also counts time the GPU waited for the frame, so it is an upper bound. The GPU-timed runs are separate processes: lean asks its device for timestamp queries, and `render-bench-current-timed` is the current renderer built with `engine_render`'s `profiling` feature (the only way it asks for them), which also runs its own small frame timer. Their CPU numbers are not used. GL offers no timestamps."
    );
    let _ = writeln!(
        s,
        "- **Allocations** count Rust's heap only, not the driver's. **GPU alloc** is wgpu's allocator report (Vulkan, DX12), not all VRAM the process holds. **RSS** is the working set (Windows) or `VmRSS` (Linux)."
    );
    let _ = writeln!(
        s,
        "- **Pixels:** the last frame of the first timing run, compared with the current renderer's; a diff image is in `diffs/` wherever pixels differ."
    );
    let _ = writeln!(s, "\n## Caveats\n");
    let _ = writeln!(
        s,
        "- Offscreen and uncapped: no window, no vsync, no compositor. These are not display frame rates."
    );
    let _ = writeln!(
        s,
        "- Power plan, clocks and heat change the numbers. The power setting is above; `nvidia-smi-before.txt` and `nvidia-smi-after.txt` hold the GPU's clocks and temperature where NVIDIA's tool is installed."
    );
    let _ = writeln!(
        s,
        "- Other programs running at the same time change the numbers. Windows load is not recorded; on Linux each run's load average is in `raw.json`."
    );
    let _ = writeln!(
        s,
        "- One machine, one driver version (above). Another driver can change any number here."
    );
    let _ = writeln!(
        s,
        "- Harness changes for this package (hub #2979), none inside either renderer: the pipelined loop and the timestamp markers are new measurements, taken after the existing ones and the capture, so the earlier numbers keep their meaning; reports now carry the adapter's vendor and device IDs, the OS, and Windows memory and CPU names; the Meadowbrook scene ships pre-extracted, as the extractor reads it from a source checkout."
    );
    let _ = writeln!(s, "\n## Files\n");
    let _ = writeln!(
        s,
        "`summary.md` (this), `summary.json` (every median with its spread), `raw.json` (every process, command, exit status and report), `raw/` (each report), `adapters.json`, `machine.json`, `options.json`, `captures/`, `diffs/`, `logs/` (each process's error output), `suite.log` (what the screen showed)."
    );
    s
}

#[cfg(test)]
mod tests {
    use super::Spread;

    #[test]
    fn spread_takes_the_middle_and_both_ends() {
        assert_eq!(Spread::of(&[]), None);
        let odd = Spread::of(&[5, 1, 9]).unwrap();
        assert_eq!((odd.median, odd.min, odd.max, odd.runs), (5, 1, 9, 3));
        let even = Spread::of(&[4, 1, 9, 6]).unwrap();
        assert_eq!((even.median, even.min, even.max), (5, 1, 9));
        let big = Spread::of(&[u64::MAX, u64::MAX]).unwrap();
        assert_eq!(big.median, u64::MAX);
    }
}
