//! Studio telemetry is captured once at present, before the next UI or agent request.
//! It is never deterministic input. Unavailable measurements stay absent throughout.
use super::FrameDiagnostics;
use serde::Serialize;
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

/// A timestamp for a completed measurement. Never substitute the time of the request.
pub fn unix_ms() -> Option<u64> {
    u64::try_from(
        SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .ok()?
            .as_millis(),
    )
    .ok()
}

#[derive(Clone, Copy, Debug, Default, Serialize, PartialEq)]
pub struct Frames {
    pub samples: u32,
    pub fps: Option<f32>,
    pub last_ms: Option<f32>,
    pub p95_ms: Option<f32>,
    /// Nearest-rank 50th and 99th percentiles and the largest interval in the window.
    pub median_ms: Option<f32>,
    pub p99_ms: Option<f32>,
    pub worst_ms: Option<f32>,
    /// Intervals longer than 1.5 times the median: a refresh missed at a steady rate.
    pub long_intervals: u32,
    /// The most long intervals in a row.
    pub longest_long_run: u32,
    /// Nearest-rank 95th percentile of the gap between the time step each frame's update
    /// advanced and the interval at which that frame was presented. Motion stays even only
    /// when the two agree. Absent when no update time step was reported.
    pub dt_error_p95_ms: Option<f32>,
}

/// One rolling window per uninterrupted run of Edit or Play in the active scene.
#[derive(Default)]
pub struct Cadence {
    diagnostics: FrameDiagnostics,
    previous: Option<(Instant, u64, bool)>,
    /// Present interval and the update time step of the same frame, in ms.
    pacing: std::collections::VecDeque<(f32, Option<f32>)>,
}

/// Nearest rank, ceil(q/100 * n) - 1, with integer arithmetic at every width.
fn rank(sorted: &[f32], percent: usize) -> Option<f32> {
    let n = sorted.len();
    let skip = n.checked_mul(100 - percent.min(100))? / 100;
    sorted.get(n.checked_sub(skip)?.checked_sub(1)?).copied()
}

impl Cadence {
    /// Do not count the time spent minimized, occluded, asleep or changing maps as a frame.
    pub fn suspend(&mut self) {
        self.previous = None;
    }

    /// Like [`Cadence::presented`], also recording the time step the frame's update advanced.
    pub fn presented_with_step(
        &mut self,
        now: Instant,
        origin: u64,
        playing: bool,
        step: Option<Duration>,
    ) -> Frames {
        let mut frames = self.presented(now, origin, playing);
        if frames.samples == 0 {
            self.pacing.clear();
            return frames;
        }
        let Some(ms) = frames.last_ms else {
            return frames;
        };
        if self.pacing.len() >= self.diagnostics.capacity {
            self.pacing.pop_front();
        }
        self.pacing
            .push_back((ms, step.map(|d| d.as_secs_f32() * 1000.)));
        let mut sorted: Vec<f32> = self.pacing.iter().map(|(ms, _)| *ms).collect();
        sorted.sort_by(f32::total_cmp);
        frames.median_ms = rank(&sorted, 50);
        frames.p99_ms = rank(&sorted, 99);
        frames.worst_ms = sorted.last().copied();
        if let Some(median) = frames.median_ms {
            let (mut run, mut longest, mut count) = (0_u32, 0_u32, 0_u32);
            for (ms, _) in &self.pacing {
                if *ms > median * 1.5 {
                    count = count.saturating_add(1);
                    run = run.saturating_add(1);
                    longest = longest.max(run);
                } else {
                    run = 0;
                }
            }
            frames.long_intervals = count;
            frames.longest_long_run = longest;
        }
        let mut errors: Vec<f32> = self
            .pacing
            .iter()
            .filter_map(|(ms, step)| step.map(|s| (s - ms).abs()))
            .collect();
        errors.sort_by(f32::total_cmp);
        frames.dt_error_p95_ms = rank(&errors, 95);
        frames
    }

    /// Measure intervals between successful desktop presents. An idle editor only draws
    /// when prompted. Never discard a slow Play frame or feed a capped simulation delta here.
    pub fn presented(&mut self, now: Instant, origin: u64, playing: bool) -> Frames {
        let elapsed = self
            .previous
            .replace((now, origin, playing))
            .filter(|(_, id, was_playing)| *id == origin && *was_playing == playing)
            .and_then(|(prior, _, _)| now.checked_duration_since(prior))
            .filter(|d| !d.is_zero() && (playing || *d <= Duration::from_millis(500)));
        let Some(elapsed) = elapsed else {
            self.diagnostics.frame_times_ms.clear();
            self.pacing.clear();
            return Frames::default();
        };
        let diag = &mut self.diagnostics;
        let ms = elapsed.as_secs_f32() * 1000.;
        let series = &diag.frame_times_ms;
        let discard = usize::from(series.len() == diag.capacity);
        let sum = series.iter().skip(discard).sum::<f32>() + ms;
        // The fixed 120-entry window is far below the exact u16 -> f32 bound.
        let count = u16::try_from(series.len() - discard + 1).expect("120 interval window");
        diag.push_frame_ms(ms, f32::from(count) * 1000. / sum);
        Frames {
            samples: u32::from(count),
            fps: Some(diag.fps),
            last_ms: Some(diag.last_frame_ms),
            p95_ms: Some(diag.p95_frame_ms),
            ..Frames::default()
        }
    }
}

#[derive(Clone, Debug, Serialize)]
pub struct Adapter {
    pub name: String,
    pub driver: Option<String>,
    pub driver_info: Option<String>,
    pub backend: String,
}

#[derive(Clone, Copy, Debug, Serialize)]
pub struct Resolution {
    pub window_px: [u32; 2],
    pub viewport_px: Option<[u32; 2]>,
}

#[derive(Clone, Copy, Debug, Default, Serialize)]
pub struct Cpu {
    pub frame_ms: Option<f64>,
    /// Studio update through UI tessellation, including any Play steps and autosave.
    pub ui_ms: Option<f64>,
    pub acquire_ms: Option<f64>,
    pub encode_submit_ms: Option<f64>,
    /// The time step this frame's update advanced, measured between redraws.
    pub update_dt_ms: Option<f64>,
}

#[derive(Clone, Copy, Debug, Default, Serialize)]
pub struct Gpu {
    /// Source of the measured passes. Absent when neither pass was measurable.
    #[serde(serialize_with = "decimal_opt")]
    pub frame_id: Option<u64>,
    pub viewport_ms: Option<f64>,
    /// Timestamp interval of the primary window's interface render pass.
    pub ui_ms: Option<f64>,
}

#[derive(Clone, Copy, Debug, Default, Serialize)]
pub struct Memory {
    #[serde(serialize_with = "decimal_opt")]
    pub resident_bytes: Option<u64>,
}

#[derive(Clone, Copy, Debug, Default, Serialize)]
pub struct Render {
    pub viewport_draw_calls: Option<u32>,
    pub viewport_instances: Option<u32>,
}

#[derive(Clone, Copy, Debug, Default, Serialize)]
pub struct World {
    pub entities: Option<u32>,
    pub layers: Option<u32>,
    pub scenes: Option<u32>,
}

#[derive(Clone, Copy, Debug, Default, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum NetworkSource {
    #[default]
    None,
    LocalCheck,
}

#[derive(Clone, Copy, Debug, Default, Serialize)]
pub struct Network {
    pub source: NetworkSource,
    #[serde(serialize_with = "decimal_opt")]
    pub sample_unix_ms: Option<u64>,
    #[serde(serialize_with = "decimal_opt")]
    pub inputs_sent: Option<u64>,
    #[serde(serialize_with = "decimal_opt")]
    pub inputs_received: Option<u64>,
    pub bytes_per_input_packet: Option<u32>,
    pub median_rtt_ms: Option<f64>,
}

fn decimal<S: serde::Serializer>(value: &u64, serializer: S) -> Result<S::Ok, S::Error> {
    serializer.collect_str(value)
}

fn decimal_opt<S: serde::Serializer>(
    value: &Option<u64>,
    serializer: S,
) -> Result<S::Ok, S::Error> {
    match value {
        Some(n) => decimal(n, serializer),
        None => serializer.serialize_none(),
    }
}

/// A local diagnostic observation, not a durable game or project document.
#[derive(Clone, Debug, Serialize)]
pub struct Snapshot {
    pub version: u32,
    #[serde(serialize_with = "decimal")]
    pub frame_id: u64,
    #[serde(serialize_with = "decimal")]
    pub captured_unix_ms: u64,
    pub scene: String,
    pub playing: bool,
    pub adapter: Adapter,
    pub resolution: Resolution,
    pub frame: Frames,
    pub cpu: Cpu,
    pub gpu: Gpu,
    pub memory: Memory,
    pub render: Render,
    pub world: World,
    pub network: Network,
}

impl Snapshot {
    /// MCP, Studio and the user's text export use the same immutable observation.
    /// Construct the log on demand so interactive frames need not format it.
    pub fn wire(&self) -> Result<serde_json::Value, serde_json::Error> {
        let mut value = serde_json::to_value(self)?;
        value["log_text"] = serde_json::Value::String(self.log_text());
        Ok(value)
    }

    /// Generated from the same fields as the live panel. Omit unavailable measurements.
    pub fn log_text(&self) -> String {
        let mut lines = vec![
            format!("Patina Studio diagnostics v{}", self.version),
            format!("Captured Unix ms = {}", self.captured_unix_ms),
            format!("Frame = {}", self.frame_id),
            format!("Scene = {:?}", self.scene),
            format!("Mode = {}", if self.playing { "Play" } else { "Edit" }),
        ];
        for (heading, rows) in self.sections() {
            if !rows.is_empty() {
                lines.push(format!("\n[{heading}]"));
                lines.extend(
                    rows.into_iter()
                        .map(|(key, value)| format!("{key} = {value}")),
                );
            }
        }
        lines.push(String::new());
        lines.join("\n")
    }

    /// The presentation order is shared by the panel and the text report.
    pub fn sections(&self) -> Vec<Section> {
        let size = |[w, h]: [u32; 2]| format!("{w} x {h}");
        let mut device = vec![
            ("Adapter", format!("{:?}", self.adapter.name)),
            ("Backend", self.adapter.backend.clone()),
            ("Window px", size(self.resolution.window_px)),
        ];
        if let Some(driver) = &self.adapter.driver {
            device.push(("Driver", format!("{driver:?}")));
        }
        if let Some(info) = &self.adapter.driver_info {
            device.push(("Driver info", format!("{info:?}")));
        }
        if let Some(px) = self.resolution.viewport_px {
            device.push(("Viewport px", size(px)));
        }

        let mut frame = vec![("Intervals", self.frame.samples.to_string())];
        measurement(&mut frame, "FPS", self.frame.fps);
        measurement(&mut frame, "Last ms", self.frame.last_ms);
        measurement(&mut frame, "p95 ms", self.frame.p95_ms);
        measurement(&mut frame, "Median ms", self.frame.median_ms);
        measurement(&mut frame, "p99 ms", self.frame.p99_ms);
        measurement(&mut frame, "Worst ms", self.frame.worst_ms);
        if self.frame.median_ms.is_some() {
            frame.push(("Long intervals", self.frame.long_intervals.to_string()));
            frame.push(("Longest long run", self.frame.longest_long_run.to_string()));
        }
        measurement(
            &mut frame,
            "Step vs present p95 ms",
            self.frame.dt_error_p95_ms,
        );

        let mut cpu = Vec::new();
        measurement(&mut cpu, "Redraw to present ms", self.cpu.frame_ms);
        measurement(&mut cpu, "Update and UI ms", self.cpu.ui_ms);
        measurement(&mut cpu, "Acquire ms", self.cpu.acquire_ms);
        measurement(&mut cpu, "Encode and submit ms", self.cpu.encode_submit_ms);
        measurement(&mut cpu, "Update step ms", self.cpu.update_dt_ms);
        let mut gpu = Vec::new();
        add(&mut gpu, "Source frame", self.gpu.frame_id);
        measurement(&mut gpu, "Viewport ms", self.gpu.viewport_ms);
        measurement(&mut gpu, "Interface ms", self.gpu.ui_ms);

        let mut render = Vec::new();
        add(&mut render, "Draw calls", self.render.viewport_draw_calls);
        add(&mut render, "Instances", self.render.viewport_instances);
        let mut memory = Vec::new();
        add(&mut memory, "Resident bytes", self.memory.resident_bytes);
        let mut world = Vec::new();
        add(&mut world, "Entities", self.world.entities);
        add(&mut world, "Layers", self.world.layers);
        add(&mut world, "Project scenes", self.world.scenes);
        let mut network = Vec::new();
        if matches!(self.network.source, NetworkSource::LocalCheck) {
            add(&mut network, "Sample Unix ms", self.network.sample_unix_ms);
            add(&mut network, "Inputs sent", self.network.inputs_sent);
            add(
                &mut network,
                "Inputs received",
                self.network.inputs_received,
            );
            add(
                &mut network,
                "Input packet bytes",
                self.network.bytes_per_input_packet,
            );
            add(&mut network, "Median RTT ms", self.network.median_rtt_ms);
        }
        vec![
            ("Frame timing", frame),
            ("CPU elapsed", cpu),
            ("GPU timestamps", gpu),
            ("Viewport rendering", render),
            ("Process", memory),
            ("Scene", world),
            ("Network local check", network),
            ("Display", device),
        ]
    }
}

pub type Section = (&'static str, Vec<(&'static str, String)>);

/// Keep the interface and its exported text equally legible. The numeric wire
/// fields retain the full sample, including sub-microsecond spans.
fn measurement<T: Into<f64>>(
    rows: &mut Vec<(&'static str, String)>,
    key: &'static str,
    value: Option<T>,
) {
    if let Some(raw) = value {
        let n = raw.into();
        let text = if key == "FPS" && n > 0. && n < 0.1 {
            "<0.1".into()
        } else if n > 0. && n < 0.001 {
            "<0.001".into()
        } else if key == "FPS" {
            format!("{n:.1}")
        } else {
            format!("{n:.3}")
        };
        rows.push((key, text));
    }
}

fn add<T: std::fmt::Display>(
    rows: &mut Vec<(&'static str, String)>,
    name: &'static str,
    value: Option<T>,
) {
    if let Some(value) = value {
        rows.push((name, value.to_string()));
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_stationary_or_changed_view_does_not_inherit_a_fictional_rate() {
        let mut window = Cadence::default();
        let mut now = Instant::now();
        assert_eq!(window.presented(now, 7, false), Frames::default());
        now += Duration::from_millis(4);
        let frame = window.presented(now, 7, false);
        assert_eq!(frame.samples, 1);
        assert_eq!(frame.fps, Some(250.0));
        now += Duration::from_secs(3);
        assert_eq!(window.presented(now, 7, false), Frames::default());
        now += Duration::from_millis(4);
        assert_eq!(window.presented(now, 7, true), Frames::default());
        now += Duration::from_secs(2);
        let slow = window.presented(now, 7, true);
        assert_eq!(slow.last_ms, Some(2000.));
        assert_eq!(slow.fps, Some(0.5));
        now += Duration::from_millis(9);
        assert_eq!(window.presented(now, 8, true), Frames::default());
        window.suspend();
        now += Duration::from_secs(4);
        assert_eq!(window.presented(now, 8, true), Frames::default());
    }

    #[test]
    fn nearest_rank_and_rate_use_the_measured_rolling_window() {
        let mut window = Cadence::default();
        let mut now = Instant::now();
        window.presented(now, 1, true);
        let mut result = Frames::default();
        for ms in 1..=20 {
            now += Duration::from_millis(ms);
            result = window.presented(now, 1, true);
        }
        assert_eq!(result.samples, 20);
        assert_eq!(result.p95_ms, Some(19.));
        assert_eq!(result.last_ms, Some(20.));
        assert!((result.fps.unwrap() - 20_000. / 210.).abs() < 0.001);
        for _ in 0..120 {
            now += Duration::from_millis(5);
            result = window.presented(now, 1, true);
        }
        assert_eq!(result.samples, 120);
        assert_eq!(result.p95_ms, Some(5.));
        assert_eq!(result.fps, Some(200.));
    }

    #[test]
    fn pacing_counts_missed_refreshes_and_steps_that_disagree_with_presents() {
        let ms = |n: u64| Duration::from_micros(n);
        let mut window = Cadence::default();
        let mut now = Instant::now();
        assert_eq!(
            window.presented_with_step(now, 1, true, None),
            Frames::default()
        );
        // 165 Hz with two consecutive missed refreshes and one single miss.
        let pattern = [6061, 6061, 12121, 12121, 6061, 6061, 12121, 6061];
        let mut frame = Frames::default();
        for (i, us) in pattern.iter().enumerate() {
            now += ms(*us);
            // The update reports a steady step even though presents doubled.
            let step = if i == 7 { None } else { Some(ms(6061)) };
            frame = window.presented_with_step(now, 1, true, step);
        }
        assert_eq!(frame.samples, 8);
        assert!((frame.median_ms.unwrap() - 6.061).abs() < 0.01);
        assert!((frame.worst_ms.unwrap() - 12.121).abs() < 0.01);
        assert_eq!(frame.p99_ms, frame.worst_ms);
        assert_eq!(frame.long_intervals, 3);
        assert_eq!(frame.longest_long_run, 2);
        // Seven reported steps, three of them 6.06 ms short of their present interval.
        assert!((frame.dt_error_p95_ms.unwrap() - 6.06).abs() < 0.01);
        // A changed map starts a new window with no carried intervals.
        now += ms(6061);
        assert_eq!(
            window.presented_with_step(now, 2, true, Some(ms(6061))),
            Frames::default()
        );
        now += ms(6061);
        let fresh = window.presented_with_step(now, 2, true, Some(ms(6061)));
        assert_eq!((fresh.samples, fresh.long_intervals), (1, 0));
        assert!(fresh.dt_error_p95_ms.unwrap() < 0.01);
    }

    #[test]
    fn slow_frames_and_short_spans_remain_distinguishable_from_zero() {
        let mut rows = vec![];
        for fps in [0., 0.0004, 0.04, 0.1] {
            measurement(&mut rows, "FPS", Some(fps));
        }
        measurement(&mut rows, "Last ms", Some(0.0004));
        assert_eq!(
            rows.iter().map(|(_, v)| v.as_str()).collect::<Vec<_>>(),
            ["0.0", "<0.1", "<0.1", "0.1", "<0.001"]
        );
    }

    #[test]
    fn text_and_agent_measurements_match_without_placeholder_values() {
        let snapshot = Snapshot {
            version: 1,
            frame_id: u64::MAX,
            captured_unix_ms: 1_800_000_000_000,
            scene: "Meadow\n[forged]".into(),
            playing: true,
            adapter: Adapter {
                name: "Test adapter".into(),
                driver: Some("driver A".into()),
                driver_info: None,
                backend: "Vulkan".into(),
            },
            resolution: Resolution {
                window_px: [1600, 900],
                viewport_px: Some([1280, 720]),
            },
            frame: Frames {
                samples: 1,
                fps: Some(125.),
                last_ms: Some(8.),
                p95_ms: Some(8.),
                ..Default::default()
            },
            memory: Memory {
                resident_bytes: Some(1_u64 << 34),
            },
            gpu: Gpu::default(),
            cpu: Cpu {
                ui_ms: Some(2.25),
                ..Default::default()
            },
            render: Render::default(),
            world: World::default(),
            network: Network::default(),
        };
        let m = snapshot.wire().unwrap();
        assert_eq!(m["frame_id"], u64::MAX.to_string());
        assert_eq!(m["memory"]["resident_bytes"], "17179869184");
        assert_eq!(m["frame"]["fps"], 125.);
        assert_eq!(m["cpu"]["ui_ms"], 2.25);
        // Unmeasured pacing stays null rather than zero; counts are only listed with a median.
        assert_eq!(m["frame"]["median_ms"], serde_json::Value::Null);
        assert_eq!(m["frame"]["dt_error_p95_ms"], serde_json::Value::Null);
        assert_eq!(m["frame"]["long_intervals"], 0);
        assert_eq!(m["cpu"]["update_dt_ms"], serde_json::Value::Null);
        assert_eq!(
            m["gpu"],
            serde_json::json!({"frame_id":null,"viewport_ms":null,"ui_ms":null})
        );
        let text = snapshot.log_text();
        assert_eq!(m["log_text"], text);
        for part in [
            "FPS = 125",
            "p95 ms = 8",
            "1280 x 720",
            "driver A",
            "Vulkan",
            "17179869184",
        ] {
            assert!(text.contains(part));
        }
        assert!(!text.contains("[GPU timestamps]"));
        assert!(!text.contains("Long intervals"));
        assert!(!text.contains("\n[forged]"));

        let partial = Snapshot {
            gpu: Gpu {
                frame_id: Some(u64::MAX - 1),
                viewport_ms: None,
                ui_ms: Some(0.125),
            },
            ..snapshot
        };
        let wire = partial.wire().unwrap();
        assert_eq!(
            wire["gpu"],
            serde_json::json!({"frame_id":"18446744073709551614","viewport_ms":null,"ui_ms":0.125})
        );
        let text = partial.log_text();
        assert_eq!(wire["log_text"], text);
        assert!(text.contains(concat!(
            "\n[CPU elapsed]\nUpdate and UI ms = 2.250\n",
            "\n[GPU timestamps]\nSource frame = 18446744073709551614\nInterface ms = 0.125\n\n"
        )));
    }
}
