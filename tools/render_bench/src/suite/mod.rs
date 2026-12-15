//! `render-bench-suite`: the whole head-to-head on one machine, for someone with no toolchain.
//!
//! It reads the machine, proves the adapter on each backend before anything runs, then runs
//! every scene on every renderer variant in its own process (interleaved, repeated, warmed
//! up), a separate set of GPU-timed runs, and one presorted run for pixel parity. Each run is
//! checked to have used the proven adapter. Every raw report, capture, diff and log is kept in
//! one results folder, summarised in `summary.md` and zipped; the zip's path is printed last.
//! Nothing is uploaded, and no port is opened.

pub mod adapters;
pub mod machine;
pub mod summary;
pub mod zip;

use std::fs::File;
use std::io::Write;
use std::path::{Path, PathBuf};
use std::process::{Command, ExitCode, Stdio};
use std::time::{Duration, Instant};

use serde::Serialize;

use adapters::{AdapterRecord, BackendProof, Judgement};

/// Every scene, as `tools/render_bench/run.py` runs them.
pub const SCENES: [&str; 10] = [
    "meadowbrook",
    "sprites-10k",
    "sprites-100k",
    "textures-31",
    "textures-256",
    "tilemap",
    "text-glyphs",
    "lights-64",
    "lights-300",
    "ui-hud",
];

/// A renderer variant: its name, its binary, its GPU-timed binary and extra arguments.
pub struct Variant {
    /// `current`, `lean-native` or `lean-bounded`.
    pub name: &'static str,
    /// The binary of the timing runs.
    pub binary: &'static str,
    /// The binary of the GPU-timed runs.
    pub timed_binary: &'static str,
    /// Extra arguments.
    pub args: &'static [&'static str],
}

/// The variants, as `run.py`.
pub const VARIANTS: [Variant; 3] = [
    Variant {
        name: "current",
        binary: "render-bench-current",
        timed_binary: "render-bench-current-timed",
        args: &[],
    },
    Variant {
        name: "lean-native",
        binary: "render-bench-lean",
        timed_binary: "render-bench-lean",
        args: &["--table-mode", "native"],
    },
    Variant {
        name: "lean-bounded",
        binary: "render-bench-lean",
        timed_binary: "render-bench-lean",
        args: &["--table-mode", "bounded"],
    },
];

/// Exit status when the adapter proof refuses the run.
pub const EXIT_ADAPTER_REFUSED: u8 = 3;
/// Exit status when a run used another adapter than the proven one.
pub const EXIT_ADAPTER_CHANGED: u8 = 4;
/// Exit status when the harness itself broke on some run (results are still written).
pub const EXIT_HARNESS_FAILED: u8 = 5;
/// The results zip could not be written; the results folder holds everything (the summary
/// still says whether the runs themselves stopped, broke or finished).
pub const EXIT_ZIP_FAILED: u8 = 7;
/// The longest one run may take before it is stopped and recorded as a harness failure.
pub const RUN_TIMEOUT: Duration = Duration::from_secs(30 * 60);

/// The suite's options.
#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
pub struct SuiteOptions {
    /// Where results folders and zips go.
    pub out: PathBuf,
    /// Where the renderer binaries and the Meadowbrook scene are.
    pub bin_dir: PathBuf,
    /// Backends, in order.
    pub backends: Vec<String>,
    /// Scenes, in order.
    pub scenes: Vec<String>,
    /// Timing runs of each variant.
    pub runs: u32,
    /// GPU-timed runs of each variant.
    pub gpu_runs: u32,
    /// Measured frames.
    pub frames: u32,
    /// Measured frames on `sprites-100k`.
    pub frames_100k: u32,
    /// Warm-up frames.
    pub warmup: u32,
    /// Pipelined frames.
    pub pipelined_frames: u32,
    /// Run the presorted parity pass.
    pub presorted: bool,
    /// [`Judgement::expect`].
    pub expect_adapter: Option<String>,
    /// [`Judgement::allow_software`].
    pub allow_software: bool,
    /// [`Judgement::allow_integrated`].
    pub allow_integrated: bool,
    /// Prove the adapters, write the results and stop, without benchmarking.
    pub adapters_only: bool,
}

const USAGE: &str = "render-bench-suite [--out DIR] [--backends dx12,vulkan] [--scenes a,b] [--runs N] [--gpu-runs N]
  [--frames N] [--frames-100k N] [--warmup N] [--pipelined-frames N] [--quick] [--no-presorted]
  [--expect-adapter TEXT] [--allow-software] [--allow-integrated] [--adapters-only] [--bin-dir DIR]";

fn default_backends() -> Vec<String> {
    let list: &[&str] = if cfg!(windows) {
        &["dx12", "vulkan"]
    } else if cfg!(target_os = "macos") {
        &["metal"]
    } else {
        &["vulkan", "gl"]
    };
    list.iter().map(|s| (*s).to_owned()).collect()
}

fn list(text: &str) -> Vec<String> {
    text.split(',')
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map(str::to_owned)
        .collect()
}

fn number(flag: &str, text: &str) -> Result<u32, String> {
    text.parse()
        .map_err(|_| format!("{flag} expects a whole number; got {text:?}"))
}

impl SuiteOptions {
    /// Parses the arguments; `exe_dir` is where the suite binary is.
    ///
    /// # Errors
    /// An unknown or malformed argument, with the usage.
    pub fn parse(args: impl IntoIterator<Item = String>, exe_dir: &Path) -> Result<Self, String> {
        let mut o = Self {
            out: exe_dir.join("results"),
            bin_dir: exe_dir.to_path_buf(),
            backends: default_backends(),
            scenes: SCENES.iter().map(|s| (*s).to_owned()).collect(),
            runs: 5,
            gpu_runs: 3,
            frames: 300,
            frames_100k: 100,
            warmup: 60,
            pipelined_frames: 300,
            presorted: true,
            expect_adapter: None,
            allow_software: false,
            allow_integrated: false,
            adapters_only: false,
        };
        let mut args = args.into_iter();
        while let Some(flag) = args.next() {
            let mut value = || {
                args.next()
                    .ok_or_else(|| format!("{flag} needs a value\nusage: {USAGE}"))
            };
            match flag.as_str() {
                "--out" => o.out = PathBuf::from(value()?),
                "--bin-dir" => o.bin_dir = PathBuf::from(value()?),
                "--backends" => o.backends = list(&value()?),
                "--scenes" => o.scenes = list(&value()?),
                "--runs" => o.runs = number(&flag, &value()?)?,
                "--gpu-runs" => o.gpu_runs = number(&flag, &value()?)?,
                "--frames" => o.frames = number(&flag, &value()?)?,
                "--frames-100k" => o.frames_100k = number(&flag, &value()?)?,
                "--warmup" => o.warmup = number(&flag, &value()?)?,
                "--pipelined-frames" => o.pipelined_frames = number(&flag, &value()?)?,
                "--quick" => {
                    (o.runs, o.gpu_runs, o.frames, o.frames_100k, o.warmup) = (1, 1, 30, 10, 10);
                    o.pipelined_frames = 30;
                }
                "--no-presorted" => o.presorted = false,
                "--expect-adapter" => {
                    let text = value()?;
                    o.expect_adapter = (!text.trim().is_empty()).then(|| text.trim().to_owned());
                }
                "--allow-software" => o.allow_software = true,
                "--allow-integrated" => o.allow_integrated = true,
                "--adapters-only" => o.adapters_only = true,
                "--help" | "-h" => return Err(format!("usage: {USAGE}")),
                _ => return Err(format!("unknown argument {flag:?}\nusage: {USAGE}")),
            }
        }
        for backend in &o.backends {
            adapters::backend_flag(backend)?;
        }
        for scene in &o.scenes {
            if !SCENES.contains(&scene.as_str()) {
                return Err(format!(
                    "unknown scene {scene:?}: use {}",
                    SCENES.join(", ")
                ));
            }
        }
        if o.backends.is_empty() || o.scenes.is_empty() {
            return Err("give at least one backend and one scene".to_owned());
        }
        if o.runs == 0 || o.frames == 0 || o.frames_100k == 0 {
            return Err("--runs, --frames and --frames-100k must be at least 1".to_owned());
        }
        if o.gpu_runs > 0 && !(1..=crate::gpu_time::MAX_TIMED_FRAMES).contains(&o.pipelined_frames)
        {
            return Err(format!(
                "GPU-timed runs time the pipelined frames: --pipelined-frames must be 1 to {} (or --gpu-runs 0)",
                crate::gpu_time::MAX_TIMED_FRAMES
            ));
        }
        Ok(o)
    }

    fn judgement(&self) -> Judgement {
        Judgement {
            expect: self.expect_adapter.clone(),
            allow_software: self.allow_software,
            allow_integrated: self.allow_integrated,
        }
    }
}

/// One process the suite ran.
#[derive(Debug, Clone, Serialize)]
pub struct Entry {
    /// `timing`, `gpu-time` or `presorted`.
    pub kind: String,
    /// Backend asked for.
    pub backend: String,
    /// Scene.
    pub scene: String,
    /// Variant.
    pub variant: String,
    /// Run number within its kind, from 0.
    pub run: u32,
    /// The command line.
    pub command: Vec<String>,
    /// Exit code (`None`: killed by a signal or by the suite's timeout).
    pub exit: Option<i32>,
    /// Stopped after [`RUN_TIMEOUT`].
    pub timed_out: bool,
    /// The last lines of its standard error (the whole is in `logs/`).
    pub stderr_tail: String,
    /// Load average before it started (Linux only).
    pub load_average: Option<String>,
    /// Wall time of the whole process, milliseconds.
    pub process_ms: u64,
    /// Its report, when it finished.
    pub report: Option<serde_json::Value>,
}

impl Entry {
    /// The run finished and wrote its report.
    #[must_use]
    pub fn ok(&self) -> bool {
        self.exit == Some(0) && self.report.is_some()
    }

    /// The renderer refused the scene through its own typed capacity error (the renderer
    /// binary's exit 6), as opposed to a device, poll, readback or scene-file error, a crash, a
    /// timeout or a missing report, which are harness failures.
    #[must_use]
    pub fn refused(&self) -> bool {
        self.exit == Some(i32::from(crate::EXIT_SCENE_REFUSED)) && !self.timed_out
    }

    /// The last line of its standard error.
    #[must_use]
    pub fn last_line(&self) -> String {
        self.stderr_tail
            .lines()
            .rev()
            .find(|l| !l.trim().is_empty())
            .unwrap_or("(no message)")
            .trim()
            .to_owned()
    }
}

/// Prints to the screen and to `suite.log`.
pub struct Log {
    file: Option<File>,
}

impl Log {
    /// A log writing to `path`, or to the screen only if it cannot be created.
    #[must_use]
    pub fn new(path: &Path) -> Self {
        Self {
            file: File::create(path).ok(),
        }
    }

    /// One line.
    pub fn line(&mut self, text: &str) {
        println!("{text}");
        if let Some(f) = &mut self.file {
            let _ = writeln!(f, "{text}");
        }
    }
}

fn exe(dir: &Path, name: &str) -> PathBuf {
    dir.join(format!("{name}{}", std::env::consts::EXE_SUFFIX))
}

fn write_json(path: &Path, value: &impl Serialize) -> Result<(), String> {
    let text = serde_json::to_string_pretty(value).map_err(|e| e.to_string())?;
    std::fs::write(path, text).map_err(|e| format!("{}: {e}", path.display()))
}

struct Job<'a> {
    kind: &'static str,
    backend: &'a str,
    scene: &'a str,
    variant: &'a Variant,
    run: u32,
    capture: Option<PathBuf>,
}

/// Runs one process and keeps its report and log.
fn run_one(o: &SuiteOptions, dir: &Path, meadowbrook: &Path, job: &Job<'_>) -> Entry {
    let timed = job.kind == "gpu-time";
    let binary = if timed {
        job.variant.timed_binary
    } else {
        job.variant.binary
    };
    let tag = format!(
        "{}-{}-{}-{}-{}",
        job.kind, job.backend, job.scene, job.variant.name, job.run
    );
    let report_path = dir.join("raw").join(format!("{tag}.json"));
    let log_path = dir.join("logs").join(format!("{tag}.stderr.txt"));
    let _ = std::fs::remove_file(&report_path);
    let mut args: Vec<String> = Vec::new();
    if job.scene == "meadowbrook" {
        args.extend(["--scene-file".to_owned(), meadowbrook.display().to_string()]);
    } else {
        args.extend(["--scene".to_owned(), job.scene.to_owned()]);
    }
    let (frames, warmup, pipelined) = match job.kind {
        "presorted" => (5, 2, 0),
        "gpu-time" => (10, o.warmup, o.pipelined_frames),
        _ if job.scene == "sprites-100k" => (o.frames_100k, o.warmup, o.pipelined_frames),
        _ => (o.frames, o.warmup, o.pipelined_frames),
    };
    args.extend([
        "--warmup".to_owned(),
        warmup.to_string(),
        "--frames".to_owned(),
        frames.to_string(),
        "--pipelined-frames".to_owned(),
        pipelined.to_string(),
        "--out".to_owned(),
        report_path.display().to_string(),
    ]);
    args.extend(job.variant.args.iter().map(|s| (*s).to_owned()));
    if job.kind == "presorted" {
        args.push("--presorted".to_owned());
    }
    if timed {
        args.push("--gpu-timestamps".to_owned());
    }
    if let Some(capture) = &job.capture {
        args.extend(["--capture".to_owned(), capture.display().to_string()]);
    }
    let program = exe(&o.bin_dir, binary);
    let mut command = vec![program.display().to_string()];
    command.extend(args.iter().cloned());
    let mut entry = Entry {
        kind: job.kind.to_owned(),
        backend: job.backend.to_owned(),
        scene: job.scene.to_owned(),
        variant: job.variant.name.to_owned(),
        run: job.run,
        command,
        exit: None,
        timed_out: false,
        stderr_tail: String::new(),
        load_average: machine::load_average(),
        process_ms: 0,
        report: None,
    };
    let started = Instant::now();
    let spawned = File::create(&log_path).and_then(|log| {
        Command::new(&program)
            .args(&args)
            .env("WGPU_BACKEND", job.backend)
            .stdout(Stdio::null())
            .stderr(Stdio::from(log))
            .spawn()
    });
    match spawned {
        Err(e) => entry.stderr_tail = format!("could not start {}: {e}", program.display()),
        Ok(mut child) => loop {
            match child.try_wait() {
                Ok(Some(status)) => {
                    entry.exit = status.code();
                    break;
                }
                Ok(None) if started.elapsed() > RUN_TIMEOUT => {
                    let _ = child.kill();
                    let _ = child.wait();
                    entry.timed_out = true;
                    break;
                }
                Ok(None) => std::thread::sleep(Duration::from_millis(20)),
                Err(e) => {
                    entry.stderr_tail = format!("waiting for the run: {e}");
                    break;
                }
            }
        },
    }
    entry.process_ms = u64::try_from(started.elapsed().as_millis()).unwrap_or(u64::MAX);
    if let Ok(text) = std::fs::read_to_string(&log_path) {
        let lines: Vec<&str> = text.lines().collect();
        let tail = &lines[lines.len().saturating_sub(20)..];
        let joined = tail.join("\n");
        if entry.stderr_tail.is_empty() {
            entry.stderr_tail = joined;
        } else {
            entry.stderr_tail = format!("{}\n{joined}", entry.stderr_tail);
        }
    }
    if entry.exit == Some(0) {
        entry.report = std::fs::read_to_string(&report_path)
            .ok()
            .and_then(|t| serde_json::from_str(&t).ok());
    }
    entry
}

/// What [`run`] produced, for the summary.
pub struct Outcome {
    /// The results folder.
    pub dir: PathBuf,
    /// Every process.
    pub entries: Vec<Entry>,
    /// The adapter proof.
    pub proofs: Vec<BackendProof>,
    /// The exit status.
    pub status: u8,
    /// Why the suite stopped early, if it did.
    pub stopped: Option<String>,
}

/// The suite's `main`.
#[must_use]
pub fn main() -> ExitCode {
    let exe_dir = std::env::current_exe()
        .ok()
        .and_then(|p| p.parent().map(Path::to_path_buf))
        .unwrap_or_else(|| PathBuf::from("."));
    let options = match SuiteOptions::parse(std::env::args().skip(1), &exe_dir) {
        Ok(o) => o,
        Err(e) => {
            eprintln!("render-bench-suite: {e}");
            return ExitCode::from(2);
        }
    };
    let unix = machine::unix_now();
    let name = format!("patina-render-bench-{}", machine::stamp(unix));
    let dir = options.out.join(&name);
    for sub in ["raw", "logs", "captures", "diffs"] {
        if let Err(e) = std::fs::create_dir_all(dir.join(sub)) {
            eprintln!(
                "render-bench-suite: cannot create {}: {e}",
                dir.join(sub).display()
            );
            return ExitCode::from(2);
        }
    }
    let mut log = Log::new(&dir.join("suite.log"));
    let outcome = run(&options, &dir, &mut log);
    let summary = summary::write(&options, &outcome, &mut log);
    if let Err(e) = summary {
        log.line(&format!("Could not write the summary: {e}"));
    }
    let zip_path = options.out.join(format!("{name}.zip"));
    log.line("");
    match zip::write_dir(&dir, &zip_path, unix) {
        Ok(bytes) => {
            log.line(&format!("Results folder: {}", dir.display()));
            log.line(&format!(
                "RESULTS ZIP (send this one back): {}  ({bytes} bytes)",
                zip_path.display()
            ));
        }
        Err(e) => {
            log.line(&format!("Results folder: {}", dir.display()));
            log.line(&format!(
                "Could not zip the results ({e}); send the folder instead."
            ));
            log.line("Nothing was uploaded.");
            return ExitCode::from(EXIT_ZIP_FAILED);
        }
    }
    log.line("Nothing was uploaded. The zip stays on this machine until you send it.");
    ExitCode::from(outcome.status)
}

/// Proves the adapters, then runs every job. Never returns early without the proof and the
/// entries so far, so a stopped suite still leaves evidence.
pub fn run(o: &SuiteOptions, dir: &Path, log: &mut Log) -> Outcome {
    log.line("Patina renderer head-to-head: current (engine_render) against lean (engine_gpu_2d).");
    log.line("Offscreen, uncapped, no vsync. Nothing is uploaded and no network is used.");
    log.line("");
    let machine = machine::Machine::read();
    log.line(&format!("OS:      {}", machine.os));
    log.line(&format!(
        "CPU:     {} ({} logical)",
        machine.cpu, machine.logical_cpus
    ));
    log.line(&format!("Memory:  {:.1} GiB", gib(machine.memory_bytes)));
    log.line(&format!("Power:   {}", machine.power.replace('\n', " ")));
    log.line(&format!("Package: {}", machine.built_from));
    let _ = write_json(&dir.join("machine.json"), &machine);
    let _ = std::fs::write(dir.join("nvidia-smi-before.txt"), machine::nvidia_smi());
    let _ = write_json(&dir.join("options.json"), o);

    let mut outcome = Outcome {
        dir: dir.to_path_buf(),
        entries: Vec::new(),
        proofs: adapters::prove(&o.backends, &o.judgement()),
        status: 0,
        stopped: None,
    };
    log.line("");
    log.line("Adapter proof (the adapter both renderers will take on each backend):");
    for proof in &outcome.proofs {
        log.line(&format!("  {}:", proof.backend));
        for a in &proof.adapters {
            let mark = if proof.selected.as_ref() == Some(a) {
                "  <- selected"
            } else {
                ""
            };
            log.line(&format!("    - {}{mark}", a.line()));
        }
        if proof.adapters.is_empty() {
            log.line("    (no adapters)");
        }
    }
    let _ = write_json(&dir.join("adapters.json"), &outcome.proofs);
    let refusals: Vec<String> = outcome
        .proofs
        .iter()
        .filter_map(|p| p.refusal.clone())
        .collect();
    if !refusals.is_empty() {
        log.line("");
        log.line("STOPPED BEFORE BENCHMARKING:");
        for r in &refusals {
            for line in r.lines() {
                log.line(&format!("  {line}"));
            }
        }
        outcome.status = EXIT_ADAPTER_REFUSED;
        outcome.stopped = Some(refusals.join("\n"));
        return outcome;
    }
    if outcome
        .proofs
        .iter()
        .any(|p| p.selected.as_ref().is_some_and(|a| a.software))
    {
        log.line("");
        log.line("NOTE: a software rasterizer was allowed (--allow-software). Its times are CPU times, never GPU times.");
    }
    if o.adapters_only {
        outcome.stopped = Some("--adapters-only: no benchmark was run".to_owned());
        return outcome;
    }

    let missing: Vec<String> = VARIANTS
        .iter()
        .flat_map(|v| {
            let mut names = vec![v.binary];
            if o.gpu_runs > 0 {
                names.push(v.timed_binary);
            }
            names
        })
        .filter(|b| !exe(&o.bin_dir, b).is_file())
        .map(|b| exe(&o.bin_dir, b).display().to_string())
        .collect();
    if !missing.is_empty() {
        log.line(&format!(
            "STOPPED: missing binaries next to the suite: {}",
            missing.join(", ")
        ));
        outcome.status = EXIT_HARNESS_FAILED;
        outcome.stopped = Some(format!("missing binaries: {}", missing.join(", ")));
        return outcome;
    }
    let meadowbrook = o.bin_dir.join("meadowbrook-scene");
    let mut scenes: Vec<&str> = o.scenes.iter().map(String::as_str).collect();
    if scenes.contains(&"meadowbrook") && !meadowbrook.join("scene.json").is_file() {
        let extract = exe(&o.bin_dir, "render-bench-extract-meadowbrook");
        let out = dir.join("meadowbrook-scene");
        let made = extract.is_file()
            && Command::new(&extract)
                .arg(&out)
                .status()
                .is_ok_and(|s| s.success());
        if made {
            log.line(&format!(
                "Extracted the Meadowbrook scene into {}",
                out.display()
            ));
        } else {
            log.line(&format!(
                "HARNESS: no Meadowbrook scene at {} and it could not be extracted; meadowbrook is skipped.",
                meadowbrook.display()
            ));
            outcome.status = EXIT_HARNESS_FAILED;
            scenes.retain(|s| *s != "meadowbrook");
        }
    }
    let meadowbrook = if meadowbrook.join("scene.json").is_file() {
        meadowbrook
    } else {
        dir.join("meadowbrook-scene")
    };

    let per_scene = o.runs + o.gpu_runs + u32::from(o.presorted);
    let total = u64::from(per_scene)
        * 3
        * u64::try_from(scenes.len() * o.backends.len()).unwrap_or(u64::MAX);
    log.line("");
    log.line(&format!(
        "Running {total} processes: {} timing runs, {} GPU-timed runs{} of each of 3 variants, on {} scenes and {} backends.",
        o.runs,
        o.gpu_runs,
        if o.presorted { " and 1 presorted parity run" } else { "" },
        scenes.len(),
        o.backends.len()
    ));
    log.line("Leave the machine alone until it finishes: other programs change the numbers.");
    let started = Instant::now();
    let mut done: u64 = 0;
    for proof in outcome.proofs.clone() {
        let Some(expected) = proof.selected.clone() else {
            continue;
        };
        let backend = proof.backend.as_str();
        for scene in &scenes {
            let mut jobs: Vec<Job<'_>> = Vec::new();
            for run in 0..o.runs {
                for variant in &VARIANTS {
                    let capture = (run == 0).then(|| {
                        dir.join("captures")
                            .join(format!("{backend}-{scene}-{}.png", variant.name))
                    });
                    jobs.push(Job {
                        kind: "timing",
                        backend,
                        scene,
                        variant,
                        run,
                        capture,
                    });
                }
            }
            for run in 0..o.gpu_runs {
                for variant in &VARIANTS {
                    jobs.push(Job {
                        kind: "gpu-time",
                        backend,
                        scene,
                        variant,
                        run,
                        capture: None,
                    });
                }
            }
            if o.presorted {
                for variant in &VARIANTS {
                    jobs.push(Job {
                        kind: "presorted",
                        backend,
                        scene,
                        variant,
                        run: 0,
                        capture: Some(
                            dir.join("captures")
                                .join(format!("presorted-{backend}-{scene}-{}.png", variant.name)),
                        ),
                    });
                }
            }
            for job in &jobs {
                let entry = run_one(o, dir, &meadowbrook, job);
                done += 1;
                let status = if entry.ok() {
                    let p50 = entry
                        .report
                        .as_ref()
                        .and_then(|r| r["frames"]["cpu_submit_ns"]["p50"].as_u64());
                    format!(
                        "ok (CPU submit p50 {} ms)",
                        p50.map_or("-".to_owned(), |n| format!("{:.3}", ms(n)))
                    )
                } else if entry.refused() {
                    format!("refused: {}", entry.last_line())
                } else if entry.timed_out {
                    "HARNESS FAILURE: timed out".to_owned()
                } else {
                    format!(
                        "HARNESS FAILURE (exit {:?}): {}",
                        entry.exit,
                        entry.last_line()
                    )
                };
                let eta = eta(started.elapsed(), done, total);
                log.line(&format!(
                    "[{done}/{total}, {eta}] {backend} {scene} {} {} {}: {status}",
                    job.variant.name, job.kind, job.run
                ));
                let changed = entry
                    .report
                    .as_ref()
                    .is_some_and(|r| !adapters::same_adapter(r, &expected));
                let failed = !entry.ok() && !entry.refused();
                outcome.entries.push(entry);
                let _ = write_json(&dir.join("raw.json"), &outcome.entries);
                if changed {
                    let got = outcome
                        .entries
                        .last()
                        .and_then(|e| e.report.as_ref())
                        .map(|r| r["environment"].to_string())
                        .unwrap_or_default();
                    let why = format!(
                        "STOPPED: this run used another adapter than the proven one.\n  proven: {}\n  used:   {got}",
                        expected.line()
                    );
                    log.line(&why);
                    outcome.status = EXIT_ADAPTER_CHANGED;
                    outcome.stopped = Some(why);
                    return outcome;
                }
                if failed {
                    outcome.status = EXIT_HARNESS_FAILED;
                }
            }
        }
    }
    let _ = std::fs::write(dir.join("nvidia-smi-after.txt"), machine::nvidia_smi());
    outcome
}

fn eta(elapsed: Duration, done: u64, total: u64) -> String {
    if done == 0 {
        return "estimating".to_owned();
    }
    let left = elapsed.as_secs().saturating_mul(total.saturating_sub(done)) / done;
    format!("about {} min left", left.div_ceil(60))
}

/// Nanoseconds as milliseconds, for display only.
#[must_use]
pub fn ms(ns: u64) -> f64 {
    // Display only; frame times are far below 2^53 ns.
    #[allow(clippy::cast_precision_loss)]
    let v = ns as f64 / 1e6;
    v
}

/// Bytes as GiB, for display only.
#[must_use]
pub fn gib(bytes: u64) -> f64 {
    #[allow(clippy::cast_precision_loss)]
    let v = bytes as f64 / 1_073_741_824.0;
    v
}

/// The adapter the summary names for `backend`, if proven.
#[must_use]
pub fn selected<'a>(proofs: &'a [BackendProof], backend: &str) -> Option<&'a AdapterRecord> {
    proofs
        .iter()
        .find(|p| p.backend == backend)
        .and_then(|p| p.selected.as_ref())
}

#[cfg(test)]
mod tests {
    use std::path::Path;

    use super::SuiteOptions;

    fn parse(args: &[&str]) -> Result<SuiteOptions, String> {
        SuiteOptions::parse(args.iter().map(|s| (*s).to_owned()), Path::new("pkg"))
    }

    #[test]
    fn suite_options_default_sensibly_and_refuse_plainly() {
        let o = parse(&[]).unwrap();
        assert_eq!((o.runs, o.gpu_runs, o.frames, o.warmup), (5, 3, 300, 60));
        assert_eq!(o.out, Path::new("pkg").join("results"));
        assert_eq!(o.scenes.len(), 10);
        let quick = parse(&["--quick", "--expect-adapter", " 5080 "]).unwrap();
        assert_eq!((quick.runs, quick.frames), (1, 30));
        assert_eq!(quick.expect_adapter.as_deref(), Some("5080"));
        assert_eq!(
            parse(&["--expect-adapter", ""]).unwrap().expect_adapter,
            None
        );
        assert!(
            parse(&["--backends", "d3d11"])
                .unwrap_err()
                .contains("unknown backend")
        );
        assert!(
            parse(&["--scenes", "nope"])
                .unwrap_err()
                .contains("unknown scene")
        );
        assert!(parse(&["--runs", "0"]).is_err());
        assert!(
            parse(&["--pipelined-frames", "4096"])
                .unwrap_err()
                .contains("--pipelined-frames must be 1 to 2048")
        );
        assert!(parse(&["--pipelined-frames", "4096", "--gpu-runs", "0"]).is_ok());
        assert!(parse(&["--frobnicate"]).unwrap_err().contains("usage"));
    }
}
