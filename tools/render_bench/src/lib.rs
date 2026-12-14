//! Head-to-head measuring harness for Patina's two 2D renderers (hub #2970).
//!
//! The current renderer (`engine_render`, used by games, examples and the exported player) and
//! the lean one (`engine_gpu_2d`, standalone, not wired in) each draw the same generated
//! [`scene`] offscreen, in their own process (`render-bench-current`, `render-bench-lean`). Each
//! run reports its environment, startup, per-frame CPU submit time and wall time to an idle
//! device, heap allocations per frame (Rust's allocator only), draw calls, memory and a capture
//! of the last frame; [`compare`] diffs two captures.
//!
//! What it does not do: it changes neither renderer, it never ships in a game or the Wasm
//! build, and on a software rasterizer (Mesa lavapipe or llvmpipe, SwiftShader) its GPU-side
//! times are CPU times of that rasterizer, never real-hardware frame times.
#![cfg(not(target_family = "wasm"))]

pub mod alloc;
pub mod compare;
pub mod report;
pub mod scene;
pub mod scene_file;

#[cfg(feature = "current")]
pub mod current;
#[cfg(feature = "lean")]
pub mod lean;
#[cfg(feature = "meadowbrook")]
pub mod meadowbrook;

use std::time::Instant;

use report::{Environment, FrameReport, MemoryReport, Report, StartupReport, Stats};
use scene::Scene;

/// One renderer, driven frame by frame on one scene.
pub trait Bench: Sized {
    /// `"current"` or `"lean"`.
    const RENDERER: &'static str;

    /// Creates the device (timed on its own in [`StartupReport::device_ns`]).
    fn device() -> Result<Self::Device, String>;
    /// The device type, handed to [`Bench::new`].
    type Device;
    /// Creates the renderer on `device` and uploads the scene's images.
    fn new(device: Self::Device, scene: &Scene, options: &Options) -> Result<Self, String>;
    /// Records and submits one frame; returns the draw calls it recorded. Does not wait for
    /// the device.
    fn frame(&mut self) -> Result<u32, String>;
    /// Blocks until the device has finished all submitted work.
    fn wait_idle(&self) -> Result<(), String>;
    /// The last frame's output as RGBA8, `width * height * 4` bytes.
    fn capture(&mut self) -> Result<Vec<u8>, String>;
    /// Backend, adapter and driver.
    fn environment(&self) -> Environment;
    /// GPU memory the backend's allocator reports (Vulkan), and the renderer's own estimate.
    fn gpu_memory(&self) -> (Option<(u64, u64)>, Option<u64>);
    /// Sprites the last frame drew (after culling), for the report.
    fn drawn(&self) -> u64;
    /// Changes the output (and view) to `width x height`, keeping the camera's centre, as a
    /// window resize does. Scenes with lights or UI are refused: their passes keep the size
    /// they were built for in this harness.
    fn resize(&mut self, width: u32, height: u32) -> Result<(), String>;
}

/// Command-line options shared by both binaries.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Options {
    /// Scene name (a generated scene), or empty when [`Options::scene_file`] is given.
    pub scene: String,
    /// A scene directory [`scene_file::save`] wrote (the real Meadowbrook extract), instead of
    /// a generated scene.
    pub scene_file: Option<String>,
    /// Frames rendered before measuring.
    pub warmup: u32,
    /// Frames measured.
    pub frames: u32,
    /// Where to write the JSON report (stdout when `None`).
    pub out: Option<String>,
    /// Where to write a PNG of the last frame.
    pub capture: Option<String>,
    /// Lean only: `native` (the adapter's table mode) or `bounded` (one draw per texture run,
    /// as the current renderer batches).
    pub table_mode: String,
    /// Hand the sprites over already in the current renderer's draw order (layer, foot,
    /// image, id) instead of as generated. Each renderer still sorts them; this isolates its
    /// tie-break from other pixel differences.
    pub presorted: bool,
}

impl Options {
    /// Parses `--scene NAME | --scene-file DIR [--warmup N] [--frames N] [--out PATH] [--capture PATH]
    /// [--table-mode native|bounded] [--presorted]`.
    pub fn parse(args: impl IntoIterator<Item = String>) -> Result<Self, String> {
        let mut options = Self {
            scene: String::new(),
            scene_file: None,
            warmup: 60,
            frames: 300,
            out: None,
            capture: None,
            table_mode: "native".to_owned(),
            presorted: false,
        };
        let mut args = args.into_iter();
        while let Some(flag) = args.next() {
            let mut value = || args.next().ok_or_else(|| format!("{flag} needs a value"));
            match flag.as_str() {
                "--scene" => options.scene = value()?,
                "--scene-file" => options.scene_file = Some(value()?),
                "--warmup" => options.warmup = number(&value()?)?,
                "--frames" => options.frames = number(&value()?)?,
                "--out" => options.out = Some(value()?),
                "--capture" => options.capture = Some(value()?),
                "--table-mode" => options.table_mode = value()?,
                "--presorted" => options.presorted = true,
                _ => return Err(format!("unknown argument {flag}")),
            }
        }
        if options.scene_file.is_some() {
            if !options.scene.is_empty() {
                return Err("give --scene or --scene-file, not both".to_owned());
            }
        } else if scene::build(&options.scene).is_none() {
            let known: Vec<&str> = scene::SCENES.iter().map(|(n, _)| *n).collect();
            return Err(format!(
                "--scene must be one of {}; got {:?}",
                known.join(", "),
                options.scene
            ));
        }
        if !matches!(options.table_mode.as_str(), "native" | "bounded") {
            return Err(format!(
                "--table-mode must be native or bounded; got {:?}",
                options.table_mode
            ));
        }
        if options.frames == 0 {
            return Err("--frames must be at least 1".to_owned());
        }
        Ok(options)
    }

    /// The scene these options name: generated, or read from [`Options::scene_file`].
    pub fn load_scene(&self) -> Result<Scene, String> {
        match &self.scene_file {
            Some(dir) => scene_file::load(dir),
            None => {
                scene::build(&self.scene).ok_or_else(|| format!("unknown scene {:?}", self.scene))
            }
        }
    }
}

fn number(text: &str) -> Result<u32, String> {
    text.parse()
        .map_err(|_| format!("expected a whole number; got {text:?}"))
}

/// Nanoseconds since `start`, saturated to `u64`.
fn since(start: Instant) -> u64 {
    u64::try_from(start.elapsed().as_nanos()).unwrap_or(u64::MAX)
}

/// Runs `B` on the options' scene and returns its report. `main_start` is taken at the top of
/// `main`, so startup counts from there.
pub fn run<B: Bench>(options: &Options, main_start: Instant) -> Result<Report, String> {
    let mut scene = options.load_scene()?;
    if options.presorted {
        scene.presort();
    }
    let device_start = Instant::now();
    let device = B::device()?;
    let device_ns = since(device_start);
    let renderer_start = Instant::now();
    let mut bench = B::new(device, &scene, options)?;
    let renderer_ns = since(renderer_start);
    let first_start = Instant::now();
    bench.frame()?;
    bench.wait_idle()?;
    let first_frame_ns = since(first_start);
    let to_first_frame_ns = since(main_start);

    for _ in 1..options.warmup {
        bench.frame()?;
        bench.wait_idle()?;
    }

    let capacity = usize::try_from(options.frames).unwrap_or(0);
    let (mut cpu, mut wall, mut allocs, mut bytes) = (
        Vec::with_capacity(capacity),
        Vec::with_capacity(capacity),
        Vec::with_capacity(capacity),
        Vec::with_capacity(capacity),
    );
    let mut draw_calls = 0;
    for _ in 0..options.frames {
        let before = alloc::snapshot();
        let start = Instant::now();
        draw_calls = bench.frame()?;
        let submitted = since(start);
        let after = alloc::snapshot();
        bench.wait_idle()?;
        wall.push(since(start));
        cpu.push(submitted);
        allocs.push(after.0.saturating_sub(before.0));
        bytes.push(after.1.saturating_sub(before.1));
    }
    let drawn = bench.drawn();

    let pixels = bench.capture()?;
    if let Some(path) = &options.capture {
        compare::write_png(path, scene.width, scene.height, &pixels)?;
    }
    let (gpu_allocator, renderer_estimate) = bench.gpu_memory();
    let (rss, peak_rss) = report::rss_bytes();
    Ok(Report {
        harness_version: report::HARNESS_VERSION,
        renderer: B::RENDERER.to_owned(),
        table_mode: options.table_mode.clone(),
        presorted: options.presorted,
        scene: scene.summary(),
        environment: bench.environment(),
        startup: StartupReport {
            device_ns,
            renderer_and_upload_ns: renderer_ns,
            first_frame_ns,
            main_to_first_frame_ns: to_first_frame_ns,
        },
        frames: FrameReport {
            warmup: options.warmup,
            measured: options.frames,
            cpu_submit_ns: Stats::of(&cpu),
            wall_to_idle_ns: Stats::of(&wall),
            heap_allocations: Stats::of(&allocs),
            heap_bytes: Stats::of(&bytes),
            draw_calls,
            sprites_drawn: drawn,
        },
        memory: MemoryReport {
            rss_bytes: rss,
            peak_rss_bytes: peak_rss,
            gpu_allocated_bytes: gpu_allocator.map(|(a, _)| a),
            gpu_reserved_bytes: gpu_allocator.map(|(_, r)| r),
            renderer_estimate_bytes: renderer_estimate,
        },
        capture_fnv1a64: compare::fnv1a64(&pixels),
    })
}

/// Shared `main` of both binaries: parses the arguments, runs, writes the report.
pub fn main_for<B: Bench>() -> std::process::ExitCode {
    let main_start = Instant::now();
    let options = match Options::parse(std::env::args().skip(1)) {
        Ok(options) => options,
        Err(e) => {
            eprintln!("render-bench: {e}");
            return std::process::ExitCode::from(2);
        }
    };
    let report = match run::<B>(&options, main_start) {
        Ok(report) => report,
        Err(e) => {
            eprintln!("render-bench ({}): {e}", B::RENDERER);
            return std::process::ExitCode::FAILURE;
        }
    };
    let json = match serde_json::to_string_pretty(&report) {
        Ok(json) => json,
        Err(e) => {
            eprintln!("render-bench: cannot write the report: {e}");
            return std::process::ExitCode::FAILURE;
        }
    };
    match &options.out {
        Some(path) => {
            if let Err(e) = std::fs::write(path, json) {
                eprintln!("render-bench: cannot write {path}: {e}");
                return std::process::ExitCode::FAILURE;
            }
        }
        None => println!("{json}"),
    }
    std::process::ExitCode::SUCCESS
}
