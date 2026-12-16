#![forbid(unsafe_code)]
//! Workspace build & web server tool:
//! - `cargo xtask web-build [--example <name>] [--release] [--profile-frames]`
//! - `cargo xtask size-report [--release] [--max-brotli-bytes <bytes>]`
//! - `cargo xtask web-serve [--example <name>] [--release] [--port 8080]`

mod atlas;
mod loc_check;
mod web_bundle;

use std::env;
use std::fmt::Write as _;
use std::fs;
use std::io::{Read, Write};
use std::net::TcpListener;
use std::path::{Path, PathBuf};
use std::process::{Command, ExitCode};

const ENGINE_PACKAGE_NAME: &str = "engine";
const DEFAULT_EXAMPLE: &str = "clear";
const DEFAULT_PORT: u16 = 8080;
const DEFAULT_MAX_BROTLI_BYTES: usize = 5 * 1024 * 1024;

#[derive(Debug, Clone, PartialEq, Eq)]
struct ExampleTarget {
    name: String,
    required_features: Vec<String>,
}

#[derive(Debug, Clone, PartialEq, Eq)]
enum CliCommand {
    LocCheck {
        directory: PathBuf,
        reference: String,
        content: PathBuf,
    },
    AtlasPack {
        output: PathBuf,
        input: PathBuf,
    },
    Help,
    WebBuild {
        profile_frames: bool,
        example: String,
        release: bool,
    },
    SizeReport {
        release: bool,
        max_brotli_bytes: usize,
    },
    WebServe {
        example: String,
        release: bool,
        port: u16,
    },
}

fn main() -> ExitCode {
    let args: Vec<String> = env::args().skip(1).collect();
    let cmd = match parse_cli_args(&args) {
        Ok(cmd) => cmd,
        Err(err) => {
            eprintln!("error: {err}\n\n{}", usage_text());
            return ExitCode::FAILURE;
        }
    };

    match cmd {
        CliCommand::AtlasPack { output, input } => match atlas::run(&output, &input) {
            Ok(()) => ExitCode::SUCCESS,
            Err(e) => {
                eprintln!("error: {e}");
                ExitCode::FAILURE
            }
        },
        CliCommand::LocCheck {
            directory,
            reference,
            content,
        } => match loc_check::run(&directory, &reference, &content) {
            Ok(()) => ExitCode::SUCCESS,
            Err(e) => {
                eprintln!("{e}");
                ExitCode::FAILURE
            }
        },
        CliCommand::Help => {
            println!("{}", usage_text());
            ExitCode::SUCCESS
        }
        CliCommand::WebBuild {
            example,
            release,
            profile_frames,
        } => match build_web_example(&example, release, profile_frames) {
            Ok(stats) => {
                println!(
                    "Built `{}` -> {} (raw: {:.1} KB, brotli: {:.1} KB / {:.3} MB)",
                    stats.example,
                    stats.out_dir.display(),
                    stats.raw_bytes as f64 / 1024.0,
                    stats.brotli_bytes as f64 / 1024.0,
                    stats.brotli_bytes as f64 / (1024.0 * 1024.0),
                );
                ExitCode::SUCCESS
            }
            Err(err) => {
                eprintln!("error: {err}");
                ExitCode::FAILURE
            }
        },
        CliCommand::SizeReport {
            release,
            max_brotli_bytes,
        } => {
            let rows = workspace_root().and_then(|root| {
                let metadata = cargo_metadata(&root)?;
                let examples =
                    parse_package_examples_from_metadata_json(&metadata, ENGINE_PACKAGE_NAME)?;
                let target_dir = target_from_metadata(&metadata)?;
                examples
                    .iter()
                    .map(|ex| build_web_example_target(&root, &target_dir, ex, release))
                    .collect()
            });
            emit_size_report(
                rows,
                max_brotli_bytes,
                &mut std::io::stdout().lock(),
                &mut std::io::stderr().lock(),
            )
            .unwrap_or(ExitCode::FAILURE)
        }
        CliCommand::WebServe {
            example,
            release,
            port,
        } => {
            let stats = match build_web_example(&example, release, false) {
                Ok(stats) => stats,
                Err(err) => {
                    eprintln!("error: {err}");
                    return ExitCode::FAILURE;
                }
            };
            if let Err(err) = serve_directory(&stats.out_dir, port) {
                eprintln!("error: {err}");
                return ExitCode::FAILURE;
            }
            ExitCode::SUCCESS
        }
    }
}

fn usage_text() -> &'static str {
    "Usage:\n  cargo xtask loc-check <catalog-directory> <reference-locale> <content>\n  cargo xtask atlas-pack <output.json> <input-directory>\n  cargo xtask web-build [--example <name>] [--release] [--profile-frames]\n  cargo xtask size-report [--release] [--max-brotli-bytes <bytes>]\n  cargo xtask web-serve [--example <name>] [--release] [--port 8080]"
}

fn parse_cli_args(args: &[String]) -> Result<CliCommand, String> {
    let Some(sub) = args.first().map(String::as_str) else {
        return Ok(CliCommand::Help);
    };

    match sub {
        "help" | "--help" | "-h" => {
            if args.len() > 1 {
                return Err(format!("Unexpected argument `{}` after `{sub}`", args[1]));
            }
            Ok(CliCommand::Help)
        }
        "loc-check" => match &args[1..] {
            [dir, reference, content] => Ok(CliCommand::LocCheck {
                directory: dir.into(),
                reference: reference.clone(),
                content: content.into(),
            }),
            _ => Err("Expected loc-check <catalog-directory> <reference-locale> <content>".into()),
        },
        "atlas-pack" => match &args[1..] {
            [help] if matches!(help.as_str(), "-h" | "--help") => Ok(CliCommand::Help),
            [output, input] => Ok(CliCommand::AtlasPack {
                output: PathBuf::from(output),
                input: PathBuf::from(input),
            }),
            _ => Err("Expected atlas-pack <output.json> <input-directory>".to_owned()),
        },
        "web-build" => {
            let mut release = false;
            let mut profile_frames = false;
            let mut example = DEFAULT_EXAMPLE.to_owned();
            let mut i = 1;
            while i < args.len() {
                let arg = args[i].as_str();
                if matches!(arg, "--help" | "-h") {
                    return Ok(CliCommand::Help);
                } else if arg == "--profile-frames" {
                    profile_frames = true;
                    i += 1;
                } else if arg == "--release" {
                    release = true;
                    i += 1;
                } else if arg == "--example" {
                    let val = args
                        .get(i + 1)
                        .filter(|v| !v.is_empty() && !v.starts_with('-'))
                        .ok_or_else(|| "Missing example name after `--example`".to_owned())?;
                    example.clone_from(val);
                    i += 2;
                } else if let Some(val) = arg.strip_prefix("--example=") {
                    if val.is_empty() || val.starts_with('-') {
                        return Err("Missing example name after `--example=`".to_owned());
                    }
                    example = val.to_owned();
                    i += 1;
                } else {
                    return Err(format!("Unknown argument `{arg}` for `web-build`"));
                }
            }
            Ok(CliCommand::WebBuild {
                example,
                release,
                profile_frames,
            })
        }
        "size-report" => {
            let mut release = false;
            let mut max_brotli_bytes = DEFAULT_MAX_BROTLI_BYTES;
            let mut i = 1;
            while i < args.len() {
                let arg = args[i].as_str();
                if matches!(arg, "--help" | "-h") {
                    return Ok(CliCommand::Help);
                } else if arg == "--release" {
                    release = true;
                    i += 1;
                } else if arg == "--max-brotli-bytes" {
                    let raw = args.get(i + 1).ok_or_else(|| {
                        "Missing byte budget value after `--max-brotli-bytes`".to_owned()
                    })?;
                    max_brotli_bytes = parse_max_brotli_bytes(raw)?;
                    i += 2;
                } else if let Some(raw) = arg.strip_prefix("--max-brotli-bytes=") {
                    if raw.is_empty() {
                        return Err(
                            "Missing byte budget value after `--max-brotli-bytes=`".to_owned()
                        );
                    }
                    max_brotli_bytes = parse_max_brotli_bytes(raw)?;
                    i += 1;
                } else {
                    return Err(format!("Unknown argument `{arg}` for `size-report`"));
                }
            }
            Ok(CliCommand::SizeReport {
                release,
                max_brotli_bytes,
            })
        }
        "web-serve" => {
            let mut release = false;
            let mut example = DEFAULT_EXAMPLE.to_owned();
            let mut port = DEFAULT_PORT;
            let mut i = 1;
            while i < args.len() {
                let arg = args[i].as_str();
                if matches!(arg, "--help" | "-h") {
                    return Ok(CliCommand::Help);
                } else if arg == "--release" {
                    release = true;
                    i += 1;
                } else if arg == "--example" {
                    let val = args
                        .get(i + 1)
                        .filter(|v| !v.is_empty() && !v.starts_with('-'))
                        .ok_or_else(|| "Missing example name after `--example`".to_owned())?;
                    example.clone_from(val);
                    i += 2;
                } else if let Some(val) = arg.strip_prefix("--example=") {
                    if val.is_empty() || val.starts_with('-') {
                        return Err("Missing example name after `--example=`".to_owned());
                    }
                    example = val.to_owned();
                    i += 1;
                } else if arg == "--port" {
                    let raw = args
                        .get(i + 1)
                        .ok_or_else(|| "Missing port number after `--port`".to_owned())?;
                    port = raw
                        .parse::<u16>()
                        .map_err(|_| format!("Invalid `--port` value `{raw}`: expected u16"))?;
                    i += 2;
                } else if let Some(raw) = arg.strip_prefix("--port=") {
                    if raw.is_empty() {
                        return Err("Missing port number after `--port=`".to_owned());
                    }
                    port = raw
                        .parse::<u16>()
                        .map_err(|_| format!("Invalid `--port` value `{raw}`: expected u16"))?;
                    i += 1;
                } else {
                    return Err(format!("Unknown argument `{arg}` for `web-serve`"));
                }
            }
            Ok(CliCommand::WebServe {
                example,
                release,
                port,
            })
        }
        other => Err(format!("Unknown subcommand `{other}`")),
    }
}

fn parse_max_brotli_bytes(raw: &str) -> Result<usize, String> {
    raw.parse::<usize>().map_err(|_| {
        format!("Invalid `--max-brotli-bytes` value `{raw}`: expected non-negative integer bytes")
    })
}

/// Finish stdout before emitting a failure, including when the two streams are redirected together.
fn emit_size_report(
    rows: Result<Vec<BuildStats>, String>,
    budget: usize,
    out: &mut impl Write,
    err: &mut impl Write,
) -> std::io::Result<ExitCode> {
    let result = rows
        .map_err(|e| (String::new(), e))
        .and_then(|rows| evaluate_size_report(&rows, budget));
    let (table, error) = match result {
        Ok(table) => (table, None),
        Err((table, msg)) => (table, Some(msg)),
    };
    out.write_all(table.as_bytes())?;
    out.flush()?;
    if let Some(error) = error {
        writeln!(err, "error: {error}")?;
        Ok(ExitCode::FAILURE)
    } else {
        Ok(ExitCode::SUCCESS)
    }
}

fn evaluate_size_report(
    rows: &[BuildStats],
    max_brotli_bytes: usize,
) -> Result<String, (String, String)> {
    if rows.is_empty() {
        return Err((
            String::new(),
            "size-report discovered 0 examples".to_owned(),
        ));
    }

    let budget_header = if max_brotli_bytes == DEFAULT_MAX_BROTLI_BYTES {
        "Under 5 MB Target".to_owned()
    } else {
        format!("Under {max_brotli_bytes} B Target")
    };

    let mut table = String::new();
    let _ = writeln!(
        table,
        "| Example | Raw .wasm | Brotli .wasm | {budget_header} |"
    );
    let _ = writeln!(table, "|---|---:|---:|---|");

    let mut over_budget = Vec::new();
    for stats in rows {
        let ok = stats.brotli_bytes < max_brotli_bytes;
        if !ok {
            over_budget.push(stats);
        }
        let _ = writeln!(
            table,
            "| `{}` | {:.1} KB | {:.1} KB ({:.3} MB) | {} |",
            stats.example,
            stats.raw_bytes as f64 / 1024.0,
            stats.brotli_bytes as f64 / 1024.0,
            stats.brotli_bytes as f64 / (1024.0 * 1024.0),
            if ok { "PASS" } else { "OVER" }
        );
    }

    if over_budget.is_empty() {
        Ok(table)
    } else {
        let details = over_budget
            .iter()
            .map(|s| {
                format!(
                    "`{}` ({} B / {:.1} KB / {:.3} MB >= budget {} B / {:.3} MB)",
                    s.example,
                    s.brotli_bytes,
                    s.brotli_bytes as f64 / 1024.0,
                    s.brotli_bytes as f64 / (1024.0 * 1024.0),
                    max_brotli_bytes,
                    max_brotli_bytes as f64 / (1024.0 * 1024.0),
                )
            })
            .collect::<Vec<_>>()
            .join(", ");
        let summary = format!(
            "Brotli .wasm size budget exceeded ({}/{} example(s) over {} B limit): {}",
            over_budget.len(),
            rows.len(),
            max_brotli_bytes,
            details
        );
        Err((table, summary))
    }
}

struct BuildStats {
    example: String,
    out_dir: PathBuf,
    raw_bytes: usize,
    brotli_bytes: usize,
}

fn bundled_sdk(exe: &Path) -> Result<Option<PathBuf>, String> {
    let Some(dir) = exe.parent() else {
        return Ok(None);
    };
    // A damaged installation must not silently build a different checkout in the cwd.
    let installed = dir
        .file_name()
        .is_some_and(|name| name.eq_ignore_ascii_case("tools"))
        && exe
            .file_stem()
            .is_some_and(|name| name.eq_ignore_ascii_case("patina-build"));
    let root = if installed {
        dir.parent().unwrap_or(dir)
    } else {
        dir
    };
    let sdk = root.join("sdk");
    if sdk.join("crates/engine/Cargo.toml").is_file() {
        Ok(Some(sdk))
    } else if installed {
        Err(format!(
            "Missing SDK at {}. Extract the entire Patina archive.",
            sdk.display()
        ))
    } else {
        Ok(None)
    }
}

fn workspace_root() -> Result<PathBuf, String> {
    if let Some(sdk) = bundled_sdk(&env::current_exe().map_err(|e| e.to_string())?)? {
        return Ok(sdk);
    }
    let cwd = env::current_dir().map_err(|e| e.to_string())?;
    cwd.ancestors()
        .find(|p| {
            p.join("crates/engine/Cargo.toml").is_file()
                && p.join("tools/xtask/Cargo.toml").is_file()
        })
        .map(Path::to_owned)
        .ok_or_else(|| {
            "Run inside the Patina workspace or use the extracted tools/patina-build".to_owned()
        })
}

fn cargo_command() -> Command {
    let bin = env::var_os("CARGO").unwrap_or_else(|| "cargo".into());
    Command::new(bin)
}

fn target_from_metadata(metadata: &str) -> Result<PathBuf, String> {
    let value: serde_json::Value = serde_json::from_str(metadata).map_err(|e| e.to_string())?;
    value
        .get("target_directory")
        .and_then(|v| v.as_str())
        .map(PathBuf::from)
        .ok_or_else(|| "cargo metadata did not report a target directory".into())
}

fn build_web_example(
    example: &str,
    release: bool,
    profile_frames: bool,
) -> Result<BuildStats, String> {
    let root = workspace_root()?;
    let metadata = cargo_metadata(&root)?;
    let examples = parse_package_examples_from_metadata_json(&metadata, ENGINE_PACKAGE_NAME)?;
    let mut required_features = resolve_example_features(&examples, example)?;
    if profile_frames {
        required_features.push("profiling".into());
    }
    let target = ExampleTarget {
        name: example.to_owned(),
        required_features,
    };
    build_web_example_target(&root, &target_from_metadata(&metadata)?, &target, release)
}

fn build_web_example_target(
    root: &Path,
    target_dir: &Path,
    target: &ExampleTarget,
    release: bool,
) -> Result<BuildStats, String> {
    let example = target.name.as_str();
    let profile_arg = if release { "wasm-release" } else { "dev" };
    let profile_dir = if release { "wasm-release" } else { "debug" };

    let mut cmd = cargo_command();
    cmd.current_dir(root).args([
        "build",
        "--package",
        ENGINE_PACKAGE_NAME,
        "--example",
        example,
        "--target",
        "wasm32-unknown-unknown",
        "--profile",
        profile_arg,
    ]);
    if !target.required_features.is_empty() {
        cmd.args(["--features", &target.required_features.join(",")]);
    }

    let status = cmd
        .status()
        .map_err(|e| format!("Failed to invoke cargo: {e}"))?;

    if !status.success() {
        return Err(format!("cargo build failed for example `{example}`"));
    }

    let wasm_in = target_dir
        .join("wasm32-unknown-unknown")
        .join(profile_dir)
        .join("examples")
        .join(format!("{example}.wasm"));

    let out_dir = target_dir.join("web-dist").join(example);
    fs::create_dir_all(&out_dir).map_err(|e| e.to_string())?;

    let mut bindgen = wasm_bindgen_cli_support::Bindgen::new();
    bindgen
        .input_path(&wasm_in)
        .web(true)
        .map_err(|e| e.to_string())?
        .omit_default_module_path(false)
        .generate(&out_dir)
        .map_err(|e| format!("wasm-bindgen failed: {e}"))?;

    let wasm_out = out_dir.join(format!("{example}_bg.wasm"));

    // Run `wasm-opt -Oz` automatically when available in release mode.
    if release
        && Command::new("wasm-opt")
            .arg("--version")
            .output()
            .is_ok_and(|o| o.status.success())
    {
        let opt_tmp = out_dir.join(format!("{example}_opt.wasm"));
        let opt_ok = Command::new("wasm-opt")
            .args([
                "-Oz",
                "--enable-bulk-memory",
                "--enable-nontrapping-float-to-int",
                "--enable-sign-ext",
                "--enable-mutable-globals",
            ])
            .arg(&wasm_out)
            .arg("-o")
            .arg(&opt_tmp)
            .status()
            .is_ok_and(|s| s.success());
        if opt_ok {
            let _ = fs::rename(&opt_tmp, &wasm_out);
        }
    }

    web_bundle::write(&out_dir, example).map_err(|e| e.to_string())?;
    if example == "courier_states" {
        let dest = out_dir.join("assets");
        fs::create_dir_all(&dest).map_err(|e| e.to_string())?;
        for name in ["courier.png", "courier.sprite.json"] {
            fs::copy(root.join("testdata/animator").join(name), dest.join(name))
                .map_err(|e| e.to_string())?;
        }
    }
    if example == "dye_house" {
        let dest = out_dir.join("assets");
        fs::create_dir_all(&dest).map_err(|e| e.to_string())?;
        for name in ["ink.material.json", "ink.wgsl"] {
            fs::copy(root.join("testdata/materials").join(name), dest.join(name))
                .map_err(|e| e.to_string())?;
        }
    }
    if example == "aseprite_desk" {
        let dest = out_dir.join("assets");
        fs::create_dir_all(&dest).map_err(|e| e.to_string())?;
        for file in [
            "layers_and_tags.aseprite",
            "indexed.aseprite",
            "tilemap.aseprite",
            "tilemap_external.aseprite",
            "LICENSE",
        ] {
            fs::copy(root.join("testdata/aseprite").join(file), dest.join(file))
                .map_err(|e| e.to_string())?;
        }
    }

    let wasm_bytes = fs::read(&wasm_out).map_err(|e| e.to_string())?;
    let mut brotli_out = Vec::new();
    {
        let mut writer = brotli::CompressorWriter::new(&mut brotli_out, 4096, 11, 22);
        writer.write_all(&wasm_bytes).map_err(|e| e.to_string())?;
    }

    Ok(BuildStats {
        example: example.to_owned(),
        out_dir,
        raw_bytes: wasm_bytes.len(),
        brotli_bytes: brotli_out.len(),
    })
}

fn serve_directory(dir: &Path, port: u16) -> Result<(), String> {
    let addr = format!("127.0.0.1:{port}");
    let listener = TcpListener::bind(&addr)
        .map_err(|e| format!("Failed to bind local dev server port on {addr}: {e}"))?;
    println!("Serving {} at http://{addr}", dir.display());

    for stream in listener.incoming().flatten() {
        let mut stream = stream;
        let mut buf = [0u8; 4096];
        let Ok(n) = stream.read(&mut buf) else {
            continue;
        };
        if n == 0 {
            continue;
        }
        let req = String::from_utf8_lossy(&buf[..n]);
        let raw_path = req
            .lines()
            .next()
            .and_then(|l| l.split_whitespace().nth(1))
            .unwrap_or("/");
        let clean_rel = raw_path
            .split('?')
            .next()
            .unwrap_or("/")
            .trim_start_matches('/');
        let rel = if clean_rel.is_empty() {
            "index.html"
        } else {
            clean_rel
        };

        if rel.contains("..") {
            let _ = stream.write_all(b"HTTP/1.1 403 Forbidden\r\nContent-Length: 0\r\n\r\n");
            continue;
        }

        let file_path = dir.join(rel);
        match fs::read(&file_path) {
            Ok(bytes) => {
                let mime = match file_path.extension().and_then(|e| e.to_str()) {
                    Some("html") => "text/html; charset=utf-8",
                    Some("js" | "mjs") => "application/javascript; charset=utf-8",
                    Some("webmanifest") => "application/manifest+json",
                    Some("wasm") => "application/wasm",
                    Some("json" | "ldtk") => "application/json; charset=utf-8",
                    Some("png") => "image/png",
                    Some("ogg") => "audio/ogg",
                    Some("wav") => "audio/wav",
                    _ => "application/octet-stream",
                };
                let header = format!(
                    "HTTP/1.1 200 OK\r\nContent-Type: {mime}\r\nContent-Length: {}\r\nCache-Control: no-cache\r\nX-Content-Type-Options: nosniff\r\nCross-Origin-Opener-Policy: same-origin\r\nCross-Origin-Embedder-Policy: require-corp\r\n\r\n",
                    bytes.len()
                );
                let _ = stream.write_all(header.as_bytes());
                let _ = stream.write_all(&bytes);
            }
            Err(_) => {
                let _ = stream.write_all(b"HTTP/1.1 404 Not Found\r\nContent-Length: 0\r\n\r\n");
            }
        }
    }
    Ok(())
}

fn cargo_metadata(manifest_root: &Path) -> Result<String, String> {
    let manifest_path = manifest_root.join("Cargo.toml");
    let output = cargo_command()
        .current_dir(manifest_root)
        .args([
            "metadata",
            "--format-version",
            "1",
            "--no-deps",
            "--offline",
            "--manifest-path",
        ])
        .arg(&manifest_path)
        .output()
        .map_err(|e| {
            format!(
                "Failed to invoke `cargo metadata` for {}: {e}",
                manifest_path.display()
            )
        })?;

    if !output.status.success() {
        let stderr = String::from_utf8_lossy(&output.stderr);
        return Err(format!(
            "`cargo metadata` failed for {} ({}): {}",
            manifest_path.display(),
            output.status,
            stderr.trim()
        ));
    }

    String::from_utf8(output.stdout)
        .map_err(|e| format!("cargo metadata emitted invalid UTF-8: {e}"))
}

fn parse_package_examples_from_metadata_json(
    raw_json: &str,
    package_name: &str,
) -> Result<Vec<ExampleTarget>, String> {
    let root: serde_json::Value = serde_json::from_str(raw_json)
        .map_err(|e| format!("Failed to parse `cargo metadata` JSON: {e}"))?;

    let packages = root
        .get("packages")
        .and_then(serde_json::Value::as_array)
        .ok_or_else(|| "`cargo metadata` JSON missing `packages` array".to_owned())?;

    let matching: Vec<&serde_json::Value> = packages
        .iter()
        .filter(|pkg| pkg.get("name").and_then(serde_json::Value::as_str) == Some(package_name))
        .collect();

    let package = match matching.as_slice() {
        [] => {
            return Err(format!(
                "Package `{package_name}` not found in `cargo metadata`"
            ));
        }
        [single] => *single,
        _ => {
            return Err(format!(
                "Multiple packages named `{package_name}` found in `cargo metadata`"
            ));
        }
    };

    let targets = package
        .get("targets")
        .and_then(serde_json::Value::as_array)
        .ok_or_else(|| {
            format!("Package `{package_name}` missing `targets` array in `cargo metadata`")
        })?;

    let mut examples = Vec::new();
    for target in targets {
        let kinds = target
            .get("kind")
            .and_then(serde_json::Value::as_array)
            .ok_or_else(|| format!("Target in package `{package_name}` missing `kind` array"))?;

        let mut is_example = false;
        for kind_val in kinds {
            let kind_str = kind_val.as_str().ok_or_else(|| {
                format!("Target in package `{package_name}` has non-string entry in `kind`")
            })?;
            if kind_str == "example" {
                is_example = true;
            }
        }
        if !is_example {
            continue;
        }

        let name = target
            .get("name")
            .and_then(serde_json::Value::as_str)
            .filter(|s| !s.is_empty())
            .ok_or_else(|| {
                format!("Example target in package `{package_name}` missing non-empty `name`")
            })?
            .to_owned();

        let required_features = match target.get("required-features") {
            None => Vec::new(),
            Some(serde_json::Value::Array(items)) => {
                let mut features = Vec::with_capacity(items.len());
                for item in items {
                    let feat = item.as_str().ok_or_else(|| {
                        format!(
                            "Example `{name}` in package `{package_name}` has non-string entry in `required-features`"
                        )
                    })?;
                    features.push(feat.to_owned());
                }
                features
            }
            Some(_) => {
                return Err(format!(
                    "Example `{name}` in package `{package_name}` has non-array `required-features`"
                ));
            }
        };

        examples.push(ExampleTarget {
            name,
            required_features,
        });
    }

    examples.sort_by(|a, b| a.name.cmp(&b.name));
    for pair in examples.windows(2) {
        if pair[0].name == pair[1].name {
            return Err(format!(
                "Duplicate example target `{}` in package `{package_name}`",
                pair[0].name
            ));
        }
    }

    Ok(examples)
}

fn resolve_example_features(
    examples: &[ExampleTarget],
    example: &str,
) -> Result<Vec<String>, String> {
    if let Some(found) = examples.iter().find(|target| target.name == example) {
        return Ok(found.required_features.clone());
    }
    let available = if examples.is_empty() {
        "<none>".to_owned()
    } else {
        examples
            .iter()
            .map(|target| target.name.as_str())
            .collect::<Vec<_>>()
            .join(", ")
    };
    Err(format!(
        "Unknown example `{example}` (available examples: {available})"
    ))
}

#[cfg(test)]
mod tests {
    use super::{
        BuildStats, CliCommand, DEFAULT_MAX_BROTLI_BYTES, ENGINE_PACKAGE_NAME, ExampleTarget,
        cargo_metadata, evaluate_size_report, parse_cli_args,
        parse_package_examples_from_metadata_json, resolve_example_features, workspace_root,
    };
    use std::env;
    use std::fs;
    use std::path::{Path, PathBuf};
    use std::sync::atomic::{AtomicU64, Ordering};
    use std::time::{SystemTime, UNIX_EPOCH};

    pub(super) struct TempDirGuard {
        path: PathBuf,
    }

    impl TempDirGuard {
        pub(super) fn new(prefix: &str) -> Self {
            static COUNTER: AtomicU64 = AtomicU64::new(0);
            let nanos = SystemTime::now()
                .duration_since(UNIX_EPOCH)
                .map(|d| d.as_nanos())
                .unwrap_or(0);
            let seq = COUNTER.fetch_add(1, Ordering::Relaxed);
            let dir_name = format!("{prefix}_{}_{nanos}_{seq}", std::process::id());
            let path = env::temp_dir().join(dir_name);
            fs::create_dir_all(&path).expect("create temp test directory");
            Self { path }
        }

        pub(super) fn path(&self) -> &Path {
            &self.path
        }
    }

    impl Drop for TempDirGuard {
        fn drop(&mut self) {
            let _ = fs::remove_dir_all(&self.path);
        }
    }

    fn make_stats(example: &str, raw_bytes: usize, brotli_bytes: usize) -> BuildStats {
        BuildStats {
            example: example.to_owned(),
            out_dir: PathBuf::from("/virtual/out"),
            raw_bytes,
            brotli_bytes,
        }
    }

    fn vec_args(items: &[&str]) -> Vec<String> {
        items.iter().map(|s| (*s).to_owned()).collect()
    }

    #[test]
    fn relocated_build_tool_uses_its_own_sdk_or_reports_incomplete_extraction() {
        let temp = TempDirGuard::new("patina download");
        let root = temp.path();
        let exe = root
            .join("tools")
            .join(format!("patina-build{}", env::consts::EXE_SUFFIX));
        assert!(
            super::bundled_sdk(&exe)
                .unwrap_err()
                .contains("Missing SDK")
        );
        let sdk = root.join("sdk");
        fs::create_dir_all(sdk.join("crates/engine")).unwrap();
        fs::write(sdk.join("crates/engine/Cargo.toml"), []).unwrap();
        assert_eq!(super::bundled_sdk(&exe).unwrap(), Some(sdk.clone()));
        assert_eq!(
            super::bundled_sdk(&root.join("TOOLS/PATINA-BUILD.EXE")).unwrap(),
            Some(sdk.clone())
        );
        assert_eq!(
            super::bundled_sdk(&root.join("patina-build")).unwrap(),
            Some(sdk)
        );
        assert_eq!(
            super::bundled_sdk(&root.join("target/debug/xtask")).unwrap(),
            None
        );
    }

    #[test]
    fn live_engine_metadata_discovers_examples_and_required_features() {
        let root = workspace_root().unwrap();
        let examples = parse_package_examples_from_metadata_json(
            &cargo_metadata(&root).unwrap(),
            ENGINE_PACKAGE_NAME,
        )
        .unwrap();
        assert!(
            examples.len() >= 7,
            "expected at least 7 engine examples, got {examples:?}"
        );
        assert!(
            examples.windows(2).all(|w| w[0].name < w[1].name),
            "examples must be sorted and unique: {examples:?}"
        );

        assert_eq!(
            resolve_example_features(&examples, "first_light_3d").unwrap(),
            vec!["mesh3d".to_owned()]
        );
        assert_eq!(
            resolve_example_features(&examples, "clear").unwrap(),
            Vec::<String>::new()
        );
        assert_eq!(
            resolve_example_features(&examples, "sprites").unwrap(),
            Vec::<String>::new()
        );
        let err = resolve_example_features(&examples, "does_not_exist").unwrap_err();
        assert!(err.contains("Unknown example `does_not_exist`"), "{err}");
        assert!(err.contains("first_light_3d"), "{err}");
        assert!(err.contains("sprites"), "{err}");
    }

    #[test]
    fn synthetic_metadata_handles_flat_and_dir_examples_and_ignores_other_targets_and_packages() {
        let raw_json = r#"{
            "packages": [
                {
                    "name": "xtask",
                    "targets": [
                        { "name": "xtask", "kind": ["bin"], "src_path": "/ws/tools/xtask/src/main.rs" },
                        { "name": "other_pkg_example", "kind": ["example"], "required-features": ["ignored"] }
                    ]
                },
                {
                    "name": "engine",
                    "targets": [
                        { "name": "engine", "kind": ["lib", "rlib"], "src_path": "/ws/crates/engine/src/lib.rs" },
                        { "name": "cli_runner", "kind": ["bin"], "src_path": "/ws/crates/engine/src/main.rs" },
                        { "name": "smoke_suite", "kind": ["test"], "src_path": "/ws/crates/engine/tests/smoke.rs" },
                        {
                            "name": "zeta_dir",
                            "kind": ["example"],
                            "src_path": "/ws/crates/engine/examples/zeta_dir/main.rs",
                            "required-features": ["mesh3d", "debug"]
                        },
                        {
                            "name": "alpha_flat",
                            "kind": ["example"],
                            "src_path": "/ws/crates/engine/examples/alpha_flat.rs"
                        },
                        {
                            "name": "beta_empty",
                            "kind": ["example"],
                            "src_path": "/ws/crates/engine/examples/beta_empty.rs",
                            "required-features": []
                        }
                    ]
                }
            ]
        }"#;

        let parsed = parse_package_examples_from_metadata_json(raw_json, "engine").unwrap();
        assert_eq!(
            parsed,
            vec![
                ExampleTarget {
                    name: "alpha_flat".to_owned(),
                    required_features: Vec::new(),
                },
                ExampleTarget {
                    name: "beta_empty".to_owned(),
                    required_features: Vec::new(),
                },
                ExampleTarget {
                    name: "zeta_dir".to_owned(),
                    required_features: vec!["mesh3d".to_owned(), "debug".to_owned()],
                },
            ]
        );
    }

    #[test]
    fn rejects_malformed_json_unknown_package_duplicates_and_invalid_required_features() {
        assert!(parse_package_examples_from_metadata_json("{broken", "engine").is_err());
        assert!(parse_package_examples_from_metadata_json("{}", "engine").is_err());

        let no_such_pkg = r#"{ "packages": [{ "name": "other", "targets": [] }] }"#;
        let pkg_err = parse_package_examples_from_metadata_json(no_such_pkg, "engine").unwrap_err();
        assert!(pkg_err.contains("Package `engine` not found"), "{pkg_err}");

        let duplicate_examples = r#"{
            "packages": [{
                "name": "engine",
                "targets": [
                    { "name": "dup", "kind": ["example"] },
                    { "name": "dup", "kind": ["example"] }
                ]
            }]
        }"#;
        let dup_err =
            parse_package_examples_from_metadata_json(duplicate_examples, "engine").unwrap_err();
        assert!(
            dup_err.contains("Duplicate example target `dup`"),
            "{dup_err}"
        );

        let non_array_features = r#"{
            "packages": [{
                "name": "engine",
                "targets": [
                    { "name": "broken", "kind": ["example"], "required-features": "mesh3d" }
                ]
            }]
        }"#;
        assert!(parse_package_examples_from_metadata_json(non_array_features, "engine").is_err());

        let non_string_feature = r#"{
            "packages": [{
                "name": "engine",
                "targets": [
                    { "name": "broken", "kind": ["example"], "required-features": ["mesh3d", 7] }
                ]
            }]
        }"#;
        assert!(parse_package_examples_from_metadata_json(non_string_feature, "engine").is_err());
    }

    #[test]
    fn cargo_metadata_discovers_flat_and_directory_form_examples_end_to_end() {
        let tmp = TempDirGuard::new("patina_xtask_dir_examples");
        fs::create_dir_all(tmp.path().join("src")).unwrap();
        fs::create_dir_all(tmp.path().join("examples/dir_demo")).unwrap();
        fs::create_dir_all(tmp.path().join("examples/auto_dir")).unwrap();

        let manifest = r#"[workspace]

[package]
name = "xtask_meta_fixture"
version = "0.1.0"
edition = "2024"

[features]
feat_a = []
feat_b = []

[[example]]
name = "dir_demo"
path = "examples/dir_demo/main.rs"
required-features = ["feat_a", "feat_b"]
"#;
        fs::write(tmp.path().join("Cargo.toml"), manifest).unwrap();
        fs::write(tmp.path().join("src/lib.rs"), "pub fn fixture() {}\n").unwrap();
        fs::write(tmp.path().join("examples/flat_demo.rs"), "fn main() {}\n").unwrap();
        fs::write(
            tmp.path().join("examples/dir_demo/main.rs"),
            "fn main() {}\n",
        )
        .unwrap();
        fs::write(
            tmp.path().join("examples/auto_dir/main.rs"),
            "fn main() {}\n",
        )
        .unwrap();

        let discovered = parse_package_examples_from_metadata_json(
            &cargo_metadata(tmp.path()).unwrap(),
            "xtask_meta_fixture",
        )
        .unwrap();
        assert_eq!(
            discovered,
            vec![
                ExampleTarget {
                    name: "auto_dir".to_owned(),
                    required_features: Vec::new(),
                },
                ExampleTarget {
                    name: "dir_demo".to_owned(),
                    required_features: vec!["feat_a".to_owned(), "feat_b".to_owned()],
                },
                ExampleTarget {
                    name: "flat_demo".to_owned(),
                    required_features: Vec::new(),
                },
            ]
        );
    }

    #[test]
    fn size_report_enforces_strict_five_mib_boundary() {
        assert_eq!(DEFAULT_MAX_BROTLI_BYTES, 5_242_880);
        let under = [make_stats(
            "just_under",
            8 * 1024 * 1024,
            DEFAULT_MAX_BROTLI_BYTES - 1,
        )];
        let ok_table = evaluate_size_report(&under, DEFAULT_MAX_BROTLI_BYTES).unwrap();
        assert!(ok_table.contains("| `just_under` |"), "{ok_table}");
        assert!(ok_table.contains("| PASS |"), "{ok_table}");

        let exact = [make_stats(
            "exact_limit",
            8 * 1024 * 1024,
            DEFAULT_MAX_BROTLI_BYTES,
        )];
        let (exact_table, exact_err) =
            evaluate_size_report(&exact, DEFAULT_MAX_BROTLI_BYTES).unwrap_err();
        assert!(exact_table.contains("| `exact_limit` |"), "{exact_table}");
        assert!(exact_table.contains("| OVER |"), "{exact_table}");
        assert!(exact_err.contains("`exact_limit`"), "{exact_err}");

        let above = [make_stats(
            "one_over",
            8 * 1024 * 1024,
            DEFAULT_MAX_BROTLI_BYTES + 1,
        )];
        let (above_table, above_err) =
            evaluate_size_report(&above, DEFAULT_MAX_BROTLI_BYTES).unwrap_err();
        assert!(above_table.contains("| `one_over` |"), "{above_table}");
        assert!(above_table.contains("| OVER |"), "{above_table}");
        assert!(above_err.contains("`one_over`"), "{above_err}");
    }

    #[test]
    fn size_report_formats_entire_table_when_early_row_exceeds_budget() {
        let rows = [
            make_stats("bloated_first", 9_000_000, DEFAULT_MAX_BROTLI_BYTES + 512),
            make_stats("lean_second", 400_000, 120_000),
        ];
        let (table, summary) = evaluate_size_report(&rows, DEFAULT_MAX_BROTLI_BYTES).unwrap_err();
        assert!(
            table.contains("| `bloated_first` |") && table.contains("| OVER |"),
            "missing OVER row in table:\n{table}"
        );
        assert!(
            table.contains("| `lean_second` |") && table.contains("| PASS |"),
            "missing subsequent PASS row in table:\n{table}"
        );
        assert!(summary.contains("`bloated_first`"), "{summary}");
        assert!(
            !summary.contains("`lean_second`"),
            "PASS row must not appear in over-budget error summary: {summary}"
        );
    }

    #[test]
    fn size_report_cli_returns_status_after_reporting_all_built_rows() {
        let mut out = Vec::new();
        let mut err = Vec::new();
        let rows = Ok(vec![make_stats("early", 10, 5), make_stats("later", 8, 4)]);
        assert_eq!(
            super::emit_size_report(rows, 5, &mut out, &mut err).unwrap(),
            std::process::ExitCode::FAILURE
        );
        let table = String::from_utf8(out).unwrap();
        assert!(table.find("OVER").unwrap() < table.find("later").unwrap());
        assert!(String::from_utf8(err).unwrap().contains("early"));
        let (mut out, mut err) = (Vec::new(), Vec::new());
        let missing = TempDirGuard::new("patina_missing_manifest");
        let metadata = cargo_metadata(missing.path()).map(|_| Vec::new());
        assert_eq!(
            super::emit_size_report(metadata, 5, &mut out, &mut err).unwrap(),
            std::process::ExitCode::FAILURE
        );
        assert!(out.is_empty());
        assert!(String::from_utf8(err).unwrap().contains("cargo metadata"));
    }

    #[test]
    fn size_report_fails_closed_when_zero_examples_discovered() {
        let (table, err) = evaluate_size_report(&[], DEFAULT_MAX_BROTLI_BYTES).unwrap_err();
        assert!(table.is_empty(), "{table}");
        assert_eq!(err, "size-report discovered 0 examples");
    }

    #[test]
    fn cli_parser_validates_max_brotli_bytes_and_fails_closed_on_bad_inputs() {
        assert_eq!(parse_cli_args(&[]).unwrap(), CliCommand::Help);
        assert_eq!(
            parse_cli_args(&vec_args(&["help"])).unwrap(),
            CliCommand::Help
        );
        assert_eq!(
            parse_cli_args(&vec_args(&["--help"])).unwrap(),
            CliCommand::Help
        );
        assert_eq!(
            parse_cli_args(&vec_args(&["-h"])).unwrap(),
            CliCommand::Help
        );

        assert_eq!(
            parse_cli_args(&vec_args(&["size-report", "--release"])).unwrap(),
            CliCommand::SizeReport {
                release: true,
                max_brotli_bytes: DEFAULT_MAX_BROTLI_BYTES,
            }
        );
        assert_eq!(
            parse_cli_args(&vec_args(&[
                "size-report",
                "--release",
                "--max-brotli-bytes",
                "1024"
            ]))
            .unwrap(),
            CliCommand::SizeReport {
                release: true,
                max_brotli_bytes: 1024,
            }
        );
        assert_eq!(
            parse_cli_args(&vec_args(&["size-report", "--max-brotli-bytes=2048"])).unwrap(),
            CliCommand::SizeReport {
                release: false,
                max_brotli_bytes: 2048,
            }
        );

        assert!(parse_cli_args(&vec_args(&["size-report", "--max-brotli-bytes"])).is_err());
        assert!(parse_cli_args(&vec_args(&["size-report", "--max-brotli-bytes="])).is_err());
        assert!(
            parse_cli_args(&vec_args(&[
                "size-report",
                "--max-brotli-bytes",
                "not_a_number"
            ]))
            .is_err()
        );
        assert!(parse_cli_args(&vec_args(&["size-report", "--max-brotli-bytes", "-5"])).is_err());
        assert!(parse_cli_args(&vec_args(&["size-report", "--unknown-flag"])).is_err());
        assert!(parse_cli_args(&vec_args(&["unknown-subcommand"])).is_err());
        assert!(parse_cli_args(&vec_args(&["web-build", "--example"])).is_err());
        assert!(parse_cli_args(&vec_args(&["web-build", "--example", "--release"])).is_err());
        assert!(parse_cli_args(&vec_args(&["web-serve", "--port", "99999"])).is_err());
    }
}
