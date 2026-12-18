#![forbid(unsafe_code)]

#[cfg(not(target_family = "wasm"))]
use std::{error::Error, process::ExitCode};

#[cfg(not(target_family = "wasm"))]
fn main() -> Result<ExitCode, Box<dyn Error>> {
    finish(run(), std::io::stderr().lock())
}

// Preserve Rust's normal error reporting for other failures. Upgrade errors
// carry their own wire fields and must not acquire a second diagnostic line.
#[cfg(not(target_family = "wasm"))]
fn finish(
    result: Result<(), Box<dyn Error>>,
    mut stderr: impl std::io::Write,
) -> Result<ExitCode, Box<dyn Error>> {
    let Err(error) = result else {
        return Ok(ExitCode::SUCCESS);
    };
    let Some(upgrade) = error.downcast_ref::<engine_upgrade::fs::UpgradeError>() else {
        return Err(error);
    };
    serde_json::to_writer(&mut stderr, upgrade)?;
    stderr.write_all(b"\n")?;
    Ok(ExitCode::FAILURE)
}

#[cfg(not(target_family = "wasm"))]
fn run() -> Result<(), Box<dyn Error>> {
    use std::{env, io, path::PathBuf};
    let mut args = env::args_os().skip(1);
    let (mut batch, mut host) = (false, false);
    let (mut stdio, mut write, mut execute) = (false, false, false);
    let (mut project, mut scene, mut archive) = (None, None, None);
    while let Some(flag) = args.next() {
        match flag.to_str() {
            Some("--stdio") => stdio = true,
            Some("--batch") => batch = true,
            Some("--host") => host = true,
            Some("--execute") => execute = true,
            Some("--write") => write = true,
            Some("--project") => {
                project = Some(PathBuf::from(args.next().ok_or("missing --project path")?))
            }
            Some("--save-archive") => {
                archive = Some(PathBuf::from(
                    args.next().ok_or("missing --save-archive path")?,
                ))
            }
            Some("--scene") => {
                scene = Some(PathBuf::from(args.next().ok_or("missing --scene path")?))
            }
            Some("--help" | "-h") => {
                println!(
                    "patina-mcp (--stdio | --batch | --host) --project DIR [--scene RELATIVE.scene.json] [--write] [--execute] [--save-archive RELATIVE.sav]\n\
                     \n\
                     --host serves one shared live session on the project's map (needs --write) until its\n\
                     stdin closes. A later --stdio on the same project (without --save-archive) attaches\n\
                     to it, so every client edits the same document with one history."
                );
                return Ok(());
            }
            _ => return Err(format!("unknown argument {flag:?}").into()),
        }
    }
    if u8::from(stdio) + u8::from(batch) + u8::from(host) != 1 {
        return Err("select one of --stdio, --batch or --host".into());
    }
    let project = project.ok_or("--project DIR is required")?;
    let permissions = engine_mcp::Permissions { write, execute };
    if host {
        if archive.is_some() {
            return Err("a shared session does not carry save archives yet".into());
        }
        return engine_mcp::host_session(
            &project,
            scene.as_deref(),
            permissions,
            engine_scene::ComponentRegistry::with_engine_defaults(),
            io::stdin(),
        );
    }
    if batch {
        if archive.is_some() {
            return Err("save archives require --stdio".into());
        }
        return engine_mcp::run_project_batch(
            &project,
            scene.as_deref(),
            engine_mcp::Permissions { write, execute },
            io::stdin().lock(),
            io::stdout().lock(),
        );
    }
    // A live shared session on this project is joined rather than copied.
    if !batch
        && let Some(stream) =
            engine_mcp::attach_shared(&project, scene.as_deref(), archive.is_some(), permissions)?
    {
        return engine_mcp::bridge(stream, io::stdin().lock(), io::stdout());
    }
    engine_mcp::serve_project(
        &project,
        scene.as_deref(),
        archive.as_deref(),
        permissions,
        engine_scene::ComponentRegistry::with_engine_defaults(),
        io::stdin().lock(),
        io::stdout().lock(),
    )
}

// The stdio host is a desktop tool. The workspace also checks all targets on wasm.
#[cfg(target_family = "wasm")]
fn main() {}

#[cfg(all(test, not(target_family = "wasm")))]
mod tests {
    use super::*;

    #[test]
    fn upgrade_failure_is_one_json_line_with_its_original_fields() {
        let mut error = engine_upgrade::fs::UpgradeError::generation_changed();
        error.comparison = Some(Box::new(engine_upgrade::Comparison {
            expected: "held".into(),
            got: "new\nrevision".into(),
        }));
        let mut expected = serde_json::to_vec(&error).unwrap();
        expected.push(b'\n');
        let mut stderr = Vec::new();
        let status = finish(Err(Box::new(error)), &mut stderr).unwrap();
        assert_eq!(status, ExitCode::from(1));
        assert_eq!(stderr, expected);
    }

    #[test]
    fn success_and_other_errors_leave_diagnostics_to_rust() {
        let mut stderr = Vec::new();
        assert_eq!(finish(Ok(()), &mut stderr).unwrap(), ExitCode::SUCCESS);
        let error = finish(Err("missing --scene path".into()), &mut stderr).unwrap_err();
        assert_eq!(error.to_string(), "missing --scene path");
        assert!(stderr.is_empty());
    }
}
