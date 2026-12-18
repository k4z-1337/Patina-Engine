//! Embed the Studio icon in the Windows executable. The checked-in artwork
//! keeps Python and resource compilers out of non-Windows builds.

#![forbid(unsafe_code)]

use std::{env, fs, io, path::PathBuf, process::Command};

// A normal Windows shell may have the SDK installed without rc.exe on PATH.
fn sdk_compilers() -> Vec<PathBuf> {
    let Some(sdk) = env::var_os("WindowsSdkDir").map(PathBuf::from).or_else(|| {
        env::var_os("ProgramFiles(x86)")
            .or_else(|| env::var_os("ProgramFiles"))
            .map(|p| PathBuf::from(p).join("Windows Kits/10"))
    }) else {
        return Vec::new();
    };
    let host_arch = match env::consts::ARCH {
        "aarch64" => "arm64",
        "x86" => "x86",
        _ => "x64",
    };
    let bin = sdk.join("bin");
    let mut tools = Vec::new();
    if let Ok(versions) = fs::read_dir(&bin) {
        for version in versions.flatten() {
            tools.push(version.path().join(host_arch).join("rc.exe"));
        }
    }
    tools.sort_unstable_by(|a, b| b.cmp(a));
    tools.push(bin.join(host_arch).join("rc.exe"));
    tools.retain(|tool| tool.is_file());
    tools
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    println!("cargo::rerun-if-changed=assets/patina.ico");
    println!("cargo::rerun-if-changed=assets/patina.rc");
    if env::var("CARGO_CFG_TARGET_OS")? != "windows" {
        return Ok(());
    }

    let native = env::var("HOST")?.contains("-windows-");
    let msvc = env::var("CARGO_CFG_TARGET_ENV")? == "msvc";
    let override_key = if msvc { "RC" } else { "WINDRES" };
    println!("cargo::rerun-if-env-changed={override_key}");
    println!("cargo::rerun-if-env-changed=PATH");
    let tools = if let Some(tool) = env::var_os(override_key) {
        vec![PathBuf::from(tool)]
    } else if msvc {
        let mut tools = vec![PathBuf::from("rc.exe")];
        if native {
            println!("cargo::rerun-if-env-changed=WindowsSdkDir");
            tools.extend(sdk_compilers());
        }
        tools.push(PathBuf::from("llvm-rc"));
        tools
    } else {
        let arch = env::var("CARGO_CFG_TARGET_ARCH")?;
        let prefix = if arch == "x86" { "i686" } else { &arch };
        vec![
            format!("{prefix}-w64-mingw32-windres").into(),
            "windres".into(),
        ]
    };

    let out = PathBuf::from(env::var_os("OUT_DIR").ok_or("Cargo did not set OUT_DIR")?);
    let resource = out.join(if msvc { "patina.res" } else { "patina-icon.o" });
    for tool in tools {
        let mut command = Command::new(&tool);
        command.current_dir("assets");
        if msvc {
            command
                .args(["/nologo", "/fo"])
                .arg(&resource)
                .arg("patina.rc");
        } else {
            command
                .args(["-J", "rc", "-O", "coff", "-i", "patina.rc", "-o"])
                .arg(&resource);
        }
        match command.status() {
            Err(e) if e.kind() == io::ErrorKind::NotFound => continue,
            Err(e) => return Err(e.into()),
            Ok(status) if !status.success() => {
                return Err(
                    format!("{} failed to compile patina.rc ({status})", tool.display()).into(),
                );
            }
            Ok(_) => {
                if resource.metadata()?.len() == 0 {
                    return Err("Empty Studio icon resource".into());
                }
                println!(
                    "cargo::rustc-link-arg-bin=patina-studio={}",
                    resource.display()
                );
                return Ok(());
            }
        }
    }

    let message =
        format!("Set {override_key} to a Windows resource compiler to link patina-studio");
    if native || env::var_os(override_key).is_some() {
        return Err(message.into());
    }
    // Linux-hosted cargo check never links. An actual cross-build must still
    // require the icon, including when an old resource remains in OUT_DIR.
    println!("cargo::warning={message}");
    let missing = out.join(format!("missing-{override_key}.res"));
    println!(
        "cargo::rustc-link-arg-bin=patina-studio={}",
        missing.display()
    );
    Ok(())
}
