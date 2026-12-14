//! Measures Wasm files as `cargo xtask size-report` measures a web build, so the renderer
//! probes compare with the sizes in STATUS: `wasm-bindgen --target web`, then the `_bg.wasm`
//! raw and Brotli-compressed (quality 11, window 22, buffer 4096). `wasm-opt` is not run (it
//! is not installed on every host; xtask skips it then too).
//!
//! ```text
//! render-bench-size OUT_DIR FILE.wasm...
//! ```

use std::io::Write;
use std::path::Path;
use std::process::ExitCode;

fn main() -> ExitCode {
    let mut args = std::env::args().skip(1);
    let Some(out) = args.next() else {
        eprintln!("usage: render-bench-size OUT_DIR FILE.wasm...");
        return ExitCode::from(2);
    };
    let mut rows = Vec::new();
    for file in args {
        match measure(Path::new(&file), Path::new(&out)) {
            Ok(row) => rows.push(row),
            Err(e) => {
                eprintln!("render-bench-size: {file}: {e}");
                return ExitCode::FAILURE;
            }
        }
    }
    match serde_json::to_string_pretty(&rows) {
        Ok(json) => {
            println!("{json}");
            ExitCode::SUCCESS
        }
        Err(e) => {
            eprintln!("render-bench-size: {e}");
            ExitCode::FAILURE
        }
    }
}

fn measure(file: &Path, out: &Path) -> Result<serde_json::Value, String> {
    let input = std::fs::metadata(file).map_err(|e| e.to_string())?.len();
    let stem = file
        .file_stem()
        .and_then(|s| s.to_str())
        .ok_or("the file has no name")?;
    let dir = out.join(stem);
    std::fs::create_dir_all(&dir).map_err(|e| e.to_string())?;
    wasm_bindgen_cli_support::Bindgen::new()
        .input_path(file)
        .web(true)
        .map_err(|e| e.to_string())?
        .omit_default_module_path(false)
        .generate(&dir)
        .map_err(|e| format!("wasm-bindgen: {e}"))?;
    let bg = std::fs::read(dir.join(format!("{stem}_bg.wasm"))).map_err(|e| e.to_string())?;
    let mut brotli_out = Vec::new();
    {
        let mut writer = brotli::CompressorWriter::new(&mut brotli_out, 4096, 11, 22);
        writer.write_all(&bg).map_err(|e| e.to_string())?;
    }
    let len = |n: usize| u64::try_from(n).unwrap_or(u64::MAX);
    Ok(serde_json::json!({
        "file": file.display().to_string(),
        "cargo_wasm_bytes": input,
        "bindgen_wasm_bytes": len(bg.len()),
        "brotli_bytes": len(brotli_out.len()),
        "wasm_opt": false,
    }))
}
