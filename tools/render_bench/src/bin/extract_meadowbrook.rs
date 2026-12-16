//! Writes the real Meadowbrook template's first frame ([`render_bench::meadowbrook`]) as a
//! neutral scene file the renderer binary loads with `--scene-file`.
//!
//! ```text
//! render-bench-extract-meadowbrook OUT_DIR
//! ```

use std::process::ExitCode;

use render_bench::{meadowbrook, scene_file};

fn main() -> ExitCode {
    let Some(out) = std::env::args().nth(1) else {
        eprintln!("usage: render-bench-extract-meadowbrook OUT_DIR");
        return ExitCode::from(2);
    };
    match meadowbrook::extract().and_then(|scene| scene_file::save(&scene, &out)) {
        Ok(()) => ExitCode::SUCCESS,
        Err(e) => {
            eprintln!("render-bench-extract-meadowbrook: {e}");
            ExitCode::FAILURE
        }
    }
}
