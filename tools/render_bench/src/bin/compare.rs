//! `render-bench-compare A.png B.png [DIFF.png]`: how two captures differ, as JSON.
use std::process::ExitCode;

fn main() -> ExitCode {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let (Some(a), Some(b)) = (args.first(), args.get(1)) else {
        eprintln!("usage: render-bench-compare A.png B.png [DIFF.png]");
        return ExitCode::from(2);
    };
    let result = (|| -> Result<String, String> {
        let (wa, ha, pa) = render_bench::compare::read_png(a)?;
        let (wb, hb, pb) = render_bench::compare::read_png(b)?;
        if (wa, ha) != (wb, hb) {
            return Err(format!("sizes differ: {wa}x{ha} and {wb}x{hb}"));
        }
        let (diff, image) = render_bench::compare::diff(wa, ha, &pa, &pb)?;
        if let Some(out) = args.get(2) {
            render_bench::compare::write_png(out, wa, ha, &image)?;
        }
        serde_json::to_string_pretty(&diff).map_err(|e| e.to_string())
    })();
    match result {
        Ok(json) => {
            println!("{json}");
            ExitCode::SUCCESS
        }
        Err(e) => {
            eprintln!("render-bench-compare: {e}");
            ExitCode::FAILURE
        }
    }
}
