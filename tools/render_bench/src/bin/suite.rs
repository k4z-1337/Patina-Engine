//! `render-bench-suite`: the whole renderer benchmark on one machine; see [`render_bench::suite`].

fn main() -> std::process::ExitCode {
    render_bench::suite::main()
}
