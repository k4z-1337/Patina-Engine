//! `render-bench-current`: the current renderer (`engine_render`) on one scene. See the crate
//! docs and `--scene`.
#[global_allocator]
static ALLOCATOR: render_bench::alloc::Counting = render_bench::alloc::Counting;

fn main() -> std::process::ExitCode {
    render_bench::main_for::<render_bench::current::Current>()
}
