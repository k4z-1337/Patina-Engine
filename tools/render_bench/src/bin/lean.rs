//! `render-bench-lean`: the lean renderer (`engine_gpu_2d::Renderer2d`) on one scene. See the
//! crate docs, `--scene` and `--table-mode`.
#[global_allocator]
static ALLOCATOR: render_bench::alloc::Counting = render_bench::alloc::Counting;

fn main() -> std::process::ExitCode {
    render_bench::main_for::<render_bench::lean::Lean>()
}
