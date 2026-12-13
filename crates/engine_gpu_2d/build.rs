//! Enables `cfg(engine_gpu_tests)` when `ENGINE_GPU_TESTS=1`.

fn main() {
    println!("cargo::rustc-check-cfg=cfg(engine_gpu_tests)");
    println!("cargo::rerun-if-env-changed=ENGINE_GPU_TESTS");
    if std::env::var("ENGINE_GPU_TESTS").is_ok_and(|v| v == "1" || v.eq_ignore_ascii_case("true")) {
        println!("cargo::rustc-cfg=engine_gpu_tests");
    }
}
