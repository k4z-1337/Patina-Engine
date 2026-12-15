//! Cross-platform logging initialization (`env_logger` on desktop, `console_log` in the browser).

use std::sync::Once;

static LOG_INIT: Once = Once::new();

/// Initializes logging once per process (idempotent).
/// In the browser, also installs `console_error_panic_hook` so panics print readable stack traces.
/// WASI hosts (Wasmtime) install neither: both call the browser console, which WASI lacks, and the
/// hook then panics while handling a panic, aborting the program.
pub fn init_logging() {
    LOG_INIT.call_once(|| {
        #[cfg(all(target_family = "wasm", target_os = "unknown"))]
        {
            console_error_panic_hook::set_once();
            let _ = console_log::init_with_level(log::Level::Info);
        }

        #[cfg(not(target_family = "wasm"))]
        {
            let _ =
                env_logger::Builder::from_env(env_logger::Env::default().default_filter_or("info"))
                    .try_init();
        }
    });
}
