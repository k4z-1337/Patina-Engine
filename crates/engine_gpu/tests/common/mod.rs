//! Helpers shared by this crate's GPU integration tests.
//!
//! Each test binary that needs them declares `mod common;`. The
//! `expected_backend_reader` test binary unit-tests the pure parser here once
//! for the crate, so the copies in individual test files are gone.

use std::ffi::OsStr;

/// Parses the expected GPU backend from the raw values of
/// `PATINA_EXPECT_GPU_BACKEND` and `WGPU_BACKEND` (`None` when a variable is
/// unset). A non-UTF-8 `WGPU_BACKEND` counts as unset, as `std::env::var`
/// treats it.
///
/// `PATINA_EXPECT_GPU_BACKEND` wins when it is set, else `WGPU_BACKEND`; the
/// value is trimmed and lowercased. `Ok(None)` means neither names a backend.
///
/// It fails closed: a set but blank or non-UTF-8 `PATINA_EXPECT_GPU_BACKEND`
/// is an error, and so is a value in either variable that is not one exact
/// backend name (the aliases `vk`, `gles` and `opengl`, or a comma list such
/// as `vulkan,gl`). wgpu accepts those, but engine_render's
/// `resolve_expected_backend` rejects them in both variables and engine_gpu's
/// `validate_expected_backend` rejects the aliases in
/// `PATINA_EXPECT_GPU_BACKEND`, so neither can silently turn a required
/// capability check off.
pub fn parse_expected_backend(
    patina: Option<&OsStr>,
    wgpu: Option<&OsStr>,
) -> Result<Option<String>, String> {
    let (source, raw) = if let Some(raw) = patina {
        let Some(value) = raw.to_str().filter(|v| !v.trim().is_empty()) else {
            return Err(format!(
                "PATINA_EXPECT_GPU_BACKEND is set but blank or not UTF-8 ({raw:?}); name \
                 vulkan or gl, or unset it"
            ));
        };
        ("PATINA_EXPECT_GPU_BACKEND", value.to_owned())
    } else {
        match wgpu
            .and_then(OsStr::to_str)
            .filter(|v| !v.trim().is_empty())
        {
            Some(value) => ("WGPU_BACKEND", value.to_owned()),
            None => return Ok(None),
        }
    };
    let name = raw.trim().to_ascii_lowercase();
    if name.contains(',') || matches!(name.as_str(), "vk" | "gles" | "opengl") {
        return Err(format!(
            "{source}={raw:?} is not one exact backend name: Patina's GPU gates reject the \
             aliases vk, gles and opengl and multi-backend lists; name exactly vulkan or gl"
        ));
    }
    Ok(Some(name))
}

/// The backend this run expects, read from the process environment through
/// [`parse_expected_backend`]. Panics with that function's error, so a test
/// that reads it fails closed by itself.
pub fn expected_backend() -> Option<String> {
    let patina = std::env::var_os("PATINA_EXPECT_GPU_BACKEND");
    let wgpu = std::env::var_os("WGPU_BACKEND");
    parse_expected_backend(patina.as_deref(), wgpu.as_deref()).unwrap_or_else(|msg| panic!("{msg}"))
}
