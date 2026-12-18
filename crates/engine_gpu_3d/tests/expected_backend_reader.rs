//! Unit tests for the shared expected-backend reader in `tests/common`.
//!
//! The parser is pure, so these tests never set environment variables; the
//! last test checks the env wrapper against whatever this process was given.

mod common;

use common::{expected_backend, parse_expected_backend};
use std::ffi::OsStr;

fn parse(patina: Option<&str>, wgpu: Option<&str>) -> Result<Option<String>, String> {
    parse_expected_backend(patina.map(OsStr::new), wgpu.map(OsStr::new))
}

#[test]
fn neither_variable_names_a_backend() {
    assert_eq!(parse(None, None), Ok(None));
    assert_eq!(parse(None, Some("")), Ok(None));
    assert_eq!(parse(None, Some("  ")), Ok(None));
}

#[test]
fn patina_wins_over_wgpu_backend() {
    assert_eq!(parse(Some("gl"), Some("vulkan")), Ok(Some("gl".to_owned())));
    assert_eq!(
        parse(Some("vulkan"), Some("gl")),
        Ok(Some("vulkan".to_owned()))
    );
    // PATINA is checked first, so an alias in WGPU_BACKEND is not looked at.
    assert_eq!(
        parse(Some("vulkan"), Some("vk")),
        Ok(Some("vulkan".to_owned()))
    );
}

#[test]
fn wgpu_backend_is_the_fallback() {
    assert_eq!(parse(None, Some("vulkan")), Ok(Some("vulkan".to_owned())));
    assert_eq!(parse(None, Some("metal")), Ok(Some("metal".to_owned())));
    assert_eq!(parse(None, Some("dx12")), Ok(Some("dx12".to_owned())));
}

#[test]
fn values_are_trimmed_and_lowercased() {
    assert_eq!(parse(Some(" Vulkan "), None), Ok(Some("vulkan".to_owned())));
    assert_eq!(parse(None, Some("\tGL\n")), Ok(Some("gl".to_owned())));
}

#[test]
fn blank_patina_fails_closed() {
    for blank in ["", " ", "\t"] {
        let err = parse(Some(blank), Some("vulkan")).unwrap_err();
        assert_eq!(
            err,
            format!(
                "PATINA_EXPECT_GPU_BACKEND is set but blank or not UTF-8 ({:?}); name vulkan \
                 or gl, or unset it",
                OsStr::new(blank)
            )
        );
    }
}

#[cfg(unix)]
#[test]
fn non_utf8_patina_fails_closed_and_non_utf8_wgpu_counts_as_unset() {
    use std::os::unix::ffi::OsStrExt;
    let bad = OsStr::from_bytes(b"vulk\xffan");
    let err = parse_expected_backend(Some(bad), None).unwrap_err();
    assert!(
        err.starts_with("PATINA_EXPECT_GPU_BACKEND is set but blank or not UTF-8 ("),
        "{err}"
    );
    assert_eq!(parse_expected_backend(None, Some(bad)), Ok(None));
}

#[test]
fn aliases_and_lists_fail_closed_in_either_variable() {
    for value in [
        "vk",
        "gles",
        "opengl",
        " VK ",
        "vulkan,gl",
        "gl, vulkan",
        "vulkan,",
    ] {
        let err = parse(Some(value), None).unwrap_err();
        assert_eq!(
            err,
            format!(
                "PATINA_EXPECT_GPU_BACKEND={value:?} is not one exact backend name: Patina's GPU \
                 gates reject the aliases vk, gles and opengl and multi-backend lists; name \
                 exactly vulkan or gl"
            )
        );
        let err = parse(None, Some(value)).unwrap_err();
        assert!(
            err.starts_with(&format!("WGPU_BACKEND={value:?} is not one exact")),
            "{err}"
        );
    }
}

#[test]
fn env_wrapper_matches_the_parser_for_this_process() {
    let patina = std::env::var_os("PATINA_EXPECT_GPU_BACKEND");
    let wgpu = std::env::var_os("WGPU_BACKEND");
    match parse_expected_backend(patina.as_deref(), wgpu.as_deref()) {
        Ok(expected) => assert_eq!(expected_backend(), expected),
        Err(msg) => {
            let panic = std::panic::catch_unwind(expected_backend).unwrap_err();
            assert_eq!(panic.downcast_ref::<String>(), Some(&msg));
        }
    }
}
