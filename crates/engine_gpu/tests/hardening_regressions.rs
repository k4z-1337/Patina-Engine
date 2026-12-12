//! Regression tests for `engine_gpu` pointer-width and dimension bounds.

use engine_gpu::{MipFilterMode, generate_rgba8_mip_chain};

#[test]
fn generate_rgba8_mip_chain_rejects_oversized_dimensions_and_overflow_lengths() {
    // 32,768 exceeds the 16,384 2D texture cap and must be rejected cleanly without allocating a
    // 16-level mip chain; `(u32::MAX, u32::MAX, &[])` must never bypass `mip0.len() == expected`
    // on 32-bit targets where `usize::try_from(u64).unwrap_or(0)` previously collapsed to `0`.
    let oversized_row = vec![255u8; 32_768 * 4];
    assert!(
        generate_rgba8_mip_chain(32_768, 1, &oversized_row, MipFilterMode::LinearData).is_empty(),
        "dimensions above 16,384 must be rejected"
    );
    assert!(
        generate_rgba8_mip_chain(u32::MAX, u32::MAX, &[], MipFilterMode::LinearData).is_empty(),
        "overflowing u32::MAX x u32::MAX with empty mip0 must never bypass length validation"
    );
    // Valid 4x4 RGBA8 texture still produces exact 3-level mip chain (4x4, 2x2, 1x1).
    let valid = generate_rgba8_mip_chain(4, 4, &[128u8; 64], MipFilterMode::LinearData);
    assert_eq!(valid.len(), 3);
    assert_eq!((valid[0].0, valid[0].1), (4, 4));
    assert_eq!((valid[1].0, valid[1].1), (2, 2));
    assert_eq!((valid[2].0, valid[2].1), (1, 1));
}
