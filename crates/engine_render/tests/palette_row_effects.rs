use engine_assets::PaletteAsset;
use engine_render::{
    PaletteRowEffect::{self, Desaturate, Flash, Silhouette},
    palette_lookup,
};

type Row = [[u8; 4]; 3];
const ORIGINAL: Row = [[255, 0, 0, 255], [0, 255, 0, 97], [0, 0, 255, 0]];
const COLOR: [u8; 3] = [24, 41, 92];
const SOLID: Row = [[24, 41, 92, 255], [24, 41, 92, 97], [24, 41, 92, 0]];

fn strip() -> PaletteAsset {
    PaletteAsset {
        colors_per_row: 3,
        row_count: 3,
        rgba8: [[1; 12].as_slice(), ORIGINAL.as_flattened(), &[2; 12]].concat(),
    }
}

fn check(effect: PaletteRowEffect, expected: Row) {
    let mut palette = strip();
    let mut bytes = palette.rgba8.clone();
    bytes[12..24].copy_from_slice(expected.as_flattened());
    assert_eq!(effect.apply(&mut palette, 1).unwrap(), expected != ORIGINAL);
    assert_eq!(palette.rgba8, bytes);
    for (slot, color) in (0_u8..).zip(expected) {
        assert_eq!(palette_lookup(&palette, 1, slot), Some(color));
    }
}

#[test]
fn desaturate_rounds_to_byte_luma_then_blends_with_ties_up() {
    check(Desaturate { amount: 0.0 }, ORIGINAL);
    check(
        Desaturate { amount: 0.5 },
        [[166, 38, 38, 255], [75, 203, 75, 97], [15, 15, 142, 0]],
    );
    check(
        Desaturate { amount: 1.0 },
        [[76, 76, 76, 255], [150, 150, 150, 97], [29, 29, 29, 0]],
    );
}

#[test]
fn flash_reaches_the_silhouette_color_without_changing_slot_alpha() {
    let flash = |amount| Flash {
        color: COLOR,
        amount,
    };
    check(flash(0.0), ORIGINAL);
    check(
        flash(0.5),
        [[140, 21, 46, 255], [12, 148, 46, 97], [12, 21, 174, 0]],
    );
    check(flash(1.0), SOLID);
    check(Silhouette { color: COLOR }, SOLID);
}

fn rejects(effect: PaletteRowEffect, mut palette: PaletteAsset, row: u32) {
    let before = palette.rgba8.clone();
    assert!(effect.apply(&mut palette, row).is_err());
    assert_eq!(palette.rgba8, before);
}

#[test]
fn invalid_amounts_leave_the_whole_strip_intact() {
    for amount in [-0.01, 1.01, f32::NAN, f32::INFINITY, f32::NEG_INFINITY] {
        rejects(Desaturate { amount }, strip(), 1);
        rejects(
            Flash {
                color: COLOR,
                amount,
            },
            strip(),
            1,
        );
    }
}

#[test]
fn missing_rows_and_malformed_strips_are_rejected_before_writing() {
    for row in [3, u32::MAX] {
        rejects(Silhouette { color: COLOR }, strip(), row);
    }
    for (colors_per_row, row_count, bytes) in [
        (0, 1, 0),
        (1, 0, 0),
        (3, 3, 35), // Even a complete first row cannot be edited in a truncated strip.
        (3, 3, 37),
        (256, 1 << 22, 12), // 4 GiB declared.
        (u32::MAX, u32::MAX, 12),
    ] {
        let palette = PaletteAsset {
            colors_per_row,
            row_count,
            rgba8: vec![1; bytes],
        };
        rejects(Silhouette { color: COLOR }, palette, 0);
    }
}
