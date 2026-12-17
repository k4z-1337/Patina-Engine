use engine_assets::{ImageAsset, PaletteAsset};
use engine_render::{index_from_reference_row, index_texels, palette_lookup};

const OPAQUE: [u8; 4] = [24, 50, 80, 255];
const HALF: [u8; 4] = [24, 50, 80, 128];
const CLEAR: [u8; 4] = [24, 50, 80, 0];
const BLACK: [u8; 4] = [0, 0, 0, 0];
const ALT: [u8; 4] = [90, 60, 10, 255];

fn strip() -> PaletteAsset {
    PaletteAsset {
        colors_per_row: 5,
        row_count: 2,
        rgba8: [
            [OPAQUE, HALF, CLEAR, OPAQUE, BLACK],
            [ALT, BLACK, OPAQUE, HALF, CLEAR],
        ]
        .as_flattened()
        .concat(),
    }
}

#[test]
fn exact_rgba_round_trips_and_duplicates_use_the_first_base_slot() {
    let mut palette = strip();
    let image = ImageAsset {
        width: 2,
        height: 2,
        rgba8: [BLACK, CLEAR, OPAQUE, HALF].concat(),
    };
    let indexed = index_from_reference_row(&image, &palette).unwrap();
    assert_eq!((indexed.width, indexed.height), (2, 2));
    let slots = index_texels(&indexed).unwrap();
    assert_eq!(slots, [4, 2, 0, 1]);
    for ((&texel, slot), &original) in indexed
        .rgba8
        .as_chunks::<4>()
        .0
        .iter()
        .zip(slots)
        .zip(image.rgba8.as_chunks::<4>().0)
    {
        assert_eq!(texel, [slot, slot, slot, 255]);
        assert_eq!(palette_lookup(&palette, 0, slot).unwrap(), original);
    }
    palette.rgba8[20..].fill(0);
    let changed = index_from_reference_row(&image, &palette).unwrap();
    assert_eq!(changed.rgba8, indexed.rgba8);
}

#[test]
fn alternate_only_colors_and_near_matches_are_errors() {
    for missing in [ALT, [24, 50, 80, 127], [24, 50, 81, 0]] {
        let image = ImageAsset {
            width: 2,
            height: 1,
            rgba8: [OPAQUE, missing].concat(),
        };
        assert!(index_from_reference_row(&image, &strip()).is_err());
    }
}

#[test]
fn slot_255_is_usable() {
    let palette = PaletteAsset {
        colors_per_row: 256,
        row_count: 1,
        rgba8: (0..=u8::MAX).flat_map(|i| [i, 0, 0, 255]).collect(),
    };
    let image = ImageAsset::solid(1, 1, [255, 0, 0, 255]);
    let indexed = index_from_reference_row(&image, &palette).unwrap();
    assert_eq!(index_texels(&indexed).unwrap(), [255]);
}

#[test]
fn invalid_sizes_are_rejected_before_matching() {
    let image = ImageAsset::solid(1, 1, OPAQUE);
    for (width, height, bytes) in [
        (0, 1, 0),
        (1, 0, 0),
        (1, 2, 4),
        (1, 2, 7),
        (1, 2, 9),
        (256, 1 << 22, 4), // 4 GiB of RGBA8
        (u32::MAX, u32::MAX, 4),
    ] {
        let rgba8 = OPAQUE.repeat(3)[..bytes].to_vec();
        let bad_image = ImageAsset {
            width,
            height,
            rgba8: rgba8.clone(),
        };
        let bad_strip = PaletteAsset {
            colors_per_row: width,
            row_count: height,
            rgba8,
        };
        assert!(index_from_reference_row(&bad_image, &strip()).is_err());
        assert!(index_from_reference_row(&image, &bad_strip).is_err());
    }
    let wide = PaletteAsset {
        colors_per_row: 257,
        row_count: 1,
        rgba8: OPAQUE.repeat(257),
    };
    assert!(index_from_reference_row(&image, &wide).is_err());
}
