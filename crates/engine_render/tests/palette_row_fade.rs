use engine_assets::PaletteAsset;
use engine_render::PaletteRowFade;

const FROM: [u8; 8] = [0, 1, 255, 255, 10, 9, 7, 0];
const TO: [u8; 8] = [255, 2, 0, 0, 20, 9, 4, 255];

fn strip() -> PaletteAsset {
    PaletteAsset {
        colors_per_row: 2,
        row_count: 3,
        rgba8: [TO, FROM, [42; 8]].concat(),
    }
}

#[test]
fn seek_blends_original_rgba_into_only_the_source_row() {
    let original = strip();
    let mut live = original.clone();
    live.rgba8.fill(90); // Even the live destination differs from the original.
    let fade = PaletteRowFade::new(1, 0, 6);
    let half = [128, 2, 128, 128, 15, 9, 6, 128];
    for (tick, row, changed) in [
        (0, FROM, true),
        (3, half, true),
        (3, half, false),
        (6, TO, true),
        (u64::MAX, TO, false),
        (3, half, true),
        (0, FROM, true),
    ] {
        assert_eq!(fade.apply(&original, &mut live, tick), changed);
        assert_eq!(live.rgba8, [[90; 8], row, [90; 8]].concat(), "tick {tick}");
    }
}

#[test]
fn long_fades_distinguish_ticks_either_side_of_half() {
    let original = strip();
    let mut live = original.clone();
    let fade = PaletteRowFade::new(1, 0, u64::MAX);
    for (tick, row) in [
        (u64::MAX / 3, [85, 1, 170, 170, 13, 9, 6, 85]),
        (u64::MAX / 2, [127, 1, 128, 128, 15, 9, 6, 127]),
        (u64::MAX / 2 + 1, [128, 2, 127, 127, 15, 9, 5, 128]),
    ] {
        assert!(fade.apply(&original, &mut live, tick));
        assert_eq!(live.rgba8[8..16], row, "tick {tick}");
    }
}

#[test]
fn invalid_rows_and_malformed_strips_leave_all_bytes_untouched() {
    let check = |from, to, original: &PaletteAsset, mut live: PaletteAsset| {
        live.rgba8.fill(90);
        let before = live.rgba8.clone();
        assert!(!PaletteRowFade::new(from, to, 2).apply(original, &mut live, 1));
        assert_eq!(live.rgba8, before);
    };
    for (from, to) in [(1, 1), (3, 0), (1, 3), (u32::MAX, 1), (0, u32::MAX)] {
        check(from, to, &strip(), strip());
    }
    for (width, rows, bytes) in [(2, 3, 23), (2, 3, 25), (3, 2, 24), (u32::MAX, u32::MAX, 24)] {
        let other = PaletteAsset {
            colors_per_row: width,
            row_count: rows,
            rgba8: vec![1; bytes],
        };
        check(1, 0, &other, strip());
        check(1, 0, &strip(), other.clone());
        if width != 3 {
            check(1, 0, &other, other.clone());
        }
    }
}
