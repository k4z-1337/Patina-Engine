//! CPU slot cycling uses the original RGBA swatches, including their alpha.
use engine_assets::PaletteAsset;
use engine_render::palette::PaletteSlotCycle;

fn strip() -> PaletteAsset {
    PaletteAsset {
        colors_per_row: 5,
        row_count: 2,
        rgba8: (0..40).collect(),
    }
}

#[test]
fn whole_ticks_rotate_toward_higher_slots_and_wrap_from_the_original() {
    let original = strip();
    let mut live = original.clone();
    // Other effects already changed the first row and both ends of the second.
    live.rgba8[..24].fill(200);
    live.rgba8[36..].fill(201);
    let base = live.rgba8.clone();
    let cycle = PaletteSlotCycle::new(1, 1, 3, 7.5);
    let a = [24, 25, 26, 27];
    let b = [28, 29, 30, 31];
    let c = [32, 33, 34, 35];
    for (tick, swatches, changed) in [
        (7, [a, b, c], false),
        (8, [c, a, b], true),
        (8, [c, a, b], false),
        (15, [c, a, b], false),
        (16, [b, c, a], true),
        (24, [a, b, c], true),
        (u64::MAX, [c, a, b], true),
        (0, [a, b, c], true),
    ] {
        assert_eq!(cycle.apply(&original, &mut live, tick, 60.0), changed);
        let mut expected = base.clone();
        expected[24..36].copy_from_slice(swatches.as_flattened());
        assert_eq!(live.rgba8, expected, "tick {tick}");
    }
}

#[test]
fn fractional_tick_counts_round_and_invalid_clocks_use_sixty_hz() {
    let original = strip();
    let cycle = PaletteSlotCycle::new(0, 3, 2, 8.0);
    for hz in [60.0, 0.0, -1.0, f32::NAN, f32::INFINITY] {
        let mut live = original.clone();
        assert!(!cycle.apply(&original, &mut live, 7, hz));
        assert!(cycle.apply(&original, &mut live, 8, hz));
        assert_eq!(live.rgba8[12..16], original.rgba8[16..20]);
    }
    let mut uniform = original;
    uniform.rgba8.fill(9);
    assert!(!cycle.apply(&uniform, &mut uniform.clone(), 8, 60.0));
}

#[test]
fn invalid_cycles_and_malformed_strips_never_partially_write() {
    let check = |cycle: PaletteSlotCycle, source: &PaletteAsset, mut live: PaletteAsset| {
        live.rgba8.fill(220);
        let before = live.clone();
        assert!(!cycle.apply(source, &mut live, 8, 60.0));
        assert_eq!(live.rgba8, before.rgba8);
        assert_eq!(live.colors_per_row, before.colors_per_row);
        assert_eq!(live.row_count, before.row_count);
    };
    for fps in [0.0, -1.0, f32::NAN, f32::INFINITY, f32::NEG_INFINITY] {
        check(PaletteSlotCycle::new(0, 1, 3, fps), &strip(), strip());
    }
    for (row, first, count) in [
        (0, 1, 0),
        (0, 1, 1),
        (0, 4, 2),
        (2, 0, 2),
        (0, u32::MAX, 2),
        (0, 1, u32::MAX),
    ] {
        check(
            PaletteSlotCycle::new(row, first, count, 7.5),
            &strip(),
            strip(),
        );
    }
    let cycle = PaletteSlotCycle::new(0, 0, 2, 7.5);
    for (width, rows, bytes) in [(5, 2, 39), (5, 2, 41), (2, 5, 40), (u32::MAX, u32::MAX, 40)] {
        let bad = PaletteAsset {
            colors_per_row: width,
            row_count: rows,
            rgba8: vec![0; bytes],
        };
        check(cycle, &bad, strip());
        check(cycle, &strip(), bad.clone());
        if width != 2 {
            check(cycle, &bad, bad.clone());
        }
    }
}
