#![cfg(not(target_family = "wasm"))]
//! The journey uses the same Studio world as ReplayGame. Exercise a real
//! offscreen game image, with no editor window, wall clock or synthetic art.
use base64::Engine;
use engine_debug::{
    RgbaImage,
    replay::{ReplayGame, canonical_digest},
};
use engine_editor::{StudioState, observation::HeadlessCapture, viewport_gpu::StudioAtlasData};
use engine_mcp::embed::{MAX_GAME_FRAME_METADATA_BYTES, MAX_GAME_FRAME_PNG_BYTES};
use glam::IVec2;
use serde_json::{Value, json};

const CROP: [u32; 4] = [259, 45, 177, 171];
const TICKS: [u64; 4] = [0, 1, 3, 6];

fn crossing() -> StudioState {
    let mut studio = StudioState::new_with_sample();
    studio.new_blank_scene("Observe player", 32);
    studio
        .set_scene_property("game_projection", Some(json!("isometric_2_to_1")))
        .unwrap();
    // The same small diamond as the imported hitbox proof. Its camera stays
    // at (0,0), so every step moves the explorer inside the presented frame.
    for y in -2..=1 {
        for x in -2..=1 {
            studio
                .paint_specific_tile_at("Ground", IVec2::new(x, y), 1, None)
                .unwrap();
        }
    }
    studio.start_play().unwrap();
    studio
}

fn replay(mut out: HeadlessCapture, ticks: &[u64]) -> (Value, RgbaImage) {
    let mut studio = crossing();
    for tick in 0..=*ticks.last().unwrap() {
        if tick > 0 {
            studio
                .step(tick, &json!({"movement":[1.,0.]}), &[])
                .unwrap();
        }
        if !ticks.contains(&tick) {
            continue;
        }
        let before = studio.canonical_state().unwrap();
        let digest = canonical_digest(before.clone()).unwrap();
        out.sample(&studio, &format!("walk-{tick}"), tick, tick, &digest)
            .unwrap();
        assert_eq!(studio.canonical_state().unwrap(), before);
    }
    if ticks.len() == TICKS.len() {
        let t = *ticks.last().unwrap();
        let error = out.sample(&studio, "fifth", t + 1, t, "").unwrap_err();
        assert_eq!(error["code"], "game_frame_too_many");
    }
    let mut data = out.finish().unwrap();
    let image = data.as_object_mut().unwrap().remove("image").unwrap();
    let bytes = base64::engine::general_purpose::STANDARD
        .decode(image["data"].as_str().unwrap())
        .unwrap();
    assert!(u64::try_from(bytes.len()).unwrap() <= MAX_GAME_FRAME_PNG_BYTES);
    assert!(
        u64::try_from(serde_json::to_vec(&data).unwrap().len()).unwrap()
            <= MAX_GAME_FRAME_METADATA_BYTES
    );
    (data, RgbaImage::decode_png(&bytes).unwrap())
}

fn visible_explorer(image: &RgbaImage, atlas: &[u8], frame: &Value, tick: u64) {
    assert_eq!(frame["checkpoint"], format!("walk-{tick}"));
    assert_eq!(frame["tick"], tick.to_string());
    assert_eq!(frame["script_tick"], tick.to_string());
    assert_eq!(frame["step"], tick.to_string());
    assert_eq!(frame["fixed_hz"], 20);
    assert_eq!(frame["seed"], "0");
    assert_eq!(frame["camera"]["projection"], "isometric_2_to_1");
    assert_eq!(frame["camera"]["center"], json!([0., 0.]));
    assert_eq!(frame["errors"], json!([]));
    assert_eq!(frame["entities"], json!([frame["player"]]));
    let player = &frame["player"];
    let [x, y]: [f32; 2] = serde_json::from_value(player["xy"].clone()).unwrap();
    // A 4.5 tile/s starter covers a diagonal at full speed.
    let dx = f32::from(u16::try_from(tick).unwrap()) * 4.5 * 32. / 20. / std::f32::consts::SQRT_2;
    assert!((x - dx).abs() < 0.01 && (y + dx).abs() < 0.01, "{player}");
    let [px, py]: [f32; 2] = serde_json::from_value(player["frame_px"].clone()).unwrap();
    assert!(
        (px - 320. - 2. * x).abs() < 0.01 && (py - 196.).abs() < 0.01,
        "{player}"
    );
    // Independent expected anchors at the four fixed ticks. The 31x66
    // billboard's rounded world x starts 15 px left of floor(projected x).
    let shift = match tick {
        0 => 0,
        1 => 5,
        3 => 15,
        6 => 30,
        _ => unreachable!(),
    };
    let mut opaque = 0;
    for v in 0..66_u32 {
        for u in 0..31_u32 {
            let i = usize::try_from(((96 + v) * 512 + u) * 4).unwrap();
            if atlas[i + 3] != 255 {
                continue;
            }
            let expected: [u8; 4] = atlas[i..i + 4].try_into().unwrap();
            let left = 160 + shift - 15;
            assert_eq!(
                image.pixel(2 * (left + u), 2 * (98 - 66 + v)),
                Some(expected),
                "texel {u},{v} at tick {tick}"
            );
            opaque += 1;
        }
    }
    assert!(opaque > 1200);
}

#[test]
fn headless_strip_matches_four_fresh_replays_and_the_visible_actor() {
    let expected = std::env::var("PATINA_EXPECT_GPU_BACKEND").ok();
    let mut capture = match HeadlessCapture::new(Some(CROP), None) {
        Ok(capture) => capture,
        Err(e) if e["code"] == "game_frame_unavailable" && expected.is_none() => {
            eprintln!("skipped, no offscreen adapter: {e}");
            return;
        }
        Err(e) => panic!("offscreen capture: {e}"),
    };
    let error = capture
        .sample(&crossing(), "wrong tick", 1, 1, "")
        .unwrap_err();
    assert_eq!(error["code"], "game_frame_tick_mismatch");
    let (strip, image) = replay(capture, &TICKS);
    if let Some(backend) = expected {
        assert_eq!(strip["backend"], backend);
    }
    eprintln!(
        "offscreen strip on {} {}",
        strip["backend"], strip["adapter"]
    );
    let [x, y, w, h] = CROP;
    assert_eq!((image.width, image.height), (w * 4, h));
    let atlas = StudioAtlasData::build();
    let mut previous = None;
    for (i, tick) in TICKS.into_iter().enumerate() {
        let (single, full) = replay(HeadlessCapture::new(None, None).unwrap(), &[tick]);
        assert_eq!(single["backend"], strip["backend"]);
        let frame = &single["frames"][0];
        let sample = &strip["frames"][i];
        let left = u32::try_from(i).unwrap() * w;
        assert_eq!(sample["crop"], json!(CROP));
        assert_eq!(sample["rect"], json!([left, 0, w, h]));
        assert_eq!(sample["state_digest"], frame["state_digest"]);
        assert_eq!(sample["player"]["xy"], frame["player"]["xy"]);
        let [px, py]: [f32; 2] =
            serde_json::from_value(frame["player"]["frame_px"].clone()).unwrap();
        let [sx, sy]: [f32; 2] =
            serde_json::from_value(sample["player"]["image_px"].clone()).unwrap();
        let small = |n| f32::from(u16::try_from(n).unwrap());
        assert!(
            (sx - (px - small(x) + small(left))).abs() < 0.01
                && (sy - (py - small(y))).abs() < 0.01
        );
        for row in 0..h {
            for column in 0..w {
                assert_eq!(
                    image.pixel(left + column, row),
                    full.pixel(x + column, y + row),
                    "tick {tick} ({column},{row})"
                );
            }
        }
        visible_explorer(&full, &atlas.rgba, frame, tick);
        assert_ne!(previous.as_ref(), Some(&frame["state_digest"]));
        previous = Some(frame["state_digest"].clone());
    }
}
