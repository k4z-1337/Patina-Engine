//! Comprehensive `ADR-0011` R3 `S1` unit, privacy, and headless Lavapipe GPU integration tests:
//! - Pure-Rust SHA-256 NIST vectors & Crockford Base32 `DBG-YYYYMMDD-<base32>` ID generator.
//! - 2D letterbox/zoom/fractional unprojection (`PinSpace::World2d` vs `PinSpace::Ui`), reverse
//!   `SpriteSortKey` alpha-aware hit-testing, exact `foot_contact_xy`, and strict `h_assumption`
//!   invariant (`H` is never `Transform.z` or `YSort.elevation`).
//! - `DebugPause` + `WindowEventHook` pre-`send_event` interception (consuming `F9`, pin clicks,
//!   and focused note keys without leaking to `InputState`), `Occluded` immunity, and gamepad drop.
//! - Strict allow-list `comment.json` v1 (`deny_unknown_fields`), `redact_save_json`, and
//!   `Export Bundle (.zip)` privacy verification against decoy `.env`, tokens, and extra fields.
//! - Headless Lavapipe GPU end-to-end test: `F9` pause -> `render_to_external` window-size clean
//!   PNG without `DebugOverlay` -> `OverlayPass` (`EguiDebugOverlayPass`) verification ->
//!   annotated PNG -> allow-list `comment.json` -> `.zip` bundle export.
#![cfg(not(target_family = "wasm"))]

use std::path::PathBuf;
use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering};

use engine_assets::{AssetServer, ImageAsset};
use engine_core::web_time::Duration;
use engine_core::{
    App, AppConfig, Color, DebugPause, RenderLayer, ScalingMode, Stage, Time, Transform,
    ViewportConfig, YSort,
};
use engine_debug::debug_pins::{Unproject2dParams, format_utc_iso8601, unproject_2d_pin};
use engine_debug::{
    ALLOWED_BUNDLE_FILENAMES, BuildProvenanceV1, CommentJsonV1, DebugPinsConfig,
    DebugPinsController, DebugPinsPlugin, HAssumptionSource, MemoryClipboard, PinCategory,
    PinDescriber, PinDescriberResource, PinDescription, PinKind, PinQuery, PinSpace, RgbaImage,
    export_bundle_zip, generate_comment_id, inspect_zip_entries, is_valid_comment_id,
    redact_save_json, sha256_hex,
};
use engine_ecs::Name;
use engine_input::{
    ActionMap, ActiveInputDevice, GamepadButtonKind, InputBinding, InputPlugin, InputState,
};
use engine_platform::{
    PlatformHookInput, RawInputEvent, WindowEventOutcome, WindowLifecycleEvent,
    apply_window_visibility, dispatch_synthetic_window_input,
};
use engine_render::{
    Camera2d, ExtractedUi, RenderPlugin, RenderSettings, RenderTarget, Renderer, Sprite, UiQuad,
};
#[cfg(feature = "egui_overlay")]
use engine_render::{ExternalTarget, read_texture_rgba8, wgpu};
use glam::{IVec2, UVec2, Vec2};
use serde_json::json;
use winit::event::MouseButton;
use winit::keyboard::KeyCode;

static TEMP_COUNTER: AtomicU64 = AtomicU64::new(1);

fn temp_test_dir(tag: &str) -> PathBuf {
    let n = TEMP_COUNTER.fetch_add(1, Ordering::Relaxed);
    let dir = std::env::temp_dir().join(format!(
        "patina_s1_debug_test_{}_{}_{}",
        tag,
        std::process::id(),
        n
    ));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).expect("create temp test dir");
    dir
}

#[test]
fn sha256_nist_vectors_and_crockford_base32_comment_ids() {
    assert_eq!(
        sha256_hex(b""),
        "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855"
    );
    assert_eq!(
        sha256_hex(b"abc"),
        "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad"
    );
    assert_eq!(
        sha256_hex(b"abcdbcdecdefdefgefghfghighijhijkijkljklmklmnlmnomnopnopq"),
        "248d6a61d20638b8e5c026930c3e6039a33ce45964ff2167f6ecedd419db06c1"
    );
    assert_eq!(format_utc_iso8601(1_796_678_400), "2026-12-07T21:20:00Z");

    let mut seen = std::collections::HashSet::new();
    for _ in 0..256 {
        let id = generate_comment_id(1_796_678_400);
        assert!(is_valid_comment_id(&id), "invalid generated ID: {id}");
        assert!(id.starts_with("DBG-20261207-"));
        assert!(seen.insert(id), "Crockford Base32 ID collided");
    }
    assert!(!is_valid_comment_id("DBG-20261207-0001"));
    assert!(!is_valid_comment_id("DBG-20261207-IIIIII")); // 'I' excluded from Crockford Base32
}

struct BridgeDeckDescriber;
impl PinDescriber for BridgeDeckDescriber {
    fn describe_pin(
        &self,
        _world: &engine_core::World,
        _res: &engine_core::Resources,
        query: &PinQuery,
    ) -> Option<PinDescription> {
        let hit = query.sprite_hit.as_ref()?;
        Some(PinDescription {
            label: format!(
                "bridge_actor ({})",
                hit.name.as_deref().unwrap_or("unnamed")
            ),
            entity_kind: Some("actor".to_owned()),
            tile_coord: Some([9, 4]),
            foot_contact_xy: Some(hit.foot_contact_xy),
            height_h: Some(24.0),
            details: Some("standing on bridge deck H=24".to_owned()),
        })
    }
}

#[test]
fn unproject_2d_letterbox_zoom_reverse_sort_foot_contact_and_h_assumption_invariant() {
    let mut app = App::new(AppConfig::default());
    let mut assets = AssetServer::new("");

    // 16x16 opaque back sprite and 16x16 half-transparent front sprite overlapping at (100, 60).
    let back_img = assets.insert(ImageAsset::solid(16, 16, [220, 60, 60, 255]));
    let mut front_rgba = vec![0u8; 16 * 16 * 4];
    // Left half transparent (alpha=0), right half opaque (alpha=255).
    for y in 0..16 {
        for x in 8..16 {
            let idx = (y * 16 + x) * 4;
            front_rgba[idx..idx + 4].copy_from_slice(&[60, 200, 120, 255]);
        }
    }
    let front_img = assets.insert(ImageAsset {
        width: 16,
        height: 16,
        rgba8: front_rgba,
    });
    app.insert_resource(assets);

    // Spawn both with non-zero Transform.z and YSort::elevation to prove H NEVER reads them!
    let back_entity = app.world.spawn((
        Name("back_prop".to_owned()),
        Sprite::new(back_img),
        Transform::from_xyz(100.0, 60.0, 777.0),
        RenderLayer::ACTORS,
        YSort {
            foot_offset_y: 10.0,
            elevation: 1.0,
            z_bias: 0,
        },
    ));
    let front_entity = app.world.spawn((
        Name("front_actor".to_owned()),
        Sprite::new(front_img),
        Transform::from_xyz(100.0, 60.0, 999.0),
        RenderLayer::ACTORS,
        YSort {
            foot_offset_y: 14.0,
            elevation: 50.0,
            z_bias: 2,
        },
    ));

    // 1280x800 Letterbox for 640x360 logical: scale=2 -> 1280x720 centered -> 40px top/bottom bars!
    let params = Unproject2dParams {
        viewport: ViewportConfig {
            internal_size: UVec2::new(640, 360),
            scaling_mode: ScalingMode::Letterbox,
            ..ViewportConfig::default()
        },
        surface_size: UVec2::new(1280, 800),
        scale_factor: 1.0,
        camera: Camera2d::new(Vec2::new(320.0, 180.0)),
        ..Unproject2dParams::default()
    };

    // 1. Click in top letterbox bar (y = 18 < 40) -> PinSpace::Ui!
    let bar_pin = unproject_2d_pin(
        &app.world,
        &app.resources,
        &params,
        Vec2::new(500.0, 18.0),
        None,
    );
    assert_eq!(bar_pin.pin_space, PinSpace::Ui);
    assert_eq!(bar_pin.plane_xy, None);

    // 2. Click on transparent left half of front_actor: world (104, 68) -> surface (208, 40 + 136 = 176).
    // Alpha check must skip transparent half of `front_actor` and hit `back_prop` underneath!
    let left_hit = unproject_2d_pin(
        &app.world,
        &app.resources,
        &params,
        Vec2::new(208.0, 176.0),
        None,
    );
    assert_eq!(left_hit.pin_space, PinSpace::World2d);
    assert_eq!(left_hit.plane_xy, Some([104.0, 68.0]));
    assert_eq!(left_hit.sprite_hit.as_ref().unwrap().entity, back_entity);
    assert_eq!(left_hit.foot_contact_xy, Some([100.0, 70.0]));
    assert_eq!(
        left_hit.h_assumption, 0.0,
        "H must NEVER read Transform.z or YSort.elevation"
    );
    assert_eq!(left_hit.h_assumption_source, HAssumptionSource::GroundZero);
    assert_eq!(left_hit.world_xyh, Some([104.0, 68.0, 0.0]));

    // 3. Click on opaque right half of front_actor: world (112, 68) -> surface (224, 176).
    // Reverse SpriteSortKey order hits `front_actor` first!
    let right_hit = unproject_2d_pin(
        &app.world,
        &app.resources,
        &params,
        Vec2::new(224.0, 176.0),
        None,
    );
    assert_eq!(right_hit.sprite_hit.as_ref().unwrap().entity, front_entity);
    assert_eq!(right_hit.foot_contact_xy, Some([100.0, 74.0]));
    assert_eq!(right_hit.h_assumption, 0.0);
    assert_eq!(right_hit.h_assumption_source, HAssumptionSource::GroundZero);

    // 4. Register game PinDescriber -> supplies explicit H = 24.0 -> world_xyh = (112, 68+24, 24)!
    app.insert_resource(PinDescriberResource::new(BridgeDeckDescriber));
    let described = unproject_2d_pin(
        &app.world,
        &app.resources,
        &params,
        Vec2::new(224.0, 176.0),
        None,
    );
    assert_eq!(described.h_assumption, 24.0);
    assert_eq!(
        described.h_assumption_source,
        HAssumptionSource::PinDescriber
    );
    assert_eq!(described.world_xyh, Some([112.0, 92.0, 24.0]));
    assert_eq!(described.tile_coord, Some([9, 4]));

    // 5. Integer zoom steps (`zoom_steps = 1` -> `S' = 3` on `S = 2`, `D = 1`).
    let mut zoomed_params = params.clone();
    zoomed_params.zoom_steps = 1;
    zoomed_params.zoom_max_ratio = 2.0;
    let center_zoom_pin = unproject_2d_pin(
        &app.world,
        &app.resources,
        &zoomed_params,
        Vec2::new(640.0, 400.0),
        None,
    );
    assert_eq!(center_zoom_pin.pin_space, PinSpace::World2d);
    assert_eq!(center_zoom_pin.effective_zoom_steps, 1);
    let [zx, zy] = center_zoom_pin.plane_xy.unwrap();
    assert!((zx - 320.0).abs() <= 1.0 && (zy - 180.0).abs() <= 1.0);
}

#[test]
fn f9_window_hook_consumes_clicks_and_focused_note_keys_and_survives_occlusion() {
    let dir = temp_test_dir("hook_pause");
    let clip = MemoryClipboard::new();

    let mut app = App::new(AppConfig::default());
    app.add_event::<WindowLifecycleEvent>();
    app.add_event::<RawInputEvent>();
    app.add_plugin(InputPlugin);
    app.add_plugin(DebugPinsPlugin::new(DebugPinsConfig {
        session_id: "ses-hook-test".to_owned(),
        data_root_override: Some(dir.clone()),
        fallback_surface_size: UVec2::new(1280, 720),
        clipboard: Arc::new(clip),
        ..DebugPinsConfig::default()
    }));

    let fixed_ticks_ran = Arc::new(AtomicU64::new(0));
    let counter_clone = Arc::clone(&fixed_ticks_ran);
    app.add_system(Stage::FixedUpdate, move |_world, _res| {
        counter_clone.fetch_add(1, Ordering::Relaxed);
    });

    // Frame 1: hold KeyW + Gamepad DPadUp while unpaused -> movement active & FixedUpdate ticks.
    assert_eq!(
        dispatch_synthetic_window_input(
            &mut app.resources,
            PlatformHookInput::Key {
                key: KeyCode::KeyW,
                pressed: true,
                repeat: false,
                text: Some("w".to_owned()),
            },
        ),
        WindowEventOutcome::PassThrough
    );
    app.resources
        .get_mut::<InputState>()
        .unwrap()
        .set_binding_state(
            InputBinding::Gamepad(GamepadButtonKind::DPadRight),
            true,
            ActiveInputDevice::Gamepad,
        );
    app.tick_frame_with_dt(Duration::from_millis(20));
    assert_eq!(fixed_ticks_ran.load(Ordering::Relaxed), 1);
    {
        let map = app.resources.get::<ActionMap>().unwrap();
        let inp = app.resources.get::<InputState>().unwrap();
        assert!(inp.action_pressed(map, "up"));
        assert!(inp.action_pressed(map, "right"));
    }

    // Press F9 -> consumed ahead of send_event, emits FocusChanged(false), pauses Time!
    assert_eq!(
        dispatch_synthetic_window_input(
            &mut app.resources,
            PlatformHookInput::Key {
                key: KeyCode::F9,
                pressed: true,
                repeat: false,
                text: None,
            },
        ),
        WindowEventOutcome::ConsumeAndReleaseFocus
    );
    assert!(DebugPause::is_active(&app.resources));
    assert!(app.resources.get::<Time>().unwrap().is_paused());

    app.tick_frame_with_dt(Duration::from_millis(20));
    assert_eq!(
        fixed_ticks_ran.load(Ordering::Relaxed),
        1,
        "FixedUpdate must stay frozen while DebugPause is active"
    );
    {
        let map = app.resources.get::<ActionMap>().unwrap();
        let inp = app.resources.get::<InputState>().unwrap();
        assert!(
            !inp.action_pressed(map, "up"),
            "held KeyW must release on pause"
        );
        assert!(
            !inp.action_pressed(map, "right"),
            "held gamepad binding must release on pause"
        );
    }

    // Simulate alt-tab out & back (`Occluded(true)` -> `Occluded(false)`): must stay paused!
    apply_window_visibility(&mut app.resources, false);
    apply_window_visibility(&mut app.resources, true);
    assert!(DebugPause::is_active(&app.resources));
    assert!(app.resources.get::<Time>().unwrap().is_paused());

    // Click world & type WASD/Enter into focused note field while paused:
    let ctrl = app.resources.get::<DebugPinsController>().unwrap().clone();
    ctrl.set_note_focused(true);

    for ev in [
        PlatformHookInput::CursorMoved {
            position: Vec2::new(640.0, 360.0),
        },
        PlatformHookInput::MouseButton {
            button: MouseButton::Left,
            pressed: true,
        },
        PlatformHookInput::MouseButton {
            button: MouseButton::Left,
            pressed: false,
        },
        PlatformHookInput::Key {
            key: KeyCode::KeyW,
            pressed: true,
            repeat: false,
            text: Some("w".to_owned()),
        },
        PlatformHookInput::Key {
            key: KeyCode::KeyE,
            pressed: true,
            repeat: false,
            text: Some("e".to_owned()),
        },
        PlatformHookInput::TextCommit(" shadow gap".to_owned()),
    ] {
        assert_eq!(
            dispatch_synthetic_window_input(&mut app.resources, ev),
            WindowEventOutcome::Consume
        );
    }

    app.tick_frame_with_dt(Duration::from_millis(20));
    assert_eq!(fixed_ticks_ran.load(Ordering::Relaxed), 1);
    {
        let inp = app.resources.get::<InputState>().unwrap();
        assert!(!inp.key_pressed(KeyCode::KeyW));
        assert!(!inp.key_pressed(KeyCode::KeyE));
    }
    assert_eq!(ctrl.note(), "we shadow gap");

    // Press F9 to resume -> FixedUpdate ticks again and keys remain unlatched!
    assert_eq!(
        dispatch_synthetic_window_input(
            &mut app.resources,
            PlatformHookInput::Key {
                key: KeyCode::F9,
                pressed: true,
                repeat: false,
                text: None,
            },
        ),
        WindowEventOutcome::ConsumeAndReleaseFocus
    );
    assert!(!DebugPause::is_active(&app.resources));
    app.tick_frame_with_dt(Duration::from_millis(20));
    assert_eq!(fixed_ticks_ran.load(Ordering::Relaxed), 2);
    assert!(
        !app.resources
            .get::<InputState>()
            .unwrap()
            .key_pressed(KeyCode::KeyW)
    );

    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn zip_export_privacy_test_enforces_strict_allow_list_and_blocks_secrets() {
    let dir = temp_test_dir("zip_privacy");
    let clip = MemoryClipboard::new();

    let mut app = App::new(AppConfig::default());
    app.world.spawn((Camera2d::new(Vec2::new(320.0, 180.0)),));
    let ctrl = DebugPinsController::new(DebugPinsConfig {
        session_id: "ses-privacy".to_owned(),
        data_root_override: Some(dir.clone()),
        fallback_surface_size: UVec2::new(640, 360),
        build: BuildProvenanceV1 {
            engine_git_sha: "f832c5c7".to_owned(),
            game_git_sha: "95fb2c7c".to_owned(),
            git_dirty: false,
            build_profile: "debug".to_owned(),
        },
        clipboard: Arc::new(clip.clone()),
        ..DebugPinsConfig::default()
    });

    let session_dir = ctrl.session_dir();
    std::fs::create_dir_all(&session_dir).unwrap();

    // 1. Test `redact_save_json` strips secret/token keys while keeping allow-listed visual/game keys.
    let raw_save = json!({
        "player-look": "warden_a",
        "render-density": "Auto",
        "auth_token": "MASTER_TOKEN_DO_NOT_LEAK_999",
        "hub_bearer_secret": "BEARER_LEAK_888",
        "unlisted_account_email": "private@example.com",
    });
    let redacted = redact_save_json(&raw_save, &["player-look", "render-density", "auth_token"]);
    assert_eq!(
        redacted,
        json!({
            "player-look": "warden_a",
            "render-density": "Auto",
        }),
        "even if caller mistakenly listed `auth_token`, forbidden substring filter must drop it"
    );
    std::fs::write(
        session_dir.join("starting_save_redacted.json"),
        serde_json::to_vec_pretty(&redacted).unwrap(),
    )
    .unwrap();
    std::fs::write(
        session_dir.join("session_journal.jsonl"),
        b"{\"kind\":\"header\",\"seed\":42}\n{\"kind\":\"tick\",\"tick\":1}\n",
    )
    .unwrap();

    // 2. Plant decoy secret files inside `session_dir`!
    std::fs::write(
        session_dir.join(".env"),
        b"COLLAB_HUB_TOKEN=TOP_SECRET_ENV_VALUE_111\n",
    )
    .unwrap();
    std::fs::write(
        session_dir.join("hub.json"),
        b"{\"bearer_token\":\"TOP_SECRET_HUB_JSON_222\"}",
    )
    .unwrap();

    ctrl.set_clean_frame(RgbaImage::solid(640, 360, [32, 48, 64, 255]));
    ctrl.set_point_pin(Vec2::new(320.0, 180.0));
    ctrl.set_category(PinCategory::Camera);
    ctrl.set_note("Camera snap test pin");

    let saved = ctrl.save_current_pin(&app.world, &app.resources).unwrap();
    assert!(is_valid_comment_id(&saved.comment_id));
    assert_eq!(clip.get_text().as_deref(), Some(saved.comment_id.as_str()));
    assert!(saved.comment.local_resolution_only);

    // Must-Fix 4: `session_journal.jsonl` and `starting_save_redacted.json` are referenced by
    // byte-length + SHA-256 in `comment.json` WITHOUT duplicating them into `comments/<DBG-ID>/`!
    assert!(!saved.comment_dir.join("session_journal.jsonl").exists());
    assert!(
        !saved
            .comment_dir
            .join("starting_save_redacted.json")
            .exists()
    );
    let snapshotted_journal =
        b"{\"kind\":\"header\",\"seed\":42}\n{\"kind\":\"tick\",\"tick\":1}\n";

    // Append post-pin ticks to `session_dir/session_journal.jsonl` BEFORE exporting `.zip`:
    // `export_pin_zip` must slice strictly `0..bytes` matching the pin's SHA-256!
    {
        use std::io::Write;
        let mut f = std::fs::OpenOptions::new()
            .append(true)
            .open(session_dir.join("session_journal.jsonl"))
            .unwrap();
        f.write_all(b"{\"kind\":\"tick\",\"tick\":999}\n").unwrap();
    }

    // Plant more decoy secret files directly inside `saved.comment_dir`!
    std::fs::write(
        saved.comment_dir.join(".env"),
        b"SECRET_IN_COMMENT_DIR=LEAK_333",
    )
    .unwrap();
    std::fs::write(
        saved.comment_dir.join("credentials.json"),
        b"{\"password\":\"LEAK_444\"}",
    )
    .unwrap();
    std::fs::write(
        saved.comment_dir.join("raw_unredacted_save.json"),
        b"{\"cookie\":\"LEAK_555\"}",
    )
    .unwrap();

    let zip_receipt = ctrl.export_pin_zip(&saved.comment_id).unwrap();
    let zip_bytes = std::fs::read(&zip_receipt.zip_path).unwrap();
    let entries = inspect_zip_entries(&zip_bytes).unwrap();
    let entry_names: Vec<&str> = entries.iter().map(|(n, _)| n.as_str()).collect();
    assert_eq!(
        entry_names,
        vec![
            "comment.json",
            "frame_clean.png",
            "frame_annotated.png",
            "session_journal.jsonl",
            "starting_save_redacted.json",
        ]
    );
    let exported_journal = &entries
        .iter()
        .find(|(n, _)| n == "session_journal.jsonl")
        .unwrap()
        .1;
    assert_eq!(
        exported_journal.as_slice(),
        &snapshotted_journal[..],
        "exported zip must slice session_journal.jsonl up to the exact byte length at pin save"
    );
    for (name, payload) in &entries {
        assert!(ALLOWED_BUNDLE_FILENAMES.contains(&name.as_str()));
        let as_lossy = String::from_utf8_lossy(payload);
        for forbidden in [
            "MASTER_TOKEN_DO_NOT_LEAK_999",
            "BEARER_LEAK_888",
            "private@example.com",
            "TOP_SECRET_ENV_VALUE_111",
            "TOP_SECRET_HUB_JSON_222",
            "LEAK_333",
            "LEAK_444",
            "LEAK_555",
        ] {
            assert!(
                !as_lossy.contains(forbidden),
                "secret `{forbidden}` leaked into zip entry `{name}`"
            );
        }
    }
    let raw_zip_lossy = String::from_utf8_lossy(&zip_bytes);
    for forbidden_filename in [
        ".env",
        "hub.json",
        "credentials.json",
        "raw_unredacted_save.json",
    ] {
        assert!(
            !raw_zip_lossy.contains(forbidden_filename),
            "forbidden filename `{forbidden_filename}` appeared in zip bytes"
        );
    }

    // 3. Injecting an unapproved field into `comment.json` MUST be rejected by `export_bundle_zip`!
    let mut tampered: serde_json::Value =
        serde_json::from_slice(&std::fs::read(saved.comment_dir.join("comment.json")).unwrap())
            .unwrap();
    tampered
        .as_object_mut()
        .unwrap()
        .insert("unapproved_extra_field".to_owned(), json!("leak"));
    std::fs::write(
        saved.comment_dir.join("comment.json"),
        serde_json::to_vec(&tampered).unwrap(),
    )
    .unwrap();

    let bad_zip = dir.join("tampered.zip");
    let err = export_bundle_zip(&saved.comment_dir, Some(&session_dir), &bad_zip)
        .expect_err("unknown field in comment.json must be rejected");
    assert!(
        err.contains("allow-list") || err.contains("unknown field"),
        "unexpected error: {err}"
    );

    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn headless_gpu_s1_pause_clean_external_capture_without_overlay_and_bundle_export() {
    let dir = temp_test_dir("gpu_lavapipe");
    let clip = MemoryClipboard::new();
    let win_size = UVec2::new(640, 360);

    let mut app = App::new(AppConfig {
        viewport: ViewportConfig {
            internal_size: win_size,
            scaling_mode: ScalingMode::Letterbox,
            clear_color: Color::from_rgba8(24, 30, 44, 255),
            ..ViewportConfig::default()
        },
        ..AppConfig::default()
    });
    app.add_event::<WindowLifecycleEvent>();
    app.add_event::<RawInputEvent>();

    let mut assets = AssetServer::new("");
    // Bright crimson 32x32 sprite centered at (200, 180) + gold UI HUD bar at bottom-left.
    let sprite_img = assets.insert(ImageAsset::solid(32, 32, [230, 55, 65, 255]));
    let ui_white = assets.insert(ImageAsset::solid(1, 1, [255, 255, 255, 255]));
    app.insert_resource(assets);

    app.world.spawn((Camera2d::new(Vec2::new(320.0, 180.0)),));
    app.world.spawn((
        Name("canal_lantern".to_owned()),
        Sprite::new(sprite_img).with_pivot(Vec2::new(16.0, 32.0)),
        Transform::from_xyz(200.0, 196.0, 0.0),
        RenderLayer::ACTORS,
        YSort {
            foot_offset_y: 0.0,
            elevation: 0.0,
            z_bias: 0,
        },
    ));

    app.add_plugin(InputPlugin);
    app.add_plugin(RenderPlugin {
        settings: RenderSettings {
            present_to_window: false,
            ..RenderSettings::default()
        },
    });

    // Push a retained pixel-art `Ui` HUD bar in `Extract` so we verify `S1`'s window-size
    // `render_to_external` captures both `World2d` AND `Ui` while omitting `DebugOverlay`!
    let ui_tex = ui_white;
    app.add_extract_system(move |_world, _res, render_world| {
        render_world.insert(ExtractedUi {
            scale: Some(1),
            quads: vec![UiQuad {
                position: IVec2::new(16, 320),
                size: UVec2::new(120, 24),
                image: ui_tex.clone(),
                source: None,
                tint: Color::from_rgba8(240, 200, 70, 255),
                flip_x: false,
                flip_y: false,
            }],
        });
    });

    app.add_plugin(DebugPinsPlugin::new(DebugPinsConfig {
        session_id: "ses-gpu-e2e".to_owned(),
        data_root_override: Some(dir.clone()),
        fallback_surface_size: win_size,
        build: BuildProvenanceV1 {
            engine_git_sha: "f832c5c7".to_owned(),
            game_git_sha: "test_harness".to_owned(),
            git_dirty: false,
            build_profile: "debug".to_owned(),
        },
        clipboard: Arc::new(clip.clone()),
        ..DebugPinsConfig::default()
    }));

    // Frame 1: initialize headless `Renderer` (Lavapipe Vulkan / software GL).
    app.tick_frame_with_dt(Duration::from_millis(16));
    // GPU checks are requested when `PATINA_EXPECT_GPU_BACKEND` is present or `ENGINE_GPU_TESTS`
    // is `1`/`true` (any case, as the GPU crates' build scripts read it): then a missing Renderer
    // or the wrong backend fails. Unrequested, the GPU half still runs when the host has an
    // adapter, and is skipped when it has none.
    let expected = std::env::var_os("PATINA_EXPECT_GPU_BACKEND").map(|raw| {
        let raw = raw.into_string().unwrap_or_else(|raw| {
            panic!("PATINA_EXPECT_GPU_BACKEND={raw:?} is not UTF-8; name vulkan or gl")
        });
        let name = raw.trim().to_ascii_lowercase();
        assert!(
            !name.is_empty(),
            "PATINA_EXPECT_GPU_BACKEND={raw:?} is set but blank; name vulkan or gl"
        );
        name
    });
    let gpu_tests = std::env::var("ENGINE_GPU_TESTS").ok();
    let requested = expected.is_some()
        || gpu_tests
            .as_deref()
            .is_some_and(|v| v == "1" || v.eq_ignore_ascii_case("true"));
    let want = expected.clone().or_else(|| {
        std::env::var("WGPU_BACKEND")
            .ok()
            .map(|v| v.trim().to_ascii_lowercase())
            .filter(|v| !v.is_empty())
    });
    let Some(backend) = app
        .render_resources
        .get::<Renderer>()
        .map(|r| r.gpu().backend())
    else {
        assert!(
            !requested,
            "GPU checks requested (PATINA_EXPECT_GPU_BACKEND={expected:?}, \
             ENGINE_GPU_TESTS={gpu_tests:?}): expected a {:?} adapter but the headless \
             Renderer failed to initialize (no adapter); see the engine_render log above",
            want.as_deref().unwrap_or("vulkan or gl")
        );
        eprintln!("skipped: no GPU adapter");
        eprintln!(
            "  GPU checks not requested: set PATINA_EXPECT_GPU_BACKEND or ENGINE_GPU_TESTS=1 to require one"
        );
        let _ = std::fs::remove_dir_all(&dir);
        return;
    };
    if requested {
        let want = want.unwrap_or_else(|| {
            panic!(
                "GPU checks requested (ENGINE_GPU_TESTS={gpu_tests:?}) but no backend is named: \
                 set PATINA_EXPECT_GPU_BACKEND and WGPU_BACKEND to vulkan or gl (got {backend:?})"
            )
        });
        assert!(
            backend.to_str().eq_ignore_ascii_case(&want),
            "GPU checks expected backend {want:?} but the headless Renderer is on {backend:?}; \
             set PATINA_EXPECT_GPU_BACKEND and WGPU_BACKEND to the same backend, exactly vulkan or gl"
        );
    }

    // Trigger `F9` pause -> next frame captures `frame_clean` via `render_to_external` (without overlay).
    dispatch_synthetic_window_input(
        &mut app.resources,
        PlatformHookInput::Key {
            key: KeyCode::F9,
            pressed: true,
            repeat: false,
            text: None,
        },
    );
    app.tick_frame_with_dt(Duration::from_millis(16));

    let ctrl = app.resources.get::<DebugPinsController>().unwrap().clone();
    assert!(ctrl.has_clean_frame());
    assert_eq!(ctrl.clean_capture_count(), 1);

    // Must-Fix 1: Advance 12 more consecutive paused frames -> `render_to_external` clean capture
    // must NOT re-run (`clean_capture_count() == 1` and `is_capture_pending() == false`)!
    for _ in 0..12 {
        app.tick_frame_with_dt(Duration::from_millis(16));
    }
    assert_eq!(
        ctrl.clean_capture_count(),
        1,
        "render_to_external clean capture must run strictly once across N paused frames"
    );
    assert!(
        !app.resources
            .get::<DebugPause>()
            .unwrap()
            .is_capture_pending(),
        "capture_pending must be cleared once clean frame is captured"
    );

    let clean = ctrl
        .clean_frame()
        .expect("clean window-size frame must be captured on pause");
    assert_eq!((clean.width, clean.height), (640, 360));

    // Verify sprite pixel at (200, 180) AND UI HUD bar pixel at (40, 330) are present in `clean`,
    // while top-right overlay panel area (580, 30) is pure clear background `(24, 30, 44, 255)`!
    assert_eq!(clean.pixel(200, 180), Some([230, 55, 65, 255]));
    assert_eq!(clean.pixel(40, 330), Some([240, 200, 70, 255]));
    assert_eq!(
        clean.pixel(580, 30),
        Some([24, 30, 44, 255]),
        "render_to_external clean capture must exclude DebugOverlay chrome"
    );

    // When `egui_overlay` is enabled, also verify `render_to_external_with_overlay` DOES draw
    // the `EguiDebugOverlayPass` HUD panel in the top-right corner!
    #[cfg(feature = "egui_overlay")]
    {
        let overlay_rgba = {
            let renderer = app.render_resources.get_mut::<Renderer>().unwrap();
            assert!(renderer.has_overlay_pass());
            let tex = renderer
                .gpu()
                .device
                .create_texture(&wgpu::TextureDescriptor {
                    label: Some("overlay_verify_target"),
                    size: wgpu::Extent3d {
                        width: win_size.x,
                        height: win_size.y,
                        depth_or_array_layers: 1,
                    },
                    mip_level_count: 1,
                    sample_count: 1,
                    dimension: wgpu::TextureDimension::D2,
                    format: wgpu::TextureFormat::Rgba8Unorm,
                    usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::COPY_SRC,
                    view_formats: &[],
                });
            let ext = ExternalTarget {
                view: tex.create_view(&wgpu::TextureViewDescriptor::default()),
                size: win_size,
                format: wgpu::TextureFormat::Rgba8Unorm,
            };
            renderer.render_to_external_with_overlay(&app.render_world, &app.resources, &ext);
            let bytes = read_texture_rgba8(renderer.gpu(), &tex).unwrap();
            RgbaImage::from_raw(win_size.x, win_size.y, bytes).unwrap()
        };
        assert!(
            overlay_rgba.rgba8 != clean.rgba8,
            "OverlayPass must draw visible egui HUD pixels when overlay phase is included"
        );
    }

    // Click on the sprite at (200, 180), type a note, and trigger Ctrl+Enter save + .zip export!
    ctrl.set_note_focused(true);
    for ev in [
        PlatformHookInput::CursorMoved {
            position: Vec2::new(200.0, 180.0),
        },
        PlatformHookInput::MouseButton {
            button: MouseButton::Left,
            pressed: true,
        },
        PlatformHookInput::MouseButton {
            button: MouseButton::Left,
            pressed: false,
        },
        PlatformHookInput::TextCommit("Lantern pivot check".to_owned()),
    ] {
        assert_eq!(
            dispatch_synthetic_window_input(&mut app.resources, ev),
            WindowEventOutcome::Consume
        );
    }
    ctrl.request_export_latest_zip();
    let _ = app.render_resources.insert(RenderTarget::Surface);
    app.tick_frame_with_dt(Duration::from_millis(16));

    let receipts = ctrl.saved_receipts();
    assert_eq!(receipts.len(), 1);
    let saved = &receipts[0];
    assert_eq!(clip.get_text().as_deref(), Some(saved.comment_id.as_str()));

    let disk_comment: CommentJsonV1 =
        serde_json::from_slice(&std::fs::read(saved.comment_dir.join("comment.json")).unwrap())
            .unwrap();
    assert_eq!(disk_comment.pin_space, PinSpace::World2d);
    assert_eq!(disk_comment.pin.kind, PinKind::Point);
    assert_eq!(disk_comment.pin.plane_xy, Some([200.0, 180.0]));
    assert_eq!(disk_comment.pin.foot_contact_xy, Some([200.0, 196.0]));
    assert_eq!(disk_comment.pin.h_assumption, 0.0);
    assert_eq!(disk_comment.note, "Lantern pivot check");

    let clean_on_disk =
        RgbaImage::decode_png(&std::fs::read(saved.comment_dir.join("frame_clean.png")).unwrap())
            .unwrap();
    let annotated_on_disk = RgbaImage::decode_png(
        &std::fs::read(saved.comment_dir.join("frame_annotated.png")).unwrap(),
    )
    .unwrap();
    assert_eq!(clean_on_disk, clean);
    assert_ne!(
        annotated_on_disk, clean_on_disk,
        "annotated PNG must contain crosshair, hit AABB, and badge"
    );

    let zips = ctrl.exported_zips();
    assert_eq!(zips.len(), 1);
    let zip_entries = inspect_zip_entries(&std::fs::read(&zips[0].zip_path).unwrap()).unwrap();
    assert_eq!(zip_entries.len(), 3); // comment.json, frame_clean.png, frame_annotated.png

    // Unpause, run 2 unpaused frames, then pause a second time across 6 paused frames ->
    // `clean_capture_count()` must advance strictly from 1 to 2!
    dispatch_synthetic_window_input(
        &mut app.resources,
        PlatformHookInput::Key {
            key: KeyCode::F9,
            pressed: true,
            repeat: false,
            text: None,
        },
    );
    assert!(!ctrl.has_clean_frame());
    app.tick_frame_with_dt(Duration::from_millis(16));
    app.tick_frame_with_dt(Duration::from_millis(16));
    assert_eq!(ctrl.clean_capture_count(), 1);

    dispatch_synthetic_window_input(
        &mut app.resources,
        PlatformHookInput::Key {
            key: KeyCode::F9,
            pressed: true,
            repeat: false,
            text: None,
        },
    );
    for _ in 0..6 {
        app.tick_frame_with_dt(Duration::from_millis(16));
    }
    assert!(ctrl.has_clean_frame());
    assert_eq!(ctrl.clean_capture_count(), 2);

    let _ = std::fs::remove_dir_all(&dir);
}
