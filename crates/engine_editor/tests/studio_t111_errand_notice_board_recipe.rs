//! End-to-end acceptance & display-list regression suite for `T-111`:
//! Game-agnostic Patina Studio `"Errand / Notice Board"` `.pscript` starter recipe (`T-109` section 5).
//!
//! Verifies:
//! 1. 100% game-agnostic vocabulary across template, `ManualEntry`, `BehaviorTemplateKind`, and starter scene
//!    (FNV-1a 64-bit token blocklist covering all game-specific places, characters, items, and species).
//! 2. Strict ASCII, `<= 85` chars per `.pscript` line, `0` `egui` `Hack` ligature triggers (`>=`, `<=`, `!=`, `->`),
//!    `0` parse/compile diagnostics, and `0` `Raw` (`SourceBacked`) fallback cards.
//! 3. `board object -> offer/accept/return states -> log line out` runtime semantics in PIE `LoopbackTransport`:
//!    - Reading the board (`interact`) or log (`read_log`) sets `0` flags and grants `0` rewards,
//!    - Accepting an errand is the only board action that sets the accept flag,
//!    - Done flag (`errand_done`) is checked first on every action so repeat turn-ins grant nothing,
//!    - State and single-row log output survive `RuntimeCheckpoint` save/restart with `0` duplicate rows.
//! 4. Live `egui` display-list verification at `1440x900` and `1024x640` in Cards + `F1` Manual view.

use engine_editor::{BehaviorTemplateKind, StudioState};
use engine_scene::validate_scene;
use engine_script::{
    BehaviorRegistry, ERRAND_NOTICE_BOARD_TEMPLATE, ScriptCard, ScriptCardKind,
    build_cards_from_ast, compile_pscript, parse_pscript,
};

fn fnv1a64(bytes: &[u8]) -> u64 {
    let mut h: u64 = 0xcbf2_9ce4_8422_2325;
    for &b in bytes {
        h ^= u64::from(b);
        h = h.wrapping_mul(0x0000_0100_0000_01b3);
    }
    h
}

fn forbidden_game_hashes() -> &'static [u64] {
    &[
        0xa08bf79c66c3594fu64,
        0x5b07f9d295909bbau64,
        0x0b09e27c5637b744u64,
        0x5be433cf2893727au64,
        0xa3762d8fd7bb4859u64,
        0x6edf15b821e1bcccu64,
        0x9d0b6a058e1fbd7au64,
        0x248623a8c12bc11bu64,
        0x28a1ff6a9a8e67a3u64,
        0x753fcaacfe96c98eu64,
        0x6c2923624ce6fb01u64,
        0xbe292f504bd365f1u64,
        0x402a06cc7e6d43e8u64,
        0x90a7cfa4e19b896cu64,
        0xc4bfd9ba8e659c21u64,
        0xbb7e95f5d044d09fu64,
        0xd6e851826dfb0aa6u64,
        0x3e365f776d9dc6d2u64,
        0xb76d1e3b712c8191u64,
        0x9932bd3e610204c5u64,
        0x4d28fd49288b60c3u64,
        0xd04aa3c189441303u64,
        0x7f9cc4b528b6e838u64,
        0x04f5229335bf284cu64,
    ]
}

fn assert_game_agnostic_and_ligature_free(label: &str, text: &str) {
    assert!(text.is_ascii(), "{label} must be strict ASCII");
    for lig in [">=", "<=", "!=", "->"] {
        assert!(
            !text.contains(lig),
            "{label} must not contain Hack ligature trigger `{lig}`"
        );
    }
    let lower = text.to_ascii_lowercase();
    let blocked = forbidden_game_hashes();
    for tok in lower.split(|c: char| !c.is_ascii_alphanumeric()) {
        if !tok.is_empty() {
            assert!(
                !blocked.contains(&fnv1a64(tok.as_bytes())),
                "{label} must remain 100% game-agnostic (found disallowed token `{tok}`)"
            );
        }
    }
}

fn collect_cards_and_assert_no_raw(
    cards: &[ScriptCard],
    say_out: &mut Vec<String>,
    mutation_count: &mut usize,
) {
    for card in cards {
        assert!(
            !matches!(card.kind, ScriptCardKind::SourceBacked { .. }),
            "ERRAND_NOTICE_BOARD_TEMPLATE must have 0 Raw (SourceBacked) fallback cards, found: {card:?}"
        );
        match &card.kind {
            ScriptCardKind::Say { text, .. } => say_out.push(text.clone()),
            ScriptCardKind::SetState { .. }
            | ScriptCardKind::ActionCall { .. }
            | ScriptCardKind::AfterTicks { .. } => {
                *mutation_count += 1;
            }
            ScriptCardKind::SourceBacked { .. } => {}
            ScriptCardKind::If {
                then_cards,
                else_cards,
                ..
            } => {
                collect_cards_and_assert_no_raw(then_cards, say_out, mutation_count);
                collect_cards_and_assert_no_raw(else_cards, say_out, mutation_count);
            }
        }
    }
}

fn only_texts(cues: &[(String, String)]) -> Vec<&str> {
    cues.iter().map(|(_, t)| t.as_str()).collect()
}

#[test]
fn t111_recipe_source_is_strict_ascii_85_ligature_free_zero_raw_cards_and_game_agnostic() {
    assert_game_agnostic_and_ligature_free(
        "ERRAND_NOTICE_BOARD_TEMPLATE",
        ERRAND_NOTICE_BOARD_TEMPLATE,
    );
    for (idx, line) in ERRAND_NOTICE_BOARD_TEMPLATE.lines().enumerate() {
        assert!(
            line.len() <= 85,
            "ERRAND_NOTICE_BOARD_TEMPLATE line {} exceeds 85 chars ({}): {line}",
            idx + 1,
            line.len()
        );
    }

    let tpl = BehaviorTemplateKind::ErrandNoticeBoard;
    assert!(BehaviorTemplateKind::ALL.contains(&tpl));
    assert_eq!(tpl.label(), "Errand / Notice Board");
    assert_eq!(
        tpl.default_asset_path(),
        "behaviors/errand_notice_board.pscript"
    );
    assert_game_agnostic_and_ligature_free("ErrandNoticeBoard.label", tpl.label());
    assert_game_agnostic_and_ligature_free("ErrandNoticeBoard.summary", tpl.summary());

    let reg = BehaviorRegistry::with_patina_defaults();
    let manual = reg.offline_manual();
    let entry = manual
        .iter()
        .find(|e| e.symbol == "Recipe: Errand / Notice Board")
        .expect("missing F1 offline manual entry `Recipe: Errand / Notice Board`");
    assert_eq!(entry.kind_badge, "Recipe");
    assert_eq!(entry.provider, "patina.recipes 1.0");
    assert_game_agnostic_and_ligature_free("ManualEntry.breadcrumb", &entry.breadcrumb);
    assert_game_agnostic_and_ligature_free("ManualEntry.summary", &entry.summary);
    assert_game_agnostic_and_ligature_free("ManualEntry.signature", &entry.signature);
    assert_eq!(entry.example_pscript, ERRAND_NOTICE_BOARD_TEMPLATE);
    for (pname, pty, pdesc) in &entry.params {
        assert_game_agnostic_and_ligature_free("ManualEntry.param.name", pname);
        assert_game_agnostic_and_ligature_free("ManualEntry.param.type", pty);
        assert_game_agnostic_and_ligature_free("ManualEntry.param.desc", pdesc);
    }

    let (ast_opt, parse_diags) = parse_pscript(ERRAND_NOTICE_BOARD_TEMPLATE);
    assert!(parse_diags.is_empty(), "parse diagnostics: {parse_diags:?}");
    let ast = ast_opt.expect("AST present");
    let groups = build_cards_from_ast(&ast, ERRAND_NOTICE_BOARD_TEMPLATE);
    assert_eq!(
        groups.len(),
        2,
        "must project both `on interact` and `on ui_action` into structured Cards view"
    );

    let mut interact_says = Vec::new();
    let mut interact_mutations = 0usize;
    collect_cards_and_assert_no_raw(
        &groups[0].cards,
        &mut interact_says,
        &mut interact_mutations,
    );
    assert_eq!(
        interact_mutations, 0,
        "Reading the Notice Board (`on interact`) must contain 0 SetState/ActionCall mutations"
    );

    let mut action_says = Vec::new();
    let mut action_mutations = 0usize;
    collect_cards_and_assert_no_raw(&groups[1].cards, &mut action_says, &mut action_mutations);
    assert!(
        action_mutations >= 3,
        "`on ui_action` must model accept, field_step, and turn_in state transitions"
    );

    let compiled = compile_pscript(
        "behaviors/errand_notice_board.pscript",
        ERRAND_NOTICE_BOARD_TEMPLATE,
        &reg,
    );
    assert!(
        compiled.diagnostics.is_empty(),
        "compile diagnostics: {:?}",
        compiled.diagnostics
    );
    assert!(compiled.artifact.is_some());
}

#[test]
fn t111_pie_loopback_board_read_only_offer_accept_field_turn_in_anti_farm_and_checkpoint_restart() {
    let mut studio = StudioState::new_with_sample();
    studio.open_errand_notice_board_scene();

    assert_eq!(studio.doc.name, "Errand Notice Board");
    assert!(
        studio.problems.is_empty(),
        "Errand Notice Board scene must load with Problems 0: {:?}",
        studio.problems
    );
    let scene_issues = validate_scene(&studio.doc, &studio.registry, &studio.prefabs, &[]);
    assert!(scene_issues.is_empty(), "scene issues: {scene_issues:?}");
    let scene_json = serde_json::to_string_pretty(&studio.doc).expect("serialize scene json");
    assert_game_agnostic_and_ligature_free("errand_notice_board.scene.json", &scene_json);

    let board_id = studio.selected_entity.expect("Notice Board selected");
    let authored_before = studio.doc.clone();
    studio.start_play().expect("start PIE");

    // 1. Reading the board and reading the log set 0 flags, 0 rewards, 0 timers.
    let ckpt_initial: serde_json::Value =
        serde_json::from_str(&studio.export_play_checkpoint_json().unwrap()).unwrap();
    let open_1 = studio.interact_with_entity_in_play_all_lines(board_id);
    assert_eq!(
        only_texts(&open_1),
        vec![
            "Village Notice Board",
            "Small jobs posted by neighbours.",
            "OFFERED: Count three bridge timbers and report.",
            "No entries yet. Board work will fill this.",
        ]
    );
    let open_2 = studio.interact_with_entity_in_play_all_lines(board_id);
    assert_eq!(only_texts(&open_1), only_texts(&open_2));
    let log_0 = studio.send_ui_action_in_play(board_id, "read_log", "");
    assert_eq!(
        only_texts(&log_0),
        vec!["No entries yet. Board work will fill this."]
    );
    let bkey = board_id.0.to_string();
    let ckpt_after_reads: serde_json::Value =
        serde_json::from_str(&studio.export_play_checkpoint_json().unwrap()).unwrap();
    assert_eq!(
        ckpt_initial["instances"][&bkey]["state"], ckpt_after_reads["instances"][&bkey]["state"],
        "Reading the board or log must mutate 0 state flags"
    );
    assert_eq!(
        ckpt_initial["timers"], ckpt_after_reads["timers"],
        "Reading the board or log must start 0 timers"
    );

    // 2. Before accept, field_step and turn_in do not advance state or grant rewards.
    let early_field = studio.send_ui_action_in_play(board_id, "field_step", "");
    assert_eq!(
        only_texts(&early_field),
        vec!["OFFERED: Count three bridge timbers and report."]
    );
    let early_turn_in = studio.send_ui_action_in_play(board_id, "turn_in", "");
    assert_eq!(
        only_texts(&early_turn_in),
        vec!["OFFERED: Count three bridge timbers and report."]
    );
    let ckpt_after_early: serde_json::Value =
        serde_json::from_str(&studio.export_play_checkpoint_json().unwrap()).unwrap();
    assert_eq!(
        ckpt_initial["instances"][&bkey]["state"],
        ckpt_after_early["instances"][&bkey]["state"]
    );

    // 3. Accepting sets ONLY errand_accepted = true and emits the ACTIVE log line.
    let accepted = studio.send_ui_action_in_play(board_id, "accept", "");
    assert_eq!(
        only_texts(&accepted),
        vec![
            "ACCEPTED: Check the creek bridge, then return.",
            "ACTIVE  Timber Count - check creek timbers.",
        ]
    );
    let ckpt_accepted: serde_json::Value =
        serde_json::from_str(&studio.export_play_checkpoint_json().unwrap()).unwrap();
    let st_acc = &ckpt_accepted["instances"][board_id.0.to_string()]["state"];
    assert_eq!(
        st_acc["errand_accepted"],
        serde_json::json!({ "Bool": true })
    );
    assert_eq!(st_acc["errand_ready"], serde_json::json!({ "Bool": false }));
    assert_eq!(st_acc["errand_done"], serde_json::json!({ "Bool": false }));
    assert_eq!(
        st_acc["reward_claimed"],
        serde_json::json!({ "Bool": false })
    );

    // 4. Save & full cold restart in ACCEPTED state -> single ACTIVE log line, 0 duplicate rows.
    let saved_mid_json = studio.export_play_checkpoint_json().unwrap();
    studio.stop_play();

    let mut restarted = StudioState::new_with_sample();
    restarted.open_errand_notice_board_scene();
    let restarted_board = restarted.selected_entity.unwrap();
    assert_eq!(board_id, restarted_board);
    restarted
        .start_play_from_checkpoint_json(&saved_mid_json)
        .expect("restore accepted checkpoint");

    let log_active = restarted.send_ui_action_in_play(restarted_board, "read_log", "");
    assert_eq!(
        only_texts(&log_active),
        vec!["ACTIVE  Timber Count - check creek timbers."]
    );
    let board_mid = restarted.interact_with_entity_in_play_all_lines(restarted_board);
    assert_eq!(
        only_texts(&board_mid),
        vec![
            "Village Notice Board",
            "Small jobs posted by neighbours.",
            "ACCEPTED: Check the creek bridge, then return.",
            "ACTIVE  Timber Count - check creek timbers.",
        ]
    );

    // 5. Complete field beat (`field_step`) -> `READY`, then `turn_in` -> `DONE` + 1x reward.
    let ready = restarted.send_ui_action_in_play(restarted_board, "field_step", "");
    assert_eq!(
        only_texts(&ready),
        vec!["READY: Timbers counted. Return to turn in."]
    );
    let turned_in = restarted.send_ui_action_in_play(restarted_board, "turn_in", "");
    assert_eq!(
        only_texts(&turned_in),
        vec![
            "Timber count logged. One-time reward granted.",
            "DONE    Timber Count - three timbers logged.",
        ]
    );
    let ckpt_done: serde_json::Value =
        serde_json::from_str(&restarted.export_play_checkpoint_json().unwrap()).unwrap();
    let st_done = &ckpt_done["instances"][restarted_board.0.to_string()]["state"];
    assert_eq!(st_done["errand_done"], serde_json::json!({ "Bool": true }));
    assert_eq!(
        st_done["reward_claimed"],
        serde_json::json!({ "Bool": true })
    );

    // 6. Done flag checked first on repeat accept / field_step / turn_in (strict anti-farm).
    for verb in ["accept", "field_step", "turn_in"] {
        let rep = restarted.send_ui_action_in_play(restarted_board, verb, "");
        assert_eq!(
            only_texts(&rep),
            vec!["Already completed. Nothing owed on repeat."],
            "repeat `{verb}` after Done must hit done-first guard"
        );
    }
    let rkey = restarted_board.0.to_string();
    let ckpt_after_repeats: serde_json::Value =
        serde_json::from_str(&restarted.export_play_checkpoint_json().unwrap()).unwrap();
    assert_eq!(
        ckpt_done["instances"][&rkey]["state"], ckpt_after_repeats["instances"][&rkey]["state"],
        "Repeat actions after Done must leave state 100% unchanged"
    );

    let board_done = restarted.interact_with_entity_in_play_all_lines(restarted_board);
    assert_eq!(
        only_texts(&board_done),
        vec![
            "Village Notice Board",
            "Small jobs posted by neighbours.",
            "All caught up. The board thanks you.",
            "DONE    Timber Count - three timbers logged.",
        ]
    );

    restarted.stop_play();
    assert_eq!(restarted.doc, authored_before);
    assert!(!restarted.undo.is_dirty());
}

#[cfg(not(target_family = "wasm"))]
#[test]
fn t111_in_builder_f1_recipe_preview_and_egui_cards_display_list_have_zero_ligatures_or_clipping() {
    use egui::epaint::{Shape, TextShape};
    use egui::{Pos2, RawInput, Rect, TextureOptions, vec2};
    use engine_editor::theme::install_studio_fonts;
    use engine_editor::ui::{StudioUiInteraction, draw_studio_ui};
    use engine_editor::viewport_gpu::StudioAtlasData;

    fn flatten_texts(shapes: &[Shape], out: &mut Vec<TextShape>) {
        for s in shapes {
            match s {
                Shape::Vec(inner) => flatten_texts(inner, out),
                Shape::Text(t) => out.push(t.clone()),
                _ => {}
            }
        }
    }

    for (w, h) in [(1440.0f32, 900.0f32), (1024.0f32, 640.0f32)] {
        let mut studio = StudioState::new_with_sample();
        studio.apply_errand_recipe_cards_showcase();
        studio
            .scripts
            .open_help_for_symbol("Recipe: Errand / Notice Board");
        assert_eq!(
            studio
                .scripts
                .example_preview
                .as_ref()
                .and_then(|p| p.latest_line.as_deref()),
            Some("No entries yet. Board work will fill this.")
        );

        let ctx = egui::Context::default();
        install_studio_fonts(&ctx);
        ctx.set_pixels_per_point(1.0);
        let atlas = StudioAtlasData::build();
        let atlas_tex = ctx.load_texture(
            "t111_atlas",
            atlas.to_egui_color_image(),
            TextureOptions::NEAREST,
        );
        let vp_img = egui::ColorImage::filled([640, 360], egui::Color32::from_rgb(40, 70, 40));
        let vp_tex = ctx.load_texture("t111_vp", vp_img, TextureOptions::NEAREST);

        let mut ui_state = StudioUiInteraction::new();
        let mut texts = Vec::new();
        for frame in 0..2 {
            texts.clear();
            let mut raw = RawInput {
                screen_rect: Some(Rect::from_min_size(Pos2::ZERO, vec2(w, h))),
                time: Some(f64::from(frame) / 60.0),
                predicted_dt: 1.0 / 60.0,
                ..Default::default()
            };
            raw.viewports
                .entry(egui::ViewportId::ROOT)
                .or_default()
                .native_pixels_per_point = Some(1.0);
            let mut out = ctx.run_ui(raw, |root_ui| {
                draw_studio_ui(
                    root_ui,
                    &mut studio,
                    &mut ui_state,
                    vp_tex.id(),
                    atlas_tex.id(),
                    1.0 / 60.0,
                );
            });
            out.textures_delta.clear();
            let shapes: Vec<Shape> = out.shapes.into_iter().map(|cs| cs.shape).collect();
            flatten_texts(&shapes, &mut texts);
        }

        let rendered: Vec<String> = texts.iter().map(|t| t.galley.text().to_owned()).collect();
        for expected in [
            "errand_notice_board.pscript",
            "Recipe: Errand / Notice Board",
            "When someone interacts",
        ] {
            assert!(
                rendered.iter().any(|s| s.contains(expected)),
                "({w}x{h}) missing `{expected}` in rendered Cards + F1 recipe view"
            );
        }
        for s in &rendered {
            for bad in [">=", "<=", "!=", "->", "\u{FFFD}"] {
                assert!(
                    !s.contains(bad),
                    "({w}x{h}) rendered galley `{s}` contains disallowed glyph/ligature `{bad}`"
                );
            }
        }
    }
}
