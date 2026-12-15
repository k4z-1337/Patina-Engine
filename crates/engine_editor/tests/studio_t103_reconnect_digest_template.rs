//! End-to-end acceptance suite for `T-103` Patina Studio Reconnect Digest creator template
//! proving all 10 `T-101` §8 acceptance checks + `@codex` `#846` same-board playable queue
//! lifecycle and partially-drained `RuntimeCheckpoint` save/restart on the normal
//! `"Reconnect Digest"` starter scene (`Digest Board`).

use engine_editor::{BehaviorTemplateKind, PendingDestructiveAction, StudioModal, StudioState};
use engine_scene::validate_scene;
use engine_script::{
    BehaviorRegistry, RECONNECT_DIGEST_TEMPLATE, ScriptCard, ScriptCardKind, build_cards_from_ast,
    compile_pscript, parse_pscript,
};
use glam::IVec2;

fn collect_cards_and_assert_no_raw(cards: &[ScriptCard], say_out: &mut Vec<String>) {
    for card in cards {
        assert!(
            !matches!(card.kind, ScriptCardKind::SourceBacked { .. }),
            "RECONNECT_DIGEST_TEMPLATE must have 0 Raw (SourceBacked) card fallbacks, found: {card:?}"
        );
        match &card.kind {
            ScriptCardKind::Say { text, .. } => say_out.push(text.clone()),
            ScriptCardKind::If {
                then_cards,
                else_cards,
                ..
            } => {
                collect_cards_and_assert_no_raw(then_cards, say_out);
                collect_cards_and_assert_no_raw(else_cards, say_out);
            }
            _ => {}
        }
    }
}

fn fnv1a64(bytes: &[u8]) -> u64 {
    let mut h: u64 = 0xcbf2_9ce4_8422_2325;
    for &b in bytes {
        h ^= u64::from(b);
        h = h.wrapping_mul(0x0000_0100_0000_01b3);
    }
    h
}

fn only_texts(cues: &[(String, String)]) -> Vec<&str> {
    cues.iter().map(|(_, t)| t.as_str()).collect()
}

#[test]
fn t103_check_9_exact_section_5_copy_section_6_knobs_strict_ascii_85_and_game_agnostic() {
    let reg = BehaviorRegistry::with_patina_defaults();
    let forbidden_token_hashes: &[u64] = &[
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
    ];

    assert!(RECONNECT_DIGEST_TEMPLATE.is_ascii(), "must be strict ASCII");
    for lig in [">=", "<=", "!=", "->"] {
        assert!(
            !RECONNECT_DIGEST_TEMPLATE.contains(lig),
            "RECONNECT_DIGEST_TEMPLATE must remain free of Hack ligature pair `{lig}`"
        );
    }
    for line in RECONNECT_DIGEST_TEMPLATE.lines() {
        assert!(
            line.len() <= 85,
            "RECONNECT_DIGEST_TEMPLATE line exceeds 85 chars ({}): {line}",
            line.len()
        );
    }

    let lower = RECONNECT_DIGEST_TEMPLATE.to_ascii_lowercase();
    assert!(!lower.contains("lantern"));
    for tok in lower.split(|c: char| !c.is_ascii_alphanumeric()) {
        if !tok.is_empty() {
            assert!(
                !forbidden_token_hashes.contains(&fnv1a64(tok.as_bytes())),
                "RECONNECT_DIGEST_TEMPLATE must remain 100% game-agnostic (found disallowed token `{tok}`)"
            );
        }
    }

    let (ast_opt, parse_diags) = parse_pscript(RECONNECT_DIGEST_TEMPLATE);
    assert!(parse_diags.is_empty(), "parse diagnostics: {parse_diags:?}");
    let ast = ast_opt.expect("AST present");
    let groups = build_cards_from_ast(&ast, RECONNECT_DIGEST_TEMPLATE);
    assert_eq!(
        groups.len(),
        2,
        "must project both `on interact` and `on ui_action` into Cards view"
    );

    let mut say_lines = Vec::new();
    for g in &groups {
        collect_cards_and_assert_no_raw(&g.cards, &mut say_lines);
    }

    // §8 Check 9: All 6 §5 strings match byte for byte
    for exact_copy in [
        "While You Were Away",
        "Nothing needs you right now.",
        "No match for that ID. Check and retry.",
        "Still catching up - showing what we have.",
        "Back to where I left off",
        "Dismiss this? A reason helps the team.",
    ] {
        assert!(
            say_lines.iter().any(|s| s == exact_copy),
            "Missing byte-for-byte §5 template copy `{exact_copy}`"
        );
    }

    let compiled = compile_pscript("reconnect_digest.pscript", RECONNECT_DIGEST_TEMPLATE, &reg);
    assert!(
        compiled.diagnostics.is_empty(),
        "compile diagnostics: {:?}",
        compiled.diagnostics
    );
    let art = compiled.artifact.expect("compiled ReconnectDigest");

    // §6 Creator knobs exposed as Inspector-editable params (and 0 synthetic mode-selector params!)
    for knob in [
        "project_name",
        "world_greeting",
        "world_source_1",
        "world_source_2",
        "world_source_3",
        "world_source_4",
        "world_source_5",
        "resume_target",
        "accent_color_token",
    ] {
        assert!(
            art.params.contains_key(knob),
            "Missing §6 creator knob param `{knob}`"
        );
    }
    assert_eq!(
        art.params.len(),
        9,
        "ReconnectDigest should expose strictly the 9 §6 creator knobs"
    );
}

#[test]
fn t103_codex_846_same_board_playable_queue_and_partially_drained_restart_plus_checks_1_to_10() {
    // 1. Open the normal playable `"Reconnect Digest"` starter scene (`Digest Board` selected)
    let mut studio = StudioState::new_with_sample();
    studio.open_digest_template_scene();
    let board_id = studio
        .selected_entity
        .expect("Digest Board selected in Reconnect Digest starter scene");
    studio.start_play().expect("start Play-In-Editor");

    // Open `Digest Board` -> Check 1 (fixed 5-section order, World capped at 5) & initial `#101` + `#102`
    let open_initial = studio.interact_with_entity_in_play_all_lines(board_id);
    let lines_0 = only_texts(&open_initial);
    let i_needs = lines_0.iter().position(|&s| s == "1. Needs You").unwrap();
    let i_ment = lines_0.iter().position(|&s| s == "2. Mentions").unwrap();
    let i_prog = lines_0.iter().position(|&s| s == "3. Progress").unwrap();
    let i_world = lines_0.iter().position(|&s| s == "4. World").unwrap();
    let i_res = lines_0.iter().position(|&s| s == "5. Resume").unwrap();
    assert!(
        i_needs < i_ment && i_ment < i_prog && i_prog < i_world && i_world < i_res,
        "Check 1: Sections must render in exact fixed §2 order: {lines_0:?}"
    );
    let i_101 = lines_0
        .iter()
        .position(|&s| s == "Needs You #101: Oldest request waiting.")
        .unwrap();
    let i_102 = lines_0
        .iter()
        .position(|&s| s == "Needs You #102: Second request waiting.")
        .unwrap();
    assert!(
        i_101 < i_102,
        "Oldest Needs You item (#101) must render first"
    );
    assert_eq!(
        &lines_0[i_world + 1..i_res],
        &[
            "Square notice board updated.",
            "Creek ford stones marked.",
            "South orchard path swept.",
            "Mill wheel turning steady.",
            "East bridge timber repaired.",
        ]
    );
    assert_eq!(lines_0.last().copied(), Some("Back to where I left off"));

    // Check 4 on the SAME board: plain broadcast never enters Needs You
    let bcast = studio.send_ui_action_in_play(board_id, "broadcast", "Mill bell chimed");
    assert_eq!(
        only_texts(&bcast),
        vec!["Plain broadcast routed to World only."]
    );

    // Check 5 on the SAME board: exact-ID search (#101 hit vs near-miss "10" / bad "999" miss)
    let hit_101 = studio.send_ui_action_in_play(board_id, "search", "101");
    assert_eq!(
        only_texts(&hit_101),
        vec!["Match #101: Oldest request waiting."]
    );
    for bad in ["10", "999"] {
        let miss = studio.send_ui_action_in_play(board_id, "search", bad);
        assert_eq!(
            only_texts(&miss),
            vec!["No match for that ID. Check and retry."],
            "Check 5: bad ID `{bad}` must show §5 miss line and nothing else"
        );
    }

    // Check 6 on the SAME board: trail view opens full thread in order WITHOUT moving `digest_cursor`
    let ckpt_before_trail: serde_json::Value =
        serde_json::from_str(&studio.export_play_checkpoint_json().unwrap()).unwrap();
    let trail = studio.send_ui_action_in_play(board_id, "trail", "101");
    assert_eq!(
        only_texts(&trail),
        vec![
            "Trail #101-1: Timber order posted.",
            "Trail #101-2: Direct reply on thread #101.",
        ]
    );
    let ckpt_after_trail: serde_json::Value =
        serde_json::from_str(&studio.export_play_checkpoint_json().unwrap()).unwrap();
    assert_eq!(
        ckpt_before_trail["instances"][board_id.0.to_string()]["state"]["digest_cursor"],
        ckpt_after_trail["instances"][board_id.0.to_string()]["state"]["digest_cursor"],
        "Check 6: Trail view must never move digest_cursor"
    );

    // 2. `@codex` `#846` Step 2: Act on `#101` on that SAME `Digest Board` -> close & reopen -> ONLY `#102` remains!
    let acted = studio.send_ui_action_in_play(board_id, "act", "101");
    assert_eq!(only_texts(&acted), vec!["Acted on Needs You #101."]);
    let closed = studio.send_ui_action_in_play(board_id, "close", "");
    assert_eq!(only_texts(&closed), vec!["Digest closed."]);

    let reopen_after_act = studio.interact_with_entity_in_play_all_lines(board_id);
    let lines_after_act = only_texts(&reopen_after_act);
    assert!(
        !lines_after_act.contains(&"Needs You #101: Oldest request waiting."),
        "#101 must be cleared after acting on #101"
    );
    assert!(
        lines_after_act.contains(&"Needs You #102: Second request waiting."),
        "#102 must remain in Needs You after acting on #101"
    );

    // 3. `@codex` `#846` Step 3: Save & full cold Studio restart with partially-drained 1-item queue -> ONLY `#102` shown!
    let saved_checkpoint_json = studio
        .export_play_checkpoint_json()
        .expect("export partially-drained Play checkpoint");
    studio.stop_play();

    let mut restarted_studio = StudioState::new_with_sample();
    restarted_studio.open_digest_template_scene();
    let restarted_board_id = restarted_studio
        .selected_entity
        .expect("Digest Board in cold-restarted StudioState");
    assert_eq!(board_id, restarted_board_id);
    restarted_studio
        .start_play_from_checkpoint_json(&saved_checkpoint_json)
        .expect("restore partially-drained Play checkpoint after full restart");

    let reopen_after_restart =
        restarted_studio.interact_with_entity_in_play_all_lines(restarted_board_id);
    let lines_after_restart = only_texts(&reopen_after_restart);
    assert!(
        !lines_after_restart.contains(&"Needs You #101: Oldest request waiting."),
        "Restart must NOT reseed cleared #101 from defaults"
    );
    assert!(
        lines_after_restart.contains(&"Needs You #102: Second request waiting."),
        "Check 2 (`#846`): Partially-drained 1-item queue (#102) must survive full save/restart"
    );

    // 4. `@codex` `#846` Step 4: Dismiss WITHOUT reason on that SAME board -> rejected & `#102` STILL remains!
    let reject_dismiss = restarted_studio.send_ui_action_in_play(restarted_board_id, "dismiss", "");
    assert_eq!(
        only_texts(&reject_dismiss),
        vec!["Dismiss this? A reason helps the team."]
    );
    let reopen_after_reject =
        restarted_studio.interact_with_entity_in_play_all_lines(restarted_board_id);
    assert!(
        only_texts(&reopen_after_reject).contains(&"Needs You #102: Second request waiting."),
        "#102 must remain queued when dismiss without reason is rejected"
    );

    // 5. `@codex` `#846` Step 5: Dismiss `#102` WITH reason on that SAME board -> clears `#102` -> `"Nothing needs you right now."`!
    let ok_dismiss = restarted_studio.send_ui_action_in_play(
        restarted_board_id,
        "dismiss",
        "Handled with square steward",
    );
    assert_eq!(
        only_texts(&ok_dismiss),
        vec!["Dismissed Needs You #102 with reason."]
    );
    let reopen_empty = restarted_studio.interact_with_entity_in_play_all_lines(restarted_board_id);
    let empty_lines = only_texts(&reopen_empty);
    assert!(
        !empty_lines.contains(&"Needs You #101: Oldest request waiting.")
            && !empty_lines.contains(&"Needs You #102: Second request waiting."),
        "Both #101 and #102 must now be cleared"
    );
    assert!(
        empty_lines.contains(&"Nothing needs you right now."),
        "Empty Needs You queue must show exact §5 empty line"
    );

    // Check 7 (partial sync -> fills on next open) & Check 8 (Resume once -> `resume_target`) on that SAME board!
    let psync = restarted_studio.send_ui_action_in_play(restarted_board_id, "partial_sync", "");
    assert_eq!(
        only_texts(&psync),
        vec!["Still catching up - showing what we have."]
    );
    let next_open = restarted_studio.interact_with_entity_in_play_all_lines(restarted_board_id);
    assert_eq!(
        only_texts(&next_open),
        vec!["Still catching up - showing what we have."]
    );
    let filled_open = restarted_studio.interact_with_entity_in_play_all_lines(restarted_board_id);
    assert_eq!(
        only_texts(&filled_open).first().copied(),
        Some("While You Were Away")
    );

    let res_1 = restarted_studio.send_ui_action_in_play(restarted_board_id, "resume", "");
    assert_eq!(
        only_texts(&res_1),
        vec!["Back to where I left off", "Village Square Bench"]
    );
    let res_2 = restarted_studio.send_ui_action_in_play(restarted_board_id, "resume", "");
    assert_eq!(only_texts(&res_2), vec!["Already at last safe moment."]);

    restarted_studio.stop_play();
    assert!(
        !restarted_studio.undo.is_dirty(),
        "Check 10: 0 authoring/story mutations"
    );
}

#[test]
fn t103_reconnect_digest_scene_loads_cleanly_guards_dirty_edits_plays_and_exposes_f1_recipe() {
    let mut studio = StudioState::new_with_sample();

    studio.paint_tile_at(IVec2::new(0, 0), None).unwrap();
    assert!(studio.has_any_unsaved_changes());
    studio.request_open_digest_template();
    assert_eq!(
        studio.modal,
        Some(StudioModal::UnsavedChangesPrompt {
            pending: PendingDestructiveAction::OpenDigestTemplate
        })
    );
    studio.confirm_discard_and_continue().unwrap();

    assert_eq!(studio.doc.name, "Reconnect Digest");
    assert!(!studio.has_any_unsaved_changes());
    assert!(
        studio.problems.is_empty(),
        "Reconnect Digest must validate with Problems 0: {:?}",
        studio.problems
    );
    let scene_issues = validate_scene(&studio.doc, &studio.registry, &studio.prefabs, &[]);
    assert!(
        scene_issues.is_empty(),
        "Reconnect Digest must validate with 0 scene issues: {scene_issues:?}"
    );
    assert!(BehaviorTemplateKind::ALL.contains(&BehaviorTemplateKind::ReconnectDigest));
    assert!(BehaviorTemplateKind::ALL.len() >= 11);

    let manual = studio.scripts.drafts.behavior_registry.offline_manual();
    let entry = manual
        .iter()
        .find(|e| e.symbol == "Recipe: Reconnect Digest")
        .expect("missing offline F1 manual entry `Recipe: Reconnect Digest`");
    assert_eq!(entry.kind_badge, "Recipe");
    assert!(entry.summary.is_ascii());
    assert!(entry.signature.is_ascii());
    assert!(entry.example_pscript.is_ascii());
    for lig in [">=", "<=", "!=", "->"] {
        assert!(
            !entry.signature.contains(lig),
            "`Recipe: Reconnect Digest` signature contains Hack ligature pair `{lig}`"
        );
    }

    studio.scripts.selected_manual_symbol = "Recipe: Reconnect Digest".to_owned();
    studio.scripts.run_selected_manual_example().unwrap();
    assert_eq!(
        studio
            .scripts
            .example_preview
            .as_ref()
            .unwrap()
            .latest_line
            .as_deref(),
        Some("Back to where I left off")
    );

    let snapshot_before_play = studio.doc.clone();
    studio.start_play().unwrap();
    assert!(studio.pie.is_some());
    studio.step_play(1.0 / 60.0, glam::Vec2::new(1.0, 0.0));
    studio.stop_play();
    assert_eq!(studio.doc, snapshot_before_play);
    assert!(!studio.undo.is_dirty());
}
