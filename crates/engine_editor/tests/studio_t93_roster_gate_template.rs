//! End-to-end acceptance tests for `T-93` Patina Studio Party / Roster Gate creator template
//! (`ROSTER_GATE_TEMPLATE`, playable `"Roster Gate"` starter scene, `"Recipe: Party / Roster Gate"`,
//! `0` `SourceBacked` (`Raw`) card fallback, 8 exact §4 creator fields, and all 3 §4 beats).

use std::collections::BTreeMap;

use engine_editor::{BehaviorTemplateKind, PendingDestructiveAction, StudioModal, StudioState};
use engine_scene::validate_scene;
use engine_script::{
    BehaviorRegistry, InteractionIntent, ROSTER_GATE_TEMPLATE, ScriptCard, ScriptCardKind,
    ScriptRuntime, ScriptValue, build_cards_from_ast, compile_pscript, parse_pscript,
};
use glam::IVec2;

fn collect_cards_and_assert_no_raw(cards: &[ScriptCard], say_out: &mut Vec<String>) {
    for card in cards {
        assert!(
            !matches!(card.kind, ScriptCardKind::SourceBacked { .. }),
            "ROSTER_GATE_TEMPLATE must have 0 Raw (SourceBacked) card fallbacks, found: {card:?}"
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

#[test]
fn t93_roster_gate_template_exposes_all_8_fields_has_zero_raw_cards_and_is_game_agnostic() {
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

    assert!(ROSTER_GATE_TEMPLATE.is_ascii(), "must be strict ASCII");
    for lig in [">=", "<=", "!=", "->"] {
        assert!(
            !ROSTER_GATE_TEMPLATE.contains(lig),
            "ROSTER_GATE_TEMPLATE must remain free of Hack ligature pair `{lig}`"
        );
    }
    for line in ROSTER_GATE_TEMPLATE.lines() {
        assert!(
            line.len() <= 85,
            "ROSTER_GATE_TEMPLATE line exceeds 85 chars ({}): {line}",
            line.len()
        );
    }

    let lower = ROSTER_GATE_TEMPLATE.to_ascii_lowercase();
    assert!(!lower.contains("lantern"));
    for tok in lower.split(|c: char| !c.is_ascii_alphanumeric()) {
        if !tok.is_empty() {
            assert!(
                !forbidden_token_hashes.contains(&fnv1a64(tok.as_bytes())),
                "ROSTER_GATE_TEMPLATE must remain 100% game-agnostic (found disallowed token `{tok}`)"
            );
        }
    }

    let (ast_opt, parse_diags) = parse_pscript(ROSTER_GATE_TEMPLATE);
    assert!(parse_diags.is_empty(), "parse diagnostics: {parse_diags:?}");
    let ast = ast_opt.expect("AST present");
    let groups = build_cards_from_ast(&ast, ROSTER_GATE_TEMPLATE);
    assert_eq!(groups.len(), 1);

    let mut say_lines = Vec::new();
    for g in &groups {
        collect_cards_and_assert_no_raw(&g.cards, &mut say_lines);
    }
    assert!(!say_lines.is_empty());
    for line in &say_lines {
        assert!(line.is_ascii());
        assert!(line.len() <= 85, "say line exceeds 85 chars: {line}");
    }

    let compiled = compile_pscript("roster_gate.pscript", ROSTER_GATE_TEMPLATE, &reg);
    assert!(
        compiled.diagnostics.is_empty(),
        "compile diagnostics: {:?}",
        compiled.diagnostics
    );
    let art = compiled.artifact.expect("compiled artifact");

    // Verify all 8 exact §4 creator fields are declared as Inspector-editable params
    for required_param in [
        "gate_name",
        "party_name",
        "storage_name",
        "page_name",
        "party_limit",
        "open_key",
        "inspect_key",
        "lead_rule_line",
    ] {
        assert!(
            art.params.contains_key(required_param),
            "ROSTER_GATE_TEMPLATE missing required §4 creator param `{required_param}`"
        );
    }
}

#[test]
fn t93_three_beats_atomic_swap_zero_side_effect_guards_no_heal_and_read_only_inspect() {
    let reg = BehaviorRegistry::with_patina_defaults();
    let gate_art = compile_pscript("roster_gate.pscript", ROSTER_GATE_TEMPLATE, &reg)
        .artifact
        .expect("compiled RosterGate");

    // Beat 1: first open (title, subtitle, two panes, close hint) + repeat open with empty page notice; 0 commands/flags
    {
        let mut rt = ScriptRuntime::new();
        rt.register_behavior(gate_art.clone());
        rt.register_session("local", 1);
        let mut params = BTreeMap::new();
        params.insert("beat_mode".to_owned(), ScriptValue::Int(1));
        params.insert("reserve_count".to_owned(), ScriptValue::Int(0));
        rt.spawn_instance(10, "roster_gate.pscript", params)
            .unwrap();

        let o1 = rt.step_tick(
            1,
            &[InteractionIntent {
                session: "local".to_owned(),
                sequence: 1,
                target: 10,
            }],
            None,
        );
        assert_eq!(o1.dialogue.len(), 4);
        assert_eq!(o1.dialogue[0].text, "Roster Ledger");
        assert_eq!(
            o1.dialogue[1].text,
            "Reserve pages hold who rests. Active squad walks."
        );
        assert_eq!(
            o1.dialogue[2].text,
            "Left pane: active squad. Right pane: reserve pages."
        );
        assert_eq!(
            o1.dialogue[3].text,
            "Press open key or Esc to close. Nothing moves."
        );
        assert!(o1.commands.is_empty(), "0 encounter rolls or story flags");

        let o2 = rt.step_tick(
            2,
            &[InteractionIntent {
                session: "local".to_owned(),
                sequence: 2,
                target: 10,
            }],
            None,
        );
        assert_eq!(o2.dialogue.len(), 2);
        assert_eq!(
            o2.dialogue[0].text,
            "Gate open. Active squad left, reserve pages right."
        );
        assert_eq!(
            o2.dialogue[1].text,
            "This reserve page is empty. Room to wait."
        );
        assert!(o2.commands.is_empty());
    }

    // Beat 2a: Last-unit refusal (active_count == 1, swap_action == 1 store) -> 0 side effects!
    {
        let mut rt = ScriptRuntime::new();
        rt.register_behavior(gate_art.clone());
        rt.register_session("local", 1);
        let mut params = BTreeMap::new();
        params.insert("beat_mode".to_owned(), ScriptValue::Int(2));
        params.insert("swap_action".to_owned(), ScriptValue::Int(1));
        params.insert("active_count".to_owned(), ScriptValue::Int(1));
        rt.spawn_instance(10, "roster_gate.pscript", params)
            .unwrap();

        let before = rt.checkpoint();
        let out = rt.step_tick(
            1,
            &[InteractionIntent {
                session: "local".to_owned(),
                sequence: 1,
                target: 10,
            }],
            None,
        );
        assert_eq!(out.dialogue.len(), 1);
        assert_eq!(
            out.dialogue[0].text,
            "Your last unit stays with you: one must walk beside you."
        );
        assert!(out.commands.is_empty());
        assert_eq!(
            before.instances[&10].state,
            rt.checkpoint().instances[&10].state,
            "last-unit store refusal must mutate 0 state"
        );
    }

    // Beat 2b: Full-party withdraw refusal (active_count == party_limit == 6, swap_action == 2) -> 0 side effects!
    {
        let mut rt = ScriptRuntime::new();
        rt.register_behavior(gate_art.clone());
        rt.register_session("local", 1);
        let mut params = BTreeMap::new();
        params.insert("beat_mode".to_owned(), ScriptValue::Int(2));
        params.insert("swap_action".to_owned(), ScriptValue::Int(2));
        params.insert("active_count".to_owned(), ScriptValue::Int(6));
        params.insert("party_limit".to_owned(), ScriptValue::Int(6));
        rt.spawn_instance(10, "roster_gate.pscript", params)
            .unwrap();

        let before = rt.checkpoint();
        let out = rt.step_tick(
            1,
            &[InteractionIntent {
                session: "local".to_owned(),
                sequence: 1,
                target: 10,
            }],
            None,
        );
        assert_eq!(out.dialogue.len(), 1);
        assert_eq!(
            out.dialogue[0].text,
            "Squad is at the party limit. Store one unit first."
        );
        assert!(out.commands.is_empty());
        assert_eq!(
            before.instances[&10].state,
            rt.checkpoint().instances[&10].state,
            "full-party withdraw refusal must mutate 0 state"
        );
    }

    // Beat 2c: Spent unit lead refusal uses custom `lead_rule_line` with 0 side effects; storing spent unit never heals!
    {
        let mut rt = ScriptRuntime::new();
        rt.register_behavior(gate_art.clone());
        rt.register_session("local", 1);
        let mut params = BTreeMap::new();
        params.insert("beat_mode".to_owned(), ScriptValue::Int(2));
        params.insert("swap_action".to_owned(), ScriptValue::Int(2));
        params.insert("active_count".to_owned(), ScriptValue::Int(3));
        params.insert("unit_spent".to_owned(), ScriptValue::Bool(true));
        params.insert("promote_lead".to_owned(), ScriptValue::Bool(true));
        params.insert(
            "lead_rule_line".to_owned(),
            ScriptValue::Text("Custom lead guard: rest at the bunk host first.".to_owned()),
        );
        rt.spawn_instance(10, "roster_gate.pscript", params)
            .unwrap();

        let before = rt.checkpoint();
        let out = rt.step_tick(
            1,
            &[InteractionIntent {
                session: "local".to_owned(),
                sequence: 1,
                target: 10,
            }],
            None,
        );
        assert_eq!(
            out.dialogue[0].text,
            "Custom lead guard: rest at the bunk host first."
        );
        assert_eq!(
            before.instances[&10].state,
            rt.checkpoint().instances[&10].state
        );
    }

    // Beat 2d: Atomic 1-for-1 swap (`swap_action == 3`) & recruitment overflow (`swap_action == 4`)
    {
        let mut rt = ScriptRuntime::new();
        rt.register_behavior(gate_art.clone());
        rt.register_session("local", 1);
        let mut swap_params = BTreeMap::new();
        swap_params.insert("beat_mode".to_owned(), ScriptValue::Int(2));
        swap_params.insert("swap_action".to_owned(), ScriptValue::Int(3));
        swap_params.insert("active_count".to_owned(), ScriptValue::Int(6));
        rt.spawn_instance(10, "roster_gate.pscript", swap_params)
            .unwrap();

        let mut ov_params = BTreeMap::new();
        ov_params.insert("beat_mode".to_owned(), ScriptValue::Int(2));
        ov_params.insert("swap_action".to_owned(), ScriptValue::Int(4));
        rt.spawn_instance(11, "roster_gate.pscript", ov_params)
            .unwrap();

        let s_out = rt.step_tick(
            1,
            &[InteractionIntent {
                session: "local".to_owned(),
                sequence: 1,
                target: 10,
            }],
            None,
        );
        assert_eq!(
            s_out.dialogue[0].text,
            "Confirmed: swapped one unit each way."
        );
        assert_eq!(
            rt.checkpoint().instances[&10].state.get("swaps_completed"),
            Some(&ScriptValue::Int(1))
        );

        let o_out = rt.step_tick(
            2,
            &[InteractionIntent {
                session: "local".to_owned(),
                sequence: 2,
                target: 11,
            }],
            None,
        );
        assert_eq!(
            o_out.dialogue[0].text,
            "Squad full: recruit sent to first page with room."
        );
        assert_eq!(
            rt.checkpoint().instances[&11].state.get("overflow_paged"),
            Some(&ScriptValue::Int(1))
        );
    }

    // Beat 3: Read-only inspect — status row omitted when clear (4 lines), included when present (5 lines), 0 state mutated!
    {
        let mut rt = ScriptRuntime::new();
        rt.register_behavior(gate_art);
        rt.register_session("local", 1);

        let mut clear_params = BTreeMap::new();
        clear_params.insert("beat_mode".to_owned(), ScriptValue::Int(3));
        clear_params.insert("has_status".to_owned(), ScriptValue::Bool(false));
        clear_params.insert("inspect_slot".to_owned(), ScriptValue::Int(1));
        rt.spawn_instance(20, "roster_gate.pscript", clear_params)
            .unwrap();

        let mut status_params = BTreeMap::new();
        status_params.insert("beat_mode".to_owned(), ScriptValue::Int(3));
        status_params.insert("unit_spent".to_owned(), ScriptValue::Bool(true));
        status_params.insert("has_status".to_owned(), ScriptValue::Bool(true));
        status_params.insert("skill_unlocked".to_owned(), ScriptValue::Bool(false));
        status_params.insert("inspect_slot".to_owned(), ScriptValue::Int(3));
        rt.spawn_instance(21, "roster_gate.pscript", status_params)
            .unwrap();

        let before = rt.checkpoint();
        let c_out = rt.step_tick(
            1,
            &[InteractionIntent {
                session: "local".to_owned(),
                sequence: 1,
                target: 20,
            }],
            None,
        );
        let clear_texts: Vec<&str> = c_out.dialogue.iter().map(|d| d.text.as_str()).collect();
        assert_eq!(
            clear_texts,
            vec![
                "Scout - Lv 5",
                "Health 24/24",
                "Known skill: Quick Step.",
                "Origin: leads the squad on foot.",
            ],
            "status row must be omitted when clear"
        );

        let s_out = rt.step_tick(
            2,
            &[InteractionIntent {
                session: "local".to_owned(),
                sequence: 2,
                target: 21,
            }],
            None,
        );
        let status_texts: Vec<&str> = s_out.dialogue.iter().map(|d| d.text.as_str()).collect();
        assert_eq!(
            status_texts,
            vec![
                "Scout - Lv 5",
                "Health 0/24",
                "Status: Tired",
                "No new skill unlocked yet.",
                "Origin: rests on reserve page 1.",
            ],
            "status row must appear in exact Beat 3 order when present"
        );
        assert_eq!(
            before.instances[&20].state,
            rt.checkpoint().instances[&20].state,
            "Beat 3 inspect must be strictly read-only"
        );
        assert_eq!(
            before.instances[&21].state,
            rt.checkpoint().instances[&21].state,
            "Beat 3 inspect must be strictly read-only"
        );
    }
}

#[test]
fn t93_roster_gate_scene_loads_cleanly_guards_dirty_edits_plays_and_exposes_f1_recipe() {
    let mut studio = StudioState::new_with_sample();

    studio.paint_tile_at(IVec2::new(0, 0), None).unwrap();
    assert!(studio.has_any_unsaved_changes());
    studio.request_open_roster_template();
    assert_eq!(
        studio.modal,
        Some(StudioModal::UnsavedChangesPrompt {
            pending: PendingDestructiveAction::OpenRosterTemplate
        })
    );
    studio.confirm_discard_and_continue().unwrap();

    assert_eq!(studio.doc.name, "Roster Gate");
    assert!(!studio.has_any_unsaved_changes());
    assert!(
        studio.problems.is_empty(),
        "Roster Gate must validate with Problems 0: {:?}",
        studio.problems
    );
    let scene_issues = validate_scene(&studio.doc, &studio.registry, &studio.prefabs, &[]);
    assert!(
        scene_issues.is_empty(),
        "Roster Gate must validate with 0 scene issues: {scene_issues:?}"
    );
    assert!(BehaviorTemplateKind::ALL.contains(&BehaviorTemplateKind::RosterGate));
    assert!(BehaviorTemplateKind::ALL.len() >= 10);

    let manual = studio.scripts.drafts.behavior_registry.offline_manual();
    let entry = manual
        .iter()
        .find(|e| e.symbol == "Recipe: Party / Roster Gate")
        .expect("missing offline F1 manual entry `Recipe: Party / Roster Gate`");
    assert_eq!(entry.kind_badge, "Recipe");
    assert!(entry.summary.is_ascii());
    assert!(entry.signature.is_ascii());
    assert!(entry.example_pscript.is_ascii());
    for lig in [">=", "<=", "!=", "->"] {
        assert!(
            !entry.signature.contains(lig),
            "`Recipe: Party / Roster Gate` signature contains Hack ligature pair `{lig}`"
        );
    }
    for field in [
        "gate_name",
        "party_name",
        "storage_name",
        "page_name",
        "party_limit",
        "open_key",
        "inspect_key",
        "lead_rule_line",
    ] {
        assert!(
            entry.summary.contains(field),
            "F1 recipe summary should document §4 creator field `{field}`"
        );
    }

    studio.scripts.selected_manual_symbol = "Recipe: Party / Roster Gate".to_owned();
    studio.scripts.run_selected_manual_example().unwrap();
    assert_eq!(
        studio
            .scripts
            .example_preview
            .as_ref()
            .unwrap()
            .latest_line
            .as_deref(),
        Some("Press open key or Esc to close. Nothing moves.")
    );

    let snapshot_before_play = studio.doc.clone();
    studio.start_play().unwrap();
    assert!(studio.pie.is_some());
    studio.step_play(1.0 / 60.0, glam::Vec2::new(1.0, 0.0));
    studio.stop_play();
    assert_eq!(studio.doc, snapshot_before_play);
    assert!(!studio.undo.is_dirty());
}
