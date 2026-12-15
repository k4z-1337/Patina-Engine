//! End-to-end acceptance tests for `T-83` Patina Studio Approach Road &
//! 3-Line Signpost Cycle creator templates (`APPROACH_ANCHOR_TEMPLATE`,
//! `APPROACH_SIGNPOST_TEMPLATE`, Start Screen `Approach Road` starter scene,
//! and ligature-safe offline `F1` manual recipes).

use std::collections::BTreeMap;

use engine_editor::{BehaviorTemplateKind, PendingDestructiveAction, StudioModal, StudioState};
use engine_scene::validate_scene;
use engine_script::{
    APPROACH_ANCHOR_TEMPLATE, APPROACH_SIGNPOST_TEMPLATE, BehaviorRegistry, InteractionIntent,
    ScriptCard, ScriptCardKind, ScriptRuntime, ScriptValue, build_cards_from_ast, compile_pscript,
    parse_pscript,
};
use glam::IVec2;

fn collect_say_strings(cards: &[ScriptCard], out: &mut Vec<String>) {
    for card in cards {
        match &card.kind {
            ScriptCardKind::Say { text, .. } => out.push(text.clone()),
            ScriptCardKind::If {
                then_cards,
                else_cards,
                ..
            } => {
                collect_say_strings(then_cards, out);
                collect_say_strings(else_cards, out);
            }
            _ => {}
        }
    }
}

#[test]
fn t83_approach_templates_are_game_agnostic_ligature_safe_strict_ascii_under_85_chars() {
    let reg = BehaviorRegistry::with_patina_defaults();
    fn fnv1a64(bytes: &[u8]) -> u64 {
        let mut h: u64 = 0xcbf2_9ce4_8422_2325;
        for &b in bytes {
            h ^= u64::from(b);
            h = h.wrapping_mul(0x0000_0100_0000_01b3);
        }
        h
    }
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
        0xd6e851826dfb0aa6u64,
        0x3e365f776d9dc6d2u64,
        0xb76d1e3b712c8191u64,
        0x8a11c7196116237bu64,
    ];

    // Verify all 8 bracket fill-in items from T-82 §3 appear in APPROACH_ANCHOR_TEMPLATE header
    for header_item in [
        "# - Anchor NPC:",
        "# - Rest NPC:",
        "# - Approach:",
        "# - Turn-back sign: \"[future area]: beyond, unopened.\"",
        "# - Signpost cycle: 3 lines",
        "# - Seen gate:",
        "# - Exclusion rule:",
        "# - Return rule:",
    ] {
        assert!(
            APPROACH_ANCHOR_TEMPLATE.contains(header_item),
            "APPROACH_ANCHOR_TEMPLATE missing bracket fill-in header item `{header_item}`"
        );
    }

    for (name, src) in [
        ("APPROACH_ANCHOR_TEMPLATE", APPROACH_ANCHOR_TEMPLATE),
        ("APPROACH_SIGNPOST_TEMPLATE", APPROACH_SIGNPOST_TEMPLATE),
    ] {
        assert!(src.is_ascii(), "{name} must be strict ASCII");
        for lig in [">=", "<=", "!=", "->"] {
            assert!(
                !src.contains(lig),
                "{name} must remain free of Hack ligature pair `{lig}`"
            );
        }
        let lower = src.to_ascii_lowercase();
        assert!(
            !lower.contains("lantern"),
            "{name} must remain lantern-free"
        );
        for tok in lower.split(|c: char| !c.is_ascii_alphanumeric()) {
            if !tok.is_empty() {
                assert!(
                    !forbidden_token_hashes.contains(&fnv1a64(tok.as_bytes())),
                    "{name} must remain 100% game-agnostic (found disallowed token `{tok}`)"
                );
            }
        }

        let (ast_opt, parse_diags) = parse_pscript(src);
        assert!(
            parse_diags.is_empty(),
            "{name} parse diagnostics: {parse_diags:?}"
        );
        let ast = ast_opt.expect("AST present");
        let groups = build_cards_from_ast(&ast, src);
        assert!(!groups.is_empty(), "{name} must project into Cards view");

        let mut say_lines = Vec::new();
        for g in &groups {
            collect_say_strings(&g.cards, &mut say_lines);
        }
        assert!(!say_lines.is_empty());
        for line in &say_lines {
            assert!(
                line.is_ascii(),
                "{name} say line must be strict ASCII: {line}"
            );
            assert!(
                line.len() <= 85,
                "{name} say line exceeds 85 chars ({}): {line}",
                line.len()
            );
        }

        let compiled = compile_pscript(name, src, &reg);
        assert!(
            compiled.diagnostics.is_empty(),
            "{name} compile diagnostics: {:?}",
            compiled.diagnostics
        );
        assert!(compiled.artifact.is_some());
    }

    for tpl in BehaviorTemplateKind::ALL {
        assert!(tpl.label().is_ascii());
        assert!(tpl.summary().is_ascii());
        assert!(!tpl.summary().to_ascii_lowercase().contains("lantern"));
    }
}

#[test]
fn t83_seen_gate_ledger_priority_single_tease_and_three_line_signpost_cycle_rules() {
    let reg = BehaviorRegistry::with_patina_defaults();
    let anchor_art = compile_pscript("approach_anchor.pscript", APPROACH_ANCHOR_TEMPLATE, &reg)
        .artifact
        .expect("compiled ApproachAnchor");
    let sign_art = compile_pscript(
        "approach_signpost.pscript",
        APPROACH_SIGNPOST_TEMPLATE,
        &reg,
    )
    .artifact
    .expect("compiled ApproachSignpost");

    // 1. Guard 1: before seen_gate, neither anchor nor signpost leaks approach flavour
    {
        let mut rt = ScriptRuntime::new();
        rt.register_behavior(anchor_art.clone());
        rt.register_behavior(sign_art.clone());
        rt.register_session("local", 1);
        let mut params = BTreeMap::new();
        params.insert("seen_gate".to_owned(), ScriptValue::Bool(false));
        rt.spawn_instance(10, "approach_anchor.pscript", params.clone())
            .unwrap();
        rt.spawn_instance(20, "approach_signpost.pscript", params)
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
        assert_eq!(o1.dialogue.len(), 1);
        assert_eq!(
            o1.dialogue[0].text,
            "Finish the local chapter before walking the ridge road."
        );
        assert!(o1.commands.is_empty(), "0 rewards or flags granted");

        let o2 = rt.step_tick(
            2,
            &[InteractionIntent {
                session: "local".to_owned(),
                sequence: 2,
                target: 20,
            }],
            None,
        );
        assert_eq!(
            o2.dialogue[0].text,
            "Trail notice: stay on the marked road until ready."
        );
    }

    // 2. Priority rule: ledger_complete takes priority and NEVER stacks with tease or return lines
    {
        let mut rt = ScriptRuntime::new();
        rt.register_behavior(anchor_art.clone());
        rt.register_session("local", 1);
        let mut params = BTreeMap::new();
        params.insert("seen_gate".to_owned(), ScriptValue::Bool(true));
        params.insert("ledger_complete".to_owned(), ScriptValue::Bool(true));
        params.insert("approach_walked".to_owned(), ScriptValue::Bool(true));
        rt.spawn_instance(10, "approach_anchor.pscript", params)
            .unwrap();

        let out = rt.step_tick(
            1,
            &[InteractionIntent {
                session: "local".to_owned(),
                sequence: 1,
                target: 10,
            }],
            None,
        );
        assert_eq!(out.dialogue.len(), 1, "one line per talk, never stacked");
        assert_eq!(
            out.dialogue[0].text,
            "All field notes logged. The upper road keeps its quiet."
        );
        assert!(out.commands.is_empty());
    }

    // 3. Seen gate open: 1 tease line per talk on anchor + 3-click looping signpost cycle (0 -> 1 -> 2 -> 0)
    {
        let mut rt = ScriptRuntime::new();
        rt.register_behavior(anchor_art.clone());
        rt.register_behavior(sign_art);
        rt.register_session("local", 1);
        rt.spawn_instance(10, "approach_anchor.pscript", BTreeMap::new())
            .unwrap();
        rt.spawn_instance(20, "approach_signpost.pscript", BTreeMap::new())
            .unwrap();

        let t1 = rt.step_tick(
            1,
            &[InteractionIntent {
                session: "local".to_owned(),
                sequence: 1,
                target: 10,
            }],
            None,
        );
        assert_eq!(t1.dialogue.len(), 1);
        assert_eq!(
            t1.dialogue[0].text,
            "The ridge path is open walking, and no farther yet."
        );

        let t2 = rt.step_tick(
            2,
            &[InteractionIntent {
                session: "local".to_owned(),
                sequence: 2,
                target: 10,
            }],
            None,
        );
        assert_eq!(t2.dialogue.len(), 1);
        assert_eq!(
            t2.dialogue[0].text,
            "Walk to the milestone, read the sign, and turn back."
        );

        let expected_sign_cycle = [
            "Trailhead: village behind, ridge ahead.",
            "Ridge road: rest at the waystation before any climb.",
            "Upper ridge: beyond, unopened.",
            "Trailhead: village behind, ridge ahead.",
        ];
        for (i, expected) in expected_sign_cycle.iter().enumerate() {
            let seq = 10 + i as u64;
            let s_out = rt.step_tick(
                seq,
                &[InteractionIntent {
                    session: "local".to_owned(),
                    sequence: seq,
                    target: 20,
                }],
                None,
            );
            assert_eq!(s_out.dialogue.len(), 1);
            assert_eq!(&s_out.dialogue[0].text, expected);
            assert!(s_out.commands.is_empty(), "signpost cycle grants nothing");
        }
    }

    // 4. Return talk after approach_walked = true
    {
        let mut rt = ScriptRuntime::new();
        rt.register_behavior(anchor_art);
        rt.register_session("local", 1);
        let mut params = BTreeMap::new();
        params.insert("approach_walked".to_owned(), ScriptValue::Bool(true));
        rt.spawn_instance(10, "approach_anchor.pscript", params)
            .unwrap();
        let ret = rt.step_tick(
            1,
            &[InteractionIntent {
                session: "local".to_owned(),
                sequence: 1,
                target: 10,
            }],
            None,
        );
        assert_eq!(
            ret.dialogue[0].text,
            "Ridge road walked and back safe. Rest at the waystation."
        );
    }
}

#[test]
fn t83_approach_road_scene_loads_cleanly_guards_dirty_edits_plays_and_exposes_ligature_safe_f1_recipes()
 {
    let mut studio = StudioState::new_with_sample();

    studio.paint_tile_at(IVec2::new(0, 0), None).unwrap();
    assert!(studio.undo.is_dirty());
    studio.request_open_approach_template();
    assert_eq!(
        studio.modal,
        Some(StudioModal::UnsavedChangesPrompt {
            pending: PendingDestructiveAction::OpenApproachTemplate,
        })
    );
    studio.confirm_discard_and_continue().unwrap();

    assert_eq!(studio.doc.name, "Approach Road");
    assert!(!studio.undo.is_dirty());
    assert!(
        studio.problems.is_empty(),
        "Approach Road must validate with 0 problems: {:?}",
        studio.problems
    );
    let scene_diags = validate_scene(&studio.doc, &studio.registry, &studio.prefabs, &[]);
    assert!(scene_diags.is_empty());

    assert!(
        studio
            .scripts
            .drafts
            .documents
            .contains_key("behaviors/approach_anchor.pscript")
    );
    assert!(
        studio
            .scripts
            .drafts
            .documents
            .contains_key("behaviors/approach_signpost.pscript")
    );

    // Verify F1 Recipe entries are strict ASCII AND free of Hack font ligature pairs (`>=`, `<=`, `!=`, `->`)!
    for recipe_sym in [
        "Recipe: Approach Road Tease",
        "Recipe: 3-Line Signpost Cycle",
    ] {
        let entry = studio
            .scripts
            .manual_entries
            .iter()
            .find(|m| m.symbol == recipe_sym && m.kind_badge == "Recipe")
            .unwrap_or_else(|| panic!("Missing F1 recipe entry `{recipe_sym}`"));
        assert!(entry.symbol.is_ascii());
        assert!(entry.kind_badge.is_ascii());
        assert!(entry.breadcrumb.is_ascii());
        assert!(entry.summary.is_ascii());
        assert!(entry.signature.is_ascii());
        assert!(entry.example_pscript.is_ascii());
        for lig in [">=", "<=", "!=", "->"] {
            assert!(
                !entry.signature.contains(lig),
                "`{recipe_sym}` signature contains Hack ligature pair `{lig}`"
            );
        }
        for (pn, pt, ph) in &entry.params {
            assert!(pn.is_ascii() && pt.is_ascii() && ph.is_ascii());
        }
    }

    studio.scripts.selected_manual_symbol = "Recipe: Approach Road Tease".to_owned();
    studio.scripts.run_selected_manual_example().unwrap();
    assert_eq!(
        studio
            .scripts
            .example_preview
            .as_ref()
            .unwrap()
            .latest_line
            .as_deref(),
        Some("The ridge path is open walking, and no farther yet.")
    );

    let snapshot_before_play = studio.doc.clone();
    studio.start_play().unwrap();
    assert!(studio.pie.is_some());
    studio.step_play(1.0 / 60.0, glam::Vec2::new(1.0, 0.0));
    studio.stop_play();
    assert_eq!(studio.doc, snapshot_before_play);
    assert!(!studio.undo.is_dirty());
}
