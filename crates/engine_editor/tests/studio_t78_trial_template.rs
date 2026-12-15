//! End-to-end acceptance tests for the `T-78` Patina Studio Gated 3v3 Trial &
//! Seen-Based Milestone Ledger creator templates (`STEWARD_TRIAL_TEMPLATE`,
//! `MILESTONE_LEDGER_TEMPLATE`, Start Screen `Trial Courtyard` template, and
//! offline `F1` manual recipes).

use std::collections::BTreeMap;

use engine_editor::{BehaviorTemplateKind, PendingDestructiveAction, StudioModal, StudioState};
use engine_scene::validate_scene;
use engine_script::{
    BehaviorRegistry, InteractionIntent, MILESTONE_LEDGER_TEMPLATE, STEWARD_TRIAL_TEMPLATE,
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
fn t78_templates_are_game_agnostic_strict_ascii_under_85_chars_and_project_to_cards() {
    let reg = BehaviorRegistry::with_patina_defaults();
    let forbidden_words = [
        "lantern",
        "keepkin",
        "mosslet",
        "kilnip",
        "fizzbill",
        "treadle",
        "vanelet",
        "gateel",
        "veilneck",
        "willowstep",
        "lockside",
        "holt",
        "maren",
        "nana_wren",
        "basin_draught",
        "reed_poultice",
        "towpath",
        "weighhouse",
    ];

    for (name, src) in [
        ("STEWARD_TRIAL_TEMPLATE", STEWARD_TRIAL_TEMPLATE),
        ("MILESTONE_LEDGER_TEMPLATE", MILESTONE_LEDGER_TEMPLATE),
    ] {
        assert!(src.is_ascii(), "{name} must be strict ASCII");
        let lower = src.to_ascii_lowercase();
        for word in forbidden_words {
            assert!(
                !lower.contains(word),
                "{name} must remain game-agnostic and lantern-free (found `{word}`)"
            );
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
        assert!(!say_lines.is_empty(), "{name} must contain say cards");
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
fn t78_steward_trial_and_milestone_ledger_enforce_all_five_guard_rules_at_runtime() {
    let reg = BehaviorRegistry::with_patina_defaults();
    let trial_art = compile_pscript("steward_trial.pscript", STEWARD_TRIAL_TEMPLATE, &reg)
        .artifact
        .expect("compiled StewardTrial");
    let ledger_art = compile_pscript("milestone_ledger.pscript", MILESTONE_LEDGER_TEMPLATE, &reg)
        .artifact
        .expect("compiled MilestoneLedger");

    // 1. Gate check: chain_done = false -> refuses without setting offer_shown or trial_won
    {
        let mut rt = ScriptRuntime::new();
        rt.register_behavior(trial_art.clone());
        rt.register_session("local", 1);
        let mut params = BTreeMap::new();
        params.insert("chain_done".to_owned(), ScriptValue::Bool(false));
        rt.spawn_instance(10, "steward_trial.pscript", params)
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
        assert_eq!(
            out.dialogue[0].text,
            "Complete the local chain and open free roam first."
        );
        assert_eq!(
            rt.instance_state(10, "trial_won"),
            Some(&ScriptValue::Bool(false))
        );
    }

    // 2. Party < 3 check: refuses with exact microcopy, no flags mutated
    {
        let mut rt = ScriptRuntime::new();
        rt.register_behavior(trial_art.clone());
        rt.register_session("local", 1);
        let mut params = BTreeMap::new();
        params.insert("party_size".to_owned(), ScriptValue::Int(2));
        rt.spawn_instance(10, "steward_trial.pscript", params)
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
        assert_eq!(out.dialogue[0].text, "A trial takes three. Bring three.");
        assert_eq!(
            rt.instance_state(10, "trial_won"),
            Some(&ScriptValue::Bool(false))
        );
    }

    // 3. Safe loss: simulate_win = false -> offer then loss banner, trial_won stays false
    {
        let mut rt = ScriptRuntime::new();
        rt.register_behavior(trial_art.clone());
        rt.register_session("local", 1);
        let mut params = BTreeMap::new();
        params.insert("simulate_win".to_owned(), ScriptValue::Bool(false));
        rt.spawn_instance(10, "steward_trial.pscript", params)
            .unwrap();
        let out1 = rt.step_tick(
            1,
            &[InteractionIntent {
                session: "local".to_owned(),
                sequence: 1,
                target: 10,
            }],
            None,
        );
        assert_eq!(
            out1.dialogue[0].text,
            "Three of mine, three of yours. Begin?"
        );
        let out2 = rt.step_tick(
            2,
            &[InteractionIntent {
                session: "local".to_owned(),
                sequence: 2,
                target: 10,
            }],
            None,
        );
        assert_eq!(
            out2.dialogue[0].text,
            "Trial lost. Nothing taken. Try again any time."
        );
        assert_eq!(
            rt.instance_state(10, "trial_won"),
            Some(&ScriptValue::Bool(false))
        );
    }

    // 4. First win pays once; repeat win is practice-only ("Practice win. No reward - honour only.")
    {
        let mut rt = ScriptRuntime::new();
        rt.register_behavior(trial_art);
        rt.register_behavior(ledger_art);
        rt.register_session("local", 1);
        rt.spawn_instance(10, "steward_trial.pscript", BTreeMap::new())
            .unwrap();
        rt.spawn_instance(20, "milestone_ledger.pscript", BTreeMap::new())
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
        assert_eq!(o1.dialogue[0].text, "Three of mine, three of yours. Begin?");

        let o2 = rt.step_tick(
            2,
            &[InteractionIntent {
                session: "local".to_owned(),
                sequence: 2,
                target: 10,
            }],
            None,
        );
        assert_eq!(
            o2.dialogue[0].text,
            "Trial won. One Steward Draught, steward-issued."
        );
        assert_eq!(
            rt.instance_state(10, "trial_won"),
            Some(&ScriptValue::Bool(true))
        );

        // Repeat trial: prompt -> practice win (no second reward!)
        let o3 = rt.step_tick(
            3,
            &[InteractionIntent {
                session: "local".to_owned(),
                sequence: 3,
                target: 10,
            }],
            None,
        );
        assert_eq!(o3.dialogue[0].text, "Three of mine, three of yours. Begin?");
        let o4 = rt.step_tick(
            4,
            &[InteractionIntent {
                session: "local".to_owned(),
                sequence: 4,
                target: 10,
            }],
            None,
        );
        assert_eq!(
            o4.dialogue[0].text,
            "Practice win. No reward - honour only."
        );

        // 5. Seen-based Milestone Ledger stamps zones 1..3 then completes on zone 4
        for seq_idx in 0..3u64 {
            let out = rt.step_tick(
                10 + seq_idx,
                &[InteractionIntent {
                    session: "local".to_owned(),
                    sequence: 10 + seq_idx,
                    target: 20,
                }],
                None,
            );
            assert_eq!(out.dialogue[0].text, "Ledger stamped: zone witnessed.");
        }
        let final_stamp = rt.step_tick(
            14,
            &[InteractionIntent {
                session: "local".to_owned(),
                sequence: 14,
                target: 20,
            }],
            None,
        );
        assert_eq!(
            final_stamp.dialogue[0].text,
            "Ledger complete: every zone witnessed."
        );
        assert_eq!(
            rt.instance_state(20, "ledger_complete"),
            Some(&ScriptValue::Bool(true))
        );
    }
}

#[test]
fn t78_trial_courtyard_template_loads_cleanly_guards_dirty_edits_plays_and_exposes_f1_recipes() {
    let mut studio = StudioState::new_with_sample();

    // Dirty edits are protected by UnsavedChangesPrompt before switching to Trial Courtyard
    studio.paint_tile_at(IVec2::new(0, 0), None).unwrap();
    assert!(studio.undo.is_dirty());
    studio.request_open_trial_template();
    assert_eq!(
        studio.modal,
        Some(StudioModal::UnsavedChangesPrompt {
            pending: PendingDestructiveAction::OpenTrialTemplate,
        })
    );
    studio.confirm_discard_and_continue().unwrap();

    assert_eq!(studio.doc.name, "Trial Courtyard");
    assert!(!studio.undo.is_dirty(), "Fresh template must start Saved");
    assert!(
        studio.problems.is_empty(),
        "Trial Courtyard must validate with 0 problems: {:?}",
        studio.problems
    );
    let scene_diags = validate_scene(&studio.doc, &studio.registry, &studio.prefabs, &[]);
    assert!(scene_diags.is_empty());

    assert!(
        studio
            .scripts
            .drafts
            .documents
            .contains_key("behaviors/steward_trial.pscript")
    );
    assert!(
        studio
            .scripts
            .drafts
            .documents
            .contains_key("behaviors/milestone_ledger.pscript")
    );
    assert!(
        studio
            .files
            .entries
            .contains_key("behaviors/steward_trial.pscript")
    );
    assert!(
        studio
            .files
            .entries
            .contains_key("behaviors/milestone_ledger.pscript")
    );

    // Offline F1 manual includes both searchable runnable Recipe entries (100% strict ASCII across all fields)
    for recipe_sym in ["Recipe: Gated 3v3 Trial", "Recipe: Seen-Based Ledger"] {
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
        for (pn, pt, ph) in &entry.params {
            assert!(pn.is_ascii() && pt.is_ascii() && ph.is_ascii());
        }
    }
    studio.scripts.selected_manual_symbol = "Recipe: Gated 3v3 Trial".to_owned();
    studio.scripts.run_selected_manual_example().unwrap();
    assert_eq!(
        studio
            .scripts
            .example_preview
            .as_ref()
            .unwrap()
            .latest_line
            .as_deref(),
        Some("Three of mine, three of yours. Begin?")
    );

    // Play-In-Editor starts cleanly, steps without error, and stops with 0 authoring state leak
    let snapshot_before_play = studio.doc.clone();
    studio.start_play().unwrap();
    assert!(studio.pie.is_some());
    studio.step_play(1.0 / 60.0, glam::Vec2::new(0.0, -1.0));
    studio.stop_play();
    assert_eq!(studio.doc, snapshot_before_play);
    assert!(!studio.undo.is_dirty());
}
