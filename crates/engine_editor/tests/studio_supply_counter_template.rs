//! End-to-end acceptance tests for `T-88` Patina Studio Supply Counter & Rest Waystation
//! creator templates (`SUPPLY_COUNTER_TEMPLATE`, `REST_WAYSTATION_TEMPLATE`,
//! `"Supply Waystation"` starter scene, and exact offline `F1` manual recipes).

use std::collections::BTreeMap;

use engine_editor::{BehaviorTemplateKind, PendingDestructiveAction, StudioModal, StudioState};
use engine_scene::validate_scene;
use engine_script::{
    BehaviorRegistry, InteractionIntent, REST_WAYSTATION_TEMPLATE, SUPPLY_COUNTER_TEMPLATE,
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

fn fnv1a64(bytes: &[u8]) -> u64 {
    let mut h: u64 = 0xcbf2_9ce4_8422_2325;
    for &b in bytes {
        h ^= u64::from(b);
        h = h.wrapping_mul(0x0000_0100_0000_01b3);
    }
    h
}

#[test]
fn supply_and_waystation_templates_are_game_agnostic_ligature_safe_strict_ascii_under_85_chars() {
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
        0xd6e851826dfb0aa6u64,
        0x3e365f776d9dc6d2u64,
        0xb76d1e3b712c8191u64,
        0x024f593aa748ad40u64,
        0x8b699f618bb7e01au64,
        0x66355e01f44e3806u64,
        0x17cbb1a98618c830u64,
    ];

    for header_item in [
        "# - Counter NPC:",
        "# - Currency state: [balance]",
        "# - Solo good: [good], price [n]",
        "[grant action]",
        "# - Bundle: [bundle]",
        "# - Sold-out rule: if [stock] is 0",
        "# - Guard order: 1. stock first, 2. coin check, 3. spend and grant together.",
    ] {
        assert!(
            SUPPLY_COUNTER_TEMPLATE.contains(header_item),
            "SUPPLY_COUNTER_TEMPLATE missing bracket fill-in header item `{header_item}`"
        );
    }

    for header_item in [
        "# - Keeper NPC:",
        "# - Rest action: [rest action]",
        "# - Cost: none.",
        "# - Local state: rested_here",
    ] {
        assert!(
            REST_WAYSTATION_TEMPLATE.contains(header_item),
            "REST_WAYSTATION_TEMPLATE missing bracket fill-in header item `{header_item}`"
        );
    }

    for (name, src) in [
        ("SUPPLY_COUNTER_TEMPLATE", SUPPLY_COUNTER_TEMPLATE),
        ("REST_WAYSTATION_TEMPLATE", REST_WAYSTATION_TEMPLATE),
    ] {
        assert!(
            src.is_ascii(),
            "{name} must be strict ASCII (no precomposed ligature glyphs)"
        );
        for lig in [">=", "<=", "!=", "->"] {
            assert!(
                !src.contains(lig),
                "{name} must remain free of Hack font ligature pair `{lig}`"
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
}

#[test]
fn supply_counter_guard_order_price_boundaries_bundle_atomicity_and_waystation_free_rest() {
    let reg = BehaviorRegistry::with_patina_defaults();
    let counter_art = compile_pscript("supply_counter.pscript", SUPPLY_COUNTER_TEMPLATE, &reg)
        .artifact
        .expect("compiled SupplyCounter");
    let waystation_art = compile_pscript("rest_waystation.pscript", REST_WAYSTATION_TEMPLATE, &reg)
        .artifact
        .expect("compiled RestWaystation");

    // 1. Guard 1: stock == 0 refuses BEFORE coin check (even with huge balance), 0 side effects
    {
        let mut rt = ScriptRuntime::new();
        rt.register_behavior(counter_art.clone());
        rt.register_session("local", 1);
        let mut params = BTreeMap::new();
        params.insert("stock_count".to_owned(), ScriptValue::Int(0));
        params.insert("buyer_balance".to_owned(), ScriptValue::Int(999));
        rt.spawn_instance(10, "supply_counter.pscript", params)
            .unwrap();

        let state_before = rt.checkpoint();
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
        assert_eq!(out.dialogue[0].text, "Out of stock. Nothing spent today.");
        assert!(out.commands.is_empty(), "0 quest flags or commands emitted");
        let state_after = rt.checkpoint();
        assert_eq!(
            state_before.instances[&10].state, state_after.instances[&10].state,
            "stock 0 refusal must mutate 0 local state fields"
        );
    }

    // 2. Solo boundary tests: balance = price - 1 (39), price (40), price + 1 (41)
    for (balance, should_spend, expected_line) in [
        (39_i64, false, "Coin short. Nothing spent, nothing sold."),
        (40_i64, true, "Sold. One pack item, coin tallied true."),
        (41_i64, true, "Sold. One pack item, coin tallied true."),
    ] {
        let mut rt = ScriptRuntime::new();
        rt.register_behavior(counter_art.clone());
        rt.register_session("local", 1);
        let mut params = BTreeMap::new();
        params.insert("solo_price".to_owned(), ScriptValue::Int(40));
        params.insert("buyer_balance".to_owned(), ScriptValue::Int(balance));
        params.insert("stock_count".to_owned(), ScriptValue::Int(2));
        params.insert("choose_bundle".to_owned(), ScriptValue::Bool(false));
        rt.spawn_instance(10, "supply_counter.pscript", params)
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
        assert_eq!(out.dialogue[0].text, expected_line);
        assert!(out.commands.is_empty(), "0 quest flags mutated");
        let after = rt.checkpoint();
        let fields = &after.instances[&10].state;
        if !should_spend {
            assert_eq!(
                before.instances[&10].state, *fields,
                "balance < price ({balance} < 40) must change 0 coins, 0 goods, 0 flags, and 0 local state"
            );
        } else {
            assert_eq!(fields.get("coins_spent"), Some(&ScriptValue::Int(40)));
            assert_eq!(fields.get("doses_granted"), Some(&ScriptValue::Int(1)));
            assert_eq!(fields.get("stock_sold"), Some(&ScriptValue::Int(1)));
        }
    }

    // 3. Bundle boundary tests (224, 225, 226 for 3-dose bundle): one check, one spend, all-or-nothing
    for (balance, should_spend, expected_line) in [
        (224_i64, false, "Coin short. Nothing spent, nothing sold."),
        (225_i64, true, "Bundle sold. Coin tallied, all in one go."),
        (226_i64, true, "Bundle sold. Coin tallied, all in one go."),
    ] {
        let mut rt = ScriptRuntime::new();
        rt.register_behavior(counter_art.clone());
        rt.register_session("local", 1);
        let mut params = BTreeMap::new();
        params.insert("solo_price".to_owned(), ScriptValue::Int(90));
        params.insert("bundle_price".to_owned(), ScriptValue::Int(225));
        params.insert("bundle_doses".to_owned(), ScriptValue::Int(3));
        params.insert("buyer_balance".to_owned(), ScriptValue::Int(balance));
        params.insert("stock_count".to_owned(), ScriptValue::Int(1));
        params.insert("choose_bundle".to_owned(), ScriptValue::Bool(true));
        rt.spawn_instance(10, "supply_counter.pscript", params)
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
        assert_eq!(out.dialogue[0].text, expected_line);
        assert!(out.commands.is_empty(), "0 quest flags mutated");
        let after = rt.checkpoint();
        let fields = &after.instances[&10].state;
        if !should_spend {
            assert_eq!(
                before.instances[&10].state, *fields,
                "bundle balance < price (224 < 225) must sell 0 doses (never a part-bundle) and spend 0"
            );
        } else {
            assert_eq!(fields.get("coins_spent"), Some(&ScriptValue::Int(225)));
            assert_eq!(fields.get("doses_granted"), Some(&ScriptValue::Int(3)));
            assert_eq!(fields.get("stock_sold"), Some(&ScriptValue::Int(1)));

            // Second attempt hits stock_sold == stock_count first -> sold-out refusal, 0 extra spend
            let out2 = rt.step_tick(
                2,
                &[InteractionIntent {
                    session: "local".to_owned(),
                    sequence: 2,
                    target: 10,
                }],
                None,
            );
            assert_eq!(out2.dialogue[0].text, "Out of stock. Nothing spent today.");
            assert_eq!(
                rt.checkpoint().instances[&10].state.get("coins_spent"),
                Some(&ScriptValue::Int(225))
            );
        }
    }

    // 4. Talk-only browse mode (`browse_only = true`) sells nothing and greets -> repeat line
    {
        let mut rt = ScriptRuntime::new();
        rt.register_behavior(counter_art);
        rt.register_session("local", 1);
        let mut params = BTreeMap::new();
        params.insert("browse_only".to_owned(), ScriptValue::Bool(true));
        rt.spawn_instance(10, "supply_counter.pscript", params)
            .unwrap();

        let g1 = rt.step_tick(
            1,
            &[InteractionIntent {
                session: "local".to_owned(),
                sequence: 1,
                target: 10,
            }],
            None,
        );
        assert_eq!(
            g1.dialogue[0].text,
            "Counter open. Solo or bundle, coin checked first."
        );
        let g2 = rt.step_tick(
            2,
            &[InteractionIntent {
                session: "local".to_owned(),
                sequence: 2,
                target: 10,
            }],
            None,
        );
        assert_eq!(
            g2.dialogue[0].text,
            "Back again? Coin checked before any spend."
        );
    }

    // 5. Rest Waystation: rest, rest again, and decline — 0 cost, 0 quest flags, identical quest state
    {
        let mut rt = ScriptRuntime::new();
        rt.register_behavior(waystation_art.clone());
        rt.register_session("local", 1);
        rt.spawn_instance(20, "rest_waystation.pscript", BTreeMap::new())
            .unwrap();

        let r1 = rt.step_tick(
            1,
            &[InteractionIntent {
                session: "local".to_owned(),
                sequence: 1,
                target: 20,
            }],
            None,
        );
        assert_eq!(
            r1.dialogue[0].text,
            "Rest here. No coin, no tally, just rest."
        );
        assert!(r1.commands.is_empty());

        let r2 = rt.step_tick(
            2,
            &[InteractionIntent {
                session: "local".to_owned(),
                sequence: 2,
                target: 20,
            }],
            None,
        );
        assert_eq!(
            r2.dialogue[0].text,
            "Rested and ready. The road is yours again."
        );
        assert!(r2.commands.is_empty());

        let mut rt_dec = ScriptRuntime::new();
        rt_dec.register_behavior(waystation_art);
        rt_dec.register_session("local", 1);
        let mut dec_params = BTreeMap::new();
        dec_params.insert("decline_rest".to_owned(), ScriptValue::Bool(true));
        rt_dec
            .spawn_instance(21, "rest_waystation.pscript", dec_params)
            .unwrap();
        let before_dec = rt_dec.checkpoint();
        let r3 = rt_dec.step_tick(
            1,
            &[InteractionIntent {
                session: "local".to_owned(),
                sequence: 1,
                target: 21,
            }],
            None,
        );
        assert_eq!(
            r3.dialogue[0].text,
            "No rest taken. The bench keeps your place."
        );
        assert!(r3.commands.is_empty());
        assert_eq!(
            before_dec.instances[&21].state,
            rt_dec.checkpoint().instances[&21].state,
            "declining rest must change nothing at all"
        );
    }
}

#[test]
fn supply_waystation_scene_loads_cleanly_guards_dirty_edits_plays_and_exposes_exact_f1_recipes() {
    let mut studio = StudioState::new_with_sample();

    // Dirty scene edit prompts Save / Discard / Cancel before replacing with Supply Waystation
    studio.paint_tile_at(IVec2::new(0, 0), None).unwrap();
    assert!(studio.has_any_unsaved_changes());
    studio.request_open_supply_template();
    assert_eq!(
        studio.modal,
        Some(StudioModal::UnsavedChangesPrompt {
            pending: PendingDestructiveAction::OpenSupplyTemplate
        })
    );
    studio.confirm_discard_and_continue().unwrap();

    assert_eq!(studio.doc.name, "Supply Waystation");
    assert!(!studio.has_any_unsaved_changes());
    assert!(
        studio.problems.is_empty(),
        "Supply Waystation must validate with Problems 0: {:?}",
        studio.problems
    );
    let scene_issues = validate_scene(&studio.doc, &studio.registry, &studio.prefabs, &[]);
    assert!(
        scene_issues.is_empty(),
        "Supply Waystation must validate with 0 scene issues: {scene_issues:?}"
    );
    assert!(BehaviorTemplateKind::ALL.contains(&BehaviorTemplateKind::SupplyCounter));
    assert!(BehaviorTemplateKind::ALL.contains(&BehaviorTemplateKind::RestWaystation));

    // Verify exact §5 F1 offline recipe titles, boundary instructions, and ligature safety
    let manual = studio.scripts.drafts.behavior_registry.offline_manual();
    for recipe_sym in [
        "Recipe: Supply Counter (Coin-Checked)",
        "Recipe: Rest Waystation (No-Cost Rest)",
    ] {
        let entry = manual
            .iter()
            .find(|e| e.symbol == recipe_sym)
            .unwrap_or_else(|| panic!("missing offline F1 manual entry `{recipe_sym}`"));
        assert_eq!(entry.kind_badge, "Recipe");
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

    let supply_entry = manual
        .iter()
        .find(|e| e.symbol == "Recipe: Supply Counter (Coin-Checked)")
        .unwrap();
    assert!(supply_entry.summary.contains("price - 1"));
    assert!(supply_entry.summary.contains("price + 1"));

    studio.scripts.selected_manual_symbol = "Recipe: Supply Counter (Coin-Checked)".to_owned();
    studio.scripts.run_selected_manual_example().unwrap();
    assert_eq!(
        studio
            .scripts
            .example_preview
            .as_ref()
            .unwrap()
            .latest_line
            .as_deref(),
        Some("Sold. One pack item, coin tallied true.")
    );

    studio.scripts.selected_manual_symbol = "Recipe: Rest Waystation (No-Cost Rest)".to_owned();
    studio.scripts.run_selected_manual_example().unwrap();
    assert_eq!(
        studio
            .scripts
            .example_preview
            .as_ref()
            .unwrap()
            .latest_line
            .as_deref(),
        Some("Rest here. No coin, no tally, just rest.")
    );

    let snapshot_before_play = studio.doc.clone();
    studio.start_play().unwrap();
    assert!(studio.pie.is_some());
    studio.step_play(1.0 / 60.0, glam::Vec2::new(1.0, 0.0));
    studio.stop_play();
    assert_eq!(studio.doc, snapshot_before_play);
    assert!(!studio.undo.is_dirty());
}
