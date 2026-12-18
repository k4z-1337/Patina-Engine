//! End-to-end acceptance & display-list regression suite for `T-115`:
//! Game-agnostic Patina Studio `"Practice Trial / Tactical Challenge"` `.pscript` starter recipe (`T-114` section 5).

use engine_editor::{BehaviorTemplateKind, StudioState};
use engine_scene::validate_scene;
use std::collections::BTreeMap;

use engine_script::{
    BehaviorRegistry, InteractionIntent, PRACTICE_TRIAL_TEMPLATE, ScriptCard, ScriptCardKind,
    ScriptRuntime, ScriptValue, UiActionIntent, build_cards_from_ast, compile_pscript,
    parse_pscript,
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
        0xf9a02fd5dc574c88u64,
        0x4cf3631fbfe87b91u64,
        0xae17da8a361f6917u64,
        0x3fcf29a0de922f68u64,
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
            "PRACTICE_TRIAL_TEMPLATE must have 0 Raw (SourceBacked) fallback cards, found: {card:?}"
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
fn t115_recipe_source_is_strict_ascii_85_ligature_free_zero_raw_cards_and_game_agnostic() {
    assert_game_agnostic_and_ligature_free("PRACTICE_TRIAL_TEMPLATE", PRACTICE_TRIAL_TEMPLATE);
    for (idx, line) in PRACTICE_TRIAL_TEMPLATE.lines().enumerate() {
        assert!(
            line.len() <= 85,
            "PRACTICE_TRIAL_TEMPLATE line {} exceeds 85 chars ({}): {line}",
            idx + 1,
            line.len()
        );
    }

    let tpl = BehaviorTemplateKind::PracticeTrial;
    assert!(BehaviorTemplateKind::ALL.contains(&tpl));
    assert_eq!(tpl.label(), "Practice Trial / Tactical Challenge");
    assert_eq!(tpl.default_asset_path(), "behaviors/practice_trial.pscript");
    assert_game_agnostic_and_ligature_free("PracticeTrial.label", tpl.label());
    assert_game_agnostic_and_ligature_free("PracticeTrial.summary", tpl.summary());

    let reg = BehaviorRegistry::with_patina_defaults();
    let manual = reg.offline_manual();
    let entry = manual
        .iter()
        .find(|e| e.symbol == "Recipe: Practice Trial")
        .expect("missing F1 offline manual entry `Recipe: Practice Trial`");
    assert_eq!(entry.kind_badge, "Recipe");
    assert_eq!(entry.provider, "patina.recipes 1.0");
    assert_game_agnostic_and_ligature_free("ManualEntry.breadcrumb", &entry.breadcrumb);
    assert_game_agnostic_and_ligature_free("ManualEntry.summary", &entry.summary);
    assert_game_agnostic_and_ligature_free("ManualEntry.signature", &entry.signature);
    assert_eq!(entry.example_pscript, PRACTICE_TRIAL_TEMPLATE);
    for (pname, pty, pdesc) in &entry.params {
        assert_game_agnostic_and_ligature_free("ManualEntry.param.name", pname);
        assert_game_agnostic_and_ligature_free("ManualEntry.param.type", pty);
        assert_game_agnostic_and_ligature_free("ManualEntry.param.desc", pdesc);
    }

    let (ast_opt, parse_diags) = parse_pscript(PRACTICE_TRIAL_TEMPLATE);
    assert!(parse_diags.is_empty(), "parse diagnostics: {parse_diags:?}");
    let ast = ast_opt.expect("AST present");
    let groups = build_cards_from_ast(&ast, PRACTICE_TRIAL_TEMPLATE);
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
        "Inspecting the Practice Ring (`on interact`) must contain 0 SetState/ActionCall/AfterTicks mutations"
    );

    let mut action_says = Vec::new();
    let mut action_mutations = 0usize;
    collect_cards_and_assert_no_raw(&groups[1].cards, &mut action_says, &mut action_mutations);
    assert!(
        action_mutations >= 4,
        "`on ui_action` must model start, advance_bout, safe_exit, and cycle transitions"
    );

    let compiled = compile_pscript(
        "behaviors/practice_trial.pscript",
        PRACTICE_TRIAL_TEMPLATE,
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
fn t115_pie_loopback_prep_gate_staged_bouts_safe_exit_daily_once_bonus_and_checkpoint_restart() {
    // 1. Prep-gate check (`prep_ready = false`): refuses bout entry with 0 state mutations.
    {
        let reg = BehaviorRegistry::with_patina_defaults();
        let art = compile_pscript(
            "behaviors/practice_trial.pscript",
            PRACTICE_TRIAL_TEMPLATE,
            &reg,
        )
        .artifact
        .expect("compiled PracticeTrial");
        let mut rt = ScriptRuntime::new();
        rt.register_behavior(art);
        rt.register_session("local", 1);
        let mut params = BTreeMap::new();
        params.insert("prep_ready".to_owned(), ScriptValue::Bool(false));
        rt.spawn_instance(10, "behaviors/practice_trial.pscript", params)
            .unwrap();

        let state_before = rt.checkpoint();
        let out_int = rt.step_tick(
            1,
            &[InteractionIntent {
                session: "local".to_owned(),
                sequence: 1,
                target: 10,
            }],
            None,
        );
        assert!(out_int.diagnostics.is_empty());
        assert_eq!(
            out_int
                .dialogue
                .iter()
                .map(|d| d.text.as_str())
                .collect::<Vec<_>>(),
            vec![
                "Village Practice Ring",
                "Two staged bouts. Zero wager, safe exit.",
                "Prep first: ready squad and pack first.",
            ]
        );

        let out_start = rt.step_tick_with_ui_actions(
            2,
            &[],
            &[UiActionIntent {
                session: "local".to_owned(),
                sequence: 2,
                target: 10,
                verb: "start".to_owned(),
                arg: String::new(),
            }],
            None,
        );
        assert!(out_start.diagnostics.is_empty());
        assert_eq!(out_start.dialogue.len(), 1);
        assert_eq!(
            out_start.dialogue[0].text,
            "Prep first: ready squad and pack first."
        );
        let state_after = rt.checkpoint();
        assert_eq!(
            state_before.instances[&10].state,
            state_after.instances[&10].state
        );
    }

    // 2. Full PIE LoopbackTransport flow on `Practice Trial` starter scene.
    let mut studio = StudioState::new_with_sample();
    studio.open_practice_trial_scene();

    assert_eq!(studio.doc.name, "Practice Trial");
    assert!(
        studio.problems.is_empty(),
        "Practice Trial scene must load with Problems 0: {:?}",
        studio.problems
    );
    let scene_issues = validate_scene(&studio.doc, &studio.registry, &studio.prefabs, &[]);
    assert!(scene_issues.is_empty(), "scene issues: {scene_issues:?}");
    let scene_json = serde_json::to_string_pretty(&studio.doc).expect("serialize scene json");
    assert_game_agnostic_and_ligature_free("practice_trial.scene.json", &scene_json);

    let ring_id = studio.selected_entity.expect("Practice Ring Post selected");
    let rkey = ring_id.0.to_string();
    let authored_before = studio.doc.clone();
    studio.start_play().expect("start PIE");

    let ckpt_initial: serde_json::Value =
        serde_json::from_str(&studio.export_play_checkpoint_json().unwrap()).unwrap();
    let open_1 = studio.interact_with_entity_in_play_all_lines(ring_id);
    assert_eq!(
        only_texts(&open_1),
        vec![
            "Village Practice Ring",
            "Two staged bouts. Zero wager, safe exit.",
            "Practice costs nothing but focus. Begin?",
            "No trial logged yet. Practice anytime.",
        ]
    );
    let log_0 = studio.send_ui_action_in_play(ring_id, "read_log", "");
    assert_eq!(
        only_texts(&log_0),
        vec!["No trial logged yet. Practice anytime."]
    );
    let ckpt_after_reads: serde_json::Value =
        serde_json::from_str(&studio.export_play_checkpoint_json().unwrap()).unwrap();
    assert_eq!(
        ckpt_initial["instances"][&rkey]["state"], ckpt_after_reads["instances"][&rkey]["state"],
        "Inspecting ring or log must mutate 0 state flags"
    );
    assert_eq!(ckpt_initial["timers"], ckpt_after_reads["timers"]);

    let b1 = studio.send_ui_action_in_play(ring_id, "start", "");
    assert_eq!(
        only_texts(&b1),
        vec!["BOUT 1 of 2: Opening stance engaged."]
    );
    let exited = studio.send_ui_action_in_play(ring_id, "safe_exit", "");
    assert_eq!(
        only_texts(&exited),
        vec!["Safe exit: 0 penalty, squad restored."]
    );
    let ckpt_exited: serde_json::Value =
        serde_json::from_str(&studio.export_play_checkpoint_json().unwrap()).unwrap();
    assert_eq!(
        ckpt_exited["instances"][&rkey]["state"]["bout_stage"],
        serde_json::json!({ "Int": 0 })
    );
    assert_eq!(
        ckpt_exited["instances"][&rkey]["state"]["daily_clear"],
        serde_json::json!({ "Bool": false })
    );

    let b1_retry = studio.send_ui_action_in_play(ring_id, "start", "");
    assert_eq!(
        only_texts(&b1_retry),
        vec!["BOUT 1 of 2: Opening stance engaged."]
    );
    let saved_mid_json = studio.export_play_checkpoint_json().unwrap();
    studio.stop_play();

    let mut restarted = StudioState::new_with_sample();
    restarted.open_practice_trial_scene();
    let restarted_ring = restarted.selected_entity.unwrap();
    assert_eq!(ring_id, restarted_ring);
    restarted
        .start_play_from_checkpoint_json(&saved_mid_json)
        .expect("restore mid-bout checkpoint");

    let mid_inspect = restarted.interact_with_entity_in_play_all_lines(restarted_ring);
    assert_eq!(
        only_texts(&mid_inspect),
        vec![
            "Village Practice Ring",
            "Two staged bouts. Zero wager, safe exit.",
            "BOUT 1 of 2: Opening stance engaged.",
        ]
    );
    let b2 = restarted.send_ui_action_in_play(restarted_ring, "advance_bout", "");
    assert_eq!(only_texts(&b2), vec!["BOUT 2 of 2: Final bout engaged."]);

    let first_clear = restarted.send_ui_action_in_play(restarted_ring, "advance_bout", "");
    assert_eq!(
        only_texts(&first_clear),
        vec![
            "Trial cleared! Restored and bonus logged.",
            "LOGGED  Practice Trial - two bouts cleared.",
        ]
    );
    let ckpt_cleared: serde_json::Value =
        serde_json::from_str(&restarted.export_play_checkpoint_json().unwrap()).unwrap();
    let st_clr = &ckpt_cleared["instances"][&rkey]["state"];
    assert_eq!(st_clr["bout_stage"], serde_json::json!({ "Int": 0 }));
    assert_eq!(st_clr["daily_clear"], serde_json::json!({ "Bool": true }));
    assert_eq!(st_clr["bonus_claimed"], serde_json::json!({ "Bool": true }));

    let rep_b1 = restarted.send_ui_action_in_play(restarted_ring, "start", "");
    assert_eq!(
        only_texts(&rep_b1),
        vec!["BOUT 1 of 2: Opening stance engaged."]
    );
    let rep_b2 = restarted.send_ui_action_in_play(restarted_ring, "advance_bout", "");
    assert_eq!(
        only_texts(&rep_b2),
        vec!["BOUT 2 of 2: Final bout engaged."]
    );
    let rep_clear = restarted.send_ui_action_in_play(restarted_ring, "advance_bout", "");
    assert_eq!(
        only_texts(&rep_clear),
        vec![
            "Repeat clear! Restored, 0 extra payout.",
            "LOGGED  Practice Trial - two bouts cleared.",
        ]
    );
    let ckpt_rep: serde_json::Value =
        serde_json::from_str(&restarted.export_play_checkpoint_json().unwrap()).unwrap();
    assert_eq!(
        ckpt_cleared["instances"][&rkey]["state"], ckpt_rep["instances"][&rkey]["state"],
        "Repeat clear must keep daily_clear/bonus_claimed unchanged with 0 extra payout"
    );

    restarted.stop_play();
    assert_eq!(restarted.doc, authored_before);
    assert!(!restarted.undo.is_dirty());
}

#[cfg(not(target_family = "wasm"))]
#[test]
fn t115_in_builder_f1_recipe_preview_and_egui_cards_display_list_have_zero_ligatures_or_clipping() {
    use egui::epaint::{Shape, TextShape};
    use egui::{Pos2, RawInput, Rect, TextureOptions, vec2};
    use engine_editor::theme::install_studio_fonts;
    use engine_editor::ui::{StudioUiInteraction, draw_studio_ui};
    use engine_editor::viewport_gpu::StudioAtlasData;

    fn collect(shape: Shape, clip: Rect, out: &mut Vec<(TextShape, Rect)>) {
        match shape {
            Shape::Vec(inner) => {
                for child in inner {
                    collect(child, clip, out);
                }
            }
            Shape::Text(text) => out.push((text, clip)),
            _ => {}
        }
    }

    for (w, h) in [(1440.0f32, 900.0f32), (1024.0f32, 640.0f32)] {
        let mut studio = StudioState::new_with_sample();
        studio.apply_practice_trial_cards_showcase();
        studio
            .scripts
            .open_help_for_symbol("Recipe: Practice Trial");
        if (w - 1024.0).abs() < 1.0 {
            studio.scripts.help_query = "Tactical Challenge".to_owned();
        }
        assert_eq!(
            studio
                .scripts
                .example_preview
                .as_ref()
                .and_then(|p| p.latest_line.as_deref()),
            Some("No trial logged yet. Practice anytime.")
        );

        let ctx = egui::Context::default();
        install_studio_fonts(&ctx);
        ctx.set_pixels_per_point(1.0);
        let atlas = StudioAtlasData::build();
        let atlas_tex = ctx.load_texture(
            "t115_atlas",
            atlas.to_egui_color_image(),
            TextureOptions::NEAREST,
        );
        let vp_img = egui::ColorImage::filled([640, 360], egui::Color32::from_rgb(40, 70, 40));
        let vp_tex = ctx.load_texture("t115_vp", vp_img, TextureOptions::NEAREST);

        let mut ui_state = StudioUiInteraction::new();
        let screen = Rect::from_min_size(Pos2::ZERO, vec2(w, h));
        let mut draw = |studio: &mut StudioState, click: Option<Pos2>| {
            let mut raw = RawInput {
                screen_rect: Some(screen),
                predicted_dt: 1.0 / 60.0,
                ..Default::default()
            };
            if let Some(pos) = click {
                raw.events.push(egui::Event::PointerMoved(pos));
                raw.events
                    .extend([true, false].map(|pressed| egui::Event::PointerButton {
                        pos,
                        button: egui::PointerButton::Primary,
                        pressed,
                        modifiers: egui::Modifiers::NONE,
                    }));
            }
            raw.viewports
                .entry(egui::ViewportId::ROOT)
                .or_default()
                .native_pixels_per_point = Some(1.0);
            let mut out = ctx.run_ui(raw, |root_ui| {
                draw_studio_ui(
                    root_ui,
                    studio,
                    &mut ui_state,
                    vp_tex.id(),
                    atlas_tex.id(),
                    1.0 / 60.0,
                );
            });
            out.textures_delta.clear();
            let mut texts = Vec::new();
            for cs in out.shapes {
                collect(cs.shape, cs.clip_rect.intersect(screen), &mut texts);
            }
            texts
        };

        draw(&mut studio, None);
        let texts = draw(&mut studio, None);
        let rendered: Vec<_> = texts.iter().map(|(t, _)| t.galley.text()).collect();
        let labels = |name: &str| {
            texts
                .iter()
                .filter(|(t, _)| t.galley.text() == name)
                .map(|(t, clip)| {
                    let bounds = t.galley.rect.translate(t.pos.to_vec2());
                    assert!(
                        bounds.width() > 0.
                            && bounds.height() > 0.
                            && clip.expand(1.).contains_rect(bounds),
                        "{w}x{h} clipped {name:?} at {bounds:?} within {clip:?}"
                    );
                    bounds
                })
                .collect::<Vec<_>>()
        };
        let one = |name: &str| {
            let matches = labels(name);
            assert_eq!(matches.len(), 1, "{w}x{h} expected one {name:?}");
            matches[0]
        };

        // The compact rail replaces the outline. Its filtered result and article
        // both name the recipe, so the result alone cannot satisfy this check.
        let compact = w < 1180.;
        let toggle = one("Help  F1");
        let row = [one("Outline"), one("Cards"), one("Find"), toggle];
        assert!(
            row.windows(2).all(|pair| pair[0].right() <= pair[1].left()
                && pair[0].top() <= pair[1].center().y
                && pair[0].bottom() >= pair[1].center().y),
            "{w}x{h} script strip {row:?}"
        );
        // The title menu also has a Help label.
        let header = labels("Help")
            .into_iter()
            .find(|r| r.top() > toggle.bottom() && r.left() > w / 2.)
            .expect("right-hand Help header below script controls");
        let search = one(if compact {
            "Tactical Challenge"
        } else {
            "Search the manual"
        });
        let topics = labels("Recipe: Practice Trial");
        let (list, article) = match (compact, topics.as_slice()) {
            (true, [result, title]) => (*result, *title),
            (false, [title]) => (one("Browse topics"), *title),
            _ => panic!("{w}x{h} unexpected recipe headings {topics:?}"),
        };
        let run = one("Run example");
        let preview = one("No trial logged yet. Practice anytime.");
        let cards = one("When someone interacts");
        if compact {
            assert!(labels("Show on Map").is_empty());
        } else {
            assert!(one("Show on Map").right() < cards.left());
        }
        assert!(cards.right() < header.left());
        assert!((article.left() - header.left()).abs() <= 14. && article.right() <= w - 40.);
        let ordered = [toggle, header, search, list, article, run, preview];
        assert!(
            ordered
                .windows(2)
                .all(|pair| pair[0].bottom() <= pair[1].top()),
            "{w}x{h} overlapping or misplaced Help controls {ordered:?}"
        );

        // Click the actual displayed positions of the manual and toolbar controls.
        let source = studio.scripts.active_doc().unwrap().source.clone();
        studio.scripts.example_preview = None;
        draw(&mut studio, Some(run.center()));
        assert_eq!(
            studio
                .scripts
                .example_preview
                .as_ref()
                .and_then(|p| p.latest_line.as_deref()),
            Some("No trial logged yet. Practice anytime.")
        );
        assert_eq!(studio.scripts.active_doc().unwrap().source, source);
        draw(&mut studio, Some(toggle.center()));
        let closed = draw(&mut studio, None);
        assert!(!closed.iter().any(|(t, _)| t.galley.text() == "Run example"));
        assert!(closed.iter().any(|(t, _)| t.galley.text() == "Show on Map"));
        draw(&mut studio, Some(toggle.center()));
        let reopened = draw(&mut studio, None);
        assert!(studio.scripts.help_visible(compact));
        assert!(
            reopened
                .iter()
                .any(|(t, _)| t.galley.text() == "Run example")
        );
        for expected in [
            "practice_trial.pscript",
            "Recipe: Practice Trial",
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
