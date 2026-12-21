//! The first-steps checklist on both doors: a person working in the drawn Studio and an agent
//! over a real bridge advance one checklist, and each sees the other's progress.
use super::{Client, MAIN, StudioState, Value, json, publish_layout, request};
use crate::ui::draw_studio_ui;
use crate::ui::place_browser_tests::Window;
use egui::{Event, Modifiers, PointerButton, Pos2, vec2};
use engine_scene::first_steps::Step;
use std::sync::Arc;

fn studio_window() -> Window {
    Window::new(
        |ui, _, s, st| {
            draw_studio_ui(
                ui,
                s,
                st,
                egui::TextureId::default(),
                egui::TextureId::default(),
                0.,
            );
        },
        vec2(1280., 800.),
    )
}

fn call(c: &mut Client, studio: &mut StudioState, tool: &str, args: Value) -> Value {
    let result = c.rpc(
        studio,
        "tools/call",
        json!({"name": tool, "arguments": args}),
    );
    assert_eq!(result["isError"], false, "{tool}: {result}");
    result["structuredContent"].clone()
}

fn revision(c: &mut Client, studio: &mut StudioState) -> Value {
    call(c, studio, "history_list", json!({}))["revision"].clone()
}

/// What the agent reads: the checklist in `display.studio`, after a present of `w`'s frame.
fn agent_reads(c: &mut Client, studio: &mut StudioState, w: &Window, frame: u64) -> Value {
    publish_layout(studio, frame, w.ui_state());
    let view = c.read(studio);
    let steps = view["display"]["studio"]["first_steps"].clone();
    assert_eq!(steps["version"], 1, "{view}");
    steps
}

fn agent_done(steps: &Value, step: Step) -> bool {
    let row = &steps["steps"][Step::ALL.iter().position(|&s| s == step).unwrap()];
    assert_eq!(row["id"], step.id());
    assert_eq!(
        row["label"],
        step.label(),
        "the agent reads the person's text"
    );
    row["done"].as_bool().unwrap()
}

/// What the person reads in the open card, by its accessible names.
fn person_sees(w: &mut Window, studio: &mut StudioState, step: Step, done: bool) {
    // A card that just opened is measured on its first frame and drawn on the next.
    w.wait(studio, 2);
    let mark = if done { "Done: " } else { "To do: " };
    w.rect_where(step.label(), |label, _, _| {
        label.starts_with(mark) && label.contains(step.label())
    });
}

fn press(at: Pos2, pressed: bool, modifiers: Modifiers) -> Event {
    Event::PointerButton {
        pos: at,
        button: PointerButton::Primary,
        pressed,
        modifiers,
    }
}

fn click_cell(w: &mut Window, studio: &mut StudioState, at: Pos2) {
    w.frame(studio, vec![Event::PointerMoved(at)]);
    w.frame(studio, vec![press(at, true, Modifiers::NONE)]);
    w.frame(studio, vec![press(at, false, Modifiers::NONE)]);
}

fn shortcut(w: &mut Window, studio: &mut StudioState, key: egui::Key, chord: Modifiers) {
    for pressed in [true, false] {
        let modifiers = if pressed { chord } else { Modifiers::NONE };
        w.frame(
            studio,
            vec![
                Event::ModifiersChanged(modifiers),
                Event::Key {
                    key,
                    physical_key: None,
                    pressed,
                    repeat: false,
                    modifiers,
                },
            ],
        );
    }
}

fn controls(view: &Value, patch: Value, dry_run: bool) -> Value {
    request(
        view,
        json!({"op": "viewport.studio", "controls": patch}),
        dry_run,
    )
}

#[test]
fn a_person_and_an_agent_advance_one_checklist_and_each_reads_the_other() {
    let project = tempfile::tempdir().unwrap();
    let private = tempfile::tempdir().unwrap();
    let sessions = private.path().join("s");
    let root = project.path();
    let mut seed = StudioState::new_with_sample();
    seed.bootstrap_and_open_sample_project(root).unwrap();
    drop(seed);
    let mut studio = StudioState::new_with_sample();
    let s = &mut studio;
    assert_eq!(s.first_steps().completed(), 0);
    s.open_project_directory(root).unwrap();
    s.start_sharing(Some(&sessions), Arc::new(|| {})).unwrap();
    let mut agent = Client::with_grants(s, &sessions, "artist", true, true);
    let mut w = studio_window();
    w.wait(s, 3);
    let mut frame = super::FIRST;

    // Opening the project was the first step; the toolbar says so to the person, and the
    // agent reads the same seven steps.
    w.rect_where("chip", |l, _, _| l == "First steps, 1 of 7 done");
    let read = agent_reads(&mut agent, s, &w, frame);
    assert_eq!(read["completed"], 1);
    assert_eq!(read["total"], 7);
    assert!(agent_done(&read, Step::Open) && !agent_done(&read, Step::Paint));

    // The agent opens the card for the person: previewed, applied, undone, as any control.
    let view = agent.read(s);
    assert_eq!(view["studio_controls"]["first_steps"], false);
    let preview = agent.viewport(s, controls(&view, json!({"first_steps": true}), true), true);
    assert_eq!(preview["studio_controls"]["first_steps"], true);
    assert!(!s.workspace.first_steps, "a preview changes nothing");
    let opened = agent.viewport(
        s,
        controls(&view, json!({"first_steps": true}), false),
        true,
    );
    assert!(s.workspace.first_steps);
    person_sees(&mut w, s, Step::Open, true);
    person_sees(&mut w, s, Step::Paint, false);
    assert!(w.shows("first_steps"));
    agent.viewport(
        s,
        request(&opened, json!({"op": "viewport.undo"}), false),
        true,
    );
    w.wait(s, 1);
    assert!(!s.workspace.first_steps && !w.shows("first_steps"));
    // The person opens it from the toolbar instead; the agent reads that too.
    w.click(s, "First steps, 1 of 7 done");
    assert!(s.workspace.first_steps);
    frame += 1;
    agent_reads(&mut agent, s, &w, frame);
    let view = agent.read(s);
    assert_eq!(view["studio_controls"]["first_steps"], true);
    assert!(
        view["display"]["studio"]["workspace"]["panels"]
            .as_array()
            .unwrap()
            .contains(&json!("first_steps")),
        "{view}"
    );

    // The person paints with the Brush, one click per cell, until five cells changed: a cell
    // that already held the tile changes nothing and counts nothing.
    w.key(s, egui::Key::B, Modifiers::NONE);
    assert_ne!(s.selected_tile_id, 0);
    let map = w.rect_where("map", |l, _, _| l.starts_with("Map viewport ("));
    let mut at = map.left_center() + vec2(80., 60.);
    let mut cells = Vec::new();
    let mut changed = 0;
    while s.first_steps().tiles_painted() < 5 {
        w.frame(s, vec![Event::PointerMoved(at)]);
        let cell = s.cursor_tile;
        if !cells.contains(&cell) {
            cells.push(cell);
            let before = s.doc.layer("Ground").unwrap().get_tile(cell);
            click_cell(&mut w, s, at);
            let after = s.doc.layer("Ground").unwrap().get_tile(cell);
            assert_eq!(after, s.selected_tile_id, "the click painted {cell}");
            changed += u32::from(before != after);
            assert_eq!(s.first_steps().tiles_painted(), changed.min(5));
        }
        at.x += 12.;
        assert!(at.x < map.center().x, "five cells change left of the card");
    }
    assert!(
        cells.len() > 5,
        "some cells already held the tile and counted nothing"
    );
    person_sees(&mut w, s, Step::Paint, true);
    frame += 1;
    let read = agent_reads(&mut agent, s, &w, frame);
    assert_eq!(read["tiles_painted"], 5);
    assert!(agent_done(&read, Step::Paint) && !agent_done(&read, Step::Place));

    // The agent places a character and renames it; the person's card ticks both.
    let rev = revision(&mut agent, s);
    let placed = call(
        &mut agent,
        s,
        "transaction_apply",
        json!({"expected_revision": rev, "label": "Place Wren", "dry_run": false,
            "edits": [{"op": "entity.spawn", "position": [48.0, 48.0], "name": "Wren"}]}),
    );
    let id = placed["created_entities"][0].as_str().unwrap().to_owned();
    person_sees(&mut w, s, Step::Place, true);
    person_sees(&mut w, s, Step::Edit, false);
    let rev = revision(&mut agent, s);
    call(
        &mut agent,
        s,
        "transaction_apply",
        json!({"expected_revision": rev, "label": "Rename Wren", "dry_run": false,
            "edits": [{"op": "component.set", "entity": id, "component": "engine.name",
                "field": "value", "value": "Ash"}]}),
    );
    person_sees(&mut w, s, Step::Edit, true);
    person_sees(&mut w, s, Step::Undo, false);

    // The person undoes their own last stroke with Ctrl+Z; the agent reads the step done.
    shortcut(&mut w, s, egui::Key::Z, Modifiers::COMMAND);
    frame += 1;
    let read = agent_reads(&mut agent, s, &w, frame);
    assert!(agent_done(&read, Step::Undo), "{read}");
    assert_eq!(read["tiles_painted"], 5, "a done step stays done");
    assert!(!agent_done(&read, Step::Save));

    // The agent saves, plays and stops; the person sees each.
    let rev = revision(&mut agent, s);
    call(
        &mut agent,
        s,
        "scene_save",
        json!({"expected_revision": rev}),
    );
    person_sees(&mut w, s, Step::Save, true);
    person_sees(&mut w, s, Step::Play, false);
    let view = agent.read(s);
    let playing = agent.viewport(s, controls(&view, json!({"playing": true}), false), true);
    assert!(s.pie.is_some());
    agent.viewport(
        s,
        controls(&playing, json!({"playing": false}), false),
        true,
    );
    assert!(s.pie.is_none());
    person_sees(&mut w, s, Step::Play, true);
    w.rect_where("chip", |l, _, _| l == "First steps, 7 of 7 done");
    frame += 1;
    let read = agent_reads(&mut agent, s, &w, frame);
    assert_eq!(read["completed"], 7);

    // An agent finds the checklist in the docs.
    let docs = call(
        &mut agent,
        s,
        "docs_search",
        json!({"query": "first_steps"}),
    );
    assert!(
        docs.to_string().contains("display.studio.first_steps"),
        "{docs}"
    );

    agent.close(s);
    s.stop_sharing();
    assert!(
        std::fs::read_to_string(root.join(MAIN))
            .unwrap()
            .contains("Ash"),
        "the agent's save wrote the shared map"
    );
}

#[test]
fn an_agents_paint_and_undo_and_a_persons_place_edit_save_and_play_share_the_checklist() {
    let project = tempfile::tempdir().unwrap();
    let private = tempfile::tempdir().unwrap();
    let sessions = private.path().join("s");
    let root = project.path();
    let mut seed = StudioState::new_with_sample();
    seed.bootstrap_and_open_sample_project(root).unwrap();
    drop(seed);
    let mut studio = StudioState::new_with_sample();
    let s = &mut studio;
    s.open_project_directory(root).unwrap();
    s.start_sharing(Some(&sessions), Arc::new(|| {})).unwrap();
    let mut agent = Client::connect(s, &sessions, "artist", true);
    let mut w = studio_window();
    w.wait(s, 3);
    w.click(s, "First steps, 1 of 7 done");
    let mut frame = super::FIRST;

    // The agent erases a painted cell, then paints five cells that change. The agent's reads
    // come before any Studio frame: the viewport answer counts the edits itself.
    let ground = s.doc.layer("Ground").unwrap();
    let painted = (-20..20)
        .flat_map(|x| (-20..20).map(move |y| [x, y]))
        .find(|&c| ground.get_tile(c.into()) != 0)
        .unwrap();
    let cells: Vec<[i32; 2]> = (0..6)
        .map(|x| [x, 6])
        .filter(|&c| c != painted)
        .take(5)
        .collect();
    let tile = (1..64)
        .find(|&t| cells.iter().all(|c| ground.get_tile((*c).into()) != t))
        .unwrap();
    let rev = revision(&mut agent, s);
    let erase = json!({"expected_revision": rev, "label": "Erase", "dry_run": false,
        "edits": [{"op": "tile.paint", "layer": "Ground", "cell": painted, "tile": 0}]});
    call(&mut agent, s, "transaction_apply", erase);
    assert_eq!(s.doc.layer("Ground").unwrap().get_tile(painted.into()), 0);
    frame += 1;
    let read = agent_reads(&mut agent, s, &w, frame);
    assert_eq!(read["tiles_painted"], 0, "erasing counts nothing: {read}");
    person_sees(&mut w, s, Step::Paint, false);
    let edits: Vec<_> = cells
        .iter()
        .map(|c| json!({"op": "tile.paint", "layer": "Ground", "cell": c, "tile": tile}))
        .collect();
    let rev = revision(&mut agent, s);
    call(
        &mut agent,
        s,
        "transaction_apply",
        json!({"expected_revision": rev, "label": "Paint", "dry_run": false, "edits": edits}),
    );
    frame += 1;
    let read = agent_reads(&mut agent, s, &w, frame);
    assert_eq!(read["tiles_painted"], 5, "{read}");
    person_sees(&mut w, s, Step::Paint, true);
    person_sees(&mut w, s, Step::Undo, false);
    let rev = revision(&mut agent, s);
    call(&mut agent, s, "undo", json!({"expected_revision": rev}));
    person_sees(&mut w, s, Step::Undo, true);

    // The person places from the Place browser and renames the placement in the Inspector.
    w.click(s, "Place");
    w.wait(s, 1);
    let place = w.rect_where("place", |l, _, _| {
        l.starts_with("Place ") && l.ends_with(" on map")
    });
    w.frame(s, vec![Event::PointerMoved(place.center())]);
    click_cell(&mut w, s, place.center());
    let placed = s.selected_entity.expect("the placement is selected");
    frame += 1;
    let read = agent_reads(&mut agent, s, &w, frame);
    assert!(agent_done(&read, Step::Place) && !agent_done(&read, Step::Edit));
    // Type into the placement's name box in the Inspector, then leave the box.
    w.click(s, "Inspect");
    w.wait(s, 1);
    let name = s
        .doc
        .get_effective_property(placed, "engine.name", "value", &s.registry, &s.prefabs)
        .unwrap()
        .and_then(|v| v.as_str().map(str::to_owned))
        .unwrap();
    let field = w.rect_where("name box", |_, v, input| input && v == Some(name.as_str()));
    click_cell(&mut w, s, field.center());
    w.frame(s, vec![Event::Text("x".into())]);
    w.key(s, egui::Key::Enter, Modifiers::NONE);
    w.wait(s, 1);
    let renamed = s
        .doc
        .get_effective_property(placed, "engine.name", "value", &s.registry, &s.prefabs)
        .unwrap();
    assert_ne!(renamed, Some(json!(name)), "the typing changed the name");
    frame += 1;
    let read = agent_reads(&mut agent, s, &w, frame);
    assert!(agent_done(&read, Step::Edit), "{read}");

    // Ctrl+S, then F5 and Esc: the agent reads both steps done.
    shortcut(&mut w, s, egui::Key::S, Modifiers::COMMAND);
    assert!(!s.undo.is_dirty());
    frame += 1;
    let read = agent_reads(&mut agent, s, &w, frame);
    assert!(agent_done(&read, Step::Save) && !agent_done(&read, Step::Play));
    w.key(s, egui::Key::F5, Modifiers::NONE);
    assert!(s.pie.is_some());
    w.key(s, egui::Key::Escape, Modifiers::NONE);
    assert!(s.pie.is_none());
    frame += 1;
    let read = agent_reads(&mut agent, s, &w, frame);
    assert_eq!(read["completed"], 7, "{read}");
    person_sees(&mut w, s, Step::Play, true);

    agent.close(s);
    s.stop_sharing();
}

#[test]
fn debug_session_stop_completes_the_play_step_in_both_doors() {
    let project = tempfile::tempdir().unwrap();
    let private = tempfile::tempdir().unwrap();
    let sessions = private.path().join("s");
    let root = project.path();
    let mut seed = StudioState::new_with_sample();
    seed.bootstrap_and_open_sample_project(root).unwrap();
    drop(seed);
    let mut studio = StudioState::new_with_sample();
    let s = &mut studio;
    s.open_project_directory(root).unwrap();
    s.start_sharing(Some(&sessions), Arc::new(|| {})).unwrap();
    let mut agent = Client::with_grants(s, &sessions, "debugger", true, true);
    let mut w = studio_window();
    w.wait(s, 3);
    w.click(s, "First steps, 1 of 7 done");

    // A built-in synthetic fixture scenario, an idle stop, and an unfinished debug run
    // keep the project's Play step incomplete.
    call(
        &mut agent,
        s,
        "playtest_bot_run",
        json!({"scenario": "trigger-corridor"}),
    );
    let idle = call(&mut agent, s, "debug_session", json!({"op": "stop"}));
    assert_eq!(idle["stopped"], false);
    call(&mut agent, s, "debug_session", json!({"op": "start"}));
    call(
        &mut agent,
        s,
        "debug_session",
        json!({"op": "step", "ticks": 5, "movement": [1.0, 0.0]}),
    );
    let mid = agent.read(s);
    assert!(!agent_done(&mid["display"]["first_steps"], Step::Play));
    person_sees(&mut w, s, Step::Play, false);

    // Stopping the active debug run completes Step::Play immediately on display.first_steps
    // even before the next Studio UI frame, and updates the person's drawn First steps card.
    let stopped = call(&mut agent, s, "debug_session", json!({"op": "stop"}));
    assert_eq!(stopped["stopped"], true);
    let immediate = agent.read(s);
    assert!(
        agent_done(&immediate["display"]["first_steps"], Step::Play),
        "{immediate}"
    );
    assert_eq!(immediate["display"]["first_steps"]["completed"], 2);
    person_sees(&mut w, s, Step::Play, true);
    w.rect_where("chip", |l, _, _| l == "First steps, 2 of 7 done");
    let shown = agent_reads(&mut agent, s, &w, super::FIRST);
    assert!(agent_done(&shown, Step::Play));

    let docs = call(
        &mut agent,
        s,
        "docs_search",
        json!({"query": "first_steps"}),
    );
    let text = docs.to_string();
    assert!(
        text.contains("display.first_steps")
            && text.contains("playtest_bot_run")
            && text.contains("debug_session"),
        "{docs}"
    );

    agent.close(s);
    s.stop_sharing();
}

#[test]
fn direct_share_and_cli_showcase_launches_report_open_done_on_both_doors() {
    use crate::runner::{StudioLaunchOptions, initial_studio};

    let project = tempfile::tempdir().unwrap();
    let private = tempfile::tempdir().unwrap();
    let sessions = private.path().join("s");
    let root = project.path();

    let mut studio = StudioState::new_with_sample();
    assert!(
        studio
            .start_sharing(Some(&sessions), Arc::new(|| {}))
            .is_err()
    );
    assert!(!studio.first_steps().done(Step::Open));

    let loose_map = private.path().join("loose.scene.json");
    studio.save_scene_to(&loose_map).unwrap();
    assert!(studio.first_steps().done(Step::Save));
    assert!(
        !studio.first_steps().done(Step::Open),
        "saving a loose map is Step::Save, not Step::Open"
    );
    assert!(
        studio
            .start_sharing(Some(&sessions), Arc::new(|| {}))
            .is_err(),
        "a loose map outside a project folder still refuses sharing"
    );
    assert!(!studio.first_steps().done(Step::Open));

    let mut draft = engine_scene::project::ProjectDraft::default();
    let empty: engine_scene::project::EmptyProject =
        serde_json::from_value(json!({"name": "DirectShare", "tile_size": 32})).unwrap();
    draft
        .create(0, empty, false, engine_scene::actor::STUDIO)
        .unwrap();
    assert!(!studio.first_steps().done(Step::Open));
    studio
        .save_current_session_into_staged_project(root, &draft)
        .unwrap();
    assert!(studio.first_steps().done(Step::Open));

    studio
        .start_sharing(Some(&sessions), Arc::new(|| {}))
        .unwrap();
    assert!(studio.first_steps().done(Step::Open));

    let mut agent = Client::with_grants(&mut studio, &sessions, "reader", false, false);
    let hist = call(&mut agent, &mut studio, "history_list", json!({}));
    let hist_actions = hist["actions"].as_array().unwrap();
    assert_eq!(hist_actions.len(), 2, "{hist}");
    assert_eq!(hist_actions[0]["command"], "project_create");
    assert_eq!(hist_actions[0]["revision"], Value::Null);
    assert_eq!(hist_actions[0]["draft_revision"], "1");
    assert_eq!(hist_actions[1]["command"], "project_persist");
    assert_eq!(hist_actions[1]["revision"], hist["revision"]);
    assert_eq!(hist_actions[1]["draft_revision"], "1");
    let before_frame = agent.read(&mut studio);
    assert!(
        agent_done(&before_frame["display"]["first_steps"], Step::Open),
        "{before_frame}"
    );
    assert!(agent_done(
        &before_frame["display"]["first_steps"],
        Step::Save
    ));
    assert_eq!(before_frame["display"]["first_steps"]["completed"], 2);

    let mut w = studio_window();
    w.wait(&mut studio, 3);
    w.rect_where("chip", |l, _, _| l == "First steps, 2 of 7 done");
    w.click(&mut studio, "First steps, 2 of 7 done");
    person_sees(&mut w, &mut studio, Step::Open, true);
    let shown = agent_reads(&mut agent, &mut studio, &w, super::FIRST);
    assert!(agent_done(&shown, Step::Open));
    assert_eq!(shown["completed"], 2);
    agent.close(&mut studio);
    studio.stop_sharing();

    let cli_root = project.path().join("cli_e1");
    let cli_sessions = private.path().join("s_cli");
    let mut cli_studio = initial_studio(
        &StudioLaunchOptions {
            initial_project: Some(cli_root),
            apply_demo_e1: true,
            ..Default::default()
        },
        None,
    )
    .unwrap();
    cli_studio
        .start_sharing(Some(&cli_sessions), Arc::new(|| {}))
        .unwrap();
    let mut cli_agent =
        Client::with_grants(&mut cli_studio, &cli_sessions, "inspector", false, false);
    let cli_read = cli_agent.read(&mut cli_studio);
    assert!(agent_done(&cli_read["display"]["first_steps"], Step::Open));
    assert_eq!(cli_read["display"]["first_steps"]["completed"], 4);
    cli_agent.close(&mut cli_studio);
    cli_studio.stop_sharing();
}
