//! An agent edits a script over MCP as a person does in Studio's Script view: `script_read`
//! opens the script's draft, `script_edit` changes it through the edit path Studio's Script view
//! uses (`engine_script::drafts::ScriptDrafts::apply`), with dry run, a revision check, undo and
//! redo, and saves or reloads it. Each op gives the same text as Studio's own control on a twin
//! project; refusals carry stable codes; the draft is validated, counted as unsaved and moved by
//! Files actions as Studio's is.
use super::Client;
use super::meadowbrook::{meadowbrook_copy, open};
use engine_editor::StudioState;
use engine_script::{ScriptCard, ScriptCardKind, Span};
use serde_json::{Value, json};
use std::path::Path;

const MAIN: &str = "scenes/meadowbrook.scene.json";
const GUIDE: &str = "behaviors/guide.pscript";

fn read(c: &mut Client, path: &str) -> Value {
    c.call("script_read", json!({ "path": path }), true)
}

fn rev(draft: &Value) -> String {
    draft["revision"].as_str().unwrap().to_owned()
}

/// `script_edit` on GUIDE at `revision` with `op` and its other arguments.
fn edit(c: &mut Client, revision: &str, op: &str, more: Value, ok: bool) -> Value {
    let mut args =
        json!({"path": GUIDE, "expected_revision": revision, "dry_run": false, "op": op});
    for (k, v) in more.as_object().unwrap() {
        args[k] = v.clone();
    }
    c.call("script_edit", args, ok)
}

fn studio(root: &Path) -> StudioState {
    let mut s = StudioState::new_with_sample();
    s.open_project_directory(root).unwrap();
    s.open_project_file(MAIN);
    s.open_project_file(GUIDE);
    assert_eq!(s.scripts.active_script.as_deref(), Some(GUIDE));
    s
}

fn held(s: &StudioState) -> &engine_script::drafts::ScriptDocument {
    &s.scripts.drafts.documents[GUIDE]
}

/// The first card of `kind` (`"say"` or `"bool"`) anywhere in `cards`, by its span.
fn find(cards: &[ScriptCard], kind: &str) -> Option<Span> {
    cards.iter().find_map(|c| match &c.kind {
        ScriptCardKind::Say {
            literal_span: Some(s),
            ..
        } if kind == "say" => Some(*s),
        ScriptCardKind::SetState {
            value_span,
            bool_literal: Some(_),
            ..
        } if kind == "bool" => Some(*value_span),
        ScriptCardKind::If {
            then_cards,
            else_cards,
            ..
        } => find(then_cards, kind).or_else(|| find(else_cards, kind)),
        _ => None,
    })
}

fn card(s: &StudioState, kind: &str) -> Span {
    held(s)
        .cards
        .iter()
        .find_map(|g| find(&g.cards, kind))
        .unwrap()
}

fn at(span: Span) -> Value {
    json!({"start": span.start, "end": span.end})
}

fn with(mut a: Value, b: Value) -> Value {
    for (k, v) in b.as_object().unwrap() {
        a[k] = v.clone();
    }
    a
}

#[test]
fn script_edit_is_listed_searchable_and_needs_write() {
    let project = meadowbrook_copy();
    let mut reader = open(project.path(), false);
    let tools = reader.rpc("tools/list", json!({}));
    let names: Vec<_> = tools["result"]["tools"]
        .as_array()
        .unwrap()
        .iter()
        .filter_map(|t| t["name"].as_str())
        .collect();
    assert!(
        names.contains(&"script_edit"),
        "a preview tool, listed read-only"
    );
    assert!(
        tools.to_string().len() < 32768,
        "tools/list stays within its budget"
    );
    let found = reader.call("docs_search", json!({"query": "card_say"}), true);
    let hit = found["matches"]
        .as_array()
        .unwrap()
        .iter()
        .find(|m| m["tool"] == "script_edit")
        .expect("docs_search finds script_edit by an op");
    assert!(hit["details"].as_str().unwrap().contains("literal_span"));
    let docs = reader.call("docs_search", json!({"query": "cards_stale"}), true);
    assert!(
        docs["matches"]
            .as_array()
            .unwrap()
            .iter()
            .any(|m| m["tool"] == "script_read" && m["output"] == "draft"),
        "the draft's fields are documented: {docs}"
    );

    let draft = read(&mut reader, GUIDE)["draft"].clone();
    let before = std::fs::read_to_string(project.path().join(GUIDE)).unwrap();
    let denied = edit(
        &mut reader,
        &rev(&draft),
        "text",
        json!({"text": "object X\nend\n"}),
        false,
    );
    assert_eq!(denied["code"], "permission_denied");
    let preview = reader.call(
        "script_edit",
        json!({"path": GUIDE, "expected_revision": rev(&draft), "dry_run": true, "op": "text", "text": "object X\nend\n"}),
        true,
    );
    assert_eq!(preview["changed"], true, "a read-only session may preview");
    assert_eq!(
        read(&mut reader, GUIDE)["draft"]["revision"],
        draft["revision"]
    );
    assert_eq!(
        std::fs::read_to_string(project.path().join(GUIDE)).unwrap(),
        before
    );
}

#[test]
fn ignored_event_ids_warn_in_studio_and_mcp_without_blocking_play() {
    let (mcp_project, studio_project) = (meadowbrook_copy(), meadowbrook_copy());
    let mut c = open(mcp_project.path(), true);
    let mut s = studio(studio_project.path());
    let original = read(&mut c, GUIDE)["draft"].clone();
    let source = held(&s).source.replace(
        "  on interact(player)",
        "  @id(\"old_ping\")\n  signal ping()\n  @id(\"old_interact\")\n  on interact(player)",
    );
    s.update_active_script_source(source.clone());
    let doc = held(&s);
    assert!(doc.compile.is_ok() && !doc.cards_stale);
    assert_eq!(s.diagnostics_for_project_path(GUIDE), (0, 2));
    let warnings = json!(doc.compile.diagnostics);
    for warning in warnings.as_array().unwrap() {
        assert_eq!(warning["code"], "PS0108");
        assert_eq!(warning["severity"], "Warning");
    }
    let preview = edit(
        &mut c,
        &rev(&original),
        "text",
        json!({"text": source, "dry_run": true}),
        true,
    );
    assert_eq!(preview["diagnostics"], warnings);
    assert_eq!(read(&mut c, GUIDE)["draft"], original);
    let changed = edit(
        &mut c,
        &rev(&original),
        "text",
        json!({"text": source}),
        true,
    );
    assert_eq!(changed["diagnostics"], warnings);
    assert_eq!(read(&mut c, GUIDE)["draft"]["diagnostics"], warnings);
    let undo = edit(&mut c, &rev(&changed), "undo", json!({}), true);
    assert_eq!(undo["diagnostics"], original["diagnostics"]);
    s.start_play().unwrap();
}

/// Each op gives the same text over MCP as Studio's own control on a twin project, and the
/// draft reads as Studio's: its diagnostics and cards are Studio's own, to the byte.
#[test]
fn every_op_gives_the_text_studio_s_control_gives() {
    let (mcp_project, studio_project) = (meadowbrook_copy(), meadowbrook_copy());
    let mut c = open(mcp_project.path(), true);
    let mut s = studio(studio_project.path());
    let same = |c: &mut Client, s: &StudioState, step: &str| {
        let draft = read(c, GUIDE)["draft"].clone();
        let doc = held(s);
        let text = draft["text"].as_str().map_or_else(
            || std::fs::read_to_string(mcp_project.path().join(GUIDE)).unwrap(),
            str::to_owned,
        );
        assert_eq!(text, doc.source, "{step}: the same text");
        assert_eq!(
            draft["diagnostics"],
            json!(doc.compile.diagnostics),
            "{step}"
        );
        assert_eq!(draft["cards"], json!(doc.cards), "{step}");
        assert_eq!(draft["cards_stale"], doc.cards_stale, "{step}");
        assert_eq!(draft["saved"], !doc.is_dirty(), "{step}");
        draft
    };
    let mut draft = same(&mut c, &s, "opened");

    let say = card(&s, "say");
    edit(
        &mut c,
        &rev(&draft),
        "card_say",
        with(at(say), json!({"text": "Hi \"there\""})),
        true,
    );
    s.edit_active_script_card_say(say, "Hi \"there\"");
    draft = same(&mut c, &s, "card_say");

    let flag = card(&s, "bool");
    edit(
        &mut c,
        &rev(&draft),
        "card_bool",
        with(at(flag), json!({"value": false})),
        true,
    );
    s.toggle_active_script_card_bool(flag, false);
    draft = same(&mut c, &s, "card_bool");

    let handler = held(&s).cards[0].span;
    edit(
        &mut c,
        &rev(&draft),
        "card_append",
        with(at(handler), json!({"text": "Bye"})),
        true,
    );
    s.append_active_script_card_say(handler, "Bye");
    draft = same(&mut c, &s, "card_append");

    let typo = held(&s).source.replacen("to player", "to playr", 1);
    edit(&mut c, &rev(&draft), "text", json!({"text": typo}), true);
    s.update_active_script_source(typo.clone());
    draft = same(&mut c, &s, "text");
    let fix = held(&s)
        .compile
        .diagnostics
        .iter()
        .find(|d| d.quick_fix.is_some())
        .expect("a typo with a quick fix")
        .span;
    s.scripts.selected_diagnostic = held(&s)
        .compile
        .diagnostics
        .iter()
        .position(|d| d.span == fix);
    edit(&mut c, &rev(&draft), "quick_fix", at(fix), true);
    assert!(s.apply_selected_script_quick_fix());
    draft = same(&mut c, &s, "quick_fix");

    let start = u32::try_from(held(&s).source.find("object").unwrap()).unwrap();
    let range = json!({"start": start, "end": start + 6, "text": "OBJECT"});
    edit(&mut c, &rev(&draft), "text", range, true);
    let mut next = held(&s).source.clone();
    let start = usize::try_from(start).unwrap();
    next.replace_range(start..start + 6, "OBJECT");
    s.update_active_script_source(next);
    draft = same(&mut c, &s, "text range");

    for step in ["undo", "undo", "redo"] {
        let out = edit(&mut c, &rev(&draft), step, json!({}), true);
        assert_eq!(out["changed"], true);
        if step == "undo" {
            assert!(s.undo_script());
        } else {
            assert!(s.redo_script());
        }
        draft = same(&mut c, &s, step);
    }
    assert_eq!(draft["undo"], held(&s).undo_len().to_string());
    assert_eq!(draft["redo"], held(&s).redo_len().to_string());
    assert_eq!(
        (draft["undo"].as_str(), draft["redo"].as_str()),
        (Some("5"), Some("1"))
    );
}

#[test]
fn refusals_say_why_and_change_nothing() {
    let project = meadowbrook_copy();
    let mut c = open(project.path(), true);
    let not_held = edit(&mut c, "1", "undo", json!({}), false);
    assert_eq!(not_held["code"], "script_not_held");
    let draft = read(&mut c, GUIDE)["draft"].clone();
    let r = rev(&draft);
    let stale = edit(&mut c, "999999999", "undo", json!({}), false);
    assert_eq!(stale["code"], "revision_conflict");
    assert_eq!(stale["expected"], "999999999");
    assert_eq!(stale["actual"], r.as_str());
    assert_eq!(
        edit(&mut c, &r, "undo", json!({}), false)["code"],
        "script_nothing_to_undo"
    );
    assert_eq!(
        edit(&mut c, &r, "redo", json!({}), false)["code"],
        "script_nothing_to_redo"
    );
    let span = edit(
        &mut c,
        &r,
        "text",
        json!({"start": 9, "end": 4, "text": ""}),
        false,
    );
    assert_eq!(span["code"], "script_span_invalid");
    let nowhere = edit(
        &mut c,
        &r,
        "card_say",
        json!({"start": 0, "end": 1, "text": "x"}),
        false,
    );
    assert_eq!(nowhere["code"], "script_card_not_found");
    assert_eq!(nowhere["path"], "span");
    assert!(
        !nowhere["expected"].as_str().unwrap().is_empty(),
        "the cards that exist"
    );
    let fix = edit(
        &mut c,
        &r,
        "quick_fix",
        json!({"start": 0, "end": 1}),
        false,
    );
    assert_eq!(fix["code"], "script_no_quick_fix");
    let huge = "#".repeat(256 * 1024 + 1);
    let large = edit(&mut c, &r, "text", json!({ "text": huge }), false);
    assert_eq!(large["code"], "script_too_large");
    assert_eq!(large["actual"], (256 * 1024 + 1).to_string());
    let half = edit(
        &mut c,
        &r,
        "card_bool",
        json!({"start": 0, "value": true}),
        false,
    );
    assert_eq!(half["code"], "invalid_arguments");
    assert_eq!(read(&mut c, GUIDE)["draft"], draft, "nothing changed");
}

#[test]
fn a_dry_run_shows_the_result_and_keeps_the_draft() {
    let project = meadowbrook_copy();
    let mut c = open(project.path(), true);
    let draft = read(&mut c, GUIDE)["draft"].clone();
    let file = std::fs::read_to_string(project.path().join(GUIDE)).unwrap();
    let broken = file.replacen("to player", "to playr", 1);
    let preview = c.call(
        "script_edit",
        json!({"path": GUIDE, "expected_revision": rev(&draft), "dry_run": true, "op": "text", "text": broken}),
        true,
    );
    assert_eq!(preview["changed"], true);
    assert_eq!(preview["text"], broken.as_str());
    assert!(
        !preview["diagnostics"].as_array().unwrap().is_empty(),
        "the would-be problem"
    );
    assert_eq!(read(&mut c, GUIDE)["draft"], draft);
    let save = c.call(
        "script_edit",
        json!({"path": GUIDE, "expected_revision": rev(&draft), "dry_run": true, "op": "save"}),
        true,
    );
    assert_eq!(save["saved_as"], "written");
    assert_eq!(
        std::fs::read_to_string(project.path().join(GUIDE)).unwrap(),
        file
    );
    let same = edit(&mut c, &rev(&draft), "text", json!({ "text": file }), true);
    assert_eq!(same["changed"], false, "the same text is no edit");
    assert_eq!(same["revision"], draft["revision"]);
}

/// A save writes the draft; a file changed by another program is not written over, its
/// edits are kept in the recovery copy, and `reload` holds the newer file, undoably.
#[test]
fn save_writes_and_never_overwrites_a_newer_file() {
    let project = meadowbrook_copy();
    let root = project.path();
    let mut c = open(root, true);
    let draft = read(&mut c, GUIDE)["draft"].clone();
    let mine = "object Guide\n  # the agent's\nend\n";
    let edited = edit(&mut c, &rev(&draft), "text", json!({ "text": mine }), true);
    assert_eq!(edited["saved"], false);
    let saved = edit(&mut c, &rev(&edited), "save", json!({}), true);
    assert_eq!(saved["saved_as"], "written");
    assert_eq!(saved["saved"], true);
    assert_eq!(std::fs::read_to_string(root.join(GUIDE)).unwrap(), mine);
    assert!(!engine_scene::document::autosave_path_for(&root.join(GUIDE)).exists());

    let again = edit(
        &mut c,
        &rev(&saved),
        "text",
        json!({"text": "object Guide\n  # again\nend\n"}),
        true,
    );
    let newer = "object Guide\n  # another program's\nend\n";
    std::fs::write(root.join(GUIDE), newer).unwrap();
    let preview = c.call(
        "script_edit",
        json!({"path": GUIDE, "expected_revision": rev(&again), "dry_run": true, "op": "save"}),
        false,
    );
    assert_eq!(preview["code"], "script_changed_on_disk");
    let recovery = engine_scene::document::autosave_path_for(&root.join(GUIDE));
    assert!(!recovery.exists(), "a dry run writes no recovery copy");
    let refused = edit(&mut c, &rev(&again), "save", json!({}), false);
    assert_eq!(refused["code"], "script_changed_on_disk");
    assert_eq!(std::fs::read_to_string(root.join(GUIDE)).unwrap(), newer);
    assert!(recovery.exists(), "the edits are kept in the recovery copy");

    let reloaded = edit(&mut c, &rev(&again), "reload", json!({}), true);
    assert_eq!(reloaded["changed"], true);
    assert_eq!(reloaded["saved"], true);
    assert_eq!(reloaded["text"], Value::Null, "the draft is the file");
    assert!(
        !recovery.exists(),
        "reload removes it, as Studio's Discard does"
    );
    let back = edit(&mut c, &rev(&reloaded), "undo", json!({}), true);
    assert_eq!(
        back["text"], "object Guide\n  # again\nend\n",
        "undo brings the edits back"
    );
    let resaved = edit(&mut c, &rev(&back), "save", json!({}), true);
    assert_eq!(resaved["saved_as"], "written", "the newer file was read");
    assert_eq!(
        std::fs::read_to_string(root.join(GUIDE)).unwrap(),
        "object Guide\n  # again\nend\n"
    );
}

/// The draft is what validation checks, what the unsaved-changes count holds and what an
/// upgrade refuses for, as in Studio.
#[test]
fn an_unsaved_draft_is_validated_and_counted_as_studio_s_is() {
    let (mcp_project, studio_project) = (meadowbrook_copy(), meadowbrook_copy());
    let mut c = open(mcp_project.path(), true);
    let mut s = studio(studio_project.path());
    let draft = read(&mut c, GUIDE)["draft"].clone();
    let broken = held(&s).source.replacen("to player", "to playr", 1);
    edit(
        &mut c,
        &rev(&draft),
        "text",
        json!({ "text": broken }),
        true,
    );
    s.update_active_script_source(broken);
    let problems = c.call("scene_validate", json!({}), true)["problems"].clone();
    let uncompilable: Vec<_> = problems
        .as_array()
        .unwrap()
        .iter()
        .filter(|p| p["code"] == "scene.script_uncompilable")
        .collect();
    assert!(
        !uncompilable.is_empty(),
        "the draft's error, not the clean file: {problems}"
    );
    assert_eq!(
        uncompilable[0]["diagnostic"]["code"],
        held(&s).compile.diagnostics[0].code.as_str()
    );

    let unsaved = c.call("unsaved_drafts", json!({}), true)["drafts"].clone();
    let mut theirs = json!(s.unsaved_drafts());
    // Revisions come from each process's own clock.
    theirs[0]["revision"] = unsaved[0]["revision"].clone();
    assert_eq!(unsaved, theirs);
    assert_eq!(unsaved[0]["kind"], "script");
    assert_eq!(unsaved[0]["path"], GUIDE);
}

#[test]
fn an_upgrade_waits_for_an_unsaved_script() {
    let project = super::project_upgrade::preview_meadowbrook();
    let mut c = Client::launch(super::command(project.path(), MAIN, true));
    let draft = read(&mut c, GUIDE)["draft"].clone();
    let plan =
        c.call("project_upgrade", json!({"operation": "dry_run"}), true)["plan"]["plan_id"].clone();
    edit(
        &mut c,
        &rev(&draft),
        "text",
        json!({"text": "object Guide\nend\n"}),
        true,
    );
    let refused = c.call(
        "project_upgrade",
        json!({"operation": "apply", "plan_id": plan}),
        false,
    );
    assert_eq!(refused["code"], "unsaved_changes", "{refused}");
    assert!(
        refused["message"]
            .as_str()
            .unwrap()
            .contains("unsaved draft"),
        "{refused}"
    );
}

/// A Files rename carries the unsaved draft, as Studio's does; Trash drops it and Undo File
/// Action brings it back unsaved.
#[test]
fn files_actions_carry_the_draft() {
    let project = meadowbrook_copy();
    let root = project.path();
    let mut c = open(root, true);
    let draft = read(&mut c, GUIDE)["draft"].clone();
    let mine = "object Guide\n  # unsaved\nend\n";
    edit(&mut c, &rev(&draft), "text", json!({ "text": mine }), true);
    let file_edit = |c: &mut Client, op: Value| {
        let rev = c.call("session_info", json!({}), true)["revision"].clone();
        let args = with(op, json!({"expected_revision": rev, "dry_run": false}));
        c.call("project_file_edit", args, true)
    };
    let renamed = file_edit(
        &mut c,
        json!({"op": "rename", "path": GUIDE, "new_name": "host"}),
    );
    let moved = "behaviors/host.pscript";
    assert!(root.join(moved).is_file(), "{renamed}");
    let at_new = read(&mut c, moved)["draft"].clone();
    assert_eq!(
        at_new["text"], mine,
        "the unsaved draft moved with the file"
    );
    assert_eq!(at_new["saved"], false);
    file_edit(&mut c, json!({"op": "trash", "path": moved}));
    let unsaved = c.call("unsaved_drafts", json!({}), true)["drafts"].clone();
    assert_eq!(unsaved, json!([]), "Trash drops the draft");
    file_edit(&mut c, json!({"op": "undo"}));
    let restored = read(&mut c, moved)["draft"].clone();
    assert_eq!(
        restored["text"], mine,
        "Undo File Action brings the draft back"
    );
    assert_eq!(restored["saved"], false);
}

/// Cards authoring: `script_read` lists the triggers Studio's "Add event trigger" menu offers,
/// marking those the script handles; `add_event` and `snippet` give the text Studio's menu and
/// starter-snippet buttons give on a twin project, and refuse what Studio refuses, with codes.
#[test]
fn add_event_and_snippets_give_the_text_studio_s_cards_view_gives() {
    let (agent_project, person_project) = (meadowbrook_copy(), meadowbrook_copy());
    let mut c = open(agent_project.path(), true);
    let mut s = studio(person_project.path());
    let first = read(&mut c, GUIDE);
    let triggers = first["triggers"].as_array().unwrap();
    let interact = triggers
        .iter()
        .find(|t| t["id"] == "patina.interact")
        .unwrap();
    assert_eq!(interact["handled"], true, "{interact}");
    assert_eq!(interact["params"], json!(["player"]));
    let zone = triggers
        .iter()
        .find(|t| t["id"] == "patina.enter_zone")
        .unwrap();
    assert_eq!(zone["handled"], false);
    assert!(zone["label"].as_str().is_some_and(|l| !l.is_empty()));

    let mut draft = first["draft"].clone();
    let added = edit(
        &mut c,
        &rev(&draft),
        "add_event",
        json!({"text": "enter_zone"}),
        true,
    );
    s.add_script_event("enter_zone").unwrap();
    assert_eq!(
        added["text"],
        held(&s).source.as_str(),
        "as Studio's Add event"
    );
    assert!(held(&s).source.contains("  on enter_zone("));
    draft = added;
    for snippet in ["say", "if_else", "after_ticks"] {
        let out = edit(
            &mut c,
            &rev(&draft),
            "snippet",
            json!({"text": snippet}),
            true,
        );
        s.insert_snippet_into_active_script(
            engine_script::drafts::Snippet::named(snippet).unwrap(),
        );
        assert_eq!(out["text"], held(&s).source.as_str(), "{snippet}");
        assert_eq!(out["cards_stale"], false, "{snippet} parses");
        draft = out;
    }
    let now = read(&mut c, GUIDE);
    let zone = now["triggers"]
        .as_array()
        .unwrap()
        .iter()
        .find(|t| t["id"] == "patina.enter_zone")
        .unwrap()
        .clone();
    assert_eq!(zone["handled"], true);

    for (op, text, code) in [
        ("add_event", "patina.enter_zone", "script_event_exists"),
        ("add_event", "no_such_trigger", "script_trigger_unknown"),
        ("snippet", "loop", "script_snippet_unknown"),
    ] {
        let refused = edit(&mut c, &rev(&draft), op, json!({"text": text}), false);
        assert_eq!(refused["code"], code, "{refused}");
        if code != "script_event_exists" {
            assert_eq!(refused["actual"], text, "{refused}");
        }
    }
    assert!(s.add_script_event("patina.enter_zone").is_err());
    let missing = edit(&mut c, &rev(&draft), "add_event", json!({}), false);
    assert_eq!(missing["code"], "invalid_arguments");

    // A script that does not parse refuses a new event, as Studio's menu does.
    let broken = edit(
        &mut c,
        &rev(&draft),
        "text",
        json!({"text": "object Guide\n  on"}),
        true,
    );
    let refused = edit(
        &mut c,
        &rev(&broken),
        "add_event",
        json!({"text": "enter_zone"}),
        false,
    );
    assert_eq!(refused["code"], "script_cards_stale", "{refused}");
    assert_eq!(read(&mut c, GUIDE)["draft"]["revision"], broken["revision"]);
}
