//! ADR-0014 Scenario A, end to end: Studio hosts its open map and a real
//! `patina-mcp --stdio --write` agent shares it. Each sees the other's edits at once in one
//! document and one history; a stale edit is refused naming who changed what and where; each
//! undoes the other's entries by ID; Studio's Ctrl+Z takes back only its own, asking first
//! when an agent's entry builds on it; and a save by either is the other's save.
use super::studio_hosts::{MAIN, agent, pump_while, revision, studio_sharing_meadowbrook, xy};
use engine_scene::SceneEntityId;
use serde_json::{Value, json};
use std::process::Stdio;

const XY: &str = "/entities/2/components/engine.transform/xy";

fn set_xy(expected: &Value, to: [f64; 2], dry_run: bool) -> Value {
    json!({"expected_revision": expected, "label": "Move Rowan", "dry_run": dry_run,
        "edits": [{"op": "component.set", "entity": "2", "component": "engine.transform",
            "field": "xy", "value": to}]})
}

/// The person drags Rowan to `to` in one gesture, and lets go.
fn drag(studio: &mut engine_editor::StudioState, to: [f32; 2]) -> u64 {
    let g = studio.start_gesture();
    studio
        .move_entity_to(SceneEntityId(2), glam::Vec2::from(to), Some(g))
        .unwrap();
    studio.undo.end_gesture(g);
    studio.undo.entries().last().unwrap().id
}

fn listed(v: &Value) -> Vec<(String, Option<String>)> {
    v["listed"]
        .as_array()
        .unwrap()
        .iter()
        .map(|e| {
            (
                e["entry"].as_str().unwrap().to_owned(),
                e["actor"].as_str().map(str::to_owned),
            )
        })
        .collect()
}

#[test]
fn scenario_a_a_person_and_an_agent_share_one_map() {
    let (_p, _s, root, mut studio, c) = studio_sharing_meadowbrook();

    // 1. One revision, and each sees who shares the map.
    let (c, (info, r0)) = agent(&mut studio, c, |c| {
        (c.call("session_info", json!({}), true), revision(c))
    });
    let me = info["actor"].as_str().unwrap().to_owned();
    assert!(me.starts_with("stdio:"), "{info}");
    assert_eq!(r0, studio.undo.revision().to_string());
    assert_eq!(info["hosted_by"], "studio");
    let actors: Vec<&str> = info["session"]["actors"]
        .as_array()
        .unwrap()
        .iter()
        .map(|a| a["actor"].as_str().unwrap())
        .collect();
    assert_eq!(actors, ["studio", me.as_str()]);

    // 2. The person drags Rowan.
    let h1 = drag(&mut studio, [96.0, 96.0]);
    let r1 = studio.undo.revision();
    assert_eq!(
        studio.undo.entries().last().unwrap().actor,
        Some(engine_scene::actor::STUDIO)
    );
    let dragged = xy(&studio, 2);

    // 3. The agent's edit planned at R0 is refused: who, which entry, where. Nothing changes.
    let before = (
        studio.doc.clone(),
        studio.undo.revision(),
        studio.undo.undo_len(),
    );
    let (c, refused) = agent(&mut studio, c, |c| {
        c.call(
            "transaction_apply",
            set_xy(&r0, [200.0, 200.0], false),
            false,
        )
    });
    assert_eq!(refused["code"], "revision_conflict", "{refused}");
    assert_eq!(refused["path"], "expected_revision");
    assert_eq!(refused["document"], MAIN);
    assert_eq!(refused["expected"], r0);
    assert_eq!(refused["actual"], r1.to_string());
    assert_eq!(
        refused["by"],
        json!({"actor": "studio", "entry": h1.to_string(), "change": "edit"})
    );
    assert!(refused["hint"].as_str().is_some_and(|h| !h.is_empty()));
    assert_eq!(refused["conflict_path"], XY);
    assert_eq!(
        (
            studio.doc.clone(),
            studio.undo.revision(),
            studio.undo.undo_len()
        ),
        before
    );

    // 4. A dry run at R1 changes nothing; the edit lands in Studio's map at once, the agent's.
    let r1 = json!(r1.to_string());
    let (c, (dry, applied)) = agent(&mut studio, c, |c| {
        (
            c.call("transaction_apply", set_xy(&r1, [200.0, 200.0], true), true),
            c.call(
                "transaction_apply",
                set_xy(&r1, [200.0, 200.0], false),
                true,
            ),
        )
    });
    assert_eq!(dry["revision"], r1, "{dry}");
    let h2 = studio.undo.entries().last().unwrap().id;
    assert_eq!(applied["revision"], studio.undo.revision().to_string());
    assert_eq!(
        studio.undo.entries().last().unwrap().actor,
        Some(me.as_str())
    );
    assert_eq!(xy(&studio, 2), json!([200.0, 200.0]));

    // 5. The person undoes the agent's entry by ID from the Undo History panel.
    studio.request_map_history_step(h2, true);
    assert!(studio.history_prompt.is_none());
    assert_eq!(xy(&studio, 2), dragged);
    let undone = studio.undo.log().next_back().unwrap();
    assert_eq!(
        (undone.kind, undone.entry, undone.actor.as_deref()),
        (engine_scene::ChangeKind::Undo, h2, Some("studio"))
    );

    // 6. The agent undoes the person's entry by ID: a change, not a new entry.
    let entries = studio.undo.undo_len();
    let (c, _) = agent(&mut studio, c, |c| {
        let expected = revision(c);
        c.call(
            "undo",
            json!({"expected_revision": expected, "entry": h1.to_string()}),
            true,
        )
    });
    assert_eq!(studio.undo.undo_len(), entries - 1);
    assert_ne!(xy(&studio, 2), dragged);
    let undone = studio.undo.log().next_back().unwrap();
    assert_eq!(
        (undone.kind, undone.entry, undone.actor.as_deref()),
        (engine_scene::ChangeKind::Undo, h1, Some(me.as_str()))
    );

    // The person drags again: a new entry of the person's. The agent moves Rowan on top of
    // it. Ctrl+Z skips the agent's newer entry, finds the person's, and asks first, since the
    // agent's builds on it; confirmed, both go as one change.
    let h3 = drag(&mut studio, [160.0, 32.0]);
    assert_ne!(h3, h2);
    let (c, _) = agent(&mut studio, c, |c| {
        let expected = revision(c);
        c.call(
            "transaction_apply",
            set_xy(&expected, [8.0, 8.0], false),
            true,
        )
    });
    let h4 = studio.undo.entries().last().unwrap().id;
    let (revision_before, entries_before) = (studio.undo.revision(), studio.undo.undo_len());
    studio.undo().unwrap();
    let prompt = studio.history_prompt.as_ref().unwrap();
    assert_eq!(prompt.entry, h3, "Ctrl+Z skips the agent's newest entry");
    assert_eq!(prompt.with.iter().map(|e| e.id).collect::<Vec<_>>(), [h4]);
    assert_eq!(studio.undo.revision(), revision_before, "nothing yet");
    studio.confirm_history_prompt();
    assert_eq!(studio.undo.revision(), revision_before + 1, "one change");
    assert_eq!(studio.undo.undo_len(), entries_before - 2);

    // 7. The agent reads the one history: entries, what can be redone, and every change by
    // whom.
    let (c, history) = agent(&mut studio, c, |c| c.call("history_list", json!({}), true));
    let redo = listed(&history["redo_entries"]);
    for (id, actor) in [(h3, "studio"), (h4, me.as_str())] {
        assert!(
            redo.contains(&(id.to_string(), Some(actor.to_owned()))),
            "{history}"
        );
    }
    let changes: Vec<(String, String, String)> = history["changes"]["listed"]
        .as_array()
        .unwrap()
        .iter()
        .map(|c| {
            (
                c["change"].as_str().unwrap().to_owned(),
                c["entry"].as_str().unwrap().to_owned(),
                c["actor"].as_str().unwrap().to_owned(),
            )
        })
        .collect();
    let tail = &changes[changes.len() - 6..];
    assert_eq!(
        tail,
        [
            ("edit", h2, me.as_str()),
            ("undo", h2, "studio"),
            ("undo", h1, me.as_str()),
            ("edit", h3, "studio"),
            ("edit", h4, me.as_str()),
            ("undo", h3, "studio"),
        ]
        .map(|(k, e, a)| (k.to_owned(), e.to_string(), a.to_owned())),
        "{history}"
    );

    // 8. The agent's save is Studio's save: the bytes are Studio's map. Studio saves after it
    // without a conflict, and the agent again without an external change.
    let (c, _) = agent(&mut studio, c, |c| {
        let expected = revision(c);
        c.call("scene_save", json!({"expected_revision": expected}), true)
    });
    assert_eq!(
        std::fs::read_to_string(root.join(MAIN)).unwrap(),
        studio.doc.to_json_pretty().unwrap()
    );
    assert!(!studio.undo.is_dirty());
    studio.save_scene().unwrap();
    let (mut c, _) = agent(&mut studio, c, |c| {
        let expected = revision(c);
        c.call("scene_save", json!({"expected_revision": expected}), true)
    });

    // A revision is a decimal string end to end, past what a JSON number holds exactly.
    let huge = (u64::MAX - 1).to_string();
    let far = pump_while(&mut studio, || {
        c.call(
            "transaction_apply",
            set_xy(&json!(huge), [1.0, 1.0], false),
            false,
        )
    });
    assert_eq!(far["code"], "revision_conflict", "{far}");
    assert_eq!(far["expected"], huge);

    // Another writer cannot take the project while Studio shares it.
    let held = std::process::Command::new(env!("CARGO_BIN_EXE_patina-mcp"))
        .args(["--host", "--write", "--scene", MAIN, "--project"])
        .arg(&root)
        .stdin(Stdio::null())
        .output()
        .unwrap();
    assert!(!held.status.success());

    // The person stops sharing: the agent is told the session has gone.
    studio.stop_sharing();
    let gone = c.rpc(
        "tools/call",
        json!({"name": "session_info", "arguments": {}}),
    );
    assert_eq!(gone["error"]["data"]["code"], "session_host_gone", "{gone}");
}

const WATER: &str = include_str!("../../../../testdata/materials/water.material.json");
const SHADER: &str = include_str!("../../../../testdata/materials/water.wgsl");
const PNG: &[u8] =
    include_bytes!("../../../engine_aseprite/tests/fixtures/current/indexed-opacity-rgba.png");

/// While Studio hosts, the agent's material and sprite edits are Studio's unsaved drafts, and
/// the person's are the agent's: each sees the other's, and either saves them. An applying
/// edit, undo or redo is refused while the person holds unapplied changes to that file, which
/// it would drop; a dry run is still answered, and the agent reads what the person typed.
#[test]
fn the_person_and_an_agent_share_unsaved_material_and_sprite_drafts() {
    let (_p, _s, root, mut studio, c) = studio_sharing_meadowbrook();
    std::fs::write(root.join("water.wgsl"), SHADER).unwrap();
    std::fs::create_dir_all(root.join("Materials")).unwrap();
    std::fs::write(root.join("idle.png"), PNG).unwrap();
    let path = "Materials/fountain.material.json";
    let water: Value = serde_json::from_str(WATER).unwrap();
    let edit = |revision: &str, dry_run: bool| {
        json!({"path": path, "expected_revision": revision, "dry_run": dry_run,
            "edit": {"op": "material.replace", "definition": water}})
    };

    // The agent's edit is a draft in Studio, unsaved, under the key Studio's editor uses.
    let (c, _) = agent(&mut studio, c, |c| {
        c.call("material_edit", edit("0", false), true)
    });
    assert_eq!(studio.material_drafts.unsaved(), [path]);
    let draft = studio.material_drafts.get_mut(&root, path).unwrap();
    assert_eq!(draft.document().revision(), 1);

    // The person types without applying: the agent reads it, and cannot drop it.
    let typed = draft.text().replace("\"water\"", "\"fountain\"");
    draft.set_text(typed.clone());
    let (c, (drafts, refused, undo, dry)) = agent(&mut studio, c, |c| {
        (
            c.call("unsaved_drafts", json!({}), true),
            c.call("material_edit", edit("1", false), false),
            c.call(
                "material_undo",
                json!({"path": path, "expected_revision": "1"}),
                false,
            ),
            c.call("material_edit", edit("1", true), true),
        )
    });
    assert!(drafts.to_string().contains("fountain"), "{drafts}");
    for r in [&refused, &undo] {
        assert_eq!(r["code"], "unapplied_edits", "{r}");
        assert_eq!(r["path"], path);
    }
    assert_eq!(dry["dry_run"], true);
    let draft = studio.material_drafts.get_mut(&root, path).unwrap();
    assert_eq!(draft.text(), typed, "the person's text is kept");
    assert_eq!(draft.document().revision(), 1);

    // The person applies; the agent saves it, and Studio has nothing left unsaved.
    draft.apply(false).unwrap();
    let (c, _) = agent(&mut studio, c, |c| {
        c.call(
            "material_persist",
            json!({"path": path, "expected_revision": "2"}),
            true,
        )
    });
    assert!(studio.material_drafts.unsaved().is_empty());
    let saved = std::fs::read_to_string(root.join(path)).unwrap();
    assert!(saved.contains("\"fountain\""), "{saved}");

    // A sprite source the agent stages is Studio's draft too, and the person's unapplied
    // settings stop the agent's applying edit.
    let (c, staged) = agent(&mut studio, c, |c| {
        c.call(
            "sprite_import_stage",
            json!({"name": "sailor", "paths": ["idle.png"]}),
            true,
        )
    });
    let source = staged["source"].as_str().unwrap().to_owned();
    assert_eq!(
        studio.sprite_drafts.unsaved(),
        std::slice::from_ref(&source)
    );
    let definition = staged["definition"].clone();
    let sprite = studio.sprite_drafts.get_mut(&root, &source).unwrap();
    sprite.definition_mut()["clips"] = json!([{"id": "persons", "name": "Theirs", "frames": []}]);
    assert!(sprite.unapplied());
    let (_c, refused) = agent(&mut studio, c, |c| {
        c.call(
            "sprite_import_edit",
            json!({"source": source, "expected_revision": "0", "dry_run": false,
                "edit": {"op": "replace", "definition": definition}}),
            false,
        )
    });
    assert_eq!(refused["code"], "unapplied_edits", "{refused}");
    assert!(
        studio
            .sprite_drafts
            .get_mut(&root, &source)
            .unwrap()
            .unapplied()
    );
}
