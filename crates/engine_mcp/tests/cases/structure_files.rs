//! A destructible's cooked structure file that its check refuses (`destruction::cooked`, which
//! Studio's Play, MCP's `debug_session` and export stand destructibles with) is reported by
//! `scene_validate` and Studio's Problems list alike, with a stable code, the entity, the file
//! and the check's own first finding, as export words it. Validation reports only: it refuses
//! and writes nothing, and reads an oversized file's length, not the file, as the check does.
//! A recipe set as well is refused first (`destruction.source_conflict`), before the file is
//! read, and reported so, and so is a destructible with neither a recipe nor a file
//! (`destruction.not_cooked`). A destructible with no `engine.transform` is refused by export
//! before anything else and reported so (`scene.destructible_no_transform`). The oversized files
//! here are sparse, so they take no disk space.
use super::meadowbrook::open;
use super::rename_prefab_references::{KIT, MAIN, with_prefabs};
use super::uncompilable_script::{export_error, mcp_problems, studio, studio_problems};
use engine_editor::StudioState;
use engine_scene::SceneEntityId;
use engine_scene::destruction::MAX_STRUCTURE_BYTES;
use engine_scene::preview::STRUCTURE_UNUSABLE;
use serde_json::{Value, json};
use std::path::Path;

const HOUSE: &str = include_str!("../../../../testdata/destruction/dollhouse.structure.json");
const ONE: &str = include_str!("../../../../testdata/destruction/one_pillar.structure.json");
const FOUR: &str = include_str!("../../../../testdata/destruction/four_pillars.structure.json");
const WALL: &str = "structures/wall.structure.json";
const DESTRUCTIBLE: &str = "engine.destructible";

fn edit_json(root: &Path, rel: &str, edit: impl FnOnce(&mut Value)) {
    let mut v: Value =
        serde_json::from_str(&std::fs::read_to_string(root.join(rel)).unwrap()).unwrap();
    edit(&mut v);
    std::fs::write(root.join(rel), serde_json::to_string_pretty(&v).unwrap()).unwrap();
}

fn cooked(structure: &str) -> Value {
    json!({"preset":"structural","material":"concrete","structure":structure,"recipe":null})
}

/// The item 68 fixture with `WALL` written as `text` (or left out), and the signpost (#4)
/// destructible from it.
fn fixture(text: Option<&str>) -> (tempfile::TempDir, std::path::PathBuf) {
    let (project, root) = with_prefabs();
    std::fs::create_dir_all(root.join("structures")).unwrap();
    if let Some(text) = text {
        std::fs::write(root.join(WALL), text).unwrap();
    }
    edit_json(&root, MAIN, |m| {
        m["entities"]["4"]["components"][DESTRUCTIBLE] = cooked(WALL);
    });
    (project, root)
}

/// The dollhouse with its first structural piece naming a material it does not have.
fn bad_material() -> String {
    let mut v: Value = serde_json::from_str(HOUSE).unwrap();
    v["pieces"][1]["material"] = json!(7);
    v.to_string()
}

/// The one problem validation reports for entity `id`'s structure `file`, whose check found
/// `code` at `path`.
fn problem(id: u64, file: &str, finding: &Value) -> Value {
    let f = finding;
    json!({
        "severity": "error",
        "message": format!(
            "Entity #{id}'s cooked structure `{file}` cannot be used, so it does not stand in Play and export refuses this map: {} at {} (expected {}, got {}). {}",
            str(&f["code"]), str(&f["path"]), str(&f["expected"]), str(&f["got"]), str(&f["hint"])
        ),
        "entity": id.to_string(),
        "asset_ref": file,
        "code": STRUCTURE_UNUSABLE,
        "asset_kind": "structure",
        "finding": f,
    })
}

fn str(v: &Value) -> &str {
    v.as_str().unwrap()
}

/// The destruction tool's first error finding for entity `id` (an uncooked destructible's
/// included, which export refuses too), without the fields a problem carries elsewhere.
fn tool_finding(c: &mut super::Client, id: u64) -> Value {
    let v = c.call(
        "destruction",
        json!({"operation":"validate","entity":id.to_string()}),
        true,
    );
    let findings = v["findings"].as_array().unwrap();
    let mut f = findings
        .iter()
        .find(|f| f["severity"] == "error")
        .or_else(|| findings.first())
        .unwrap()
        .clone();
    let f = f.as_object_mut().unwrap();
    assert_eq!(f.remove("entity").unwrap(), id.to_string());
    f.remove("severity");
    json!(f)
}

/// Export's refusal for that finding (`check_destructible`), word for word.
fn refusal(id: u64, f: &Value) -> String {
    format!(
        "Scene entity {id} is destructible but would not stand in the game: {} at {} (expected {}, got {}). {}",
        str(&f["code"]),
        str(&f["path"]),
        str(&f["expected"]),
        str(&f["got"]),
        str(&f["hint"])
    )
}

/// What Studio's Play logs about destructibles that do not stand.
fn play_log(root: &Path) -> Vec<String> {
    let mut s = studio(root);
    s.start_play().unwrap();
    s.console
        .iter()
        .filter(|e| e.text.contains("does not stand in Play"))
        .map(|e| e.text.clone())
        .collect()
}

#[test]
fn every_structure_file_its_check_refuses_is_reported_alike() {
    let cases: [(&str, Option<String>, &str); 6] = [
        ("missing", None, "destruction.structure_missing"),
        (
            "unparseable",
            Some("{ not json".into()),
            "destruction.structure_invalid",
        ),
        (
            "invalid",
            Some(bad_material()),
            "destruction.unknown_material",
        ),
        (
            "does not stand",
            Some(ONE.into()),
            "destruction.overloaded_at_rest",
        ),
        (
            "too large",
            Some(String::new()),
            "destruction.structure_too_large",
        ),
        ("misnamed", Some(HOUSE.into()), "destruction.structure_path"),
    ];
    for (what, text, code) in cases {
        let (_p, root) = fixture(text.as_deref());
        let mut file = WALL.to_owned();
        if what == "too large" {
            std::fs::File::create(root.join(WALL))
                .unwrap()
                .set_len(MAX_STRUCTURE_BYTES + 1)
                .unwrap();
        }
        if what == "misnamed" {
            file = "structures/wall.json".into();
            std::fs::rename(root.join(WALL), root.join(&file)).unwrap();
            edit_json(&root, MAIN, |m| {
                m["entities"]["4"]["components"][DESTRUCTIBLE] = cooked(&file);
            });
        }
        let mut c = open(&root, true);
        // The finding is the destruction tool's own, and export refuses with it.
        let finding = tool_finding(&mut c, 4);
        assert_eq!(finding["code"], code, "{what}");
        assert_eq!(
            mcp_problems(&mut c),
            [problem(4, &file, &finding)],
            "{what}"
        );
        assert_eq!(export_error(&mut c), Some(refusal(4, &finding)), "{what}");
        let s = studio(&root);
        assert_eq!(studio_problems(&s), [problem(4, &file, &finding)], "{what}");
        // Play still starts, and says the destructible does not stand, as before.
        let log = play_log(&root);
        assert_eq!(log.len(), 1, "{what}: {log:?}");
        assert!(
            log[0].starts_with("Destructible 4 does not stand in Play: "),
            "{log:?}"
        );
        assert!(log[0].contains(str(&finding["hint"])), "{log:?}");
        if what == "too large" {
            assert_eq!(
                finding["got"],
                format!(
                    "{} bytes, over {MAX_STRUCTURE_BYTES}",
                    MAX_STRUCTURE_BYTES + 1
                )
            );
        }
    }
}

#[test]
fn a_structure_that_stands_is_clean() {
    let (_p, root) = fixture(Some(HOUSE));
    let mut c = open(&root, true);
    assert_eq!(mcp_problems(&mut c), Vec::<Value>::new());
    assert_eq!(export_error(&mut c), None);
    let v = c.call("destruction", json!({"operation":"validate"}), true);
    assert_eq!(v["ok"], true);
    assert_eq!(studio_problems(&studio(&root)), Vec::<Value>::new());
    assert_eq!(play_log(&root), Vec::<String>::new());
    // The fixture without destructibles is clean too.
    drop(c);
    let (_q, plain) = with_prefabs();
    let mut c = open(&plain, true);
    assert_eq!(mcp_problems(&mut c), Vec::<Value>::new());
    assert_eq!(studio_problems(&studio(&plain)), Vec::<Value>::new());
}

#[test]
fn prefab_and_instance_structures_are_judged_alike() {
    let (_p, root) = fixture(Some(HOUSE));
    edit_json(&root, MAIN, |m| {
        m["entities"]["4"]["components"]
            .as_object_mut()
            .unwrap()
            .remove(DESTRUCTIBLE);
    });
    // The guide kit's prefab file makes its instance (#12) destructible.
    std::fs::write(root.join("structures/kit.structure.json"), "{ not json").unwrap();
    edit_json(&root, KIT, |k| {
        k["components"][DESTRUCTIBLE] = cooked("structures/kit.structure.json");
    });
    let mut c = open(&root, true);
    let finding = tool_finding(&mut c, 12);
    assert_eq!(finding["code"], "destruction.structure_invalid");
    let want = [problem(12, "structures/kit.structure.json", &finding)];
    assert_eq!(mcp_problems(&mut c), want);
    assert_eq!(export_error(&mut c), Some(refusal(12, &finding)));
    assert_eq!(studio_problems(&studio(&root)), want);
    // An instance override naming a good structure is judged by the instance's file.
    drop(c);
    edit_json(&root, MAIN, |m| {
        m["entities"]["12"]["components"][DESTRUCTIBLE] = cooked(WALL);
    });
    let mut c = open(&root, true);
    assert_eq!(mcp_problems(&mut c), Vec::<Value>::new());
    assert_eq!(studio_problems(&studio(&root)), Vec::<Value>::new());
}

#[test]
fn a_shared_structure_is_reported_once_per_entity_and_nothing_else_is_judged() {
    let (_p, root) = fixture(Some("{ not json"));
    edit_json(&root, MAIN, |m| {
        let e = &mut m["entities"];
        e["3"]["components"][DESTRUCTIBLE] = cooked(WALL);
        // A recipe alone is its own check's: an invalid one is the registry's problem only.
        e["2"]["components"][DESTRUCTIBLE] = both("", Some(recipe([0, 1, 1])));
    });
    let mut c = open(&root, true);
    let (three, four) = (tool_finding(&mut c, 3), tool_finding(&mut c, 4));
    let own = json!({"severity":"error","entity":"2","asset_ref":null,
        "message":"Invalid value for `engine.destructible.recipe`: recipe.cells: expected at least 1 cell on each axis, got [0, 1, 1]"});
    let want = [own, problem(3, WALL, &three), problem(4, WALL, &four)];
    assert_eq!(mcp_problems(&mut c), want);
    assert_eq!(studio_problems(&studio(&root)), want);
    assert_ne!(three["path"], four["path"], "each names its own entity");
}

#[test]
fn fixing_or_replacing_the_structure_clears_both_hosts() {
    let (_p, root) = fixture(Some(ONE));
    let mut c = open(&root, true);
    let mut s = studio(&root);
    assert_eq!(mcp_problems(&mut c).len(), 1);
    assert_eq!(studio_problems(&s).len(), 1);
    // Recooking the file clears it.
    std::fs::write(root.join(WALL), HOUSE).unwrap();
    s.refresh_validation();
    assert_eq!(mcp_problems(&mut c), Vec::<Value>::new());
    assert_eq!(studio_problems(&s), Vec::<Value>::new());
    // Pointing the destructible at another file, in either host, is judged by that file.
    std::fs::write(root.join(WALL), "{ not json").unwrap();
    std::fs::write(root.join("structures/house.structure.json"), HOUSE).unwrap();
    s.refresh_validation();
    assert_eq!(studio_problems(&s).len(), 1);
    s.set_entity_property(
        SceneEntityId(4),
        DESTRUCTIBLE,
        "structure",
        json!("structures/house.structure.json"),
        None,
    )
    .unwrap();
    assert_eq!(studio_problems(&s), Vec::<Value>::new());
    assert_eq!(mcp_problems(&mut c).len(), 1);
    c.call(
        "transaction_apply",
        json!({"expected_revision":"0","label":"Use the house","dry_run":false,"edits":[{
            "op":"component.set","entity":"4","component":DESTRUCTIBLE,
            "field":"structure","value":"structures/house.structure.json"}]}),
        true,
    );
    assert_eq!(mcp_problems(&mut c), Vec::<Value>::new());
    // Undo brings the bad file back, and its problem with it.
    c.call("undo", json!({"expected_revision":"1"}), true);
    assert_eq!(mcp_problems(&mut c).len(), 1);
    s.undo().unwrap();
    assert_eq!(studio_problems(&s).len(), 1);
}

#[test]
fn an_unusable_structure_refuses_nothing_else() {
    let (_p, root) = fixture(None);
    std::fs::File::create(root.join(WALL))
        .unwrap()
        .set_len(MAX_STRUCTURE_BYTES + 1)
        .unwrap();
    let before = std::fs::read(root.join(MAIN)).unwrap();
    let mut c = open(&root, true);
    let first = c.call("scene_validate", json!({}), true);
    assert_eq!(c.call("scene_validate", json!({}), true), first);
    assert_eq!(first["revision"], "0");
    assert_eq!(std::fs::read(root.join(MAIN)).unwrap(), before);
    assert_eq!(
        std::fs::metadata(root.join(WALL)).unwrap().len(),
        MAX_STRUCTURE_BYTES + 1
    );
    c.call("scene_save", json!({"expected_revision": "0"}), true);
    drop(c);
    let mut s: StudioState = studio(&root);
    s.set_entity_property(
        SceneEntityId(2),
        "sample.npc",
        "display_name",
        json!("Rowan the Guide"),
        None,
    )
    .unwrap();
    s.save_scene().unwrap();
    assert_eq!(studio_problems(&s).len(), 1);
}

/// `WALL` and its folder, last changed long enough ago that a kept check can trust them.
fn settle(root: &Path) {
    let then = std::time::SystemTime::now() - std::time::Duration::from_secs(10);
    for path in [root.join(WALL), root.join("structures")] {
        let mut options = std::fs::File::options();
        options.read(true);
        // Windows sets a time only through a handle with write-attributes access, and opens a
        // folder only with backup semantics.
        #[cfg(windows)]
        {
            use std::os::windows::fs::OpenOptionsExt;
            const FILE_WRITE_ATTRIBUTES: u32 = 0x0100;
            const FILE_FLAG_BACKUP_SEMANTICS: u32 = 0x0200_0000;
            options
                .access_mode(FILE_WRITE_ATTRIBUTES)
                .custom_flags(FILE_FLAG_BACKUP_SEMANTICS);
        }
        options.open(path).unwrap().set_modified(then).unwrap();
    }
}

#[test]
fn a_kept_check_is_redone_when_the_file_or_the_settings_change() {
    let (_p, root) = fixture(Some(ONE));
    settle(&root);
    let mut c = open(&root, true);
    let mut s = studio(&root);
    for _ in 0..2 {
        s.refresh_validation();
        assert_eq!(studio_problems(&s).len(), 1);
        assert_eq!(mcp_problems(&mut c).len(), 1);
    }
    // A cover is not checked for standing under its own weight, so that finding goes; the
    // pillar has no shapes, so it still cannot stand, and that is found instead (item 94).
    let code = |p: Vec<Value>| p[0]["finding"]["code"].as_str().unwrap().to_owned();
    assert_eq!(code(studio_problems(&s)), "destruction.overloaded_at_rest");
    s.set_entity_property(
        SceneEntityId(4),
        DESTRUCTIBLE,
        "preset",
        json!("cover"),
        None,
    )
    .unwrap();
    assert_eq!(code(studio_problems(&s)), "destruction.shapeless_piece");
    c.call(
        "transaction_apply",
        json!({"expected_revision":"0","label":"Make it cover","dry_run":false,"edits":[{
            "op":"component.set","entity":"4","component":DESTRUCTIBLE,
            "field":"preset","value":"cover"}]}),
        true,
    );
    assert_eq!(code(mcp_problems(&mut c)), "destruction.shapeless_piece");
    s.undo().unwrap();
    c.call("undo", json!({"expected_revision":"1"}), true);
    assert_eq!(studio_problems(&s).len(), 1);
    assert_eq!(mcp_problems(&mut c).len(), 1);
    // Recooking the file is seen though the check was kept.
    std::fs::write(root.join(WALL), HOUSE).unwrap();
    s.refresh_validation();
    assert_eq!(studio_problems(&s), Vec::<Value>::new());
    assert_eq!(mcp_problems(&mut c), Vec::<Value>::new());
    // So is the file going missing.
    settle(&root);
    s.refresh_validation();
    assert_eq!(mcp_problems(&mut c), Vec::<Value>::new());
    std::fs::remove_file(root.join(WALL)).unwrap();
    s.refresh_validation();
    let missing = studio_problems(&s);
    assert_eq!(missing.len(), 1);
    assert_eq!(
        missing[0]["finding"]["code"],
        "destruction.structure_missing"
    );
    assert_eq!(mcp_problems(&mut c), missing);
}

fn recipe(cells: [u32; 3]) -> Value {
    json!({"shape":"grid","size_m":[4.0,2.0,0.2],"cells":cells})
}

/// A destructible cooked from `structure` and, unless `None`, from `recipe` too.
fn both(structure: &str, recipe: Option<Value>) -> Value {
    json!({"preset":"structural","material":"brick","structure":structure,"recipe":recipe})
}

fn set_destructible(root: &Path, entity: &str, value: Value) {
    edit_json(root, MAIN, |m| {
        m["entities"][entity]["components"][DESTRUCTIBLE] = value;
    });
}

#[test]
fn a_recipe_set_with_a_structure_file_is_reported_alike_whatever_the_file() {
    // The conflict is judged before the file is read, so it comes first for every file.
    let cases: [(&str, Option<String>); 5] = [
        ("good", Some(HOUSE.into())),
        ("missing", None),
        ("unparseable", Some("{ not json".into())),
        ("invalid", Some(bad_material())),
        ("too large", Some(String::new())),
    ];
    for (what, text) in cases {
        let (_p, root) = fixture(text.as_deref());
        if what == "too large" {
            std::fs::File::create(root.join(WALL))
                .unwrap()
                .set_len(MAX_STRUCTURE_BYTES + 1)
                .unwrap();
        }
        set_destructible(&root, "4", both(WALL, Some(recipe([2, 1, 1]))));
        let mut c = open(&root, true);
        let finding = tool_finding(&mut c, 4);
        assert_eq!(finding["code"], "destruction.source_conflict", "{what}");
        assert_eq!(
            finding["path"],
            "scene/entities/4/components/engine.destructible/recipe"
        );
        assert_eq!(finding["got"], format!("recipe and {WALL}"));
        let want = [problem(4, WALL, &finding)];
        assert_eq!(mcp_problems(&mut c), want, "{what}");
        assert_eq!(export_error(&mut c), Some(refusal(4, &finding)), "{what}");
        assert_eq!(studio_problems(&studio(&root)), want, "{what}");
        // Play still starts and says so, as before.
        let log = play_log(&root);
        assert_eq!(log.len(), 1, "{what}: {log:?}");
        assert!(log[0].contains("destruction.source_conflict"), "{log:?}");
    }
}

#[test]
fn a_recipe_alone_and_a_structure_alone_are_clean() {
    for value in [both("", Some(recipe([2, 1, 1]))), cooked(WALL)] {
        let (_p, root) = fixture(Some(HOUSE));
        set_destructible(&root, "4", value);
        let mut c = open(&root, true);
        assert_eq!(mcp_problems(&mut c), Vec::<Value>::new());
        assert_eq!(export_error(&mut c), None);
        assert_eq!(studio_problems(&studio(&root)), Vec::<Value>::new());
        assert_eq!(play_log(&root), Vec::<String>::new());
    }
}

#[test]
fn an_invalid_recipe_with_a_structure_keeps_its_own_problem() {
    let (_p, root) = fixture(Some(HOUSE));
    set_destructible(&root, "4", both(WALL, Some(recipe([0, 1, 1]))));
    let mut c = open(&root, true);
    let finding = tool_finding(&mut c, 4);
    assert_eq!(finding["code"], "destruction.source_conflict");
    let own = json!({"severity":"error","entity":"4","asset_ref":null,
        "message":"Invalid value for `engine.destructible.recipe`: recipe.cells: expected at least 1 cell on each axis, got [0, 1, 1]"});
    let want = [own.clone(), problem(4, WALL, &finding)];
    assert_eq!(mcp_problems(&mut c), want);
    // Export gives the conflict first; Studio's Play refuses with the recipe's own words.
    assert_eq!(export_error(&mut c), Some(refusal(4, &finding)));
    let mut s = studio(&root);
    assert_eq!(studio_problems(&s), want);
    assert_eq!(s.start_play().unwrap_err().to_string(), own["message"]);
}

#[test]
fn prefab_instance_and_override_conflicts_are_judged_alike() {
    // Prefab file with both; prefab with the file and the instance adding a recipe; prefab
    // with a recipe and the instance adding the file; and a file two entities share.
    let (kit_both, kit_file, kit_recipe) = (
        both(WALL, Some(recipe([2, 1, 1]))),
        cooked(WALL),
        both("", Some(recipe([2, 1, 1]))),
    );
    let cases = [
        (kit_both, None),
        (kit_file, Some(json!({"recipe": recipe([2, 1, 1])}))),
        (kit_recipe, Some(json!({"structure": WALL}))),
    ];
    for (kit, instance) in cases {
        let (_p, root) = fixture(Some(HOUSE));
        edit_json(&root, MAIN, |m| {
            let e = &mut m["entities"];
            e["4"]["components"]
                .as_object_mut()
                .unwrap()
                .remove(DESTRUCTIBLE);
            if let Some(over) = &instance {
                e["12"]["components"][DESTRUCTIBLE] = over.clone();
            }
        });
        edit_json(&root, KIT, |k| k["components"][DESTRUCTIBLE] = kit.clone());
        let mut c = open(&root, true);
        let finding = tool_finding(&mut c, 12);
        assert_eq!(
            finding["code"], "destruction.source_conflict",
            "{instance:?}"
        );
        let want = [problem(12, WALL, &finding)];
        assert_eq!(mcp_problems(&mut c), want, "{instance:?}");
        assert_eq!(export_error(&mut c), Some(refusal(12, &finding)));
        assert_eq!(studio_problems(&studio(&root)), want, "{instance:?}");
    }
    let (_p, root) = fixture(Some(HOUSE));
    set_destructible(&root, "3", both(WALL, Some(recipe([2, 1, 1]))));
    set_destructible(&root, "4", both(WALL, Some(recipe([2, 1, 1]))));
    let mut c = open(&root, true);
    let want = [
        problem(3, WALL, &tool_finding(&mut c, 3)),
        problem(4, WALL, &tool_finding(&mut c, 4)),
    ];
    assert_eq!(mcp_problems(&mut c), want);
    assert_eq!(studio_problems(&studio(&root)), want);
}

#[test]
fn removing_either_source_clears_the_conflict_in_both_hosts() {
    // The file is bad too: without the recipe it is reported once, as the file's problem.
    let (_p, root) = fixture(Some("{ not json"));
    set_destructible(&root, "4", both(WALL, Some(recipe([2, 1, 1]))));
    let mut c = open(&root, true);
    let mut s = studio(&root);
    let code =
        |p: &[Value]| -> Vec<Value> { p.iter().map(|p| p["finding"]["code"].clone()).collect() };
    assert_eq!(
        code(&mcp_problems(&mut c)),
        [json!("destruction.source_conflict")]
    );
    assert_eq!(
        code(&studio_problems(&s)),
        [json!("destruction.source_conflict")]
    );
    let set = |c: &mut super::Client, rev: &str, field: &str, value: Value| {
        c.call(
            "transaction_apply",
            json!({"expected_revision":rev,"label":"Edit","dry_run":false,"edits":[{
                "op":"component.set","entity":"4","component":DESTRUCTIBLE,
                "field":field,"value":value}]}),
            true,
        );
    };
    // Clearing the recipe leaves the file's own problem, once.
    set(&mut c, "0", "recipe", Value::Null);
    s.set_entity_property(SceneEntityId(4), DESTRUCTIBLE, "recipe", Value::Null, None)
        .unwrap();
    let file = [problem(4, WALL, &tool_finding(&mut c, 4))];
    assert_eq!(file[0]["finding"]["code"], "destruction.structure_invalid");
    assert_eq!(mcp_problems(&mut c), file);
    assert_eq!(studio_problems(&s), file);
    // Undo brings the conflict back.
    c.call("undo", json!({"expected_revision":"1"}), true);
    s.undo().unwrap();
    assert_eq!(
        code(&mcp_problems(&mut c)),
        [json!("destruction.source_conflict")]
    );
    assert_eq!(
        code(&studio_problems(&s)),
        [json!("destruction.source_conflict")]
    );
    // Clearing the structure instead leaves a recipe, which is clean.
    set(&mut c, "2", "structure", json!(""));
    s.set_entity_property(SceneEntityId(4), DESTRUCTIBLE, "structure", json!(""), None)
        .unwrap();
    assert_eq!(mcp_problems(&mut c), Vec::<Value>::new());
    assert_eq!(studio_problems(&s), Vec::<Value>::new());
    let out = c.rpc(
        "tools/call",
        json!({"name":"scene_export","arguments":{"expected_revision":"3","target":"web","dry_run":true}}),
    );
    assert_eq!(
        out["result"]["structuredContent"]["message"],
        Value::Null,
        "{out}"
    );
    assert_ne!(out["result"]["isError"], true, "{out}");
}

/// The one problem validation reports for uncooked destructible `id`, whose check found
/// `finding`.
fn uncooked(id: u64, finding: &Value) -> Value {
    let f = finding;
    json!({
        "severity": "error",
        "message": format!(
            "Entity #{id}'s destructible has no structure, so it does not stand in Play and export refuses this map: {} at {} (expected {}, got {}). {}",
            str(&f["code"]), str(&f["path"]), str(&f["expected"]), str(&f["got"]), str(&f["hint"])
        ),
        "entity": id.to_string(),
        "asset_ref": null,
        "code": STRUCTURE_UNUSABLE,
        "finding": f,
    })
}

#[test]
fn an_uncooked_destructible_is_reported_alike() {
    // The component's defaults, no fields at all, and a cover: none names a recipe or a file.
    for value in [
        cooked(""),
        json!({}),
        json!({"preset":"cover","material":"wood","structure":"","recipe":null}),
    ] {
        let (_p, root) = fixture(None);
        set_destructible(&root, "4", value.clone());
        let mut c = open(&root, true);
        let finding = tool_finding(&mut c, 4);
        assert_eq!(finding["code"], "destruction.not_cooked", "{value}");
        assert_eq!(
            finding["path"],
            "scene/entities/4/components/engine.destructible/recipe"
        );
        // The destruction tool calls it an error, not `ok`, as export refuses it (hub #2740).
        let tool = c.call(
            "destruction",
            json!({"operation":"validate","entity":"4"}),
            true,
        );
        assert_eq!(
            (&tool["ok"], &tool["findings"][0]["severity"]),
            (&json!(false), &json!("error"))
        );
        let want = [uncooked(4, &finding)];
        assert_eq!(mcp_problems(&mut c), want, "{value}");
        assert_eq!(export_error(&mut c), Some(refusal(4, &finding)), "{value}");
        assert_eq!(studio_problems(&studio(&root)), want, "{value}");
        let log = play_log(&root);
        assert_eq!(log.len(), 1, "{log:?}");
        assert!(log[0].contains("destruction.not_cooked"), "{log:?}");
    }
}

#[test]
fn prefab_and_instance_uncooked_destructibles_are_judged_alike() {
    // A prefab file with no source, an instance clearing the prefab's recipe, and an instance
    // clearing the prefab's structure file.
    let cases = [
        (cooked(""), None),
        (
            both("", Some(recipe([2, 1, 1]))),
            Some(json!({"recipe": null})),
        ),
        (cooked(WALL), Some(json!({"structure": ""}))),
    ];
    for (kit, instance) in cases {
        let (_p, root) = fixture(Some(HOUSE));
        edit_json(&root, MAIN, |m| {
            let e = &mut m["entities"];
            e["4"]["components"]
                .as_object_mut()
                .unwrap()
                .remove(DESTRUCTIBLE);
            if let Some(over) = &instance {
                e["12"]["components"][DESTRUCTIBLE] = over.clone();
            }
        });
        edit_json(&root, KIT, |k| k["components"][DESTRUCTIBLE] = kit.clone());
        let mut c = open(&root, true);
        let finding = tool_finding(&mut c, 12);
        assert_eq!(finding["code"], "destruction.not_cooked", "{instance:?}");
        let want = [uncooked(12, &finding)];
        assert_eq!(mcp_problems(&mut c), want, "{instance:?}");
        assert_eq!(export_error(&mut c), Some(refusal(12, &finding)));
        assert_eq!(studio_problems(&studio(&root)), want, "{instance:?}");
    }
}

#[test]
fn giving_an_uncooked_destructible_a_source_clears_both_hosts() {
    let (_p, root) = fixture(Some(HOUSE));
    set_destructible(&root, "4", cooked(""));
    let mut c = open(&root, true);
    let mut s = studio(&root);
    assert_eq!(mcp_problems(&mut c).len(), 1);
    assert_eq!(studio_problems(&s).len(), 1);
    let set = |c: &mut super::Client, rev: &str, field: &str, value: Value| {
        c.call(
            "transaction_apply",
            json!({"expected_revision":rev,"label":"Edit","dry_run":false,"edits":[{
                "op":"component.set","entity":"4","component":DESTRUCTIBLE,
                "field":field,"value":value}]}),
            true,
        );
    };
    let tool_ok = |c: &mut super::Client| {
        c.call(
            "destruction",
            json!({"operation":"validate","entity":"4"}),
            true,
        )["ok"]
            .clone()
    };
    assert_eq!(tool_ok(&mut c), false);
    // A recipe clears it; Undo brings it back.
    set(&mut c, "0", "recipe", recipe([2, 1, 1]));
    s.set_entity_property(
        SceneEntityId(4),
        DESTRUCTIBLE,
        "recipe",
        recipe([2, 1, 1]),
        None,
    )
    .unwrap();
    assert_eq!(mcp_problems(&mut c), Vec::<Value>::new());
    assert_eq!(studio_problems(&s), Vec::<Value>::new());
    assert_eq!(tool_ok(&mut c), true);
    c.call("undo", json!({"expected_revision":"1"}), true);
    s.undo().unwrap();
    let back = [uncooked(4, &tool_finding(&mut c, 4))];
    assert_eq!(mcp_problems(&mut c), back);
    assert_eq!(studio_problems(&s), back);
    assert_eq!(tool_ok(&mut c), false);
    // So does a structure file that stands.
    set(&mut c, "2", "structure", json!(WALL));
    s.set_entity_property(
        SceneEntityId(4),
        DESTRUCTIBLE,
        "structure",
        json!(WALL),
        None,
    )
    .unwrap();
    assert_eq!(mcp_problems(&mut c), Vec::<Value>::new());
    assert_eq!(studio_problems(&s), Vec::<Value>::new());
    assert_eq!(tool_ok(&mut c), true);
}

#[test]
fn settings_that_do_not_read_keep_their_own_problem() {
    // Settings the registry refuses: its problem only, and Play and export refuse as before.
    let (_p, root) = fixture(None);
    set_destructible(&root, "4", json!({"structure": "", "wat": 1}));
    let mut c = open(&root, true);
    let own = json!({"severity":"error","entity":"4","asset_ref":null,
        "message":"Unknown property `wat` on component `engine.destructible`"});
    assert_eq!(mcp_problems(&mut c), std::slice::from_ref(&own));
    assert_eq!(studio_problems(&studio(&root)), std::slice::from_ref(&own));
    assert_eq!(
        export_error(&mut c),
        Some("Scene entity 4 has an engine.destructible that does not read: unknown field `wat`, expected one of `preset`, `material`, `structure`, `recipe`".into())
    );
    assert_eq!(
        studio(&root).start_play().unwrap_err().to_string(),
        own["message"]
    );
}

/// The one problem validation reports for destructible `id` with nowhere to stand.
fn unplaced(id: u64) -> Value {
    json!({
        "severity": "error",
        "message": format!(
            "Entity #{id} is destructible but has no engine.transform, so it has nowhere to stand: it does not stand in Play and export refuses this map. Give it a position."
        ),
        "entity": id.to_string(),
        "asset_ref": null,
        "code": engine_scene::preview::DESTRUCTIBLE_NO_TRANSFORM,
        "finding": no_place_finding(id),
    })
}

/// The finding every destruction host gives for destructible `id` with nowhere to stand
/// (`engine_scene::destruction::no_place`), as a validation problem carries it.
fn no_place_finding(id: u64) -> Value {
    json!({
        "code": engine_scene::preview::DESTRUCTIBLE_NO_TRANSFORM,
        "path": format!("scene/entities/{id}/components/engine.transform"),
        "expected": "an engine.transform",
        "got": "none",
        "hint": "Give it a position.",
    })
}

fn no_place(id: u64) -> String {
    format!(
        "Scene entity {id} is destructible but has no engine.transform, so it has nowhere to stand. Give it a position."
    )
}

/// Whether Studio's Play stood destructible `id`, and what it said about destructibles.
fn played(root: &Path, id: u64) -> (bool, Vec<String>) {
    let mut s = studio(root);
    s.start_play().unwrap();
    let stood = s
        .pie
        .as_ref()
        .and_then(|p| {
            p.session
                .app
                .resources
                .get::<engine_destruction_2d::runtime::Destruction2d>()
        })
        .is_some_and(|d| d.view(engine_destruction::StructureId(id)).is_some());
    let log = s
        .console
        .iter()
        .filter(|e| e.text.contains("does not stand"))
        .map(|e| e.text.clone())
        .collect();
    (stood, log)
}

/// The fixture with #4 no longer destructible and a new #20 with `components`.
fn lone(text: Option<&str>, components: Value) -> (tempfile::TempDir, std::path::PathBuf) {
    let (project, root) = fixture(text);
    edit_json(&root, MAIN, |m| {
        m["entities"]["4"]["components"]
            .as_object_mut()
            .unwrap()
            .remove(DESTRUCTIBLE);
        m["entities"]["20"] = json!({"id": 20, "components": components});
        m["next_entity_id"] = json!(21);
    });
    (project, root)
}

#[test]
fn a_destructible_with_nowhere_to_stand_is_reported_alike_whatever_its_structure() {
    // Export refuses the missing transform before anything else, so it is the one problem:
    // for a good recipe or file, and for one items 77-79 would otherwise report.
    let cases = [
        both("", Some(recipe([2, 1, 1]))),
        cooked(WALL),
        cooked(""),
        both(WALL, Some(recipe([2, 1, 1]))),
        cooked("structures/gone.structure.json"),
    ];
    for value in cases {
        let (_p, root) = lone(Some(HOUSE), json!({DESTRUCTIBLE: value.clone()}));
        let mut c = open(&root, true);
        assert_eq!(mcp_problems(&mut c), [unplaced(20)], "{value}");
        assert_eq!(export_error(&mut c), Some(no_place(20)), "{value}");
        assert_eq!(studio_problems(&studio(&root)), [unplaced(20)], "{value}");
        // Play does not stand it, and lists it once, with validation's code (hub #2746).
        assert_eq!(
            played(&root, 20),
            (false, vec![play_no_place(20)]),
            "{value}"
        );
    }
}

#[test]
fn a_placed_destructible_and_an_invalid_transform_are_judged_as_before() {
    // With a transform, a good recipe stands and is clean.
    let place = json!({"xy": [0.0, 0.0]});
    let (_p, root) = lone(
        Some(HOUSE),
        json!({DESTRUCTIBLE: both("", Some(recipe([2, 1, 1]))), "engine.transform": place}),
    );
    let mut c = open(&root, true);
    assert_eq!(mcp_problems(&mut c), Vec::<Value>::new());
    assert_eq!(export_error(&mut c), None);
    assert_eq!(studio_problems(&studio(&root)), Vec::<Value>::new());
    assert_eq!(played(&root, 20), (true, Vec::new()));
    drop(c);
    // A transform that is there but invalid is the registry's problem, not a missing one;
    // export refuses it in the registry's words (item 85).
    let (_q, root) = lone(
        Some(HOUSE),
        json!({DESTRUCTIBLE: both("", Some(recipe([2, 1, 1]))), "engine.transform": {"xy": "bad"}}),
    );
    let mut c = open(&root, true);
    let own = json!({"severity":"error","entity":"20","asset_ref":null,
        "message":"Invalid value for `engine.transform.xy`: expected [x, y] float array"});
    assert_eq!(mcp_problems(&mut c), std::slice::from_ref(&own));
    assert_eq!(studio_problems(&studio(&root)), std::slice::from_ref(&own));
    assert_eq!(
        export_error(&mut c),
        Some(format!(
            "Scene entity 20 has an engine.transform the game cannot place: {}",
            own["message"].as_str().unwrap()
        ))
    );
    drop(c);
    // Settings that do not read keep the registry's problem; export refuses the missing
    // transform first, so that is reported too.
    let (_r, root) = lone(
        Some(HOUSE),
        json!({DESTRUCTIBLE: {"structure": "", "wat": 1}}),
    );
    let mut c = open(&root, true);
    let own = json!({"severity":"error","entity":"20","asset_ref":null,
        "message":"Unknown property `wat` on component `engine.destructible`"});
    let want = [own, unplaced(20)];
    assert_eq!(mcp_problems(&mut c), want);
    assert_eq!(export_error(&mut c), Some(no_place(20)));
    assert_eq!(studio_problems(&studio(&root)), want);
}

#[test]
fn a_prefab_destructible_is_judged_by_its_instance_transform() {
    for placed in [true, false] {
        let (_p, root) = fixture(Some(HOUSE));
        edit_json(&root, MAIN, |m| {
            let e = &mut m["entities"];
            e["4"]["components"]
                .as_object_mut()
                .unwrap()
                .remove(DESTRUCTIBLE);
            if !placed {
                e["12"]["components"]
                    .as_object_mut()
                    .unwrap()
                    .remove("engine.transform");
            }
        });
        // The guide kit's prefab file gives no transform; the instance places it.
        edit_json(&root, KIT, |k| {
            k["components"][DESTRUCTIBLE] = both("", Some(recipe([2, 1, 1])));
        });
        let mut c = open(&root, true);
        let want: Vec<Value> = if placed {
            Vec::new()
        } else {
            vec![unplaced(12)]
        };
        assert_eq!(mcp_problems(&mut c), want);
        assert_eq!(export_error(&mut c), (!placed).then(|| no_place(12)));
        assert_eq!(studio_problems(&studio(&root)), want);
        assert_eq!(played(&root, 12).0, placed);
    }
}

#[test]
fn giving_it_a_transform_clears_both_hosts_and_shows_what_comes_next() {
    // Uncooked as well: once it has a place, item 79's problem is the one export gives next.
    let (_p, root) = lone(Some(HOUSE), json!({DESTRUCTIBLE: cooked("")}));
    let mut c = open(&root, true);
    let mut s = studio(&root);
    assert_eq!(mcp_problems(&mut c), [unplaced(20)]);
    assert_eq!(studio_problems(&s), [unplaced(20)]);
    c.call(
        "transaction_apply",
        json!({"expected_revision":"0","label":"Place it","dry_run":false,"edits":[{
            "op":"component.set","entity":"20","component":"engine.transform",
            "field":"xy","value":[0.0, 0.0]}]}),
        true,
    );
    s.set_entity_property(
        SceneEntityId(20),
        "engine.transform",
        "xy",
        json!([0.0, 0.0]),
        None,
    )
    .unwrap();
    let next = [uncooked(20, &tool_finding(&mut c, 20))];
    assert_eq!(mcp_problems(&mut c), next);
    assert_eq!(studio_problems(&s), next);
    // Undo takes the place away again.
    c.call("undo", json!({"expected_revision":"1"}), true);
    s.undo().unwrap();
    assert_eq!(mcp_problems(&mut c), [unplaced(20)]);
    assert_eq!(studio_problems(&s), [unplaced(20)]);
    // Placed and cooked from a recipe, it is clean.
    for (rev, field, value) in [
        ("2", "engine.transform", json!([0.0, 0.0])),
        ("3", DESTRUCTIBLE, recipe([2, 1, 1])),
    ] {
        let (component, field) = if field == DESTRUCTIBLE {
            (DESTRUCTIBLE, "recipe")
        } else {
            ("engine.transform", "xy")
        };
        c.call(
            "transaction_apply",
            json!({"expected_revision":rev,"label":"Edit","dry_run":false,"edits":[{
                "op":"component.set","entity":"20","component":component,
                "field":field,"value":value}]}),
            true,
        );
        s.set_entity_property(SceneEntityId(20), component, field, value, None)
            .unwrap();
    }
    assert_eq!(mcp_problems(&mut c), Vec::<Value>::new());
    assert_eq!(studio_problems(&s), Vec::<Value>::new());
}

/// The dollhouse with structural piece `i`'s shape removed.
fn unshaped(i: usize) -> String {
    let mut v: Value = serde_json::from_str(HOUSE).unwrap();
    v["pieces"][i].as_object_mut().unwrap().remove("shape");
    v.to_string()
}

/// A structure the check accepts whose structural pieces have no shape stands in neither side
/// view, so Play skips it. Both hosts report it alike, the destruction tool reports the same
/// finding, export refuses with it, and Play logs it: four pillars with no shapes at all, the
/// dollhouse with one structural piece unshaped, and four pillars as a cover.
#[test]
fn a_structure_whose_structural_pieces_have_no_shape_is_reported_alike() {
    let cases: [(&str, String, &str, usize); 3] = [
        ("four pillars", FOUR.into(), "structural", 1),
        ("one piece unshaped", unshaped(5), "structural", 5),
        ("a cover", FOUR.into(), "cover", 1),
    ];
    for (what, text, preset, piece) in cases {
        let (_p, root) = fixture(Some(&text));
        edit_json(&root, MAIN, |m| {
            m["entities"]["4"]["components"][DESTRUCTIBLE]["preset"] = json!(preset);
        });
        let mut c = open(&root, true);
        let finding = tool_finding(&mut c, 4);
        let want = json!({
            "code": "destruction.shapeless_piece",
            "path": format!("{WALL}#pieces[{piece}].shape"),
            "expected": "a shape on every structural piece",
            "got": "none",
            "hint": "Recook the structure; recipes give every piece a shape.",
        });
        assert_eq!(finding, want, "{what}");
        assert_eq!(mcp_problems(&mut c), [problem(4, WALL, &finding)], "{what}");
        assert_eq!(export_error(&mut c), Some(refusal(4, &finding)), "{what}");
        let real = super::file_caps::export_for_real(&mut c);
        assert_eq!(
            real,
            Some(refusal(4, &finding)),
            "{what}: the real export refuses alike"
        );
        assert_eq!(
            studio_problems(&studio(&root)),
            [problem(4, WALL, &finding)],
            "{what}"
        );
        // Play still starts, and still does not stand it, saying why in the same words.
        let log = play_log(&root);
        let said = format!(
            "Destructible 4 does not stand in Play: destruction.shapeless_piece at {WALL}#pieces[{piece}].shape (expected a shape on every structural piece, got none). Recook the structure; recipes give every piece a shape."
        );
        assert_eq!(log, [said], "{what}");
    }
}

/// Pieces that are not structural need no shape: the dollhouse, whose anchor has none, stands,
/// is clean and exports. A structure that does not stand under its own weight is still
/// reported for that first, once.
#[test]
fn only_structural_pieces_need_a_shape() {
    let house: Value = serde_json::from_str(HOUSE).unwrap();
    assert_eq!(house["pieces"][0]["role"], "anchor");
    assert!(house["pieces"][0].get("shape").is_none());
    let (_p, root) = fixture(Some(HOUSE));
    let mut c = open(&root, true);
    assert_eq!(mcp_problems(&mut c), Vec::<Value>::new());
    assert_eq!(export_error(&mut c), None);
    assert_eq!(studio_problems(&studio(&root)), Vec::<Value>::new());
    assert_eq!(play_log(&root), Vec::<String>::new());
    drop(c);
    // One pillar, shapeless too, is reported for its weight, as before, and only that.
    let (_q, root) = fixture(Some(ONE));
    let mut c = open(&root, true);
    let problems = mcp_problems(&mut c);
    assert_eq!(problems.len(), 1);
    assert_eq!(
        problems[0]["finding"]["code"],
        "destruction.overloaded_at_rest"
    );
}

/// A prefab's shapeless structure is reported on its instance (#12) alike, and an instance
/// override naming a structure that stands is clean.
#[test]
fn a_prefab_structure_with_no_shapes_is_reported_on_its_instance() {
    let (_p, root) = fixture(Some(HOUSE));
    edit_json(&root, MAIN, |m| {
        m["entities"]["4"]["components"]
            .as_object_mut()
            .unwrap()
            .remove(DESTRUCTIBLE);
    });
    std::fs::write(root.join("structures/kit.structure.json"), FOUR).unwrap();
    edit_json(&root, KIT, |k| {
        k["components"][DESTRUCTIBLE] = cooked("structures/kit.structure.json");
    });
    let mut c = open(&root, true);
    let finding = tool_finding(&mut c, 12);
    assert_eq!(finding["code"], "destruction.shapeless_piece");
    let want = [problem(12, "structures/kit.structure.json", &finding)];
    assert_eq!(mcp_problems(&mut c), want);
    assert_eq!(export_error(&mut c), Some(refusal(12, &finding)));
    assert_eq!(studio_problems(&studio(&root)), want);
    drop(c);
    edit_json(&root, MAIN, |m| {
        m["entities"]["12"]["components"][DESTRUCTIBLE] = cooked(WALL);
    });
    let mut c = open(&root, true);
    assert_eq!(mcp_problems(&mut c), Vec::<Value>::new());
    assert_eq!(studio_problems(&studio(&root)), Vec::<Value>::new());
}

/// Recooking a shapeless structure with shapes clears both hosts, and Play stands it.
#[test]
fn recooking_a_shapeless_structure_clears_both_hosts() {
    let (_p, root) = fixture(Some(FOUR));
    let mut c = open(&root, true);
    let mut s = studio(&root);
    assert_eq!(mcp_problems(&mut c).len(), 1);
    assert_eq!(studio_problems(&s).len(), 1);
    std::fs::write(root.join(WALL), HOUSE).unwrap();
    s.refresh_validation();
    assert_eq!(mcp_problems(&mut c), Vec::<Value>::new());
    assert_eq!(studio_problems(&s), Vec::<Value>::new());
    assert_eq!(export_error(&mut c), None);
    assert_eq!(play_log(&root), Vec::<String>::new());
}

/// `structure` (a cooked structure's text) with its gravity set to `g`.
fn regrav(structure: &str, g: Value) -> String {
    let mut v: Value = serde_json::from_str(structure).unwrap();
    v["gravity"] = g;
    v.to_string()
}

/// The finding for a structure whose gravity `got` is not along -y, in the side view's words.
fn not_side_view(got: &str) -> Value {
    json!({
        "code": "destruction.not_side_view",
        "path": format!("{WALL}#gravity"),
        "expected": "gravity along -y, as recipes cook it",
        "got": got,
        "hint": "A side view stands structures cooked with y up.",
    })
}

/// A structure the check accepts whose gravity is not along -y does not stand in the 2D side
/// view, so Play skips it. Both hosts report it alike, the destruction tool reports the same
/// finding, export refuses with it, and Play logs it: the dollhouse tilted, upside down, cooked
/// z-down, and z-down as a cover.
#[test]
fn a_structure_cooked_with_another_gravity_is_reported_alike() {
    let cases = [
        (
            "tilted",
            json!([0.0, -9.81, 0.5]),
            "structural",
            "[0.0, -9.81, 0.5]",
        ),
        (
            "upside down",
            json!([0.0, 9.81, 0.0]),
            "structural",
            "[0.0, 9.81, 0.0]",
        ),
        (
            "z down",
            json!([0.0, 0.0, -9.81]),
            "structural",
            "[0.0, 0.0, -9.81]",
        ),
        (
            "a cover",
            json!([0.0, 0.0, -9.81]),
            "cover",
            "[0.0, 0.0, -9.81]",
        ),
    ];
    for (what, g, preset, got) in cases {
        let (_p, root) = fixture(Some(&regrav(HOUSE, g)));
        edit_json(&root, MAIN, |m| {
            m["entities"]["4"]["components"][DESTRUCTIBLE]["preset"] = json!(preset);
        });
        let mut c = open(&root, true);
        let finding = tool_finding(&mut c, 4);
        assert_eq!(finding, not_side_view(got), "{what}");
        assert_eq!(mcp_problems(&mut c), [problem(4, WALL, &finding)], "{what}");
        assert_eq!(export_error(&mut c), Some(refusal(4, &finding)), "{what}");
        let real = super::file_caps::export_for_real(&mut c);
        assert_eq!(
            real,
            Some(refusal(4, &finding)),
            "{what}: the real export refuses alike"
        );
        assert_eq!(
            studio_problems(&studio(&root)),
            [problem(4, WALL, &finding)],
            "{what}"
        );
        // Play still starts, and still does not stand it, saying why in the same words.
        let said = format!(
            "Destructible 4 does not stand in Play: destruction.not_side_view at {WALL}#gravity (expected gravity along -y, as recipes cook it, got {got}). A side view stands structures cooked with y up."
        );
        assert_eq!(play_log(&root), [said], "{what}");
    }
}

/// The side view judges gravity before shapes: four pillars cooked z-down, as a cover (so no
/// load check judges them first), are reported for their gravity, once, as Play says.
#[test]
fn gravity_is_judged_before_shapes_as_the_side_view_judges_it() {
    let (_p, root) = fixture(Some(&regrav(FOUR, json!([0.0, 0.0, -9.81]))));
    edit_json(&root, MAIN, |m| {
        m["entities"]["4"]["components"][DESTRUCTIBLE]["preset"] = json!("cover");
    });
    let mut c = open(&root, true);
    let finding = not_side_view("[0.0, 0.0, -9.81]");
    assert_eq!(tool_finding(&mut c, 4), finding);
    assert_eq!(mcp_problems(&mut c), [problem(4, WALL, &finding)]);
    assert_eq!(
        studio_problems(&studio(&root)),
        [problem(4, WALL, &finding)]
    );
    assert_eq!(export_error(&mut c), Some(refusal(4, &finding)));
    let log = play_log(&root);
    assert_eq!(log.len(), 1);
    assert!(log[0].contains("destruction.not_side_view at "), "{log:?}");
}

/// Gravity along -y stands at any strength, and -0.0 is 0.0: clean, exported and stood as
/// before. Zero gravity keeps its own finding from the data checks, once.
#[test]
fn gravity_along_minus_y_stands_at_any_strength() {
    for g in [
        json!([0.0, -9.81, 0.0]),
        json!([0.0, -1.62, 0.0]),
        json!([-0.0, -9.81, -0.0]),
    ] {
        let (_p, root) = fixture(Some(&regrav(HOUSE, g.clone())));
        let mut c = open(&root, true);
        assert_eq!(mcp_problems(&mut c), Vec::<Value>::new(), "{g}");
        assert_eq!(export_error(&mut c), None, "{g}");
        assert_eq!(studio_problems(&studio(&root)), Vec::<Value>::new(), "{g}");
        assert_eq!(play_log(&root), Vec::<String>::new(), "{g}");
    }
    let (_p, root) = fixture(Some(&regrav(HOUSE, json!([0.0, 0.0, 0.0]))));
    let mut c = open(&root, true);
    let problems = mcp_problems(&mut c);
    assert_eq!(problems.len(), 1);
    assert_eq!(problems[0]["finding"]["code"], "destruction.bad_gravity");
}

/// A prefab's structure cooked z-down is reported on its instance (#12) alike and refused by
/// export, and an instance override naming a structure that stands is clean.
#[test]
fn a_prefab_structure_with_another_gravity_is_reported_on_its_instance() {
    let (_p, root) = fixture(Some(HOUSE));
    edit_json(&root, MAIN, |m| {
        m["entities"]["4"]["components"]
            .as_object_mut()
            .unwrap()
            .remove(DESTRUCTIBLE);
    });
    let kit = "structures/kit.structure.json";
    std::fs::write(root.join(kit), regrav(HOUSE, json!([0.0, 0.0, -9.81]))).unwrap();
    edit_json(&root, KIT, |k| {
        k["components"][DESTRUCTIBLE] = cooked(kit);
    });
    let mut c = open(&root, true);
    let finding = tool_finding(&mut c, 12);
    assert_eq!(finding["code"], "destruction.not_side_view");
    assert_eq!(finding["path"], format!("{kit}#gravity"));
    let want = [problem(12, kit, &finding)];
    assert_eq!(mcp_problems(&mut c), want);
    assert_eq!(export_error(&mut c), Some(refusal(12, &finding)));
    assert_eq!(studio_problems(&studio(&root)), want);
    drop(c);
    edit_json(&root, MAIN, |m| {
        m["entities"]["12"]["components"][DESTRUCTIBLE] = cooked(WALL);
    });
    let mut c = open(&root, true);
    assert_eq!(mcp_problems(&mut c), Vec::<Value>::new());
    assert_eq!(studio_problems(&studio(&root)), Vec::<Value>::new());
}

/// Recooking with y up clears both hosts, export accepts it, and Play stands it.
#[test]
fn recooking_with_y_up_clears_both_hosts() {
    let (_p, root) = fixture(Some(&regrav(HOUSE, json!([0.0, 0.0, -9.81]))));
    let mut c = open(&root, true);
    let mut s = studio(&root);
    assert_eq!(mcp_problems(&mut c).len(), 1);
    assert_eq!(studio_problems(&s).len(), 1);
    std::fs::write(root.join(WALL), HOUSE).unwrap();
    s.refresh_validation();
    assert_eq!(mcp_problems(&mut c), Vec::<Value>::new());
    assert_eq!(studio_problems(&s), Vec::<Value>::new());
    assert_eq!(export_error(&mut c), None);
    assert_eq!(play_log(&root), Vec::<String>::new());
}

/// Entity `id`'s transform set to `xy`, pixels, in the main map.
fn place(root: &Path, id: &str, xy: Value) {
    edit_json(root, MAIN, |m| {
        m["entities"][id]["components"]["engine.transform"]["xy"] = xy;
    });
}

/// The finding for a piece the side view would place `got` pixels out, at `at` in `source`.
fn out_of_range(source: &str, at: &str, got: &str) -> Value {
    json!({
        "code": "destruction.out_of_range_2d",
        "path": format!("{source}#{at}"),
        "expected": "within 1,000,000 px of the world origin",
        "got": got,
        "hint": "Move the structure nearer the origin, or use fewer pixels per metre.",
    })
}

/// The structure problems among `problems`: everything else stays as it was (the map's own
/// bounds warning for an entity far out).
fn unusable(problems: Vec<Value>) -> Vec<Value> {
    for p in problems.iter().filter(|p| p["code"] != STRUCTURE_UNUSABLE) {
        let message = p["message"].as_str().unwrap();
        assert!(message.contains("outside map bounds"), "{p}");
        assert_eq!(p["severity"], "warning", "{p}");
    }
    problems
        .into_iter()
        .filter(|p| p["code"] == STRUCTURE_UNUSABLE)
        .collect()
}

/// The one problem validation reports for entity `id`, whose recipe the check found `finding`
/// in.
fn recipe_problem(id: u64, finding: &Value) -> Value {
    let f = finding;
    json!({
        "severity": "error",
        "message": format!(
            "Entity #{id}'s recipe cannot be used, so it does not stand in Play and export refuses this map: {} at {} (expected {}, got {}). {}",
            str(&f["code"]), str(&f["path"]), str(&f["expected"]), str(&f["got"]), str(&f["hint"])
        ),
        "entity": id.to_string(),
        "asset_ref": null,
        "code": STRUCTURE_UNUSABLE,
        "finding": f,
    })
}

/// Every path's word on destructible #4: the destruction tool's finding, both hosts' problem,
/// preflight's and the real export's refusal, and Play's log line, all from `finding`.
fn judged_alike(root: &Path, want: &Value, problem: &Value, what: &str) {
    judged_alike_on(root, 4, want, problem, what);
}

/// [`judged_alike`] for destructible `id`, the only one Play skips.
fn judged_alike_on(root: &Path, id: u64, want: &Value, problem: &Value, what: &str) {
    let mut c = open(root, true);
    assert_eq!(&tool_finding(&mut c, id), want, "{what}");
    assert_eq!(
        unusable(mcp_problems(&mut c)),
        std::slice::from_ref(problem),
        "{what}"
    );
    assert_eq!(export_error(&mut c), Some(refusal(id, want)), "{what}");
    let real = super::file_caps::export_for_real(&mut c);
    assert_eq!(
        real,
        Some(refusal(id, want)),
        "{what}: the real export refuses alike"
    );
    let s = studio(root);
    assert_eq!(
        unusable(studio_problems(&s)),
        std::slice::from_ref(problem),
        "{what}"
    );
    let f = want;
    let said = format!(
        "Destructible {id} does not stand in Play: {} at {} (expected {}, got {}). {}",
        str(&f["code"]),
        str(&f["path"]),
        str(&f["expected"]),
        str(&f["got"]),
        str(&f["hint"])
    );
    assert_eq!(play_log(root), [said], "{what}");
}

/// A destructible whose transform places a piece beyond the side view's 1,000,000 px does not
/// stand, so Play skips it. Both hosts report it alike, the destruction tool reports the same
/// finding, export refuses with it, and Play logs it: the dollhouse far along +x, -x and -y
/// (pixels run y down, so its top is the first out), and far along +x as a cover. The first
/// piece out, in piece ID order, is named.
#[test]
fn a_destructible_placed_beyond_the_side_views_range_is_reported_alike() {
    let cases = [
        (
            "+x",
            json!([1000000.0, 0.0]),
            "structural",
            "pieces[id=5].centre_of_mass[0]",
            "1000070.4",
        ),
        (
            "-x",
            json!([-1000000.0, 0.0]),
            "structural",
            "pieces[id=1].centre_of_mass[0]",
            "-1000070.4",
        ),
        (
            "-y",
            json!([0.0, -999990.0]),
            "structural",
            "pieces[id=2].centre_of_mass[1]",
            "-1000014",
        ),
        (
            "a cover",
            json!([1000000.0, 0.0]),
            "cover",
            "pieces[id=5].centre_of_mass[0]",
            "1000070.4",
        ),
    ];
    for (what, xy, preset, at, got) in cases {
        let (_p, root) = fixture(Some(HOUSE));
        place(&root, "4", xy);
        edit_json(&root, MAIN, |m| {
            m["entities"]["4"]["components"][DESTRUCTIBLE]["preset"] = json!(preset);
        });
        let finding = out_of_range(WALL, at, got);
        judged_alike(&root, &finding, &problem(4, WALL, &finding), what);
    }
}

/// A recipe stands where its transform places it as a file does: far out, it is reported alike,
/// as its recipe's problem. At the limit it stands, clean, and exports; one `f32` step past it
/// (0.0625 px), it is refused.
#[test]
fn a_recipe_is_judged_where_it_is_placed() {
    let recipe_at = |x: f64| {
        let (p, root) = fixture(Some(HOUSE));
        edit_json(&root, MAIN, |m| {
            let c = &mut m["entities"]["4"]["components"];
            c[DESTRUCTIBLE] = both("", Some(recipe([2, 1, 1])));
            c["engine.transform"]["xy"] = json!([x, 0.0]);
        });
        (p, root)
    };
    let source = "scene/entities/4/components/engine.destructible/recipe";
    for (x, got) in [(1000000.0, "1000032"), (999968.0625, "1000000.0625")] {
        let (_p, root) = recipe_at(x);
        let finding = out_of_range(source, "pieces[id=2].centre_of_mass[0]", got);
        judged_alike(
            &root,
            &finding,
            &recipe_problem(4, &finding),
            &format!("x = {x}"),
        );
    }
    // Its rightmost piece exactly at 1,000,000 px stands.
    let (_p, root) = recipe_at(999968.0);
    let mut c = open(&root, true);
    assert_eq!(unusable(mcp_problems(&mut c)), Vec::<Value>::new());
    assert_eq!(export_error(&mut c), None);
    assert_eq!(
        unusable(studio_problems(&studio(&root))),
        Vec::<Value>::new()
    );
    assert_eq!(play_log(&root), Vec::<String>::new());
}

/// Just inside the range, either way, the dollhouse is clean, exports and stands as before.
#[test]
fn a_destructible_within_the_range_stands_as_before() {
    for xy in [
        json!([999929.0, 0.0]),
        json!([-999929.0, 0.0]),
        json!([0.0, 999990.0]),
    ] {
        let (_p, root) = fixture(Some(HOUSE));
        place(&root, "4", xy.clone());
        let mut c = open(&root, true);
        assert_eq!(unusable(mcp_problems(&mut c)), Vec::<Value>::new(), "{xy}");
        assert_eq!(export_error(&mut c), None, "{xy}");
        assert_eq!(
            unusable(studio_problems(&studio(&root))),
            Vec::<Value>::new(),
            "{xy}"
        );
        assert_eq!(play_log(&root), Vec::<String>::new(), "{xy}");
    }
}

/// A prefab instance stands where its own transform override places it: far out, #12 is
/// reported alike and refused by export; brought back, it is clean.
#[test]
fn a_prefab_instance_is_judged_where_its_override_places_it() {
    let (_p, root) = fixture(Some(HOUSE));
    edit_json(&root, MAIN, |m| {
        m["entities"]["4"]["components"]
            .as_object_mut()
            .unwrap()
            .remove(DESTRUCTIBLE);
    });
    edit_json(&root, KIT, |k| {
        k["components"][DESTRUCTIBLE] = cooked(WALL);
    });
    place(&root, "12", json!([-1000000.0, 0.0]));
    let mut c = open(&root, true);
    let finding = tool_finding(&mut c, 12);
    assert_eq!(
        finding,
        out_of_range(WALL, "pieces[id=1].centre_of_mass[0]", "-1000070.4")
    );
    let want = [problem(12, WALL, &finding)];
    assert_eq!(unusable(mcp_problems(&mut c)), want);
    assert_eq!(export_error(&mut c), Some(refusal(12, &finding)));
    assert_eq!(unusable(studio_problems(&studio(&root))), want);
    drop(c);
    place(&root, "12", json!([-96.0, 32.0]));
    let mut c = open(&root, true);
    assert_eq!(unusable(mcp_problems(&mut c)), Vec::<Value>::new());
    assert_eq!(
        unusable(studio_problems(&studio(&root))),
        Vec::<Value>::new()
    );
}

/// Moving the destructible back in range, in Studio and over MCP, clears both hosts: a kept
/// check is redone when the placement changes. Export then accepts it and Play stands it.
#[test]
fn moving_a_destructible_back_in_range_clears_both_hosts() {
    let (_p, root) = fixture(Some(HOUSE));
    place(&root, "4", json!([1000000.0, 0.0]));
    settle(&root);
    let mut c = open(&root, true);
    let mut s = studio(&root);
    for _ in 0..2 {
        s.refresh_validation();
        assert_eq!(unusable(studio_problems(&s)).len(), 1);
        assert_eq!(unusable(mcp_problems(&mut c)).len(), 1);
    }
    let near = json!([-96.0, 64.0]);
    s.set_entity_property(
        SceneEntityId(4),
        "engine.transform",
        "xy",
        near.clone(),
        None,
    )
    .unwrap();
    assert_eq!(unusable(studio_problems(&s)), Vec::<Value>::new());
    c.call(
        "transaction_apply",
        json!({"expected_revision":"0","label":"Move it back","dry_run":false,"edits":[{
            "op":"component.set","entity":"4","component":"engine.transform",
            "field":"xy","value":near}]}),
        true,
    );
    assert_eq!(unusable(mcp_problems(&mut c)), Vec::<Value>::new());
    let preflight = c.rpc(
        "tools/call",
        json!({"name":"scene_export","arguments":{"expected_revision":"1","target":"web","dry_run":true}}),
    );
    assert_eq!(
        preflight["result"]["structuredContent"]["message"],
        Value::Null,
        "{preflight}"
    );
    // And moved out again, both see it again.
    s.undo().unwrap();
    assert_eq!(unusable(studio_problems(&s)).len(), 1);
    c.call("undo", json!({"expected_revision":"1"}), true);
    assert_eq!(unusable(mcp_problems(&mut c)).len(), 1);
}

/// The 2D solver's refusal of `body`, in its own words `got`: the body it names is no place in
/// the source, so the path is the body.
fn solver(body: &str, got: &str) -> Value {
    json!({
        "code": "destruction.solver_refused",
        "path": body,
        "expected": "a body the 2D solver accepts",
        "got": got,
        "hint": "Check the piece sizes and the world's pixels per metre.",
    })
}

/// The dollhouse with its first structural piece's half extent `a` set to `half` metres.
fn resized(a: usize, half: f64) -> String {
    let mut v: Value = serde_json::from_str(HOUSE).unwrap();
    v["pieces"][1]["shape"]["half_m"][a] = json!(half);
    v.to_string()
}

fn cells(size_m: [f64; 3], cells: [u32; 3]) -> Value {
    json!({"shape":"grid","size_m":size_m,"cells":cells})
}

/// A destructible whose piece the 2D solver would refuse does not stand, so Play skips it.
/// Both hosts report it alike, the destruction tool reports the same finding, export refuses
/// with it, and Play logs it, unchanged: a piece wider (300 m, 9,600 px) or thinner than the
/// solver takes, from a cooked file or a recipe, and a recipe of more pieces than a world holds.
#[test]
fn a_piece_the_2d_solver_refuses_is_reported_alike() {
    let wide = "invalid shape, offset or velocity for destruct-4-p1";
    let cases = [
        (
            "300 m wide",
            Some(resized(0, 300.0)),
            None,
            solver("destruct-4-p1", wide),
        ),
        (
            "0.1 mm high",
            Some(resized(1, 0.0001)),
            None,
            solver("destruct-4-p1", wide),
        ),
        (
            "a 600 m cell",
            None,
            Some(cells([600.0, 2.0, 0.2], [1, 1, 1])),
            solver("destruct-4-p1", wide),
        ),
        (
            "4,160 cells",
            None,
            Some(cells([64.0, 65.0, 0.2], [64, 65, 1])),
            solver(
                "destruct-4-p4097",
                "invalid or duplicate body destruct-4-p4097",
            ),
        ),
    ];
    for (what, file, recipe, want) in cases {
        let (_p, root) = fixture(file.as_deref());
        let problem = if let Some(r) = recipe {
            set_destructible(&root, "4", both("", Some(r)));
            recipe_problem(4, &want)
        } else {
            problem(4, WALL, &want)
        };
        judged_alike(&root, &want, &problem, what);
    }
}

/// At the solver's limits a destructible stands as before: a 256 m half extent (8,192 px),
/// a 1 mm one, and exactly 4,096 pieces.
#[test]
fn pieces_the_2d_solver_takes_stand_as_before() {
    let cases = [
        ("256 m wide", Some(resized(0, 256.0)), None),
        ("1 mm high", Some(resized(1, 0.001)), None),
        (
            "4,096 cells",
            None,
            Some(cells([64.0, 64.0, 0.2], [64, 64, 1])),
        ),
    ];
    for (what, file, recipe) in cases {
        let (_p, root) = fixture(file.as_deref());
        if let Some(r) = recipe {
            set_destructible(&root, "4", both("", Some(r)));
        }
        let mut c = open(&root, true);
        assert_eq!(
            unusable(mcp_problems(&mut c)),
            Vec::<Value>::new(),
            "{what}"
        );
        assert_eq!(export_error(&mut c), None, "{what}");
        drop(c);
        assert_eq!(
            unusable(studio_problems(&studio(&root))),
            Vec::<Value>::new(),
            "{what}"
        );
        assert_eq!(played(&root, 4), (true, Vec::new()), "{what}");
    }
}

/// Every host stands destructibles one after another in scene ID order into a fresh world of
/// at most 4,096 bodies. Two of 2,100 pieces each: #4 stands and #10, after it, does not.
/// Both hosts report #10 alone, the destruction tool reports it for #10, export refuses with
/// it, and Play logs it, naming the first body there is no room for.
#[test]
fn destructibles_share_one_world_in_scene_id_order() {
    let (_p, root) = fixture(None);
    let half = cells([60.0, 35.0, 0.2], [60, 35, 1]);
    set_destructible(&root, "4", both("", Some(half.clone())));
    set_destructible(&root, "10", both("", Some(half)));
    let want = solver(
        "destruct-10-p1997",
        "invalid or duplicate body destruct-10-p1997",
    );
    judged_alike_on(&root, 10, &want, &recipe_problem(10, &want), "two of 2,100");
    assert!(played(&root, 4).0, "#4 stands");
    let mut c = open(&root, true);
    let v = c.call(
        "destruction",
        json!({"operation":"validate","entity":"4"}),
        true,
    );
    assert_eq!(v["ok"], true, "{v}");
}

/// Exactly 4,096 bodies across destructibles stand, export and are clean, a cover's pieces
/// counting as any other's.
#[test]
fn exactly_a_worlds_bodies_across_destructibles_stand() {
    let (_p, root) = fixture(None);
    let mut cover = both("", Some(cells([60.0, 35.0, 0.2], [60, 35, 1])));
    cover["preset"] = json!("cover");
    set_destructible(&root, "4", cover);
    set_destructible(
        &root,
        "10",
        both("", Some(cells([49.9, 4.0, 0.2], [499, 4, 1]))),
    );
    let mut c = open(&root, true);
    assert_eq!(unusable(mcp_problems(&mut c)), Vec::<Value>::new());
    assert_eq!(export_error(&mut c), None);
    drop(c);
    assert_eq!(
        unusable(studio_problems(&studio(&root))),
        Vec::<Value>::new()
    );
    assert_eq!(played(&root, 4), (true, Vec::new()));
    assert_eq!(played(&root, 10), (true, Vec::new()));
}

/// A destructible that does not stand, for any reason, adds no bodies, as Play stands none
/// of it: #4 refused for its range, or for having more pieces than a world holds, and #10
/// after it stands and is clean. Only #4 is reported, and only #4 is in Play's log.
#[test]
fn an_earlier_destructible_that_does_not_stand_takes_no_room() {
    let half = cells([60.0, 35.0, 0.2], [60, 35, 1]);
    let far = |root: &Path| place(root, "4", json!([1000000.0, 0.0]));
    let over = |root: &Path| {
        set_destructible(
            root,
            "4",
            both("", Some(cells([64.0, 65.0, 0.2], [64, 65, 1]))),
        );
    };
    for (what, refuse, code) in [
        (
            "out of range",
            &far as &dyn Fn(&Path),
            "destruction.out_of_range_2d",
        ),
        ("4,160 cells", &over, "destruction.solver_refused"),
    ] {
        let (_p, root) = fixture(None);
        set_destructible(&root, "4", both("", Some(half.clone())));
        set_destructible(&root, "10", both("", Some(half.clone())));
        refuse(&root);
        let mut c = open(&root, true);
        let problems = unusable(mcp_problems(&mut c));
        assert_eq!(problems.len(), 1, "{what}: {problems:?}");
        assert_eq!(problems[0]["entity"], "4", "{what}");
        assert_eq!(problems[0]["finding"]["code"], code, "{what}");
        let v = c.call(
            "destruction",
            json!({"operation":"validate","entity":"10"}),
            true,
        );
        assert_eq!(v["ok"], true, "{what}: {v}");
        drop(c);
        assert_eq!(
            unusable(studio_problems(&studio(&root))),
            problems,
            "{what}"
        );
        let (stood, log) = played(&root, 10);
        assert!(stood, "{what}: #10 stands");
        assert_eq!(log.len(), 1, "{what}: {log:?}");
        assert!(
            log[0].starts_with("Destructible 4 does not stand"),
            "{what}"
        );
    }
}

/// Shrinking or removing the earlier destructible makes room: both hosts clear, preflight
/// accepts, and undo brings the refusal back.
#[test]
fn making_room_clears_both_hosts() {
    let (_p, root) = fixture(None);
    let half = cells([60.0, 35.0, 0.2], [60, 35, 1]);
    set_destructible(&root, "4", both("", Some(half.clone())));
    set_destructible(&root, "10", both("", Some(half)));
    // A recipe's kept check watches no file, so it is trusted at once.
    let mut c = open(&root, true);
    let mut s = studio(&root);
    for _ in 0..2 {
        s.refresh_validation();
        assert_eq!(unusable(studio_problems(&s)).len(), 1);
        assert_eq!(unusable(mcp_problems(&mut c)).len(), 1);
    }
    let smaller = cells([60.0, 33.0, 0.2], [60, 33, 1]);
    s.set_entity_property(
        SceneEntityId(4),
        DESTRUCTIBLE,
        "recipe",
        smaller.clone(),
        None,
    )
    .unwrap();
    assert_eq!(unusable(studio_problems(&s)), Vec::<Value>::new());
    c.call(
        "transaction_apply",
        json!({"expected_revision":"0","label":"Shrink it","dry_run":false,"edits":[{
            "op":"component.set","entity":"4","component":DESTRUCTIBLE,
            "field":"recipe","value":smaller}]}),
        true,
    );
    assert_eq!(unusable(mcp_problems(&mut c)), Vec::<Value>::new());
    let preflight = c.rpc(
        "tools/call",
        json!({"name":"scene_export","arguments":{"expected_revision":"1","target":"web","dry_run":true}}),
    );
    assert_eq!(
        preflight["result"]["structuredContent"]["message"],
        Value::Null,
        "{preflight}"
    );
    s.undo().unwrap();
    assert_eq!(unusable(studio_problems(&s)).len(), 1);
    c.call("undo", json!({"expected_revision":"1"}), true);
    assert_eq!(unusable(mcp_problems(&mut c)).len(), 1);
    drop(c);
    // And with #4 no longer destructible, #10 stands alone.
    edit_json(&root, MAIN, |m| {
        m["entities"]["4"]["components"]
            .as_object_mut()
            .unwrap()
            .remove(DESTRUCTIBLE);
    });
    let mut c = open(&root, true);
    assert_eq!(unusable(mcp_problems(&mut c)), Vec::<Value>::new());
    assert_eq!(export_error(&mut c), None);
    drop(c);
    assert_eq!(
        unusable(studio_problems(&studio(&root))),
        Vec::<Value>::new()
    );
    assert_eq!(played(&root, 10), (true, Vec::new()));
}

/// Destructible settings cooked from `recipe` alone, of `material`, with `preset`.
fn alone(preset: &str, material: &str, recipe: Value) -> Value {
    json!({"preset":preset,"material":material,"structure":"","recipe":recipe})
}

/// A column 1 m square of `n` 10 m cells, `10 n` metres high.
fn column(n: u32) -> Value {
    cells([1.0, f64::from(n) * 10.0, 1.0], [1, n, 1])
}

/// The check's refusal of entity `id`'s recipe at `at`, with `code`, `expected`, `got` and
/// `hint`.
fn recipe_finding(id: u64, code: &str, at: &str, expected: &str, got: &str, hint: &str) -> Value {
    json!({
        "code": code,
        "path": format!("scene/entities/{id}/components/engine.destructible/recipe#{at}"),
        "expected": expected,
        "got": got,
        "hint": hint,
    })
}

/// The 820 m column's first overloaded bond, the one at its foot.
fn overloaded(id: u64) -> Value {
    recipe_finding(
        id,
        "destruction.overloaded_at_rest",
        "bonds[id=1]",
        "utilisation at most 1 under the structure's own weight",
        "1.007 (Compression)",
        "Add a support under the load, widen the contact, or use a stronger material.",
    )
}

fn absurd(got: &str) -> Value {
    recipe_finding(
        4,
        "destruction.absurd_mass",
        "pieces[1].mass_kg",
        "0.001 to 1000000000 kg",
        got,
        "Check the piece's scale and material density.",
    )
}

/// Every path's word on destructible `id`'s recipe: the destruction tool's first finding,
/// both hosts' one problem, preflight's and the real export's refusal, all from `want`, and
/// Play, which skips it with that first and logs each error it has.
fn recipe_judged_alike(root: &Path, id: u64, want: &Value, what: &str) {
    let problem = recipe_problem(id, want);
    let mut c = open(root, true);
    assert_eq!(&tool_finding(&mut c, id), want, "{what}");
    assert_eq!(
        mcp_problems(&mut c),
        std::slice::from_ref(&problem),
        "{what}"
    );
    assert_eq!(export_error(&mut c), Some(refusal(id, want)), "{what}");
    let real = super::file_caps::export_for_real(&mut c);
    assert_eq!(real, Some(refusal(id, want)), "{what}: the real export");
    drop(c);
    assert_eq!(studio_problems(&studio(root)), [problem], "{what}");
    let (stood, log) = played(root, id);
    assert!(!stood, "{what}");
    let f = want;
    let first = format!(
        "Destructible {id} does not stand in Play: {} at {} (expected {}, got {}). {}",
        str(&f["code"]),
        str(&f["path"]),
        str(&f["expected"]),
        str(&f["got"]),
        str(&f["hint"])
    );
    assert_eq!(log.first(), Some(&first), "{what}");
    let skip = format!(
        "Destructible {id} does not stand in Play: {}",
        str(&f["code"])
    );
    assert!(log.iter().all(|l| l.starts_with(&skip)), "{what}: {log:?}");
}

/// A recipe that cooks but whose structure its check refuses does not stand, so Play skips it
/// and export refuses it. Both hosts now report it alike, with the check's first finding, as
/// they report a file's: overloaded at rest (an 820 m brick column) and pieces too light or
/// too heavy (a 1 cm wood cube, a 1 km metal cube).
#[test]
fn a_recipe_that_cooks_but_does_not_stand_is_reported_alike() {
    let cases = [
        (
            "an 820 m column",
            alone("structural", "brick", column(82)),
            overloaded(4),
        ),
        (
            "a 1 cm wood cube",
            alone("structural", "wood", cells([0.01, 0.01, 0.01], [1, 1, 1])),
            absurd("0.0005000000000000001"),
        ),
        (
            "a 1 km metal cube",
            alone(
                "structural",
                "metal",
                cells([1000.0, 1000.0, 1000.0], [1, 1, 1]),
            ),
            absurd("7850000000000"),
        ),
    ];
    for (what, settings, want) in cases {
        let (_p, root) = fixture(None);
        set_destructible(&root, "4", settings);
        recipe_judged_alike(&root, 4, &want, what);
    }
}

/// Recipes that stand are clean, export and stand as before: a 500 m column, the 820 m column
/// as a cover (a cover has no load check), and a 1 cm concrete cube.
#[test]
fn recipes_that_stand_stay_clean() {
    let cases = [
        ("a 500 m column", alone("structural", "brick", column(50))),
        ("an 820 m cover", alone("cover", "brick", column(82))),
        (
            "a 1 cm concrete cube",
            alone(
                "structural",
                "concrete",
                cells([0.01, 0.01, 0.01], [1, 1, 1]),
            ),
        ),
    ];
    for (what, settings) in cases {
        let (_p, root) = fixture(None);
        set_destructible(&root, "4", settings);
        let mut c = open(&root, true);
        assert_eq!(mcp_problems(&mut c), Vec::<Value>::new(), "{what}");
        assert_eq!(export_error(&mut c), None, "{what}");
        drop(c);
        assert_eq!(
            studio_problems(&studio(&root)),
            Vec::<Value>::new(),
            "{what}"
        );
        assert_eq!(played(&root, 4), (true, Vec::new()), "{what}");
    }
}

/// A recipe that does not cook keeps its own problem, the recipe field's, alone: it is not
/// reported twice. Export refuses it as before.
#[test]
fn a_recipe_that_does_not_cook_keeps_its_own_problem() {
    let (_p, root) = fixture(None);
    set_destructible(
        &root,
        "4",
        alone("structural", "brick", cells([1.0, 1.0, 1.0], [0, 1, 1])),
    );
    let field = "Invalid value for `engine.destructible.recipe`: recipe.cells: expected at least 1 cell on each axis, got [0, 1, 1]";
    let mut c = open(&root, true);
    let problems = mcp_problems(&mut c);
    assert_eq!(problems.len(), 1, "{problems:?}");
    assert_eq!(problems[0]["message"], field);
    let want = recipe_finding(
        4,
        "destruction.recipe_invalid",
        "recipe.cells",
        "at least 1 cell on each axis",
        "[0, 1, 1]",
        "Change the recipe: sizes in metres, pieces at least 1 cm, within the piece and bond limits.",
    );
    assert_eq!(export_error(&mut c), Some(refusal(4, &want)));
    drop(c);
    assert_eq!(studio_problems(&studio(&root)), problems);
}

/// A prefab's recipe is judged on its instance: the prefab's own overloaded recipe, and an
/// instance overriding a standing prefab recipe with it.
#[test]
fn a_prefab_recipe_is_judged_on_its_instance() {
    let cases = [
        (alone("structural", "brick", column(82)), None),
        (
            alone("structural", "brick", column(50)),
            Some(json!({"recipe": column(82)})),
        ),
    ];
    for (kit, instance) in cases {
        let (_p, root) = fixture(None);
        edit_json(&root, MAIN, |m| {
            let e = &mut m["entities"];
            e["4"]["components"]
                .as_object_mut()
                .unwrap()
                .remove(DESTRUCTIBLE);
            if let Some(over) = &instance {
                e["12"]["components"][DESTRUCTIBLE] = over.clone();
            }
        });
        edit_json(&root, KIT, |k| k["components"][DESTRUCTIBLE] = kit.clone());
        let what = format!("{instance:?}");
        recipe_judged_alike(&root, 12, &overloaded(12), &what);
    }
}

/// Lowering the column clears both hosts and export accepts it; undo brings it back.
#[test]
fn correcting_the_recipe_clears_both_hosts() {
    let (_p, root) = fixture(None);
    set_destructible(&root, "4", alone("structural", "brick", column(82)));
    let mut c = open(&root, true);
    let mut s = studio(&root);
    assert_eq!(studio_problems(&s).len(), 1);
    assert_eq!(mcp_problems(&mut c).len(), 1);
    let lower = column(50);
    s.set_entity_property(
        SceneEntityId(4),
        DESTRUCTIBLE,
        "recipe",
        lower.clone(),
        None,
    )
    .unwrap();
    assert_eq!(studio_problems(&s), Vec::<Value>::new());
    c.call(
        "transaction_apply",
        json!({"expected_revision":"0","label":"Lower it","dry_run":false,"edits":[{
            "op":"component.set","entity":"4","component":DESTRUCTIBLE,
            "field":"recipe","value":lower}]}),
        true,
    );
    assert_eq!(mcp_problems(&mut c), Vec::<Value>::new());
    let preflight = c.rpc(
        "tools/call",
        json!({"name":"scene_export","arguments":{"expected_revision":"1","target":"web","dry_run":true}}),
    );
    assert_eq!(
        preflight["result"]["structuredContent"]["message"],
        Value::Null,
        "{preflight}"
    );
    s.undo().unwrap();
    assert_eq!(studio_problems(&s), [recipe_problem(4, &overloaded(4))]);
    c.call("undo", json!({"expected_revision":"1"}), true);
    assert_eq!(mcp_problems(&mut c), [recipe_problem(4, &overloaded(4))]);
}

/// What each surface says of destructible `id`: the `destruction` tool's validate (ok, errors,
/// warnings, each finding's code and severity), report (ok) and preview (findings, and whether
/// the hit did anything), then validation's problems (code, severity) and whether export
/// refuses.
fn surfaces(c: &mut super::Client, id: &str) -> Value {
    let hit = json!({"piece":1,"kind":"melee","amount":10.0,"position":[0.0,0.0,0.0],"direction":[1.0,0.0,0.0]});
    let judged = |fs: &Value| -> Vec<String> {
        fs.as_array()
            .unwrap()
            .iter()
            .map(|f| format!("{} {}", str(&f["code"]), str(&f["severity"])))
            .collect()
    };
    let v = c.call(
        "destruction",
        json!({"operation":"validate","entity":id}),
        true,
    );
    let r = c.call(
        "destruction",
        json!({"operation":"report","entity":id}),
        true,
    );
    let p = c.call(
        "destruction",
        json!({"operation":"preview","entity":id,"hits":[hit]}),
        true,
    );
    let problems: Vec<String> = mcp_problems(c)
        .iter()
        .map(|p| {
            format!(
                "{} {}",
                p["code"].as_str().unwrap_or("own"),
                str(&p["severity"])
            )
        })
        .collect();
    json!({
        "validate": [v["ok"], v["errors"], v["warnings"], judged(&v["findings"])],
        "report": r["ok"],
        "preview": [judged(&p["findings"]), !p["events"].as_array().unwrap().is_empty()],
        "problems": problems,
        "export refuses": export_error(c).is_some(),
    })
}

/// The `destruction` tool judges an uncooked destructible as Play, `debug_session`, validation
/// and export do: an error, so not `ok` (it was a warning and `ok`, hub #2740). Its neighbours
/// keep what they had: a recipe alone and a structure alone are clean everywhere; both sources,
/// and settings that do not read, are one error each. Without a transform, the tool, validation
/// and export report that (item 80; the tool since hub #2743).
#[test]
fn the_destruction_tool_judges_an_uncooked_destructible_as_validation_and_export_do() {
    let clean = json!({"validate": [true, 0, 0, []], "report": true, "preview": [[], true],
        "problems": [], "export refuses": false});
    let refused = |code: &str, problem: &str| {
        json!({"validate": [false, 1, 0, [format!("{code} error")]], "report": false,
            "preview": [[format!("{code} error")], false],
            "problems": [format!("{problem} error")], "export refuses": true})
    };
    let cases = [
        (
            "uncooked",
            Some(cooked("")),
            refused("destruction.not_cooked", STRUCTURE_UNUSABLE),
        ),
        (
            "recipe alone",
            Some(both("", Some(recipe([2, 1, 1])))),
            clean.clone(),
        ),
        ("structure alone", Some(cooked(WALL)), clean),
        (
            "both sources",
            Some(both(WALL, Some(recipe([2, 1, 1])))),
            refused("destruction.source_conflict", STRUCTURE_UNUSABLE),
        ),
        (
            "settings that do not read",
            Some(json!({"structure": "", "wat": 1})),
            refused("destruction.component_invalid", "own"),
        ),
        (
            "uncooked, no transform",
            None,
            refused(NO_TRANSFORM, NO_TRANSFORM),
        ),
    ];
    for (what, value, want) in cases {
        let (_p, root) = match value {
            Some(value) => {
                let (p, r) = fixture(Some(HOUSE));
                set_destructible(&r, "4", value);
                (p, r)
            }
            None => lone(Some(HOUSE), json!({DESTRUCTIBLE: cooked("")})),
        };
        let id = if what.contains("no transform") {
            "20"
        } else {
            "4"
        };
        let mut c = open(&root, true);
        assert_eq!(surfaces(&mut c, id), want, "{what}");
    }
}

const NO_TRANSFORM: &str = engine_scene::preview::DESTRUCTIBLE_NO_TRANSFORM;

/// What MCP's `debug_session` stands of the map at `root`: how many structures stand and the
/// codes of the destructibles it skipped, or the code it refused to start with.
fn debugged(root: &Path) -> Value {
    let data = tempfile::tempdir().unwrap();
    let mut cmd = super::command(root, MAIN, true);
    cmd.arg("--execute")
        .env("PATINA_DEBUG_DATA_ROOT", data.path());
    let mut c = super::Client::launch(cmd);
    let start = c.rpc(
        "tools/call",
        json!({"name":"debug_session","arguments":{"op":"start","hz":60}}),
    );
    if start["result"]["isError"] == true {
        return json!({"refused": start["result"]["structuredContent"]["code"]});
    }
    let d = &c.call("debug_session", json!({"op":"inspect"}), true)["destruction"];
    let skipped: Vec<&str> = d["skipped"]
        .as_array()
        .unwrap()
        .iter()
        .map(|s| str(&s["code"]))
        .collect();
    json!({"stood": d["structures"].as_array().unwrap().len(), "skipped": skipped})
}

/// The `destruction` tool and Studio's inspector judge a destructible with nowhere to stand as
/// validation and export do (item 80): `scene.destructible_no_transform`, an error, leading,
/// whatever its structure, which is not judged, so not `ok` and nothing to preview (settings
/// that do not read are reported after it, as validation reports them beside it). They said `ok` for a
/// good recipe or file, and reported only the structure otherwise (hub #2743). Play and
/// `debug_session` stand none of them and list each once (hub #2746). Placed, each keeps its
/// established result, and a recipe placed out of the side view's range is still that refusal.
#[test]
fn the_destruction_tool_judges_a_destructible_with_nowhere_to_stand_as_validation_and_export_do() {
    let unplaced = json!({"validate": [false, 1, 0, [format!("{NO_TRANSFORM} error")]],
        "report": false, "preview": [[format!("{NO_TRANSFORM} error")], false],
        "problems": [format!("{NO_TRANSFORM} error")], "export refuses": true});
    let refused = |code: &str, problem: &str| {
        json!({"validate": [false, 1, 0, [format!("{code} error")]], "report": false,
            "preview": [[format!("{code} error")], false],
            "problems": [format!("{problem} error")], "export refuses": true})
    };
    let clean = json!({"validate": [true, 0, 0, []], "report": true, "preview": [[], true],
        "problems": [], "export refuses": false});
    let none = json!({"stood": 0, "skipped": [NO_TRANSFORM]});
    let skipped = |code: &str| json!({"stood": 0, "skipped": [code]});
    let unreadable = json!({"structure": "", "wat": 1});
    // Settings that do not read: validation reports the registry's problem beside the missing
    // transform, and the tool its own finding for them after it; export refuses the transform.
    let invalid = "destruction.component_invalid error";
    let own_and_unplaced = json!({
        "validate": [false, 2, 0, [format!("{NO_TRANSFORM} error"), invalid]], "report": false,
        "preview": [[format!("{NO_TRANSFORM} error"), invalid], false],
        "problems": ["own error", format!("{NO_TRANSFORM} error")], "export refuses": true});
    let r = || Some(recipe([2, 1, 1]));
    let at = |x: f64| Some(json!([x, 0.0]));
    let cases = [
        (
            "recipe, unplaced",
            both("", r()),
            None,
            unplaced.clone(),
            none.clone(),
        ),
        (
            "file, unplaced",
            cooked(WALL),
            None,
            unplaced.clone(),
            none.clone(),
        ),
        (
            "uncooked, unplaced",
            cooked(""),
            None,
            unplaced.clone(),
            none.clone(),
        ),
        (
            "both, unplaced",
            both(WALL, r()),
            None,
            unplaced.clone(),
            none.clone(),
        ),
        (
            "unreadable, unplaced",
            unreadable.clone(),
            None,
            own_and_unplaced,
            json!({"refused": "debug_session_error"}),
        ),
        (
            "recipe, placed",
            both("", r()),
            at(0.0),
            clean.clone(),
            json!({"stood": 1, "skipped": []}),
        ),
        (
            "file, placed",
            cooked(WALL),
            at(0.0),
            clean,
            json!({"stood": 1, "skipped": []}),
        ),
        (
            "uncooked, placed",
            cooked(""),
            at(0.0),
            refused("destruction.not_cooked", STRUCTURE_UNUSABLE),
            skipped("destruction.not_cooked"),
        ),
        (
            "both, placed",
            both(WALL, r()),
            at(0.0),
            refused("destruction.source_conflict", STRUCTURE_UNUSABLE),
            skipped("destruction.source_conflict"),
        ),
        (
            "unreadable, placed",
            unreadable,
            at(0.0),
            refused("destruction.component_invalid", "own"),
            json!({"refused": "debug_session_error"}),
        ),
        (
            "recipe, out of range",
            both("", r()),
            at(1000000.0),
            json!({"validate": [false, 1, 0, ["destruction.out_of_range_2d error"]],
                "report": false, "preview": [["destruction.out_of_range_2d error"], true],
                "problems": ["own warning", format!("{STRUCTURE_UNUSABLE} error")],
                "export refuses": true}),
            skipped("destruction.out_of_range_2d"),
        ),
    ];
    for (what, value, xy, want, debug) in cases {
        let mut components = json!({DESTRUCTIBLE: value});
        if let Some(xy) = xy {
            components["engine.transform"] = json!({"xy": xy});
        }
        let placed = !components["engine.transform"].is_null();
        let (_p, root) = lone(Some(HOUSE), components);
        let mut c = open(&root, true);
        assert_eq!(surfaces(&mut c, "20"), want, "{what}");
        assert_eq!(
            mcp_problems(&mut c),
            studio_problems(&studio(&root)),
            "{what}"
        );
        if !placed && !what.starts_with("unreadable") {
            // The tool's one finding, word for word, beside export's refusal.
            let tool = c.call(
                "destruction",
                json!({"operation":"validate","entity":"20"}),
                true,
            );
            assert_eq!(
                tool["findings"],
                json!([{"severity":"error","code":NO_TRANSFORM,"entity":"20",
                    "path":"scene/entities/20/components/engine.transform",
                    "expected":"an engine.transform","got":"none","hint":"Give it a position."}]),
                "{what}"
            );
            assert_eq!(export_error(&mut c), Some(no_place(20)), "{what}");
            let report = c.call(
                "destruction",
                json!({"operation":"report","entity":"20"}),
                true,
            );
            assert!(report["structures"][0].get("analysis").is_none(), "{what}");
        }
        drop(c);
        assert_eq!(debugged(&root), debug, "{what}");
        if placed || what.starts_with("unreadable") {
            continue;
        }
        assert_eq!(
            played(&root, 20),
            (false, vec![play_no_place(20)]),
            "{what}"
        );
    }
}

/// Giving an unplaced destructible a transform clears the tool's refusal, showing its structure
/// (a good recipe: `ok`); Undo takes the place away and the refusal comes back, and Redo
/// clears it again.
#[test]
fn giving_it_a_transform_clears_the_tool_and_undo_restores_it() {
    let (_p, root) = lone(
        Some(HOUSE),
        json!({DESTRUCTIBLE: both("", Some(recipe([2, 1, 1])))}),
    );
    let mut c = open(&root, true);
    let tool = |c: &mut super::Client| {
        let v = c.call(
            "destruction",
            json!({"operation":"validate","entity":"20"}),
            true,
        );
        let codes: Vec<String> = v["findings"]
            .as_array()
            .unwrap()
            .iter()
            .map(|f| str(&f["code"]).to_owned())
            .collect();
        (v["ok"].clone(), codes)
    };
    let refused = (json!(false), vec![NO_TRANSFORM.to_owned()]);
    assert_eq!(tool(&mut c), refused);
    c.call(
        "transaction_apply",
        json!({"expected_revision":"0","label":"Place it","dry_run":false,"edits":[{
            "op":"component.set","entity":"20","component":"engine.transform",
            "field":"xy","value":[0.0, 0.0]}]}),
        true,
    );
    assert_eq!(tool(&mut c), (json!(true), Vec::<String>::new()));
    c.call("undo", json!({"expected_revision":"1"}), true);
    assert_eq!(tool(&mut c), refused);
    c.call("redo", json!({"expected_revision":"2"}), true);
    assert_eq!(tool(&mut c), (json!(true), Vec::<String>::new()));
}

/// What Studio's Play logs for destructible `id` with nowhere to stand, word for word.
fn play_no_place(id: u64) -> String {
    format!(
        "Destructible {id} does not stand in Play: {NO_TRANSFORM} at scene/entities/{id}/components/engine.transform (expected an engine.transform, got none). Give it a position."
    )
}

/// MCP's `debug_session` (with `--execute`) on the map at `root`, started, as each destructible
/// it skipped (entity, code, path, message, hint) and how many structures stand.
fn skipped_in_debug(c: &mut super::Client) -> (Vec<Value>, usize) {
    c.call("debug_session", json!({"op":"start","hz":60}), true);
    let d = c.call("debug_session", json!({"op":"inspect"}), true)["destruction"].clone();
    c.call("debug_session", json!({"op":"stop"}), true);
    (
        d["skipped"].as_array().unwrap().clone(),
        d["structures"].as_array().unwrap().len(),
    )
}

fn execute(root: &Path) -> (super::Client, tempfile::TempDir) {
    let data = tempfile::tempdir().unwrap();
    let mut cmd = super::command(root, MAIN, true);
    cmd.arg("--execute")
        .env("PATINA_DEBUG_DATA_ROOT", data.path());
    (super::Client::launch(cmd), data)
}

/// Studio's Play and MCP's `debug_session` list a destructible with nowhere to stand once, as
/// `scene.destructible_no_transform`, the code validation refuses it with, with the finding the
/// tool and the inspector give, and do not stand it or judge its structure: it vanished from both silently
/// (hub #2746). Beside a placed one, the placed one stands and only the unplaced one is listed.
/// Placed, each keeps its established result.
#[test]
fn play_and_debug_session_list_a_destructible_with_nowhere_to_stand_once() {
    let r = || Some(recipe([2, 1, 1]));
    let tool_finding_20 = |root: &Path| {
        let mut c = open(root, true);
        let v = c.call(
            "destruction",
            json!({"operation":"validate","entity":"20"}),
            true,
        );
        let f = &v["findings"][0];
        json!({"entity": "20", "code": f["code"], "path": f["path"],
            "message": format!("expected {}, got {}", str(&f["expected"]), str(&f["got"])),
            "hint": f["hint"]})
    };
    // Unplaced, whatever its structure: listed once, standing nothing.
    for value in [both("", r()), cooked(WALL), cooked(""), both(WALL, r())] {
        let (_p, root) = lone(Some(HOUSE), json!({DESTRUCTIBLE: value.clone()}));
        let want = tool_finding_20(&root);
        assert_eq!(want["code"], NO_TRANSFORM, "{value}");
        let (mut c, _d) = execute(&root);
        assert_eq!(skipped_in_debug(&mut c), (vec![want], 0), "{value}");
        drop(c);
        assert_eq!(
            played(&root, 20),
            (false, vec![play_no_place(20)]),
            "{value}"
        );
    }
    // Beside the item 77 wall (#4, placed, from a file that stands): #4 stands, #20 is listed.
    let (_p, root) = fixture(Some(HOUSE));
    edit_json(&root, MAIN, |m| {
        m["entities"]["20"] = json!({"id": 20, "components": {DESTRUCTIBLE: both("", r())}});
        m["next_entity_id"] = json!(21);
    });
    let want = tool_finding_20(&root);
    let (mut c, _d) = execute(&root);
    assert_eq!(skipped_in_debug(&mut c), (vec![want], 1));
    drop(c);
    assert_eq!(played(&root, 4), (true, vec![play_no_place(20)]));
    // Settings that do not read keep their refusal: neither starts.
    let (_p, root) = lone(
        Some(HOUSE),
        json!({DESTRUCTIBLE: {"structure": "", "wat": 1}}),
    );
    assert_eq!(debugged(&root), json!({"refused": "debug_session_error"}));
    assert!(studio(&root).start_play().is_err());
    // Placed neighbours keep theirs: a recipe stands, unlisted; uncooked and out of range are
    // listed with their own codes, once.
    for (x, value, stood, code) in [
        (0.0, both("", r()), 1, None),
        (0.0, cooked(""), 0, Some("destruction.not_cooked")),
        (
            1000000.0,
            both("", r()),
            0,
            Some("destruction.out_of_range_2d"),
        ),
    ] {
        let (_p, root) = lone(
            Some(HOUSE),
            json!({DESTRUCTIBLE: value, "engine.transform": {"xy": [x, 0.0]}}),
        );
        let want = json!({"stood": stood, "skipped": code.map_or_else(Vec::new, |c| vec![c])});
        assert_eq!(debugged(&root), want, "{code:?}");
        let (played_it, log) = played(&root, 20);
        assert_eq!(
            (played_it, log.len()),
            (stood == 1, usize::from(code.is_some()))
        );
        assert!(log.iter().all(|l| !l.contains(NO_TRANSFORM)), "{log:?}");
    }
}

/// Giving an unplaced destructible a transform stands it in `debug_session` and Studio's Play,
/// unlisted; Undo takes the place away and it is listed again.
#[test]
fn giving_it_a_transform_stands_it_in_play_and_debug_session_and_undo_lists_it_again() {
    let (_p, root) = lone(
        Some(HOUSE),
        json!({DESTRUCTIBLE: both("", Some(recipe([2, 1, 1])))}),
    );
    let (mut c, _d) = execute(&root);
    let codes = |(skipped, stood): (Vec<Value>, usize)| {
        let codes: Vec<String> = skipped.iter().map(|k| str(&k["code"]).to_owned()).collect();
        (codes, stood)
    };
    assert_eq!(
        codes(skipped_in_debug(&mut c)),
        (vec![NO_TRANSFORM.to_owned()], 0)
    );
    c.call(
        "transaction_apply",
        json!({"expected_revision":"0","label":"Place it","dry_run":false,"edits":[{
            "op":"component.set","entity":"20","component":"engine.transform",
            "field":"xy","value":[0.0, 0.0]}]}),
        true,
    );
    assert_eq!(codes(skipped_in_debug(&mut c)), (Vec::new(), 1));
    c.call("undo", json!({"expected_revision":"1"}), true);
    assert_eq!(
        codes(skipped_in_debug(&mut c)),
        (vec![NO_TRANSFORM.to_owned()], 0)
    );
    drop(c);
    // Studio: the same edits on its own copy.
    let mut s = studio(&root);
    let play = |s: &mut StudioState| {
        s.start_play().unwrap();
        let stood = s
            .pie
            .as_ref()
            .and_then(|p| {
                p.session
                    .app
                    .resources
                    .get::<engine_destruction_2d::runtime::Destruction2d>()
            })
            .is_some_and(|d| d.view(engine_destruction::StructureId(20)).is_some());
        let listed = s
            .console
            .iter()
            .filter(|e| e.text == play_no_place(20))
            .count();
        s.stop_play();
        (stood, listed)
    };
    assert_eq!(play(&mut s), (false, 1));
    s.set_entity_property(
        SceneEntityId(20),
        "engine.transform",
        "xy",
        json!([0.0, 0.0]),
        None,
    )
    .unwrap();
    assert_eq!(
        play(&mut s),
        (true, 1),
        "the earlier line stays in the console"
    );
    s.undo().unwrap();
    assert_eq!(play(&mut s), (false, 2));
}

/// Validation, in Studio's Problems list and MCP's `scene_validate`, carries the finding the
/// tool, the inspector, Play and `debug_session` give for a destructible with nowhere to stand,
/// field for field, on its `scene.destructible_no_transform` problem: it carried none (hub
/// #2749). Code, severity, entity, message and order are as before, once per destructible;
/// beside a placed one only the unplaced one has it; settings that do not read keep the
/// registry's problem first; placed, a refused destructible keeps its own finding.
#[test]
fn validation_carries_the_shared_finding_for_a_destructible_with_nowhere_to_stand() {
    let r = || Some(recipe([2, 1, 1]));
    // The tool's finding for #20, without the fields a problem carries elsewhere.
    let tool = |c: &mut super::Client| {
        let v = c.call(
            "destruction",
            json!({"operation":"validate","entity":"20"}),
            true,
        );
        let mut f = v["findings"][0].clone();
        let f = f.as_object_mut().unwrap();
        f.remove("severity");
        f.remove("entity");
        json!(f)
    };
    for value in [both("", r()), cooked(WALL), cooked(""), both(WALL, r())] {
        let (_p, root) = lone(Some(HOUSE), json!({DESTRUCTIBLE: value.clone()}));
        let mut c = open(&root, true);
        let problems = mcp_problems(&mut c);
        assert_eq!(problems, [unplaced(20)], "{value}");
        assert_eq!(problems[0]["finding"], tool(&mut c), "{value}");
        assert_eq!(studio_problems(&studio(&root)), problems, "{value}");
    }
    // Beside item 77's placed wall (#4), only #20 is reported.
    let (_p, root) = fixture(Some(HOUSE));
    edit_json(&root, MAIN, |m| {
        m["entities"]["20"] = json!({"id": 20, "components": {DESTRUCTIBLE: both("", r())}});
        m["next_entity_id"] = json!(21);
    });
    let mut c = open(&root, true);
    assert_eq!(mcp_problems(&mut c), [unplaced(20)]);
    assert_eq!(studio_problems(&studio(&root)), [unplaced(20)]);
    drop(c);
    // Settings that do not read: the registry's problem first, then this one, as before.
    let (_p, root) = lone(
        Some(HOUSE),
        json!({DESTRUCTIBLE: {"structure": "", "wat": 1}}),
    );
    let mut c = open(&root, true);
    let own = json!({"severity":"error","entity":"20","asset_ref":null,
        "message":"Unknown property `wat` on component `engine.destructible`"});
    assert_eq!(mcp_problems(&mut c), [own.clone(), unplaced(20)]);
    assert_eq!(studio_problems(&studio(&root)), [own, unplaced(20)]);
    drop(c);
    // Placed and uncooked: its own problem with its own finding, and no missing transform.
    let (_p, root) = lone(
        Some(HOUSE),
        json!({DESTRUCTIBLE: cooked(""), "engine.transform": {"xy": [0.0, 0.0]}}),
    );
    let mut c = open(&root, true);
    let want = [uncooked(20, &tool_finding(&mut c, 20))];
    assert_eq!(mcp_problems(&mut c), want);
    assert_eq!(studio_problems(&studio(&root)), want);
}
