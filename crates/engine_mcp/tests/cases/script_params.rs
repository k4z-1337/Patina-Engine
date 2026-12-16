//! A behavior's parameter overrides (`patina.behavior.params`) are a registered field: MCP and
//! Studio author, read and undo them through the shared commands, Play honours them, and
//! validation reports each one Play and export refuse, alike in both hosts, judged by the rule
//! export applies (`engine_script::runtime::check_override`).
use super::Client;
use super::meadowbrook::open;
use super::rename_prefab_references::{GUIDE, KIT, MAIN, with_prefabs};
use super::uncompilable_script::{export_error, mcp_problems, studio, studio_problems};
use engine_editor::StudioState;
use engine_scene::SceneEntityId;
use engine_scene::preview::{
    SCRIPT_MISSING, SCRIPT_PARAM_INVALID, SCRIPT_PARAM_UNKNOWN, SCRIPT_UNCOMPILABLE,
};
use serde_json::{Value, json};
use std::path::Path;

/// The guide, with two parameters it says.
const PARAMS: &str = "object Guide\n  param greeting: Text = \"Welcome!\"\n  param visits: Int = 0\n\n  on interact(player)\n    say greeting to player\n  end\nend\n";

const RENAMED: &str = r#"object Guide
  @id("greeting")
  param welcome: Text = "Welcome!"
  @id("visits")
  param greeting: Int = 0

  on interact(player)
    say welcome to player
  end
end
"#;

fn edit_json(root: &Path, rel: &str, edit: impl FnOnce(&mut Value)) {
    let mut v: Value =
        serde_json::from_str(&std::fs::read_to_string(root.join(rel)).unwrap()).unwrap();
    edit(&mut v);
    std::fs::write(root.join(rel), serde_json::to_string_pretty(&v).unwrap()).unwrap();
}

/// The item 68 fixture with the guide taking parameters, and Rowan's (#2) set to `params`.
fn with_params(params: Value) -> (tempfile::TempDir, std::path::PathBuf) {
    let (project, root) = with_prefabs();
    std::fs::write(root.join(GUIDE), PARAMS).unwrap();
    edit_json(&root, MAIN, |m| {
        m["entities"]["2"]["components"]["patina.behavior"]["params"] = params;
    });
    (project, root)
}

fn set_params(c: &mut Client, revision: &str, entity: &str, params: Value) {
    c.call(
        "transaction_apply",
        json!({"expected_revision": revision, "label": "Set parameters", "dry_run": false,
            "edits": [{"op": "component.set", "entity": entity, "component": "patina.behavior",
                "field": "params", "value": params}]}),
        true,
    );
}

/// What Rowan says when the player talks to him in Studio's Play.
fn rowan_says(s: &mut StudioState) -> String {
    s.start_play().unwrap();
    let said = s.interact_with_entity_in_play(SceneEntityId(2)).unwrap().1;
    s.stop_play();
    said
}

/// Rowan and the prefab instance share this script. The reused name merits one
/// warning, and the old stable ID still wins over the renamed field's alias.
#[test]
fn a_reused_parameter_name_warns_once_without_blocking_play_or_export() {
    let params = json!({"greeting":"Hi!", "welcome":"Alias", "visits":3});
    let (_p, root) = with_params(params.clone());
    std::fs::write(root.join(GUIDE), RENAMED).unwrap();
    let mut c = open(&root, true);
    let report = c.call("scene_validate", json!({}), true);
    assert_eq!(report["errors"], 0, "{report}");
    assert_eq!(report["warnings"], 1, "{report}");
    let problems = report["problems"].as_array().unwrap();
    assert_eq!(problems.len(), 1, "{problems:?}");
    let p = &problems[0];
    assert_eq!(p["code"], "scene.script_param_shadowed");
    assert_eq!(p["severity"], "warning");
    assert_eq!(p["asset_ref"], GUIDE);
    assert!(p.get("fix").is_none());
    let message = p["message"].as_str().unwrap();
    for name in ["`greeting`", "`visits`", "`welcome`"] {
        assert!(message.contains(name), "{message}");
    }
    let help = c.call(
        "docs_search",
        json!({"query":"scene.script_param_shadowed"}),
        true,
    );
    assert!(
        help["matches"]
            .as_array()
            .unwrap()
            .iter()
            .any(|m| m["tool"] == "scene_validate"
                && m["details"].as_str().unwrap().contains("stable ID"))
    );
    let mut s = studio(&root);
    assert_eq!(&studio_problems(&s), problems);
    assert_eq!(rowan_says(&mut s), "Hi!");
    drop(s);
    let plan = c.call(
        "scene_export",
        json!({"expected_revision":"0", "target":"web", "dry_run":true}),
        true,
    );
    assert!(plan.get("scripts").is_some(), "{plan}");
    let output = c.call(
        "scene_export",
        json!({"expected_revision":"0", "target":"web", "dry_run":false}),
        true,
    );
    let dir = root.join(output["directory"].as_str().unwrap());
    let game: Value =
        serde_json::from_slice(&std::fs::read(dir.join("assets/scene.json")).unwrap()).unwrap();
    assert_eq!(game["scripts"][GUIDE], RENAMED);
    assert_eq!(
        game["scene"]["entities"]["2"]["components"]["patina.behavior"]["params"],
        params
    );
}

#[test]
fn a_refused_alias_still_reports_only_the_type_error() {
    // The alias is checked even when the explicit ID wins. Keep only Rowan's attachment.
    let (_p, root) = with_params(json!({"greeting":"Hi!", "welcome":3}));
    edit_json(&root, MAIN, |map| {
        map["entities"].as_object_mut().unwrap().remove("12");
    });
    std::fs::write(root.join(GUIDE), RENAMED).unwrap();
    let mut c = open(&root, true);
    let problems = mcp_problems(&mut c);
    assert_eq!(problems.len(), 1, "{problems:?}");
    assert_eq!(problems[0]["code"], SCRIPT_PARAM_INVALID);
    assert_eq!(problems[0]["parameter"]["name"], "welcome");
    let mut s = studio(&root);
    assert_eq!(studio_problems(&s), problems);
    assert!(s.start_play().is_err());
    assert!(export_error(&mut c).unwrap().contains("`welcome`"));
}

#[test]
fn the_warning_follows_the_shared_script_draft_even_without_overrides() {
    use super::studio_hosts::{agent, studio_sharing_meadowbrook};
    let (_p, _sessions, root, mut s, c) = studio_sharing_meadowbrook();
    let saved = std::fs::read(root.join(GUIDE)).unwrap();
    let (c, (edited, problems)) = agent(&mut s, c, |c| {
        let read = c.call("script_read", json!({"path":GUIDE}), true);
        let mut args = json!({"path":GUIDE, "expected_revision":read["draft"]["revision"],
            "op":"text", "text":RENAMED, "dry_run":true});
        c.call("script_edit", args.clone(), true);
        assert!(mcp_problems(c).is_empty());
        args["dry_run"] = json!(false);
        let edited = c.call("script_edit", args, true);
        (edited, mcp_problems(c))
    });
    assert_eq!(problems.len(), 1, "{problems:?}");
    assert_eq!(problems[0]["code"], "scene.script_param_shadowed");
    assert_eq!(studio_problems(&s), problems);
    agent(&mut s, c, |c| {
        c.call(
            "script_edit",
            json!({"path":GUIDE, "op":"undo", "expected_revision":edited["revision"], "dry_run":false}),
            true,
        );
        assert!(mcp_problems(c).is_empty());
    });
    assert!(studio_problems(&s).is_empty());
    assert_eq!(std::fs::read(root.join(GUIDE)).unwrap(), saved);
}

/// MCP discovers, sets, reads and undoes `params`; Studio has the same field and command; Play
/// honours the value; and validation, which used to call `params` an unknown property, is
/// clean.
#[test]
fn params_are_authored_read_and_undone_alike_and_play_honours_them() {
    let (_p, root) = with_params(json!({}));
    edit_json(&root, MAIN, |m| {
        m["entities"]["2"]["components"]["patina.behavior"]
            .as_object_mut()
            .unwrap()
            .remove("params");
    });
    let mut c = open(&root, true);
    let schema = c.call(
        "schema_describe",
        json!({"component": "patina.behavior"}),
        true,
    );
    let field = schema["fields"]
        .as_array()
        .unwrap()
        .iter()
        .find(|f| f["key"] == "params")
        .expect("params is a reflected field")
        .clone();
    assert_eq!(field["schema"]["type"], "object");
    let docs = c.call("docs_search", json!({"query": "param"}), true);
    assert!(
        docs["matches"]
            .as_array()
            .unwrap()
            .iter()
            .any(|m| m["component"] == "patina.behavior" && m["field"] == "params"),
        "docs_search finds it by registration"
    );
    set_params(&mut c, "0", "2", json!({"greeting": "Hi there!"}));
    let read = c.call("entity_get", json!({"entity": "2"}), true);
    assert_eq!(
        read["components"]["patina.behavior"]["params"],
        json!({"greeting": "Hi there!"})
    );
    assert_eq!(mcp_problems(&mut c), Vec::<Value>::new());
    c.call("undo", json!({"expected_revision": "1"}), true);
    let read = c.call("entity_get", json!({"entity": "2"}), true);
    assert!(
        read["components"]["patina.behavior"]
            .get("params")
            .is_none()
    );
    drop(c);

    let mut s = studio(&root);
    let desc = s.registry.get("patina.behavior").unwrap();
    assert!(
        desc.field("params").is_some(),
        "Studio's Inspector shows it"
    );
    assert_eq!(rowan_says(&mut s), "Welcome!", "the default");
    s.set_entity_property(
        SceneEntityId(2),
        "patina.behavior",
        "params",
        json!({"greeting": "Hi there!", "visits": 3}),
        None,
    )
    .unwrap();
    assert_eq!(studio_problems(&s), Vec::<Value>::new());
    assert_eq!(rowan_says(&mut s), "Hi there!", "Play honours the override");
    s.undo().unwrap();
    assert_eq!(rowan_says(&mut s), "Welcome!");
}

/// Each kind of override Play and export refuse is reported on its entity with the script and
/// the parameter, word for word alike in both hosts, and refused alike by Play and export.
#[test]
fn every_refused_override_is_reported_alike_and_refused_alike() {
    let cases = [
        (
            json!({"greting": "Hi"}),
            SCRIPT_PARAM_UNKNOWN,
            json!({"name": "greting", "expected": null, "got": "Text"}),
            "Entity 2: Unknown parameter `greting` on behavior `behaviors/guide.pscript`.",
        ),
        (
            json!({"visits": "three"}),
            SCRIPT_PARAM_INVALID,
            json!({"name": "visits", "expected": "Int", "got": "Text"}),
            "Entity 2: Invalid parameter `visits` on `behaviors/guide.pscript`: got `Text`, expected `Int`.",
        ),
        (
            json!({"visits": 1.5}),
            SCRIPT_PARAM_INVALID,
            json!({"name": "visits", "expected": "a whole number", "got": "1.5"}),
            "Entity 2 behavior parameter visits: expected a whole number, got 1.5",
        ),
        (
            json!({"greeting": ["Hi"]}),
            SCRIPT_PARAM_INVALID,
            json!({"name": "greeting", "expected": "a bool, whole number or text", "got": "[\"Hi\"]"}),
            "Entity 2 behavior parameter greeting: expected a bool, whole number or text, got [\"Hi\"]",
        ),
        (
            json!("oops"),
            SCRIPT_PARAM_INVALID,
            Value::Null,
            "Invalid value for `patina.behavior.params`: expected an object, got a string",
        ),
    ];
    for (params, code, parameter, refusal) in cases {
        let (_p, root) = with_params(params.clone());
        let mut c = open(&root, true);
        let mcp = mcp_problems(&mut c);
        assert_eq!(mcp.len(), 1, "{params}: {mcp:?}");
        let p = &mcp[0];
        assert_eq!(
            (&p["code"], &p["entity"], &p["asset_ref"], &p["severity"]),
            (&json!(code), &json!("2"), &json!(GUIDE), &json!("error")),
            "{params}"
        );
        assert_eq!(
            p.get("parameter").cloned().unwrap_or(Value::Null),
            parameter
        );
        let mut s = studio(&root);
        assert_eq!(studio_problems(&s), mcp, "{params}: word for word");
        let play = s.start_play().unwrap_err().to_string();
        assert!(play.ends_with(refusal), "{params}: Play said {play}");
        drop(s);
        let export = export_error(&mut c).unwrap();
        assert!(export.contains(refusal), "{params}: export said {export}");
    }
}

/// An override in the prefab file and one on the instance are reported on the instance (#12).
#[test]
fn prefab_and_instance_overrides_are_judged_alike() {
    let (_p, root) = with_params(json!({}));
    edit_json(&root, KIT, |k| {
        k["components"]["patina.behavior"]["params"] = json!({"visits": "three"});
    });
    let mut c = open(&root, true);
    let mcp = mcp_problems(&mut c);
    assert_eq!(
        mcp.iter()
            .map(|p| (
                p["entity"].clone(),
                p["code"].clone(),
                p["parameter"]["name"].clone()
            ))
            .collect::<Vec<_>>(),
        [(json!("12"), json!(SCRIPT_PARAM_INVALID), json!("visits"))]
    );
    assert_eq!(studio_problems(&studio(&root)), mcp);
    assert!(
        export_error(&mut c)
            .unwrap()
            .starts_with("Script Entity 12: Invalid parameter")
    );
    drop(c);

    let (_q, root) = with_params(json!({}));
    edit_json(&root, MAIN, |m| {
        m["entities"]["12"]["components"]["patina.behavior"] = json!({"params": {"greting": 1}});
    });
    let mut c = open(&root, true);
    let mcp = mcp_problems(&mut c);
    assert_eq!(
        mcp.iter()
            .map(|p| (
                p["entity"].clone(),
                p["code"].clone(),
                p["parameter"]["name"].clone()
            ))
            .collect::<Vec<_>>(),
        [(json!("12"), json!(SCRIPT_PARAM_UNKNOWN), json!("greting"))]
    );
    assert_eq!(studio_problems(&studio(&root)), mcp);
    assert!(
        export_error(&mut c)
            .unwrap()
            .starts_with("Script Entity 12: Unknown parameter")
    );
}

/// Fixing the value clears the problem over MCP and in Studio, through each host's command.
#[test]
fn fixing_the_value_clears_both_hosts() {
    let (_p, root) = with_params(json!({"visits": "three"}));
    let mut c = open(&root, true);
    assert_eq!(mcp_problems(&mut c).len(), 1);
    set_params(&mut c, "0", "2", json!({"visits": 3}));
    assert_eq!(mcp_problems(&mut c), Vec::<Value>::new());
    let plan = c.call(
        "scene_export",
        json!({"expected_revision": "1", "target": "web", "dry_run": true}),
        true,
    );
    assert!(plan.get("scripts").is_some(), "export accepts it: {plan}");
    drop(c);

    let (_q, root) = with_params(json!({"visits": "three"}));
    let mut s = studio(&root);
    assert_eq!(studio_problems(&s).len(), 1);
    s.set_entity_property(
        SceneEntityId(2),
        "patina.behavior",
        "params",
        json!({"visits": 3}),
        None,
    )
    .unwrap();
    assert_eq!(studio_problems(&s), Vec::<Value>::new());
    s.start_play().unwrap();
}

/// Valid overrides, none, empty and null stay clean; a missing or uncompilable script keeps its
/// one problem; other unknown properties keep their existing, uncoded problem.
#[test]
fn nothing_is_reported_twice_or_without_cause() {
    for params in [
        json!({"greeting": "Hi", "visits": 2}),
        json!({}),
        Value::Null,
    ] {
        let (_p, root) = with_params(params.clone());
        let mut c = open(&root, true);
        assert_eq!(mcp_problems(&mut c), Vec::<Value>::new(), "{params}");
        assert_eq!(
            studio_problems(&studio(&root)),
            Vec::<Value>::new(),
            "{params}"
        );
        assert_eq!(export_error(&mut c), None, "{params}");
    }

    for (broken, code) in [
        (None, SCRIPT_MISSING),
        (
            Some("object Broken\n  on oops(\nend\n"),
            SCRIPT_UNCOMPILABLE,
        ),
    ] {
        let (_p, root) = with_params(json!({"greting": [1]}));
        match broken {
            None => std::fs::remove_file(root.join(GUIDE)).unwrap(),
            Some(text) => std::fs::write(root.join(GUIDE), text).unwrap(),
        }
        let mut c = open(&root, true);
        let mcp = mcp_problems(&mut c);
        let codes: Vec<_> = mcp
            .iter()
            .map(|p| (p["entity"].clone(), p["code"].clone()))
            .collect();
        assert_eq!(
            codes,
            [(json!("2"), json!(code)), (json!("12"), json!(code))],
            "{mcp:?}"
        );
        assert_eq!(studio_problems(&studio(&root)), mcp);
    }

    let (_p, root) = with_params(json!({}));
    edit_json(&root, MAIN, |m| {
        m["entities"]["2"]["components"]["patina.behavior"]["x_note"] = json!("kept");
    });
    let mut c = open(&root, true);
    let mcp = mcp_problems(&mut c);
    assert_eq!(mcp.len(), 1);
    assert_eq!(
        mcp[0]["message"],
        "Unknown property `x_note` on component `patina.behavior`"
    );
    assert!(
        mcp[0].get("code").is_none(),
        "the general policy is unchanged"
    );
    assert_eq!(studio_problems(&studio(&root)), mcp);
}

/// Studio judges an override against the copy it holds, as its Play does; MCP and export judge
/// it against the file.
#[test]
fn a_held_copy_is_judged_as_play_judges_it() {
    let (_p, root) = with_params(json!({"mood": "cheery"}));
    let mut c = open(&root, true);
    let mcp = mcp_problems(&mut c);
    assert_eq!(mcp[0]["code"], SCRIPT_PARAM_UNKNOWN);
    let mut s = studio(&root);
    assert_eq!(studio_problems(&s), mcp);
    let registry = s.scripts.drafts.behavior_registry.clone();
    let with_mood = PARAMS.replace(
        "  param visits: Int = 0\n",
        "  param visits: Int = 0\n  param mood: Text = \"calm\"\n",
    );
    s.scripts
        .drafts
        .documents
        .get_mut(GUIDE)
        .unwrap()
        .set_source(with_mood, &registry);
    s.scripts.recompile_all_package();
    s.refresh_validation();
    assert_eq!(studio_problems(&s), Vec::<Value>::new());
    s.start_play().unwrap();
    s.stop_play();
    assert_eq!(std::fs::read_to_string(root.join(GUIDE)).unwrap(), PARAMS);
    drop(s);
    assert_eq!(mcp_problems(&mut c), mcp);
    assert!(export_error(&mut c).is_some());
}

/// With a refused override, both hosts still save the map, and validating changes nothing.
#[test]
fn a_refused_override_refuses_nothing_else() {
    let (_p, root) = with_params(json!({"greting": "Hi"}));
    let before = std::fs::read(root.join(MAIN)).unwrap();
    let mut c = open(&root, true);
    let first = c.call("scene_validate", json!({}), true);
    assert_eq!(c.call("scene_validate", json!({}), true), first);
    assert_eq!(first["revision"], "0");
    assert_eq!(std::fs::read(root.join(MAIN)).unwrap(), before);
    c.call("scene_save", json!({"expected_revision": "0"}), true);
    drop(c);
    let mut s = studio(&root);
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
