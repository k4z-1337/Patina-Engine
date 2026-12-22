//! Compiler and registry rules from the scripting audit (P1-3a duplicate procs, P1-3b duplicate
//! verbs, P1-3c same-named objects in two files, P1-4a schema hash boundaries, P1-6a `patina.behavior` apply errors).

use engine_core::World;
use engine_script::{
    AccessFootprint, ActionDescriptor, BehaviorRegistry, ParamSpec, PatinaBehavior, ScriptType,
    compile_pscript, patina_behavior_descriptor,
};
use serde_json::json;

#[test]
fn duplicate_proc_is_rejected() {
    let registry = BehaviorRegistry::with_patina_defaults();
    let src = "object Helper\n  proc greet()\n  end\n  proc greet()\n  end\nend\n";
    let res = compile_pscript("behaviors/helper.pscript", src, &registry);
    assert!(
        res.diagnostics.iter().any(|d| d.code == "PS0101"),
        "{:?}",
        res.diagnostics
    );
    assert!(!res.is_ok());
}

/// A second `verb` with the same name is refused at its name. It used to replace the first
/// silently, so the first verb's label, condition and body were lost.
#[test]
fn duplicate_verb_is_rejected() {
    let registry = BehaviorRegistry::with_patina_defaults();
    let src = "object Door\n  verb open(player: Entity) label \"Open\"\n    require true\n  end\n  verb open(player: Entity) label \"Force\"\n    require true\n  end\nend\n";
    let res = compile_pscript("behaviors/door.pscript", src, &registry);
    let dup: Vec<_> = res
        .diagnostics
        .iter()
        .filter(|d| d.code == "PS0101")
        .collect();
    assert_eq!(dup.len(), 1, "{:?}", res.diagnostics);
    assert_eq!(dup[0].title, "Duplicate verb `open`");
    let second = src.rfind("open(").unwrap();
    assert_eq!(dup[0].span.range(), second..second + "open".len());
    assert!(!res.is_ok());
}

fn reg_with_params(params: &[(&str, ScriptType)]) -> BehaviorRegistry {
    let mut r = BehaviorRegistry::new();
    r.register_action(ActionDescriptor {
        id: "test.p".to_owned(),
        params: params
            .iter()
            .map(|(n, t)| ParamSpec {
                name: (*n).to_owned(),
                ty: t.clone(),
                default_value: None,
                help: String::new(),
            })
            .collect(),
        label: "P".to_owned(),
        help: String::new(),
        example_pscript: String::new(),
        provider: "test 0.1".to_owned(),
        access: AccessFootprint::InstanceOnly,
        registered_by: "test".to_owned(),
    });
    r
}

#[test]
fn schema_hash_separates_field_boundaries() {
    let a = reg_with_params(&[("x", ScriptType::Int), ("y", ScriptType::Bool)]);
    let b = reg_with_params(&[("xInty", ScriptType::Bool)]);
    assert_ne!(a.schema_hash(), b.schema_hash());
}

#[test]
fn behavior_apply_reports_bad_asset_and_dead_entity() {
    let desc = patina_behavior_descriptor();
    // Scripts run in 2D maps only, so a 3D map offers no behavior.
    assert_eq!(desc.spaces, engine_scene::registry::Spaces::TwoD);
    let mut world = World::new();
    let e = world.spawn(());
    assert!((desc.apply_to_entity)(&mut world, e, &json!({"asset": 7})).is_err());
    assert!(
        world.get::<&PatinaBehavior>(e).is_err(),
        "nothing attached on a rejected apply"
    );
    let dead = world.spawn(());
    world.despawn(dead).expect("despawn");
    assert!(
        (desc.apply_to_entity)(&mut world, dead, &json!({"asset": "behaviors/a.pscript"})).is_err()
    );
}

#[test]
fn schema_hash_covers_access_and_is_the_same_at_every_pointer_width() {
    let a = reg_with_params(&[("x", ScriptType::Int)]);
    let mut b = BehaviorRegistry::new();
    b.register_action(ActionDescriptor {
        access: AccessFootprint::SharedWorld,
        ..a.actions().next().expect("one action").clone()
    });
    // Whether an action touches the shared world decides how compiled handlers are scheduled,
    // so changing it must invalidate cached artifacts.
    assert_ne!(a.schema_hash(), b.schema_hash());
    // Golden: the same bytes are hashed on 64-bit native and wasm32.
    assert_eq!(
        a.schema_hash(),
        GOLDEN_SCHEMA_HASH,
        "{:#018x}",
        a.schema_hash()
    );
}

const GOLDEN_SCHEMA_HASH: u64 = 0xc200_1d9f_8b5b_24ad;

#[test]
fn tile_literals_reject_invalid_arguments() {
    let registry = BehaviorRegistry::with_patina_defaults();
    for bad in [
        "tile(x: \"hi\", y: 1)",
        "tile(x: 1, y: 5000000000)",
        "tile(x: 1, y: 2, z: 3)",
        "tile(x: 1, x: 2, y: 3)",
        "tile(y: 1)",
    ] {
        let src = format!("object Marker\n  state spot: Tile = {bad}\nend\n");
        let res = compile_pscript("behaviors/marker.pscript", &src, &registry);
        assert!(!res.is_ok(), "`{bad}` must produce a diagnostic, got none");
    }
    // The whole i32 range is writable, including its most negative value.
    for good in ["tile(x: -2147483648, y: 2147483647)", "tile(y: -3, x: 4)"] {
        let src = format!("object Marker\n  state spot: Tile = {good}\nend\n");
        let res = compile_pscript("behaviors/marker.pscript", &src, &registry);
        assert!(res.is_ok(), "`{good}`: {:?}", res.diagnostics);
    }
}

#[test]
fn handler_param_annotation_must_match_trigger() {
    let registry = BehaviorRegistry::with_patina_defaults();
    let src = "object Guide\n  on interact(player: Int)\n    say \"hi\" to player\n  end\nend\n";
    let res = compile_pscript("behaviors/guide.pscript", src, &registry);
    let diag = res
        .diagnostics
        .iter()
        .find(|d| d.code == "PS0104")
        .unwrap_or_else(|| panic!("{:?}", res.diagnostics));
    // The quick fix writes the trigger's type over the wrong one.
    let fixed = diag.apply_quick_fix(src).expect("quick fix");
    assert!(fixed.contains("on interact(player: Entity)"), "{fixed}");
    assert!(compile_pscript("behaviors/guide.pscript", &fixed, &registry).is_ok());
    let ok = "object Guide\n  on interact(player: Entity)\n    say \"hi\" to player\n  end\nend\n";
    assert!(compile_pscript("behaviors/guide.pscript", ok, &registry).is_ok());
}

#[test]
fn asset_literals_adopt_the_expected_asset_kind() {
    use engine_script::{InteractionIntent, ScriptRuntime, ScriptValue};
    use std::collections::BTreeMap;
    let registry = BehaviorRegistry::with_patina_defaults();
    let src = r#"object Keeper
  state key: Asset<Key> = asset("keys/a.key")
  state matched: Bool = false

  on interact(player)
    set key = asset("keys/b.key")
    if key == asset("keys/b.key")
      set matched = true
    end
  end
end
"#;
    let compiled = compile_pscript("behaviors/keeper.pscript", src, &registry);
    assert!(compiled.is_ok(), "{:?}", compiled.diagnostics);
    let mut rt = ScriptRuntime::new();
    rt.register_behavior(compiled.artifact.expect("artifact"));
    rt.register_session("local", 1);
    rt.spawn_instance(7, "behaviors/keeper.pscript", BTreeMap::new())
        .expect("spawn");
    let out = rt.step_tick(
        1,
        &[InteractionIntent {
            session: "local".to_owned(),
            sequence: 1,
            target: 7,
        }],
        None,
    );
    assert!(out.diagnostics.is_empty(), "{:?}", out.diagnostics);
    assert_eq!(
        rt.instance_state(7, "key"),
        Some(&ScriptValue::Asset {
            kind: "Key".to_owned(),
            path: "keys/b.key".to_owned()
        })
    );
    assert_eq!(
        rt.instance_state(7, "matched"),
        Some(&ScriptValue::Bool(true))
    );
    // Two different concrete kinds still do not mix.
    let mixed = "object Mixed\n  state key: Asset<Key> = asset(\"keys/a.key\")\n  state item: Asset<Item> = asset(\"items/a.item\")\n\n  on interact(player)\n    set key = item\n  end\nend\n";
    let res = compile_pscript("behaviors/mixed.pscript", mixed, &registry);
    assert!(
        res.diagnostics.iter().any(|d| d.code == "PS0104"),
        "{:?}",
        res.diagnostics
    );
}

/// Two files may declare the same object name, but an `extends` naming it ambiguously is
/// refused with both files named; a module name or an `import` picks one. The parent used to be
/// whichever file sorted last, silently, even over an explicit `import` of the other.
#[test]
fn an_ambiguous_parent_object_is_refused_and_a_module_name_picks_one() {
    let registry = BehaviorRegistry::with_patina_defaults();
    let villager = |module: &str, field: &str| {
        format!("module {module}\nobject Villager\n  state {field}: Int = 0\nend\n")
    };
    let package = |child: &str| {
        let sources = std::collections::BTreeMap::from([
            (
                "behaviors/farm.pscript".to_owned(),
                villager("farm", "crops"),
            ),
            (
                "behaviors/town.pscript".to_owned(),
                villager("town", "coins"),
            ),
            ("behaviors/child.pscript".to_owned(), child.to_owned()),
        ]);
        engine_script::compile_package(&sources, &registry)
    };

    let ambiguous = package("object Child extends Villager\nend\n");
    assert_eq!(
        ambiguous.diagnostics.len(),
        1,
        "{:?}",
        ambiguous.diagnostics
    );
    let diag = &ambiguous.diagnostics[0];
    assert_eq!(
        (diag.code.as_str(), diag.title.as_str()),
        ("PS0107", "Ambiguous parent object `Villager`")
    );
    assert!(
        diag.message
            .contains("behaviors/farm.pscript and behaviors/town.pscript"),
        "{}",
        diag.message
    );
    assert!(ambiguous.artifacts.is_empty());

    for (child, inherited) in [
        ("object Child extends farm.Villager\nend\n", "crops"),
        (
            "import farm.Villager\nobject Child extends Villager\nend\n",
            "crops",
        ),
        ("object Child extends town.Villager\nend\n", "coins"),
        (
            "import town.Villager\nobject Child extends Villager\nend\n",
            "coins",
        ),
    ] {
        let picked = package(child);
        assert!(
            picked.diagnostics.is_empty(),
            "{child}: {:?}",
            picked.diagnostics
        );
        let states = &picked.artifacts["behaviors/child.pscript"].states;
        assert_eq!(
            states.keys().map(String::as_str).collect::<Vec<_>>(),
            [inherited],
            "{child}"
        );
    }
}

/// A file of junk reports its first `MAX_REPORTED_DIAGNOSTICS` problems and one `PS0003` that
/// counts the rest, from the parser and the compiler alike; exactly that many problems report no
/// count. It used to report one problem per character (and one for the missing `object`): 262,145
/// for a 256 KiB file.
#[test]
fn diagnostics_past_the_cap_are_counted_in_one() {
    let registry = BehaviorRegistry::with_patina_defaults();
    let limit = usize::try_from(engine_script::MAX_REPORTED_DIAGNOSTICS).unwrap();
    let junk = "\u{1}".repeat(256 * 1024);
    let (_, parsed) = engine_script::parse_pscript(&junk);
    let compiled = compile_pscript("behaviors/junk.pscript", &junk, &registry).diagnostics;
    for diags in [&parsed, &compiled] {
        assert_eq!(diags.len(), limit + 1);
        assert!(diags[..limit].iter().all(|d| d.code == "PS0001"));
        let count = &diags[limit];
        assert_eq!(count.code, "PS0003");
        assert_eq!(count.severity, engine_script::DiagnosticSeverity::Error);
        // One per character, and the missing `object` at the end.
        assert_eq!(
            count.title,
            format!("{} more problems not listed", 256 * 1024 + 1 - limit)
        );
        assert_eq!(count.span.range(), limit..limit + 1);
    }
    let (_, exact) = engine_script::parse_pscript(&"\u{1}".repeat(limit - 1));
    assert_eq!(exact.len(), limit);
    assert!(exact.iter().all(|d| d.code == "PS0001"));
}
