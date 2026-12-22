//! The one 3D play every door shares. All models are made here, and nothing but the file tests
//! touches a disk, so the rest runs on every target with the same pinned results.
use super::*;
use crate::{EntityRecord, PrefabDocument, starter::StarterSceneValidator, validate_scene};
use std::cell::RefCell;

const CRATE: &str = "models/crate.glb";
const MOVER: SceneEntityId = SceneEntityId(3);

/// One triangle, `x` metres wide.
fn glb(x: f32) -> Vec<u8> {
    let doc = json!({
        "asset":{"version":"2.0"}, "buffers":[{"byteLength":36}],
        "bufferViews":[{"buffer":0,"byteLength":36}],
        "accessors":[{"bufferView":0,"componentType":5126,"type":"VEC3","count":3,
                      "min":[0,0,0],"max":[x,1,0]}],
        "meshes":[{"primitives":[{"attributes":{"POSITION":0}}]}],
        "nodes":[{"mesh":0}],"scenes":[{"nodes":[0]}],"scene":0
    });
    let mut text = serde_json::to_vec(&doc).unwrap();
    while !text.len().is_multiple_of(4) {
        text.push(b' ');
    }
    let points = [[0., 0., 0.], [x, 0., 0.], [0., 1., 0.]];
    let bin: Vec<u8> = points
        .as_flattened()
        .iter()
        .flat_map(|n| n.to_le_bytes())
        .collect();
    let size = |n: usize| u32::try_from(n).unwrap().to_le_bytes();
    let mut out = b"glTF".to_vec();
    out.extend(2_u32.to_le_bytes());
    out.extend(size(28 + text.len() + bin.len()));
    out.extend(size(text.len()));
    out.extend(b"JSON");
    out.extend(text);
    out.extend(size(bin.len()));
    out.extend(b"BIN\0");
    out.extend(bin);
    out
}

fn registry() -> ComponentRegistry {
    ComponentRegistry::with_engine_defaults()
}

fn at(x: f64, y: f64, z: f64) -> Value {
    json!({"xy":[x,y],"z":z})
}

fn put(doc: &mut SceneDocument, id: u64, components: &[(&str, Value)]) {
    let id = SceneEntityId(id);
    doc.entities.insert(
        id,
        EntityRecord {
            id,
            prefab: None,
            components: components
                .iter()
                .map(|(name, value)| ((*name).to_owned(), value.clone()))
                .collect(),
            extra: BTreeMap::new(),
        },
    );
}

/// A camera, a light, a box that moves 6 m in 60 ticks and a crate drawn from a model.
fn yard() -> SceneDocument {
    let mut doc = SceneDocument::new_3d("Yard");
    put(
        &mut doc,
        1,
        &[
            ("engine.transform", at(0., 1.5, 5.)),
            ("engine.camera3d", json!({})),
        ],
    );
    put(
        &mut doc,
        2,
        &[
            ("engine.transform", at(2.5, 4., 2.)),
            ("engine.light3d", json!({})),
        ],
    );
    put(
        &mut doc,
        3,
        &[
            ("engine.transform", at(0., 0.5, 0.)),
            ("engine.mesh3d", json!({"source":"box"})),
            (MOTION, json!({"delta_m":[6.0,0.0,0.0],"duration_ticks":60})),
        ],
    );
    put(
        &mut doc,
        4,
        &[
            ("engine.transform", at(-2., 0., 0.)),
            ("engine.mesh3d", json!({"source":"glb","glb":CRATE})),
        ],
    );
    doc
}

fn prepare_in(
    doc: &SceneDocument,
    prefabs: &PrefabRegistry,
) -> Result<ResolvedPlayScene3d, SceneSdkError> {
    prepare_play_scene_3d_with(doc, &registry(), prefabs, |_, _| Ok(glb(1.)))
}

fn prepare(doc: &SceneDocument) -> Result<ResolvedPlayScene3d, SceneSdkError> {
    prepare_in(doc, &PrefabRegistry::new())
}

fn refusal(doc: &SceneDocument) -> Play3dRefusal {
    match prepare(doc).err().expect("Play refuses it") {
        SceneSdkError::Play3d(refused) => *refused,
        other => panic!("{other:?}"),
    }
}

/// The identity and the digests of the yard, the same bytes on 64-bit native and on wasm32.
/// Changing them changes what every recorded 3D digest means.
#[test]
fn the_yard_has_one_identity_and_one_digest_a_tick() {
    let ready = prepare(&yard()).unwrap();
    assert_eq!(
        ready.receipt.scene_sha256(),
        "a38668fea6c0561ecc31f8eff48abaa5902d069a097e54256f8ea9a6bcc56bf9"
    );
    assert_eq!(
        ready.receipt.content_sha256(),
        "ef3e660bb8b3236f2c198c540b9b97ddd84b8f6204c4ef4bc1d70ea9d2390d80"
    );
    let (mut preview, mut run) = ready.into_run();
    let mut digests = vec![run.digest(&preview).unwrap()];
    while run.tick() < 61 {
        run.step(&mut preview).unwrap();
        if matches!(run.tick(), 30 | 60 | 61) {
            digests.push(run.digest(&preview).unwrap());
        }
    }
    assert_eq!(
        digests,
        [
            "154928d16dc6675a3dd136712e5d913beb5a8ce392d5c4e34eee23ac6d1e003c",
            "f46e64c38f058b3a7fdb42dfbee968ee91a5d689f8989dea1e9f77e0fe5d4c18",
            "adb03e3830bbc8c31e2e9e323c156e66a407cd0fbeca2b10e47c6f408b17d819",
            "d298ab199766ff4c0c8496040c6f5dbd2e4946b077c9cbbf878de9793f14d92e"
        ]
    );
}

/// The payload is the exported shape and nothing else, and its receipt is the one a player
/// rebuilds from the shipped files.
#[test]
fn the_receipt_is_the_one_a_player_checks() {
    let ready = prepare(&yard()).unwrap();
    let payload: Value = serde_json::from_slice(&ready.payload_bytes).unwrap();
    assert_eq!(
        payload,
        json!({
            "scene": ready.scene, "scripts": {},
            "manifest": {"files": {CRATE: CRATE}, "bundles": {}},
        })
    );
    let shipped = ContentIdentity3d::decode(Some(ready.receipt.encode())).unwrap();
    let mut player = shipped.begin_verification(&ready.payload_bytes).unwrap();
    player.source(CRATE, &ready.models[CRATE]).unwrap();
    let checked = shipped.verify(&player.finish().unwrap()).unwrap();
    assert_eq!(checked, ready.content_identity);
}

/// What the game is made of is all that counts: a prefab instance is the object made by hand,
/// even when the prefab stores only some fields, and what the map does not use is nothing.
#[test]
fn only_what_the_game_uses_is_in_its_identity() {
    let yard = yard();
    let ready = prepare(&yard).unwrap();
    let same = |doc: &SceneDocument, prefabs: &PrefabRegistry| {
        let other = prepare_in(doc, prefabs).unwrap();
        assert_eq!(other.payload_bytes, ready.payload_bytes);
        assert_eq!(other.content_identity, ready.content_identity);
    };
    let mut prefab = PrefabDocument::new("yard.crate", "Crate", "Props");
    prefab.extra.insert("space".into(), json!("3d"));
    prefab.components = yard.entities[&SceneEntityId(4)].components.clone();
    prefab.components.remove("engine.transform");
    let mut prefabs = PrefabRegistry::new();
    prefabs.register(prefab);
    same(&yard, &prefabs);

    let mut placed = yard.clone();
    let instance = placed.entities.get_mut(&SceneEntityId(4)).unwrap();
    instance.prefab = Some("yard.crate".into());
    instance.components.remove("engine.mesh3d");
    instance
        .extra
        .insert("note".into(), json!("only the editor keeps this"));
    same(&placed, &prefabs);

    let mut kept = yard.clone();
    kept.entities.get_mut(&MOVER).unwrap().components.insert(
        "engine.mesh3d".into(),
        json!({"source":"box","glb":"models/replaced.glb"}),
    );
    let other = prepare(&kept).unwrap();
    assert!(!other.models.contains_key("models/replaced.glb"));

    // An object placed and taken away again leaves only the next free ID.
    let mut undone = yard.clone();
    undone.next_entity_id += 7;
    same(&undone, &prefabs);

    // A whole number typed for a decimal field is the same number.
    let mut whole = yard.clone();
    for (id, component, value) in [
        (2, "engine.transform", json!({"xy":[2.5,4],"z":2})),
        (3, MOTION, json!({"delta_m":[6,0,0],"duration_ticks":60})),
        (3, "engine.transform", json!({"xy":[0,0.5],"scale_z":1})),
    ] {
        let record = whole.entities.get_mut(&SceneEntityId(id)).unwrap();
        record.components.insert(component.into(), value);
    }
    same(&whole, &prefabs);

    let bytes =
        prepare_play_scene_3d_with(&yard, &registry(), &prefabs, |_, _| Ok(glb(2.))).unwrap();
    assert_eq!(bytes.payload_bytes, ready.payload_bytes);
    assert_ne!(bytes.content_identity, ready.content_identity);
}

/// A component the map cannot start with is refused by a code, naming its entity and field.
#[test]
fn a_broken_component_names_its_entity() {
    let with = |component: &str, value: Option<Value>| {
        let mut doc = yard();
        let components = &mut doc.entities.get_mut(&MOVER).unwrap().components;
        match value {
            Some(value) => components.insert(component.into(), value),
            None => components.remove(component),
        };
        refusal(&doc)
    };
    let at = |place: &str| format!("scene/entities/{}/components/{place}", MOVER.0);
    let far = json!({"delta_m":[9999.0,0.0,0.0],"duration_ticks":60});
    let from = json!({"xy":[5.0,0.5],"z":0.0});
    for (refused, code, path, expected) in [
        (
            with("engine.transform", None),
            "missing_transform",
            at("engine.transform"),
            "engine.transform on an entity with engine.linear_motion3d",
        ),
        (
            with(
                "engine.transform",
                Some(json!({"xy":[0.0,0.5],"z":99999.0})),
            ),
            "scene_field_invalid",
            at("engine.transform/z"),
            "a number from -10000 to 10000",
        ),
        (
            with("engine.mesh3d", Some(json!({"source":"box","sorce":"x"}))),
            "unknown_field",
            at("engine.mesh3d/sorce"),
            "a field of engine.mesh3d",
        ),
        (
            with("engine.nothing", Some(json!({}))),
            "unknown_component",
            at("engine.nothing"),
            "a registered component",
        ),
    ] {
        assert_eq!(
            (refused.code, refused.path.as_str(), refused.entity),
            (code, path.as_str(), Some(MOVER))
        );
        assert_eq!(refused.expected, expected);
        assert!(!refused.got.is_empty() && !refused.hint.is_empty());
    }
    let mut doc = yard();
    let mover = doc.entities.get_mut(&MOVER).unwrap();
    mover.components.insert(MOTION.into(), far);
    mover.components.insert("engine.transform".into(), from);
    let refused = refusal(&doc);
    assert_eq!(refused.code, "motion_out_of_range");
    assert_eq!(refused.path, at("engine.linear_motion3d/delta_m[0]"));
    assert_eq!((refused.got.as_str(), &refused.cause), ("10004.0", &None));
    let mover = doc.entities.get_mut(&MOVER).unwrap();
    mover.prefab = Some("gone".into());
    let refused = refusal(&doc);
    assert_eq!(
        (refused.code, refused.entity, refused.got.as_str()),
        ("unknown_prefab", Some(MOVER), "gone")
    );
    let mut flat = PrefabRegistry::new();
    flat.register(PrefabDocument::new("gone", "A 2D prefab", "Props"));
    let Some(SceneSdkError::Play3d(refused)) = prepare_in(&doc, &flat).err() else {
        panic!("a 2D prefab played in a 3D map")
    };
    assert_eq!(
        (refused.code, refused.entity),
        ("prefab_space_mismatch", Some(MOVER))
    );
    assert_eq!(refused.path, format!("scene/entities/{}/prefab", MOVER.0));
    assert_eq!(refused.got, "2d");
    let shown = refused.to_string();
    assert_eq!(shown.matches(refused.hint).count(), 1, "{shown}");
}

/// Frames that come once a tick, each a little early or late, show one tick each.
#[test]
fn uneven_frames_each_show_one_tick() {
    let (mut preview, mut run) = prepare(&yard()).unwrap().into_run();
    for frame in 0..60_u64 {
        let took = 16_666_667 + [0, 300_000, 0, 0][usize::try_from(frame % 4).unwrap()]
            - [0, 0, 300_000, 0][usize::try_from(frame % 4).unwrap()];
        let report = run
            .present(&mut preview, std::time::Duration::from_nanos(took))
            .unwrap();
        assert_eq!(report.steps, 1, "frame {frame}");
    }
}

/// Every way to reach a tick reaches the same one, and going back reads nothing again.
#[test]
fn stepping_presenting_and_rewinding_agree() {
    let reads = RefCell::new(0);
    let ready = prepare_play_scene_3d_with(&yard(), &registry(), &PrefabRegistry::new(), |_, _| {
        *reads.borrow_mut() += 1;
        Ok(glb(1.))
    })
    .unwrap();
    let (mut stepped, mut run) = ready.into_run();
    let (mut shown, mut paced) = run.rewind(&registry(), &PrefabRegistry::new()).unwrap();
    let start = run.digest(&stepped).unwrap();
    assert_eq!(start, paced.digest(&shown).unwrap());
    for tick in 1..=90 {
        assert_eq!(run.step(&mut stepped).unwrap(), tick);
    }
    // 90 frames of 1/60 s, which no number of whole nanoseconds is.
    for frame in 1..=90_u64 {
        let nanos = |n: u64| n * 1_000_000_000 / 60;
        let took = nanos(frame) - nanos(frame - 1);
        paced
            .present(&mut shown, std::time::Duration::from_nanos(took))
            .unwrap();
    }
    paced
        .present(&mut shown, std::time::Duration::from_nanos(1))
        .unwrap();
    assert_eq!(paced.tick(), 90);
    let end = run.digest(&stepped).unwrap();
    assert_eq!(end, paced.digest(&shown).unwrap());
    let (again, rewound) = run.rewind(&registry(), &PrefabRegistry::new()).unwrap();
    assert_eq!(
        (rewound.tick(), rewound.digest(&again).unwrap()),
        (0, start)
    );
    assert_eq!(*reads.borrow(), 1);
}

/// A refused step costs nothing: the tick and the world stay, and its time is not owed later.
#[test]
fn a_refused_step_changes_nothing() {
    let (mut preview, mut run) = prepare(&yard()).unwrap().into_run();
    run.step(&mut preview).unwrap();
    let entity = preview.map.scene_to_ecs[&MOVER];
    let before = run.digest(&preview).unwrap();
    preview
        .world_mut()
        .get::<&mut Transform>(entity)
        .unwrap()
        .scale
        .x = 0.;
    let broken = run.digest(&preview).ok();
    let frame = std::time::Duration::from_millis(100);
    assert!(run.step(&mut preview).is_err());
    assert!(run.present(&mut preview, frame).is_err());
    assert_eq!((run.tick(), run.digest(&preview).ok()), (1, broken));
    preview
        .world_mut()
        .get::<&mut Transform>(entity)
        .unwrap()
        .scale
        .x = 1.;
    assert_eq!(run.digest(&preview).unwrap(), before);
    run.present(&mut preview, std::time::Duration::ZERO)
        .unwrap();
    assert_eq!(run.tick(), 1);
}

/// A temporary edit puts the game where it would stand had the map been made that way.
#[test]
fn an_edit_in_play_keeps_a_motion_on_its_path() {
    let scene = yard();
    let registry = registry();
    let (mut preview, mut run) = prepare(&scene).unwrap().into_run();
    for _ in 0..30 {
        run.step(&mut preview).unwrap();
    }
    let place = |preview: &PreviewSession| {
        let entity = preview.map.scene_to_ecs[&MOVER];
        preview
            .world()
            .get::<&Transform>(entity)
            .unwrap()
            .position
            .to_array()
    };
    assert_eq!(place(&preview), [3., 0.5, 0.]);
    let mut components = run.scene().entities[&MOVER].components.clone();
    let mut edit =
        |preview: &mut PreviewSession, run: &Play3dRun, name: &str, field: &str, value| {
            let before = components.clone();
            components.get_mut(name).unwrap()[field] = value;
            run.edit(preview, &registry, MOVER, &components, name)
                .inspect_err(|_| components = before)
        };
    edit(
        &mut preview,
        &run,
        MOTION,
        "delta_m",
        json!([8.0, 0.0, 0.0]),
    )
    .unwrap();
    assert_eq!(place(&preview), [4., 0.5, 0.]);
    edit(
        &mut preview,
        &run,
        "engine.transform",
        "scale_z",
        json!(2.0),
    )
    .unwrap();
    assert_eq!(place(&preview), [4., 0.5, 0.]);
    edit(
        &mut preview,
        &run,
        "engine.transform",
        "xy",
        json!([1.0, 0.5]),
    )
    .unwrap();
    assert_eq!(place(&preview), [5., 0.5, 0.]);

    let held = run.digest(&preview).unwrap();
    let far = edit(
        &mut preview,
        &run,
        MOTION,
        "delta_m",
        json!([15000.0, 0.0, 0.0]),
    );
    let Err(SceneSdkError::Play3d(refused)) = far else {
        panic!("{far:?}")
    };
    assert_eq!(
        (refused.code, refused.entity),
        ("motion_out_of_range", Some(MOVER))
    );
    components.get_mut("engine.mesh3d").unwrap()["source"] = json!("glb");
    components.get_mut("engine.mesh3d").unwrap()["glb"] = json!("models/other.glb");
    let new = run.edit(&mut preview, &registry, MOVER, &components, "engine.mesh3d");
    let Err(SceneSdkError::Play3d(refused)) = new else {
        panic!("{new:?}")
    };
    assert_eq!(
        (refused.code, refused.entity),
        ("glb_not_in_play", Some(MOVER))
    );
    components.get_mut("engine.mesh3d").unwrap()["glb"] = json!(CRATE);
    run.edit(&mut preview, &registry, MOVER, &components, "engine.mesh3d")
        .unwrap();
    assert_eq!(run.digest(&preview).unwrap(), held);
    run.step(&mut preview).unwrap();
    assert!(place(&preview)[0] > 5.);
}

/// Each refusal names its entity and file with one code, before a model is read where it can be.
#[test]
fn a_map_play_cannot_start_is_refused_by_name() {
    let mut dark = yard();
    dark.entities.remove(&SceneEntityId(2));
    assert_eq!(
        prepare(&dark).unwrap().warnings,
        [Play3dWarning::no_active_light()]
    );
    assert!(prepare(&yard()).unwrap().warnings.is_empty());

    let mut blind = yard();
    blind.entities.remove(&SceneEntityId(1));
    assert_eq!(refusal(&blind), Play3dRefusal::no_active_camera());

    for (first, second, code) in [
        ("models/a#1.glb", None, "invalid_glb_path"),
        ("../a.glb", None, "path_outside_project"),
        ("scene.json/a.glb", None, "export_reserved_path"),
        ("Models/a.glb", Some("models/A.glb"), "duplicate_asset_path"),
        ("a.glb", Some("a.glb/b.glb"), "duplicate_asset_path"),
    ] {
        let mut doc = yard();
        let mut draw = |id, path: &str| {
            let mesh = json!({"source":"glb","glb":path});
            put(
                &mut doc,
                id,
                &[
                    ("engine.transform", at(0., 0., 0.)),
                    ("engine.mesh3d", mesh),
                ],
            );
        };
        draw(4, first);
        if let Some(second) = second {
            draw(5, second);
        }
        let none =
            prepare_play_scene_3d_with(&doc, &registry(), &PrefabRegistry::new(), |_, asset| {
                panic!("{asset} was read")
            });
        match none.err().unwrap() {
            SceneSdkError::Play3d(refused) => {
                assert_eq!(refused.code, code, "{refused}");
                let id = refused.entity.unwrap();
                assert_eq!(
                    refused.path,
                    format!("scene/entities/{}/components/engine.mesh3d/glb", id.0)
                );
                let wire = refused.wire();
                assert_eq!(wire["mutated"], false);
                assert_eq!(wire["entity"], id.0.to_string());
            }
            other => panic!("{other:?}"),
        }
    }
    let broken =
        prepare_play_scene_3d_with(&yard(), &registry(), &PrefabRegistry::new(), |_, _| {
            Ok(b"glTF".to_vec())
        });
    let Err(SceneSdkError::Play3d(refused)) = broken else {
        panic!("a broken model played")
    };
    assert_eq!(refused.asset.as_deref(), Some(CRATE));
}

/// Problems lists what Play refuses, and a broken entity hides neither another one nor the
/// camera and light.
#[test]
fn problems_name_every_motion_play_refuses() {
    let validators: &[&dyn crate::SceneValidator] = &[&StarterSceneValidator];
    let codes = |doc: &SceneDocument| -> Vec<_> {
        validate_scene(doc, &registry(), &PrefabRegistry::new(), validators)
            .into_iter()
            .map(|p| (p.entity.map(|id| id.0), p.code))
            .collect()
    };
    assert_eq!(codes(&yard()), []);
    let motion = |delta: f64| {
        (
            MOTION,
            json!({"delta_m":[delta,0.0,0.0],"duration_ticks":60}),
        )
    };
    let mut doc = SceneDocument::new_3d("Broken");
    put(
        &mut doc,
        1,
        &[("engine.transform", at(9500., 0., 0.)), motion(1000.)],
    );
    put(&mut doc, 2, &[motion(1.)]);
    // Exactly at the limit as authored, and past it as the game stores it.
    put(
        &mut doc,
        3,
        &[("engine.transform", at(0.1, 0., 0.)), motion(9999.9)],
    );
    let motions = [
        (Some(1), Some("motion_out_of_range")),
        (Some(2), Some("missing_transform")),
        (Some(3), Some("motion_out_of_range")),
    ];
    let camera = (None, Some(NO_ACTIVE_CAMERA_3D));
    let light = (None, Some(NO_ACTIVE_LIGHT_3D));
    assert_eq!(codes(&doc), [&motions[..], &[camera, light]].concat());
    for id in 1..=3 {
        let mut alone = yard();
        alone.entities.remove(&MOVER);
        alone.entities.insert(SceneEntityId(9), {
            let mut record = doc.entities[&SceneEntityId(id)].clone();
            record.id = SceneEntityId(9);
            record
        });
        assert!(prepare(&alone).is_err(), "{id}");
        assert_eq!(codes(&alone).len(), 1, "{id}");
    }
    // A value its own component refuses is reported once, by the check that owns it.
    let mut bad = yard();
    let mover = bad.entities.get_mut(&MOVER).unwrap();
    mover.components.get_mut(MOTION).unwrap()["duration_ticks"] = json!(0);
    assert_eq!(codes(&bad).len(), 1);
}

#[cfg(not(target_family = "wasm"))]
#[test]
fn a_model_file_is_read_only_from_inside_the_project() {
    let dir = tempfile::tempdir().unwrap();
    let root = dir.path().join("game");
    std::fs::create_dir_all(root.join("models/folder.glb")).unwrap();
    std::fs::write(root.join(CRATE), glb(1.)).unwrap();
    let read = |root: Option<&Path>, path: &str| {
        read_confined_project_glb_bytes_3d(root, MOVER, path).map_err(|r| r.code)
    };
    assert_eq!(read(Some(&root), CRATE), Ok(glb(1.)));
    assert_eq!(read(None, CRATE), Err("glb_not_found"));
    assert_eq!(read(Some(&root), "models/none.glb"), Err("glb_not_found"));
    assert_eq!(
        read(Some(&root), "models/folder.glb"),
        Err("glb_not_regular_file")
    );
    #[cfg(unix)]
    {
        std::fs::write(dir.path().join("out.glb"), glb(2.)).unwrap();
        std::os::unix::fs::symlink(dir.path().join("out.glb"), root.join("models/link.glb"))
            .unwrap();
        assert_eq!(
            read(Some(&root), "models/link.glb"),
            Err("path_outside_project")
        );
    }
    let big = std::fs::File::create(root.join("models/big.glb")).unwrap();
    big.set_len(MAX_CONTENT_GLB_BYTES + 1).unwrap();
    assert!(read(Some(&root), "models/big.glb").is_err());
    let ready = prepare_play_scene_3d(&yard(), &registry(), &PrefabRegistry::new(), Some(&root));
    assert_eq!(ready.unwrap().models[CRATE], glb(1.));
}
