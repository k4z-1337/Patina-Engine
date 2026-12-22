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
        "891f5f4f0fb4f9d6e9effacd25e47c8424b4a299b8676e052bf8f2372c94d351"
    );
    assert_eq!(
        ready.receipt.content_sha256(),
        "f653ff4ad29ac499d4687f5e9908e54fc44af89c7367ebf68edd4d32fe50764e"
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
            "92ce38f641fb8aba2a6ff0b7b82a35a4649fa507b5e6656403cc0b3924d163e5",
            "029fa1bb6e82d45686985079bf006452e0c0814170a9be6b030df82d3642298b",
            "a5e334af19d5cf12e4a482fe7229b0c0f56eb37d65eb5b733e5df57666cc4792",
            "a59a5491bf870073d472bd8eb735979edfb5f4aee783ef6a04fe1ce901551404"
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

    let bytes =
        prepare_play_scene_3d_with(&yard, &registry(), &prefabs, |_, _| Ok(glb(2.))).unwrap();
    assert_eq!(bytes.payload_bytes, ready.payload_bytes);
    assert_ne!(bytes.content_identity, ready.content_identity);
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
    assert!(
        matches!(far, Err(SceneSdkError::FieldInvalid(_))),
        "{far:?}"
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
            // The component refuses a path outside the project itself.
            SceneSdkError::ValidationFailed { component, .. } => {
                assert_eq!(
                    (component.as_str(), code),
                    ("engine.mesh3d", "path_outside_project")
                );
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
        (Some(1), Some("out_of_range")),
        (Some(2), Some("missing_transform")),
        (Some(3), Some("out_of_range")),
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
