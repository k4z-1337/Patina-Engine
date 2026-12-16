//! A structurally incomplete LDtk file must not replace a working map.
use engine_tilemap::LdtkProject;
use serde_json::{Value, json};

const FIXTURE: &str = include_str!("fixtures/small.ldtk");

#[test]
fn incomplete_external_collision_grid_keeps_the_entire_loaded_level() {
    let mut project = LdtkProject::from_json(FIXTURE, "").unwrap();
    let level = &mut project.worlds[0].levels[0];
    let before = level.clone();
    let mut external = serde_json::from_str::<Value>(FIXTURE).unwrap()["levels"][0].take();
    external["fieldInstances"] = json!([]);
    external["layerInstances"][2]["intGridCsv"] = json!([1, 2]);
    let result = level.load_external_layers(&external.to_string());
    assert_eq!(level.layers[2].int_grid.len(), 12);
    assert_eq!(*level, before);
    let error = result.unwrap_err().to_string();
    assert!(
        error.contains("Collision") && error.contains("expected 12") && error.contains("got 2"),
        "{error}"
    );
}

#[cfg(not(target_family = "wasm"))]
#[test]
fn incomplete_project_reload_preserves_the_live_map_until_repaired() {
    use engine_assets::{AssetPlugin, AssetServer};
    use engine_core::{App, AppConfig};
    use engine_tilemap::{Tilemap, TilemapConfig, TilemapPlugin, TilemapSource};
    use std::{fs, sync::Arc, time::Duration};

    let dir = tempfile::tempdir().unwrap();
    let file = dir.path().join("world.ldtk");
    // Use an embedded tileset so only the project file is watched.
    let source = FIXTURE.replace(r#""relPath": "terrain.png""#, r#""relPath": null"#);
    fs::write(&file, &source).unwrap();
    let mut app = App::new(AppConfig::default());
    app.add_plugin(AssetPlugin {
        base_dir: dir.path().to_string_lossy().into_owned(),
    })
    .add_plugin(TilemapPlugin);
    let asset = app
        .resources
        .get_mut::<AssetServer>()
        .unwrap()
        .load_tilemap("world.ldtk");
    let entity = app
        .world
        .spawn((TilemapSource::new(asset, TilemapConfig::default()),));
    let tick = |app: &mut App| {
        for _ in 0..4 {
            app.tick_frame_with_dt(Duration::from_millis(17));
        }
    };
    tick(&mut app);
    let current = |app: &App| app.world.get::<&Tilemap>(entity).unwrap().project().clone();
    let original = current(&app);
    assert_eq!(original.levels().count(), 2);
    fs::write(&file, "{}").unwrap();
    tick(&mut app);
    assert_eq!(current(&app).levels().count(), 2);
    assert!(Arc::ptr_eq(&original, &current(&app)));
    let last_error = |app: &App| {
        app.world
            .get::<&TilemapSource>(entity)
            .unwrap()
            .last_error
            .clone()
    };
    assert!(last_error(&app).unwrap().contains("levels"));
    fs::write(&file, source.replace("Level_0", "Repaired")).unwrap();
    tick(&mut app);
    assert!(current(&app).level("Repaired").is_some());
    assert!(last_error(&app).is_none());
}

#[test]
fn missing_level_or_layer_lists_are_refused() {
    for (source, missing) in [
        (json!({}), "levels"),
        (json!({"worlds":[{"identifier":"Caves"}]}), "levels"),
        (
            json!({"levels":[{"identifier":"Room","pxWid":8,"pxHei":8}]}),
            "layerInstances",
        ),
        (
            json!({"levels":[{"identifier":"Room","pxWid":8,"pxHei":8,"layerInstances":null,"externalRelPath":""}]}),
            "layerInstances",
        ),
    ] {
        let error = LdtkProject::from_json(&source.to_string(), "")
            .unwrap_err()
            .to_string();
        assert!(error.contains(missing), "{error}");
    }

    let null_levels = json!({"levels":null, "worlds":[{"levels":[]}]});
    assert!(LdtkProject::from_json(&null_levels.to_string(), "").is_err());
}

#[test]
fn explicit_empty_lists_and_external_levels_still_load() {
    for source in [json!({"levels":[]}), json!({"worlds":[{"levels":[]}]})] {
        assert_eq!(
            LdtkProject::from_json(&source.to_string(), "")
                .unwrap()
                .levels()
                .count(),
            0
        );
    }
    let mut source = serde_json::from_str::<Value>(FIXTURE).unwrap();
    let external = source["levels"][0].clone();
    source["levels"][0]["layerInstances"] = Value::Null;
    source["levels"][0]["externalRelPath"] = json!("Level_0.ldtkl");
    source["levels"][1]["layerInstances"] = json!([]);
    let mut project = LdtkProject::from_json(&source.to_string(), "").unwrap();
    assert!(project.levels().all(|level| level.layers.is_empty()));
    let level = &mut project.worlds[0].levels[0];
    level.load_external_layers(&external.to_string()).unwrap();
    assert_eq!(level.layer("Collision").unwrap().int_grid.len(), 12);
}

#[test]
fn int_grid_requires_exactly_one_value_per_cell_even_above_32_bits() {
    let mut source = serde_json::from_str::<Value>(FIXTURE).unwrap();
    for (width, height, count, expected) in [
        (4, 3, 0, "12"),
        (4, 3, 13, "12"),
        (65536, 65536, 0, "4294967296"),
    ] {
        let layer = &mut source["levels"][0]["layerInstances"][2];
        layer["__cWid"] = json!(width);
        layer["__cHei"] = json!(height);
        layer["intGridCsv"] = json!(vec![0; count]);
        let error = LdtkProject::from_json(&source.to_string(), "")
            .expect_err("invalid grid accepted")
            .to_string();
        assert!(
            error.contains("Collision") && error.contains("intGridCsv") && error.contains(expected),
            "{error}"
        );
    }
}
