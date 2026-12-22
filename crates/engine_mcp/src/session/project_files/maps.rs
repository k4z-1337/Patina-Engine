//! Translate a reflected map source to one undoable Files operation.
use super::{MapCreation, ProjectFileHost, Value, failure, file_ops, json, refusal};
use engine_scene::document::Space;
use engine_scene::{ComponentRegistry, PrefabRegistry, SceneDocument, SceneSdkError, starter};

pub(super) fn create(
    host: &mut (impl ProjectFileHost + ?Sized),
    command: &MapCreation,
    dry_run: bool,
) -> Result<(&'static str, Value), Value> {
    let mut scripts = Vec::new();
    let (label, target, doc) = match command {
        MapCreation::NewScene {
            new_name,
            space: Space::ThreeD,
            tile_size,
        } => {
            if let Some(tile_size) = tile_size {
                let mut out = failure(
                    "invalid_arguments",
                    "A 3D map has no tile grid.",
                    "tile_size",
                    "Leave tile_size out, or create a 2D map.",
                );
                out["expected"] = json!("no tile_size with space 3d");
                out["actual"] = json!(tile_size);
                return Err(out);
            }
            let target = starter::maps::new_scene_target(new_name);
            let (registry, _) = defaults();
            let doc =
                starter::maps::blank_3d(new_name, &registry).map_err(|e| refusal(&e, &target))?;
            ("New Scene", target, doc)
        }
        MapCreation::NewScene {
            new_name,
            space: Space::TwoD,
            tile_size,
        } => {
            let tile_size = tile_size.unwrap_or(MapCreation::DEFAULT_TILE);
            if !(MapCreation::MIN_TILE..=MapCreation::MAX_TILE).contains(&tile_size) {
                let mut out = failure(
                    "invalid_arguments",
                    "Tile size outside Studio's range.",
                    "tile_size",
                    "Use a tile size from 16 to 256 pixels.",
                );
                out["expected"] = json!([MapCreation::MIN_TILE, MapCreation::MAX_TILE]);
                out["actual"] = json!(tile_size);
                return Err(out);
            }
            let (registry, prefabs) = defaults();
            (
                "New Scene",
                starter::maps::new_scene_target(new_name),
                starter::maps::blank(new_name, tile_size, &registry, &prefabs),
            )
        }
        MapCreation::Sample { template } => {
            let (registry, prefabs) = defaults();
            let doc = template.build(&registry, &prefabs);
            scripts = engine_script::drafts::sample_companion_scripts(*template);
            ("Create sample map", template.target(), doc)
        }
        MapCreation::ImportLdtk { path, level } => {
            let root = host.files().project_root.as_deref().ok_or_else(|| {
                failure(
                    "file_operation_refused",
                    "No project is open.",
                    "path",
                    "Open a project first.",
                )
            })?;
            let text = file_ops::maps::read_ldtk(root, path).map_err(|e| refusal(&e, path))?;
            let level = level.trim();
            let doc = SceneDocument::from_ldtk_json(&text, (!level.is_empty()).then_some(level))
                .map_err(|error| match error {
                    // This parses in-memory text. A missing or unsupported level
                    // is a source problem even when the importer reports Io.
                    SceneSdkError::Io(_) | SceneSdkError::Json(_) => {
                        let mut out = failure("invalid_arguments", &error, path,
                            "Check the LDtk JSON and use an embedded level with a matching identifier.");
                        out["expected"] = json!("a supported embedded LDtk level");
                        out["actual"] = json!(error.to_string());
                        out
                    }
                    other => refusal(&other, path),
                })?;
            (
                "Import LDtk",
                format!("scenes/{}.scene.json", starter::maps::map_slug(&doc.name)),
                doc,
            )
        }
    };
    let report = file_ops::maps::create_with_report(host, &target, &doc, &scripts, dry_run)
        .map_err(|e| refusal(&e, &target))?;
    let scripts: Vec<_> = scripts.iter().map(|(path, _)| path).collect();
    Ok((
        label,
        json!({
            "path":target, "command":command.id(), "scripts":scripts,
            "created_scripts":report.created_scripts, "reused_scripts":report.reused_scripts
        }),
    ))
}

fn defaults() -> (ComponentRegistry, PrefabRegistry) {
    let mut registry = ComponentRegistry::with_engine_defaults();
    let mut prefabs = PrefabRegistry::new();
    starter::register_starter_pack(&mut registry, &mut prefabs);
    (registry, prefabs)
}
