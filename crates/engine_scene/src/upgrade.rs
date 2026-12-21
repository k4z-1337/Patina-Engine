//! The project formats `engine_scene` owns, registered with [`engine_upgrade`]: the project
//! manifest, scenes and prefabs.
//!
//! Hosts build one registry with [`project_registry`]. A format another crate owns joins by
//! implementing [`engine_upgrade::Format`] in that crate and being registered beside these;
//! nothing in this module or in `engine_upgrade` changes for it.

use crate::document::space::Owner;
use crate::document::{PREFAB_SCHEMA_VERSION, PrefabDocument, SCENE_SCHEMA_VERSION, SceneDocument};
use crate::metadata::{GAME_PROJECTION, read_game_projection};
use crate::{ComponentRegistry, PrefabRegistry, SceneSdkError};
use engine_upgrade::{
    Comparison, Format, FormatInfo, Issue, Registry, RegistryError, Step, StepContext, StepNotes,
    pretty_json, version_field,
};
use serde_json::{Value, json};

/// The project manifest file, at the project root.
pub const MANIFEST_PATH: &str = "patina.project.json";
/// The project manifest version this build writes. Version 0 is every manifest without a
/// `format_version`, and a Preview 1 project with no manifest at all.
pub const MANIFEST_FORMAT_VERSION: u32 = 1;
/// The map Preview 1's Meadowbrook starter opens, which Studio still opens first.
const PREVIEW_DEFAULT_SCENE: &str = "scenes/meadowbrook.scene.json";

/// Every format `engine_scene` owns, added to `registry`; maps are judged against the engine's
/// own components.
pub fn register(registry: &mut Registry) -> Result<(), RegistryError> {
    register_with(registry, ComponentRegistry::with_engine_defaults)
}

/// [`register`], judging maps against the components `components` builds (a host adds its own,
/// such as scripted behaviors), so the report can point at map data this build refuses.
pub fn register_with(
    registry: &mut Registry,
    components: fn() -> ComponentRegistry,
) -> Result<(), RegistryError> {
    registry.register(Box::new(ManifestFormat))?;
    registry.register(Box::new(SceneFormat { components }))?;
    registry.register(Box::new(PrefabFormat))
}

/// The formats `engine_scene` owns: manifest, maps and prefabs. Studio and the MCP server use
/// `engine_sprite::upgrade::project_registry()`, which adds the sprite formats to these.
pub fn project_registry() -> Result<Registry, RegistryError> {
    project_registry_with(ComponentRegistry::with_engine_defaults)
}

/// [`project_registry`], judging maps against the components `components` builds.
pub fn project_registry_with(
    components: fn() -> ComponentRegistry,
) -> Result<Registry, RegistryError> {
    let mut registry = Registry::new();
    register_with(&mut registry, components)?;
    Ok(registry)
}

/// `patina.project.json`.
pub struct ManifestFormat;

impl Format for ManifestFormat {
    fn info(&self) -> FormatInfo {
        FormatInfo {
            id: "patina.project",
            name: "Project manifest",
            current: MANIFEST_FORMAT_VERSION,
        }
    }
    fn owns(&self, path: &str) -> bool {
        path == MANIFEST_PATH
    }
    fn required_path(&self) -> Option<&'static str> {
        Some(MANIFEST_PATH)
    }
    fn version_of(&self, doc: &Value) -> Result<u32, String> {
        if !doc.is_object() {
            return Err("The project manifest is not a JSON object.".into());
        }
        version_field(doc, "format_version", 0)
    }
    fn set_version(&self, doc: &mut Value, version: u32) {
        if let Some(obj) = doc.as_object_mut() {
            obj.insert("format_version".into(), json!(version));
        }
    }
    fn steps(&self) -> Vec<Step> {
        vec![Step {
            from: 0,
            summary: "Record the project format version, keeping how older Patina opened the project.",
            apply: manifest_v0_to_v1,
        }]
    }
    fn finish(&self, doc: Value) -> Result<String, String> {
        check_manifest(&doc)?;
        pretty_json(&doc)
    }
}

/// Checks a manifest's known keys have the types this build reads.
fn check_manifest(doc: &Value) -> Result<(), String> {
    let obj = doc
        .as_object()
        .ok_or("The project manifest is not a JSON object.")?;
    for key in ["name", "default_scene"] {
        if obj.get(key).is_some_and(|v| !v.is_string() && !v.is_null()) {
            return Err(format!("`{key}` must be text."));
        }
    }
    if obj
        .get("include_sample_assets")
        .is_some_and(|v| !v.is_boolean())
    {
        return Err("`include_sample_assets` must be true or false.".into());
    }
    Ok(())
}

/// The map Studio opens in a project without a manifest scene: Preview's Meadowbrook map, else
/// the first `*.scene.json` directly inside a top-level `maps` or `scenes` folder (any case),
/// folders and files in sorted order. Also returns how many maps were candidates.
pub fn fallback_scene(files: &[String]) -> (Option<String>, usize) {
    let mut dirs: Vec<&str> = files
        .iter()
        .filter_map(|f| f.split_once('/').map(|(d, _)| d))
        .filter(|d| matches!(d.to_ascii_lowercase().as_str(), "maps" | "scenes"))
        .collect();
    dirs.sort_unstable();
    dirs.dedup();
    let candidates: Vec<&String> = dirs
        .iter()
        .flat_map(|d| {
            let mut in_dir: Vec<&String> = files
                .iter()
                .filter(|f| {
                    f.strip_prefix(*d)
                        .and_then(|r| r.strip_prefix('/'))
                        .is_some_and(|name| {
                            !name.contains('/') && crate::project_path::has_scene_json_suffix(name)
                        })
                })
                .collect();
            in_dir.sort();
            in_dir
        })
        .collect();
    let count = candidates.len();
    if files.iter().any(|f| f == PREVIEW_DEFAULT_SCENE) {
        return (Some(PREVIEW_DEFAULT_SCENE.to_owned()), count.max(1));
    }
    (candidates.first().map(|s| (*s).clone()), count)
}

fn manifest_v0_to_v1(doc: &mut Value, ctx: &StepContext<'_>) -> Result<StepNotes, String> {
    let created = doc.as_object().is_some_and(serde_json::Map::is_empty)
        && !ctx.project_files.iter().any(|f| f == MANIFEST_PATH);
    let obj = doc
        .as_object_mut()
        .ok_or("The project manifest is not a JSON object.")?;
    let mut notes = StepNotes::default();
    if created {
        notes.changes.push(
            "Created patina.project.json: projects made with Preview 1 have none.".to_owned(),
        );
    }
    if !obj.contains_key("include_sample_assets") {
        obj.insert("include_sample_assets".into(), json!(true));
        notes.changes.push(
            "Kept the built-in sample catalog older projects show (include_sample_assets: true)."
                .to_owned(),
        );
    }
    if obj.get("default_scene").is_none_or(Value::is_null) {
        match fallback_scene(ctx.project_files) {
            (Some(scene), count) => {
                notes.changes.push(format!(
                    "Recorded {scene} as the default map, the one Patina already opened first."
                ));
                if count > 1 {
                    notes.warnings.push(format!(
                        "The project has {count} maps; change default_scene in patina.project.json to open another first."
                    ));
                }
                obj.insert("default_scene".into(), json!(scene));
            }
            (None, _) => notes.warnings.push(
                "No map was found under maps/ or scenes/, so no default map was recorded. The MCP server needs --scene until default_scene is set."
                    .to_owned(),
            ),
        }
    }
    Ok(notes)
}

/// Check conflicts on the original source, before an older step could change another
/// component. Preserve the specific refusal in the report. Invalid and future versions
/// are still classified by the orchestrator, just like the other project formats.
fn decode_document(owner: Owner, bytes: &[u8]) -> Result<Value, Issue> {
    let invalid = |message| {
        Issue::new(
            "upgrade.not_json",
            format!("The file is not valid JSON: {message}."),
            "Fix the file (or restore it from a backup), then inspect again.",
        )
    };
    let text = std::str::from_utf8(bytes).map_err(|e| invalid(e.to_string()))?;
    let mut doc = owner.raw(text).map_err(|e| invalid(e.to_string()))?;
    if let Ok(version) = owner.version(&doc)
        && version <= owner.current()
        && let Err(error) = owner.check_source(version, &mut doc, text)
    {
        return Err(match error {
            SceneSdkError::Space(detail) => Issue {
                code: detail.code,
                message: detail.to_string(),
                hint: detail.hint.into(),
                path: Some(detail.path),
                comparison: Some(Box::new(Comparison {
                    expected: detail.expected.into(),
                    got: detail.got.to_string(),
                })),
            },
            other => invalid(other.to_string()),
        });
    }
    Ok(doc)
}

/// `*.scene.json` maps, judged against the components `components` builds.
pub struct SceneFormat {
    components: fn() -> ComponentRegistry,
}

impl Format for SceneFormat {
    fn info(&self) -> FormatInfo {
        FormatInfo {
            id: "patina.scene",
            name: "Map",
            current: SCENE_SCHEMA_VERSION,
        }
    }
    /// Any case, as Studio's project scan lists maps.
    fn owns(&self, path: &str) -> bool {
        crate::project_path::has_scene_json_suffix(path)
    }
    fn decode(&self, _: &str, bytes: &[u8]) -> Result<Value, Issue> {
        decode_document(Owner::Scene, bytes)
    }
    /// A map without `schema_version` reads as version 1, as the map reader has always read it.
    fn version_of(&self, doc: &Value) -> Result<u32, String> {
        let version = Owner::Scene.version(doc)?;
        // The orchestrator does not call finish on current files. Check the projection
        // here too so a malformed value blocks the plan before any file is rewritten.
        if version == SCENE_SCHEMA_VERSION {
            Owner::Scene
                .check_raw(version, doc)
                .map_err(|e| e.to_string())?;
            check_projection(doc, version)?;
        }
        Ok(version)
    }
    fn set_version(&self, doc: &mut Value, version: u32) {
        if let Some(obj) = doc.as_object_mut() {
            obj.insert("schema_version".into(), json!(version));
        }
    }
    fn steps(&self) -> Vec<Step> {
        vec![
            Step {
                from: 0,
                summary: "Version 0 maps have version 1's layout; only the version changes.",
                apply: scene_v0_to_v1,
            },
            Step {
                from: 1,
                summary: "Keep each tile surface filter bound to its own entity, including prefab overrides.",
                apply: scene_v1_to_v2,
            },
            Step {
                from: 2,
                summary: "Keep the orthogonal game projection and every map coordinate.",
                apply: scene_v2_to_v3,
            },
            Step {
                from: 3,
                summary: "Keep the scene in 2D, including its projection and prefab links.",
                apply: scene_v3_to_v4,
            },
        ]
    }
    /// Asset paths with `\\` between folders: this build refuses the map until they change, and
    /// "Use / in asset paths" changes them without a new map version.
    fn advise(&self, doc: &Value) -> Vec<String> {
        let Some(map) = serde_json::to_string(doc)
            .ok()
            .and_then(|t| SceneDocument::from_json(&t).ok())
        else {
            return Vec::new();
        };
        let plan = crate::asset_paths::plan(&map, &(self.components)(), &PrefabRegistry::new());
        let mut out = Vec::new();
        if !plan.fixes.is_empty() {
            out.push(format!(
                "{} asset path(s) use `\\` between folders, so this build refuses the map in Play \
                 and export. Open the map and choose \"{label}\" on the problem in Studio's \
                 Problems list, or apply {{\"op\": \"asset_paths.use_slash\"}} with MCP's \
                 transaction_apply. The path fix itself leaves the map version unchanged.",
                plan.fixes.len(),
                label = crate::asset_paths::LABEL,
            ));
        }
        if !plan.left.is_empty() {
            out.push(format!(
                "{} asset path(s) use `\\` and are still refused with `/`, so the fix leaves \
                 them: {}. Change them by hand.",
                plan.left.len(),
                crate::asset_paths::describe_left(&plan.left)
            ));
        }
        out
    }
    /// The text a map save writes, after the map reader accepts it.
    fn finish(&self, doc: Value) -> Result<String, String> {
        let text = serde_json::to_string(&doc).map_err(|e| e.to_string())?;
        SceneDocument::from_json(&text)
            .and_then(|d| d.to_json_pretty())
            .map_err(|e| e.to_string())
    }
}

/// The map step from version 0 to 1. The map reader reads a version 0 map the same way when it
/// opens one without upgrading the file.
fn scene_v0_to_v1(_doc: &mut Value, _: &StepContext<'_>) -> Result<StepNotes, String> {
    Ok(StepNotes::change("Marked the map as version 1."))
}

// The upgrade must work even in builds without material rendering.
pub(crate) const TILE_FILTER: &str = "engine.tile_surface_filter";

/// Shared by the in-memory readers and the reviewed upgrade. Patch only the missing field,
/// leaving sparse overrides sparse and preserving all other keys.
pub(crate) fn add_tile_target(
    filter: Option<&mut Value>,
    owner: impl std::fmt::Display,
) -> Result<bool, SceneSdkError> {
    let Some(filter) = filter else {
        return Ok(false);
    };
    let fields = filter
        .as_object_mut()
        .ok_or_else(|| SceneSdkError::ValidationFailed {
            component: TILE_FILTER.into(),
            field: "<root>".into(),
            reason: format!(
                "{owner} has a non-object tile filter. Restore the filter or remove it."
            ),
        })?;
    if let Some(target) = fields.get("target") {
        // Version 1 has no target field. Never silently activate a hand-written map
        // binding or overwrite an extension of the same name during the upgrade.
        if target != "entity" {
            return Err(SceneSdkError::ValidationFailed {
                component: TILE_FILTER.into(),
                field: "target".into(),
                reason: format!(
                    "{owner} has target {target}. Older filters only support `entity`. Move the conflicting key aside and upgrade before choosing a target."
                ),
            });
        }
        return Ok(false);
    }
    fields.insert("target".into(), json!("entity"));
    Ok(true)
}

fn scene_v1_to_v2(doc: &mut Value, _: &StepContext<'_>) -> Result<StepNotes, String> {
    let mut notes = StepNotes::default();
    if let Some(entities) = doc.get_mut("entities").and_then(Value::as_object_mut) {
        for (id, record) in entities {
            let filter = record
                .get_mut("components")
                .and_then(|c| c.get_mut(TILE_FILTER));
            if add_tile_target(filter, format_args!("Entity {id}")).map_err(|e| e.to_string())? {
                notes.changes.push(format!(
                    "Set the tile surface filter target on entity {id} to `entity`."
                ));
            }
        }
    }
    Ok(notes)
}

fn check_projection(doc: &Value, version: u32) -> Result<(), String> {
    let value = doc
        .get("properties")
        .and_then(|p| p.get(GAME_PROJECTION.name));
    read_game_projection(version, value)
        .map(|_| ())
        .map_err(|e| e.to_string())
}

fn scene_v2_to_v3(doc: &mut Value, _: &StepContext<'_>) -> Result<StepNotes, String> {
    check_projection(doc, 2)?;
    // The absence of the property already means orthogonal. Leave custom fields untouched.
    Ok(StepNotes::change(
        "Kept top-down play. The default game_projection is `orthogonal`.",
    ))
}

fn scene_v3_to_v4(doc: &mut Value, _: &StepContext<'_>) -> Result<StepNotes, String> {
    Owner::Scene.check_raw(3, doc).map_err(|e| e.to_string())?;
    check_projection(doc, 3)?;
    Ok(StepNotes::change(
        "Kept 2D space without adding any fields.",
    ))
}

fn prefab_v2_to_v3(doc: &mut Value, _: &StepContext<'_>) -> Result<StepNotes, String> {
    Owner::Prefab.check_raw(2, doc).map_err(|e| e.to_string())?;
    Ok(StepNotes::change("Kept 2D space and all prefab defaults."))
}

fn prefab_v1_to_v2(doc: &mut Value, _: &StepContext<'_>) -> Result<StepNotes, String> {
    let filter = doc
        .get_mut("components")
        .and_then(|c| c.get_mut(TILE_FILTER));
    if add_tile_target(filter, "The prefab").map_err(|e| e.to_string())? {
        Ok(StepNotes::change(
            "Set the prefab's tile surface filter target to `entity`.",
        ))
    } else {
        Ok(StepNotes::default())
    }
}

/// `*.prefab.json` files in a top-level `prefabs` folder (any case).
pub struct PrefabFormat;

impl Format for PrefabFormat {
    fn info(&self) -> FormatInfo {
        FormatInfo {
            id: "patina.prefab",
            name: "Prefab",
            current: PREFAB_SCHEMA_VERSION,
        }
    }
    fn owns(&self, path: &str) -> bool {
        path.split_once('/').is_some_and(|(top, _)| {
            top.eq_ignore_ascii_case("prefabs")
                && path.to_ascii_lowercase().ends_with(".prefab.json")
        })
    }
    fn decode(&self, _: &str, bytes: &[u8]) -> Result<Value, Issue> {
        decode_document(Owner::Prefab, bytes)
    }
    fn version_of(&self, doc: &Value) -> Result<u32, String> {
        let version = Owner::Prefab.version(doc)?;
        if version == PREFAB_SCHEMA_VERSION {
            Owner::Prefab
                .check_raw(version, doc)
                .map_err(|e| e.to_string())?;
        }
        Ok(version)
    }
    fn set_version(&self, doc: &mut Value, version: u32) {
        if let Some(obj) = doc.as_object_mut() {
            obj.insert("schema_version".into(), json!(version));
        }
    }
    fn steps(&self) -> Vec<Step> {
        vec![
            Step {
                from: 0,
                summary: "Version 0 prefabs have version 1's layout; only the version changes.",
                apply: |_, _| Ok(StepNotes::change("Marked the prefab as version 1.")),
            },
            Step {
                from: 1,
                summary: "Keep a prefab's tile surface filter bound to its own entity.",
                apply: prefab_v1_to_v2,
            },
            Step {
                from: 2,
                summary: "Keep the prefab in 2D, including sparse component defaults.",
                apply: prefab_v2_to_v3,
            },
        ]
    }
    /// The text a prefab save writes, after the prefab reader accepts it.
    fn finish(&self, doc: Value) -> Result<String, String> {
        let text = serde_json::to_string(&doc).map_err(|e| e.to_string())?;
        PrefabDocument::from_json(&text)
            .and_then(|d| d.to_json_pretty())
            .map_err(|e| e.to_string())
    }
}
