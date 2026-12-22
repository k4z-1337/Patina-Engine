//! Shared 3D Play, `game_frame`, `debug_session`, validation, and future 3D Export preflight.
//!
//! Resolves a 3D [`SceneDocument`] against [`ComponentRegistry`] and [`PrefabRegistry`] into the
//! exact exported `scene.json` shape (`{"scene", "manifest": {"files", "bundles": {}}, "scripts": {}}`),
//! enforces the 3D camera/light rule (`no_active_camera` is a refusal; `no_active_light` is a
//! warning), validates portable `.glb` paths and `.glb` contents with [`engine_mesh`] (`glb_inspect`
//! parity), and computes the canonical 32-byte `"world3d/1"` content identity via
//! [`engine_core::digest::play_identity`].
#![warn(
    clippy::cast_possible_truncation,
    clippy::cast_possible_wrap,
    clippy::cast_sign_loss,
    clippy::cast_precision_loss,
    clippy::cast_lossless
)]

use std::collections::BTreeMap;
use std::io::Read as _;
use std::path::Path;

use engine_core::digest::{
    CONTENT_IDENTITY_PATH, CONTENT_STARTER_ATLAS, MAX_CONTENT_GLB_BYTES, MAX_CONTENT_SCENE_BYTES,
    identity_bytes, play_identity, sha256_hex,
};
use engine_mesh::{
    AuthoredMesh3d, AuthoredMeshSource3d, MeshRequest3d,
    gltf_loader::{GlbInspectFailure, check_glb_file_bytes},
};
use serde::Serialize;
use serde_json::json;

use crate::document::Space;
use crate::preview::{PreviewSession, ProblemFinding, ProblemSeverity, ValidationProblem};
use crate::project_path::{confined_join, portable_asset_path, validate_rel};
use crate::render3d::{has_active_light_3d, select_active_camera_3d};
use crate::{ComponentRegistry, PrefabRegistry, SceneDocument, SceneEntityId, SceneSdkError};

/// Stable problem and refusal code when a 3D scene has no active, visible `engine.camera3d`.
pub const NO_ACTIVE_CAMERA_3D: &str = "no_active_camera";
/// Stable problem and warning code when a 3D scene has no active, visible `engine.light3d`.
pub const NO_ACTIVE_LIGHT_3D: &str = "no_active_light";

/// Non-blocking warning emitted when starting 3D Play or validating a 3D map.
#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
pub struct Play3dWarning {
    pub code: &'static str,
    pub path: String,
    pub message: String,
    pub hint: &'static str,
}

impl Play3dWarning {
    /// Standard warning when no active, visible `engine.light3d` illuminates the 3D map.
    #[must_use]
    pub fn no_active_light() -> Self {
        Self {
            code: NO_ACTIVE_LIGHT_3D,
            path: "scene/entities".to_owned(),
            message: "3D scene has no active, visible engine.light3d; meshes will render with ambient sky lighting only.".to_owned(),
            hint: "Add an entity with engine.light3d (intensity > 0 and visible) to light 3D meshes.",
        }
    }
}

/// Structured, agent-actionable refusal emitted when 3D Play, `game_frame`, `debug_session`, or
/// 3D preflight rejects a 3D scene.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, thiserror::Error)]
#[error("{code} at {path}: {message} {hint}")]
pub struct Play3dRefusal {
    pub code: &'static str,
    pub path: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub entity: Option<SceneEntityId>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub asset: Option<String>,
    pub expected: String,
    pub got: String,
    pub message: String,
    pub hint: String,
}

impl Play3dRefusal {
    /// Standard refusal when no active, visible `engine.camera3d` exists in the 3D map.
    #[must_use]
    pub fn no_active_camera() -> Self {
        Self {
            code: NO_ACTIVE_CAMERA_3D,
            path: "scene/entities".to_owned(),
            entity: None,
            asset: None,
            expected: "at least one active, visible engine.camera3d entity".to_owned(),
            got: "none".to_owned(),
            message: "3D scene has no active, visible engine.camera3d.".to_owned(),
            hint: "Add an entity with engine.camera3d (active: true) and visible engine.visibility before starting 3D Play.".to_owned(),
        }
    }

    /// Converts this structured refusal into a [`SceneSdkError`] for callers whose signature
    /// returns `Result<_, SceneSdkError>`.
    #[must_use]
    pub fn into_scene_sdk_error(self) -> SceneSdkError {
        let component = if self.code == NO_ACTIVE_CAMERA_3D {
            "engine.camera3d"
        } else {
            "engine.mesh3d"
        };
        SceneSdkError::ValidationFailed {
            component: component.to_owned(),
            field: self.path,
            reason: format!("{} — {} {}", self.code, self.message, self.hint),
        }
    }
}

/// Failure starting or preflighting a 3D scene, preserving typed [`SceneSdkError`] field/space
/// refusals alongside structured [`Play3dRefusal`] camera/asset/content refusals.
#[derive(Debug, thiserror::Error)]
pub enum Play3dInitError {
    #[error(transparent)]
    Sdk(#[from] SceneSdkError),
    #[error(transparent)]
    Refusal(Box<Play3dRefusal>),
}

impl From<Play3dRefusal> for Play3dInitError {
    fn from(r: Play3dRefusal) -> Self {
        Self::Refusal(Box::new(r))
    }
}

impl Play3dInitError {
    /// Converts into [`SceneSdkError`] while preserving existing `SceneSdkError` variants intact.
    #[must_use]
    pub fn into_scene_sdk_error(self) -> SceneSdkError {
        match self {
            Self::Sdk(err) => err,
            Self::Refusal(r) => r.into_scene_sdk_error(),
        }
    }
}

/// Fully resolved, validated, and content-hashed 3D scene ready for 60 Hz stepping and rendering.
pub struct ResolvedPlayScene3d {
    /// Resolved 3D [`SceneDocument`] (`prefab` flattened, `extra` stripped).
    pub resolved_doc: SceneDocument,
    /// Exact UTF-8 bytes of `{"scene", "manifest": {"files", "bundles": {}}, "scripts": {}}`.
    pub payload_bytes: Vec<u8>,
    /// Lowercase 64-hex SHA-256 of `payload_bytes`.
    pub scene_sha256: String,
    /// Sorted unique project-relative `.glb` paths referenced by `source == "glb"` meshes.
    pub glb_paths: Vec<String>,
    /// Frozen `.glb` file bytes keyed by project-relative path (identical to the bytes hashed).
    pub glb_bytes: BTreeMap<String, Vec<u8>>,
    /// Lowercase 64-hex SHA-256 of each entry in `glb_bytes`.
    pub glb_sha256: BTreeMap<String, String>,
    /// Lowercase 64-hex play content identity from [`engine_core::digest::play_identity`].
    pub content_sha256: String,
    /// Raw 32-byte play content identity fed to [`crate::world_digest_3d`].
    pub content_identity: [u8; 32],
    /// Instantiated [`PreviewSession`] with initial 60 Hz linear motions bound and hierarchy propagated.
    pub preview: PreviewSession,
    /// Non-blocking 3D Play warnings (e.g. [`NO_ACTIVE_LIGHT_3D`]).
    pub warnings: Vec<Play3dWarning>,
}

/// GPU-free check of the 3D camera/light rule on an instantiated [`engine_core::World`] whose
/// hierarchy and visibility have already been propagated.
pub fn check_cameras_and_lights_3d(
    world: &engine_core::World,
) -> Result<Vec<Play3dWarning>, Play3dRefusal> {
    if select_active_camera_3d(world).is_none() {
        return Err(Play3dRefusal::no_active_camera());
    }
    let mut warnings = Vec::new();
    if !has_active_light_3d(world) {
        warnings.push(Play3dWarning::no_active_light());
    }
    Ok(warnings)
}

/// Appends [`NO_ACTIVE_CAMERA_3D`] (Error) and [`NO_ACTIVE_LIGHT_3D`] (Warning) to `out` for a
/// 3D [`SceneDocument`], needing neither a GPU nor a project folder on disk.
///
/// If `out` already contains structural/component errors from [`crate::validate_scene`] that
/// prevented `doc` from instantiating cleanly, no duplicate error is added.
pub fn camera_and_light_problems_3d(
    doc: &SceneDocument,
    registry: &ComponentRegistry,
    prefabs: &PrefabRegistry,
    out: &mut Vec<ValidationProblem>,
) {
    if !doc.space().is_ok_and(|s| s == Space::ThreeD) {
        return;
    }
    if out.iter().any(|p| p.severity == ProblemSeverity::Error) {
        // Component / prefab errors on the map may themselves be why a camera or light could not
        // attach; inspect what did instantiate on a best-effort scratch world only when clean.
    }
    let mut world = engine_core::World::new();
    let Ok(_) = doc.instantiate(&mut world, registry, prefabs) else {
        return;
    };
    if select_active_camera_3d(&world).is_none() {
        let r = Play3dRefusal::no_active_camera();
        out.push(ValidationProblem {
            severity: ProblemSeverity::Error,
            entity: None,
            code: Some(NO_ACTIVE_CAMERA_3D),
            message: format!("{} {}", r.message, r.hint),
            finding: Some(ProblemFinding {
                code: r.code.to_owned(),
                path: r.path,
                expected: r.expected,
                got: r.got,
                hint: r.hint,
            }),
            asset_ref: None,
            diagnostic: None,
            asset_kind: None,
            parameter: None,
            material: None,
            size: None,
        });
    }
    if !has_active_light_3d(&world) {
        let w = Play3dWarning::no_active_light();
        out.push(ValidationProblem {
            severity: ProblemSeverity::Warning,
            entity: None,
            code: Some(NO_ACTIVE_LIGHT_3D),
            message: format!("{} {}", w.message, w.hint),
            finding: Some(ProblemFinding {
                code: w.code.to_owned(),
                path: w.path,
                expected: "at least one active, visible engine.light3d entity".to_owned(),
                got: "none".to_owned(),
                hint: w.hint.to_owned(),
            }),
            asset_ref: None,
            diagnostic: None,
            asset_kind: None,
            parameter: None,
            material: None,
            size: None,
        });
    }
}

fn collision_key(path: &str) -> String {
    if path.is_ascii() {
        return path.to_ascii_lowercase();
    }
    fn single(original: char, mut mapping: impl Iterator<Item = char>) -> char {
        match (mapping.next(), mapping.next()) {
            (Some(mapped), None) => mapped,
            _ => original,
        }
    }
    path.chars()
        .map(|c| {
            let upper = single(c, c.to_uppercase());
            single(upper, upper.to_lowercase())
        })
        .collect()
}

fn overlaps(a: &str, b: &str) -> bool {
    a == b || a.strip_prefix(b).is_some_and(|tail| tail.starts_with('/'))
}

fn validate_portable_glb_path(entity: SceneEntityId, rel_path: &str) -> Result<(), Play3dRefusal> {
    let field_path = format!("scene/entities/{}/components/engine.mesh3d/glb", entity.0);
    if let Err(reason) = validate_rel(rel_path) {
        return Err(Play3dRefusal {
            code: "path_outside_project",
            path: field_path,
            entity: Some(entity),
            asset: Some(rel_path.to_owned()),
            expected: "a confined project-relative .glb file path".to_owned(),
            got: rel_path.to_owned(),
            message: reason,
            hint: "Use a relative path inside the project folder (for example, `models/prop.glb`) with `/` separators and no `..` segments.".to_owned(),
        });
    }
    if !portable_asset_path(rel_path) {
        return Err(Play3dRefusal {
            code: "invalid_glb_path",
            path: field_path,
            entity: Some(entity),
            asset: Some(rel_path.to_owned()),
            expected: "a portable project-relative .glb path without `?`, `#`, `%`, `:`, `\\` or control characters".to_owned(),
            got: rel_path.to_owned(),
            message: format!("`{rel_path}` contains characters that exported games and web servers cannot load portably."),
            hint: "Rename the .glb file to remove `?`, `#`, or `%` and update engine.mesh3d.glb.".to_owned(),
        });
    }
    let has_glb_ext = Path::new(rel_path)
        .extension()
        .and_then(|e| e.to_str())
        .is_some_and(|e| e.eq_ignore_ascii_case("glb"));
    if !has_glb_ext {
        return Err(Play3dRefusal {
            code: "not_a_glb_file",
            path: field_path,
            entity: Some(entity),
            asset: Some(rel_path.to_owned()),
            expected: "a `.glb` file extension".to_owned(),
            got: rel_path.to_owned(),
            message: format!("`{rel_path}` does not end in `.glb`."),
            hint: "Pack the model into a self-contained binary glTF 2.0 `.glb` file.".to_owned(),
        });
    }
    let key = collision_key(rel_path);
    for reserved in ["scene.json", CONTENT_IDENTITY_PATH, CONTENT_STARTER_ATLAS] {
        if overlaps(&key, reserved) || overlaps(reserved, &key) {
            return Err(Play3dRefusal {
                code: "export_reserved_path",
                path: field_path,
                entity: Some(entity),
                asset: Some(rel_path.to_owned()),
                expected: "a distinct project .glb path not reserved by the player".to_owned(),
                got: rel_path.to_owned(),
                message: format!("`{rel_path}` collides with reserved player path `{reserved}`."),
                hint: "Rename the .glb source file and update its engine.mesh3d.glb reference."
                    .to_owned(),
            });
        }
    }
    Ok(())
}

/// Confined, regular-file, bounded (`MAX_CONTENT_GLB_BYTES` = 160 MiB) `.glb` reader shared by
/// Studio Play, `game_frame`, and MCP `debug_session`.
pub fn read_confined_project_glb_bytes_3d(
    project_root: Option<&Path>,
    entity: SceneEntityId,
    rel_path: &str,
) -> Result<Vec<u8>, Play3dRefusal> {
    validate_portable_glb_path(entity, rel_path)?;
    let field_path = format!("scene/entities/{}/components/engine.mesh3d/glb", entity.0);
    let Some(root) = project_root else {
        return Err(Play3dRefusal {
            code: "glb_not_found",
            path: field_path,
            entity: Some(entity),
            asset: Some(rel_path.to_owned()),
            expected: "an open project directory containing the referenced .glb file".to_owned(),
            got: "no project directory".to_owned(),
            message: format!("Cannot load `{rel_path}` because the scene is not inside an open project folder."),
            hint: "Open the project folder or save the scene inside the project before referencing .glb files.".to_owned(),
        });
    };
    let full_path = confined_join(root, rel_path).map_err(|reason| Play3dRefusal {
        code: "path_outside_project",
        path: field_path.clone(),
        entity: Some(entity),
        asset: Some(rel_path.to_owned()),
        expected: "a confined project-relative .glb file path".to_owned(),
        got: rel_path.to_owned(),
        message: reason,
        hint: "Keep all .glb files inside the project folder without symlink escapes.".to_owned(),
    })?;
    let symlink_meta = std::fs::symlink_metadata(&full_path).map_err(|err| {
        if err.kind() == std::io::ErrorKind::NotFound {
            Play3dRefusal {
                code: "glb_not_found",
                path: field_path.clone(),
                entity: Some(entity),
                asset: Some(rel_path.to_owned()),
                expected: "an existing project-relative .glb file".to_owned(),
                got: "missing".to_owned(),
                message: format!("`.glb` file `{rel_path}` was not found in the project."),
                hint: "Place the .glb file inside the project or update engine.mesh3d.glb."
                    .to_owned(),
            }
        } else {
            Play3dRefusal {
                code: "glb_unreadable",
                path: field_path.clone(),
                entity: Some(entity),
                asset: Some(rel_path.to_owned()),
                expected: "a readable regular .glb file".to_owned(),
                got: err.to_string(),
                message: format!(" could not stat `{rel_path}`: {err}"),
                hint: "Check file permissions on the .glb asset.".to_owned(),
            }
        }
    })?;
    if !symlink_meta.file_type().is_file() {
        let kind = if symlink_meta.file_type().is_symlink() {
            "symlink"
        } else if symlink_meta.file_type().is_dir() {
            "directory"
        } else {
            "special file"
        };
        return Err(Play3dRefusal {
            code: "glb_not_regular_file",
            path: field_path,
            entity: Some(entity),
            asset: Some(rel_path.to_owned()),
            expected: "a regular file (not a directory, symlink, FIFO, or device)".to_owned(),
            got: kind.to_owned(),
            message: format!("`{rel_path}` is a {kind}, not a regular .glb file."),
            hint: "Copy a regular .glb file directly into the project directory.".to_owned(),
        });
    }
    if let Err(err) = check_glb_file_bytes(symlink_meta.len()) {
        let fail = GlbInspectFailure::from_gltf_error(&err);
        return Err(Play3dRefusal {
            code: fail.code,
            path: field_path,
            entity: Some(entity),
            asset: Some(rel_path.to_owned()),
            expected: fail.expected.into_string(),
            got: fail.got.into_string(),
            message: fail.message.into_string(),
            hint: fail.hint.to_owned(),
        });
    }
    let file = std::fs::File::open(&full_path).map_err(|err| Play3dRefusal {
        code: "glb_unreadable",
        path: field_path.clone(),
        entity: Some(entity),
        asset: Some(rel_path.to_owned()),
        expected: "a readable regular .glb file".to_owned(),
        got: err.to_string(),
        message: format!("Failed to open `{rel_path}`: {err}"),
        hint: "Check file permissions and ensure the file is not locked.".to_owned(),
    })?;
    let open_meta = file.metadata().map_err(|err| Play3dRefusal {
        code: "glb_unreadable",
        path: field_path.clone(),
        entity: Some(entity),
        asset: Some(rel_path.to_owned()),
        expected: "readable file metadata".to_owned(),
        got: err.to_string(),
        message: format!("Failed to read metadata for `{rel_path}`: {err}"),
        hint: "Check file permissions on the .glb asset.".to_owned(),
    })?;
    if !open_meta.file_type().is_file() {
        return Err(Play3dRefusal {
            code: "glb_not_regular_file",
            path: field_path,
            entity: Some(entity),
            asset: Some(rel_path.to_owned()),
            expected: "a regular file".to_owned(),
            got: "non-regular file".to_owned(),
            message: format!("Opened `{rel_path}` is not a regular file."),
            hint: "Replace the path with a regular .glb file inside the project.".to_owned(),
        });
    }
    let cap_plus_one = MAX_CONTENT_GLB_BYTES.saturating_add(1);
    let initial_cap = usize::try_from(open_meta.len().min(MAX_CONTENT_GLB_BYTES)).unwrap_or(0);
    let mut bytes = Vec::with_capacity(initial_cap);
    file.take(cap_plus_one)
        .read_to_end(&mut bytes)
        .map_err(|err| Play3dRefusal {
            code: "glb_unreadable",
            path: field_path.clone(),
            entity: Some(entity),
            asset: Some(rel_path.to_owned()),
            expected: "complete .glb byte stream".to_owned(),
            got: err.to_string(),
            message: format!("Failed reading `{rel_path}`: {err}"),
            hint: "Verify the .glb file on disk is intact and readable.".to_owned(),
        })?;
    let actual_len = u64::try_from(bytes.len()).unwrap_or(u64::MAX);
    if let Err(err) = check_glb_file_bytes(actual_len) {
        let fail = GlbInspectFailure::from_gltf_error(&err);
        return Err(Play3dRefusal {
            code: fail.code,
            path: field_path,
            entity: Some(entity),
            asset: Some(rel_path.to_owned()),
            expected: fail.expected.into_string(),
            got: fail.got.into_string(),
            message: fail.message.into_string(),
            hint: fail.hint.to_owned(),
        });
    }
    Ok(bytes)
}

/// Resolves, validates, and hashes a 3D [`SceneDocument`] for Play, `game_frame`, `debug_session`,
/// or future 3D Export using confined filesystem `.glb` reads under `project_root`.
pub fn prepare_play_scene_3d(
    doc: &SceneDocument,
    registry: &ComponentRegistry,
    prefabs: &PrefabRegistry,
    project_root: Option<&Path>,
) -> Result<ResolvedPlayScene3d, Play3dInitError> {
    prepare_play_scene_3d_with(doc, registry, prefabs, |entity, rel_path| {
        read_confined_project_glb_bytes_3d(project_root, entity, rel_path)
    })
}

/// Portable, filesystem-agnostic core of [`prepare_play_scene_3d`]: resolves prefabs into the
/// exported `scene.json` shape, checks the 3D camera/light rule, validates `.glb` paths, models,
/// and whole-scene mesh limits, and computes the canonical 32-byte `"world3d/1"` content identity.
pub fn prepare_play_scene_3d_with(
    doc: &SceneDocument,
    registry: &ComponentRegistry,
    prefabs: &PrefabRegistry,
    mut read_glb: impl FnMut(SceneEntityId, &str) -> Result<Vec<u8>, Play3dRefusal>,
) -> Result<ResolvedPlayScene3d, Play3dInitError> {
    let space = doc.space()?;
    if space != Space::ThreeD {
        return Err(SceneSdkError::ValidationFailed {
            component: "scene.properties".to_owned(),
            field: "/properties/space".to_owned(),
            reason: "expected a 3D scene document (`space: \"3d\"`)".to_owned(),
        }
        .into());
    }
    crate::document::space::refuse_tile_layers(doc)?;

    // 1. Resolve every entity identically to export (`resolve_components_in(Space::ThreeD)`,
    //    clearing `prefab` and `extra`), so unused prefabs in `PrefabRegistry` never affect
    //    `payload_bytes` or `content_identity`, and a prefab instance hashes identically to the
    //    same resolved entity authored inline.
    let mut resolved_doc = doc.clone();
    resolved_doc.extra.clear();
    for layer in &mut resolved_doc.tile_layers {
        layer.extra.clear();
        layer.tileset_rel_path = None;
    }
    for record in resolved_doc.entities.values_mut() {
        record.components = record.resolve_components_in(Space::ThreeD, registry, prefabs)?;
        record.prefab = None;
        record.extra.clear();
    }

    // 2. Instantiate the resolved 3D scene (validating all component descriptors, fields,
    //    cross-field rules, linear-motion transform bindings, and acyclic hierarchy depth).
    let preview = PreviewSession::start(&resolved_doc, registry, prefabs)?;

    // 3. Enforce Ruling 2 (`#5592`): no active, visible camera refuses Play; no light warns only.
    let warnings = check_cameras_and_lights_3d(preview.world())?;

    // 4. Collect used `.glb` paths (ONLY where `engine.mesh3d.source == "glb"`), enforce portable
    //    path & case-collision rules, read & freeze `.glb` bytes once, and validate meshes &
    //    whole-scene budgets through `engine_mesh::validate_meshes_3d`.
    let mut collision_names: BTreeMap<String, (String, SceneEntityId)> = BTreeMap::new();
    let mut glb_bytes: BTreeMap<String, Vec<u8>> = BTreeMap::new();
    let mut glb_sha256: BTreeMap<String, String> = BTreeMap::new();
    let mut mesh_owners: Vec<(SceneEntityId, engine_core::Entity, AuthoredMesh3d)> = Vec::new();

    for (id, ecs_entity) in resolved_doc
        .entities
        .keys()
        .copied()
        .filter_map(|id| preview.map.scene_to_ecs.get(&id).copied().map(|e| (id, e)))
    {
        let Ok(mesh_ref) = preview.world().get::<&AuthoredMesh3d>(ecs_entity) else {
            continue;
        };
        let mesh = (*mesh_ref).clone();
        drop(mesh_ref);
        if mesh.source == AuthoredMeshSource3d::Glb {
            validate_portable_glb_path(id, &mesh.glb)?;
            let key = collision_key(&mesh.glb);
            if let Some((existing_path, _)) = collision_names.get(&key) {
                if existing_path != &mesh.glb {
                    return Err(Play3dRefusal {
                        code: "duplicate_asset_path",
                        path: format!("scene/entities/{}/components/engine.mesh3d/glb", id.0),
                        entity: Some(id),
                        asset: Some(mesh.glb.clone()),
                        expected: "distinct case-insensitive project .glb paths".to_owned(),
                        got: format!("`{}` collides with `{existing_path}`", mesh.glb),
                        message: format!(
                            "`.glb` path `{}` differs only in letter case from `{existing_path}`.",
                            mesh.glb
                        ),
                        hint: "Use one consistent file spelling across all engine.mesh3d.glb fields before starting Play.".to_owned(),
                    }
                    .into());
                }
            } else {
                collision_names.insert(key, (mesh.glb.clone(), id));
            }
            if !glb_bytes.contains_key(&mesh.glb) {
                let bytes = read_glb(id, &mesh.glb)?;
                let digest = sha256_hex(&bytes);
                glb_sha256.insert(mesh.glb.clone(), digest);
                glb_bytes.insert(mesh.glb.clone(), bytes);
            }
        }
        mesh_owners.push((id, ecs_entity, mesh));
    }

    // Check file-vs-folder prefix overlaps across distinct `.glb` paths (`a/b.glb` vs `a/b.glb/c.glb`).
    for (name, (path, entity)) in &collision_names {
        if let Some((other_key, (other_path, _))) =
            collision_names.range(format!("{name}/")..).next()
            && overlaps(other_key, name)
        {
            return Err(Play3dRefusal {
                code: "duplicate_asset_path",
                path: format!("scene/entities/{}/components/engine.mesh3d/glb", entity.0),
                entity: Some(*entity),
                asset: Some(path.clone()),
                expected: "a file path that is never also a folder prefix".to_owned(),
                got: format!("`{path}` overlaps `{other_path}`"),
                message: format!("`.glb` path `{path}` overlaps folder path of `{other_path}`."),
                hint: "Keep .glb files and folder names distinct inside the project.".to_owned(),
            }
            .into());
        }
    }

    if !mesh_owners.is_empty() {
        let mut requests = Vec::with_capacity(mesh_owners.len());
        for (id, owner, mesh) in &mesh_owners {
            let tint = mesh.tint_color().map_err(|err| Play3dRefusal {
                code: "invalid_mesh3d_tint",
                path: format!("scene/entities/{}/components/engine.mesh3d/tint", id.0),
                entity: Some(*id),
                asset: None,
                expected: "valid RGB tint".to_owned(),
                got: err.to_string(),
                message: err.to_string(),
                hint: "Set engine.mesh3d.tint to finite [r, g, b, 1.0] values in 0.0..=1.0."
                    .to_owned(),
            })?;
            let source = match mesh.source {
                AuthoredMeshSource3d::Box => engine_mesh::MeshSource3d::Box,
                AuthoredMeshSource3d::Plane => engine_mesh::MeshSource3d::Plane,
                AuthoredMeshSource3d::Sphere => engine_mesh::MeshSource3d::Sphere,
                AuthoredMeshSource3d::Glb => engine_mesh::MeshSource3d::Glb {
                    path: mesh.glb.as_str(),
                    bytes: glb_bytes[mesh.glb.as_str()].as_slice(),
                },
            };
            requests.push(MeshRequest3d {
                scene_entity: id.0,
                owner: *owner,
                source,
                tint,
                cast_shadows: mesh.cast_shadows,
                receive_shadows: mesh.receive_shadows,
            });
        }
        engine_mesh::validate_meshes_3d(preview.world(), &requests).map_err(|err| {
            let ent = SceneEntityId(err.key.scene_entity);
            let asset = resolved_doc
                .entities
                .get(&ent)
                .and_then(|r| r.components.get("engine.mesh3d"))
                .and_then(|m| m.get("glb"))
                .and_then(|v| v.as_str())
                .filter(|s| !s.is_empty())
                .map(str::to_owned);
            Play3dRefusal {
                code: err.code,
                path: err.path.clone(),
                entity: Some(ent),
                asset,
                expected: err.expected.clone(),
                got: err.got.clone(),
                message: err.to_string(),
                hint: err.hint.to_owned(),
            }
        })?;
    }

    // 5. Serialize the exact exported `scene.json` payload shape (`export.rs:1369`) and compute
    //    `scene_sha256` -> `play_identity` -> `identity_bytes`.
    let manifest_files: BTreeMap<&str, &str> = glb_sha256
        .keys()
        .map(|p| (p.as_str(), p.as_str()))
        .collect();
    let empty_scripts: BTreeMap<&str, &str> = BTreeMap::new();
    let payload_bytes = serde_json::to_vec(&json!({
        "scene": &resolved_doc,
        "manifest": {
            "files": manifest_files,
            "bundles": {},
        },
        "scripts": empty_scripts,
    }))
    .map_err(|e| Play3dRefusal {
        code: "content_identity_invalid",
        path: "scene.json".to_owned(),
        entity: None,
        asset: None,
        expected: "serializable resolved 3D scene JSON".to_owned(),
        got: e.to_string(),
        message: format!("Could not serialize resolved 3D scene payload: {e}"),
        hint: "Check scene properties and component values.".to_owned(),
    })?;
    let payload_len = u64::try_from(payload_bytes.len()).unwrap_or(u64::MAX);
    if payload_len > MAX_CONTENT_SCENE_BYTES {
        return Err(Play3dRefusal {
            code: "content_identity_too_large",
            path: "scene.json".to_owned(),
            entity: None,
            asset: None,
            expected: format!("at most {MAX_CONTENT_SCENE_BYTES} bytes"),
            got: format!("{payload_len} bytes"),
            message: "Resolved 3D scene exceeds the 8 MiB player scene limit.".to_owned(),
            hint: "Reduce the number of entities in the 3D scene.".to_owned(),
        }
        .into());
    }
    let scene_sha256 = sha256_hex(&payload_bytes);
    let content_sha256 =
        play_identity(&scene_sha256, &glb_sha256).map_err(|err| Play3dRefusal {
            code: err.code,
            path: err.path,
            entity: None,
            asset: None,
            expected: err.expected,
            got: err.got,
            message: format!("3D content identity check refused scene: {}", err.hint),
            hint: "Ensure all referenced .glb paths are distinct, portable project-relative paths."
                .to_owned(),
        })?;
    let content_identity = identity_bytes(&content_sha256).map_err(|err| Play3dRefusal {
        code: err.code,
        path: err.path,
        entity: None,
        asset: None,
        expected: err.expected,
        got: err.got,
        message: err.hint.to_owned(),
        hint: err.hint.to_owned(),
    })?;
    let glb_paths = glb_sha256.keys().cloned().collect();

    Ok(ResolvedPlayScene3d {
        resolved_doc,
        payload_bytes,
        scene_sha256,
        glb_paths,
        glb_bytes,
        glb_sha256,
        content_sha256,
        content_identity,
        preview,
        warnings,
    })
}
