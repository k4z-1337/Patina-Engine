//! How a 3D map plays, shared by Studio Play, `game_frame`, `debug_session`, Problems and export.
//!
//! [`prepare_play_scene_3d`] resolves the map to the `scene.json` an export writes, refuses what
//! cannot play (no active camera, a model that is missing, broken or not portable), and hashes the
//! scene and its models into the content identity of a `world3d/1` digest. [`Play3dRun`] plays it.
#![warn(
    clippy::cast_possible_truncation,
    clippy::cast_possible_wrap,
    clippy::cast_sign_loss,
    clippy::cast_precision_loss,
    clippy::cast_lossless
)]

use std::collections::BTreeMap;
#[cfg(not(target_family = "wasm"))]
use std::io::Read as _;
use std::path::Path;
use std::sync::Arc;

use engine_core::digest::{
    ContentBuilder3d, ContentIdentity3d, ContentIdentityError, identity_bytes,
};
use engine_core::{PreviousTransform, Transform};
use engine_mesh::{
    AuthoredMesh3d, AuthoredMeshSource3d, MeshRequest3d, MeshResolveError3d, MeshSource3d,
};
use serde::Serialize;
use serde_json::{Value, json};
#[cfg(not(target_family = "wasm"))]
use {
    crate::project_path::confined_join,
    engine_core::digest::MAX_CONTENT_GLB_BYTES,
    engine_mesh::gltf_loader::{GlbInspectFailure, check_glb_file_bytes},
};

use crate::clock3d::{
    LinearMotion3d, MOTION, PaceReport3d, SceneClock, ScenePacer3d, authored_motion_3d,
    propagate_scene_3d,
};
use crate::document::Space;
use crate::preview::{PreviewSession, ProblemFinding, ProblemSeverity, ValidationProblem};
use crate::project_path::{portable_asset_path, validate_rel};
use crate::registry::{FieldDetail, FieldKind, FieldRefusal};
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

/// Why a 3D map does not play, as every door gives it: Problems, Studio Play, `game_frame`,
/// `debug_session` and export. Agents read it through `engine_mcp::embed::play_3d_reply`.
#[derive(Debug, Clone, PartialEq, thiserror::Error)]
#[error("{code} at {path}: {message}{}", self.advice())]
pub struct Play3dRefusal {
    pub code: &'static str,
    pub path: String,
    pub entity: Option<SceneEntityId>,
    pub asset: Option<String>,
    pub expected: String,
    pub got: String,
    pub message: String,
    pub hint: &'static str,
    /// The typed refusal of the stored field this is about, with its detail and kind.
    pub cause: Option<Box<FieldRefusal>>,
}

/// Boxed, so a `Result` that can carry one stays small.
pub type Refused3d = Box<Play3dRefusal>;

impl Play3dRefusal {
    /// The hint, for a person. A field's own hint speaks of the `detail` agents get, and its
    /// message already says what is wrong.
    fn advice(&self) -> String {
        match self.cause {
            Some(_) => String::new(),
            None => format!(" {}", self.hint),
        }
    }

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
            hint: "Add an entity with engine.camera3d (active: true) and visible engine.visibility before starting 3D Play.",
            cause: None,
        }
    }

    /// A refusal of `asset`, the model entity `entity` draws.
    fn model(
        code: &'static str,
        entity: SceneEntityId,
        asset: &str,
        expected: impl Into<String>,
        got: impl Into<String>,
        message: impl Into<String>,
        hint: &'static str,
    ) -> Refused3d {
        Box::new(Self {
            code,
            path: format!("scene/entities/{}/components/engine.mesh3d/glb", entity.0),
            entity: Some(entity),
            asset: Some(asset.to_owned()),
            expected: expected.into(),
            got: got.into(),
            message: message.into(),
            hint,
            cause: None,
        })
    }

    /// `error`, met while loading entity `id`, as a refusal that names it.
    pub(crate) fn loading(id: SceneEntityId, error: SceneSdkError) -> SceneSdkError {
        let mut message = error.to_string();
        let mut cause = None;
        let endpoint = format!("entities[{}].endpoint_m", id.0);
        let (code, place, expected, got, hint) = match error {
            // Where a motion ends is no field of its own: the move it is made of is.
            SceneSdkError::FieldInvalid(refused)
                if refused.component == MOTION && refused.field == endpoint =>
            {
                let axis = refused.index.map(|k| format!("[{k}]")).unwrap_or_default();
                "This motion ends outside the map's range.".clone_into(&mut message);
                (
                    "motion_out_of_range",
                    format!("/components/{MOTION}/delta_m{axis}"),
                    format!("each axis to end at {}", accepted(&refused)),
                    refused.got.to_string(),
                    "Shorten delta_m, or start the entity closer to the middle of the map.",
                )
            }
            SceneSdkError::FieldInvalid(mut refused) => {
                // A motion's own checks already say whose they are.
                let own = format!("entities[{}].", id.0);
                if let Some(field) = refused.field.strip_prefix(&own) {
                    refused.field = field.to_owned();
                }
                let mut place = format!("/components/{}", refused.component);
                // A refusal of a whole component names no field.
                if !refused.field.is_empty() {
                    place = format!("{place}/{}", refused.field);
                }
                if let Some(axis) = refused.index {
                    place = format!("{place}[{axis}]");
                }
                let hint = refused.detail.hint();
                let (expected, got) = (accepted(&refused), refused.got.to_string());
                cause = Some(refused);
                ("scene_field_invalid", place, expected, got, hint)
            }
            SceneSdkError::UnknownField { component, field } => (
                "unknown_field",
                format!("/components/{component}/{field}"),
                format!("a field of {component}"),
                field,
                "Remove the field, or open the map in the Patina that wrote it.",
            ),
            // The entity's prefab is one for 2D maps.
            SceneSdkError::Space(refused) => {
                "This entity's prefab is made for maps of another space.".clone_into(&mut message);
                let got = refused.got.as_str().map(str::to_owned);
                (
                    refused.code,
                    "/prefab".to_owned(),
                    refused.expected.to_owned(),
                    got.unwrap_or_else(|| refused.got.to_string()),
                    refused.hint,
                )
            }
            // The mesh component refuses a path outside the project itself.
            SceneSdkError::ValidationFailed {
                component,
                field,
                reason,
            } if component == "engine.mesh3d" && field == "glb" => (
                "path_outside_project",
                "/components/engine.mesh3d/glb".to_owned(),
                "a confined project-relative .glb file path".to_owned(),
                reason,
                "Use a relative path inside the project folder (for example, `models/prop.glb`) with `/` separators and no `..` segments.",
            ),
            SceneSdkError::ValidationFailed {
                component,
                field,
                reason,
            } => (
                "scene_component_invalid",
                format!("/components/{component}/{field}"),
                "a component a 3D map can start with".to_owned(),
                reason,
                "Correct the component, then start again.",
            ),
            SceneSdkError::UnknownComponent(component) => (
                "unknown_component",
                format!("/components/{component}"),
                "a registered component".to_owned(),
                component,
                "Remove the component, or open the map where it is registered.",
            ),
            SceneSdkError::UnknownPrefab(prefab) => (
                "unknown_prefab",
                "/prefab".to_owned(),
                "a prefab of this project".to_owned(),
                prefab,
                "Restore the prefab file, or place another prefab.",
            ),
            other => return other,
        };
        SceneSdkError::Play3d(Box::new(Self {
            code,
            path: format!("scene/entities/{}{place}", id.0),
            entity: Some(id),
            asset: None,
            expected,
            got,
            message,
            hint,
            cause,
        }))
    }

    /// A motion on entity `id`, which stands nowhere.
    pub(crate) fn missing_transform(id: SceneEntityId) -> SceneSdkError {
        SceneSdkError::Play3d(Box::new(Self {
            code: "missing_transform",
            path: format!("scene/entities/{}/components/engine.transform", id.0),
            entity: Some(id),
            asset: None,
            expected: "engine.transform on an entity with engine.linear_motion3d".to_owned(),
            got: "none".to_owned(),
            message: "This entity has a motion but no place to start from.".to_owned(),
            hint: "Add engine.transform to the entity, or remove engine.linear_motion3d.",
            cause: None,
        }))
    }

    /// The content rules' refusal, naming the first entity that draws the file it is about.
    fn content(error: ContentIdentityError, models: &BTreeMap<String, SceneEntityId>) -> Refused3d {
        let drawn = models.get(&error.path);
        Box::new(Self {
            code: error.code,
            message: format!("`{}` cannot be part of the game.", error.path),
            entity: drawn.copied(),
            asset: drawn.map(|_| error.path.clone()),
            path: drawn.map_or(error.path, |id| {
                format!("scene/entities/{}/components/engine.mesh3d/glb", id.0)
            }),
            expected: error.expected,
            got: error.got,
            hint: error.hint,
            cause: None,
        })
    }

    #[cfg(not(target_family = "wasm"))]
    /// The loader's own refusal of a file entity `entity` draws.
    fn inspected(entity: SceneEntityId, asset: &str, failure: GlbInspectFailure) -> Refused3d {
        Self::model(
            failure.code,
            entity,
            asset,
            failure.expected,
            failure.got,
            failure.message,
            failure.hint,
        )
    }

    /// The resolver's refusal of `requests`, naming the entity's model when it draws one.
    #[must_use]
    pub fn resolved(error: &MeshResolveError3d, requests: &[MeshRequest3d<'_>]) -> Refused3d {
        let id = error.key.scene_entity;
        let asset = requests
            .iter()
            .find(|r| r.scene_entity == id)
            .and_then(|r| match r.source {
                MeshSource3d::Glb { path, .. } => Some(path.to_owned()),
                _ => None,
            });
        Box::new(Self {
            code: error.code,
            path: error.path.clone(),
            entity: Some(SceneEntityId(id)),
            asset,
            expected: error.expected.clone(),
            got: error.got.clone(),
            message: error.to_string(),
            hint: error.hint,
            cause: None,
        })
    }

    /// The refusal as an agent reads it, without the detail of [`Self::cause`], which
    /// `engine_mcp` adds. Nothing was changed.
    #[must_use]
    pub fn wire(&self) -> Value {
        json!({
            "code": self.code, "path": self.path, "mutated": false,
            "message": self.message, "expected": self.expected, "got": self.got,
            "hint": self.hint,
            "entity": self.entity.map(|id| id.0.to_string()), "asset": self.asset,
        })
    }
}

/// The bytes of each `.glb` a play draws, by project path, read once when it starts.
pub type FrozenModels3d = Arc<BTreeMap<String, Vec<u8>>>;

/// What [`engine_mesh`] needs to draw `meshes`, whose models are in `models`. Play, its picture
/// and the exported game all ask through this.
///
/// # Errors
/// A model that is not in `models` (`glb_not_in_play`), or a tint the mesh refuses.
pub fn mesh_requests_3d<'a>(
    meshes: &'a [(SceneEntityId, engine_core::Entity, AuthoredMesh3d)],
    models: &'a BTreeMap<String, Vec<u8>>,
) -> Result<Vec<MeshRequest3d<'a>>, Refused3d> {
    meshes
        .iter()
        .map(|(id, owner, mesh)| {
            let tint = mesh.tint_color().map_err(|err| {
                Box::new(Play3dRefusal {
                    code: "invalid_mesh3d_tint",
                    path: format!("scene/entities/{}/components/engine.mesh3d/tint", id.0),
                    entity: Some(*id),
                    asset: None,
                    expected: "valid RGB tint".to_owned(),
                    got: err.to_string(),
                    message: err.to_string(),
                    hint: "Set engine.mesh3d.tint to finite [r, g, b, 1.0] values in 0.0..=1.0.",
                    cause: None,
                })
            })?;
            let source = match mesh.source {
                AuthoredMeshSource3d::Box => MeshSource3d::Box,
                AuthoredMeshSource3d::Plane => MeshSource3d::Plane,
                AuthoredMeshSource3d::Sphere => MeshSource3d::Sphere,
                AuthoredMeshSource3d::Glb => MeshSource3d::Glb {
                    path: mesh.glb.as_str(),
                    bytes: models
                        .get(&mesh.glb)
                        .ok_or_else(|| not_in_play(*id, &mesh.glb))?,
                },
            };
            Ok(MeshRequest3d {
                scene_entity: id.0,
                owner: *owner,
                source,
                tint,
                cast_shadows: mesh.cast_shadows,
                receive_shadows: mesh.receive_shadows,
            })
        })
        .collect()
}

/// A running game draws only the models it started with, so its picture and its digest name the
/// same bytes.
fn not_in_play(entity: SceneEntityId, asset: &str) -> Refused3d {
    Play3dRefusal::model(
        "glb_not_in_play",
        entity,
        asset,
        "a model the map used when Play started",
        asset,
        format!("`{asset}` was not loaded when Play started."),
        "Stop Play, choose the model on the map, then play it again.",
    )
}

/// A 3D map resolved, checked and hashed, at tick 0. [`Self::into_run`] plays it.
pub struct ResolvedPlayScene3d {
    /// The scene as the game reads it ([`resolve_scene_3d`]).
    pub scene: SceneDocument,
    /// Exact UTF-8 bytes of the exported `scene.json`.
    pub payload_bytes: Vec<u8>,
    /// What the scene is made of, as export writes it beside `scene.json`.
    pub receipt: ContentIdentity3d,
    /// The same identity as [`crate::world_digest_3d`] takes it.
    pub content_identity: [u8; 32],
    /// The models the receipt names, from the same read.
    pub models: FrozenModels3d,
    /// The scene's world at tick 0.
    pub preview: PreviewSession,
    /// What the map lacks but Play allows, such as [`NO_ACTIVE_LIGHT_3D`].
    pub warnings: Vec<Play3dWarning>,
}

impl ResolvedPlayScene3d {
    /// The world to play and what plays it, both at tick 0.
    #[must_use]
    pub fn into_run(self) -> (PreviewSession, Play3dRun) {
        let run = Play3dRun {
            scene: Arc::new(self.scene),
            content: self.content_identity,
            models: self.models,
            warnings: self.warnings,
            clock: SceneClock::default(),
            pacer: ScenePacer3d::mid_tick(),
        };
        (self.preview, run)
    }
}

/// One play of a 3D map: the clock, content and models of a [`PreviewSession`]. Studio Play and
/// `debug_session` both step, digest and draw a 3D game through this, so they agree.
#[derive(Debug)]
pub struct Play3dRun {
    scene: Arc<SceneDocument>,
    content: [u8; 32],
    models: FrozenModels3d,
    warnings: Vec<Play3dWarning>,
    clock: SceneClock,
    pacer: ScenePacer3d,
}

impl Play3dRun {
    /// The resolved scene the run began with. An edit of the map does not reach it.
    #[must_use]
    pub fn scene(&self) -> &SceneDocument {
        &self.scene
    }

    /// The models the run draws, which it never reads again.
    #[must_use]
    pub fn models(&self) -> &FrozenModels3d {
        &self.models
    }

    /// What the map lacked when the run began.
    #[must_use]
    pub fn warnings(&self) -> &[Play3dWarning] {
        &self.warnings
    }

    /// The last completed tick.
    #[must_use]
    pub const fn tick(&self) -> u64 {
        self.clock.completed_ticks()
    }

    /// Advances `preview` by one tick of 1/60 second, and returns that tick.
    ///
    /// # Errors
    /// Why the scene cannot step. The tick and the world stay as they were.
    pub fn step(&mut self, preview: &mut PreviewSession) -> Result<u64, SceneSdkError> {
        self.pacer.single_step(
            &mut preview.app.world,
            &mut preview.app.resources,
            &mut self.clock,
        )
    }

    /// Advances `preview` by the ticks `elapsed` time holds, keeping the rest for later.
    ///
    /// # Errors
    /// Why the scene cannot step. [`Self::tick`] is the last tick that completed.
    pub fn present(
        &mut self,
        preview: &mut PreviewSession,
        elapsed: std::time::Duration,
    ) -> Result<PaceReport3d, SceneSdkError> {
        let report = self.pacer.present(
            &mut preview.app.world,
            &mut preview.app.resources,
            &mut self.clock,
            elapsed,
            true,
        );
        crate::freeze_scene_3d(&mut preview.app.world);
        report
    }

    /// The `world3d/1` digest of `preview` at this tick: one string from every door.
    ///
    /// # Errors
    /// A world the digest cannot describe.
    pub fn digest(&self, preview: &PreviewSession) -> Result<String, crate::WorldDigestError3d> {
        crate::world_digest_3d_hex(self.content, &self.clock, preview.world())
    }

    /// The same run again from tick 0, without the map or a file being read again.
    ///
    /// # Errors
    /// Why the scene does not load; it did when the run began.
    pub fn rewind(
        &self,
        registry: &ComponentRegistry,
        prefabs: &PrefabRegistry,
    ) -> Result<(PreviewSession, Self), SceneSdkError> {
        let preview = PreviewSession::start(&self.scene, registry, prefabs)?;
        let run = Self {
            scene: Arc::clone(&self.scene),
            content: self.content,
            models: Arc::clone(&self.models),
            warnings: self.warnings.clone(),
            clock: SceneClock::default(),
            pacer: ScenePacer3d::mid_tick(),
        };
        Ok((preview, run))
    }

    /// Gives entity `id` of `preview` the component `component` of `components`: the entity's
    /// components in [`Self::scene`] with Play's temporary edits merged in. The game then stands
    /// where it would had the map been made that way, so a motion keeps its authored start and is
    /// sampled at this tick.
    ///
    /// # Errors
    /// Why the edit cannot apply. Nothing was changed.
    pub fn edit(
        &self,
        preview: &mut PreviewSession,
        registry: &ComponentRegistry,
        id: SceneEntityId,
        components: &BTreeMap<String, Value>,
        component: &str,
    ) -> Result<(), SceneSdkError> {
        let &entity = preview
            .map
            .scene_to_ecs
            .get(&id)
            .ok_or(SceneSdkError::UnknownEntity(id.0))?;
        let (Some(desc), Some(value)) = (registry.get(component), components.get(component)) else {
            return Err(SceneSdkError::UnknownComponent(component.to_owned()));
        };
        desc.validate_resolved_object_in(Space::ThreeD, value)?;
        let moves = matches!(component, "engine.transform" | MOTION);
        let motion = if moves {
            playable_motion(id, components)?
        } else {
            None
        };
        if component == "engine.mesh3d"
            && value["source"] == "glb"
            && let Some(asset) = value["glb"].as_str()
            && !self.models.contains_key(asset)
        {
            return Err(not_in_play(id, asset).into());
        }
        let world = preview.world_mut();
        desc.attach(world, entity, value)?;
        if moves {
            let _ = world.remove_one::<LinearMotion3d>(entity);
            if let Some(motion) = motion {
                let _ = world.insert_one(entity, motion);
                if let Ok(mut transform) = world.get::<&mut Transform>(entity) {
                    transform.position = motion.position_at(self.tick());
                }
            }
            let pose = world.get::<&Transform>(entity).ok().map(|t| *t);
            if let Some(pose) = pose
                && let Ok(mut previous) = world.get::<&mut PreviousTransform>(entity)
            {
                previous.0 = pose;
            }
        }
        propagate_scene_3d(world)
    }
}

/// GPU-free check of the 3D camera/light rule on an instantiated [`engine_core::World`] whose
/// hierarchy and visibility have already been propagated.
pub fn check_cameras_and_lights_3d(
    world: &engine_core::World,
) -> Result<Vec<Play3dWarning>, Refused3d> {
    if select_active_camera_3d(world).is_none() {
        return Err(Box::new(Play3dRefusal::no_active_camera()));
    }
    let mut warnings = Vec::new();
    if !has_active_light_3d(world) {
        warnings.push(Play3dWarning::no_active_light());
    }
    Ok(warnings)
}

fn problem(
    severity: ProblemSeverity,
    entity: Option<SceneEntityId>,
    code: Option<&'static str>,
    message: String,
) -> ValidationProblem {
    ValidationProblem {
        severity,
        message,
        entity,
        code,
        asset_ref: None,
        diagnostic: None,
        asset_kind: None,
        parameter: None,
        material: None,
        size: None,
        finding: None,
    }
}

/// Adds what Play refuses in a 3D map beyond its components ([`crate::BuiltInSceneValidator`]):
/// each motion that cannot run, and no active, visible camera. No light is a warning. Needs
/// neither a GPU nor a project folder, and judges the rest of a map one of whose entities is
/// broken.
pub fn camera_and_light_problems_3d(
    doc: &SceneDocument,
    registry: &ComponentRegistry,
    prefabs: &PrefabRegistry,
    out: &mut Vec<ValidationProblem>,
) {
    if !doc.space().is_ok_and(|s| s == Space::ThreeD) {
        return;
    }
    let mut world = engine_core::World::new();
    if doc.instantiate(&mut world, registry, prefabs).is_err() {
        world = playable_part(doc, registry, prefabs, out);
    }
    if select_active_camera_3d(&world).is_none() {
        let r = Play3dRefusal::no_active_camera();
        out.push(ValidationProblem {
            finding: Some(ProblemFinding {
                code: r.code.to_owned(),
                path: r.path,
                expected: r.expected,
                got: r.got,
                hint: r.hint.to_owned(),
            }),
            ..problem(
                ProblemSeverity::Error,
                None,
                Some(r.code),
                format!("{} {}", r.message, r.hint),
            )
        });
    }
    if !has_active_light_3d(&world) {
        let w = Play3dWarning::no_active_light();
        out.push(ValidationProblem {
            finding: Some(ProblemFinding {
                code: w.code.to_owned(),
                path: w.path,
                expected: "at least one active, visible engine.light3d entity".to_owned(),
                got: "none".to_owned(),
                hint: w.hint.to_owned(),
            }),
            ..problem(
                ProblemSeverity::Warning,
                None,
                Some(w.code),
                format!("{} {}", w.message, w.hint),
            )
        });
    }
}

/// The motion entity `id` starts with, or why Play, Problems and an edit made in Play refuse it.
pub(crate) fn playable_motion(
    id: SceneEntityId,
    components: &BTreeMap<String, Value>,
) -> Result<Option<LinearMotion3d>, SceneSdkError> {
    if components.contains_key(MOTION) && !components.contains_key("engine.transform") {
        return Err(Play3dRefusal::missing_transform(id));
    }
    authored_motion_3d(id, components).map_err(|error| Play3dRefusal::loading(id, error))
}

/// The world of the entities of `doc` that Play could start, each other one left out. Reports
/// the motions that cannot run; what else is wrong is the built-in validator's to report.
fn playable_part(
    doc: &SceneDocument,
    registry: &ComponentRegistry,
    prefabs: &PrefabRegistry,
    out: &mut Vec<ValidationProblem>,
) -> engine_core::World {
    let alone = |record: &crate::EntityRecord| {
        let mut one = SceneDocument::new_3d(&doc.name);
        one.entities.insert(record.id, record.clone());
        one.instantiate(&mut engine_core::World::new(), registry, prefabs)
            .is_ok()
    };
    let mut part = SceneDocument::new_3d(&doc.name);
    for (&id, record) in &doc.entities {
        let Ok(components) = record.resolve_components_in(Space::ThreeD, registry, prefabs) else {
            continue;
        };
        let mut record = crate::EntityRecord {
            prefab: None,
            components,
            ..record.clone()
        };
        if !alone(&record)
            && let Some(motion) = record.components.remove(MOTION)
        {
            // Without its motion the entity loads, so the motion is what Play refuses.
            if alone(&record)
                && registry.get(MOTION).is_some_and(|desc| {
                    desc.validate_resolved_object_in(Space::ThreeD, &motion)
                        .is_ok()
                })
            {
                record.components.insert(MOTION.to_owned(), motion);
                if let Err(SceneSdkError::Play3d(refused)) = playable_motion(id, &record.components)
                {
                    out.push(problem(
                        ProblemSeverity::Error,
                        Some(id),
                        Some(refused.code),
                        format!("{} {}", refused.message, refused.hint),
                    ));
                }
                record.components.remove(MOTION);
            }
        }
        if alone(&record) {
            part.entities.insert(id, record);
        }
    }
    let mut world = engine_core::World::new();
    let _ = part.instantiate(&mut world, registry, prefabs);
    world
}

fn validate_portable_glb_path(entity: SceneEntityId, asset: &str) -> Result<(), Refused3d> {
    let refuse = |code, expected: &str, message: String, hint| {
        Play3dRefusal::model(code, entity, asset, expected, asset, message, hint)
    };
    if let Err(reason) = validate_rel(asset) {
        return Err(refuse(
            "path_outside_project",
            "a confined project-relative .glb file path",
            reason,
            "Use a relative path inside the project folder (for example, `models/prop.glb`) with `/` separators and no `..` segments.",
        ));
    }
    if !portable_asset_path(asset) {
        return Err(refuse(
            "invalid_glb_path",
            "a portable project-relative .glb path without `?`, `#`, `%`, `:`, `\\` or control characters, at most 1024 bytes",
            format!(
                "`{asset}` is a path that exported games and web servers cannot load portably."
            ),
            "Rename the .glb file to remove `?`, `#`, or `%` and update engine.mesh3d.glb.",
        ));
    }
    let is_glb = Path::new(asset)
        .extension()
        .and_then(|e| e.to_str())
        .is_some_and(|e| e.eq_ignore_ascii_case("glb"));
    if !is_glb {
        return Err(refuse(
            "not_a_glb_file",
            "a `.glb` file extension",
            format!("`{asset}` does not end in `.glb`."),
            "Pack the model into a self-contained binary glTF 2.0 `.glb` file.",
        ));
    }
    Ok(())
}

/// The `.glb` file `asset` of the project at `project_root`, for entity `entity`: a regular
/// file inside the project, at most [`MAX_CONTENT_GLB_BYTES`], and the same file from the check
/// to the read.
///
/// # Errors
/// Why the file cannot be used, naming the entity and the path.
#[cfg(not(target_family = "wasm"))]
pub fn read_confined_project_glb_bytes_3d(
    project_root: Option<&Path>,
    entity: SceneEntityId,
    asset: &str,
) -> Result<Vec<u8>, Refused3d> {
    const READABLE: &str = "a readable regular .glb file";
    const PERMISSIONS: &str = "Check file permissions and that the file is not locked.";
    validate_portable_glb_path(entity, asset)?;
    let refuse = |code, expected: &str, got: String, message: String, hint| {
        Play3dRefusal::model(code, entity, asset, expected, got, message, hint)
    };
    let unreadable = |err: std::io::Error| {
        refuse(
            "glb_unreadable",
            READABLE,
            err.to_string(),
            format!("Could not read `{asset}`: {err}"),
            PERMISSIONS,
        )
    };
    let Some(root) = project_root else {
        return Err(refuse(
            "glb_not_found",
            "an open project directory containing the referenced .glb file",
            "no project directory".to_owned(),
            format!(
                "Cannot load `{asset}` because the scene is not inside an open project folder."
            ),
            "Open the project folder or save the scene inside the project before referencing .glb files.",
        ));
    };
    let full_path = confined_join(root, asset).map_err(|reason| {
        refuse(
            "path_outside_project",
            "a confined project-relative .glb file path",
            asset.to_owned(),
            reason,
            "Keep all .glb files inside the project folder without symlink escapes.",
        )
    })?;
    let listed = std::fs::symlink_metadata(&full_path).map_err(|err| {
        if err.kind() == std::io::ErrorKind::NotFound {
            refuse(
                "glb_not_found",
                "an existing project-relative .glb file",
                "missing".to_owned(),
                format!("`.glb` file `{asset}` was not found in the project."),
                "Place the .glb file inside the project or update engine.mesh3d.glb.",
            )
        } else {
            unreadable(err)
        }
    })?;
    if !listed.file_type().is_file() {
        let kind = if listed.file_type().is_symlink() {
            "symlink"
        } else if listed.file_type().is_dir() {
            "directory"
        } else {
            "special file"
        };
        return Err(refuse(
            "glb_not_regular_file",
            "a regular file (not a directory, symlink, FIFO, or device)",
            kind.to_owned(),
            format!("`{asset}` is a {kind}, not a regular .glb file."),
            "Copy a regular .glb file directly into the project directory.",
        ));
    }
    let bounded = |bytes: u64| {
        check_glb_file_bytes(bytes).map_err(|err| {
            Play3dRefusal::inspected(entity, asset, GlbInspectFailure::from_gltf_error(&err))
        })
    };
    bounded(listed.len())?;
    let file = std::fs::File::open(&full_path).map_err(unreadable)?;
    let opened = file.metadata().map_err(unreadable)?;
    if !opened.file_type().is_file() || !crate::document::same_file(&listed, &opened) {
        return Err(refuse(
            "glb_unreadable",
            READABLE,
            "a different file".to_owned(),
            format!("`{asset}` changed identity while opening."),
            "Wait for the program writing the file to finish, then retry.",
        ));
    }
    let capacity = usize::try_from(opened.len().min(MAX_CONTENT_GLB_BYTES)).unwrap_or(0);
    let mut bytes = Vec::with_capacity(capacity);
    file.take(MAX_CONTENT_GLB_BYTES.saturating_add(1))
        .read_to_end(&mut bytes)
        .map_err(unreadable)?;
    bounded(u64::try_from(bytes.len()).unwrap_or(u64::MAX))?;
    Ok(bytes)
}

/// Resolves, checks and hashes the 3D map `doc` as Play starts it, reading its models from the
/// project at `project_root`.
///
/// # Errors
/// Why Play refuses the map. Nothing was started.
#[cfg(not(target_family = "wasm"))]
pub fn prepare_play_scene_3d(
    doc: &SceneDocument,
    registry: &ComponentRegistry,
    prefabs: &PrefabRegistry,
    project_root: Option<&Path>,
) -> Result<ResolvedPlayScene3d, SceneSdkError> {
    prepare_play_scene_3d_with(doc, registry, prefabs, |entity, asset| {
        read_confined_project_glb_bytes_3d(project_root, entity, asset)
    })
}

/// What the field `refused` is about takes, in words.
fn accepted(refused: &FieldRefusal) -> String {
    match &refused.detail {
        FieldDetail::OutOfRange { min, max } => match (min, max) {
            (Some(min), Some(max)) => format!("a number from {min} to {max}"),
            (Some(min), None) => format!("a number of at least {min}"),
            (None, Some(max)) => format!("a number of at most {max}"),
            (None, None) => "a number".to_owned(),
        },
        _ => format!("a value {} takes", refused.component),
    }
}

const fn holds_decimals(kind: FieldKind) -> bool {
    matches!(
        kind,
        FieldKind::Float { .. }
            | FieldKind::Vec2
            | FieldKind::BoundedVec2 { .. }
            | FieldKind::Vec3 { .. }
            | FieldKind::Quat
            | FieldKind::UnitVec3
            | FieldKind::Color
    )
}

/// `1` and `1.0` are one number to the game, so they are written alike.
fn write_as_decimals(value: &mut Value) {
    match value {
        Value::Number(number) => {
            if let Some(decimal) = number.as_f64().and_then(serde_json::Number::from_f64) {
                *number = decimal;
            }
        }
        Value::Array(items) => items.iter_mut().for_each(write_as_decimals),
        _ => {}
    }
}

/// `doc` as the game reads it: prefabs merged into their entities, every field a component has
/// written out, a decimal field's number as a decimal however it was typed, and nothing only the
/// editor keeps, such as the next free ID. An instance of a prefab and the same object
/// made by hand are one scene, and a prefab the map does not use is no part of it.
///
/// # Errors
/// A document that is not a 3D scene, or an entity whose prefab cannot be used in one.
pub fn resolve_scene_3d(
    doc: &SceneDocument,
    registry: &ComponentRegistry,
    prefabs: &PrefabRegistry,
) -> Result<SceneDocument, SceneSdkError> {
    if doc.space()? != Space::ThreeD {
        return Err(SceneSdkError::ValidationFailed {
            component: "scene.properties".to_owned(),
            field: "/properties/space".to_owned(),
            reason: "expected a 3D scene document (`space: \"3d\"`)".to_owned(),
        });
    }
    crate::document::space::refuse_tile_layers(doc)?;
    let mut resolved = doc.clone();
    resolved.extra.clear();
    let last = resolved.entities.keys().next_back();
    resolved.next_entity_id = last.map_or(1, |id| id.0.saturating_add(1));
    for layer in &mut resolved.tile_layers {
        layer.extra.clear();
        layer.tileset_rel_path = None;
    }
    for (&entity, record) in &mut resolved.entities {
        let mut components = record
            .resolve_components_in(Space::ThreeD, registry, prefabs)
            .map_err(|error| Play3dRefusal::loading(entity, error))?;
        for (id, value) in &mut components {
            if let Some(desc) = registry.get(id) {
                let mut whole = desc.default_for(Space::ThreeD);
                crate::document::merge_json_objects(&mut whole, value);
                for spec in desc.fields_in(Space::ThreeD) {
                    if holds_decimals(spec.kind)
                        && let Some(stored) = whole.get_mut(spec.name)
                    {
                        write_as_decimals(stored);
                    }
                }
                *value = whole;
            }
        }
        record.components = components;
        record.prefab = None;
        record.extra.clear();
    }
    Ok(resolved)
}

/// [`prepare_play_scene_3d`] with the models read by `read_glb`, for a host without a project
/// folder. The checks, their order and the identity are the same.
///
/// # Errors
/// Why Play refuses the map, or what `read_glb` refused.
pub fn prepare_play_scene_3d_with(
    doc: &SceneDocument,
    registry: &ComponentRegistry,
    prefabs: &PrefabRegistry,
    mut read_glb: impl FnMut(SceneEntityId, &str) -> Result<Vec<u8>, Refused3d>,
) -> Result<ResolvedPlayScene3d, SceneSdkError> {
    let scene = resolve_scene_3d(doc, registry, prefabs)?;
    let preview = PreviewSession::start(&scene, registry, prefabs)?;
    let warnings = check_cameras_and_lights_3d(preview.world())?;

    // Every model by path, with the first entity that draws it, before any of them is read.
    let mut meshes = Vec::new();
    let mut models: BTreeMap<String, SceneEntityId> = BTreeMap::new();
    for &id in scene.entities.keys() {
        let Some(&entity) = preview.map.scene_to_ecs.get(&id) else {
            continue;
        };
        let Some(mesh) = preview
            .world()
            .get::<&AuthoredMesh3d>(entity)
            .ok()
            .map(|mesh| (*mesh).clone())
        else {
            continue;
        };
        if mesh.source == AuthoredMeshSource3d::Glb && !models.contains_key(&mesh.glb) {
            validate_portable_glb_path(id, &mesh.glb)?;
            models.insert(mesh.glb.clone(), id);
        }
        meshes.push((id, entity, mesh));
    }

    // The exact `scene.json` export writes for this map. It names the models but not their
    // bytes, so the whole list is judged before any is read, and each as soon as it is.
    let files: BTreeMap<&str, &str> = models.keys().map(|p| (p.as_str(), p.as_str())).collect();
    let payload_bytes = serde_json::to_vec(&json!({
        "scene": &scene,
        "manifest": {"files": files, "bundles": {}},
        "scripts": {},
    }))?;
    let refused = |error: ContentIdentityError| Play3dRefusal::content(error, &models);
    let mut content = ContentBuilder3d::new(&payload_bytes).map_err(refused)?;
    let mut frozen: BTreeMap<String, Vec<u8>> = BTreeMap::new();
    for (path, &entity) in &models {
        let bytes = read_glb(entity, path)?;
        content.source(path, &bytes).map_err(|mut error| {
            // The total is over at this file.
            if !models.contains_key(&error.path) {
                error.path.clone_from(path);
            }
            refused(error)
        })?;
        frozen.insert(path.clone(), bytes);
    }

    let requests = mesh_requests_3d(&meshes, &frozen)?;
    engine_mesh::validate_meshes_3d(preview.world(), &requests)
        .map_err(|err| Play3dRefusal::resolved(&err, &requests))?;
    drop(requests);
    let receipt = content.finish().map_err(refused)?;
    let content_identity = identity_bytes(receipt.content_sha256()).map_err(refused)?;
    Ok(ResolvedPlayScene3d {
        scene,
        payload_bytes,
        receipt,
        content_identity,
        models: Arc::new(frozen),
        preview,
        warnings,
    })
}

#[cfg(test)]
mod tests;
