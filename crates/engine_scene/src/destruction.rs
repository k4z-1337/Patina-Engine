//! The optional `engine.destructible` component and the destruction checks Studio and MCP
//! share.
//!
//! Marking an entity destructible ("Make Destructible") adds the reflected component: a preset,
//! a default material, and the project-relative cooked structure (`*.structure.json`, an
//! [`engine_destruction::StructureDef`]). Generic reflected editing covers it everywhere,
//! with validation, dry run and undo. Studio's inspector and MCP `destruction` (validate and
//! report) all call [`inspect`], so they report the same findings for the same
//! scene. Nothing here runs unless a scene has a destructible entity.
use crate::preview::{DESTRUCTIBLE_NO_TRANSFORM, DESTRUCTIBLE_PLACE, destructible_has_place};
use crate::{
    ComponentDescriptor, ComponentRegistry, FieldKind, FieldSpec, PrefabRegistry, SceneDocument,
    SceneEntityId, registry::JsonField,
};
use engine_destruction::{
    Analysis, BondLoad, Budgets, CookSpec, Hit, JournalEvent, MaterialPreset, PieceId, Preset,
    Recipe, Role, Structure, StructureDef, StructureId, StructureSet,
};
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};
use std::collections::BTreeMap;
use std::path::Path;

/// The component's stable ID.
pub const COMPONENT: &str = "engine.destructible";
/// File name suffix of a cooked structure.
pub const STRUCTURE_SUFFIX: &str = ".structure.json";
/// Largest cooked structure file read, in bytes. A policy limit: the most pieces and bonds a
/// structure may hold fit in well under this.
pub const MAX_STRUCTURE_BYTES: u64 = 64 << 20;
/// The side view's refusal of a piece placed beyond its range
/// ([`StructureDef::out_of_range_2d`]).
pub const OUT_OF_RANGE_2D: &str = "destruction.out_of_range_2d";
/// A recipe that does not cook ([`CookSpec::cook`]): the component's own recipe check reports
/// it, as the field's validation.
pub const RECIPE_INVALID: &str = "destruction.recipe_invalid";
/// The 2D solver's refusal of a body the side view would stand
/// ([`StructureDef::solver_refuses_2d`]).
pub const SOLVER_REFUSED: &str = "destruction.solver_refused";
/// Most weak points a report lists, worst first.
pub const MAX_WEAK_POINTS: u32 = 8;

const PRESETS: &[&str] = &[
    "cosmetic",
    "cover",
    "structural",
    "full_collapse",
    "multiplayer_safe",
    "custom",
];
const MATERIALS: &[&str] = &["concrete", "brick", "rock", "wood", "metal", "glass"];

/// The component's data, attached to the entity in a running world.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Destructible {
    #[serde(default = "default_preset")]
    pub preset: Preset,
    /// Material for pieces cooked from this entity that do not name their own.
    #[serde(default = "default_material")]
    pub material: MaterialPreset,
    /// Project-relative cooked structure, or empty before it is cooked.
    #[serde(default)]
    pub structure: String,
    /// How to cook the structure, in metres local to the entity; `None` to use `structure`.
    #[serde(default)]
    pub recipe: Option<Recipe>,
}
fn default_preset() -> Preset {
    Preset::Structural
}
fn default_material() -> MaterialPreset {
    MaterialPreset::Concrete
}

static FIELDS: &[FieldSpec] = &[
    FieldSpec {
        name: "preset",
        label: "Preset",
        tooltip: "How much destruction: cosmetic cracks, cover that breaks, structural collapse (supports carry load), full collapse, multiplayer safe (server-authoritative, capped bodies), or custom.",
        category: "Destruction",
        default_value: || json!("structural"),
        step: None,
        hidden: false,
        kind: FieldKind::Enum(PRESETS),
        ..FieldSpec::BASE
    },
    FieldSpec {
        name: "material",
        label: "Material",
        tooltip: "Destruction material for pieces that do not name their own: concrete, brick, rock, wood, metal or glass.",
        category: "Destruction",
        default_value: || json!("concrete"),
        step: None,
        hidden: false,
        kind: FieldKind::Enum(MATERIALS),
        ..FieldSpec::BASE
    },
    FieldSpec {
        name: "structure",
        label: "Cooked structure",
        tooltip: "Project-relative *.structure.json with the destructible's pieces, bonds and anchors; empty until it is cooked.",
        category: "Destruction",
        default_value: || json!(""),
        step: None,
        hidden: false,
        kind: FieldKind::Asset {
            kind: "destruction_structure",
        },
        ..FieldSpec::BASE
    },
    FieldSpec {
        name: "recipe",
        label: "Recipe",
        tooltip: "Cook the destructible from a recipe: a brick wall in running bond, or a grid box (slabs, panels, crates). Null uses the cooked structure file.",
        category: "Destruction",
        default_value: || Value::Null,
        step: None,
        hidden: false,
        kind: FieldKind::ValidatedJson(&RECIPE),
        ..FieldSpec::BASE
    },
];

static RECIPE: JsonField = JsonField {
    id: "engine.destructible.recipe",
    schema: || {
        serde_json::from_str(include_str!("destruction.recipe.schema.json")).expect("recipe schema")
    },
    validate: |v| {
        if v.is_null() {
            return Ok(());
        }
        let recipe: Recipe = serde_json::from_value(v.clone()).map_err(|e| e.to_string())?;
        CookSpec {
            recipe,
            material: MaterialPreset::Concrete,
            origin: [0.0; 3],
        }
        .cook(StructureId(0))
        .map(|_| ())
        .map_err(|i| format!("{}: expected {}, got {}", i.path, i.expected, i.got))
    },
};

/// The reflected `engine.destructible` descriptor.
#[must_use]
pub fn descriptor() -> ComponentDescriptor {
    ComponentDescriptor {
        stable_id: COMPONENT,
        display_name: "Destructible",
        category: "Destruction",
        fields: FIELDS,
        default_json: || json!({"preset":"structural","material":"concrete","structure":"","recipe":null}),
        serialize_entity: |w, e| serde_json::to_value(&*w.get::<&Destructible>(e).ok()?).ok(),
        apply_to_entity: |w, e, v| {
            let d: Destructible = serde_json::from_value(v.clone()).map_err(|e| e.to_string())?;
            w.insert_one(e, d).map_err(|e| e.to_string())
        },
        spaces: crate::registry::Spaces::TwoD,
        ..ComponentDescriptor::BASE
    }
}

/// How serious a finding is.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum Severity {
    /// The structure cannot be used as authored.
    Error,
    /// It can be used, but something is missing or unusual.
    Warning,
}

/// One structured finding about a destructible entity.
#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct Finding {
    pub severity: Severity,
    /// Stable code: `destruction.*`, or `scene.destructible_no_transform` for one with nowhere
    /// to stand, as validation reports it.
    pub code: &'static str,
    /// The entity, as a canonical decimal string.
    pub entity: String,
    /// Where: the component field (`scene/entities/<id>/components/engine.destructible/<field>`)
    /// or a value in the cooked structure (`<structure path>#bonds[3].area_m2`).
    pub path: String,
    pub expected: String,
    pub got: String,
    pub hint: String,
}

/// A destructible entity's settings, findings and, when its structure loads, its analysis.
#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct StructureReport {
    pub entity: String,
    pub preset: Preset,
    pub material: MaterialPreset,
    pub structure: String,
    pub findings: Vec<Finding>,
    /// Present when the destructible has somewhere to stand and its cooked structure loaded and
    /// passed its data checks.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub analysis: Option<Summary>,
}

/// What the support-and-stress graph says about a loaded structure, at rest.
#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct Summary {
    /// [`StructureDef::content_hash`], 16 hex digits.
    pub cooked_hash: String,
    pub pieces: u32,
    pub anchors: u32,
    pub bonds: u32,
    pub mass_kg: f64,
    /// Centre of mass of the structural pieces, metres local to the entity: a default
    /// place to aim a test hit.
    pub centre_m: [f64; 3],
    /// Pieces nothing holds up.
    pub unsupported: Vec<PieceId>,
    /// Unsupported pieces grouped as they would come loose, one body each.
    pub islands: Vec<Vec<PieceId>>,
    /// Bonds over capacity at rest.
    pub overloaded: u32,
    /// The most loaded bonds, worst first, at most [`MAX_WEAK_POINTS`].
    pub weak_points: Vec<BondLoad>,
    /// Analysis work units for one full analysis.
    pub analysis_units: u64,
    /// Ticks one full analysis takes at the desktop budget.
    pub analysis_ticks: u64,
    /// The preset's budgets on desktop and WebGPU.
    pub budgets_2d: Budgets,
    pub budgets_3d: Budgets,
    /// The same on WebGL2 and weak devices.
    pub budgets_2d_weak: Budgets,
    pub budgets_3d_weak: Budgets,
}

/// Why [`inspect`] could not run for the entity asked about.
#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
pub struct LookupError {
    /// `unknown_entity`, `not_destructible` or `scene_error`.
    pub code: &'static str,
    pub message: String,
    pub path: String,
    pub hint: String,
}

fn component_path(id: u64, field: &str) -> String {
    format!("scene/entities/{id}/components/{COMPONENT}/{field}")
}

/// Check every destructible entity in `doc`, or only `entity`, lowest ID first, each in the
/// side view's world after the destructibles before it ([`SideViewStanding`]). Cooked
/// structures are read from `root`; without a project there is nothing to read.
pub fn inspect(
    root: Option<&Path>,
    doc: &SceneDocument,
    registry: &ComponentRegistry,
    prefabs: &PrefabRegistry,
    entity: Option<SceneEntityId>,
) -> Result<Vec<StructureReport>, LookupError> {
    if let Some(id) = entity
        && !doc.entities.contains_key(&id)
    {
        return Err(LookupError {
            code: "unknown_entity",
            message: format!("Scene entity {} does not exist", id.0),
            path: format!("scene/entities/{}", id.0),
            hint: "Read the entities in scene_summary.".into(),
        });
    }
    let mut out = Vec::new();
    // Every destructible before the one asked for stands first, so each is judged where the
    // side view stands it.
    let mut standing = SideViewStanding::default();
    for record in doc.entities.values() {
        let asked = entity.is_none_or(|id| id == record.id);
        if !asked {
            if entity.is_some_and(|id| id < record.id) {
                break;
            }
            if let Ok(components) = record.resolve_components(registry, prefabs) {
                stand(root, record.id.0, &components, &mut standing);
            }
            continue;
        }
        let components = record
            .resolve_components(registry, prefabs)
            .map_err(|e| LookupError {
                code: "scene_error",
                message: e.to_string(),
                path: format!("scene/entities/{}", record.id.0),
                hint: "Fix the entity's prefab so its components resolve.".into(),
            })?;
        let Some(value) = components.get(COMPONENT) else {
            if entity.is_some() {
                return Err(LookupError {
                    code: "not_destructible",
                    message: format!("Scene entity {} has no {COMPONENT}", record.id.0),
                    path: format!("scene/entities/{}/components", record.id.0),
                    hint: "Make it destructible: add engine.destructible with component.set."
                        .into(),
                });
            }
            continue;
        };
        let place = standing.place(&components);
        let (report, loaded) = judge(
            StructureFiles::Project(root),
            record.id.0,
            value,
            &components,
            &standing,
        );
        stands(&report, loaded.as_ref(), place, &mut standing);
        out.push(report);
    }
    Ok(out)
}

/// Destructible `id`, with these resolved `components` (if it is one), stands in the side
/// view's world, judged as every host judges it before standing it.
fn stand(
    root: Option<&Path>,
    id: u64,
    components: &BTreeMap<String, Value>,
    standing: &mut SideViewStanding,
) {
    let Some(value) = components.get(COMPONENT) else {
        return;
    };
    let place = standing.place(components);
    let (report, loaded) = check_full(StructureFiles::Project(root), id, value, place);
    stands(&report, loaded.as_ref(), place, standing);
}

/// What a destructible judged `report` adds to the side view's world: its bodies when it
/// stands (placed, refused for nothing), nothing otherwise.
fn stands(
    report: &StructureReport,
    loaded: Option<&(Structure, StructureDef)>,
    place: Option<Placement2d>,
    standing: &mut SideViewStanding,
) {
    let refused = report
        .findings
        .iter()
        .any(|f| f.severity == Severity::Error);
    if let (false, Some(_), Some((_, def))) = (refused, place, loaded) {
        standing.stood(def.side_view_bodies_2d());
    }
}

/// Where destructibles' cooked `*.structure.json` files are read from. Either way they pass
/// the same checks: the suffix, the [`MAX_STRUCTURE_BYTES`] cap, parsing and the structure's
/// own validation.
#[derive(Clone, Copy, Debug)]
pub enum StructureFiles<'a> {
    /// The scene's project folder, read confined to it (Studio, MCP); `None` without one.
    Project(Option<&'a Path>),
    /// The files an exported game carries, by the project-relative path the scene names
    /// (a Web game has no file system to read the project from).
    Carried(&'a BTreeMap<String, Vec<u8>>),
}

impl<'a> From<Option<&'a Path>> for StructureFiles<'a> {
    fn from(root: Option<&'a Path>) -> Self {
        Self::Project(root)
    }
}

/// Where the 2D side view stands a scene destructible: its origin, pixels, in a world of
/// `pixels_per_metre` already holding `standing` bodies. 2D-only; a destructible's structure
/// is judged against it only where it is known (the side view's range,
/// [`StructureDef::out_of_range_2d`], and the solver taking its bodies,
/// [`StructureDef::solver_refuses_2d`]).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Placement2d {
    pub origin_px: [f32; 2],
    pub pixels_per_metre: f32,
    pub standing: u32,
}

/// The world the 2D side view stands a scene's destructibles in, as Studio's Play, MCP's
/// `debug_session` and an exported game stand them: a fresh world at the default pixels per
/// metre, before any other body, one destructible at a time in scene ID order, each that
/// stands adding one body per structural piece with a box
/// ([`StructureDef::side_view_bodies_2d`]). One that does not stand, for any reason, adds
/// nothing: the view stands all of a structure or none of it. Checks before Play keep one per
/// scene, in scene ID order, so each destructible is judged where it stands.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct SideViewStanding {
    bodies: u32,
}

impl SideViewStanding {
    /// Where the next destructible, with these resolved `components`, stands: its
    /// `engine.transform`'s `xy` as the game reads it ([`crate::registry::transform_xy`]), in
    /// this world. `None` without a transform, when it has nowhere to stand.
    #[must_use]
    pub fn place(&self, components: &BTreeMap<String, Value>) -> Option<Placement2d> {
        components.get(DESTRUCTIBLE_PLACE).map(|t| Placement2d {
            origin_px: crate::registry::transform_xy(t),
            pixels_per_metre: engine_physics_rapier2d::DEFAULT_PIXELS_PER_METRE,
            standing: self.bodies,
        })
    }

    /// A destructible stood, as `bodies` bodies.
    pub fn stood(&mut self, bodies: u32) {
        self.bodies = self.bodies.saturating_add(bodies);
    }

    /// Bodies standing so far.
    #[must_use]
    pub fn bodies(&self) -> u32 {
        self.bodies
    }
}

/// Destructible `id` names neither a recipe nor a cooked structure file, so there is nothing to
/// stand: an error wherever it is judged (the inspector and the `destruction` tool, Play,
/// `debug_session`, validation and export), as every host refuses to stand it.
fn not_cooked(id: u64) -> Finding {
    Finding {
        severity: Severity::Error,
        code: "destruction.not_cooked",
        entity: id.to_string(),
        path: component_path(id, "recipe"),
        expected: "a recipe, or a cooked *.structure.json".into(),
        got: "none".into(),
        hint: "Set a recipe (brick_wall or grid), or point structure at a cooked *.structure.json."
            .into(),
    }
}

/// A destruction finding as a validation problem carries it: the same code, path, expected, got
/// and hint.
impl From<Finding> for crate::preview::ProblemFinding {
    fn from(f: Finding) -> Self {
        Self {
            code: f.code.to_owned(),
            path: f.path,
            expected: f.expected,
            got: f.got,
            hint: f.hint,
        }
    }
}

/// Destructible `id` has no `engine.transform`, so it has nowhere to stand
/// ([`destructible_has_place`]): validation and export refuse it with
/// [`DESTRUCTIBLE_NO_TRANSFORM`] before anything else about it, validation's problem carrying
/// this finding, as Studio's inspector and the `destruction` tool give it, and Studio's Play,
/// MCP's `debug_session` and the game's runtime list it with this finding among the
/// destructibles they skip.
#[must_use]
pub fn no_place(id: u64) -> Finding {
    Finding {
        severity: Severity::Error,
        code: DESTRUCTIBLE_NO_TRANSFORM,
        entity: id.to_string(),
        path: format!("scene/entities/{id}/components/{DESTRUCTIBLE_PLACE}"),
        expected: format!("an {DESTRUCTIBLE_PLACE}"),
        got: "none".into(),
        hint: "Give it a position.".into(),
    }
}

/// Destructible `id`, with these resolved `components`, judged as Studio's inspector and the
/// `destruction` tool show it, in the order export judges it: with nowhere to stand, that
/// leads, and its structure is not judged or analysed, as validation and export do not judge
/// it; settings that do not read are still reported after it, as validation reports them beside
/// it. Placed, its structure is judged where the side view stands it ([`check_full`]).
fn judge(
    files: StructureFiles<'_>,
    id: u64,
    value: &Value,
    components: &BTreeMap<String, Value>,
    standing: &SideViewStanding,
) -> (StructureReport, Option<(Structure, StructureDef)>) {
    if !destructible_has_place(components) {
        let Ok(settings) = serde_json::from_value::<Destructible>(value.clone()) else {
            // `check_full` reports settings that do not read, and nothing more.
            let (mut report, _) = check_full(files, id, value, None);
            report.findings.insert(0, no_place(id));
            return (report, None);
        };
        let report = StructureReport {
            entity: id.to_string(),
            preset: settings.preset,
            material: settings.material,
            structure: settings.structure,
            findings: vec![no_place(id)],
            analysis: None,
        };
        return (report, None);
    }
    check_full(files, id, value, standing.place(components))
}

/// The report, plus the structure when it loaded and passed its data checks. With `place`,
/// where the side view stands it is judged too.
fn check_full(
    files: StructureFiles<'_>,
    id: u64,
    value: &Value,
    place: Option<Placement2d>,
) -> (StructureReport, Option<(Structure, StructureDef)>) {
    let entity = id.to_string();
    let finding = |severity, code, path: String, expected: &str, got: String, hint: &str| Finding {
        severity,
        code,
        entity: entity.clone(),
        path,
        expected: expected.into(),
        got,
        hint: hint.into(),
    };
    let settings = match serde_json::from_value::<Destructible>(value.clone()) {
        Ok(s) => s,
        Err(e) => {
            let report = StructureReport {
                entity: entity.clone(),
                preset: default_preset(),
                material: default_material(),
                structure: String::new(),
                findings: vec![finding(
                    Severity::Error,
                    "destruction.component_invalid",
                    format!("scene/entities/{id}/components/{COMPONENT}"),
                    "preset, material, structure and recipe fields",
                    e.to_string(),
                    "Fix the component in the inspector or with component.set.",
                )],
                analysis: None,
            };
            return (report, None);
        }
    };
    let mut report = StructureReport {
        entity: entity.clone(),
        preset: settings.preset,
        material: settings.material,
        structure: settings.structure.clone(),
        findings: Vec::new(),
        analysis: None,
    };
    let rel = settings.structure.as_str();
    let (def, source) = match (&settings.recipe, rel.is_empty()) {
        (Some(_), false) => {
            report.findings.push(finding(
                Severity::Error,
                "destruction.source_conflict",
                component_path(id, "recipe"),
                "a recipe or a cooked structure file, not both",
                format!("recipe and {rel}"),
                "Clear the recipe to use the file, or clear structure to cook the recipe.",
            ));
            return (report, None);
        }
        (Some(recipe), true) => {
            let spec = CookSpec {
                recipe: recipe.clone(),
                material: settings.material,
                origin: [0.0; 3],
            };
            match spec.cook(StructureId(id)) {
                Ok(def) => (def, component_path(id, "recipe")),
                Err(i) => {
                    report.findings.push(Finding {
                        severity: Severity::Error,
                        code: i.code,
                        entity: entity.clone(),
                        path: format!("{}#{}", component_path(id, "recipe"), i.path),
                        expected: i.expected,
                        got: i.got,
                        hint: i.hint,
                    });
                    return (report, None);
                }
            }
        }
        (None, true) => {
            report.findings.push(not_cooked(id));
            return (report, None);
        }
        (None, false) => match load(files, rel) {
            // The structure is named by its owning entity, whatever ID the file was cooked with.
            Ok(def) => (
                StructureDef {
                    id: StructureId(id),
                    ..def
                },
                rel.to_owned(),
            ),
            Err((code, expected, got, hint)) => {
                report.findings.push(finding(
                    Severity::Error,
                    code,
                    component_path(id, "structure"),
                    expected,
                    got,
                    hint,
                ));
                return (report, None);
            }
        },
    };
    let structural = settings.preset.structural();
    let checked = def.check();
    let data_ok = checked.is_empty();
    let issues = if structural && data_ok {
        def.validate()
    } else {
        checked
    };
    report.findings.extend(issues.into_iter().map(|i| Finding {
        severity: Severity::Error,
        code: i.code,
        entity: entity.clone(),
        path: format!("{source}#{}", i.path),
        expected: i.expected,
        got: i.got,
        hint: i.hint,
    }));
    if !data_ok {
        return (report, None);
    }
    // A structure the side view cannot stand is still analysed (and can be previewed), but
    // every stand of it is refused with this, in Play and export alike. Judged after the
    // checks above, as `SideView2d::build` judges it after `check`: a structure refused for
    // anything else is refused for that alone. Then in the view's order: gravity not along
    // -y, then a structural piece with no shape, then, where its placement is known, a piece
    // beyond the side view's range, as the view judges it before spawning. The gravity and
    // range rules are 2D-only (a 3D view stands any gravity, with its own limits); they apply
    // here because a scene destructible is stood by the 2D side view and nothing else:
    // Studio's Play, MCP's `debug_session` and the exported game.
    let refused = report
        .findings
        .iter()
        .any(|f| f.severity == Severity::Error);
    let side_view = def
        .not_side_view()
        .or_else(|| def.shapeless())
        .or_else(|| place.and_then(|p| def.out_of_range_2d(p.origin_px, p.pixels_per_metre)))
        .or_else(|| place.and_then(|p| def.solver_refuses_2d(p.pixels_per_metre, p.standing)));
    if !refused && let Some(i) = side_view {
        report.findings.push(Finding {
            severity: Severity::Error,
            code: i.code,
            entity: entity.clone(),
            // The solver names the body it refuses, which is no place in the source.
            path: if i.code == SOLVER_REFUSED {
                i.path
            } else {
                format!("{source}#{}", i.path)
            },
            expected: i.expected,
            got: i.got,
            hint: i.hint,
        });
    }
    // `new` refuses only what `check` found, which returned above; should it refuse anyway,
    // that is an error too, so a report with no structure always says why.
    let structure = match Structure::new(&def) {
        Ok(structure) => structure,
        Err(issues) => {
            report.findings.extend(issues.into_iter().map(|i| Finding {
                severity: Severity::Error,
                code: i.code,
                entity: entity.clone(),
                path: format!("{source}#{}", i.path),
                expected: i.expected,
                got: i.got,
                hint: i.hint,
            }));
            return (report, None);
        }
    };
    report.analysis = Some(summarize(
        &def,
        &structure,
        &structure.analyze(),
        settings.preset,
    ));
    (report, Some((structure, def)))
}

fn summarize(
    def: &StructureDef,
    structure: &Structure,
    analysis: &Analysis,
    preset: Preset,
) -> Summary {
    let mut weak: Vec<BondLoad> = analysis.loads.clone();
    weak.sort_by(|a, b| {
        b.utilisation
            .total_cmp(&a.utilisation)
            .then(a.bond.cmp(&b.bond))
    });
    weak.truncate(usize::try_from(MAX_WEAK_POINTS).unwrap_or(usize::MAX));
    let count = |n: usize| u32::try_from(n).unwrap_or(u32::MAX);
    let units = u64::from(preset.budgets_3d(false).analysis_units_per_tick.max(1));
    Summary {
        cooked_hash: format!("{:016x}", structure.cooked_hash()),
        pieces: count(def.pieces.len()),
        anchors: count(def.pieces.iter().filter(|p| p.role == Role::Anchor).count()),
        bonds: count(def.bonds.len()),
        mass_kg: def.pieces.iter().map(|p| p.mass_kg).sum(),
        centre_m: centre(def),
        overloaded: count(analysis.overloaded().count()),
        unsupported: analysis.unsupported.clone(),
        islands: analysis.islands.clone(),
        weak_points: weak,
        analysis_units: analysis.work,
        analysis_ticks: if preset.structural() {
            analysis.work.div_ceil(units)
        } else {
            0
        },
        budgets_2d: preset.budgets_2d(false),
        budgets_3d: preset.budgets_3d(false),
        budgets_2d_weak: preset.budgets_2d(true),
        budgets_3d_weak: preset.budgets_3d(true),
    }
}

fn centre(def: &StructureDef) -> [f64; 3] {
    let mut sum = [0.0; 3];
    let mut mass = 0.0;
    for p in def.pieces.iter().filter(|p| p.role == Role::Structural) {
        for (s, c) in sum.iter_mut().zip(p.centre_of_mass) {
            *s += c * p.mass_kg;
        }
        mass += p.mass_kg;
    }
    if mass > 0.0 {
        sum.map(|s| s / mass)
    } else {
        sum
    }
}

/// The cooked structure of destructible `id` with settings `d`: cooked from its recipe or
/// read from its structure file, named by the entity, and checked as the inspector checks it,
/// with where the side view stands it (`place`) when that is known. Studio's Play and MCP's
/// `debug_session` stand destructibles from this. Refused with the inspector's error findings
/// when the structure cannot be used.
pub fn cooked(
    root: Option<&Path>,
    id: u64,
    d: &Destructible,
    place: Option<Placement2d>,
) -> Result<StructureDef, Vec<Finding>> {
    cooked_from(StructureFiles::Project(root), id, d, place)
}

/// [`cooked`], reading a cooked structure file from `files`: the project, or the files an
/// exported game carries.
pub fn cooked_from(
    files: StructureFiles<'_>,
    id: u64,
    d: &Destructible,
    place: Option<Placement2d>,
) -> Result<StructureDef, Vec<Finding>> {
    let value = serde_json::to_value(d).map_err(|e| {
        vec![Finding {
            severity: Severity::Error,
            code: "destruction.component_invalid",
            entity: id.to_string(),
            path: format!("scene/entities/{id}/components/{COMPONENT}"),
            expected: "serialisable settings".into(),
            got: e.to_string(),
            hint: "Fix the component in the inspector or with component.set.".into(),
        }]
    })?;
    let (report, loaded) = check_full(files, id, &value, place);
    let errors: Vec<Finding> = report
        .findings
        .into_iter()
        .filter(|f| f.severity == Severity::Error)
        .collect();
    match loaded {
        // A structure file may be shared by several entities: in a running world each is
        // its own structure, named by its entity.
        Some((_, def)) if errors.is_empty() => Ok(StructureDef {
            id: StructureId(id),
            ..def
        }),
        // A check with no structure always reports an error (`check_full`); this keeps the
        // refusal non-empty all the same.
        _ if errors.is_empty() => Err(vec![not_cooked(id)]),
        _ => Err(errors),
    }
}

/// Most hits one preview applies.
pub const MAX_PREVIEW_HITS: u32 = 64;

/// What a sandboxed set of hits does to one destructible. The scene is never changed.
#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct Preview {
    pub entity: String,
    /// Findings about the destructible; with an error there is no structure to hit.
    pub findings: Vec<Finding>,
    /// The journal the hits produce: each damage, the bonds it broke, then what came loose.
    pub events: Vec<JournalEvent>,
    pub bonds_broken: u32,
    pub pieces_loose: u32,
    /// The structure after the hits.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub analysis: Option<Summary>,
}

/// Apply `hits` to a sandbox copy of `entity`'s structure, at ticks 1, 2, ..., then analyse
/// it within the preset's budget and report what came loose. Studio's Test and MCP
/// `destruction` (operation preview) share it. Refuses more than [`MAX_PREVIEW_HITS`] hits and any hit
/// the structure refuses.
pub fn preview(
    root: Option<&Path>,
    doc: &SceneDocument,
    registry: &ComponentRegistry,
    prefabs: &PrefabRegistry,
    entity: SceneEntityId,
    hits: &[Hit],
) -> Result<Preview, LookupError> {
    if u32::try_from(hits.len()).map_or(true, |n| n > MAX_PREVIEW_HITS) {
        return Err(LookupError {
            code: "too_many_hits",
            message: format!("{} hits", hits.len()),
            path: "hits".into(),
            hint: "Preview at most 64 hits at a time.".into(),
        });
    }
    let (value, components, standing) = lookup(root, doc, registry, prefabs, entity)?;
    let (report, loaded) = judge(
        StructureFiles::Project(root),
        entity.0,
        &value,
        &components,
        &standing,
    );
    let mut out = Preview {
        entity: report.entity,
        findings: report.findings,
        events: Vec::new(),
        bonds_broken: 0,
        pieces_loose: 0,
        analysis: None,
    };
    let Some((mut structure, def)) = loaded else {
        return Ok(out);
    };
    for (tick, hit) in (1u64..).zip(hits) {
        let events = structure.damage(tick, hit).map_err(|i| LookupError {
            code: i.code,
            message: format!("expected {}, got {}", i.expected, i.got),
            path: format!("hits/{}", tick - 1),
            hint: i.hint,
        })?;
        out.events.extend(events);
    }
    let mut set = StructureSet::default();
    set.insert(structure.clone());
    let units = report
        .preset
        .budgets_3d(false)
        .analysis_units_per_tick
        .max(1);
    while set.dirty() > 0 {
        set.tick(units);
    }
    let analysis = set
        .analysis(structure.id())
        .cloned()
        .unwrap_or_else(|| structure.analyze());
    let end = u64::try_from(hits.len())
        .unwrap_or(u64::MAX)
        .saturating_add(1);
    out.events
        .extend(structure.detach(end, &analysis).unwrap_or_default());
    let count = |n: usize| u32::try_from(n).unwrap_or(u32::MAX);
    out.bonds_broken = count(
        out.events
            .iter()
            .filter(|e| matches!(e, JournalEvent::BondBroken { .. }))
            .count(),
    );
    out.pieces_loose = count(
        out.events
            .iter()
            .map(|e| match e {
                JournalEvent::Detached { island, .. } => island.len(),
                _ => 0,
            })
            .sum(),
    );
    out.analysis = Some(summarize(&def, &structure, &analysis, report.preset));
    Ok(out)
}

/// Entity `entity`'s resolved `engine.destructible`, its resolved components, and the side
/// view's world after the destructibles before it.
fn lookup(
    root: Option<&Path>,
    doc: &SceneDocument,
    registry: &ComponentRegistry,
    prefabs: &PrefabRegistry,
    entity: SceneEntityId,
) -> Result<(Value, BTreeMap<String, Value>, SideViewStanding), LookupError> {
    let record = doc.entities.get(&entity).ok_or_else(|| LookupError {
        code: "unknown_entity",
        message: format!("Scene entity {} does not exist", entity.0),
        path: format!("scene/entities/{}", entity.0),
        hint: "Read the entities in scene_summary.".into(),
    })?;
    let components = record
        .resolve_components(registry, prefabs)
        .map_err(|e| LookupError {
            code: "scene_error",
            message: e.to_string(),
            path: format!("scene/entities/{}", entity.0),
            hint: "Fix the entity's prefab so its components resolve.".into(),
        })?;
    let mut standing = SideViewStanding::default();
    for record in doc.entities.range(..entity).map(|(_, r)| r) {
        if let Ok(components) = record.resolve_components(registry, prefabs) {
            stand(root, record.id.0, &components, &mut standing);
        }
    }
    let value = components
        .get(COMPONENT)
        .cloned()
        .ok_or_else(|| LookupError {
            code: "not_destructible",
            message: format!("Scene entity {} has no {COMPONENT}", entity.0),
            path: format!("scene/entities/{}/components", entity.0),
            hint: "Make it destructible: add engine.destructible with component.set.".into(),
        })?;
    Ok((value, components, standing))
}

type LoadError = (&'static str, &'static str, String, &'static str);

/// Read and parse a cooked structure from `files`, bounded.
fn load(files: StructureFiles<'_>, rel: &str) -> Result<StructureDef, LoadError> {
    if !rel.ends_with(STRUCTURE_SUFFIX) {
        return Err((
            "destruction.structure_path",
            "a project-relative *.structure.json",
            rel.to_owned(),
            "Point structure at a cooked *.structure.json file.",
        ));
    }
    let bytes = match files {
        StructureFiles::Project(root) => read_structure(root, rel)?,
        StructureFiles::Carried(carried) => {
            let Some(bytes) = carried.get(rel) else {
                return Err((
                    "destruction.structure_missing",
                    "a cooked structure file carried with the game",
                    format!("{rel} is not carried"),
                    "Export the scene again so the game carries its cooked structures.",
                ));
            };
            if u64::try_from(bytes.len()).unwrap_or(u64::MAX) > MAX_STRUCTURE_BYTES {
                return Err(too_large(format!("more than {MAX_STRUCTURE_BYTES} bytes")));
            }
            bytes.clone()
        }
    };
    serde_json::from_slice(&bytes).map_err(|e| {
        (
            "destruction.structure_invalid",
            "a cooked structure (gravity, materials, pieces, bonds)",
            e.to_string(),
            "Recook the structure; the file is not a valid cooked structure.",
        )
    })
}

fn too_large(got: String) -> LoadError {
    (
        "destruction.structure_too_large",
        "a file within the cooked structure limit",
        got,
        "Split the structure into several destructibles.",
    )
}

/// The bytes of the cooked structure file `rel` in the project at `root`, read confined to
/// the project and bounded by [`MAX_STRUCTURE_BYTES`]; refused as the inspector refuses it.
pub fn structure_bytes(root: &Path, rel: &str) -> Result<Vec<u8>, Box<Finding>> {
    read_structure(Some(root), rel).map_err(|(code, expected, got, hint)| {
        Box::new(Finding {
            severity: Severity::Error,
            code,
            entity: String::new(),
            path: rel.to_owned(),
            expected: expected.into(),
            got,
            hint: hint.into(),
        })
    })
}

fn read_structure(root: Option<&Path>, rel: &str) -> Result<Vec<u8>, LoadError> {
    let Some(root) = root else {
        return Err((
            "destruction.no_project",
            "an open project folder",
            "none".into(),
            "Open the scene's project folder to read its cooked structures.",
        ));
    };
    let path = crate::project_path::confined_join(root, rel).map_err(|e| {
        (
            "destruction.structure_path",
            "a project-relative path inside the project",
            e,
            "Point structure at a file inside the project.",
        )
    })?;
    read_bounded(&path).map_err(|(code, got)| {
        if code == "destruction.structure_too_large" {
            too_large(got)
        } else {
            (
                code,
                "a readable cooked structure file",
                got,
                "Cook the structure, or fix the path.",
            )
        }
    })
}

#[cfg(not(target_family = "wasm"))]
fn read_bounded(path: &Path) -> Result<Vec<u8>, (&'static str, String)> {
    use std::io::Read;
    let missing = |e: std::io::Error| ("destruction.structure_missing", e.to_string());
    let file = std::fs::File::open(path).map_err(missing)?;
    let meta = file.metadata().map_err(missing)?;
    if !meta.is_file() {
        return Err(("destruction.structure_missing", "not a file".into()));
    }
    let len = meta.len();
    if len > MAX_STRUCTURE_BYTES {
        return Err((
            "destruction.structure_too_large",
            format!("{len} bytes, over {MAX_STRUCTURE_BYTES}"),
        ));
    }
    let mut bytes = Vec::new();
    file.take(MAX_STRUCTURE_BYTES + 1)
        .read_to_end(&mut bytes)
        .map_err(missing)?;
    if u64::try_from(bytes.len()).unwrap_or(u64::MAX) > MAX_STRUCTURE_BYTES {
        return Err((
            "destruction.structure_too_large",
            format!("more than {MAX_STRUCTURE_BYTES} bytes"),
        ));
    }
    Ok(bytes)
}

#[cfg(target_family = "wasm")]
fn read_bounded(_: &Path) -> Result<Vec<u8>, (&'static str, String)> {
    Err((
        "destruction.structure_missing",
        "no project files in the browser".into(),
    ))
}
