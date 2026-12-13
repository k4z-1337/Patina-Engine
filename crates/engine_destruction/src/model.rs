//! The cooked structure model and its validation.
//!
//! A [`StructureDef`] is what cooking produces for one destructible structure: its pieces
//! (with mass and centre of mass), its anchors, and the bonds between them (contact point,
//! direction, contact area, material). Validation reports every problem as an [`Issue`] with
//! a stable code, the path of the offending value, what was expected, what was found and how
//! to fix it. A structure that would fall down on load is an authoring error, reported the
//! same way.
use crate::{
    ids::{BondId, PieceId, StructureId},
    material::Material,
    vector::{finite, length},
};
use serde::{Deserialize, Serialize};
use std::collections::BTreeSet;

/// Most pieces one structure may hold (policy, raised by decision).
pub const MAX_PIECES: u32 = 65_536;
/// Most bonds one structure may hold (policy).
pub const MAX_BONDS: u32 = 262_144;
/// Most bonds one piece may have (policy); keeps one piece's analysis cost bounded.
pub const MAX_BONDS_PER_PIECE: u32 = 64;
/// Lightest a structural piece may be, kilograms.
pub const MIN_PIECE_MASS_KG: f64 = 1.0e-3;
/// Heaviest a structural piece may be, kilograms.
pub const MAX_PIECE_MASS_KG: f64 = 1.0e9;

/// One cooked destructible structure. Units are metres, kilograms and seconds.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct StructureDef {
    pub id: StructureId,
    /// Gravity, metres per second squared, e.g. `[0, -9.81, 0]`. Any direction: the graph
    /// does not assume an up axis, so 2D side views and 3D share it.
    pub gravity: [f64; 3],
    pub materials: Vec<Material>,
    pub pieces: Vec<PieceDef>,
    pub bonds: Vec<BondDef>,
}

/// What a piece does in the structure.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Role {
    /// Ground, foundation, terrain or explicitly indestructible structure: load ends here.
    Anchor,
    /// A piece that has to be held up.
    Structural,
}

/// One cooked piece.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct PieceDef {
    pub id: PieceId,
    pub role: Role,
    /// Index into [`StructureDef::materials`].
    pub material: u16,
    /// Ignored for anchors.
    pub mass_kg: f64,
    pub centre_of_mass: [f64; 3],
    /// The piece's collision and render shape, centred on `centre_of_mass` in structure
    /// space. `None` for anchors and for structures cooked before pieces had shapes; such
    /// pieces cannot come loose as bodies.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub shape: Option<PieceShape>,
}

/// Largest half extent of a piece, in metres.
pub const MAX_PIECE_HALF_M: f64 = 500.0;

/// A piece's shape. Dimension-agnostic: a side view uses `x` and `y` and keeps `z` as depth.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case", deny_unknown_fields)]
pub enum PieceShape {
    /// An axis-aligned box with these half extents.
    Box { half_m: [f64; 3] },
}

/// One bond between two pieces.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct BondDef {
    pub id: BondId,
    pub a: PieceId,
    pub b: PieceId,
    /// Centre of the contact, metres.
    pub contact: [f64; 3],
    /// Unit direction across the contact, from `a` toward `b`.
    pub normal: [f64; 3],
    /// Contact area, square metres.
    pub area_m2: f64,
    /// Index into [`StructureDef::materials`]: what the joint is made of (usually the
    /// weaker of the two pieces).
    pub material: u16,
}

/// Farthest from the world origin, in pixels, a 2D side view places anything: within `f32`
/// precision for the solver. A policy limit.
#[cfg(feature = "side-view-2d")]
pub const MAX_SIDE_VIEW_PX: f64 = 1_000_000.0;

/// A validation problem, structured for agents: stable code, path, expected, got, fix hint.
#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct Issue {
    /// Stable error code, `destruction.*`.
    pub code: &'static str,
    /// Path of the offending value, e.g. `bonds[3].area_m2`.
    pub path: String,
    pub expected: String,
    pub got: String,
    pub hint: String,
}

impl Issue {
    pub(crate) fn new(
        code: &'static str,
        path: impl Into<String>,
        expected: impl Into<String>,
        got: impl Into<String>,
        hint: impl Into<String>,
    ) -> Self {
        Self {
            code,
            path: path.into(),
            expected: expected.into(),
            got: got.into(),
            hint: hint.into(),
        }
    }

    /// Structural piece `index` (in `pieces`) has no shape, so no side view, 2D or 3D, can stand
    /// it: each stands one box per structural piece.
    #[must_use]
    pub fn shapeless_piece(index: usize) -> Self {
        Self::new(
            "destruction.shapeless_piece",
            format!("pieces[{index}].shape"),
            "a shape on every structural piece",
            "none",
            "Recook the structure; recipes give every piece a shape.",
        )
    }

    /// A value a 2D side view would place `got` pixels from the world origin, beyond
    /// [`MAX_SIDE_VIEW_PX`], at `path` in the structure.
    #[cfg(feature = "side-view-2d")]
    #[must_use]
    pub fn out_of_range_2d(path: impl Into<String>, got: f64) -> Self {
        Self::new(
            "destruction.out_of_range_2d",
            path,
            "within 1,000,000 px of the world origin",
            got.to_string(),
            "Move the structure nearer the origin, or use fewer pixels per metre.",
        )
    }

    /// The 2D solver refused body `body` ([`side_view_body_2d`]) with `got`, its own words.
    #[cfg(feature = "side-view-2d")]
    #[must_use]
    pub fn solver_refused(body: impl Into<String>, got: impl Into<String>) -> Self {
        Self::new(
            "destruction.solver_refused",
            body,
            "a body the 2D solver accepts",
            got,
            "Check the piece sizes and the world's pixels per metre.",
        )
    }
}

/// The name of the fixed body a 2D side view stands piece `piece` of structure `id` as.
#[cfg(feature = "side-view-2d")]
#[must_use]
pub fn side_view_body_2d(id: StructureId, piece: PieceId) -> String {
    format!("destruct-{}-p{}", id.0, piece.0)
}

/// `v` pixels as a 2D side view places it: rounded to the nearest `f32`, refused
/// ([`Issue::out_of_range_2d`] at `path`) when not finite or beyond [`MAX_SIDE_VIEW_PX`].
#[cfg(feature = "side-view-2d")]
pub fn side_view_px(v: f64, path: impl FnOnce() -> String) -> Result<f32, Issue> {
    if !(v.is_finite() && v.abs() <= MAX_SIDE_VIEW_PX) {
        return Err(Issue::out_of_range_2d(path(), v));
    }
    #[allow(
        clippy::cast_possible_truncation,
        reason = "bounded to 1e6 above, so this rounds to the nearest f32 and cannot overflow"
    )]
    Ok(v as f32)
}

/// The fixed body a 2D side view stands structural piece `piece` of structure `id` as: a box
/// `half_m` wide and high (`z` is depth) at `ppm` pixels per metre, with the solver's default
/// collider otherwise. Refused when a half extent is beyond the view's range.
#[cfg(feature = "side-view-2d")]
pub fn side_view_fixed_body_2d(
    id: StructureId,
    piece: PieceId,
    half_m: [f64; 3],
    ppm: f64,
) -> Result<engine_physics_rapier2d::RigidBody2d, Issue> {
    use engine_physics_rapier2d::{BodyKind, Collider2d, RigidBody2d, Shape};
    let half = |a| move || format!("pieces[id={}].shape.half_m[{a}]", piece.0);
    Ok(RigidBody2d {
        id: side_view_body_2d(id, piece),
        kind: BodyKind::Fixed,
        collider: Collider2d {
            shape: Shape::Box {
                half: [
                    side_view_px(half_m[0] * ppm, half(0))?,
                    side_view_px(half_m[1] * ppm, half(1))?,
                ],
            },
            ..Collider2d::default()
        },
        ..RigidBody2d::default()
    })
}

fn count(n: usize) -> u64 {
    u64::try_from(n).unwrap_or(u64::MAX)
}

impl StructureDef {
    /// The first structural piece with no shape ([`Issue::shapeless_piece`]), which keeps the
    /// structure from standing in a world: the 2D and 3D side views stand a box per structural
    /// piece. Anchors and other pieces need none. The structure can still be built and analysed.
    #[must_use]
    pub fn shapeless(&self) -> Option<Issue> {
        self.pieces
            .iter()
            .position(|p| p.role == Role::Structural && p.shape.is_none())
            .map(Issue::shapeless_piece)
    }

    /// Why a 2D side view cannot stand this structure: its gravity is not along -y, as recipes
    /// cook it, so its "up" is not the view's. A 2D-only judgement, built only with the
    /// `side-view-2d` feature: a 3D view stands any gravity, so it is no part of
    /// [`Self::check`] or [`Self::validate`]. Zero or non-finite gravity is [`Self::check`]'s.
    #[cfg(feature = "side-view-2d")]
    #[must_use]
    pub fn not_side_view(&self) -> Option<Issue> {
        let g = self.gravity;
        (!(g[0] == 0.0 && g[2] == 0.0 && g[1] < 0.0)).then(|| {
            Issue::new(
                "destruction.not_side_view",
                "gravity",
                "gravity along -y, as recipes cook it",
                format!("{g:?}"),
                "A side view stands structures cooked with y up.",
            )
        })
    }

    /// The first value a 2D side view would place beyond [`MAX_SIDE_VIEW_PX`] standing this
    /// structure with its origin at `origin_px` in a world of `ppm` pixels per metre
    /// ([`Issue::out_of_range_2d`]): for each structural piece with a box, in piece ID order,
    /// its half width and height, then its centre (pixels run y down). A 2D-only judgement
    /// that turns on where the structure is placed, built only with the `side-view-2d`
    /// feature: it is no part of [`Self::check`] or [`Self::validate`], and a 3D view has its
    /// own limits.
    #[cfg(feature = "side-view-2d")]
    #[must_use]
    pub fn out_of_range_2d(&self, origin_px: [f32; 2], ppm: f32) -> Option<Issue> {
        let ppm = f64::from(ppm);
        let origin = origin_px.map(f64::from);
        let beyond = |v: f64| !(v.is_finite() && v.abs() <= MAX_SIDE_VIEW_PX);
        for (id, centre, half) in self.side_view_boxes() {
            for (a, v) in [(0, half[0] * ppm), (1, half[1] * ppm)] {
                if beyond(v) {
                    let path = format!("pieces[id={}].shape.half_m[{a}]", id.0);
                    return Some(Issue::out_of_range_2d(path, v));
                }
            }
            for (a, v) in [
                (0, origin[0] + centre[0] * ppm),
                (1, origin[1] - centre[1] * ppm),
            ] {
                if beyond(v) {
                    let path = format!("pieces[id={}].centre_of_mass[{a}]", id.0);
                    return Some(Issue::out_of_range_2d(path, v));
                }
            }
        }
        None
    }

    /// The bodies a 2D side view stands this structure as, in piece ID order: each structural
    /// piece with a box, its ID, centre and half extents.
    #[cfg(feature = "side-view-2d")]
    fn side_view_boxes(&self) -> Vec<(PieceId, [f64; 3], [f64; 3])> {
        let mut boxes: Vec<_> = self
            .pieces
            .iter()
            .filter(|p| p.role == Role::Structural)
            .filter_map(|p| {
                let Some(PieceShape::Box { half_m }) = &p.shape else {
                    return None;
                };
                Some((p.id, p.centre_of_mass, *half_m))
            })
            .collect();
        boxes.sort_by_key(|(id, _, _)| *id);
        boxes
    }

    /// How many bodies a 2D side view stands this structure as: one fixed box per structural
    /// piece with a box. A world counts them against its
    /// [`engine_physics_rapier2d::MAX_BODIES`] once it stands.
    #[cfg(feature = "side-view-2d")]
    #[must_use]
    pub fn side_view_bodies_2d(&self) -> u32 {
        let n = self
            .pieces
            .iter()
            .filter(|p| {
                p.role == Role::Structural && matches!(p.shape, Some(PieceShape::Box { .. }))
            })
            .count();
        u32::try_from(n).unwrap_or(u32::MAX)
    }

    /// The first body the 2D solver would refuse as a 2D side view stands this structure, at
    /// `ppm` pixels per metre in a world already holding `standing` bodies
    /// ([`Issue::solver_refused`], in the solver's own words): for each structural piece with
    /// a box, in piece ID order, as the view spawns them, its fixed body
    /// ([`side_view_fixed_body_2d`]) failing the solver's own check (a half extent outside
    /// what it accepts), then the world having no room for it
    /// ([`engine_physics_rapier2d::MAX_BODIES`]). Judged without a solver, after
    /// [`Self::out_of_range_2d`], as the view judges it before spawning: where nothing is out
    /// of range, the solver refuses nothing else of a fixed box in a world. A 2D-only
    /// judgement, built only with the `side-view-2d` feature: no part of [`Self::check`] or
    /// [`Self::validate`], and a 3D view has its own solver.
    #[cfg(feature = "side-view-2d")]
    #[must_use]
    pub fn solver_refuses_2d(&self, ppm: f32, standing: u32) -> Option<Issue> {
        let ppm = f64::from(ppm);
        let room = u64::from(engine_physics_rapier2d::MAX_BODIES);
        for (n, (piece, _, half)) in self.side_view_boxes().into_iter().enumerate() {
            let body = match side_view_fixed_body_2d(self.id, piece, half, ppm) {
                Ok(body) => body,
                Err(i) => return Some(i),
            };
            if let Err(e) = body.validate() {
                return Some(Issue::solver_refused(body.id, e));
            }
            if u64::from(standing).saturating_add(count(n)) >= room {
                let got = engine_physics_rapier2d::body_refused(&body.id);
                return Some(Issue::solver_refused(body.id, got));
            }
        }
        None
    }

    /// Problems with the data itself: limits, unknown references, non-finite or impossible
    /// numbers. Empty when the structure can be built; [`Self::validate`] adds load checks.
    #[must_use]
    pub fn check(&self) -> Vec<Issue> {
        let mut out = Vec::new();
        if !finite(self.gravity) || length(self.gravity) <= 0.0 {
            out.push(Issue::new(
                "destruction.bad_gravity",
                "gravity",
                "a finite, non-zero vector",
                format!("{:?}", self.gravity),
                "Set gravity to the world's, e.g. [0, -9.81, 0].",
            ));
        }
        if count(self.pieces.len()) > u64::from(MAX_PIECES) {
            out.push(Issue::new(
                "destruction.too_many_pieces",
                "pieces",
                format!("at most {MAX_PIECES}"),
                self.pieces.len().to_string(),
                "Split the structure, or cook it with coarser pieces.",
            ));
        }
        if count(self.bonds.len()) > u64::from(MAX_BONDS) {
            out.push(Issue::new(
                "destruction.too_many_bonds",
                "bonds",
                format!("at most {MAX_BONDS}"),
                self.bonds.len().to_string(),
                "Split the structure, or cook it with coarser pieces.",
            ));
        }
        for (i, m) in self.materials.iter().enumerate() {
            for (field, v) in [
                ("density_kg_m3", m.density_kg_m3),
                ("compressive_pa", m.compressive_pa),
                ("tensile_pa", m.tensile_pa),
                ("shear_pa", m.shear_pa),
            ] {
                if !(v.is_finite() && v > 0.0) {
                    out.push(Issue::new(
                        "destruction.bad_material",
                        format!("materials[{i}].{field}"),
                        "a finite number above zero",
                        v.to_string(),
                        "Start from a material preset and adjust it.",
                    ));
                }
            }
        }
        let material_ok = |m: u16| usize::from(m) < self.materials.len();
        let mut ids = BTreeSet::new();
        for (i, p) in self.pieces.iter().enumerate() {
            if !ids.insert(p.id) {
                out.push(Issue::new(
                    "destruction.duplicate_piece",
                    format!("pieces[{i}].id"),
                    "an ID no other piece has",
                    p.id.0.to_string(),
                    "Recook the structure; piece IDs are assigned at cook time.",
                ));
            }
            if !material_ok(p.material) {
                out.push(Issue::new(
                    "destruction.unknown_material",
                    format!("pieces[{i}].material"),
                    format!("below {}", self.materials.len()),
                    p.material.to_string(),
                    "Add the material, or pick one of the structure's materials.",
                ));
            }
            if !finite(p.centre_of_mass) {
                out.push(Issue::new(
                    "destruction.non_finite",
                    format!("pieces[{i}].centre_of_mass"),
                    "finite coordinates",
                    format!("{:?}", p.centre_of_mass),
                    "Recook the piece.",
                ));
            }
            if let Some(PieceShape::Box { half_m }) = &p.shape
                && !half_m
                    .iter()
                    .all(|h| h.is_finite() && *h > 0.0 && *h <= MAX_PIECE_HALF_M)
            {
                out.push(Issue::new(
                    "destruction.bad_shape",
                    format!("pieces[{i}].shape.half_m"),
                    format!("three half extents above 0 and at most {MAX_PIECE_HALF_M} m"),
                    format!("{half_m:?}"),
                    "Recook the piece.",
                ));
            }
            if p.role == Role::Structural
                && !(p.mass_kg.is_finite()
                    && (MIN_PIECE_MASS_KG..=MAX_PIECE_MASS_KG).contains(&p.mass_kg))
            {
                out.push(Issue::new(
                    "destruction.absurd_mass",
                    format!("pieces[{i}].mass_kg"),
                    format!("{MIN_PIECE_MASS_KG} to {MAX_PIECE_MASS_KG} kg"),
                    p.mass_kg.to_string(),
                    "Check the piece's scale and material density.",
                ));
            }
        }
        let mut bond_ids = BTreeSet::new();
        let mut degree = std::collections::BTreeMap::<PieceId, u32>::new();
        for (i, b) in self.bonds.iter().enumerate() {
            if !bond_ids.insert(b.id) {
                out.push(Issue::new(
                    "destruction.duplicate_bond",
                    format!("bonds[{i}].id"),
                    "an ID no other bond has",
                    b.id.0.to_string(),
                    "Recook the structure; bond IDs are assigned at cook time.",
                ));
            }
            for (field, piece) in [("a", b.a), ("b", b.b)] {
                if !ids.contains(&piece) {
                    out.push(Issue::new(
                        "destruction.unknown_piece",
                        format!("bonds[{i}].{field}"),
                        "the ID of a piece in this structure",
                        piece.0.to_string(),
                        "Bond only pieces of the same structure.",
                    ));
                }
                let d = degree.entry(piece).or_default();
                *d = d.saturating_add(1);
            }
            if b.a == b.b {
                out.push(Issue::new(
                    "destruction.self_bond",
                    format!("bonds[{i}]"),
                    "two different pieces",
                    format!("{} to itself", b.a),
                    "Remove the bond.",
                ));
            }
            if !material_ok(b.material) {
                out.push(Issue::new(
                    "destruction.unknown_material",
                    format!("bonds[{i}].material"),
                    format!("below {}", self.materials.len()),
                    b.material.to_string(),
                    "Add the material, or pick one of the structure's materials.",
                ));
            }
            if !(b.area_m2.is_finite() && b.area_m2 > 0.0) {
                out.push(Issue::new(
                    "destruction.bad_area",
                    format!("bonds[{i}].area_m2"),
                    "a finite area above zero",
                    b.area_m2.to_string(),
                    "Recook the bond from the pieces' touching faces.",
                ));
            }
            let n = length(b.normal);
            if !finite(b.contact) || !n.is_finite() || (n - 1.0).abs() > 1.0e-6 {
                out.push(Issue::new(
                    "destruction.bad_bond_geometry",
                    format!("bonds[{i}]"),
                    "a finite contact point and a unit normal",
                    format!("contact {:?}, normal length {n}", b.contact),
                    "Recook the bond from the pieces' touching faces.",
                ));
            }
        }
        for (piece, d) in degree {
            if d > MAX_BONDS_PER_PIECE {
                out.push(Issue::new(
                    "destruction.too_many_bonds_on_piece",
                    format!("pieces[id={}]", piece.0),
                    format!("at most {MAX_BONDS_PER_PIECE} bonds"),
                    d.to_string(),
                    "Merge small neighbours, or cook the piece coarser.",
                ));
            }
        }
        out
    }

    /// Every problem, the data's and the load's: no anchor, pieces nothing holds up, and
    /// bonds already overloaded at rest (the structure would fall down on load).
    #[must_use]
    pub fn validate(&self) -> Vec<Issue> {
        let mut out = self.check();
        if !out.is_empty() {
            return out;
        }
        if !self.pieces.iter().any(|p| p.role == Role::Anchor) {
            out.push(Issue::new(
                "destruction.no_anchor",
                "pieces",
                "at least one anchor (ground, foundation or indestructible piece)",
                "none",
                "Mark the pieces that rest on the ground as anchors, or add a ground anchor.",
            ));
            return out;
        }
        let Ok(structure) = crate::graph::Structure::new(self) else {
            return out;
        };
        let analysis = structure.analyze();
        for piece in &analysis.unsupported {
            out.push(Issue::new(
                "destruction.unsupported_piece",
                format!("pieces[id={}]", piece.0),
                "a path of bonds to an anchor",
                "none",
                "Bond the piece to something that is held up, or remove it.",
            ));
        }
        for load in analysis.overloaded() {
            out.push(Issue::new(
                "destruction.overloaded_at_rest",
                format!("bonds[id={}]", load.bond.0),
                "utilisation at most 1 under the structure's own weight",
                format!("{:.3} ({:?})", load.utilisation, load.mode),
                "Add a support under the load, widen the contact, or use a stronger material.",
            ));
        }
        out
    }
}
