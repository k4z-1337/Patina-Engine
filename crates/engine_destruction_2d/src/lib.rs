//! Side-view destruction on the optional 2D solver (destruction 2D A).
//!
//! A structure cooked in metres, `x` right and `y` up, stands in a [`DynamicsWorld`] whose
//! pixels run `y` down. Each intact piece is a fixed body. When the support graph reports an
//! island loose ([`JournalEvent::Detached`]), the island's fixed bodies are replaced by one
//! dynamic compound body, so a section falls as one piece, not fifty. At most the preset's
//! active-body cap fall at once. Islands over the cap wait in journal order and keep their
//! fixed bodies, so nothing vanishes under a player. Debris that falls asleep settles into
//! fixed rubble, which frees its slot and stays until the structure is removed (decision 7).
//!
//! Falling sections hurt what they land on. When a falling section first touches an intact
//! piece of any structure, half the kinetic energy it carried into the step becomes a
//! [`DamageKind::Debris`] hit on that piece's joint nearest the impact ([`debris_hits`]).
//! That is how an upper floor pancakes a lower one and a toppled tower crushes a roof. The
//! energy floor ([`DEBRIS_MIN_J`]) and the per-tick cap ([`MAX_DEBRIS_HITS`]) stop one
//! brick from demolishing a city: settling rubble and slow contacts deal nothing.
//!
//! Body IDs are stable and come from piece IDs, never from allocation order:
//! - an intact piece is `destruct-{structure}-p{piece}`;
//! - a falling or settled section is `destruct-{structure}-c{its lowest piece}`.
//!
//! Everything iterates in ID or journal order, so the same journal gives the same bodies on
//! every target.
#![forbid(unsafe_code)]
pub mod art;
#[cfg(feature = "ecs")]
pub mod runtime;
pub mod save;
pub use art::{Art, ArtQuad};
use engine_destruction::{
    Analysis, BlastPush, BondId, Budgets, Hit, Issue, JournalEvent, PieceId, PieceShape, Role,
    Structure, StructureDef, StructureId, journal::DamageKind,
};
use engine_physics_rapier2d::{
    BodyKind, Collider2d, CompoundBody2d, DynamicsWorld, PART_MASS_KG, Part2d, RigidBody2d, Shape,
};
pub use save::{SectionSave, SideViewSave, VIEW_SAVE_VERSION};
use std::collections::{BTreeMap, VecDeque};

/// Largest pixel coordinate or size the bridge hands the solver.
pub const MAX_PX: f64 = 1_000_000.0;

/// Kinetic energy, in joules, below which a falling section's touch deals no damage.
pub const DEBRIS_MIN_J: f64 = 50.0;

/// Share of a falling section's kinetic energy that a struck joint takes as damage; the rest
/// is lost to the solver's contact.
pub const DEBRIS_SHARE: f64 = 0.5;

/// How far a piece whose joint is about to give way is drawn sagging, metres. Drawing only:
/// sag never moves a body or feeds the simulation.
pub const SAG_DRAW_M: f64 = 0.15;

/// Most debris hits one fixed tick deals, across every structure in a world.
pub const MAX_DEBRIS_HITS: u32 = 16;

/// A falling section that touched another body during the latest solver step.
#[derive(Debug, Clone, PartialEq)]
pub struct Impact {
    /// The structure the section came from.
    pub source: StructureId,
    /// The section's body.
    pub section: String,
    /// The body it touched.
    pub other: String,
    /// Kinetic energy it carried into the step, joules.
    pub energy_j: f64,
    /// Where the section is now, world pixels.
    pub at_px: [f32; 2],
}

/// Where a piece is in its life.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PieceState {
    /// Part of the standing structure: a fixed body of its own.
    Intact,
    /// Loose, but over the active-body cap: still a fixed body, waiting for a slot.
    Waiting,
    /// Part of a dynamic section that is falling.
    Falling,
    /// Part of a settled, fixed section.
    Rubble,
    /// Loose under a cap of zero (cosmetic presets): no longer collides.
    Gone,
}

impl PieceState {
    /// The debug colour Studio's gizmos and MCP's captures both draw: intact pieces stone
    /// grey, waiting amber, falling orange, rubble brown.
    #[must_use]
    pub fn debug_colour(self) -> [u8; 4] {
        match self {
            Self::Intact => [168, 168, 160, 255],
            Self::Waiting => [230, 180, 60, 255],
            Self::Falling => [250, 120, 40, 255],
            Self::Rubble | Self::Gone => [130, 96, 64, 255],
        }
    }
}

/// One box of a body, for drawing: half extents and offset from the body, in pixels.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct DrawBox {
    /// The piece this box is.
    pub piece: PieceId,
    pub half: [f32; 2],
    pub offset: [f32; 2],
}

/// A body this view spawned, as it is now, for Studio gizmos and MCP captures.
#[derive(Debug, Clone, PartialEq)]
pub struct DrawBody {
    pub id: String,
    /// Intact, Waiting, Falling or Rubble.
    pub state: PieceState,
    /// The piece, for intact and waiting pieces.
    pub piece: Option<PieceId>,
    pub position: [f32; 2],
    pub rotation: f32,
    pub boxes: Vec<DrawBox>,
    /// Stress cue: the highest utilisation of the piece's intact joints (1 is at capacity).
    /// Zero without a current analysis ([`SideView2d::cue`]).
    pub stress: f32,
    /// Sag cue: how far to draw the piece lowered, pixels down, as its most strained joint
    /// creeps toward giving way. Drawing only.
    pub sag_px: f32,
}

impl DrawBody {
    /// The colour to draw it: [`PieceState::debug_colour`], tinted toward red for intact
    /// pieces whose joints carry more than half their capacity, full red at capacity.
    #[must_use]
    pub fn colour(&self) -> [u8; 4] {
        let base = self.state.debug_colour();
        if self.state != PieceState::Intact || self.stress <= 0.5 {
            return base;
        }
        let t = ((self.stress - 0.5) * 2.0).clamp(0.0, 1.0);
        let red = [230.0f32, 60.0, 40.0];
        let mut out = base;
        for i in 0..3 {
            #[allow(
                clippy::cast_possible_truncation,
                clippy::cast_sign_loss,
                reason = "a blend of two 0..=255 values, rounded and clamped"
            )]
            {
                out[i] = (f32::from(base[i]) + (red[i] - f32::from(base[i])) * t)
                    .round()
                    .clamp(0.0, 255.0) as u8;
            }
        }
        out
    }
}

struct Piece {
    centre_m: [f64; 3],
    half_m: [f64; 3],
    mass_kg: f64,
}

/// One structure's pieces in a 2D solver world.
pub struct SideView2d {
    id: StructureId,
    origin_px: [f64; 2],
    ppm: f64,
    cap: Option<u32>,
    pieces: BTreeMap<PieceId, Piece>,
    state: BTreeMap<PieceId, PieceState>,
    /// Falling sections by body ID: the body as spawned, and its pieces.
    falling: BTreeMap<String, (CompoundBody2d, Vec<PieceId>)>,
    waiting: VecDeque<Vec<PieceId>>,
    rubble: BTreeMap<String, (CompoundBody2d, Vec<PieceId>)>,
    /// Each structural piece's joint contacts, metres.
    joints: BTreeMap<PieceId, Vec<[f64; 3]>>,
    /// Each structural piece's joints.
    bonds: BTreeMap<PieceId, Vec<BondId>>,
    /// Bumped whenever a body changes kind, so hosts republish collision only then.
    changes: u64,
    /// Falling sections' velocities after the previous step: pixels and radians per second.
    speed: BTreeMap<String, ([f32; 2], f32)>,
}

fn issue(code: &'static str, path: String, expected: &str, got: String, hint: &str) -> Issue {
    Issue {
        code,
        path,
        expected: expected.into(),
        got,
        hint: hint.into(),
    }
}

/// `v` as an `f32` pixel value, refused if it is not finite or beyond [`MAX_PX`].
fn px(v: f64, path: impl FnOnce() -> String) -> Result<f32, Issue> {
    if !(v.is_finite() && v.abs() <= MAX_PX) {
        return Err(issue(
            "destruction.out_of_range_2d",
            path(),
            "within 1,000,000 px of the world origin",
            v.to_string(),
            "Move the structure nearer the origin, or use fewer pixels per metre.",
        ));
    }
    #[allow(
        clippy::cast_possible_truncation,
        reason = "bounded to 1e6 above, so this rounds to the nearest f32 and cannot overflow"
    )]
    Ok(v as f32)
}

impl SideView2d {
    /// Stand `def` in `world` with its origin at `origin_px`, one fixed body per structural
    /// piece. Every structural piece needs a shape. Refuses, spawning nothing, a structure
    /// that fails [`StructureDef::check`] or does not fit the solver.
    pub fn build(
        world: &mut DynamicsWorld,
        def: &StructureDef,
        origin_px: [f32; 2],
        budgets: Budgets,
    ) -> Result<Self, Issue> {
        if let Some(first) = def.check().into_iter().next() {
            return Err(first);
        }
        if !(def.gravity[0] == 0.0 && def.gravity[2] == 0.0 && def.gravity[1] < 0.0) {
            return Err(issue(
                "destruction.not_side_view",
                "gravity".into(),
                "gravity along -y, as recipes cook it",
                format!("{:?}", def.gravity),
                "A side view stands structures cooked with y up.",
            ));
        }
        let mut view = Self {
            id: def.id,
            origin_px: origin_px.map(f64::from),
            ppm: f64::from(world.settings().pixels_per_metre),
            cap: budgets.active_bodies,
            pieces: BTreeMap::new(),
            state: BTreeMap::new(),
            falling: BTreeMap::new(),
            waiting: VecDeque::new(),
            rubble: BTreeMap::new(),
            joints: BTreeMap::new(),
            bonds: BTreeMap::new(),
            speed: BTreeMap::new(),
            changes: 0,
        };
        for b in &def.bonds {
            for p in [b.a, b.b] {
                view.joints.entry(p).or_default().push(b.contact);
                view.bonds.entry(p).or_default().push(b.id);
            }
        }
        for (i, p) in def.pieces.iter().enumerate() {
            if p.role != Role::Structural {
                continue;
            }
            let Some(PieceShape::Box { half_m }) = &p.shape else {
                return Err(Issue::shapeless_piece(i));
            };
            view.pieces.insert(
                p.id,
                Piece {
                    centre_m: p.centre_of_mass,
                    half_m: *half_m,
                    mass_kg: p.mass_kg,
                },
            );
            view.state.insert(p.id, PieceState::Intact);
        }
        // Spawn only after every piece is known to fit, and undo a partial spawn.
        let ids: Vec<PieceId> = view.pieces.keys().copied().collect();
        for (n, id) in ids.iter().enumerate() {
            if let Err(e) = view.spawn_fixed(world, *id) {
                for done in &ids[..n] {
                    world.remove(&view.piece_body(*done));
                }
                return Err(e);
            }
        }
        Ok(view)
    }

    /// The structure this view stands.
    #[must_use]
    pub fn id(&self) -> StructureId {
        self.id
    }

    /// The fixed body of an intact or waiting piece.
    #[must_use]
    pub fn piece_body(&self, piece: PieceId) -> String {
        format!("destruct-{}-p{}", self.id.0, piece.0)
    }

    /// The body of a loose section, named by its lowest piece.
    #[must_use]
    pub fn section_body(&self, first: PieceId) -> String {
        format!("destruct-{}-c{}", self.id.0, first.0)
    }

    /// Where `piece` is in its life; `None` for anchors and unknown pieces.
    #[must_use]
    pub fn state(&self, piece: PieceId) -> Option<PieceState> {
        self.state.get(&piece).copied()
    }

    /// Structural pieces still part of the structure.
    #[must_use]
    pub fn intact(&self) -> u32 {
        let n = self
            .state
            .values()
            .filter(|s| **s == PieceState::Intact)
            .count();
        u32::try_from(n).unwrap_or(u32::MAX)
    }

    /// Sections falling now, counted against the cap.
    #[must_use]
    pub fn active(&self) -> u32 {
        u32::try_from(self.falling.len()).unwrap_or(u32::MAX)
    }

    /// Loose sections waiting for a slot.
    #[must_use]
    pub fn waiting(&self) -> u32 {
        u32::try_from(self.waiting.len()).unwrap_or(u32::MAX)
    }

    /// Settled sections.
    #[must_use]
    pub fn rubble(&self) -> u32 {
        u32::try_from(self.rubble.len()).unwrap_or(u32::MAX)
    }

    /// Falling and settled section bodies, by ID.
    pub fn sections(&self) -> impl Iterator<Item = (&str, BodyKind)> {
        self.falling
            .keys()
            .map(|k| (k.as_str(), BodyKind::Dynamic))
            .chain(self.rubble.keys().map(|k| (k.as_str(), BodyKind::Fixed)))
    }

    /// `at_px`, a world position in pixels, in this structure's metres (`y` up).
    #[must_use]
    pub fn to_metres(&self, at_px: [f32; 2]) -> [f64; 2] {
        [
            (f64::from(at_px[0]) - self.origin_px[0]) / self.ppm,
            -(f64::from(at_px[1]) - self.origin_px[1]) / self.ppm,
        ]
    }

    /// `at_m`, in this structure's metres, as a world position in pixels; `None` outside
    /// the solver's range.
    #[must_use]
    pub fn to_px(&self, at_m: [f64; 2]) -> Option<[f32; 2]> {
        Some([
            px(self.origin_px[0] + at_m[0] * self.ppm, String::new).ok()?,
            px(self.origin_px[1] - at_m[1] * self.ppm, String::new).ok()?,
        ])
    }

    /// The structural piece whose centre is nearest `at_m`, ties to the lower ID.
    #[must_use]
    pub fn nearest_piece(&self, at_m: [f64; 2]) -> Option<PieceId> {
        self.pieces
            .iter()
            .map(|(id, p)| {
                let d = (p.centre_m[0] - at_m[0]).powi(2) + (p.centre_m[1] - at_m[1]).powi(2);
                (d, *id)
            })
            .min_by(|a, b| a.0.total_cmp(&b.0).then(a.1.cmp(&b.1)))
            .map(|(_, id)| id)
    }

    /// A counter that changes whenever a body is added, removed or changes kind. Static
    /// geometry ([`Self::static_boxes`]) can only differ when it has changed.
    #[must_use]
    pub fn changes(&self) -> u64 {
        self.changes
    }

    /// The axis-aligned pixel bounds, `[min_x, min_y, max_x, max_y]`, of every box that holds
    /// still: intact and waiting pieces, and settled rubble, in [`Self::bodies`] order. A
    /// character controller stands on and climbs these; tilted rubble gives its bounds.
    #[must_use]
    pub fn static_boxes(&self, world: &DynamicsWorld) -> Vec<[f32; 4]> {
        let mut out = Vec::new();
        for body in self.bodies(world) {
            if body.state == PieceState::Falling {
                continue;
            }
            let (s, c) = body.rotation.sin_cos();
            for b in &body.boxes {
                let ox = b.offset[0] * c - b.offset[1] * s;
                let oy = b.offset[0] * s + b.offset[1] * c;
                let hx = (b.half[0] * c).abs() + (b.half[1] * s).abs();
                let hy = (b.half[0] * s).abs() + (b.half[1] * c).abs();
                let (x, y) = (body.position[0] + ox, body.position[1] + oy);
                out.push([x - hx, y - hy, x + hx, y + hy]);
            }
        }
        out
    }

    /// Every body this view has in `world` now, intact pieces first, by ID.
    #[must_use]
    pub fn bodies(&self, world: &DynamicsWorld) -> Vec<DrawBody> {
        let mut out = Vec::new();
        for (id, state) in &self.state {
            if !matches!(state, PieceState::Intact | PieceState::Waiting) {
                continue;
            }
            let body = self.piece_body(*id);
            let (Some(pose), Some(p)) = (world.state(&body), self.pieces.get(id)) else {
                continue;
            };
            let half = [0, 1].map(|a| px(p.half_m[a] * self.ppm, String::new).unwrap_or(0.0));
            out.push(DrawBody {
                id: body,
                state: *state,
                piece: Some(*id),
                position: pose.position,
                rotation: pose.rotation,
                boxes: vec![DrawBox {
                    piece: *id,
                    half,
                    offset: [0.0; 2],
                }],
                stress: 0.0,
                sag_px: 0.0,
            });
        }
        for (sections, state) in [
            (&self.falling, PieceState::Falling),
            (&self.rubble, PieceState::Rubble),
        ] {
            for (id, (body, pieces)) in sections {
                let Some(pose) = world.state(id) else {
                    continue;
                };
                // A section's parts are built in its pieces' order (section_def).
                let boxes = body
                    .parts
                    .iter()
                    .zip(pieces)
                    .filter_map(|(part, piece)| match &part.collider.shape {
                        Shape::Box { half } => Some(DrawBox {
                            piece: *piece,
                            half: *half,
                            offset: part.collider.offset,
                        }),
                        _ => None,
                    })
                    .collect();
                out.push(DrawBody {
                    id: id.clone(),
                    state,
                    piece: None,
                    position: pose.position,
                    rotation: pose.rotation,
                    boxes,
                    stress: 0.0,
                    sag_px: 0.0,
                });
            }
        }
        out
    }

    /// Where `piece` stood when the structure was whole, in pixels from the structure's
    /// origin (`y` down), and its half size in pixels: the part of the destructible's own
    /// image that the piece is, for drawing it as it moves.
    #[must_use]
    pub fn piece_frame_px(&self, piece: PieceId) -> Option<([f32; 2], [f32; 2])> {
        let p = self.pieces.get(&piece)?;
        let centre = [
            px(p.centre_m[0] * self.ppm, String::new).ok()?,
            px(-p.centre_m[1] * self.ppm, String::new).ok()?,
        ];
        let half = [
            px(p.half_m[0] * self.ppm, String::new).ok()?,
            px(p.half_m[1] * self.ppm, String::new).ok()?,
        ];
        Some((centre, half))
    }

    /// Throw the falling sections that hold a piece of `loose` away from a charge of
    /// `amount_j` joules at `at_m` (this structure's metres, `y` up), by `push`
    /// ([`BlastPush::speed_mps`]). Sections in body-ID order; sections still waiting for a
    /// slot are not pushed. Returns the IDs of the sections pushed.
    pub fn blast(
        &self,
        sim: &mut DynamicsWorld,
        at_m: [f64; 2],
        amount_j: f64,
        push: &BlastPush,
        loose: &std::collections::BTreeSet<PieceId>,
    ) -> Result<Vec<String>, Issue> {
        let mut pushed = Vec::new();
        for (id, (_, pieces)) in &self.falling {
            if !pieces.iter().any(|p| loose.contains(p)) {
                continue;
            }
            let Some(state) = sim.state(id) else {
                continue;
            };
            let mass: f64 = pieces
                .iter()
                .filter_map(|p| self.pieces.get(p))
                .map(|p| p.mass_kg)
                .sum();
            let centre = self.to_metres(state.position);
            let away = [centre[0] - at_m[0], centre[1] - at_m[1]];
            // Products and a square root only (IEEE, correctly rounded): no libm `hypot`,
            // whose last bit may differ between platforms.
            let distance = (away[0] * away[0] + away[1] * away[1]).sqrt();
            let speed = push.speed_mps(amount_j, distance, mass);
            if speed <= 0.0 {
                continue;
            }
            // Outward from the charge, tipped up; straight up from a charge at its centre.
            let outward = if distance > 1e-9 {
                [away[0] / distance, away[1] / distance]
            } else {
                [0.0, 0.0]
            };
            let dir = [outward[0], outward[1] + f64::from(push.lift)];
            let len = (dir[0] * dir[0] + dir[1] * dir[1]).sqrt();
            let dir = if len > 1e-9 {
                [dir[0] / len, dir[1] / len]
            } else {
                [0.0, 1.0]
            };
            // kg m/s, then kg px/s with y down.
            let p = mass * speed * self.ppm;
            #[allow(
                clippy::cast_possible_truncation,
                reason = "speed is capped and masses are bounded, so the impulse fits an f32"
            )]
            let impulse = [(p * dir[0]) as f32, (-p * dir[1]) as f32];
            sim.apply_impulse(id, impulse)
                .map_err(|e| solver_refused(id, e))?;
            pushed.push(id.clone());
        }
        Ok(pushed)
    }

    /// Intact and waiting pieces as [`DrawBody`]s without solver poses, for cue summaries.
    #[must_use]
    pub fn bodies_without_poses(&self) -> Vec<DrawBody> {
        self.state
            .iter()
            .filter(|(_, s)| matches!(s, PieceState::Intact | PieceState::Waiting))
            .map(|(id, s)| DrawBody {
                id: self.piece_body(*id),
                state: *s,
                piece: Some(*id),
                position: [0.0; 2],
                rotation: 0.0,
                boxes: Vec::new(),
                stress: 0.0,
                sag_px: 0.0,
            })
            .collect()
    }

    /// Fill in `bodies`' stress and sag cues from `structure`'s current `analysis` and its
    /// joints' strain. Drawing only; bodies of other structures are left alone.
    pub fn cue(&self, bodies: &mut [DrawBody], structure: &Structure, analysis: Option<&Analysis>) {
        for body in bodies {
            let Some(piece) = body.piece else {
                continue;
            };
            let Some(bonds) = self.bonds.get(&piece) else {
                continue;
            };
            let mut stress = 0.0f64;
            let mut strain = 0.0f64;
            for b in bonds {
                if structure.is_intact(*b) != Some(true) {
                    continue;
                }
                if let Some(load) = analysis.and_then(|a| a.load(*b)) {
                    stress = stress.max(load.utilisation);
                }
                strain = strain.max(structure.strain(*b).unwrap_or(0.0));
            }
            #[allow(
                clippy::cast_possible_truncation,
                reason = "cues are drawn; utilisation and a few pixels of sag fit f32"
            )]
            {
                body.stress = stress.min(1.0e6) as f32;
                body.sag_px = (strain.clamp(0.0, 1.0) * SAG_DRAW_M * self.ppm) as f32;
            }
        }
    }

    /// Apply this structure's journal events: each detached island becomes a falling
    /// section, or waits if the cap is full. Other events and other structures are ignored.
    /// Refuses an island with a piece that is not intact, changing nothing for that island.
    pub fn apply(
        &mut self,
        world: &mut DynamicsWorld,
        events: &[JournalEvent],
    ) -> Result<(), Issue> {
        for e in events {
            let JournalEvent::Detached {
                structure, island, ..
            } = e
            else {
                continue;
            };
            if *structure != self.id {
                continue;
            }
            if let Some(p) = island
                .iter()
                .find(|p| self.state(**p) != Some(PieceState::Intact))
            {
                return Err(issue(
                    "destruction.piece_not_intact",
                    format!("island[{}]", p.0),
                    "pieces still standing",
                    format!("{:?}", self.state(*p)),
                    "Apply each Detached event once, in journal order.",
                ));
            }
            let mut island = island.clone();
            island.sort_unstable();
            self.changes = self.changes.wrapping_add(1);
            if self.cap == Some(0) {
                for p in &island {
                    world.remove(&self.piece_body(*p));
                    self.state.insert(*p, PieceState::Gone);
                }
            } else {
                // An island too big for one body comes loose as touching slabs.
                let sections = engine_destruction::split_island(
                    &island,
                    engine_physics_rapier2d::MAX_COMPOUND_PARTS,
                    |p| self.pieces[&p].centre_m,
                );
                for section in sections {
                    if self.has_slot() {
                        self.fall(world, &section)?;
                    } else {
                        for p in &section {
                            self.state.insert(*p, PieceState::Waiting);
                        }
                        self.waiting.push_back(section);
                    }
                }
            }
        }
        Ok(())
    }

    /// Call after each [`DynamicsWorld::step`]: falling sections that are asleep settle into
    /// fixed rubble where they lie, and waiting sections take the freed slots in order.
    pub fn tick(&mut self, world: &mut DynamicsWorld) -> Result<(), Issue> {
        let asleep: Vec<String> = self
            .falling
            .keys()
            .filter(|id| world.state(id).is_some_and(|s| s.sleeping))
            .cloned()
            .collect();
        for id in asleep {
            let (Some(pose), Some((mut body, pieces))) =
                (world.state(&id), self.falling.remove(&id))
            else {
                continue;
            };
            world.remove(&id);
            body.kind = BodyKind::Fixed;
            body.velocity = [0.0; 2];
            world
                .spawn_compound(&body, pose.position, pose.rotation)
                .map_err(|e| solver_refused(&id, e))?;
            world.set_fixed_pair_contacts(&id, false);
            self.changes = self.changes.wrapping_add(1);
            for p in &pieces {
                self.state.insert(*p, PieceState::Rubble);
            }
            self.rubble.insert(id, (body, pieces));
        }
        while self.has_slot() {
            let Some(island) = self.waiting.pop_front() else {
                break;
            };
            self.fall(world, &island)?;
            self.changes = self.changes.wrapping_add(1);
        }
        self.speed = self
            .falling
            .keys()
            .filter_map(|id| {
                world
                    .state(id)
                    .map(|s| (id.clone(), (s.velocity, s.angular_velocity)))
            })
            .collect();
        Ok(())
    }

    /// This view's falling sections that touched another body during the latest step, with
    /// the kinetic energy each carried into it, at or above [`DEBRIS_MIN_J`]. Call after
    /// [`DynamicsWorld::step`] and before [`Self::tick`], in contact order.
    #[must_use]
    pub fn impacts(&self, world: &DynamicsWorld) -> Vec<Impact> {
        let mut out = Vec::new();
        for pair in world.entered() {
            if pair.sensor {
                continue;
            }
            for (section, other) in [(&pair.first, &pair.second), (&pair.second, &pair.first)] {
                let Some((body, _)) = self.falling.get(section) else {
                    continue;
                };
                let (v, w) = self.speed.get(section).copied().unwrap_or(([0.0; 2], 0.0));
                let v_m = v.map(|c| f64::from(c) / self.ppm);
                let w = f64::from(w);
                let energy_j = 0.5 * self.mass_kg(body) * (v_m[0] * v_m[0] + v_m[1] * v_m[1])
                    + 0.5 * self.inertia(body) * w * w;
                // Not finite, or under the floor: no damage.
                if !energy_j.is_finite() || energy_j < DEBRIS_MIN_J {
                    continue;
                }
                let Some(at) = world.state(section) else {
                    continue;
                };
                out.push(Impact {
                    source: self.id,
                    section: section.clone(),
                    other: other.clone(),
                    energy_j,
                    at_px: at.position,
                });
            }
        }
        out
    }

    fn mass_kg(&self, body: &CompoundBody2d) -> f64 {
        body.parts.iter().map(|p| f64::from(p.mass_kg)).sum()
    }

    /// Moment of inertia about the body's origin (its centre of mass), kg m^2: each part a
    /// uniform box at its offset.
    fn inertia(&self, body: &CompoundBody2d) -> f64 {
        body.parts
            .iter()
            .map(|p| {
                let m = f64::from(p.mass_kg);
                let [ox, oy] = p.collider.offset.map(|c| f64::from(c) / self.ppm);
                let [hx, hy] = match &p.collider.shape {
                    Shape::Box { half } => half.map(|c| f64::from(c) / self.ppm),
                    _ => [0.0; 2],
                };
                m * ((4.0 * (hx * hx + hy * hy)) / 12.0 + ox * ox + oy * oy)
            })
            .sum()
    }

    /// The debris hit `impact` deals this structure, if it touched one of its intact
    /// pieces: [`DEBRIS_SHARE`] of its energy, at that piece's joint nearest the impactor.
    #[must_use]
    pub fn struck(&self, impact: &Impact) -> Option<Hit> {
        let prefix = format!("destruct-{}-p", self.id.0);
        let piece = PieceId(impact.other.strip_prefix(&prefix)?.parse().ok()?);
        if self.state(piece) != Some(PieceState::Intact) {
            return None;
        }
        let at = self.to_metres(impact.at_px);
        let centre = self.pieces.get(&piece)?.centre_m;
        let d = |c: &[f64; 3]| (c[0] - at[0]).powi(2) + (c[1] - at[1]).powi(2);
        let joint = self
            .joints
            .get(&piece)
            .and_then(|js| js.iter().min_by(|a, b| d(a).total_cmp(&d(b))))
            .copied()
            .unwrap_or(centre);
        let amount = (impact.energy_j * DEBRIS_SHARE).min(f64::from(f32::MAX));
        #[allow(
            clippy::cast_possible_truncation,
            reason = "amount is capped to f32::MAX above; joints are within MAX_PX of the origin"
        )]
        Some(Hit {
            piece,
            kind: DamageKind::Debris,
            amount: amount as f32,
            position: joint.map(|c| c as f32),
            direction: [0.0, -1.0, 0.0],
            source: impact.source.0,
        })
    }

    /// Remove every body this view spawned, standing or loose. The view is spent.
    pub fn remove(self, world: &mut DynamicsWorld) {
        for (p, s) in &self.state {
            if matches!(s, PieceState::Intact | PieceState::Waiting) {
                world.remove(&self.piece_body(*p));
            }
        }
        for id in self.falling.keys().chain(self.rubble.keys()) {
            world.remove(id);
        }
    }

    fn has_slot(&self) -> bool {
        self.cap.is_none_or(|cap| self.active() < cap)
    }

    fn spawn_fixed(&self, world: &mut DynamicsWorld, id: PieceId) -> Result<(), Issue> {
        let p = &self.pieces[&id];
        let at = |a| format!("pieces[id={}].centre_of_mass[{a}]", id.0);
        let half = |a| format!("pieces[id={}].shape.half_m[{a}]", id.0);
        let body = RigidBody2d {
            id: self.piece_body(id),
            kind: BodyKind::Fixed,
            collider: Collider2d {
                shape: Shape::Box {
                    half: [
                        px(p.half_m[0] * self.ppm, || half(0))?,
                        px(p.half_m[1] * self.ppm, || half(1))?,
                    ],
                },
                ..Collider2d::default()
            },
            ..RigidBody2d::default()
        };
        let position = [
            px(self.origin_px[0] + p.centre_m[0] * self.ppm, || at(0))?,
            px(self.origin_px[1] - p.centre_m[1] * self.ppm, || at(1))?,
        ];
        world
            .spawn(&body, position, 0.0)
            .map_err(|e| solver_refused(&body.id, e))?;
        // Neighbouring intact pieces touch; only moving bodies need contacts with them.
        world.set_fixed_pair_contacts(&body.id, false);
        Ok(())
    }

    /// The dynamic section body for `island` and where its centre of mass is, pixels.
    fn section_def(&self, island: &[PieceId]) -> Result<(CompoundBody2d, [f32; 2]), Issue> {
        let first = island.first().copied().unwrap_or(PieceId(0));
        let mass: f64 = island.iter().map(|p| self.pieces[p].mass_kg).sum();
        let centre = [0, 1].map(|a| {
            island
                .iter()
                .map(|p| self.pieces[p].centre_m[a] * self.pieces[p].mass_kg)
                .sum::<f64>()
                / mass
        });
        let mut parts = Vec::with_capacity(island.len());
        for p in island {
            let piece = &self.pieces[p];
            let path = |what: &str| format!("pieces[id={}].{what}", p.0);
            let mass_kg = px(piece.mass_kg, || path("mass_kg"))?;
            if !PART_MASS_KG.contains(&mass_kg) {
                return Err(issue(
                    "destruction.out_of_range_2d",
                    path("mass_kg"),
                    "0.001 kg to 10,000 t for a falling piece",
                    piece.mass_kg.to_string(),
                    "Cook the structure with smaller pieces.",
                ));
            }
            parts.push(Part2d {
                collider: Collider2d {
                    shape: Shape::Box {
                        half: [
                            px(piece.half_m[0] * self.ppm, || path("shape.half_m[0]"))?,
                            px(piece.half_m[1] * self.ppm, || path("shape.half_m[1]"))?,
                        ],
                    },
                    offset: [
                        px((piece.centre_m[0] - centre[0]) * self.ppm, || {
                            path("centre_of_mass[0]")
                        })?,
                        px(-(piece.centre_m[1] - centre[1]) * self.ppm, || {
                            path("centre_of_mass[1]")
                        })?,
                    ],
                    ..Collider2d::default()
                },
                mass_kg,
            });
        }
        let body = CompoundBody2d {
            id: self.section_body(first),
            kind: BodyKind::Dynamic,
            parts,
            velocity: [0.0; 2],
        };
        let position = [
            px(self.origin_px[0] + centre[0] * self.ppm, || {
                "island centre x".into()
            })?,
            px(self.origin_px[1] - centre[1] * self.ppm, || {
                "island centre y".into()
            })?,
        ];
        Ok((body, position))
    }

    /// Replace `island`'s fixed bodies with one dynamic section at their centre of mass.
    fn fall(&mut self, world: &mut DynamicsWorld, island: &[PieceId]) -> Result<(), Issue> {
        if island.is_empty() {
            return Ok(());
        }
        let (body, position) = self.section_def(island)?;
        let id = body.id.clone();
        for p in island {
            world.remove(&self.piece_body(*p));
        }
        world
            .spawn_compound(&body, position, 0.0)
            .map_err(|e| solver_refused(&id, e))?;
        for p in island {
            self.state.insert(*p, PieceState::Falling);
        }
        self.falling.insert(id, (body, island.to_vec()));
        Ok(())
    }
}

/// The debris hits the latest solver step dealt: every view's [`SideView2d::impacts`] on
/// every view's intact pieces, in view and contact order, at most [`MAX_DEBRIS_HITS`]. A
/// section that touched several intact pieces in one step shares its energy among them. Call
/// after [`DynamicsWorld::step`] and before each view's [`SideView2d::tick`], then damage the
/// struck structures with the hits on the same tick.
#[must_use]
pub fn debris_hits(views: &[&SideView2d], world: &DynamicsWorld) -> Vec<(StructureId, Hit)> {
    let cap = usize::try_from(MAX_DEBRIS_HITS).unwrap_or(usize::MAX);
    let mut hits: Vec<(String, StructureId, Hit)> = views
        .iter()
        .flat_map(|v| v.impacts(world))
        .filter_map(|impact| {
            views.iter().find_map(|v| {
                v.struck(&impact)
                    .map(|hit| (impact.section.clone(), v.id(), hit))
            })
        })
        .collect();
    let mut shares: BTreeMap<String, u16> = BTreeMap::new();
    for (section, ..) in &hits {
        let n = shares.entry(section.clone()).or_insert(0);
        *n = n.saturating_add(1);
    }
    for (section, _, hit) in &mut hits {
        hit.amount /= f32::from(shares[section.as_str()]);
    }
    hits.into_iter()
        .take(cap)
        .map(|(_, id, hit)| (id, hit))
        .collect()
}

fn solver_refused(id: &str, e: String) -> Issue {
    issue(
        "destruction.solver_refused",
        id.to_owned(),
        "a body the 2D solver accepts",
        e,
        "Check the piece sizes and the world's pixels per metre.",
    )
}
