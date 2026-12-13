//! Optional 3D destruction on the gated rigid-body boundary (`engine_physics_rapier3d`).
//!
//! [`StructureView3d`] stands a cooked structure in a [`Bodies3d`] world. Every intact
//! structural piece is a fixed box, `destruct-{structure}-p{piece}`. Each `Detached` island
//! from the structure's journal comes loose as dynamic sections,
//! `destruct-{structure}-c{first piece}`. An island larger than a body holds
//! ([`MAX_PARTS`]) is cut into touching slabs ([`split_island`]). At most the preset's 3D
//! active-body cap move at once; sections over the cap wait in journal order and keep their
//! fixed bodies. Sleeping sections settle into fixed rubble where they lie and free their
//! slot. A cap of zero takes loose pieces out of the world.
//!
//! [`StructureView3d::chunks`] gives every piece's world pose, keyed by
//! [`PieceKey`] (structure `u64`, piece `u32`), which is the render seam's input. Nothing
//! here feeds rendering back into the simulation, and nothing uses platform trigonometry:
//! poses are rotated with quaternion products only.
//!
//! The structure's metres are the world's metres, `y` up, offset by the view's origin.
//!
//! **Blast push.** Given the preset's push ([`StructureView3d::set_blast_push`] with
//! `Preset::blast_push`), an explosive hit throws the sections it frees, as in 2D:
//! [`StructureView3d::throw`] takes each Explosive `Damage` that broke a bond from the
//! journal, waits for the structure to settle, then pushes every falling section that came
//! loose in that settle once, away from the charge. Melee, bullet, impact and debris hits never
//! push.
use engine_destruction::{
    BlastPush, Issue, JournalEvent, PieceId, PieceKey, StructureId,
    graph::StructureSet,
    journal::DamageKind,
    model::{PieceShape, Role, StructureDef},
    preset::Budgets,
    split_island,
};
use engine_physics_rapier3d::{
    Bodies3d, MAX_EXTENT_M, MAX_PARTS, Part3, Piece3, Pose3, Refusal, Shape3,
};
use std::collections::{BTreeMap, BTreeSet, VecDeque};

/// Most explosive hits one structure holds waiting for it to settle: a policy cap. A hit
/// past it is refused ([`StructureView3d::throw`]), never dropped.
pub const MAX_PENDING_BLASTS: u32 = 64;

/// An explosive hit that broke bonds, waiting for its structure to settle.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct PendingBlast3 {
    /// Where the charge went off, in the structure's metres.
    pub position_m: [f32; 3],
    /// The charge's energy, joules.
    pub amount_j: f32,
}

/// Friction of destruction bodies.
const FRICTION: f32 = 0.6;

/// Where a piece is in its life.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PieceState {
    /// Standing, part of the structure.
    Intact,
    /// Loose, keeping its fixed body until a slot frees.
    Waiting,
    /// Part of a moving section.
    Falling,
    /// Part of a section that settled.
    Rubble,
    /// Removed outright: a cap of zero.
    Gone,
}

/// One piece as it is now, for a renderer.
#[derive(Debug, Clone, PartialEq)]
pub struct Chunk3 {
    pub key: PieceKey,
    pub state: PieceState,
    /// The solver body the piece is part of.
    pub body: String,
    /// The piece's centre, metres, and its rotation `[x, y, z, w]`.
    pub position: [f32; 3],
    pub rotation: [f32; 4],
    /// Half extents of its box, metres.
    pub half_m: [f32; 3],
}

/// A section's pieces, each with its offset from the body origin, metres.
type Offsets = Vec<(PieceId, [f32; 3])>;

#[derive(Debug, Clone)]
struct Piece {
    centre_m: [f64; 3],
    half_m: [f32; 3],
    mass_kg: f32,
}

/// One structure's pieces in a 3D world.
pub struct StructureView3d {
    id: StructureId,
    origin_m: [f64; 3],
    cap: Option<u32>,
    pieces: BTreeMap<PieceId, Piece>,
    state: BTreeMap<PieceId, PieceState>,
    /// Moving sections: body ID to pieces, and each piece's offset from the body origin.
    falling: BTreeMap<String, Offsets>,
    waiting: VecDeque<Vec<PieceId>>,
    rubble: BTreeMap<String, Offsets>,
    changes: u64,
    push: Option<BlastPush>,
    blasts: Vec<PendingBlast3>,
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

fn refused(r: Refusal) -> Issue {
    Issue {
        code: "destruction.solver_refused",
        path: r.path,
        expected: r.expected,
        got: format!("{} ({})", r.got, r.code),
        hint: r.hint,
    }
}

/// `v` as `f32` metres within the boundary's extent, or refused.
fn metres(v: f64, path: impl FnOnce() -> String) -> Result<f32, Issue> {
    if !(v.is_finite() && v.abs() <= f64::from(MAX_EXTENT_M)) {
        return Err(issue(
            "destruction.out_of_range_3d",
            path(),
            "finite metres within 100,000 of the world origin",
            v.to_string(),
            "Place the structure nearer the origin, or cook it smaller.",
        ));
    }
    #[allow(
        clippy::cast_possible_truncation,
        reason = "checked finite and within 100,000 m above; rounding to f32 is intended"
    )]
    Ok(v as f32)
}

/// `v` rotated by the unit quaternion `q` (`[x, y, z, w]`), with products only.
fn rotate(q: [f32; 4], v: [f32; 3]) -> [f32; 3] {
    let [x, y, z, w] = q;
    // t = 2 (q.xyz × v); v' = v + w t + q.xyz × t
    let t = [
        2.0 * (y * v[2] - z * v[1]),
        2.0 * (z * v[0] - x * v[2]),
        2.0 * (x * v[1] - y * v[0]),
    ];
    [
        v[0] + w * t[0] + (y * t[2] - z * t[1]),
        v[1] + w * t[1] + (z * t[0] - x * t[2]),
        v[2] + w * t[2] + (x * t[1] - y * t[0]),
    ]
}

impl StructureView3d {
    /// Stand `def` in `bodies` with its origin at `origin_m`, one fixed box per structural
    /// piece. Refuses, spawning nothing, a structure that fails [`StructureDef::check`], a
    /// structural piece without a shape, or a piece outside the world's extent.
    pub fn build(
        bodies: &mut Bodies3d,
        def: &StructureDef,
        origin_m: [f64; 3],
        budgets: Budgets,
    ) -> Result<Self, Issue> {
        if let Some(first) = def.check().into_iter().next() {
            return Err(first);
        }
        let mut view = Self {
            id: def.id,
            origin_m,
            cap: budgets.active_bodies,
            pieces: BTreeMap::new(),
            state: BTreeMap::new(),
            falling: BTreeMap::new(),
            waiting: VecDeque::new(),
            rubble: BTreeMap::new(),
            changes: 0,
            push: None,
            blasts: Vec::new(),
        };
        for (i, p) in def.pieces.iter().enumerate() {
            if p.role != Role::Structural {
                continue;
            }
            let Some(PieceShape::Box { half_m }) = &p.shape else {
                return Err(Issue::shapeless_piece(i));
            };
            let at = |what: &'static str| move || format!("pieces[{i}].{what}");
            let half = [
                metres(half_m[0], at("shape.half_m[0]"))?,
                metres(half_m[1], at("shape.half_m[1]"))?,
                metres(half_m[2], at("shape.half_m[2]"))?,
            ];
            for (o, c) in origin_m.iter().zip(&p.centre_of_mass) {
                metres(o + c, at("centre_of_mass"))?;
            }
            view.pieces.insert(
                p.id,
                Piece {
                    centre_m: p.centre_of_mass,
                    half_m: half,
                    mass_kg: metres(p.mass_kg, at("mass_kg"))?,
                },
            );
            view.state.insert(p.id, PieceState::Intact);
        }
        // Spawn only after every piece is known to fit, and undo a partial spawn.
        let ids: Vec<PieceId> = view.pieces.keys().copied().collect();
        for (n, id) in ids.iter().enumerate() {
            if let Err(e) = view.spawn_fixed(bodies, *id) {
                for done in &ids[..n] {
                    bodies.remove(&view.piece_body(*done));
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

    fn section_body(&self, first: PieceId) -> String {
        format!("destruct-{}-c{}", self.id.0, first.0)
    }

    /// A piece's state, if it is a structural piece of this structure.
    #[must_use]
    pub fn state(&self, piece: PieceId) -> Option<PieceState> {
        self.state.get(&piece).copied()
    }

    /// Sections moving now.
    #[must_use]
    pub fn active(&self) -> u32 {
        u32::try_from(self.falling.len()).unwrap_or(u32::MAX)
    }

    /// Sections waiting for a slot.
    #[must_use]
    pub fn waiting(&self) -> u32 {
        u32::try_from(self.waiting.len()).unwrap_or(u32::MAX)
    }

    /// Sections settled into rubble.
    #[must_use]
    pub fn rubble(&self) -> u32 {
        u32::try_from(self.rubble.len()).unwrap_or(u32::MAX)
    }

    /// Counts every change to which bodies stand, so hosts know when to republish.
    #[must_use]
    pub fn changes(&self) -> u64 {
        self.changes
    }

    fn has_slot(&self) -> bool {
        self.cap.is_none_or(|cap| self.active() < cap)
    }

    fn position(&self, centre: [f64; 3], path: &str) -> Result<[f32; 3], Issue> {
        Ok([
            metres(self.origin_m[0] + centre[0], || format!("{path}[0]"))?,
            metres(self.origin_m[1] + centre[1], || format!("{path}[1]"))?,
            metres(self.origin_m[2] + centre[2], || format!("{path}[2]"))?,
        ])
    }

    fn spawn_fixed(&self, bodies: &mut Bodies3d, id: PieceId) -> Result<(), Issue> {
        let p = &self.pieces[&id];
        let piece = Piece3 {
            id: self.piece_body(id),
            parts: vec![Part3 {
                shape: Shape3::Box { half: p.half_m },
                offset: [0.0; 3],
                mass_kg: p.mass_kg,
            }],
            fixed: true,
            friction: FRICTION,
        };
        let at = self.position(p.centre_m, &format!("pieces[id={}].position", id.0))?;
        bodies
            .spawn(&piece, Pose3::at(at), [0.0; 3])
            .map_err(refused)
    }

    /// The section body for `section` (at most [`MAX_PARTS`] pieces), its pose, and each
    /// piece's offset from the body origin, which is the section's centre of mass.
    fn section_def(
        &self,
        section: &[PieceId],
        fixed: bool,
    ) -> Result<(Piece3, [f32; 3], Offsets), Issue> {
        let first = section.first().copied().unwrap_or(PieceId(0));
        let mass: f64 = section
            .iter()
            .map(|p| f64::from(self.pieces[p].mass_kg))
            .sum();
        let centre = [0, 1, 2].map(|a| {
            section
                .iter()
                .map(|p| self.pieces[p].centre_m[a] * f64::from(self.pieces[p].mass_kg))
                .sum::<f64>()
                / mass
        });
        let mut parts = Vec::with_capacity(section.len());
        let mut offsets = Vec::with_capacity(section.len());
        for p in section {
            let piece = &self.pieces[p];
            let path = || format!("pieces[id={}].centre_of_mass", p.0);
            let offset = [
                metres(piece.centre_m[0] - centre[0], path)?,
                metres(piece.centre_m[1] - centre[1], path)?,
                metres(piece.centre_m[2] - centre[2], path)?,
            ];
            parts.push(Part3 {
                shape: Shape3::Box { half: piece.half_m },
                offset,
                mass_kg: piece.mass_kg,
            });
            offsets.push((*p, offset));
        }
        let body = Piece3 {
            id: self.section_body(first),
            parts,
            fixed,
            friction: FRICTION,
        };
        let at = self.position(centre, &format!("sections[{}].position", body.id))?;
        Ok((body, at, offsets))
    }

    /// Swap `section`'s fixed bodies for one moving body.
    fn fall(&mut self, bodies: &mut Bodies3d, section: &[PieceId]) -> Result<(), Issue> {
        let (body, at, offsets) = self.section_def(section, false)?;
        for p in section {
            bodies.remove(&self.piece_body(*p));
        }
        bodies
            .spawn(&body, Pose3::at(at), [0.0; 3])
            .map_err(refused)?;
        for p in section {
            self.state.insert(*p, PieceState::Falling);
        }
        self.falling.insert(body.id, offsets);
        Ok(())
    }

    /// Apply this structure's journal events: each detached island comes loose as sections
    /// of at most [`MAX_PARTS`] pieces, falling or waiting for a slot. Other events and
    /// other structures are ignored. Refuses an island with a piece that is not intact, or
    /// not one of this structure's structural pieces, changing nothing for that island.
    pub fn apply(&mut self, bodies: &mut Bodies3d, events: &[JournalEvent]) -> Result<(), Issue> {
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
            self.changes = self.changes.wrapping_add(1);
            if self.cap == Some(0) {
                for p in island {
                    bodies.remove(&self.piece_body(*p));
                    self.state.insert(*p, PieceState::Gone);
                }
                continue;
            }
            let sections = split_island(island, MAX_PARTS, |p| self.pieces[&p].centre_m);
            for section in sections {
                if self.has_slot() {
                    self.fall(bodies, &section)?;
                } else {
                    for p in &section {
                        self.state.insert(*p, PieceState::Waiting);
                    }
                    self.waiting.push_back(section);
                }
            }
        }
        Ok(())
    }

    /// Call after each [`Bodies3d::step`]: sleeping sections settle into fixed rubble where
    /// they lie, and waiting sections take the freed slots in order.
    pub fn tick(&mut self, bodies: &mut Bodies3d) -> Result<(), Issue> {
        let asleep: Vec<String> = self
            .falling
            .keys()
            .filter(|id| bodies.state(id).is_some_and(|s| s.sleeping))
            .cloned()
            .collect();
        for id in asleep {
            let (Some(state), Some(offsets)) = (bodies.state(&id), self.falling.remove(&id)) else {
                continue;
            };
            let section: Vec<PieceId> = offsets.iter().map(|(p, _)| *p).collect();
            let (mut body, _, _) = self.section_def(&section, true)?;
            body.id.clone_from(&id);
            bodies.remove(&id);
            bodies.spawn(&body, state.pose, [0.0; 3]).map_err(refused)?;
            self.changes = self.changes.wrapping_add(1);
            for p in &section {
                self.state.insert(*p, PieceState::Rubble);
            }
            self.rubble.insert(id, offsets);
        }
        while self.has_slot() {
            let Some(section) = self.waiting.pop_front() else {
                break;
            };
            self.fall(bodies, &section)?;
            self.changes = self.changes.wrapping_add(1);
        }
        Ok(())
    }

    /// Set the push explosive hits give the sections they free: the structure's
    /// `Preset::blast_push` (none for Cosmetic). `None` turns it off, for a game that pushes
    /// pieces itself, so nothing is pushed twice, and drops blasts not yet applied. Off until
    /// set: the view is built from budgets, not a preset.
    pub fn set_blast_push(&mut self, push: Option<BlastPush>) {
        self.push = push;
        if push.is_none() {
            self.blasts.clear();
        }
    }

    /// The push explosive hits give, if any.
    #[must_use]
    pub fn blast_push(&self) -> Option<BlastPush> {
        self.push
    }

    /// Explosive hits waiting for the structure to settle, oldest first.
    #[must_use]
    pub fn pending_blasts(&self) -> &[PendingBlast3] {
        &self.blasts
    }

    /// Call each fixed tick after [`Self::apply`], with that tick's journal events (the hits'
    /// [`StructureSet::damage`] events, each run as returned, and [`StructureSet::settle`]'s)
    /// and the set they came from. Pass each event once.
    ///
    /// Each `Damage` of kind Explosive on this structure followed directly by a `BondBroken`
    /// of the same structure and tick waits, while a push is set. Once `set` reports the
    /// structure settled, every falling section holding a piece detached in `events` is pushed
    /// by every waiting blast, in body-ID order, and the blasts are dropped; sections still
    /// waiting for a slot are not pushed. Returns the IDs of the sections pushed.
    ///
    /// Refuses, changing nothing, a blast that is not finite or lies outside the world's
    /// extent (`destruction.bad_blast`), or more than [`MAX_PENDING_BLASTS`] waiting
    /// (`destruction.too_many_blasts`).
    pub fn throw(
        &mut self,
        bodies: &mut Bodies3d,
        set: &StructureSet,
        events: &[JournalEvent],
    ) -> Result<Vec<String>, Issue> {
        let mut fresh = Vec::new();
        if self.push.is_some() {
            for (i, e) in events.iter().enumerate() {
                let JournalEvent::Damage {
                    tick,
                    structure,
                    kind: DamageKind::Explosive,
                    amount,
                    position,
                    ..
                } = e
                else {
                    continue;
                };
                let broke = matches!(
                    events.get(i + 1),
                    Some(JournalEvent::BondBroken { tick: t, structure: s, .. })
                        if s == structure && t == tick
                );
                if *structure != self.id || !broke {
                    continue;
                }
                let path = || format!("events[{i}]");
                let inside = position
                    .iter()
                    .all(|v| v.is_finite() && v.abs() <= MAX_EXTENT_M);
                if !(inside && amount.is_finite() && *amount >= 0.0) {
                    return Err(issue(
                        "destruction.bad_blast",
                        path(),
                        "a finite, non-negative charge inside the world's extent",
                        format!("amount {amount}, position {position:?}"),
                        "Pass the events StructureSet::damage returned, unchanged.",
                    ));
                }
                fresh.push(PendingBlast3 {
                    position_m: *position,
                    amount_j: *amount,
                });
            }
        }
        let waiting = self.blasts.len().saturating_add(fresh.len());
        if u32::try_from(waiting).map_or(true, |n| n > MAX_PENDING_BLASTS) {
            return Err(issue(
                "destruction.too_many_blasts",
                format!("structures[{}].blasts", self.id.0),
                &format!("at most {MAX_PENDING_BLASTS} explosive hits waiting to settle"),
                waiting.to_string(),
                "Tick the structure set so the structure settles between charges.",
            ));
        }
        self.blasts.extend(fresh);
        let (Some(push), false) = (self.push, self.blasts.is_empty()) else {
            return Ok(Vec::new());
        };
        if !set.is_settled(self.id) {
            return Ok(Vec::new());
        }
        let blasts = std::mem::take(&mut self.blasts);
        let loose: BTreeSet<PieceId> = events
            .iter()
            .filter_map(|e| match e {
                JournalEvent::Detached {
                    structure, island, ..
                } if *structure == self.id => Some(island.iter().copied()),
                _ => None,
            })
            .flatten()
            .collect();
        let mut pushed = Vec::new();
        if loose.is_empty() {
            return Ok(pushed);
        }
        for b in &blasts {
            for id in self.blast(bodies, b, &push, &loose)? {
                if !pushed.contains(&id) {
                    pushed.push(id);
                }
            }
        }
        Ok(pushed)
    }

    /// Push the falling sections holding a piece of `loose` away from `b`, in body-ID order.
    fn blast(
        &self,
        bodies: &mut Bodies3d,
        b: &PendingBlast3,
        push: &BlastPush,
        loose: &BTreeSet<PieceId>,
    ) -> Result<Vec<String>, Issue> {
        let mut pushed = Vec::new();
        for (id, offsets) in &self.falling {
            if !offsets.iter().any(|(p, _)| loose.contains(p)) {
                continue;
            }
            let Some(state) = bodies.state(id) else {
                continue;
            };
            let mass: f64 = offsets
                .iter()
                .map(|(p, _)| f64::from(self.pieces[p].mass_kg))
                .sum();
            // The section's centre in the structure's metres, as the charge is.
            let away = [0, 1, 2].map(|a| {
                f64::from(state.pose.position[a]) - self.origin_m[a] - f64::from(b.position_m[a])
            });
            // Products and square roots only: no platform trigonometry or libm `hypot`.
            let distance = (away[0] * away[0] + away[1] * away[1] + away[2] * away[2]).sqrt();
            let speed = push.speed_mps(f64::from(b.amount_j), distance, mass);
            if speed <= 0.0 {
                continue;
            }
            // Outward from the charge, tipped up; straight up from a charge at its centre.
            let mut dir = if distance > 1e-9 {
                away.map(|v| v / distance)
            } else {
                [0.0; 3]
            };
            dir[1] += f64::from(push.lift);
            let len = (dir[0] * dir[0] + dir[1] * dir[1] + dir[2] * dir[2]).sqrt();
            let dir = if len > 1e-9 {
                dir.map(|v| v / len)
            } else {
                [0.0, 1.0, 0.0]
            };
            let p = mass * speed;
            #[allow(
                clippy::cast_possible_truncation,
                reason = "speed is capped and section masses are bounded (MAX_PARTS pieces of \
                          at most 100,000 kg), so the impulse fits an f32"
            )]
            let impulse = dir.map(|v| (p * v) as f32);
            bodies.apply_impulse(id, impulse).map_err(refused)?;
            pushed.push(id.clone());
        }
        Ok(pushed)
    }

    /// Every piece still in the world, by piece, with its world pose: the render seam's input.
    #[must_use]
    pub fn chunks(&self, bodies: &Bodies3d) -> Vec<Chunk3> {
        let mut out = Vec::with_capacity(self.pieces.len());
        for (id, state) in &self.state {
            if !matches!(state, PieceState::Intact | PieceState::Waiting) {
                continue;
            }
            let body = self.piece_body(*id);
            let Some(s) = bodies.state(&body) else {
                continue;
            };
            out.push(Chunk3 {
                key: PieceKey {
                    structure: self.id,
                    piece: *id,
                },
                state: *state,
                body,
                position: s.pose.position,
                rotation: s.pose.rotation,
                half_m: self.pieces[id].half_m,
            });
        }
        for (sections, state) in [
            (&self.falling, PieceState::Falling),
            (&self.rubble, PieceState::Rubble),
        ] {
            for (body, offsets) in sections {
                let Some(s) = bodies.state(body) else {
                    continue;
                };
                for (piece, offset) in offsets {
                    let o = rotate(s.pose.rotation, *offset);
                    let p = s.pose.position;
                    out.push(Chunk3 {
                        key: PieceKey {
                            structure: self.id,
                            piece: *piece,
                        },
                        state,
                        body: body.clone(),
                        position: [p[0] + o[0], p[1] + o[1], p[2] + o[2]],
                        rotation: s.pose.rotation,
                        half_m: self.pieces[piece].half_m,
                    });
                }
            }
        }
        out.sort_by_key(|c| c.key.piece);
        out
    }
}

#[cfg(test)]
mod tests {
    use super::rotate;

    #[test]
    fn rotating_by_a_quarter_turn_about_y_takes_x_to_minus_z() {
        let h = std::f32::consts::FRAC_1_SQRT_2;
        let v = rotate([0.0, h, 0.0, h], [1.0, 0.0, 0.0]);
        assert!(
            (v[0]).abs() < 1e-6 && (v[1]).abs() < 1e-6 && (v[2] + 1.0).abs() < 1e-6,
            "{v:?}"
        );
        assert_eq!(
            rotate([0.0, 0.0, 0.0, 1.0], [1.0, 2.0, 3.0]),
            [1.0, 2.0, 3.0]
        );
    }
}
