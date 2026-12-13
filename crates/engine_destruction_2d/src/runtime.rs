//! The side-view destruction runtime that Studio's Play and MCP's `debug_session` both run,
//! so a hit from either does the same thing and replays the same way.
//!
//! [`Destruction2d`] is an ECS resource built from every entity with an
//! [`engine_scene::destruction::Destructible`] and a transform. Each fixed tick,
//! [`step_destruction`] runs right after `step_dynamics`. It settles sleeping sections,
//! analyses within the presets' budgets, fails overloaded joints, and drops loose sections
//! into the solver.
use crate::{DrawBody, SideView2d};
use engine_core::{App, Entity, Plugin, Resources, Stage, Transform, World};
use engine_destruction::{
    BlastPush, Hit, Issue, JournalEvent, PieceId, Structure, StructureId, StructureSet,
    journal::DamageKind,
};
use engine_ecs::physics2d::{Aabb2d, Collider2d, CollisionKind, CollisionWorld2d};
use engine_physics_rapier2d::DynamicsWorld;
use engine_scene::destruction::{
    Destructible, Finding, Placement2d, StructureFiles, cooked_from, no_place,
};
use glam::Vec2;
use std::collections::{BTreeMap, VecDeque};
use std::path::Path;

/// Journal events [`Destruction2d::recent`] keeps for inspection.
pub const RECENT_EVENTS: u32 = 64;

/// The [`CollisionWorld2d`] static layer destruction publishes standing pieces and rubble
/// to ("DEST"), so characters collide with, stand on and climb them.
pub const COLLISION_LAYER: u32 = 0x4445_5354;

#[path = "runtime_art.rs"]
mod art_set;
pub use art_set::DestructionArt;
#[path = "runtime_save.rs"]
mod record;
pub use record::{DestructionSave, RUNTIME_SAVE_VERSION};
#[path = "runtime_script.rs"]
mod script_hit;
pub use script_hit::{
    MAX_SCRIPT_HIT_J, MAX_SCRIPT_HIT_PX, MAX_SCRIPT_HITS_PER_TICK, ScriptHit, land_script_hits,
};

/// A destructible that could not be stood, and why.
#[derive(Debug, Clone, PartialEq)]
pub struct Skipped {
    pub entity: u64,
    pub code: &'static str,
    pub path: String,
    pub message: String,
    pub hint: String,
}

/// One structure's state at a glance.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct StructureSummary {
    pub structure: StructureId,
    /// Structural pieces still part of the structure.
    pub intact: u32,
    /// Sections falling in the solver.
    pub falling: u32,
    /// Loose sections queued behind the cap.
    pub waiting: u32,
    /// Sections settled into rubble.
    pub rubble: u32,
    /// The highest utilisation of any intact joint (1 is at capacity).
    pub max_stress: f32,
    /// Intact pieces whose joints are creeping toward giving way.
    pub sagging: u32,
}

/// Every side-view destructible in one running world.
pub struct Destruction2d {
    set: StructureSet,
    views: BTreeMap<StructureId, SideView2d>,
    units: u32,
    tick: u64,
    journal_len: u64,
    journal_digest: u64,
    recent: VecDeque<JournalEvent>,
    skipped: Vec<Skipped>,
    /// The views' change counters when collision was last published.
    published: Option<Vec<u64>>,
    /// Each structure's preset push, for presets that have one.
    pushes: BTreeMap<StructureId, BlastPush>,
    /// Whether explosive hits push the sections they free (on unless a game pushes itself).
    blast_push: bool,
    /// Explosive hits that broke bonds, by structure, waiting for that structure to settle.
    blasts: BTreeMap<StructureId, Vec<PendingBlast>>,
}

/// An explosive hit waiting to push the sections it frees: where it went off, in its
/// structure's metres, and its energy, as journaled.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct PendingBlast {
    pub structure: StructureId,
    pub position_m: [f32; 3],
    pub amount_j: f32,
}

impl Destruction2d {
    /// Stand every destructible in `world` in `sim`, at its transform. `ids` maps ECS
    /// entities to their stable scene IDs, which become structure IDs. Destructibles that
    /// cannot be stood are listed in [`Self::skipped`] instead of failing the session, in scene
    /// ID order, one with no transform as `scene.destructible_no_transform`
    /// ([`engine_scene::destruction::no_place`]).
    pub fn build(
        world: &World,
        ids: &BTreeMap<u64, Entity>,
        sim: &mut DynamicsWorld,
        root: Option<&Path>,
    ) -> Self {
        Self::build_from(world, ids, sim, StructureFiles::Project(root))
    }

    /// [`Self::build`], reading cooked structure files from `files`: the project, or the
    /// files an exported game carries.
    pub fn build_from(
        world: &World,
        ids: &BTreeMap<u64, Entity>,
        sim: &mut DynamicsWorld,
        files: StructureFiles<'_>,
    ) -> Self {
        let mut out = Self {
            set: StructureSet::default(),
            views: BTreeMap::new(),
            units: 0,
            tick: 0,
            journal_len: 0,
            journal_digest: FNV_OFFSET,
            recent: VecDeque::new(),
            skipped: Vec::new(),
            published: None,
            pushes: BTreeMap::new(),
            blast_push: true,
            blasts: BTreeMap::new(),
        };
        for (&id, &e) in ids {
            let Ok(d) = world.get::<&Destructible>(e) else {
                continue;
            };
            // No transform, nowhere to stand: listed with the finding the inspector and the
            // `destruction` tool give (the code validation refuses it with), and its structure
            // is not judged, as validation and export do not judge it.
            let Ok(t) = world.get::<&Transform>(e) else {
                out.skip_findings(id, &[no_place(id)]);
                continue;
            };
            let origin = [t.position.x, t.position.y];
            // Judged where this world stands it, as the checks before Play judge it.
            let place = Placement2d {
                origin_px: origin,
                pixels_per_metre: sim.settings().pixels_per_metre,
                standing: sim.body_count(),
            };
            let def = match cooked_from(files, id, &d, Some(place)) {
                Ok(def) => def,
                Err(findings) => {
                    out.skip_findings(id, &findings);
                    continue;
                }
            };
            let budgets = d.preset.budgets_2d(false);
            let built = Structure::new(&def)
                .map_err(|v| v.into_iter().next())
                .and_then(|s| {
                    SideView2d::build(sim, &def, origin, budgets)
                        .map(|view| (s, view))
                        .map_err(Some)
                });
            match built {
                Ok((structure, view)) => {
                    out.units = out.units.max(budgets.analysis_units_per_tick);
                    out.set.insert(structure);
                    out.views.insert(def.id, view);
                    if let Some(push) = d.preset.blast_push() {
                        out.pushes.insert(def.id, push);
                    }
                }
                Err(Some(i)) => out.skipped.push(Skipped {
                    entity: id,
                    code: i.code,
                    path: i.path,
                    message: format!("expected {}, got {}", i.expected, i.got),
                    hint: i.hint,
                }),
                Err(None) => {}
            }
        }
        out
    }

    fn skip_findings(&mut self, id: u64, findings: &[Finding]) {
        for f in findings {
            self.skipped.push(Skipped {
                entity: id,
                code: f.code,
                path: f.path.clone(),
                message: format!("expected {}, got {}", f.expected, f.got),
                hint: f.hint.clone(),
            });
        }
    }

    /// Whether any destructible is standing.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.views.is_empty()
    }

    /// Destructibles that could not be stood.
    #[must_use]
    pub fn skipped(&self) -> &[Skipped] {
        &self.skipped
    }

    /// Fixed ticks stepped.
    #[must_use]
    pub fn tick(&self) -> u64 {
        self.tick
    }

    /// Journal events so far, and the FNV-1a digest of their fixed-width encoding.
    #[must_use]
    pub fn journal(&self) -> (u64, u64) {
        (self.journal_len, self.journal_digest)
    }

    /// The latest [`RECENT_EVENTS`] journal events, oldest first.
    pub fn recent(&self) -> impl Iterator<Item = &JournalEvent> {
        self.recent.iter()
    }

    /// The side view of structure `id`.
    #[must_use]
    pub fn view(&self, id: StructureId) -> Option<&SideView2d> {
        self.views.get(&id)
    }

    /// Structure `id`'s bodies in `sim`, for drawing, with stress and sag cues.
    #[must_use]
    pub fn bodies_of(&self, id: StructureId, sim: &DynamicsWorld) -> Vec<DrawBody> {
        let Some(v) = self.views.get(&id) else {
            return Vec::new();
        };
        let mut bodies = v.bodies(sim);
        if let Some(s) = self.set.get(id) {
            v.cue(&mut bodies, s, self.set.analysis(id));
        }
        bodies
    }

    /// Every destruction body in `sim`, by structure, for drawing, with stress and sag cues.
    #[must_use]
    pub fn bodies(&self, sim: &DynamicsWorld) -> Vec<DrawBody> {
        let mut out = Vec::new();
        for (id, v) in &self.views {
            let mut bodies = v.bodies(sim);
            if let Some(s) = self.set.get(*id) {
                v.cue(&mut bodies, s, self.set.analysis(*id));
            }
            out.extend(bodies);
        }
        out
    }

    /// Hit destructible `structure` at world pixel `at_px` with `amount` joules of `kind`,
    /// on the current tick. Studio's Play and MCP's `debug_session` hit through this.
    pub fn hit(
        &mut self,
        structure: StructureId,
        kind: DamageKind,
        amount: f32,
        at_px: [f32; 2],
        source: u64,
    ) -> Result<Vec<JournalEvent>, Issue> {
        let hit = self.prepare(structure, kind, amount, at_px, source)?;
        let events = self.set.damage(structure, self.tick, &hit)?;
        let broke = events
            .iter()
            .any(|e| matches!(e, JournalEvent::BondBroken { .. }));
        if kind == DamageKind::Explosive
            && broke
            && self.blast_push
            && self.pushes.contains_key(&structure)
        {
            self.blasts
                .entry(structure)
                .or_default()
                .push(PendingBlast {
                    structure,
                    position_m: hit.position,
                    amount_j: hit.amount,
                });
        }
        self.record(&events);
        Ok(events)
    }

    /// Whether explosive hits push the sections they free ([`BlastPush`], from each
    /// destructible's preset). On by default. A game that throws pieces itself turns it off,
    /// so nothing is pushed twice; turning it off also drops blasts not yet applied.
    pub fn set_blast_push(&mut self, on: bool) {
        self.blast_push = on;
        if !on {
            self.blasts.clear();
        }
    }

    /// Whether explosive hits push the sections they free.
    #[must_use]
    pub fn blast_push(&self) -> bool {
        self.blast_push
    }

    /// Explosive hits that broke bonds and wait for their structure to settle, by structure.
    #[must_use]
    pub fn pending_blasts(&self) -> Vec<PendingBlast> {
        self.blasts.values().flatten().copied().collect()
    }

    /// The hit [`Self::hit`] would apply, refused the same way, changing nothing: the
    /// structural piece nearest `at_px` is the one struck.
    pub fn prepare(
        &self,
        structure: StructureId,
        kind: DamageKind,
        amount: f32,
        at_px: [f32; 2],
        source: u64,
    ) -> Result<Hit, Issue> {
        if !(amount.is_finite() && amount >= 0.0 && at_px.iter().all(|c| c.is_finite())) {
            return Err(Issue {
                code: "destruction.hit_invalid",
                path: "hit".into(),
                expected: "a finite, non-negative amount and a finite position".into(),
                got: format!("amount {amount}, position {at_px:?}"),
                hint: "Send finite damage in joules at a world position in pixels.".into(),
            });
        }
        let Some(view) = self.views.get(&structure) else {
            return Err(Issue {
                code: "destruction.unknown_structure",
                path: format!("entity {}", structure.0),
                expected: "a destructible standing in this session".into(),
                got: "none".into(),
                hint: "Hit an entity listed by destruction validate, after the session starts."
                    .into(),
            });
        };
        let at_m = view.to_metres(at_px);
        let piece = view.nearest_piece(at_m).unwrap_or(PieceId(0));
        #[allow(
            clippy::cast_possible_truncation,
            reason = "hit positions are f32 in the journal; within the solver's range this rounds"
        )]
        let position = [at_m[0] as f32, at_m[1] as f32, 0.0];
        Ok(Hit {
            piece,
            kind,
            amount,
            position,
            direction: [0.0, 0.0, -1.0],
            source,
        })
    }

    /// Every standing structure: its ID and counts of intact, falling, waiting and rubble
    /// sections, for inspectors.
    #[must_use]
    pub fn summary(&self) -> Vec<StructureSummary> {
        self.views
            .iter()
            .map(|(id, v)| {
                let mut bodies = v.bodies_without_poses();
                if let Some(s) = self.set.get(*id) {
                    v.cue(&mut bodies, s, self.set.analysis(*id));
                }
                StructureSummary {
                    structure: *id,
                    intact: v.intact(),
                    falling: v.active(),
                    waiting: v.waiting(),
                    rubble: v.rubble(),
                    max_stress: bodies.iter().map(|b| b.stress).fold(0.0, f32::max),
                    sagging: u32::try_from(bodies.iter().filter(|b| b.sag_px > 0.0).count())
                        .unwrap_or(u32::MAX),
                }
            })
            .collect()
    }

    /// One fixed tick, after the solver stepped: debris damage, settle, analyse, fail, drop.
    pub fn step(&mut self, sim: &mut DynamicsWorld) -> Result<Vec<JournalEvent>, Issue> {
        let views: Vec<&SideView2d> = self.views.values().collect();
        let debris = crate::debris_hits(&views, sim);
        let mut out = Vec::new();
        for (structure, hit) in debris {
            out.extend(self.set.damage(structure, self.tick, &hit)?);
        }
        for view in self.views.values_mut() {
            view.tick(sim)?;
        }
        self.tick = self.tick.saturating_add(1);
        self.set.tick(self.units);
        let events = self.set.settle(self.tick);
        for view in self.views.values_mut() {
            view.apply(sim, &events)?;
        }
        self.throw(sim, &events)?;
        out.extend(events);
        self.record(&out);
        Ok(out)
    }

    /// Each structure with explosive hits pending that has now settled: push the sections
    /// that came loose as it settled, once per hit, then drop its hits. A structure still
    /// being analysed keeps them for a later tick, so the push does not depend on the
    /// analysis budget.
    fn throw(&mut self, sim: &mut DynamicsWorld, events: &[JournalEvent]) -> Result<(), Issue> {
        let ready: Vec<StructureId> = self
            .blasts
            .keys()
            .copied()
            .filter(|id| self.set.is_settled(*id))
            .collect();
        for id in ready {
            let blasts = self.blasts.remove(&id).unwrap_or_default();
            let loose: std::collections::BTreeSet<PieceId> = events
                .iter()
                .filter_map(|e| match e {
                    JournalEvent::Detached {
                        structure, island, ..
                    } if *structure == id => Some(island.iter().copied()),
                    _ => None,
                })
                .flatten()
                .collect();
            let (Some(view), Some(push)) = (self.views.get(&id), self.pushes.get(&id)) else {
                continue;
            };
            if loose.is_empty() || !self.blast_push {
                continue;
            }
            for b in blasts {
                let at = [f64::from(b.position_m[0]), f64::from(b.position_m[1])];
                view.blast(sim, at, f64::from(b.amount_j), push, &loose)?;
            }
        }
        Ok(())
    }

    /// Publish standing pieces and rubble to `space`'s [`COLLISION_LAYER`] if they changed
    /// since the last publish. Returns whether it published.
    pub fn publish_collision(
        &mut self,
        sim: &DynamicsWorld,
        space: &mut CollisionWorld2d,
    ) -> Result<bool, Issue> {
        let now: Vec<u64> = self.views.values().map(SideView2d::changes).collect();
        if self.published.as_ref() == Some(&now) {
            return Ok(false);
        }
        let boxes: Vec<Collider2d> = self
            .views
            .values()
            .flat_map(|v| v.static_boxes(sim))
            .filter_map(|[x0, y0, x1, y1]| {
                Aabb2d::new(Vec2::new(x0, y0), Vec2::new(x1, y1)).map(|bounds| Collider2d {
                    bounds,
                    kind: CollisionKind::Solid,
                })
            })
            .collect();
        space
            .set_statics(COLLISION_LAYER, boxes)
            .map_err(|e| Issue {
                code: "destruction.too_many_boxes",
                path: "collision".into(),
                expected: "at most 65,536 standing boxes in one world".into(),
                got: e,
                hint: "Cook fewer, larger pieces, or let rubble settle into fewer sections.".into(),
            })?;
        self.published = Some(now);
        Ok(true)
    }

    /// A digest of the journal and of every destruction body's pose, for replays.
    #[must_use]
    pub fn digest(&self, sim: &DynamicsWorld) -> u64 {
        let mut h = Fnv(self.journal_digest);
        h.eat(&self.journal_len.to_le_bytes());
        for b in self.bodies(sim) {
            h.eat(b.id.as_bytes());
            for v in [b.position[0], b.position[1], b.rotation] {
                h.eat(&v.to_bits().to_le_bytes());
            }
        }
        // Pending blasts change what happens next. Hashed only when there are some, so
        // digests of runs without explosives are as they were.
        for b in self.blasts.values().flatten() {
            h.eat(&b.structure.0.to_le_bytes());
            for v in [
                b.position_m[0],
                b.position_m[1],
                b.position_m[2],
                b.amount_j,
            ] {
                h.eat(&v.to_bits().to_le_bytes());
            }
        }
        h.0
    }

    fn record(&mut self, events: &[JournalEvent]) {
        for e in events {
            if let Ok(bytes) = engine_destruction::journal::encode_journal(std::slice::from_ref(e))
            {
                let mut h = Fnv(self.journal_digest);
                h.eat(&bytes);
                self.journal_digest = h.0;
            }
            self.journal_len = self.journal_len.saturating_add(1);
            if self.recent.len() >= usize::try_from(RECENT_EVENTS).unwrap_or(usize::MAX) {
                self.recent.pop_front();
            }
            self.recent.push_back(e.clone());
        }
    }
}

const FNV_OFFSET: u64 = 0xcbf2_9ce4_8422_2325;
struct Fnv(u64);
impl Fnv {
    fn eat(&mut self, bytes: &[u8]) {
        for b in bytes {
            self.0 = (self.0 ^ u64::from(*b)).wrapping_mul(0x0100_0000_01b3);
        }
    }
}

/// Destruction's journal events from the latest [`step_destruction`], and any issue it hit.
#[derive(Debug, Default)]
pub struct DestructionEvents {
    pub events: Vec<JournalEvent>,
    pub issue: Option<Issue>,
}

/// The fixed-tick system: run right after `step_dynamics`. Does nothing without both a
/// [`DynamicsWorld`] and a [`Destruction2d`] resource, so it costs nothing when unused.
pub fn step_destruction(_world: &mut World, res: &mut Resources) {
    if !(res.contains::<DynamicsWorld>() && res.contains::<Destruction2d>()) {
        return;
    }
    let (Some(mut sim), Some(mut d)) =
        (res.remove::<DynamicsWorld>(), res.remove::<Destruction2d>())
    else {
        return;
    };
    let mut out = match d.step(&mut sim) {
        Ok(events) => DestructionEvents {
            events,
            issue: None,
        },
        Err(issue) => DestructionEvents {
            events: Vec::new(),
            issue: Some(issue),
        },
    };
    let space = res.get_or_insert_default::<CollisionWorld2d>();
    if let Err(issue) = d.publish_collision(&sim, space) {
        out.issue.get_or_insert(issue);
    }
    res.insert(out);
    res.insert(d);
    res.insert(sim);
}

/// Runs destruction in a game, the same runtime Studio's Play and MCP's `debug_session`
/// run: add it after the dynamics plugin, whose `dynamics.step` it follows each fixed tick,
/// then call [`start`] once the game's scene is instantiated.
#[derive(Debug, Default, Clone, Copy)]
pub struct Destruction2dPlugin;

impl Plugin for Destruction2dPlugin {
    fn build(&self, app: &mut App) {
        app.add_named_system(Stage::FixedUpdate, "destruction.step", step_destruction);
    }
}

/// Start destruction for a scene a game instantiated: every entity in `ids` (scene entity ID
/// to live entity, as instantiating gives it) with `engine.destructible` and a transform
/// stands as fixed pieces in the world's [`DynamicsWorld`], and characters collide with
/// them from the first tick. Structures cook from their recipes; `root` is the project
/// directory for those that name a structure file (`None` where there is no filesystem,
/// such as the web). Returns the entities that could not stand, with why; refuses
/// (`destruction.no_dynamics`) without a `DynamicsWorld` resource.
pub fn start(
    world: &World,
    res: &mut Resources,
    ids: &BTreeMap<u64, Entity>,
    root: Option<&Path>,
) -> Result<Vec<Skipped>, Issue> {
    start_from(world, res, ids, StructureFiles::Project(root))
}

/// [`start`], reading cooked structure files from `files`: the project, or the files an
/// exported game carries (a Web game has no file system).
pub fn start_from(
    world: &World,
    res: &mut Resources,
    ids: &BTreeMap<u64, Entity>,
    files: StructureFiles<'_>,
) -> Result<Vec<Skipped>, Issue> {
    let Some(mut sim) = res.remove::<DynamicsWorld>() else {
        return Err(Issue {
            code: "destruction.no_dynamics",
            path: "resources.DynamicsWorld".into(),
            expected: "the dynamics plugin added before destruction starts".into(),
            got: "no DynamicsWorld resource".into(),
            hint: "Add DynamicsPlugin, then Destruction2dPlugin, and start after the scene loads."
                .into(),
        });
    };
    let d = Destruction2d::build_from(world, ids, &mut sim, files);
    let skipped = d.skipped().to_vec();
    res.insert(sim);
    res.insert(d);
    publish_collision(res)?;
    Ok(skipped)
}

/// Publish destruction's standing pieces and rubble to the world's [`CollisionWorld2d`]
/// now, before the first fixed tick, so characters collide with them from tick one. Hosts
/// call this right after inserting [`Destruction2d`]; [`step_destruction`] keeps it current.
pub fn publish_collision(res: &mut Resources) -> Result<(), Issue> {
    if !(res.contains::<DynamicsWorld>() && res.contains::<Destruction2d>()) {
        return Ok(());
    }
    let (Some(sim), Some(mut d)) = (res.remove::<DynamicsWorld>(), res.remove::<Destruction2d>())
    else {
        return Ok(());
    };
    let out = d.publish_collision(&sim, res.get_or_insert_default::<CollisionWorld2d>());
    res.insert(d);
    res.insert(sim);
    out.map(|_| ())
}
