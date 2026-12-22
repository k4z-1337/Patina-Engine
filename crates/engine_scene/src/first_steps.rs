//! The first-five-minutes checklist (`EDITOR_DESIGN.md` E1): seven steps a new creator takes,
//! from opening a map to playing it.
//!
//! Progress comes from the map histories ([`UndoStack`]) that both doors write: a person's
//! Brush stroke in Studio and an agent's `transaction_apply` over MCP make the same kind of
//! entry, so one reading of those entries counts both. Play and Stop, and opening a map, are
//! not history entries; the host credits them where both doors meet ([`FirstSteps::note_played`],
//! [`FirstSteps::note_opened`]).
//!
//! What counts, whoever made the change:
//! - **Paint**: cells an edit left holding a tile (not erased), until [`PAINT_GOAL`].
//! - **Place**: an edit that left an entity in the map (a spawn, not a delete), or changed an
//!   entity's `engine.transform`.
//! - **Edit**: an edit of any other component field, or of a map property.
//! - **Undo**: any undo or redo.
//! - **Save**: any save of a map ([`UndoStack::save_count`]).
//!
//! The map is read as it stands when the host next reads the history, so an edit undone before
//! that read leaves nothing to count. Steps stay done once done.
use crate::commands::{ChangeKind, UndoStack};
use crate::document::{SceneDocument, SceneEntityId};
use glam::IVec2;
use serde_json::{Value, json};

/// The wire version of [`FirstSteps::wire`].
pub const VERSION: u32 = 1;
/// The painted cells that complete [`Step::Paint`].
pub const PAINT_GOAL: u32 = 5;
/// The most map histories whose read position is kept; the oldest is forgotten past it (a
/// forgotten history that is read again counts its whole remaining log once more, which can
/// only complete steps, never undo them).
const MAX_HISTORIES: usize = 64;

/// One checklist step, in the order the checklist shows them.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Step {
    Open,
    Paint,
    Place,
    Edit,
    Undo,
    Save,
    Play,
}

impl Step {
    pub const ALL: [Self; 7] = [
        Self::Open,
        Self::Paint,
        Self::Place,
        Self::Edit,
        Self::Undo,
        Self::Save,
        Self::Play,
    ];

    /// The step's stable wire ID.
    #[must_use]
    pub const fn id(self) -> &'static str {
        match self {
            Self::Open => "open",
            Self::Paint => "paint",
            Self::Place => "place",
            Self::Edit => "edit",
            Self::Undo => "undo",
            Self::Save => "save",
            Self::Play => "play",
        }
    }

    /// What Studio shows a person for the step, with its shortcut.
    #[must_use]
    pub const fn label(self) -> &'static str {
        match self {
            Self::Open => "Open a sample, template or project",
            Self::Paint => "Paint 5 tiles with the Brush [B]",
            Self::Place => "Place or move a character or prop",
            Self::Edit => "Change a field in the Inspector",
            Self::Undo => "Undo [Ctrl+Z] or Redo [Ctrl+Y]",
            Self::Save => "Save the map [Ctrl+S]",
            Self::Play => "Play [F5], walk, then Stop [Esc]",
        }
    }

    /// How an agent takes the step over MCP.
    #[must_use]
    pub const fn mcp(self) -> &'static str {
        match self {
            Self::Open => "Studio opens a map before it shares one, so this is done when you join",
            Self::Paint => "transaction_apply tile.paint or tile.fill with a tile other than 0",
            Self::Place => {
                "transaction_apply entity.spawn, or component.set of engine.transform xy"
            }
            Self::Edit => "transaction_apply component.set of any other field",
            Self::Undo => "undo or redo",
            Self::Save => "scene_save",
            Self::Play => {
                "viewport viewport.studio controls playing true then false, playtest_bot_run journey, or debug_session start then stop"
            }
        }
    }
}

/// Where one map history was last read.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct Seen {
    origin: u64,
    revision: u64,
    saves: u64,
}

/// The cells one paint entry has been credited with, kept while [`Step::Paint`] is open so a
/// stroke whose frames merge into one entry is counted once.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct Stroke {
    origin: u64,
    entry: u64,
    cells: u32,
}

/// The checklist's progress for one Studio session.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct FirstSteps {
    opened: bool,
    tiles: u32,
    placed: bool,
    edited: bool,
    undone: bool,
    saved: bool,
    played: bool,
    seen: Vec<Seen>,
    strokes: Vec<Stroke>,
}

impl FirstSteps {
    /// Whether `step` is done.
    #[must_use]
    pub const fn done(&self, step: Step) -> bool {
        match step {
            Step::Open => self.opened,
            Step::Paint => self.tiles >= PAINT_GOAL,
            Step::Place => self.placed,
            Step::Edit => self.edited,
            Step::Undo => self.undone,
            Step::Save => self.saved,
            Step::Play => self.played,
        }
    }

    /// How many steps are done, of the seven.
    #[must_use]
    pub fn completed(&self) -> u32 {
        // Seven steps at most: the count always fits.
        Step::ALL.iter().map(|&s| u32::from(self.done(s))).sum()
    }

    /// Painted cells counted so far, at most [`PAINT_GOAL`].
    #[must_use]
    pub const fn tiles_painted(&self) -> u32 {
        if self.tiles < PAINT_GOAL {
            self.tiles
        } else {
            PAINT_GOAL
        }
    }

    /// A map was opened to work on: a sample, a template, a project or a new map.
    pub fn note_opened(&mut self) {
        self.opened = true;
    }

    /// Play stopped after it ran, whichever door stopped it.
    pub fn note_played(&mut self) {
        self.played = true;
    }

    /// Counts what `history` recorded since it was last read, reading `doc`, the map it belongs
    /// to, as it stands now.
    pub fn observe(&mut self, history: &UndoStack, doc: &SceneDocument) {
        let origin = history.origin();
        let at = if let Some(at) = self.seen.iter().position(|s| s.origin == origin) {
            at
        } else {
            if self.seen.len() == MAX_HISTORIES {
                self.seen.remove(0);
            }
            self.seen.push(Seen {
                origin,
                revision: origin,
                saves: 0,
            });
            self.seen.len() - 1
        };
        let since = self.seen[at];
        if history.save_count() > since.saves {
            self.saved = true;
        }
        let mut newest = since.revision;
        for change in history.log().filter(|c| c.revision > since.revision) {
            newest = newest.max(change.revision);
            match change.kind {
                ChangeKind::Undo | ChangeKind::Redo => self.undone = true,
                ChangeKind::Edit => {
                    if let Some(paths) = history.touched_of(change.entry) {
                        self.credit(origin, change.entry, &paths, doc);
                    }
                }
            }
        }
        self.seen[at] = Seen {
            origin,
            revision: newest,
            saves: history.save_count(),
        };
    }

    fn credit(&mut self, origin: u64, entry: u64, paths: &[String], doc: &SceneDocument) {
        let mut cells = 0_u32;
        for path in paths {
            let Some(parts) = segments(path) else {
                continue;
            };
            let parts: Vec<&str> = parts.iter().map(String::as_str).collect();
            match parts.as_slice() {
                ["tile_layers", layer, "cells", cell] => {
                    let painted = doc
                        .layer(layer)
                        .zip(parse_cell(cell))
                        .is_some_and(|(l, c)| l.get_tile(c) != 0);
                    cells = cells.saturating_add(u32::from(painted));
                }
                // A paint too large to list its cells: counted when the layer holds tiles.
                ["tile_layers", layer, "cells"] => {
                    if doc.layer(layer).is_some_and(|l| l.painted_tile_count() > 0) {
                        cells = cells.max(PAINT_GOAL);
                    }
                }
                ["entities", id] => {
                    if id
                        .parse()
                        .is_ok_and(|id| doc.entity(SceneEntityId(id)).is_some())
                    {
                        self.placed = true;
                    }
                }
                ["entities", _, "components", "engine.transform", ..] => self.placed = true,
                ["entities", _, "components", _, ..] | ["properties", _, ..] => {
                    self.edited = true;
                }
                _ => {}
            }
        }
        if cells == 0 || self.tiles >= PAINT_GOAL {
            return;
        }
        let gained = if let Some(stroke) = self
            .strokes
            .iter_mut()
            .find(|s| s.origin == origin && s.entry == entry)
        {
            let gained = cells.saturating_sub(stroke.cells);
            stroke.cells = stroke.cells.max(cells);
            gained
        } else {
            self.strokes.push(Stroke {
                origin,
                entry,
                cells,
            });
            cells
        };
        self.tiles = self.tiles.saturating_add(gained);
        if self.tiles >= PAINT_GOAL {
            // At most PAINT_GOAL strokes were ever kept; none are needed now.
            self.strokes = Vec::new();
        }
    }

    /// The checklist as MCP reports it: the same steps, labels and state Studio shows.
    #[must_use]
    pub fn wire(&self) -> Value {
        let steps: Vec<_> = Step::ALL
            .iter()
            .map(|&s| json!({"id": s.id(), "label": s.label(), "done": self.done(s), "mcp": s.mcp()}))
            .collect();
        json!({
            "version": VERSION, "completed": self.completed(), "total": 7,
            "tiles_painted": self.tiles_painted(), "paint_goal": PAINT_GOAL, "steps": steps,
        })
    }
}

/// A history path's segments, unescaped (`~1` as `/`, `~0` as `~`); `None` for the whole
/// document (the empty path) and anything not written as a path.
fn segments(path: &str) -> Option<Vec<String>> {
    let rest = path.strip_prefix('/')?;
    Some(
        rest.split('/')
            .map(|s| s.replace("~1", "/").replace("~0", "~"))
            .collect(),
    )
}

fn parse_cell(cell: &str) -> Option<IVec2> {
    let (x, y) = cell.split_once(',')?;
    Some(IVec2::new(x.parse().ok()?, y.parse().ok()?))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::PrefabRegistry;
    use crate::command_bus::SceneEdit;
    use crate::document::EntityRecord;
    use crate::registry::ComponentRegistry;

    struct Map {
        doc: SceneDocument,
        history: UndoStack,
        registry: ComponentRegistry,
        prefabs: PrefabRegistry,
    }

    impl Map {
        fn new() -> Self {
            let mut doc = SceneDocument::new_template("First", 16);
            let id = SceneEntityId(7);
            let components = [("engine.transform".to_owned(), json!({"xy": [0.0, 0.0]}))];
            doc.entities.insert(
                id,
                EntityRecord {
                    id,
                    prefab: None,
                    components: components.into_iter().collect(),
                    extra: std::collections::BTreeMap::new(),
                },
            );
            Self {
                doc,
                history: UndoStack::new().continuing(),
                registry: ComponentRegistry::with_engine_defaults(),
                prefabs: PrefabRegistry::default(),
            }
        }

        fn run(&mut self, edits: &[SceneEdit], group: Option<u64>) {
            SceneEdit::execute_all(
                edits,
                "test",
                &mut self.history,
                &mut self.doc,
                &self.registry,
                &self.prefabs,
                group,
            )
            .unwrap();
        }

        fn paint(&mut self, cells: &[(i32, i32)], tile: i32, group: Option<u64>) {
            let layer = self.doc.tile_layers[0].name.clone();
            let edits: Vec<_> = cells
                .iter()
                .map(|&(x, y)| SceneEdit::Paint {
                    layer: layer.clone(),
                    cell: [x, y],
                    tile,
                })
                .collect();
            self.run(&edits, group);
        }
    }

    #[test]
    fn painted_cells_count_once_per_stroke_and_erasing_counts_nothing() {
        let mut m = Map::new();
        let mut steps = FirstSteps::default();
        m.paint(&[(0, 0), (1, 0)], 0, None);
        steps.observe(&m.history, &m.doc);
        assert_eq!(
            steps.tiles_painted(),
            0,
            "erasing an empty map paints nothing"
        );
        // One stroke, read between its frames: the merged entry is counted once.
        m.paint(&[(0, 0), (1, 0)], 3, Some(9));
        steps.observe(&m.history, &m.doc);
        assert_eq!(steps.tiles_painted(), 2);
        m.paint(&[(2, 0)], 3, Some(9));
        steps.observe(&m.history, &m.doc);
        steps.observe(&m.history, &m.doc);
        assert_eq!(steps.tiles_painted(), 3);
        assert!(!steps.done(Step::Paint));
        m.paint(&[(3, 0), (4, 0), (5, 0)], 3, None);
        steps.observe(&m.history, &m.doc);
        assert_eq!(steps.tiles_painted(), PAINT_GOAL);
        assert!(steps.done(Step::Paint));
        assert!(!steps.done(Step::Place) && !steps.done(Step::Edit) && !steps.done(Step::Undo));
    }

    #[test]
    fn entity_edits_undo_and_saves_complete_their_steps_from_any_actor() {
        let mut m = Map::new();
        let mut steps = FirstSteps::default();
        m.history.set_actor("stdio:agent");
        m.run(
            &[SceneEdit::Set {
                entity: SceneEntityId(7),
                component: "engine.transform".into(),
                field: "xy".into(),
                value: json!([16.0, 0.0]),
            }],
            None,
        );
        steps.observe(&m.history, &m.doc);
        assert!(steps.done(Step::Place) && !steps.done(Step::Edit));
        m.run(
            &[SceneEdit::Set {
                entity: SceneEntityId(7),
                component: "engine.name".into(),
                field: "value".into(),
                value: json!("Ash"),
            }],
            None,
        );
        steps.observe(&m.history, &m.doc);
        assert!(steps.done(Step::Edit));
        assert!(!steps.done(Step::Undo) && !steps.done(Step::Save));
        let entry = m.history.next_undo_id().unwrap();
        m.history
            .undo_entry(entry, false, &mut m.doc, &m.registry, &m.prefabs)
            .unwrap();
        m.history.mark_saved();
        steps.observe(&m.history, &m.doc);
        assert!(steps.done(Step::Undo) && steps.done(Step::Save));
        assert!(!steps.done(Step::Open) && !steps.done(Step::Play));
        steps.note_opened();
        steps.note_played();
        assert_eq!(steps.completed(), 6, "paint is still open");
        let wire = steps.wire();
        assert_eq!(wire["completed"], 6);
        assert_eq!(wire["total"], 7);
        assert_eq!(wire["steps"][1]["id"], "paint");
        assert_eq!(wire["steps"][1]["done"], false);
        assert_eq!(wire["steps"][1]["label"], Step::Paint.label());
    }

    #[test]
    fn a_deleted_entity_is_not_a_placement_and_whole_map_edits_count_nothing() {
        let mut m = Map::new();
        let mut steps = FirstSteps::default();
        m.run(
            &[SceneEdit::DeleteEntity {
                entity: SceneEntityId(7),
            }],
            None,
        );
        steps.observe(&m.history, &m.doc);
        assert_eq!(steps.completed(), 0);
        m.run(
            &[SceneEdit::SpawnEntity {
                position: [8.0, 8.0].into(),
                name: Some("Wren".into()),
                prefab: None,
                components: std::collections::BTreeMap::new(),
            }],
            None,
        );
        steps.observe(&m.history, &m.doc);
        assert!(steps.done(Step::Place), "a spawn is a placement");
        let mut other = FirstSteps::default();
        other.credit(0, 1, &[String::new(), "nonsense".into()], &m.doc);
        assert_eq!(other, FirstSteps::default());
    }

    #[test]
    fn histories_are_read_from_where_they_were_left_and_the_read_list_is_bounded() {
        let mut steps = FirstSteps::default();
        let maps: Vec<Map> = (0..=MAX_HISTORIES).map(|_| Map::new()).collect();
        for m in &maps {
            steps.observe(&m.history, &m.doc);
        }
        assert_eq!(steps.seen.len(), MAX_HISTORIES);
        let mut m = Map::new();
        m.paint(&[(0, 0)], 2, None);
        steps.observe(&m.history, &m.doc);
        steps.observe(&m.history, &m.doc);
        assert_eq!(steps.tiles_painted(), 1, "a change is counted once");
        assert_eq!(steps.seen.len(), MAX_HISTORIES);
    }
}
