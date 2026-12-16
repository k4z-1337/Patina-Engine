//! Transient projection of one map. Hosts keep one [`Viewport`] with the held
//! map (including while parked) and lend it to every client. The caller owns
//! the logical camera center. History contains only projection changes, so a
//! pan survives undo and a rounded screen coordinate never feeds back on a switch.
//! Neither the viewport nor its history is part of a saved scene.

use crate::{
    Change, ComponentRegistry, EditorCommand, PrefabRegistry, SceneSdkError, UndoStack, tier::Tier,
};
use glam::{DVec2, Vec2};
use serde::{Deserialize, Serialize};
use std::any::Any;

const HISTORY_LIMIT: usize = 4096;
/// Maximum operations in a projection edit, also published by the registry.
pub const MAX_OPS: u32 = 16;
const MAX_ACTOR_BYTES: usize = 256;

/// The two projections of a 2D editor grid.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(try_from = "String")]
pub enum GridProjection {
    #[default]
    #[serde(rename = "orthogonal")]
    Orthogonal,
    #[serde(rename = "isometric_2_to_1")]
    Isometric2to1,
}

// Derived externally tagged unit variants would also admit {"orthogonal":null}.
impl TryFrom<String> for GridProjection {
    type Error = &'static str;

    fn try_from(value: String) -> Result<Self, Self::Error> {
        match value.as_str() {
            "orthogonal" => Ok(Self::Orthogonal),
            "isometric_2_to_1" => Ok(Self::Isometric2to1),
            _ => Err("expected orthogonal or isometric_2_to_1"),
        }
    }
}

impl GridProjection {
    /// Convert the center after a pan in projected pixels back to logical pixels.
    pub fn logical_center(self, center_world: Vec2) -> Result<Vec2, ViewError> {
        let DVec2 { x, y } = center_world.as_dvec2();
        checked_center(match self {
            Self::Orthogonal => center_world.as_dvec2(),
            Self::Isometric2to1 => DVec2::new(x + 2.0 * y, 2.0 * y - x),
        })
    }

    fn project(self, logical: Vec2) -> Result<Vec2, ViewError> {
        // The 2:1 basis in pixels is independent of the grid's tile size.
        // Widen before adding two valid coordinates near the f32 limit.
        let DVec2 { x, y } = logical.as_dvec2();
        checked_center(match self {
            Self::Orthogonal => logical.as_dvec2(),
            Self::Isometric2to1 => DVec2::new((x - y) * 0.5, (x + y) * 0.25),
        })
    }
}

fn checked_center(center: DVec2) -> Result<Vec2, ViewError> {
    if !center.is_finite() || center.abs().max_element() > f64::from(f32::MAX) {
        return Err(ViewError {
            code: "invalid_view_center",
            path: "center",
            expected: "two finite coordinates in the f32 range".into(),
            got: center.to_string(),
            hint: "Move the center within the representable range.",
        });
    }
    Ok(center.as_vec2())
}

/// Explicit projection targets make retries unambiguous. Empty struct variants
/// reject stray fields on history commands too.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "op", deny_unknown_fields)]
pub enum ViewportOp {
    #[serde(rename = "viewport.set_projection")]
    SetProjection { projection: GridProjection },
    #[serde(rename = "viewport.undo")]
    Undo {},
    #[serde(rename = "viewport.redo")]
    Redo {},
}

impl ViewportOp {
    #[must_use]
    pub const fn tier(self) -> Tier {
        Tier::Write
    }
}

/// The host supplies the current center and session context.
/// Only the typed operations are command data.
pub struct ViewRequest<'a> {
    pub ops: &'a [ViewportOp],
    pub logical_center: Vec2,
    pub expected_revision: u64,
    pub actor: &'a str,
    pub dry_run: bool,
}

/// A preview describes the proposed view at the unchanged revision.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ViewStatus {
    pub projection: GridProjection,
    /// Projected view-world pixels.
    pub center_world: Vec2,
    pub revision: u64,
    pub can_undo: bool,
    pub can_redo: bool,
}

#[derive(Debug, thiserror::Error, Serialize)]
#[error("{code} at {path}. Expected {expected}, got {got}. {hint}")]
pub struct ViewError {
    pub code: &'static str,
    pub path: &'static str,
    pub expected: String,
    pub got: String,
    pub hint: &'static str,
}

impl ViewError {
    fn history(error: SceneSdkError) -> Self {
        Self {
            code: "view_history_error",
            path: "revision",
            expected: "available view history".into(),
            got: error.to_string(),
            hint: "Read the current view before retrying.",
        }
    }
}

struct ProjectionEdit {
    before: GridProjection,
    after: GridProjection,
}

impl EditorCommand<GridProjection> for ProjectionEdit {
    fn label(&self) -> &str {
        "Set viewport projection"
    }

    fn apply(
        &mut self,
        view: &mut GridProjection,
        _: &ComponentRegistry,
        _: &PrefabRegistry,
    ) -> Result<(), SceneSdkError> {
        *view = self.after;
        Ok(())
    }

    fn undo(
        &mut self,
        view: &mut GridProjection,
        _: &ComponentRegistry,
        _: &PrefabRegistry,
    ) -> Result<(), SceneSdkError> {
        *view = self.before;
        Ok(())
    }

    fn as_any_mut(&mut self) -> &mut dyn Any {
        self
    }
}

/// One map's projection authority. A new map starts with a clean orthogonal view.
pub struct Viewport {
    projection: GridProjection,
    history: UndoStack<GridProjection>,
}

impl Default for Viewport {
    fn default() -> Self {
        Self {
            projection: GridProjection::default(),
            history: UndoStack::local(),
        }
    }
}

impl Viewport {
    #[must_use]
    pub fn revision(&self) -> u64 {
        self.history.revision()
    }

    /// Bounded log of committed edits and history operations with their actors.
    /// Entry numbers are local to this view, independent of document entry IDs.
    pub fn audit(&self) -> impl ExactSizeIterator<Item = &Change> {
        self.history.log()
    }

    pub fn status(&self, logical_center: Vec2) -> Result<ViewStatus, ViewError> {
        Ok(ViewStatus {
            projection: self.projection,
            center_world: self.projection.project(logical_center)?,
            revision: self.revision(),
            can_undo: self.history.undo_len() > 0,
            can_redo: self.history.redo_len() > 0,
        })
    }

    /// A batch of explicit sets is a single atomic edit. Undo and redo must
    /// each stand alone. Neither a preview nor a no-op consumes a revision.
    pub fn execute(
        &mut self,
        request: ViewRequest<'_>,
        registry: &ComponentRegistry,
        prefabs: &PrefabRegistry,
    ) -> Result<ViewStatus, ViewError> {
        let ViewRequest {
            ops,
            logical_center,
            expected_revision,
            actor,
            dry_run,
        } = request;
        if expected_revision != self.revision() {
            return Err(ViewError {
                code: "view_revision_conflict",
                path: "expected_revision",
                expected: self.revision().to_string(),
                got: expected_revision.to_string(),
                hint: "Read the view and retry with its revision.",
            });
        }
        if actor.len() > MAX_ACTOR_BYTES
            || actor.trim().is_empty()
            || actor.chars().any(char::is_control)
        {
            return Err(ViewError {
                code: "invalid_view_actor",
                path: "actor",
                expected: "nonblank name of at most 256 bytes without controls".into(),
                got: if actor.len() > MAX_ACTOR_BYTES {
                    "too long"
                } else {
                    "blank or contains control characters"
                }
                .into(),
                hint: "Supply a bounded actor name.",
            });
        }
        let mut result = self.status(logical_center)?;
        let within_limit = u32::try_from(ops.len()).is_ok_and(|n| n <= MAX_OPS);
        let action = match ops {
            [op @ (ViewportOp::Undo {} | ViewportOp::Redo {})] => *op,
            [.., last]
                if within_limit
                    && ops
                        .iter()
                        .all(|op| matches!(op, ViewportOp::SetProjection { .. })) =>
            {
                *last
            }
            _ => {
                return Err(ViewError {
                    code: "invalid_view_batch",
                    path: "ops",
                    expected: "1 to 16 sets or one undo or redo".into(),
                    got: if ops.is_empty() {
                        "empty batch"
                    } else if !within_limit {
                        "too many operations"
                    } else {
                        "mixed history operations"
                    }
                    .into(),
                    hint: "Send a history operation by itself.",
                });
            }
        };
        let target = match action {
            ViewportOp::SetProjection { projection } => {
                if projection == self.projection {
                    return Ok(result);
                }
                if self.history.undo_len() >= HISTORY_LIMIT {
                    return Err(ViewError {
                        code: "view_history_full",
                        path: "ops",
                        expected: "room for a projection change".into(),
                        got: "4096 live edits".into(),
                        hint: "Undo a projection change first.",
                    });
                }
                result.can_undo = true;
                result.can_redo = false;
                projection
            }
            ViewportOp::Undo {} | ViewportOp::Redo {} => {
                let undo = matches!(action, ViewportOp::Undo {});
                if (undo && !result.can_undo) || (!undo && !result.can_redo) {
                    return Err(ViewError {
                        code: "view_history_empty",
                        path: "ops[0].op",
                        expected: if undo {
                            "undo available"
                        } else {
                            "redo available"
                        }
                        .into(),
                        got: "empty history".into(),
                        hint: "Read can_undo and can_redo first.",
                    });
                }
                result.can_undo = !undo || self.history.undo_len() > 1;
                result.can_redo = undo || self.history.redo_len() > 1;
                // There are exactly two projections and no same-value entries.
                // The preview therefore needs no parallel history of snapshots.
                match self.projection {
                    GridProjection::Orthogonal => GridProjection::Isometric2to1,
                    GridProjection::Isometric2to1 => GridProjection::Orthogonal,
                }
            }
        };
        self.history.next_revision().map_err(ViewError::history)?;
        result.projection = target;
        result.center_world = target.project(logical_center)?;
        if dry_run {
            return Ok(result);
        }
        self.history.set_actor(actor);
        match action {
            ViewportOp::SetProjection { .. } => {
                let edit = ProjectionEdit {
                    before: self.projection,
                    after: target,
                };
                self.history
                    .execute(&mut self.projection, registry, prefabs, edit)
            }
            ViewportOp::Undo {} => self
                .history
                .undo(&mut self.projection, registry, prefabs)
                .map(|_| ()),
            ViewportOp::Redo {} => self
                .history
                .redo(&mut self.projection, registry, prefabs)
                .map(|_| ()),
        }
        .map_err(ViewError::history)?;
        self.status(logical_center)
    }
}
