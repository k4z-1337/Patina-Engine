//! The paths a history entry touched (ADR-0014 (g)): where in a document a command made its
//! change, so a later undo can tell which entries depend on which.
//!
//! A path is `/`-separated segments, each escaped as in a JSON Pointer (RFC 6901: `~` as `~0`,
//! `/` as `~1`). It names the document's logical parts, not positions in its file:
//! - `/entities/{id}` (an entity, by its decimal ID),
//! - `/entities/{id}/components/{component}` and `/entities/{id}/components/{component}/{field}`,
//! - `/tile_layers/{layer}/cells/{x},{y}`, `/tile_layers/{layer}/cells` and
//!   `/tile_layers/{layer}/tileset`,
//! - `/properties/{field}` (a scene property).
//!
//! The empty path is the whole document. Two paths overlap when one is the other or lies under
//! it ([`overlaps`]); the empty path overlaps every path.

use crate::document::SceneEntityId;
use std::collections::HashSet;

/// The most cells a paint lists; a larger paint touches its layer's cells as one path.
pub const MAX_LISTED_CELLS: usize = 4096;

/// A path from its segments, each escaped.
#[must_use]
pub fn path(segments: &[&str]) -> String {
    let mut out = String::new();
    for segment in segments {
        out.push('/');
        for c in segment.chars() {
            match c {
                '~' => out.push_str("~0"),
                '/' => out.push_str("~1"),
                c => out.push(c),
            }
        }
    }
    out
}

/// An entity: `/entities/{id}`.
#[must_use]
pub fn entity(id: SceneEntityId) -> String {
    path(&["entities", &id.0.to_string()])
}

/// One component of an entity.
#[must_use]
pub fn component(id: SceneEntityId, component: &str) -> String {
    path(&["entities", &id.0.to_string(), "components", component])
}

/// One field of an entity's component.
#[must_use]
pub fn field(id: SceneEntityId, component: &str, field: &str) -> String {
    path(&[
        "entities",
        &id.0.to_string(),
        "components",
        component,
        field,
    ])
}

/// Cells of tile layer `layer`: each cell's path, or the layer's cells as one path when there
/// are more than [`MAX_LISTED_CELLS`].
#[must_use]
pub fn cells(layer: &str, cells: impl ExactSizeIterator<Item = (i32, i32)>) -> Vec<String> {
    if cells.len() > MAX_LISTED_CELLS {
        return vec![path(&["tile_layers", layer, "cells"])];
    }
    cells
        .map(|(x, y)| path(&["tile_layers", layer, "cells", &format!("{x},{y}")]))
        .collect()
}

/// Whether `a` and `b` overlap: one is the other or lies under it.
#[must_use]
pub fn overlaps(a: &str, b: &str) -> bool {
    let under = |long: &str, short: &str| {
        long.strip_prefix(short)
            .is_some_and(|rest| rest.is_empty() || rest.starts_with('/'))
    };
    under(a, b) || under(b, a)
}

/// A set of paths that answers "does this path overlap any of them?" in time proportional to
/// the path's depth, not the set's size: a paint lists thousands of cells, and the shared host
/// answers every client from one thread. Only looked up, never iterated, so hashing order
/// cannot reach a result.
#[derive(Debug, Default)]
pub struct PathSet {
    /// The paths themselves.
    exact: HashSet<String>,
    /// Every path and each of its ancestors, the empty path included.
    covered: HashSet<String>,
}

impl PathSet {
    pub fn insert(&mut self, path: &str) {
        if self.exact.insert(path.to_owned()) {
            for p in ancestors_and_self(path) {
                if !self.covered.contains(p) {
                    self.covered.insert(p.to_owned());
                }
            }
        }
    }

    pub fn extend<'a>(&mut self, paths: impl IntoIterator<Item = &'a String>) {
        for p in paths {
            self.insert(p);
        }
    }

    /// Whether `path` overlaps a path in the set: it lies under one, is one, or has one under
    /// it. The same answer as [`overlaps`] against each.
    #[must_use]
    pub fn overlaps(&self, path: &str) -> bool {
        self.covered.contains(path) || ancestors_and_self(path).any(|p| self.exact.contains(p))
    }

    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.exact.is_empty()
    }

    /// Whether `path` itself is in the set.
    #[must_use]
    pub fn contains(&self, path: &str) -> bool {
        self.exact.contains(path)
    }

    /// Whether any of `paths` overlaps a path in the set.
    #[must_use]
    pub fn overlaps_any(&self, paths: &[String]) -> bool {
        paths.iter().any(|p| self.overlaps(p))
    }
}

/// `path`, and every path it lies under, by whole segments: the empty path first.
fn ancestors_and_self(path: &str) -> impl Iterator<Item = &str> {
    path.match_indices('/')
        .map(move |(i, _)| &path[..i])
        .chain(std::iter::once(path))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_path_set_answers_as_overlaps_does() {
        let paths = [
            "",
            "/",
            "/entities",
            "/entities/1",
            "/entities/12",
            "/entities/1/components/engine.name",
            "/entities/1/components/engine.name/value",
            "/tile_layers/a~1b/cells/1,2",
            "/tile_layers/a~1b/cells",
            "/tile_layers/a",
            "/properties/x",
        ];
        for picked in 0u32..(1 << paths.len()) {
            let members: Vec<&str> = (0..paths.len())
                .filter(|i| picked & (1 << i) != 0)
                .map(|i| paths[i])
                .collect();
            let mut set = PathSet::default();
            for m in &members {
                set.insert(m);
            }
            for q in paths {
                assert_eq!(
                    set.overlaps(q),
                    members.iter().any(|m| overlaps(m, q)),
                    "{q:?} against {members:?}"
                );
            }
        }
    }

    #[test]
    fn segments_are_escaped_and_ids_keep_all_64_bits() {
        assert_eq!(
            path(&["tile_layers", "a/b~c", "tileset"]),
            "/tile_layers/a~1b~0c/tileset"
        );
        assert_eq!(
            field(SceneEntityId(u64::MAX), "engine.transform", "position"),
            "/entities/18446744073709551615/components/engine.transform/position"
        );
    }

    #[test]
    fn overlap_is_by_whole_segments() {
        let e1 = entity(SceneEntityId(1));
        assert!(overlaps(&e1, &component(SceneEntityId(1), "engine.name")));
        assert!(overlaps(&component(SceneEntityId(1), "engine.name"), &e1));
        assert!(
            !overlaps(&e1, &entity(SceneEntityId(12))),
            "/entities/1 is not under /entities/12"
        );
        assert!(overlaps("", &e1), "the whole document");
        assert!(!overlaps(
            &field(SceneEntityId(1), "c", "x"),
            &field(SceneEntityId(1), "c", "xy")
        ));
        let layer = path(&["tile_layers", "Ground", "cells"]);
        let cell = cells("Ground", [(3, -4)].into_iter());
        assert_eq!(cell, ["/tile_layers/Ground/cells/3,-4"]);
        assert!(overlaps(&layer, &cell[0]));
    }

    #[test]
    fn a_large_paint_touches_its_layer_s_cells() {
        let many = (0..i32::try_from(MAX_LISTED_CELLS).unwrap() + 1).map(|x| (x, 0));
        assert_eq!(cells("Ground", many), ["/tile_layers/Ground/cells"]);
    }
}
