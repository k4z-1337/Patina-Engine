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

#[cfg(test)]
mod tests {
    use super::*;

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
