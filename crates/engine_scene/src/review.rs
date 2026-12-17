//! Semantic differences between the input and output of a scene transaction.
//! Paths match undo history. Compare authored values, including sparse prefab
//! overrides. Missing means inherited or absent, distinct from explicit null.
//! Allocator counters, storage chunk boundaries and intermediate edits are
//! intentionally invisible. This is a review of edits supported by SceneEdit.

use crate::history_path::{component, entity, field, path};
use crate::{EntityRecord, SceneDocument, SceneEntityId, TILE_CHUNK_SIDE, TileLayerDoc};
use serde::Serialize;
use serde_json::{Value, json};
use std::collections::BTreeMap;
use std::io::Write;
use thiserror::Error;

pub const MAX_DIFF_ROWS: u32 = 1024;
pub const MAX_DIFF_BYTES: u64 = 65_536;

/// A missing endpoint denotes creation or removal. Preserve explicit nulls.
#[derive(Debug, PartialEq, Serialize)]
pub struct Change {
    pub path: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub before: Option<Value>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub after: Option<Value>,
}

#[derive(Debug, Error)]
pub enum DiffError {
    #[error("the change exceeds {MAX_DIFF_ROWS} review rows")]
    Rows,
    #[error("the change exceeds {MAX_DIFF_BYTES} encoded review bytes")]
    Bytes,
    #[error("cannot identify the changed cells in {0}")]
    Cells(String),
    #[error("a change to {0} cannot be represented by a scene transaction")]
    Unsupported(String),
}

// Measure the encoded result including string escapes. Do not build a
// second, potentially oversized JSON buffer just to decide whether it fits.
struct Budget(u64);
impl Write for Budget {
    fn write(&mut self, bytes: &[u8]) -> std::io::Result<usize> {
        let count = u64::try_from(bytes.len()).map_err(std::io::Error::other)?;
        self.0 = self
            .0
            .checked_sub(count)
            .ok_or_else(|| std::io::Error::other(DiffError::Bytes))?;
        Ok(bytes.len())
    }
    fn flush(&mut self) -> std::io::Result<()> {
        Ok(())
    }
}

struct Review {
    rows: Vec<Change>,
    budget: Budget,
}

impl Review {
    fn add(
        &mut self,
        path: String,
        before: Option<Value>,
        after: Option<Value>,
    ) -> Result<(), DiffError> {
        if before == after {
            return Ok(());
        }
        if u32::try_from(self.rows.len()).map_err(|_| DiffError::Rows)? >= MAX_DIFF_ROWS {
            return Err(DiffError::Rows);
        }
        let row = Change {
            path,
            before,
            after,
        };
        if !self.rows.is_empty() {
            self.budget.write_all(b",").map_err(|_| DiffError::Bytes)?;
        }
        serde_json::to_writer(&mut self.budget, &row).map_err(|_| DiffError::Bytes)?;
        self.rows.push(row);
        Ok(())
    }

    fn record(
        &mut self,
        id: SceneEntityId,
        from: Option<&EntityRecord>,
        to: Option<&EntityRecord>,
    ) -> Result<(), DiffError> {
        let (Some(a), Some(b)) = (from, to) else {
            // The path carries the exact decimal ID, including values over 2^53.
            let summary = |r: &EntityRecord| json!({"prefab":r.prefab,"components":r.components,"extra":r.extra});
            return self.add(entity(id), from.map(summary), to.map(summary));
        };
        if a.id != b.id || a.prefab != b.prefab || a.extra != b.extra {
            return Err(DiffError::Unsupported(entity(id)));
        }
        for key in changed_keys(&a.components, &b.components) {
            let left = a.components.get(key);
            let right = b.components.get(key);
            if let (Some(Value::Object(old)), Some(Value::Object(new))) = (left, right) {
                for name in old
                    .keys()
                    .chain(new.keys().filter(|k| !old.contains_key(*k)))
                {
                    if old.get(name) != new.get(name) {
                        self.add(
                            field(id, key, name),
                            old.get(name).cloned(),
                            new.get(name).cloned(),
                        )?;
                    }
                }
            } else {
                self.add(component(id, key), left.cloned(), right.cloned())?;
            }
        }
        Ok(())
    }

    fn layer(&mut self, a: &TileLayerDoc, b: &TileLayerDoc) -> Result<(), DiffError> {
        let name = &a.name;
        if a.name != b.name
            || a.kind != b.kind
            || a.elevation != b.elevation
            || a.int_grid_size != b.int_grid_size
            || a.origin_tile != b.origin_tile
            || a.size_cells != b.size_cells
            || a.px_offset != b.px_offset
            || a.int_grid_legend != b.int_grid_legend
            || a.visible != b.visible
            || a.extra != b.extra
        {
            return Err(DiffError::Unsupported(path(&["tile_layers", name])));
        }
        if a.tileset_rel_path != b.tileset_rel_path {
            self.add(
                path(&["tile_layers", name, "tileset"]),
                a.tileset_rel_path.clone().map(Value::String),
                b.tileset_rel_path.clone().map(Value::String),
            )?;
        }
        for key in changed_keys(&a.chunks, &b.chunks) {
            let bad = || DiffError::Cells(path(&["tile_layers", name, "chunks", key]));
            let (cx, cy) = key.split_once(',').ok_or_else(bad)?;
            let origin = |s: &str| {
                s.parse::<i32>()
                    .ok()
                    .and_then(|n| n.checked_mul(TILE_CHUNK_SIDE))
                    .ok_or_else(bad)
            };
            let (x, y) = (origin(cx)?, origin(cy)?);
            let old = a.chunks.get(key);
            let new = b.chunks.get(key);
            let cells = TILE_CHUNK_SIDE
                .checked_mul(TILE_CHUNK_SIDE)
                .ok_or_else(bad)?;
            if [old, new]
                .into_iter()
                .flatten()
                .any(|v| i32::try_from(v.len()) != Ok(cells))
            {
                return Err(bad());
            }
            for offset in 0..cells {
                let index = usize::try_from(offset).map_err(|_| bad())?;
                let l = old.map_or(0, |v| v[index]);
                let r = new.map_or(0, |v| v[index]);
                if l != r {
                    let x = x.checked_add(offset % TILE_CHUNK_SIDE).ok_or_else(bad)?;
                    let y = y.checked_add(offset / TILE_CHUNK_SIDE).ok_or_else(bad)?;
                    self.add(
                        path(&["tile_layers", name, "cells", &format!("{x},{y}")]),
                        Some(json!(l)),
                        Some(json!(r)),
                    )?;
                }
            }
        }
        Ok(())
    }
}

fn changed_keys<'a, K: Ord, V: PartialEq>(
    a: &'a BTreeMap<K, V>,
    b: &'a BTreeMap<K, V>,
) -> impl Iterator<Item = &'a K> {
    a.iter()
        .filter_map(|(key, value)| (b.get(key) != Some(value)).then_some(key))
        .chain(b.keys().filter(|key| !a.contains_key(*key)))
}

/// Return every final change or refuse the review. Never hide changes behind a
/// truncated list. Compare only scenes produced by one transaction.
pub fn transaction_diff(a: &SceneDocument, b: &SceneDocument) -> Result<Vec<Change>, DiffError> {
    if a.schema_version != b.schema_version
        || a.name != b.name
        || a.tile_size != b.tile_size
        || a.origin_px != b.origin_px
        || a.size_px != b.size_px
        || a.extra != b.extra
        || a.tile_layers.len() != b.tile_layers.len()
    {
        return Err(DiffError::Unsupported("scene".into()));
    }
    let mut review = Review {
        rows: Vec::new(),
        budget: Budget(MAX_DIFF_BYTES - 2), // enclosing array
    };
    for key in changed_keys(&a.properties, &b.properties) {
        review.add(
            path(&["properties", key]),
            a.properties.get(key).cloned(),
            b.properties.get(key).cloned(),
        )?;
    }
    for &id in changed_keys(&a.entities, &b.entities) {
        review.record(id, a.entities.get(&id), b.entities.get(&id))?;
    }
    for (from, to) in a.tile_layers.iter().zip(&b.tile_layers) {
        review.layer(from, to)?;
    }
    review
        .rows
        .sort_by(|left, right| left.path.cmp(&right.path));
    Ok(review.rows)
}
