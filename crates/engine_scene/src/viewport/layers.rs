//! Studio's per-map layer eyes and locks. Both are transient view state, kept in the map's view
//! history like every other desktop control, and indexed by a tile layer's position in the
//! scene. Studio's own door and the shared MCP door check them with the same functions here.
use serde::{Deserialize, Deserializer, Serialize, Serializer, de};
use serde_json::{Value, json};

use super::{ViewError, studio::StudioControls};
use crate::{SceneDocument, command_bus::SceneEdit};

/// How many tile layers an eye or a lock can address. A policy cap (rule 10), not arithmetic:
/// raise it by decision together with [`LayerSet`]'s storage. Layers past it stay listed and
/// editable, but their eye and lock cannot be set.
pub const MAX_VIEW_LAYERS: u32 = 256;
// Four 64-bit words hold the cap exactly.
const _: () = assert!(MAX_VIEW_LAYERS == 4 * 64);

/// The layer Studio draws as an overlay. Its eye is `controls.collision`, never a bit here.
pub const COLLISION_LAYER: &str = "Collision";

/// A set of tile-layer indices below [`MAX_VIEW_LAYERS`]. On the wire it is an ascending JSON
/// array of unique `u32` indices; reading one never collects the untrusted array first.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct LayerSet([u64; 4]);

/// The word and bit of index `i`, or `None` past the cap.
fn slot(i: u32) -> Option<(usize, u64)> {
    if i >= MAX_VIEW_LAYERS {
        return None;
    }
    let word = usize::try_from(i / 64).ok()?;
    Some((word, 1 << (i % 64)))
}

impl LayerSet {
    /// Whether index `i` is in the set; false past the cap.
    #[must_use]
    pub fn contains(self, i: u32) -> bool {
        slot(i).is_some_and(|(word, bit)| self.0[word] & bit != 0)
    }

    /// This set with index `i` added (`on`) or removed; `None` past the cap.
    #[must_use]
    pub fn with(mut self, i: u32, on: bool) -> Option<Self> {
        let (word, bit) = slot(i)?;
        if on {
            self.0[word] |= bit;
        } else {
            self.0[word] &= !bit;
        }
        Some(self)
    }

    /// The indices in the set, ascending.
    pub fn indices(self) -> impl Iterator<Item = u32> {
        (0..MAX_VIEW_LAYERS).filter(move |&i| self.contains(i))
    }

    #[must_use]
    pub fn is_empty(self) -> bool {
        self.0.iter().all(|&word| word == 0)
    }

    /// The wire schema, published on viewport reads through `studio_controls_schema`.
    #[must_use]
    pub fn schema() -> Value {
        json!({
            "type": "array",
            "items": {"type": "integer", "minimum": 0, "maximum": MAX_VIEW_LAYERS - 1},
            "uniqueItems": true,
            "maxItems": MAX_VIEW_LAYERS,
        })
    }
}

impl Serialize for LayerSet {
    fn serialize<S: Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
        serializer.collect_seq(self.indices())
    }
}

impl<'de> Deserialize<'de> for LayerSet {
    fn deserialize<D: Deserializer<'de>>(d: D) -> Result<Self, D::Error> {
        struct Indices;
        impl<'de> de::Visitor<'de> for Indices {
            type Value = LayerSet;

            fn expecting(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
                write!(
                    f,
                    "an array of unique tile-layer indices below {MAX_VIEW_LAYERS}"
                )
            }

            // Stop at the first bad element. Unique indices below the cap bound the array.
            fn visit_seq<A: de::SeqAccess<'de>>(self, mut seq: A) -> Result<LayerSet, A::Error> {
                let mut set = LayerSet::default();
                while let Some(i) = seq.next_element::<u32>()? {
                    if set.contains(i) {
                        return Err(de::Error::custom(format_args!(
                            "duplicate tile-layer index {i}"
                        )));
                    }
                    set = set.with(i, true).ok_or_else(|| {
                        de::Error::invalid_value(de::Unexpected::Unsigned(u64::from(i)), &self)
                    })?;
                }
                Ok(set)
            }
        }
        d.deserialize_seq(Indices)
    }
}

/// The index of the first tile layer named `name`, the same lookup as [`SceneDocument::layer`].
#[must_use]
pub fn layer_index(doc: &SceneDocument, name: &str) -> Option<u32> {
    let at = doc.tile_layers.iter().position(|l| l.name == name)?;
    u32::try_from(at).ok()
}

/// The eye and lock index of the tile layer at `position`: the first index with its name, the
/// one every edit, the Layers panel and the renderer resolve that name to. `None` past the
/// layers or past [`MAX_VIEW_LAYERS`].
#[must_use]
pub fn view_index(doc: &SceneDocument, position: usize) -> Option<u32> {
    layer_index(doc, &doc.tile_layers.get(position)?.name).filter(|&i| i < MAX_VIEW_LAYERS)
}

/// Tile layer names in scene order, the order eye and lock indices count in.
pub fn layer_names(doc: &SceneDocument) -> impl Iterator<Item = &str> {
    doc.tile_layers.iter().map(|l| l.name.as_str())
}

/// Checks the layer fields `next` changes from `current` against `doc`'s tile layers. Every
/// door calls this before a preview or commit, so a stored inverse is checked too. Nothing is
/// clamped: an unknown index or a bit on the Collision layer's eye is refused.
///
/// # Errors
/// `unknown_view_layer` for an index past the map's tile layers, `duplicate_view_layer` for a
/// layer whose name an earlier layer already has, and `collision_layer_eye` for a hidden
/// Collision layer.
pub fn check_controls(
    doc: &SceneDocument,
    current: &StudioControls,
    next: &StudioControls,
) -> Result<(), ViewError> {
    let count = u32::try_from(doc.tile_layers.len()).unwrap_or(u32::MAX);
    for (path, before, after) in [
        (
            "ops[].controls.hidden_layers",
            current.hidden_layers,
            next.hidden_layers,
        ),
        (
            "ops[].controls.locked_layers",
            current.locked_layers,
            next.locked_layers,
        ),
    ] {
        if before == after {
            continue;
        }
        if let Some(i) = after.indices().find(|&i| i >= count) {
            return Err(ViewError {
                code: "unknown_view_layer",
                path,
                expected: format!("indices below the map's {count} tile layers"),
                got: i.to_string(),
                hint: "Read viewport layers for this map's indices.",
            });
        }
        // A later layer with an earlier one's name shares that layer's eye and lock: edits,
        // the Layers panel and the renderer all resolve the name to the first.
        for i in after.indices() {
            let Some(at) = usize::try_from(i).ok() else {
                continue;
            };
            let Some(layer) = doc.tile_layers.get(at) else {
                continue;
            };
            if let Some(first) = view_index(doc, at).filter(|&first| first != i) {
                return Err(ViewError {
                    code: "duplicate_view_layer",
                    path,
                    expected: format!("index {first}, the first tile layer named {}", layer.name),
                    got: format!("index {i} ({})", layer.name),
                    hint: "Layers sharing a name share the first one's eye and lock; name its \
                           index, or rename the layer.",
                });
            }
        }
    }
    if current.hidden_layers != next.hidden_layers
        && let Some(i) = next.hidden_layers.indices().find(|&i| {
            usize::try_from(i)
                .ok()
                .and_then(|at| doc.tile_layers.get(at))
                .is_some_and(|l| l.name == COLLISION_LAYER)
        })
    {
        return Err(ViewError {
            code: "collision_layer_eye",
            path: "ops[].controls.hidden_layers",
            expected: "controls.collision for the Collision layer's eye".into(),
            got: format!("index {i} ({COLLISION_LAYER})"),
            hint: "Leave the Collision index out and send {\"collision\":false} to hide it.",
        });
    }
    Ok(())
}

/// An edit that would write a layer the person locked.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct LayerLocked {
    /// Position of the refused edit in the caller's batch (in memory only).
    pub edit: usize,
    /// The locked layer's index in scene order.
    pub index: u32,
    pub layer: String,
    /// The edit names a terrain source whose derived display layer is the locked one.
    pub via_terrain_display: bool,
}

impl std::fmt::Display for LayerLocked {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(
            f,
            "Layer '{}' is locked — unlock it in the Layers panel before painting.",
            self.layer
        )
    }
}

impl From<LayerLocked> for crate::SceneSdkError {
    fn from(locked: LayerLocked) -> Self {
        Self::LayerLocked {
            layer: locked.layer,
            index: locked.index,
        }
    }
}

/// Refuses the first edit that writes a tile layer in `locked`: a paint, fill or tileset change
/// on it, or a paint, fill or terrain paint on a terrain source whose display layer is locked
/// (the terrain brush repaints the display). Entity, component, scene property
/// and asset path edits never write tiles and pass. Layer names resolve as
/// [`SceneDocument::layer`] does, so a duplicate name means the first layer with it.
///
/// # Errors
/// The first edit, in batch order, that writes a locked layer.
pub fn refuse_locked(
    doc: &SceneDocument,
    locked: LayerSet,
    edits: &[SceneEdit],
) -> Result<(), LayerLocked> {
    if locked.is_empty() {
        return Ok(());
    }
    let refuse = |edit: usize, name: &str, via_terrain_display: bool| match layer_index(doc, name) {
        Some(index) if locked.contains(index) => Err(LayerLocked {
            edit,
            index,
            layer: name.to_owned(),
            via_terrain_display,
        }),
        _ => Ok(()),
    };
    for (at, edit) in edits.iter().enumerate() {
        let (layer, brush) = match edit {
            SceneEdit::Paint { layer, .. } | SceneEdit::Fill { layer, .. } => (layer, true),
            SceneEdit::SetTileset { layer, .. } => (layer, false),
            #[cfg(feature = "terrain")]
            SceneEdit::Terrain { layer, .. } => (layer, true),
            _ => continue,
        };
        refuse(at, layer, false)?;
        // A paint or fill on a terrain source runs the terrain brush, which repaints the
        // source's display layer as well. The binding is read from `doc` as it is before the
        // batch, so a batch that binds a display and then paints is checked against the old one.
        #[cfg(feature = "terrain")]
        if brush && let Some(display) = crate::terrain::display_for(doc, layer) {
            refuse(at, display, true)?;
        }
        #[cfg(not(feature = "terrain"))]
        let _ = brush;
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{SceneEntityId, TileLayerDoc};
    use serde::de::value::{Error as ValueError, SeqDeserializer};
    use std::cell::Cell;

    fn set(indices: &[u32]) -> LayerSet {
        indices
            .iter()
            .fold(LayerSet::default(), |s, &i| s.with(i, true).unwrap())
    }

    /// Feeds `items` one at a time and counts how many the reader pulled.
    fn pulled(items: impl Iterator<Item = u32>) -> (Result<LayerSet, ValueError>, u32) {
        let count = Cell::new(0_u32);
        let feed = items.inspect(|_| count.set(count.get() + 1));
        let result = LayerSet::deserialize(SeqDeserializer::<_, ValueError>::new(feed));
        (result, count.get())
    }

    #[test]
    fn a_layer_set_is_bounded_unique_and_never_collects_an_untrusted_array() {
        let full = LayerSet::default().with(255, true).unwrap();
        assert!(full.contains(255) && !full.contains(254) && !full.contains(256));
        assert_eq!(LayerSet::default().with(256, true), None);
        assert_eq!(LayerSet::default().with(u32::MAX, false), None);
        assert!(!full.contains(u32::MAX));
        assert!(full.with(255, false).unwrap().is_empty());
        // Every word boundary is addressable on its own.
        for i in [0, 63, 64, 127, 128, 191, 192, 255] {
            let one = set(&[i]);
            assert_eq!(one.indices().collect::<Vec<_>>(), [i]);
            assert_eq!(serde_json::to_value(one).unwrap(), json!([i]));
        }
        // Ascending on the wire whatever order the bits were set in.
        let mixed = set(&[200, 3, 64, 0, 255]);
        assert_eq!(serde_json::to_string(&mixed).unwrap(), "[0,3,64,200,255]");
        assert_eq!(
            serde_json::from_str::<LayerSet>("[255,0,200,64,3]").unwrap(),
            mixed
        );
        assert_eq!(
            serde_json::from_value::<LayerSet>(json!([])).unwrap(),
            LayerSet::default()
        );
        let every: Vec<u32> = (0..MAX_VIEW_LAYERS).collect();
        let all = serde_json::from_value::<LayerSet>(json!(every)).unwrap();
        assert_eq!(all.indices().collect::<Vec<_>>(), every);
        // The reader stops at the first bad element of an endless array.
        for (items, at) in [(vec![0, u32::MAX], 2), (vec![256], 1), (vec![7, 3, 7], 3)] {
            let (result, count) = pulled(items.into_iter().chain(std::iter::repeat(1)));
            assert!(result.is_err());
            assert_eq!(count, at);
        }
        for bad in [
            json!(null),
            json!(true),
            json!(0),
            json!("0"),
            json!({}),
            json!([256]),
            json!([4_294_967_295_u32]),
            json!([4_294_967_296_u64]),
            json!([-1]),
            json!([1.5]),
            json!(["0"]),
            json!([null]),
            json!([[0]]),
            json!([{}]),
            json!([2, 2]),
        ] {
            assert!(
                serde_json::from_value::<LayerSet>(bad.clone()).is_err(),
                "{bad}"
            );
        }
        assert_eq!(LayerSet::schema()["items"]["maximum"], 255);
        assert_eq!(LayerSet::schema()["maxItems"], 256);
    }

    fn paint(layer: &str) -> SceneEdit {
        SceneEdit::Paint {
            layer: layer.into(),
            cell: [0, 0],
            tile: 1,
        }
    }

    #[test]
    fn refuse_locked_covers_paint_fill_tileset_and_both_terrain_layers() {
        // Ground 0, Decor 1, Collision 2, and a second Ground 3.
        let mut doc = SceneDocument::new_template("Locks", 16);
        doc.tile_layers.push(TileLayerDoc::new("Ground", 0.0));
        assert_eq!(layer_index(&doc, "Ground"), Some(0));
        assert_eq!(layer_index(&doc, "Missing"), None);
        assert_eq!(
            layer_names(&doc).collect::<Vec<_>>(),
            ["Ground", "Decor", "Collision", "Ground"]
        );
        let untouched = [
            SceneEdit::SpawnEntity {
                position: [0., 0.].into(),
                name: None,
                prefab: None,
                components: std::collections::BTreeMap::new(),
            },
            SceneEdit::Set {
                entity: SceneEntityId(1),
                component: "engine.transform".into(),
                field: "x".into(),
                value: json!(1),
            },
            SceneEdit::SetSceneProperty {
                field: "gravity".into(),
                value: json!(1),
            },
            SceneEdit::UseSlashInAssetPaths {},
            paint("Missing"),
        ];
        assert_eq!(refuse_locked(&doc, set(&[0, 1, 2, 3]), &untouched), Ok(()));
        let writes = [
            paint("Decor"),
            SceneEdit::Fill {
                layer: "Decor".into(),
                cell: [1, 1],
                tile: 2,
            },
            SceneEdit::SetTileset {
                layer: "Decor".into(),
                path: None,
            },
        ];
        for (at, edit) in writes.iter().enumerate() {
            let batch = [untouched[0].clone(), edit.clone()];
            assert_eq!(refuse_locked(&doc, LayerSet::default(), &batch), Ok(()));
            assert_eq!(refuse_locked(&doc, set(&[0, 2, 3]), &batch), Ok(()), "{at}");
            assert_eq!(
                refuse_locked(&doc, set(&[1]), &batch),
                Err(LayerLocked {
                    edit: 1,
                    index: 1,
                    layer: "Decor".into(),
                    via_terrain_display: false,
                })
            );
        }
        // A duplicate name is the first layer with it, as every edit resolves it.
        assert_eq!(refuse_locked(&doc, set(&[3]), &[paint("Ground")]), Ok(()));
        let first = refuse_locked(&doc, set(&[0]), &[paint("Ground")]).unwrap_err();
        assert_eq!((first.edit, first.index), (0, 0));
        assert_eq!(
            first.to_string(),
            "Layer 'Ground' is locked — unlock it in the Layers panel before painting."
        );
        #[cfg(feature = "terrain")]
        {
            doc.properties.insert(
                crate::terrain::PROPERTY.name.into(),
                json!({"Ground": {"display": "Decor"}}),
            );
            let terrain = [SceneEdit::Terrain {
                layer: "Ground".into(),
                cell: [0, 0],
                terrain: 1,
            }];
            assert_eq!(refuse_locked(&doc, set(&[2, 3]), &terrain), Ok(()));
            assert_eq!(
                refuse_locked(&doc, set(&[1]), &terrain),
                Err(LayerLocked {
                    edit: 0,
                    index: 1,
                    layer: "Decor".into(),
                    via_terrain_display: true,
                })
            );
            assert!(
                !refuse_locked(&doc, set(&[0, 1]), &terrain)
                    .unwrap_err()
                    .via_terrain_display
            );
            // A paint or fill on a terrain source repaints its display through the terrain
            // brush too (Studio's wider brushes, stamps and Fill tool, and tile.paint and
            // tile.fill), so the display's lock refuses it.
            for edit in [
                paint("Ground"),
                SceneEdit::Fill {
                    layer: "Ground".into(),
                    cell: [0, 0],
                    tile: 1,
                },
            ] {
                assert_eq!(
                    refuse_locked(&doc, set(&[2, 3]), std::slice::from_ref(&edit)),
                    Ok(())
                );
                assert_eq!(
                    refuse_locked(&doc, set(&[1]), std::slice::from_ref(&edit)),
                    Err(LayerLocked {
                        edit: 0,
                        index: 1,
                        layer: "Decor".into(),
                        via_terrain_display: true,
                    }),
                    "{edit:?}"
                );
            }
        }
    }

    #[test]
    fn check_controls_refuses_unknown_indices_and_the_collision_eye() {
        let doc = SceneDocument::new_template("Checks", 16);
        let current = StudioControls::default();
        let with = |hidden: &[u32], locked: &[u32]| StudioControls {
            hidden_layers: set(hidden),
            locked_layers: set(locked),
            ..current
        };
        assert!(check_controls(&doc, &current, &with(&[0, 1], &[0, 1, 2])).is_ok());
        for (next, code, path, got) in [
            (with(&[3], &[]), "unknown_view_layer", "hidden_layers", "3"),
            (
                with(&[], &[255]),
                "unknown_view_layer",
                "locked_layers",
                "255",
            ),
            (
                with(&[2], &[]),
                "collision_layer_eye",
                "hidden_layers",
                "index 2 (Collision)",
            ),
        ] {
            let e = check_controls(&doc, &current, &next).unwrap_err();
            assert_eq!(e.code, code);
            assert_eq!(e.path, format!("ops[].controls.{path}"));
            assert_eq!(e.got, got);
            assert!(!e.expected.is_empty() && !e.hint.is_empty());
        }
        // A later layer sharing an earlier one's name has no eye or lock of its own: every
        // door resolves the name to the first, so naming the later index is refused.
        let mut twins = doc.clone();
        twins.tile_layers.push(TileLayerDoc::new("Ground", 0.0));
        assert!(check_controls(&twins, &current, &with(&[0], &[0])).is_ok());
        for (next, path) in [
            (with(&[3], &[]), "hidden_layers"),
            (with(&[], &[1, 3]), "locked_layers"),
        ] {
            let e = check_controls(&twins, &current, &next).unwrap_err();
            assert_eq!(e.code, "duplicate_view_layer");
            assert_eq!(e.path, format!("ops[].controls.{path}"));
            assert_eq!(e.got, "index 3 (Ground)");
            assert_eq!(e.expected, "index 0, the first tile layer named Ground");
        }
        // Each layer's eye and lock is its name's first index.
        assert_eq!(
            (0..4).map(|at| view_index(&twins, at)).collect::<Vec<_>>(),
            [Some(0), Some(1), Some(2), Some(0)]
        );
        assert_eq!(view_index(&twins, 4), None);
        // Only a changed field is checked: a lock change never re-judges the eyes.
        let stale = with(&[9], &[]);
        let lock = StudioControls {
            locked_layers: set(&[1]),
            ..stale
        };
        assert!(check_controls(&doc, &stale, &lock).is_ok());
    }
}
