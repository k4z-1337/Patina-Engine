//! Patina's starter pack: the built-in tile palette, the game-agnostic `sample.*` components
//! (characters, player spawn, scenery and triggers) and the starter prefabs that Studio's
//! templates, such as Meadowbrook, are built from.
//!
//! It is plain data with no editor dependency, so Studio, MCP, export and the standalone player
//! all resolve a starter scene the same way.
#![forbid(unsafe_code)]

pub mod maps;
pub mod platformer;
pub mod templates;

use crate::document::{SceneDocument, Space};
use crate::preview::{ProblemSeverity, SceneValidator, ValidationProblem};
use crate::{
    ComponentDescriptor, ComponentRegistry, FieldKind, FieldSpec, PrefabDocument, PrefabRegistry,
};
use engine_core::{Entity, GridProjection, World};
use glam::{IVec2, Vec2};
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};

/// Visual and authoring metadata for one terrain/tile in Patina Studio's built-in Tile Palette.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct TilePaletteEntry {
    /// Non-zero tile ID stored inside `TileLayerDoc` (`0` = empty).
    pub id: i32,
    /// Human-readable terrain/tile label.
    pub name: &'static str,
    /// Suggested target layer (`"Ground"`, `"Decor"`, or `"Collision"`).
    pub layer_hint: &'static str,
    /// Primary sRGB colour `[R, G, B, A]`.
    pub primary_rgba: [u8; 4],
    /// Secondary detail sRGB colour `[R, G, B, A]`.
    pub accent_rgba: [u8; 4],
    /// Number key (`1`–`8`) for quick selection.
    pub shortcut_digit: u8,
}

/// Built-in 8-tile starter palette used by the Tile Palette panel and `wgpu` viewport atlas.
pub static STUDIO_TILE_PALETTE: &[TilePaletteEntry] = &[
    TilePaletteEntry {
        id: 1,
        name: "Meadow Grass",
        layer_hint: "Ground",
        primary_rgba: [158, 214, 98, 255],
        accent_rgba: [132, 194, 78, 255],
        shortcut_digit: 1,
    },
    TilePaletteEntry {
        id: 2,
        name: "Tall Grass",
        layer_hint: "Decor",
        primary_rgba: [52, 126, 68, 255],
        accent_rgba: [82, 168, 98, 255],
        shortcut_digit: 2,
    },
    TilePaletteEntry {
        id: 3,
        name: "Dirt Path",
        layer_hint: "Ground",
        primary_rgba: [222, 190, 146, 255],
        accent_rgba: [188, 154, 112, 255],
        shortcut_digit: 3,
    },
    TilePaletteEntry {
        id: 4,
        name: "Sandy Shore",
        layer_hint: "Ground",
        primary_rgba: [232, 212, 152, 255],
        accent_rgba: [204, 182, 122, 255],
        shortcut_digit: 4,
    },
    TilePaletteEntry {
        id: 5,
        name: "Clear Water",
        layer_hint: "Ground",
        primary_rgba: [64, 146, 214, 255],
        accent_rgba: [118, 192, 242, 255],
        shortcut_digit: 5,
    },
    TilePaletteEntry {
        id: 6,
        name: "Wildflowers",
        layer_hint: "Decor",
        primary_rgba: [142, 204, 92, 255],
        accent_rgba: [246, 206, 84, 255],
        shortcut_digit: 6,
    },
    TilePaletteEntry {
        id: 7,
        name: "Timber Floor",
        layer_hint: "Ground",
        primary_rgba: [158, 112, 74, 255],
        accent_rgba: [122, 84, 52, 255],
        shortcut_digit: 7,
    },
    TilePaletteEntry {
        id: 8,
        name: "Collision Wall",
        layer_hint: "Collision",
        primary_rgba: [108, 127, 147, 255],
        accent_rgba: [148, 166, 186, 255],
        shortcut_digit: 8,
    },
];

/// Looks up a `TilePaletteEntry` by `tile_id`.
pub fn palette_entry(tile_id: i32) -> Option<&'static TilePaletteEntry> {
    STUDIO_TILE_PALETTE.iter().find(|e| e.id == tile_id)
}

// ---------------- Sample Runtime Components ----------------

/// Sample NPC component (`"sample.npc"`) for testing Inspector edits and Play-In-Editor AI patrol.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct SampleNpc {
    /// Name displayed above the NPC and in speech greetings.
    pub display_name: String,
    /// Movement speed in tiles per second (`0.0..=12.0`).
    pub walk_speed: f32,
    /// Patrol pattern (`"idle"`, `"loop"`, `"ping_pong"`).
    pub patrol_mode: String,
    /// Horizontal patrol distance in tiles (`1..=12`).
    pub patrol_span_tiles: i32,
    /// Greeting line shown when the player approaches in Play mode.
    pub greeting: String,
    /// Starter visual: `"villager"` or `"guide"`.
    pub look: String,
}

impl Default for SampleNpc {
    fn default() -> Self {
        Self {
            display_name: "Villager".to_owned(),
            walk_speed: 2.0,
            patrol_mode: "ping_pong".to_owned(),
            patrol_span_tiles: 3,
            greeting: "Welcome to Meadowbrook! Edit my name or walk speed in the Inspector."
                .to_owned(),
            look: "villager".to_owned(),
        }
    }
}

/// Sample player spawn & Play-In-Editor controller component (`"sample.player_spawn"`).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct PlayerSpawn {
    /// Spawn identifier (`"default"`, `"west_gate"`, etc.).
    pub spawn_tag: String,
    /// Player walk speed in tiles per second during Play-In-Editor (`0.5..=16.0`).
    pub move_speed: f32,
    /// Tunic/marker RGBA colour (`0.0..=1.0`).
    pub tint: [f32; 4],
}

impl Default for PlayerSpawn {
    fn default() -> Self {
        Self {
            spawn_tag: "default".to_owned(),
            move_speed: 4.5,
            tint: [1.0, 1.0, 1.0, 1.0],
        }
    }
}

/// Sample scenery / prop / trigger component (`"sample.prop"`).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct SampleProp {
    /// Visual archetype rendered in the viewport (`"oak_tree"`, `"cottage"`, `"signpost"`, `"boulder"`, `"waystone"`, `"portal_pad"`).
    pub sprite_kind: String,
    /// Whether this prop blocks player movement during Play-In-Editor.
    pub solid: bool,
    /// Optional sign/trigger caption.
    pub caption: String,
}

impl Default for SampleProp {
    fn default() -> Self {
        Self {
            sprite_kind: "oak_tree".to_owned(),
            solid: true,
            caption: String::new(),
        }
    }
}

// ---------------- FieldSpec Definitions ----------------

fn def_npc_name() -> Value {
    json!("Villager")
}
fn def_npc_speed() -> Value {
    json!(2.0)
}
fn def_npc_patrol() -> Value {
    json!("ping_pong")
}
fn def_npc_span() -> Value {
    json!(3)
}
fn def_npc_greeting() -> Value {
    json!("Welcome to Meadowbrook! Edit my name or walk speed in the Inspector.")
}
fn def_npc_look() -> Value {
    json!("villager")
}

static SAMPLE_NPC_FIELDS: &[FieldSpec] = &[
    FieldSpec {
        name: "display_name",
        label: "Name",
        tooltip: "Character name shown above the NPC and in dialogue.",
        category: "Character",
        default_value: def_npc_name,
        step: None,
        hidden: false,
        kind: FieldKind::String,
        ..FieldSpec::BASE
    },
    FieldSpec {
        name: "walk_speed",
        label: "Walk speed",
        tooltip: "How many tiles this character walks each second (0.0 to 12.0 tiles/s).",
        category: "Movement",
        default_value: def_npc_speed,
        step: Some(0.25),
        hidden: false,
        kind: FieldKind::Float {
            min: Some(0.0),
            max: Some(12.0),
        },
        ..FieldSpec::BASE
    },
    FieldSpec {
        name: "patrol_mode",
        label: "Patrol pattern",
        tooltip: "Movement behavior used during Play-In-Editor.",
        category: "Movement",
        default_value: def_npc_patrol,
        step: None,
        hidden: false,
        kind: FieldKind::Enum(&["idle", "loop", "ping_pong"]),
        ..FieldSpec::BASE
    },
    FieldSpec {
        name: "patrol_span_tiles",
        label: "Patrol span (tiles)",
        tooltip: "Distance in tiles the character patrols from its origin.",
        category: "Movement",
        default_value: def_npc_span,
        step: Some(1.0),
        hidden: false,
        kind: FieldKind::Int {
            min: Some(1),
            max: Some(12),
        },
        ..FieldSpec::BASE
    },
    FieldSpec {
        name: "greeting",
        label: "Greeting",
        tooltip: "Dialogue line displayed when the player approaches in Play mode.",
        category: "Dialogue",
        default_value: def_npc_greeting,
        step: None,
        hidden: false,
        kind: FieldKind::Text,
        ..FieldSpec::BASE
    },
    FieldSpec {
        name: "look",
        label: "Look",
        tooltip: "Starter character art: a villager or the village guide.",
        category: "Appearance",
        default_value: def_npc_look,
        step: None,
        hidden: false,
        kind: FieldKind::Enum(NPC_LOOKS),
        ..FieldSpec::BASE
    },
];

/// Starter character looks, in `sample.npc`'s `look` field.
pub const NPC_LOOKS: &[&str] = &["villager", "guide"];

fn def_spawn_tag() -> Value {
    json!("default")
}
fn def_player_speed() -> Value {
    json!(4.5)
}
fn def_player_tint() -> Value {
    json!([1.0, 1.0, 1.0, 1.0])
}

static PLAYER_SPAWN_FIELDS: &[FieldSpec] = &[
    FieldSpec {
        name: "spawn_tag",
        label: "Spawn tag",
        tooltip: "Identifier matched when entering this scene from a portal.",
        category: "Spawn",
        default_value: def_spawn_tag,
        step: None,
        hidden: false,
        kind: FieldKind::String,
        ..FieldSpec::BASE
    },
    FieldSpec {
        name: "move_speed",
        label: "Move speed",
        tooltip: "Player movement speed in tiles/s during Play-In-Editor preview.",
        category: "Movement",
        default_value: def_player_speed,
        step: Some(0.5),
        hidden: false,
        kind: FieldKind::Float {
            min: Some(0.5),
            max: Some(16.0),
        },
        ..FieldSpec::BASE
    },
    FieldSpec {
        name: "tint",
        label: "Sprite tint",
        tooltip: "RGBA tint multiplier applied to the player sprite.",
        category: "Appearance",
        default_value: def_player_tint,
        step: None,
        hidden: false,
        kind: FieldKind::Color,
        ..FieldSpec::BASE
    },
];

fn def_prop_kind() -> Value {
    json!("oak_tree")
}
fn def_prop_solid() -> Value {
    json!(true)
}
fn def_prop_caption() -> Value {
    json!("")
}

static SAMPLE_PROP_FIELDS: &[FieldSpec] = &[
    FieldSpec {
        name: "sprite_kind",
        label: "Prop visual",
        tooltip: "Built-in starter visual used in the viewport.",
        category: "Appearance",
        default_value: def_prop_kind,
        step: None,
        hidden: false,
        kind: FieldKind::Enum(&[
            "oak_tree",
            "cottage",
            "signpost",
            "boulder",
            "waystone",
            "portal_pad",
        ]),
        ..FieldSpec::BASE
    },
    FieldSpec {
        name: "solid",
        label: "Blocks the player",
        tooltip: "Whether characters collide with this prop in Play mode.",
        category: "Collision",
        default_value: def_prop_solid,
        step: None,
        hidden: false,
        kind: FieldKind::Bool,
        ..FieldSpec::BASE
    },
    FieldSpec {
        name: "caption",
        label: "Sign / trigger text",
        tooltip: "Optional text shown when inspecting or stepping onto this object.",
        category: "Interaction",
        default_value: def_prop_caption,
        step: None,
        hidden: false,
        kind: FieldKind::String,
        ..FieldSpec::BASE
    },
];

/// Descriptor for `"sample.npc"`.
pub fn sample_npc_descriptor() -> ComponentDescriptor {
    ComponentDescriptor {
        stable_id: "sample.npc",
        display_name: "Character",
        category: "Gameplay",
        fields: SAMPLE_NPC_FIELDS,
        default_json: || serde_json::to_value(SampleNpc::default()).unwrap_or_else(|_| json!({})),
        serialize_entity: |world: &World, entity: Entity| {
            let c = world.get::<&SampleNpc>(entity).ok()?;
            serde_json::to_value(&*c).ok()
        },
        apply_to_entity: |world: &mut World, entity: Entity, val: &Value| {
            let mut merged =
                serde_json::to_value(SampleNpc::default()).unwrap_or_else(|_| json!({}));
            merge_json(&mut merged, val);
            let parsed: SampleNpc = serde_json::from_value(merged).map_err(|e| e.to_string())?;
            let _ = world.insert_one(entity, parsed);
            Ok(())
        },
        spaces: crate::registry::Spaces::TwoD,
        ..ComponentDescriptor::BASE
    }
}

/// Descriptor for `"sample.player_spawn"`.
pub fn player_spawn_descriptor() -> ComponentDescriptor {
    ComponentDescriptor {
        stable_id: "sample.player_spawn",
        display_name: "Player Spawn",
        category: "Gameplay",
        fields: PLAYER_SPAWN_FIELDS,
        default_json: || serde_json::to_value(PlayerSpawn::default()).unwrap_or_else(|_| json!({})),
        serialize_entity: |world: &World, entity: Entity| {
            let c = world.get::<&PlayerSpawn>(entity).ok()?;
            serde_json::to_value(&*c).ok()
        },
        apply_to_entity: |world: &mut World, entity: Entity, val: &Value| {
            let mut merged =
                serde_json::to_value(PlayerSpawn::default()).unwrap_or_else(|_| json!({}));
            merge_json(&mut merged, val);
            let parsed: PlayerSpawn = serde_json::from_value(merged).map_err(|e| e.to_string())?;
            let _ = world.insert_one(entity, parsed);
            Ok(())
        },
        spaces: crate::registry::Spaces::TwoD,
        ..ComponentDescriptor::BASE
    }
}

/// Descriptor for `"sample.prop"`.
pub fn sample_prop_descriptor() -> ComponentDescriptor {
    ComponentDescriptor {
        stable_id: "sample.prop",
        display_name: "Scenery / Prop",
        category: "World",
        fields: SAMPLE_PROP_FIELDS,
        default_json: || serde_json::to_value(SampleProp::default()).unwrap_or_else(|_| json!({})),
        serialize_entity: |world: &World, entity: Entity| {
            let c = world.get::<&SampleProp>(entity).ok()?;
            serde_json::to_value(&*c).ok()
        },
        apply_to_entity: |world: &mut World, entity: Entity, val: &Value| {
            let mut merged =
                serde_json::to_value(SampleProp::default()).unwrap_or_else(|_| json!({}));
            merge_json(&mut merged, val);
            let parsed: SampleProp = serde_json::from_value(merged).map_err(|e| e.to_string())?;
            let _ = world.insert_one(entity, parsed);
            Ok(())
        },
        spaces: crate::registry::Spaces::TwoD,
        ..ComponentDescriptor::BASE
    }
}

fn merge_json(dst: &mut Value, patch: &Value) {
    if let (Some(d), Some(p)) = (dst.as_object_mut(), patch.as_object()) {
        for (k, v) in p {
            d.insert(k.clone(), v.clone());
        }
    }
}

/// Registers Patina Studio's starter game-agnostic components and prefabs.
/// Whether `prefab` is one of the starter pack's own, exactly as [`register_starter_pack`]
/// registers it: a project's prefab file with the same ID is not. Every authoring host resolves
/// the starter prefabs, so a map that uses one opens alike everywhere; Studio offers them for
/// placing only in projects that include the sample assets.
pub fn is_starter_prefab(prefab: &PrefabDocument) -> bool {
    static STARTER: std::sync::OnceLock<PrefabRegistry> = std::sync::OnceLock::new();
    STARTER
        .get_or_init(|| {
            let mut prefabs = PrefabRegistry::new();
            register_starter_pack(&mut ComponentRegistry::new(), &mut prefabs);
            prefabs
        })
        .get(&prefab.prefab_id)
        .is_some_and(|starter| starter == prefab)
}

pub fn register_starter_pack(registry: &mut ComponentRegistry, prefabs: &mut PrefabRegistry) {
    registry.register(sample_npc_descriptor());
    registry.register(player_spawn_descriptor());
    registry.register(platformer::descriptor());
    registry.register(sample_prop_descriptor());

    prefabs.register(
        PrefabDocument::new("player.spawn", "Player Spawn", "Gameplay")
            .with_component("engine.name", json!({ "value": "Player Spawn" }))
            .with_component(
                "engine.transform",
                json!({ "xy": [0.0, 0.0], "z": 0.0, "rotation_deg": 0.0, "scale_xy": [1.0, 1.0] }),
            )
            .with_component(
                "sample.player_spawn",
                serde_json::to_value(PlayerSpawn::default()).unwrap_or_else(|_| json!({})),
            ),
    );

    prefabs.register(
        PrefabDocument::new("npc.villager", "Town Villager", "Characters")
            .with_component("engine.name", json!({ "value": "Town Villager" }))
            .with_component(
                "engine.transform",
                json!({ "xy": [0.0, 0.0], "z": 0.0, "rotation_deg": 0.0, "scale_xy": [1.0, 1.0] }),
            )
            .with_component(
                "sample.npc",
                serde_json::to_value(SampleNpc::default()).unwrap_or_else(|_| json!({})),
            ),
    );

    prefabs.register(
        PrefabDocument::new("npc.ranger", "Guide", "Characters")
            .with_component("engine.name", json!({ "value": "Rowan" }))
            .with_component(
                "engine.transform",
                json!({ "xy": [0.0, 0.0], "z": 0.0, "rotation_deg": 0.0, "scale_xy": [1.0, 1.0] }),
            )
            .with_component(
                "sample.npc",
                json!({
                    "display_name": "Rowan",
                    "walk_speed": 2.0,
                    "patrol_mode": "idle",
                    "patrol_span_tiles": 2,
                    "greeting": "Welcome to Meadowbrook! The old bridge is east of here, past the tall grass.",
                    "look": "guide"
                }),
            ),
    );

    prefabs.register(
        PrefabDocument::new("prop.cottage", "Village Cottage", "Scenery")
            .with_component("engine.name", json!({ "value": "Village Cottage" }))
            .with_component(
                "engine.transform",
                json!({ "xy": [0.0, 0.0], "z": 1.0, "rotation_deg": 0.0, "scale_xy": [1.0, 1.0] }),
            )
            .with_component(
                "sample.prop",
                json!({
                    "sprite_kind": "cottage",
                    "solid": true,
                    "caption": ""
                }),
            ),
    );

    prefabs.register(
        PrefabDocument::new("prop.oak_tree", "Meadow Tree", "Scenery")
            .with_component("engine.name", json!({ "value": "Meadow Tree" }))
            .with_component(
                "engine.transform",
                json!({ "xy": [0.0, 0.0], "z": 1.0, "rotation_deg": 0.0, "scale_xy": [1.0, 1.0] }),
            )
            .with_component(
                "sample.prop",
                json!({
                    "sprite_kind": "oak_tree",
                    "solid": true,
                    "caption": ""
                }),
            ),
    );

    prefabs.register(
        PrefabDocument::new("prop.signpost", "Wooden Signpost", "Props")
            .with_component("engine.name", json!({ "value": "Signpost" }))
            .with_component(
                "engine.transform",
                json!({ "xy": [0.0, 0.0], "z": 0.5, "rotation_deg": 0.0, "scale_xy": [1.0, 1.0] }),
            )
            .with_component(
                "sample.prop",
                json!({
                    "sprite_kind": "signpost",
                    "solid": true,
                    "caption": "Meadowbrook Trail — East to Clearstream"
                }),
            ),
    );

    prefabs.register(
        PrefabDocument::new("prop.waystone", "Milestone Waystone", "Props")
            .with_component("engine.name", json!({ "value": "Milestone Ledger" }))
            .with_component(
                "engine.transform",
                json!({ "xy": [0.0, 0.0], "z": 0.5, "rotation_deg": 0.0, "scale_xy": [1.0, 1.0] }),
            )
            .with_component(
                "sample.prop",
                json!({
                    "sprite_kind": "waystone",
                    "solid": true,
                    "caption": "Ledger stamped: zone witnessed."
                }),
            ),
    );

    prefabs.register(
        PrefabDocument::new("trigger.portal", "Area Portal", "Triggers")
            .with_component("engine.name", json!({ "value": "East Gate" }))
            .with_component(
                "engine.transform",
                json!({ "xy": [0.0, 0.0], "z": 0.0, "rotation_deg": 0.0, "scale_xy": [1.0, 1.0] }),
            )
            .with_component(
                "sample.prop",
                json!({
                    "sprite_kind": "portal_pad",
                    "solid": false,
                    "caption": "Loads scenes/east_crossing.scene.json"
                }),
            ),
    );
}

// ---------------- Starter art atlas layout ----------------

/// Where an exported game finds the starter art atlas, relative to its assets.
pub const STARTER_ATLAS_ASSET: &str = "patina/starter_atlas.png";

/// Size of the composed starter art atlas (`starter_art`) in pixels.
pub const STARTER_ATLAS_SIZE: [u32; 2] = [512, 256];
/// Side of one starter terrain tile in the atlas.
pub const STARTER_TILE_PX: u32 = 32;

/// A pixel rectangle `[x, y, width, height]` in the starter atlas.
pub type AtlasRect = [u32; 4];

/// Dirt-path Wang tile variant `0..16` (`6` = solid dirt path, `12` = pure grass).
#[must_use]
pub const fn path_variant_rect(variant: u32) -> AtlasRect {
    [(variant % 16) * 32, 0, 32, 32]
}

/// Tall-grass Wang tile variant `0..16` (`6` = plain meadow grass, `12` = solid tall grass).
#[must_use]
pub const fn tall_variant_rect(variant: u32) -> AtlasRect {
    [(variant % 16) * 32, 32, 32, 32]
}

/// Tall-grass Wang variant with the meadow background keyed out, for layering over Ground.
#[must_use]
pub const fn tall_keyed_variant_rect(variant: u32) -> AtlasRect {
    [(variant % 16) * 32, 224, 32, 32]
}

/// Representative tile for palette `tile_id` (`1..=8`).
#[must_use]
pub const fn palette_tile_rect(tile_id: i32) -> AtlasRect {
    match tile_id {
        1 => tall_variant_rect(6),
        2 => tall_variant_rect(12),
        3 => path_variant_rect(6),
        4 => [0, 64, 32, 32],
        5 => [32, 64, 32, 32],
        6 => [64, 64, 32, 32],
        7 => [96, 64, 32, 32],
        _ => [128, 64, 32, 32],
    }
}

/// Palette ids past 7 wrap onto `1..=7`, as Studio draws them.
#[must_use]
pub const fn wrap_palette_id(tile_id: i32) -> i32 {
    if tile_id > 7 {
        (tile_id - 1).rem_euclid(7) + 1
    } else {
        tile_id
    }
}

/// Starter character and prop sprites in the atlas.
pub mod sprite_rects {
    use super::AtlasRect;
    /// Explorer / player spawn.
    pub const PLAYER_SOUTH: AtlasRect = [0, 96, 31, 66];
    /// Village guide.
    pub const NPC_GUIDE: AtlasRect = [64, 96, 27, 72];
    /// Meadow oak tree.
    pub const OAK_TREE: AtlasRect = [128, 96, 54, 76];
    /// Village cottage.
    pub const COTTAGE: AtlasRect = [208, 96, 97, 91];
    /// Wooden signpost.
    pub const SIGNPOST: AtlasRect = [160, 64, 32, 32];
    /// Pebbles / boulder.
    pub const BOULDER: AtlasRect = [192, 64, 32, 32];
    /// Mossy standing stone.
    pub const WAYSTONE: AtlasRect = [224, 64, 32, 32];
    /// Trail post marking a portal.
    pub const PORTAL_PAD: AtlasRect = [256, 64, 32, 32];
}

/// Atlas sprite for a [`SampleProp::sprite_kind`].
#[must_use]
pub fn prop_sprite_rect(sprite_kind: &str) -> Option<AtlasRect> {
    Some(match sprite_kind {
        "oak_tree" => sprite_rects::OAK_TREE,
        "cottage" => sprite_rects::COTTAGE,
        "signpost" => sprite_rects::SIGNPOST,
        "boulder" => sprite_rects::BOULDER,
        "waystone" => sprite_rects::WAYSTONE,
        "portal_pad" => sprite_rects::PORTAL_PAD,
        _ => return None,
    })
}

/// 4-corner Wang lookup for the dirt path (`bit3 = TL, bit2 = TR, bit1 = BL, bit0 = BR`).
pub const PATH_WANG_BY_CORNERS: [u32; 16] = [12, 13, 0, 3, 8, 1, 14, 5, 15, 4, 11, 2, 9, 10, 7, 6];
/// 4-corner Wang lookup for tall grass (`bit3 = TL, bit2 = TR, bit1 = BL, bit0 = BR`).
pub const TALL_WANG_BY_CORNERS: [u32; 16] = [6, 7, 10, 9, 2, 11, 4, 15, 5, 14, 1, 8, 3, 0, 13, 12];

/// How a starter scene's Collision layer blocks movement, as Studio's Play mode decides it:
/// on an IntGrid layer, values labelled grass or floor (or `2` without a legend) are walkable and
/// every other value is solid; on a painted tile layer every painted cell is solid.
#[must_use]
pub fn collision_kind(
    layer: &crate::TileLayerDoc,
    value: i32,
) -> Option<engine_ecs::physics2d::CollisionKind> {
    if value == 0 {
        return None;
    }
    if layer.kind == crate::SceneLayerKind::IntGrid {
        let walkable = layer.int_grid_legend.get(&value).is_some_and(|label| {
            let label = label.to_ascii_lowercase();
            label.contains("grass") || label.contains("floor")
        }) || (layer.int_grid_legend.is_empty() && value == 2);
        if walkable {
            return None;
        }
    }
    Some(engine_ecs::physics2d::CollisionKind::Solid)
}

/// Atlas rectangle and tint of a starter character with `look` (`sample.npc`'s field).
pub fn npc_sprite(look: &str) -> (AtlasRect, [f32; 4]) {
    if look == "guide" {
        (sprite_rects::NPC_GUIDE, [1.0; 4])
    } else {
        (sprite_rects::PLAYER_SOUTH, [0.90, 0.96, 1.0, 1.0])
    }
}

/// A starter actor's sprite stands on the bottom centre of its tile: an entity at `pos` (the
/// tile's top-left corner) has its feet at `pos + foot_offset(tile_size)`.
pub fn foot_offset(tile_size: f32) -> glam::Vec2 {
    glam::Vec2::new(tile_size * 0.5, tile_size)
}

/// Logical contact point of a starter billboard. On a diamond a character stands
/// at the cell's centre, aligned with its collider, before the ground is projected.
#[must_use]
pub fn game_foot_offset(projection: GridProjection, tile_size: f32) -> Vec2 {
    match projection {
        GridProjection::Orthogonal => foot_offset(tile_size),
        GridProjection::Isometric2to1 => Vec2::splat(tile_size * 0.5),
    }
}

/// Play mode blocks the player within this many tiles of a solid prop's tile centre.
pub const PROP_BLOCK_RADIUS_TILES: f32 = 0.62;

/// Painted extent of a scene in world pixels, `(min, max)`, over every tile layer.
pub fn painted_bounds_px(doc: &crate::SceneDocument) -> Option<(glam::Vec2, glam::Vec2)> {
    let (min, max) = doc
        .tile_layers
        .iter()
        .filter_map(crate::TileLayerDoc::painted_tile_bounds)
        .reduce(|(a0, a1), (b0, b1)| (a0.min(b0), a1.max(b1)))?;
    let ts = glam::UVec2::splat(doc.tile_size.max(1)).as_vec2();
    // The far edge of a tile at `i32::MAX` is one past the `i32` range, so widen first.
    let end = (max.as_i64vec2() + glam::I64Vec2::ONE).as_vec2();
    Some((min.as_vec2() * ts, end * ts))
}

/// One grid for authoring, picking, camera bounds and player extraction.
/// Old top-down displays always used the map grid. Diamond maps use the
/// imported cell size for data and custom art. The shared Wang atlas uses
/// the scene's scale. Validate mismatched starter grids before Play.
#[must_use]
pub fn layer_cell_size(
    projection: GridProjection,
    layer: &crate::TileLayerDoc,
    tile_size: u32,
) -> u32 {
    if projection == GridProjection::Isometric2to1
        && (layer.kind == crate::SceneLayerKind::IntGrid
            || layer.name == "Collision"
            || layer.tileset_rel_path.is_some())
    {
        layer.int_grid_size.unwrap_or(tile_size)
    } else {
        tile_size
    }
}

/// Logical map bounds for the player camera. Preserve the existing framing
/// of old games. Imported layers in a diamond map can have independent origins
/// and cell sizes, so convert each layer to pixels before taking their union.
#[must_use]
pub fn game_bounds_px(doc: &SceneDocument, projection: GridProjection) -> Option<(Vec2, Vec2)> {
    if projection == GridProjection::Orthogonal {
        return painted_bounds_px(doc);
    }
    doc.tile_layers
        .iter()
        .filter_map(|layer| {
            let (min, max) = layer.painted_tile_bounds()?;
            let offset = IVec2::from(layer.px_offset).as_dvec2();
            let size = f64::from(layer_cell_size(projection, layer, doc.tile_size).max(1));
            // Convert to pixels in f64 so the exclusive upper edge also covers i32::MAX.
            let lo = offset + min.as_dvec2() * size;
            let hi = offset + (max.as_dvec2() + glam::DVec2::ONE) * size;
            Some((lo.as_vec2(), hi.as_vec2()))
        })
        .reduce(|(a, b), (c, d)| (a.min(c), b.max(d)))
}

/// Project the logical target and clamp it to the displayed map extent.
/// Camera shake is added in screen space after following.
#[must_use]
pub fn game_camera_center(
    projection: GridProjection,
    logical_target: Vec2,
    bounds: Option<(Vec2, Vec2)>,
    half_view: Vec2,
) -> Vec2 {
    let target = projection.to_view(logical_target);
    bounds.map_or(target, |(min, max)| {
        clamp_camera(target, projection.project_bounds(min, max), half_view)
    })
}

/// Centre a camera of half-size `half_view` on `target`, kept inside `bounds` (world pixels).
/// A map narrower or shorter than the view is centred on that axis instead.
pub fn clamp_camera(
    target: glam::Vec2,
    (min, max): (glam::Vec2, glam::Vec2),
    half_view: glam::Vec2,
) -> glam::Vec2 {
    let axis = |t: f32, lo: f32, hi: f32, half: f32| {
        if hi - lo <= half * 2.0 {
            (lo + hi) * 0.5
        } else {
            t.clamp(lo + half, hi - half)
        }
    };
    glam::Vec2::new(
        axis(target.x, min.x, max.x, half_view.x),
        axis(target.y, min.y, max.y, half_view.y),
    )
}

/// Studio's built-in scene checks (`S9`): painted terrain and a Player Spawn for scenes that use
/// the starter pack, entities far outside the painted map, and patrolling characters that cannot
/// move. Studio's Problems list and MCP's `scene_validate` both run it.
#[derive(Debug, Default)]
pub struct StarterSceneValidator;

impl SceneValidator for StarterSceneValidator {
    fn validate(
        &self,
        doc: &SceneDocument,
        registry: &ComponentRegistry,
        prefabs: &PrefabRegistry,
        out: &mut Vec<ValidationProblem>,
    ) {
        // Painted terrain, the painted map's bounds and patrols are a 2D map's.
        if doc.space().is_ok_and(|space| space == Space::ThreeD) {
            #[cfg(feature = "mesh3d")]
            crate::play3d::camera_and_light_problems_3d(doc, registry, prefabs, out);
            #[cfg(not(feature = "mesh3d"))]
            let _ = (registry, prefabs, out);
            return;
        }
        let total_tiles: usize = doc
            .tile_layers
            .iter()
            .filter(|l| l.name != "Collision")
            .map(|l| l.painted_tile_count())
            .sum();
        // Painted terrain and a Player Spawn are conventions of the starter pack, for maps that
        // use it. Every authoring host registers the pack (ADR-0014 Phase 2), so whether it is
        // registered says nothing about the map.
        let uses_sample_pack = doc.entities.values().any(|rec| {
            rec.prefab
                .as_deref()
                .and_then(|id| prefabs.get(id))
                .is_some_and(is_starter_prefab)
                || rec.components.keys().any(|c| c.starts_with("sample."))
        });
        if uses_sample_pack && total_tiles == 0 {
            out.push(ValidationProblem {
                code: None,
                diagnostic: None,
                asset_kind: None,
                parameter: None,
                material: None,
                size: None,
                finding: None,
                severity: ProblemSeverity::Warning,
                message: "No terrain tiles painted yet — select Brush (B) and paint on Ground."
                    .to_owned(),
                entity: None,
                asset_ref: None,
            });
        }

        let mut has_player_spawn = false;
        let mut spawns = platformer::PlayerSpawns::default();
        let diamond = doc.game_projection().ok() == Some(GridProjection::Isometric2to1);
        let (bmin, bmax) = doc
            .tile_layers
            .iter()
            .filter_map(|l| l.painted_tile_bounds())
            .reduce(|(a0, a1), (b0, b1)| (a0.min(b0), a1.max(b1)))
            .unwrap_or((IVec2::new(-32, -32), IVec2::new(32, 32)));
        // Unsigned so a tile at i32::MIN cannot overflow `abs`; only a bound, so f32 is enough.
        let max_extent_tiles = bmin
            .x
            .unsigned_abs()
            .max(bmin.y.unsigned_abs())
            .max(bmax.x.unsigned_abs().saturating_add(2))
            .max(bmax.y.unsigned_abs().saturating_add(2))
            .max(32) as f32;
        let max_bound = (doc.tile_size.max(1) as f32) * max_extent_tiles;

        for (&id, rec) in &doc.entities {
            let Ok(resolved) = rec.resolve_components(registry, prefabs) else {
                continue;
            };
            if let Some(reason) = spawns.check(&resolved, diamond) {
                out.push(ValidationProblem {
                    severity: ProblemSeverity::Error,
                    code: Some("platformer.player"),
                    entity: Some(id),
                    message: format!(
                        "scene/entities/{}/components/sample.platformer — {reason}",
                        id.0
                    ),
                    asset_ref: None,
                    diagnostic: None,
                    asset_kind: None,
                    parameter: None,
                    material: None,
                    size: None,
                    finding: None,
                });
            }
            if resolved.contains_key("sample.player_spawn")
                || rec.prefab.as_deref().is_some_and(|p| {
                    p.eq_ignore_ascii_case("player.spawn")
                        || p.to_ascii_lowercase().contains("player_spawn")
                })
                || resolved
                    .get("engine.ldtk_entity")
                    .and_then(|v| v.get("identifier"))
                    .and_then(Value::as_str)
                    .is_some_and(|ident| ident == "PlayerSpawn" || ident == "Hero")
                || resolved
                    .get("engine.name")
                    .and_then(|v| v.get("value"))
                    .and_then(Value::as_str)
                    .is_some_and(|nm| nm == "PlayerSpawn" || nm == "Player Spawn")
            {
                has_player_spawn = true;
            }

            let entity_label = resolved
                .get("engine.name")
                .and_then(|v| v.get("value"))
                .and_then(Value::as_str)
                .unwrap_or("Entity");

            if let Some(xy) = resolved
                .get("engine.transform")
                .and_then(|v| v.get("xy"))
                .and_then(Value::as_array)
            {
                let x = xy.first().and_then(Value::as_f64).unwrap_or(0.0) as f32;
                let y = xy.get(1).and_then(Value::as_f64).unwrap_or(0.0) as f32;
                if x.abs() > max_bound || y.abs() > max_bound {
                    out.push(ValidationProblem {
code: None,
diagnostic: None,
asset_kind: None,
parameter: None,
material: None,
size: None,
finding: None,
                        severity: ProblemSeverity::Warning,
                        message: format!(
                            "{entity_label} (#{}) is at ({x:.0}, {y:.0}), outside map bounds (±{max_bound:.0} px).",
                            id.0
                        ),
                        entity: Some(id),
                        asset_ref: None,
                    });
                }
            }

            if let Some(npc) = resolved.get("sample.npc") {
                let speed = npc.get("walk_speed").and_then(Value::as_f64).unwrap_or(2.0);
                let mode = npc
                    .get("patrol_mode")
                    .and_then(Value::as_str)
                    .unwrap_or("idle");
                let npc_name = npc
                    .get("display_name")
                    .and_then(Value::as_str)
                    .unwrap_or(entity_label);
                if mode != "idle" && speed <= 0.0001 {
                    out.push(ValidationProblem {
code: None,
diagnostic: None,
asset_kind: None,
parameter: None,
material: None,
size: None,
finding: None,
                        severity: ProblemSeverity::Warning,
                        message: format!(
                            "NPC '{npc_name}' (#{}) has Patrol Pattern '{mode}' but Walk Speed is 0.0.",
                            id.0
                        ),
                        entity: Some(id),
                        asset_ref: None,
                    });
                }
            }
        }

        if uses_sample_pack && !has_player_spawn {
            out.push(ValidationProblem {
code: None,
diagnostic: None,
asset_kind: None,
parameter: None,
material: None,
size: None,
finding: None,
                severity: ProblemSeverity::Warning,
                message: "No 'Player Spawn' placed in scene — Play mode will spawn a temporary actor at (0, 0).".to_owned(),
                entity: None,
                asset_ref: Some("player.spawn".to_owned()),
            });
        }
    }
}
