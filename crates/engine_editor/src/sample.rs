//! The `"Meadowbrook Sample"` starter scene (`32 px` logical grid, `20 × 12` tiles, across
//! which the game's `320 × 180` camera view follows the player) and Studio's other template scenes (`EDITOR_DESIGN.md` &
//! `docs/studio-design/`). The palette, `sample.*` components and starter prefabs they use live
//! in [`engine_scene::starter`], shared with MCP, export and the standalone player.

pub use engine_scene::starter::templates::{
    build_approach_road_template_scene, build_errand_notice_board_template_scene,
    build_meadowbrook_sample_scene, build_practice_trial_template_scene,
    build_reconnect_digest_template_scene, build_roster_gate_template_scene,
    build_supply_waystation_template_scene, build_trial_courtyard_template_scene,
};
pub use engine_scene::starter::{
    PlayerSpawn, STUDIO_TILE_PALETTE, SampleNpc, SampleProp, TilePaletteEntry, palette_entry,
    player_spawn_descriptor, register_starter_pack as register_studio_sample_pack,
    sample_npc_descriptor, sample_prop_descriptor,
};
