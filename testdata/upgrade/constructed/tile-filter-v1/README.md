# Version 1 tile surface filters

These constructed files follow the version 1 writers in
`crates/engine_scene/src/document.rs` at
`5c6c700381b5eeb0ce49c75d19c1fa9e0ef7e91a`. They use pretty JSON with no
trailing newline. Preview 1 predates tile surface filters.

The map has one standalone Aseprite tilemap and two instances of the loom
prefab. One instance overrides only the tile ID, the other inherits the
entire filter. The `x_loom` keys check that the upgrade preserves extension
data. The references match the paths used by the MCP tile filter tests.
No art files are needed for the format checks.
