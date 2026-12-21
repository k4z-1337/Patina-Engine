# Constructed schema 2 prefab

The two [Preview 2 projects](../../preview2/README.md) contain no prefab file.
This constructed input matches the writer at [`f6a57271`](https://github.com/k4z-1337/Patina-Engine/blob/f6a57271fdbf84b42ba5e879fc82046962e70461/crates/engine_scene/src/document.rs).
It has a sparse transform and an extension whose nested `space` key belongs to the editor.

To reproduce the bytes with that revision, run this Rust snippet with `engine_scene`
and `serde_json`. Write to a scratch directory and keep the checked-in fixture unchanged.

```rust
use engine_scene::PrefabDocument;
use serde_json::json;

let mut prefab = PrefabDocument::new("prop.river_lamp", "River lamp", "Props")
    .with_component("engine.transform", json!({"xy":[12.0, -4.0], "z":3.0}));
prefab.extra.insert("x_editor".into(), json!({"id":4294967297_u64, "space":"workbench"}));
std::fs::write("prefab.json", prefab.to_json_pretty().unwrap()).unwrap();
```

The pretty JSON uses LF and no final newline. The 323 bytes have SHA-256
`d58929ca647d881164c387207bf3f4d8acf86d5f5cd3fa0336187cd506cd7ed6`.
The tests copy the input to `prefabs/river_lamp.prefab.json` in a temporary project.
