# Author a sprite state machine

Place a PNG or native Aseprite sprite in a scene. Select it in Studio, choose **Add sprite animator**, and open **Sprite animator** in the Inspector. Give each state a stable ID, a clip and a playback mode. PNG recipes use the clip ID. Native Aseprite uses the tag name. A PNG clip can change its display name while keeping its state bindings.

Add Boolean, integer or trigger parameters, then define transitions between states. An asterisk in the source dropdown matches any other state. Conditions within a transition all have to match. Use **Apply animator** to commit the validated draft as one undoable property change. **Preview fixed ticks** accepts timed inputs and displays the resulting frame from the actual imported sprite.

Studio keeps an unapplied animator draft with its map and entity. Switching tabs or selecting another entity preserves the draft. Closing a map with pending edits prompts to save or discard just that map. Save applies each definition through the owning map's undo history. Stop Play before saving animator drafts. If opening another scene fails, the current map and its drafts stay available. Recovering an autosave replaces only the active map. If the applied definition changed underneath a draft, review both before using **Apply animator** to overwrite that change or discarding the draft. Automatic save refuses the conflict.

`StudioState::unsaved_drafts` and a Studio-hosted MCP `unsaved_drafts` list unapplied animator edits across open project maps. Each entry includes `kind` set to `animator`, the project-relative map `path`, the decimal-string `entity` and the complete `definition`. Match both path and entity because maps can reuse IDs. A standalone MCP session has no Studio drafts. MCP edits the shared scene using ordinary component commands and can pass an unapplied definition to `animator_sample` without changing the map.

## Tick order

A machine starts its entry clip on its first fixed tick. At each later tick it chooses the first matching transition, ordered by descending priority. Equal priorities keep the list order shown in Studio. A winning transition consumes the triggers it tested. Other triggers stay latched until used or cleared. Multiple calls to fire the same pending trigger coalesce. Boolean and integer parameters keep their last values.

Minimum ticks count fixed updates already spent in the current state. **Clip finished** reads the previous tick's completed playback, so the final frame and its event are observable. The next state restarts its clip even when both states share one clip. Built-in sprite frame, loop and finished events come from the normal fixed-step `AnimationPlayer`. Reimporting a sheet validates its new clip IDs before resuming that state. A missing clip reports `AnimatorIssue`.

## Code and MCP

Enable `engine/animator`, enable the matching import feature, and install `SpriteAnimationPlugin`. The scene registry instantiates the `engine.animator.definition` on the same entity as `engine.sprite_source`. For direct code, construct `Controller::new(definition)` and attach the controller to an entity with an `AnimationPlayer`. After initialization in `FixedPreUpdate`, game code can write a parameter or trigger before the next selection.

```rust
let mut animator = world.get::<&mut engine::sprite::animator::Instance>(actor)?;
animator.set("moving", engine::sprite::animator::Value::Bool(true))?;
animator.trigger("wave")?;
```

Use `schema_describe` to discover the component and `transaction_apply` with `component.set` to edit its definition. Revision, dry-run, undo, redo and save follow the ordinary scene commands. The independent `animator_sample` read accepts an optional draft definition and input schedule, then returns state, transition, pending triggers, clip, frame and frame-event ticks. Request an image to receive the same pixels Studio presents. Larger frames support a pixel-space region of up to 65,536 pixels per response.

```json
{"entity":"1","ticks":17,"hz":60,"inputs":[{"tick":2,"parameter":"wave","value":"fire"}],"image":true}
```

In the Signal Yard fixture this request enters the signal state on tick 2, emits `flag_up` on tick 15 and returns the flag frame. The GPU-free 6,000-tick machine regression has the same golden SHA-256 on native and WASI. The integration tests exercise the real sprite player, including a clip rename, transitions returning to a running state, asynchronous source binding and the filtered event stream. The browser checks load the packaged recipe and source PNG, move the actor, fire its trigger and read the resulting pixels.

```sh
cargo run -p engine --features animator,sprite-import --example courier_states
cargo test --locked -p engine_core --features animator --test animator
cargo test --locked -p engine_sprite --features animator,sprite-import --test animator_binding
cargo test --locked -p engine_mcp --test stdio animator::
cargo xtask web-build --release --example courier_states
```
