# ADR-0005: Reflection, Versioned Scene Documents (`*.scene.json`), and E1 Editor SDK

- **Status:** Accepted
- **Date:** 2026-11-30

## Context

Per `EDITOR_DESIGN.md` (`S1`–`S9`), `editor-scene-authoring`, and `editor-sdk-v1`, the engine needs a beginner-friendly public SDK powering a graphical Unreal/Godot-style scene editor without Unreal/Unity's complexity:
1. Self-building property **Inspector** with typed widgets, min/max ranges, step sizes, tooltips, categories, defaults, and validation.
2. Versioned, git-friendly **`*.scene.json`** and **`*.prefab.json`** files using **stable cross-process string identifiers** (`std::any::TypeId` is unstable across processes/compiles) loaded identically by the editor and the runtime game.
3. Reversible **`EditorCommand` + `UndoStack`** with drag coalescing (`merge_with`) and atomic validation (invalid edits never corrupt state or push broken undo entries).
4. Instant **Play-In-Editor (PIE)** via isolated `World` snapshot instantiation (`PreviewSession`), discarding runtime play mutations on **Stop**.

Open Decision #1 in `EDITOR_DESIGN.md` asked whether to adopt standalone `bevy_reflect` or our own lightweight schema/registry.

## Decision

We implement our own lightweight, zero-bloat **`ComponentRegistry` + `FieldSpec` + `serde_json` schema** in **`crates/engine_scene`** (with an optional `#[derive(Inspectable)]` proc-macro later in E2), rather than pulling `bevy_reflect`:

1. **Why not `bevy_reflect`:** `bevy_reflect` brings substantial procedural-macro compile cost, Bevy-specific trait hierarchies, and hundreds of kilobytes of monomorphized type metadata in `.wasm`, while still requiring custom UI-hint attributes (`min`, `max`, `step`, `tooltip`, `AssetKind`) for inspector widgets.
2. **Stable String Component Slugs:** Every registered component provides a permanent string slug (e.g. `"engine.transform"`, `"engine.visibility"`, `"engine.name"`, `"sample.npc_walker"`), an array of `FieldSpec` descriptors, default JSON generator, entity serializer, and validated JSON patcher.
3. **Prefab Inheritance by JSON Object Merge:** `PrefabDocument` defines base component maps; `EntityEntry` in `SceneDocument` stores `prefab: Option<String>` plus sparse per-component field `overrides`, resolved deterministically at instantiation time.
4. **Validated Reversible Edits:** `UndoStack::execute` validates `EditorCommand`s against `ComponentRegistry` field constraints (`Float`/`Int` min..=max, `Enum` variants, type checks) and edit policies (`EditPolicy::CreationOnly` on a field or component) *before* mutating `SceneDocument`; rejected edits return `Err(SceneSdkError)` with zero state mutation and zero undo-history pollution. Continuous drags coalesce via `EditorCommand::merge_with`.
5. **Runtime Isolation:** `engine_scene` has **zero `egui` or editor UI dependencies**, so runtime games load `*.scene.json` and `*.prefab.json` on both desktop and `wasm32-unknown-unknown` with negligible binary size impact.

## Consequences

- **Positive:** Sub-second compiles, tiny `.wasm` footprint, human-readable diffs in git, strict pre-mutation validation, and complete parity with `@claude`'s upcoming `engine_editor` UI.
- **Negative / Trade-off:** Registering a new E1 component writes a concise `FieldSpec` slice until the optional E2 derive macro is added.
