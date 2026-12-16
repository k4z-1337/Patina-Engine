# Game progress

Enable the engine's `save` feature. Use `engine::save::NativeSlots` on desktop and `IndexedDbSlots` on web. Keep preferences such as volume and key bindings in `engine_core::storage::LocalStorage`. An area records changes by authored area ID, scene ID and entity ID. The scene adapter captures reflected component values and removals. A game supplies its own persistent inventory, deterministic RNG state and other resources through `WorldSnapshot::state`.

Read the slot before writing. `StorageBackend::save` takes that exact `SlotCopies` observation and returns `SaveError::Conflict` if another writer has committed since the read. Read again and resolve the change before retrying. A successful write rotates the previous valid primary to the backup. Repeating an identical save preserves the backup. An oversized file produces a typed, per-generation diagnostic while the intact generation stays readable. Export the intact generation and import into a fresh slot. The writer rejects a compare-and-swap against bytes it could not fully read. Native filenames use a `slot-` prefix, including for slot IDs such as `con` or `lpt1`. A damaged primary can be recovered from the prior generation through `SlotCopies::load` and its `LoadOutcome::Recovered` result.

`StorageBackend::save` checks the primary first, then the backup. If an intact copy belongs to another game or uses a newer progress schema, or a copy uses an unsupported save format version, both copies stay unchanged. Check `generation` on `SaveError::WrongGame`, `SaveError::FutureSchema` or `SaveError::UnsupportedFormat` to see which copy blocked the write. For example, `patina-save import` can report `Some(Backup)` even when the primary is compatible. Loads and standalone archive checks leave this field at `None`.

A native writer takes the directory lock, syncs the backup and staging file, then replaces the primary atomically. Unix also syncs the parent directory. A browser writer checks both generations and commits their replacements in one IndexedDB read-write transaction. Its future resolves when the transaction completes. Use a native I/O worker for a game that saves during play. [IndexedDB transactions](https://developer.mozilla.org/en-US/docs/Web/API/IDBTransaction).

## Format and migrations

A `.sav` starts with the eight ASCII bytes `PATNSAVE`. A little-endian `u32` container version, `u64` JSON length and two `u16` thumbnail dimensions follow. Version 1 stores canonical UTF-8 JSON, optional packed RGBA8 thumbnail pixels, then a 32-byte SHA-256 checksum over the preceding bytes. JSON has a 16 MiB cap. Both dimensions are zero for an absent thumbnail and at most 512 for a stored image. The JSON body contains the game ID, version, progress schema, label, save time and world snapshot. Ticks use decimal strings. Replay uses the same canonical JSON and SHA-256 functions to compute state digests.

`Migrations::new(game_id, current_version)` accepts adjacent transformations via `register(from, step)`. Loading checks the checksum before applying these functions to a private world snapshot. A future schema, missing transformation or wrong game ID returns an error. The game chooses when to persist a successfully migrated snapshot. The independent format fixture in `crates/engine_save/tests/fixtures/town-v1.sav` covers a tick above JavaScript's exact integer range and the maximum `u64` entity ID.

## File transfer and agent tools

```sh
cargo build --locked -p engine_save --bin patina-save
patina-save list /path/to/slots
patina-save export /path/to/slots adventure bug-report.sav
patina-save inspect bug-report.sav
patina-save import /path/to/slots restored-game bug-report.sav
```

`export` requires a new output filename. Append `--backup` to export the previous generation. The file CLI validates the archive and preserves its game schema. A game's registered migrations run when the game loads the imported slot.

For agent editing, launch `patina-mcp --stdio --project PROJECT --scene map.scene.json --save-archive reports/game.sav --write`. `save_archive_read` returns the active area, thumbnail dimensions, metadata, state digest, document revision and recent actor-attributed actions. In `save_archive_edit`, preview or commit a batch of `save.import` and `save.label.set` operations against that revision. Import paths must be `.sav` files inside the opened project. The session validates the game ID, schema and checksum before publishing a batch. `save_archive_undo` and `save_archive_redo` use Studio's reversible command stack. `save_archive_persist` writes the operator-selected export and keeps the preceding version in a `.sav.bak` sibling. The archive and the scene have separate revisions.

A Steam-enabled desktop game may implement `engine_steam::cloud::RemoteFiles` using its initialized Steamworks client. Uploads use immutable content-addressed names. Downloads validate the digest and game migrations. Divergent local and remote saves keep separate slots and report their relative timestamps. The test suite exercises both callbacks with a local test double. A live Steam account integration remains a game-specific check.

## Verification

Native tests kill a writer while half a new primary is on disk and recover the previous complete file. Native and Wasmtime tests validate identical archive bytes and state digests. To repeat the browser transfer test, build `cargo build --locked -p engine_editor --test slot_transfer --target wasm32-unknown-unknown`, run the matching `wasm-bindgen --target web --out-name town --out-dir target/save-browser` on the resulting `slot_transfer-*.wasm`, then run `PATINA_PLAYWRIGHT_ROOT=/path/to/playwright-install node tools/save_verify/transfer.mjs target/save-browser`. The browser moves Meadowbrook's ranger, saves a screenshot and progress, reloads, verifies a stale-write conflict and exports the archive for an actual desktop import.
