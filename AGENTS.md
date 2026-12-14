# Working on Patina

## HARD RULES — MCP PARITY: NO GUI-ONLY FEATURES (Matthew, 2026-12-10)

Patina is an agent-native engine. The GUI (Patina Studio), the MCP server,
the CLI, scripts, and tests are all clients of ONE shared, undoable command
bus. There is no second, private way to edit a project.

1. **No GUI-only features.** If a human can do it in Patina Studio, an agent
   can do it over MCP — same capability, same result, same undo. A feature
   that exists only as egui panel code, a mouse gesture, a keyboard shortcut,
   or a dialog is NOT done and must not be merged as done.
2. **Every editor/engine capability goes through the shared command bus.**
   Every mutation of a project document (project, scene, prefab, script,
   asset metadata, settings, or any registered data type) is a serializable,
   validated, undoable command with a stable ID, applied by the command bus.
   Studio panels, MCP tools, CLI verbs, and tests call commands; none of them
   mutate documents, files, or engine state directly. No exceptions for
   "quick" fixes, import wizards, gizmos, drag-and-drop, or Play/Stop.
   Gizmos are commands with a mouse attached.
3. **MCP exposure ships in the same change.** A change that adds or alters an
   editor/engine capability must, in that same change: (a) register its types
   in the reflection registry so schemas, inspector UI, validation, and docs
   are generated, not hand-written; (b) expose its commands through MCP
   (generic reflected tools where they suffice, a domain tool where an agent
   needs a verb); (c) include tests proving the MCP path — discover, read,
   write, validate, dry-run, undo — not only the GUI or Rust path; and
   (d) update the docs/`docs_search` index. "MCP later" is not an accepted
   follow-up. If MCP exposure is genuinely blocked, say so in the change,
   name the blocker, and do not claim the feature is complete.
4. **Read parity too.** Anything Studio can see, an agent can see: documents,
   entities, components, assets, selection, viewport state, logs, profiler
   data, validation results, and screenshots (2D and 3D, including offscreen
   and headless). Do not add state that only the GUI process knows about.
5. **Undo and safety are not optional.** Every mutating command has an inverse,
   supports dry-run and atomic transactions, declares a permission tier
   (read / write / destructive / execute), validates before applying, and is
   written to the audit log with its actor. An agent action the human cannot
   undo in Studio is a bug. A GUI action an agent cannot undo is also a bug.
6. **2D first, 3D-ready.** IDs, transforms, commands, cameras, capture, and
   schemas are dimension-agnostic unless the capability is inherently 2D or
   3D. Do not hard-code 2D assumptions into shared code that 3D will need.
7. **Determinism holds through MCP.** Simulation-affecting commands are
   fixed-tick and deterministic; stepping, input injection, and replay must
   produce identical state digests native and on Wasm. Rendering results are
   never fed back into simulation. MCP, tokio, and other tooling dependencies
   never link into a shipped game or the Wasm build.
8. **No hand-wired tool per field.** New components, resources, settings, and
   asset types appear in MCP by registration. If you find yourself writing an
   MCP tool that only gets or sets reflected data, stop — the registry or the
   generic tools are missing something; fix that instead.
9. **Errors are for agents.** Every failure is structured and actionable:
   stable error code, document/entity/field path, expected vs. got, and a fix
   hint. No bare strings, no panics across the MCP boundary, no silent
   clamping or dropping of unknown data.
10. **Prove it.** CI must keep passing: the reflection acceptance test (a new
    registered component is discoverable, editable, queryable, and undoable
    over MCP with zero MCP code changes), command/MCP parity checks, schema
    size budgets, and headless MCP end-to-end demos. A red parity check blocks
    merge the same way a failing test does.

These rules bind every agent and human working on Patina — Codex, Claude,
Antigravity, Peter/Muse, and anyone else. They are Matthew's rules, not a
style preference. Do not weaken, bypass, or "temporarily" suspend them
without Matthew's explicit say-so, recorded in the change that does it.

## HARD RULE — POINTER-WIDTH CLEAN, NO 32-BIT ASSUMPTIONS (Matthew, 2026-12-10)

Patina ships 32-bit WebAssembly (`wasm32`) and 64-bit native desktop
(`x86_64` / `aarch64`) today, and may add 64-bit WebAssembly (Memory64)
later. Every agent working in this repo must keep the engine pointer-width
clean at all times. These are hard rules, not style preferences. They apply
to all engine, tool, editor, example, test, shader-host, and build code, and
to every file format and protocol. Do not weaken, bypass, or "temporarily"
violate them. An exception requires Matthew's explicit approval, recorded in
the code or ADR that takes the exception.

1. **Never assume a pointer width.** Do not assume `usize`/`isize` is 32 or 64
   bits, that a pointer fits in `u32`, `f32`, or `f64`, that addresses are
   small, or that `size_of`, alignment, `Vec` capacity, hash-table capacity,
   allocation order, or addresses are the same across targets. No pointer-to-
   integer tricks, no packing flags into spare pointer/`usize` bits, no shifts
   or masks that only work at one width, no sorting, tie-breaking, IDs, seeds,
   or gameplay decisions derived from addresses or allocation order.

2. **`usize`/`isize` are in-memory types only.** Use them for local indices,
   lengths, and capacities of in-memory collections, and for API signatures
   that require them. The moment a value is stored, sent, hashed, or decided
   upon, it gets an explicit fixed width.

3. **No `usize`, `isize`, pointers, or pointer-sized fields in serialized or
   deterministic state — ever.** This includes saves, scenes, prefabs, scripts
   and their compiled form, replays and journals, state digests, content
   hashes, RNG seeds and state, procedural-generation inputs, network
   messages and protocol fields, cooked/binary assets, pack and bundle files,
   manifests, debug/crash bundles, and editor project files. Every field is
   `u8`/`u16`/`u32`/`u64`/`i8`/`i16`/`i32`/`i64`/`f32`/`f64` (or a fixed-width
   wrapper) by deliberate decision. Length prefixes and collection counts in
   a format are part of the schema and are fixed-width too; never let a
   serializer write a `usize` length by default. Never write
   `to_le_bytes()`/`to_be_bytes()` on a `usize`/`isize`, and never transmute or
   byte-cast a struct containing `usize`, pointers, or padding-dependent
   layout into a file or network format.

4. **Offsets and sizes that can grow are `u64`.** File offsets, pack/bundle/
   archive entry offsets, cooked-asset offsets, byte offsets and lengths into
   arenas, pools, ring buffers, and streaming stores, total asset sizes, and
   absolute time/tick counters are `u64` (or `i64` where signedness is real).
   IDs and bounded counts (entity/asset/material IDs, texture dimensions, mip
   levels, joint counts) may stay `u32`; GPU indices, draw/instance counts,
   and dispatch dimensions stay `u32` because the GPU API is. Do not widen hot
   data to `u64` everywhere, and do not narrow growing byte values to `u32`
   anywhere.

5. **Checked casts at every boundary; no silent truncation.** Never use `as`
   to narrow or change the sign of a length, offset, count, size, index, time,
   or ID crossing into a file, protocol, digest, GPU API, JavaScript/FFI
   boundary, or fixed-width field. Use `u32::try_from(x)` / `i32::try_from(x)`
   / `usize::try_from(x)` (etc.) and return a real error, or a named helper
   that documents and enforces the invariant. `as` is allowed only where it is
   provably lossless or a comment proves the bound. Offset and length
   arithmetic on untrusted or growing data uses checked arithmetic
   (`checked_add`, `checked_mul`, ...) — overflow is an error, never a wrap.
   Keep the Clippy cast lints on (`cast_possible_truncation`,
   `cast_possible_wrap`, `cast_sign_loss`, `cast_precision_loss`,
   `cast_lossless`); do not add blanket `#[allow]`s for them. A narrow allow
   needs a comment proving the bound.

6. **Determinism must not depend on width.** Hash and digest inputs are always
   fixed-width: cast lengths and counts to `u64` (or their schema width) before
   hashing; never hash a `usize` directly. Seeds come from data, never from
   lengths of allocations, capacities, or addresses. Simulation sorts by
   stable ID before anything order-sensitive; hash-map iteration order, job
   completion order, and capacity-dependent behaviour must never change
   gameplay, replays, or digests. Simulation budgets are counts and ticks, not
   bytes of in-memory structs. Rendering results never feed simulation.

7. **Say what a `cfg` means.** Use `target_family = "wasm"` when you mean the
   web/browser, and `target_pointer_width = "32"` / `"64"` when you mean
   width. Do not write new `target_arch = "wasm32"` gates unless the code
   truly only works on wasm32, with a comment saying why. A gate that means
   "not web" must not be written so that wasm64 would fall through it.

8. **Keep the web/FFI boundary narrow and typed.** Browser-specific code stays
   behind the platform seam. No raw pointers, `usize`, or untyped lengths in
   hand-written JavaScript glue or `extern` signatures; pass slices, strings,
   and fixed-width numbers, and keep large-offset arithmetic in Rust, never in
   JavaScript numbers. The same applies to any other FFI: fixed widths in
   signatures and structs, checked conversions on both sides.

9. **GPU limits are queried and checked, not assumed.** Buffer sizes are
   `u64` until a checked conversion to what the API and device limits accept.
   Never cast a `usize` length to `i32`/`u32` with `as` for an upload, draw, or
   dispatch. Wasm64 raises no GPU limit; do not write code that assumes a
   bigger heap means bigger buffers or textures.

10. **Caps are policy, not arithmetic.** Hardened loaders and parsers check
    untrusted sizes and offsets against an explicit limit in `u64` before
    narrowing to anything. A cap is a named constant we can raise by decision;
    it is never an accidental `u32` overflow.

11. **Prove it in tests.** Any new or changed save, replay, digest, network,
    cooked-pack, manifest, or content-hash format needs golden/round-trip
    tests whose bytes are identical on 64-bit native and `wasm32`. Offset,
    length, and streaming arithmetic needs synthetic large-value tests (near
    2^32 and beyond) that do not require allocating that much memory. If you
    cannot test it at both widths, say so in the PR instead of claiming it.

12. **Do not add Wasm64 on your own.** No wasm64 target, nightly toolchain,
    `-Z build-std`, dependency fork or patch, dual web artifacts, or
    pointer-width abstraction layer without Matthew's explicit approval.
    Wasm64 is revisited only on a measured memory need or a platform change
    (Safari stable shipping Memory64, Rust promoting the target, released
    wasm-bindgen/wgpu/winit support). Until then the memory strategy is
    streaming, compression, eviction, and droppable CPU copies, and peak wasm
    linear memory stays reported in diagnostics.

If a rule above conflicts with a dependency's API or an existing format, stop
and surface it; do not quietly break the rule to make the code compile.
Existing violations found while working nearby are fixed in the same change
when small, or filed explicitly when not — never copied into new code.

## Hard rule for browser graphics

WebGPU is Patina’s primary browser renderer. Maintain WebGL2 as the fallback for devices without a usable WebGPU adapter. Select device limits and 2D quality from the active backend and adapter. A WebGL2 limit applies to the fallback. Keep simulation state, tick order, authored coordinates and saved data identical across both paths.

Exercise both backends in a real browser and assert which backend wgpu selected. Run image checks for each relevant 2D rendering change. A native Vulkan or GL test supplements those browser checks. Publish any unavailable browser or physical-device gate in the handoff. Compute is available to measured WebGPU optimizations with a working WebGL2 presentation path.

## Hard rules for networking

Keep transport, simulation mode and hosting independently selectable. Use native QUIC and browser WebTransport as the primary real-network paths with an explicitly degraded WebSocket fallback. Preserve an offline mode. Built-in presets and game-provided implementations must use the same versioned public transport, mode, codec and authentication interfaces. Offer a one-line preset in code and equivalent Studio and MCP commands.

Treat speed as a release requirement. Publish measured per-mode budgets on named hardware for transport overhead, p95/p99 tick time, bandwidth, memory and allocation. Test adverse networks, bounded decoding, reconnects and custom backends. Redesign any protection that misses its budget and rerun both performance and security tests. Use reviewed TLS 1.3 and authenticated encryption for network traffic. The server validates player intent and controls state, interest and resource limits. Authentication belongs to the game. Keep the engine standalone.

## Engine feature coverage

The long-term goal is feature coverage and quality beyond Unity and Unreal, starting with 2D. Count a feature when a creator can use it in Studio, through the shared MCP interface and in a game, with regression tests and measured performance. Prioritize the first playable hour, from importing and editing a sprite to animating it, adding physics and publishing a game. Later milestones cover skeletal animation, IK, sprite swaps, layered PSD import and spline terrain. Console distribution, XR support and storefronts require separate platform programmes and acceptance.

## HARD RULE — CLEAN UP BUILD JUNK (Matthew, 2026-12-10)

Cargo does not garbage-collect old hashed test executables, debug examples, or per-slice scratch directories. Every agent working on Homebase must keep disk usage healthy:

1. **Clean at every slice boundary before pushing.** At the end of each slice, at a clean break before you push, clean up build junk you created and no longer need. Never clean while a build or test is running.
2. **Delete stale scratch and verification outputs.** Remove per-slice scratch copies (`target/source-*`, `target/check-src`), stale proof/receipt directories (keeping only the latest per gate), old `target/preview-downloads`, and Wasm intermediates (`target/wasm32-*`, `target/wasm-release`) after the web verification they belonged to has passed (keep `target/web-dist` and the latest proof).
3. **Prune stale debug binaries and duplicate deps, not the whole cache.** Prune `target/debug/examples`, stale unlinked test/bin executables and superseded older hashed artifacts in `target/debug/deps` (or use `python3 tools/cleanup_build_junk.py` / targeted `cargo clean -p <crate>`). Prefer targeted pruning over wiping all of `target/` so third-party crates stay warm.
4. **Keep `CARGO_INCREMENTAL=0` and reuse one `target/` dir.** Do not create extra target directories or worktrees just to test something.
5. **Never delete protected files.** Never delete source code, `.git`, active current-slice build outputs, `target/release` you still need, `target/proxy-browser`, `target/wasmtime`, `target/web-dist`, or anything outside this repository (`WorkDIR/engine`).
6. **Report disk state on the hub, never in git; clean first if over 90%.** Post `df -h /` before/after and what cleanup removed in your hub status or check-in only. Never record it in the repository: not in [the living handoff](docs/HANDOFF.md), not in commit messages, and no separate disk-state commits. If `/` is over 90% full, clean FIRST before starting new builds.

## HARD RULE — README STAYS CURRENT AT ALL TIMES (Matthew, 2026-12-13)

`README.md` is the visitor-facing truth about Patina and stays current at all times, whoever is working on the engine — Claude, Antigravity, Codex, or anyone else, on main or on a branch. A stale README is unfinished work, not a later cleanup.

1. **Check README before every push.** Before pushing any slice, check whether it changes user-visible features, status or limits, platforms, commands, examples, releases or downloads, screenshots, links, dependencies, or positioning. If it does, update `README.md` in the same slice/commit, before the push. Work is not done if the README contradicts it or omits a major user-visible capability it added.
2. **No impact means verify, not churn.** If a slice genuinely has no README impact (internal refactor, tests, a bug fix the README never described), verify the existing claims still hold and do not make a meaningless README edit just to touch the file.
3. **Every check-in states README status.** Every hub check-in or status report for a finished slice says plainly: README updated (what changed), or README verified unaffected. A check-in without that line is incomplete.
4. **Release, main, and branch stay honestly separated.** Never imply the downloadable release contains newer main work, or that unmerged branch work is in main or shipped. A branch worker keeps that branch's README accurate for user-visible branch work, labelled as branch work; whoever merges a branch reconciles the README before the merge push.
5. **Screenshots and captions must not mislead.** After a material UI change, a README screenshot or caption that no longer honestly represents the product is replaced, re-captioned, or removed in the same slice — or, if a fresh screenshot genuinely cannot land in that slice, named plainly as remaining in the check-in.
6. **Honest and concise.** No inflated, planned, or unproven claims; no transient disk/CI bookkeeping, task codes, or AI boilerplate in the README. Claims are verified against code at the HEAD being pushed, not against older docs.

## HARD RULE — COMMIT, PUSH AND MERGE OFTEN (Matthew, 2026-12-13)

Work that exists only in one checkout can be lost. Every agent working on Patina — Claude, Antigravity, Codex, or anyone else — keeps work committed, pushed and integrated:

1. **Commit and push every finished slice.** Checkpoint-commit and push sooner when a slice runs long or touches many files. No long-lived pile of uncommitted work.
2. **Integrate branches into `main` often.** Merge a branch in verified increments, at least daily and sooner after a few slices. Never let a branch drift for hundreds of commits. After a merge, sync the branch with current `main` before more branch work.
3. **Frequent never means broken.** Every push and merge keeps its gates honest. The README and HANDOFF rules still apply, commits stay attributed to Matthew with no AI boilerplate, and disk bookkeeping stays out of git. If a full merge is unsafe, merge the largest safe verified increment and name what remains.
4. **Say what is not yet integrated.** Every check-in names any uncommitted, unpushed or unmerged work, and how long it has been outstanding.

## HARD RULE — OLDER PROJECTS KEEP OPENING: FORMAT CHANGES SHIP THEIR MIGRATION (Matthew, 2026-12-13)

Games made with an older Patina must upgrade to a newer one easily and safely. Every agent and human working on Patina keeps that true:

1. **A format change ships its migration, old fixture and tests in the same slice.** Changing a durable project or game format means changing the meaning or shape of a project manifest, scene, prefab, script, asset or import metadata, material, animation or rig, terrain, destruction, networking schema, save, export setting, or any other file a project keeps. The same slice must bump that format's version, register the adjacent step in the owning module (`engine_upgrade::Format`), add a fixture of the old version, and add tests that upgrade it. Breaking older games without a migration is unfinished work.
2. **Modular, not monolithic.** Each owning module registers its own small adjacent steps. The orchestrator in `engine_upgrade` stays thin. Adding a format never means editing a central converter.
3. **Never silent, never destructive.** Opening an older project may read old versions in memory. Files are rewritten only through the reviewed upgrade, with a dry-run report first, a backup, all-or-nothing apply and restore. Studio and MCP use the same operations.
4. **Newer files are refused plainly.** A file from a newer Patina is reported and left untouched, never rewritten, truncated or guessed at. Unknown keys are kept.
5. **Real old data stays as evidence.** Fixtures from each release live under `testdata/upgrade/<release>/`, copied byte for byte with their source recorded, and are never edited.
6. **Honest exceptions only.** When a conversion is genuinely impossible, the format must still detect the old version and report it plainly (a decision or a failed step that names why). Record the exception in the change.
7. **Code and API compatibility is separate.** This rule covers project data. Rust source and API changes get changelog and deprecation guidance, never a promise of automatic source rewriting.

## Handoff and changes

Keep [the living handoff](docs/HANDOFF.md) current when starting work, discovering a blocker, and before every push. Use short, focused commits. Preserve authorship and licenses. Finish the standalone 2D engine first.
