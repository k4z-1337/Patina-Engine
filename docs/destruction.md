# Structural destruction (optional)

Status: **Phase 0 (seams) is done. Phase 1 and 2D A are in progress; nothing breaks in a shipped game yet.** In Studio and over MCP, creators and agents can mark an entity destructible, cook it, check it and preview hits. The 2D solver bridge breaks, fails, drops and settles sections in Studio's Play and MCP's `debug_session`, drawn from each destructible's own art (boxes where there is none). Games built on the `engine` feature `destruction-2d` run and draw it (the `breaking_wall` sample), and Studio's and MCP's shared game export carries 2D destructibles into exported games with a player built with it ("Exported games" below). This page covers the optional crate boundary, the data model, the support-and-stress graph, budgets, the Studio and MCP commands, and the journal and save-diff model. It also reviews those seams against the 3D scene and networking code at HEAD. The plan is `patina-destruction-plan-2026-12-11.md` (Matthew's order to start, hub #2574).

**Section 11, decided** (Matthew approved the recommendations; Peter's ruling, hub #2587):
1. Rapier 3D behind a Patina-owned rigid-body boundary, for loose pieces only. The support graph stays ours. Rapier 3D is added only after a pinned version, native/WASI/browser determinism and the wasm size pass their gates. See [the 3D rigid-body gates](#3d-rigid-body-gates): as specified, determinism failed, then passed after the fix in our boundary.
2. The first proof is the Guerrilla-style house and tower.
3. Multiplayer Safe caps are the default for networked games; raising them shows a bandwidth-cost warning.
4. WebGL2 gets reduced budgets and correct behaviour. WebGPU is primary.
5. Structures come before terrain.
6. 2D A runs alongside the 3D seams, with convex polygon colliders added to the rapier2d seam.
7. Settled rubble stays until reset by default; cleanup timers are opt-in.

The 64-bond limit per piece stays; wide foundations use several anchor pieces.

## Optional, off by default, zero cost when unused

- **Crate:** `engine_destruction`, the shared core. It has no dependencies beyond `serde`, uses no solver and renders nothing. Its `side-view-2d` and `structure-3d` features name the per-dimension budget tables; the 2D and 3D runtimes join them in later phases.
- **Engine feature:** `engine/destruction`, off by default and in no other feature. A game that does not enable it does not compile, link, ship, load or step any destruction code.
- **CI gate:** the default `engine` dependency graph, native and `wasm32-unknown-unknown`, must not contain `engine_destruction`. The check is `tools/check_destruction_off.sh`, run in CI. The web examples' Brotli sizes are already reported by `cargo xtask size-report`. They cannot change, because the crate is not linked unless the feature is on.
- **At runtime:** a world with no destructible structures has an empty `StructureSet`, whose `tick` does no work. A structure that is not dirty is never analysed.

## Data model

All IDs and counts are fixed-width. Nothing stored or sent is `usize`.

- `StructureId(u64)` is the owning scene entity's stable ID. `PieceId(u32)` and `BondId(u32)` are assigned at cook time and are unique within their structure. Saves, the journal, late join and replays use these IDs, never indices or allocation order.
- A **material** has a density and compressive, tensile and shear strength in pascals. The presets are concrete, brick, rock, wood, metal and glass. They are game numbers near real values, and every one can be overridden.
- **`StructureDef`** is the cooked structure:
  - Gravity, as a vector, so there is no up axis and 2D and 3D share the model.
  - Materials.
  - **Pieces:** an ID, a role (`anchor`: ground, foundation or indestructible; or `structural`), a material, a mass, a centre of mass, and an optional shape. A shape is a `box` with half extents centred on the centre of mass; recipes give every structural piece one. A structure without shapes hashes exactly as before shapes existed; shapes are hashed in a tagged section after the bonds.
  - **Bonds:** an ID, the two pieces, the contact centre, a unit normal from `a` to `b`, the contact area and the joint material.
  - Unknown fields are refused.
- **Limits** are named policy constants (`MAX_PIECES`, `MAX_BONDS`, `MAX_BONDS_PER_PIECE`, and the mass range), not accidental overflow.
- **Validation** returns `Issue { code, path, expected, got, hint }` with stable `destruction.*` codes:
  - data issues: bad gravity, too many pieces or bonds, bad material, duplicate piece or bond, unknown material or piece, self bond, non-finite values, absurd mass, bad area, bad bond geometry, too many bonds on one piece;
  - load issues: `destruction.no_anchor`, `destruction.unsupported_piece`, and `destruction.overloaded_at_rest`. The last means the structure would fall down when it loads, so it is an authoring error with a fix hint rather than a surprise.

## The support-and-stress graph

`engine_destruction::graph` computes the analysis without a solver, so it does not foreclose the 3D solver decision. It has three passes.

1. **Support paths.** Breadth-first search from the anchors over intact bonds. A piece's supports are its bonds to pieces one step closer to an anchor. Pieces with no path are unsupported. They are grouped into connected islands, and each island comes loose as one body first.
2. **Load.** Pieces are visited farthest first. Each piece carries its own weight at its centre of mass, plus whatever the pieces it holds up pass to it at their contact points. The load is split between its supports as a rigid plate on springs, with stiffness equal to contact area. Each support gets an equal-pressure share plus a share of the moment about the supports' centroid. A negative share is uplift, carried in tension. Eccentricity the supports cannot balance between them (a single support, or supports in a line with the load off that line) becomes bending, which each support must carry itself.
3. **Stress.** Each support's force is split along the bond normal into compression or tension, plus shear across the contact. Bending is checked against the contact's section modulus: tensile strength × area × side / 6. Utilisation is the worst of force over capacity across these modes; above 1 the bond is overloaded.

**One corner pillar does not cheat.** A 6 m × 6 m × 0.2 m concrete floor on four corner pillars puts a quarter of its weight on each, in compression. On one corner pillar, the floor is still connected to the ground, but that pillar's joint would have to carry the floor's weight times about 4 m in bending. That is roughly 50 times what the joint can take, so the bond is overloaded. A light wooden tabletop on one leg does hold, because the numbers say it can. Tests: `crates/engine_destruction/tests/support_graph.rs`.

**Progressive failure: sag, then give way.**
- **Creep:** an overloaded joint does not snap at once. Each fixed tick, every intact bond the current analysis finds overloaded gains strain: `(utilisation - 1) / SAG_TICKS`, with the rate capped at `MAX_SAG_RATE`. When strain reaches 1, the most strained bond breaks (ties go to the lower bond ID) and the structure is marked dirty. Loads re-solve before the next joint can fail.
- **Timing:** at twice its capacity a joint lasts about a second at 60 Hz (`SAG_TICKS = 60`). Even a hopeless overload lasts a quarter second. The floor "thinks about it", then goes, one joint at a time.
- **No recovery:** strain does not heal.
- **Settling:** `StructureSet::settle(tick)` runs every tick. It reports loose islands once per finished analysis, then lets overloaded joints creep while that analysis is current.
  - A structure that holds costs nothing.
  - A sagging one costs one pass over its overloaded joints.
  - `Structure::fail_overloaded`, an immediate break, stays available to games that want it.
- **Hits:** `StructureSet::damage` applies a hit and marks the structure dirty only if a bond broke.
- **Fixtures:**
  - The floor on one corner pillar sags for more than a quarter second at that joint, then comes loose as one section.
  - The four-pillar floor never fails.
  - In the dollhouse, the cut at tick 120 leaves the floor joint creeping (strain between 0 and 1 at tick 160, everything still standing). It gives way at 209, the roof's joint at 255, and the left side comes loose at 256.
- **Saved:** strain and partial damage are in the save diff (`wear`, version 2). A one-pillar floor saved halfway through its sag and loaded from the bytes gives way on the same tick as the unsaved run.

**Stress and sag cues, drawn only.**
- `SideView2d::cue` gives each intact piece the highest utilisation of its intact joints (`stress`). It also gives a sag offset (`sag_px`): its most strained joint's strain times `SAG_DRAW_M` (0.15 m).
- `DrawBody::colour` tints pieces past half their capacity toward red, full red at capacity.
- Studio's gizmos and MCP's capture draw these cues the same way. `debug_session inspect` reports each structure's `max_stress` and `sagging` count, and Studio's panel shows them in Play.
- Sag never moves a body, collision or a digest.

**Budgeted and dirty-only.** `Analyzer::step(structure, units)` advances by a budget of work units, where one unit is one piece visited by one pass. Budgets are counts, not time, so they behave the same on every target. A budgeted run gives exactly the one-shot result, compared by value and by digest. If the structure changes during an analysis, the analysis restarts on the new revision. `StructureSet::tick(budget)` analyses dirty structures, lowest ID first. Breaking a bond marks only that structure dirty.

**Deterministic.** Sums run in a fixed order, using only `+ - * /` and `sqrt`. `Analysis::digest` hashes IDs and counts at fixed widths and floats by their bits. A pinned digest test runs native and on `wasm32-wasip1`.

**Measured on one desktop.** See [Measured against the gates](#measured-against-the-gates). In short, every reference scene and large wall is well under every time gate it was measured against, on native, `wasm32-wasip1`, and Chromium, Firefox and WebKit (CPU only). The reference collapses add no draw calls. One ground anchor holds at most `MAX_BONDS_PER_PIECE` (64) bonds, so wide foundations need several anchor pieces; that cap is open to review.

**Limits, on purpose.** This is game physics, not civil engineering.
- Load follows shortest support paths, counted in bonds. Neighbours at the same distance from an anchor do not share load.
- A joint's bending is checked at that joint, not passed further down a column.
- Phase 2 may refine both, and stress cues, sag and progressive failure are built on top. A deliberate design can always pin or reinforce a structure.

## Budgets and gates

- **Body caps:** `Preset::{Cosmetic, Cover, Structural, FullCollapse, MultiplayerSafe, Custom}` carry the plan's caps.
  - 3D: Cover 128, Structural 512, Full Collapse 1,024.
  - 2D: Structural 256, Full Collapse 512.
  - Weak devices get half.
  - Multiplayer Safe: 64 in 2D and 3D (`MULTIPLAYER_SAFE_BODIES`). One quantized moving chunk is about 24 bytes at 20 Hz, so 64 of them fit the 256 kbit/s collapse gate. It is measured against the gate when networking lands.
  - The 2D Cover cap is not set, and Custom is the creator's (`None`).
- **Analysis units per tick:** 4,096, or 2,048 on weak devices. Both are measured against the time gates below; the weak-device figure is unproven on a real weak device.
- **Gates:** `preset::gates` holds the plan's target gates (idle check, analysis normal and cap, physics share, draws, Multiplayer Safe bandwidth). Reference scenes are measured against these on named hardware. None of them is a claim about current Patina.

**Reference scenes**, defined now and built as their phases land:

| Scene | Phase |
|---|---|
| One wall | 1 |
| One house | 2 |
| A tower falling into a house | 3 |
| A multiplayer collapse with a late joiner | 4 |
| A street of several structures | 5 |
| 2D: a two-storey dollhouse support cut | 2D A |
| 2D: a tunnel through mask terrain | 2D B |

The Phase 0 corner-pillar house is in the tests.

### Measured against the gates

**What was run.** The timing tests are ignored by default and live with the scenes they time. Each asserts its scene's pinned digest on every timed run, so every target times the same simulation.
- `engine_destruction/tests/measure.rs` covers the large walls of 256, 4,096 and 16,384 bricks, each bonded below and beside, with one bottom bond broken. Its analysis digests are pinned (`WALL_PINS`).
- `engine_destruction_2d/tests/blast.rs` covers the one-wall reference: the 4 m brick wall of 210 bricks and a 60 kJ charge, through `step_destruction` (`BLAST_DIGEST`).
- `engine_destruction_2d/tests/dollhouse.rs` covers the 2D A dollhouse support cut (`RUIN_PIN`).
- `engine_destruction_3d/tests/blast.rs` covers the 3D structure view's 32-block wall and a 4 MJ charge (`BLAST_PIN`).
- Each test runs each scene five times and reports one `MEASURE` line per metric: the median of the runs' means and p99s, and the worst tick of all runs.

Timing wraps the calls a game makes anyway; it never feeds the simulation and is not in any shipped or default path.

**Where it ran.** All runs were on Homebase on 2026-12-12: an AMD Ryzen 7 9700X (8 cores, 16 threads), Linux, rustc 1.98.1, the workspace `release` profile (opt-level 3, thin LTO, one codegen unit). Each target ran each test binary three times, so a figure covers 15 scene runs. The machine was shared with other work, so worst ticks include its noise.
- **Native:** `cargo test --release ... -- --include-ignored --nocapture --test-threads=1`.
- **`wasm32-wasip1`:** the same tests built `--release --target wasm32-wasip1`, under Wasmtime 51.0.1.
- **Chromium (CPU only):** the same `wasm32-wasip1` binaries, run in Playwright's headless Chromium 159.0.8154.6 by `tools/destruction_verify/measure.mjs`.
  - The page is cross-origin isolated and touches no GPU, so these are CPU timings in Chromium's Wasm engine, not WebGPU or WebGL2 evidence.
  - Its `performance.now()` steps in 5 µs. Single-tick figures under about 0.01 ms are coarse there; quiet-tick figures are means over 1,000 or 10,000 ticks.
- **Firefox and WebKit (CPU only):** the same binaries and runner in Playwright's headless Firefox 159.0 and WebKit 27.2 (`PATINA_BROWSER=firefox|webkit`). They needed no system change.
  - Firefox's `performance.now()` steps in 20 µs, so its figures under about 0.04 ms are coarse.
  - WebKit's steps in 1 ms even when the page is cross-origin isolated. Its single-tick worst and p99 figures only say each tick took under 2 ms, since no tick read 2 ms. Its means over 600 or 900 ticks a run are usable; its large-wall and quiet figures are not.
  - This WebKit is Playwright's Linux build, not Safari, and none of these runs is physical-device evidence.
- **Determinism:** every pin held on every run on all five targets.

**Large walls, analysis only (ms).**

| Wall | Target | Whole analysis, median | 4,096 units/tick: mean, worst | 2,048 units/tick: mean, worst |
|---|---|---|---|---|
| 256 | native | 0.009 | 0.009, 0.011 | 0.009, 0.009 |
| 256 | wasip1 | 0.012 | 0.012, 0.012 | 0.012, 0.023 |
| 256 | Chromium | 0.015 | 0.015, 0.085 | 0.010, 0.025 |
| 4,096 | native | 0.139 | 0.066, 0.109 | 0.039, 0.074 |
| 4,096 | wasip1 | 0.188 | 0.065, 0.136 | 0.038, 0.071 |
| 4,096 | Chromium | 0.160 | 0.055, 0.120 | 0.033, 0.055 |
| 16,384 | native | 0.586 | 0.090, 0.236 | 0.047, 0.218 |
| 16,384 | wasip1 | 0.768 | 0.085, 0.223 | 0.045, 0.079 |
| 16,384 | Chromium | 0.650 | 0.073, 0.170 | 0.038, 0.085 |
| 4,096 | Firefox | 0.210 | 0.067, 0.140 | 0.040, 0.080 |
| 16,384 | Firefox | 0.750 | 0.084, 0.560 | 0.045, 0.080 |
| 16,384 | WebKit | timer-bound | 0.111, under 2 | 0.059, under 2 |

Firefox's 256-brick figures sit at its 20 µs timer step (0.020 ms whole; worst tick 0.040 ms at either budget), and WebKit's 256 and 4,096 figures are below its 1 ms step.

A quiet analysis tick (nothing dirty) costs 2–3 ns on every target.

**Reference scenes, per 60 Hz tick (ms).** The *share* is the whole solver step plus the destruction step. Every moving body in these scenes is destruction's, so the share is an upper bound on destruction's part of physics. In the 2D wall, analysis runs inside `step_destruction`, so its step time is an upper bound on analysis. *Quiet* is the destruction step with the structure standing, enabled and with nothing breaking.

| Scene | Target | Analysis ticks: mean, worst | Destruction step, worst | Share: mean, p99, worst | Quiet |
|---|---|---|---|---|---|
| 2D wall, 60 kJ | native | in the step | 0.233 | 0.031, 0.138, 0.340 | 0.00037 |
| 2D wall, 60 kJ | wasip1 | in the step | 0.223 | 0.065, 0.248, 0.510 | 0.00052 |
| 2D wall, 60 kJ | Chromium | in the step | 0.295 | 0.057, 0.230, 0.590 | 0.00058 |
| 2D dollhouse cut | native | 0.0016, 0.0029 | 0.016 | 0.0005, 0.0031, 0.036 | 0.00004 |
| 2D dollhouse cut | wasip1 | 0.0020, 0.0040 | 0.020 | 0.0012, 0.0082, 0.052 | 0.00013 |
| 2D dollhouse cut | Chromium | 0.0033, 0.015 | 0.140 | 0.0014, 0.010, 0.140 | 0.00017 |
| 3D wall, 4 MJ | native | 0.0027, 0.0036 | 0.043 | 0.0057, 0.040, 0.201 | 0.00004 |
| 3D wall, 4 MJ | wasip1 | 0.0040, 0.0041 | 0.058 | 0.0167, 0.127, 0.365 | 0.00018 |
| 3D wall, 4 MJ | Chromium | 0.0050, 0.010 | 0.155 | 0.0144, 0.110, 0.450 | 0.00029 |
| 2D wall, 60 kJ | Firefox | in the step | 0.360 | 0.065, 0.260, 0.600 | 0.00070 |
| 2D dollhouse cut | Firefox | under 0.02, 0.020 | 0.280 | 0.0017, 0.020, 0.280 | 0.00024 |
| 3D wall, 4 MJ | Firefox | under 0.02, 0.020 | 0.260 | 0.0187, 0.140, 0.540 | 0.00038 |
| 2D wall, 60 kJ | WebKit | in the step | under 2 | 0.060, timer-bound, under 2 | timer-bound |
| 2D dollhouse cut | WebKit | timer-bound | under 2 | 0.0022, timer-bound, under 2 | timer-bound |
| 3D wall, 4 MJ | WebKit | timer-bound | under 2 | 0.0167, timer-bound, under 2 | timer-bound |

**Against the gates**, on this desktop:
- **Idle check** (0.05 ms): the worst resolvable quiet step is 0.7 µs (Firefox), about 1.4% of the gate.
- **Analysis normal** (desktop 1.0 ms, 2D 0.5 ms, weak 0.5 ms): the mean budgeted tick is at most 0.11 ms at 4,096 units and 0.06 ms at 2,048 units on every target.
- **Analysis cap** (desktop 2.0 ms, weak 1.0 ms):
  - At 4,096 units the worst resolvable tick is 0.56 ms (16,384-brick wall, Firefox, one tick; its p99 is 0.12 ms). Natively it is 0.24 ms.
  - At 2,048 units it is 0.22 ms (native).
  - WebKit only bounds its ticks under 2 ms.
- **Physics share** (3.0 ms, weak 2.0 ms): the worst tick of any reference scene is 0.60 ms (2D wall, Firefox).
- One-shot analysis of the 16,384-brick wall takes 0.59–0.77 ms. Spreading it over ticks is what keeps the worst tick near 0.2 ms.

**Ruling on the analysis units.** 4,096 units per tick on desktop and 2,048 on weak devices stay as they are. Both hold every time gate on every target here. Headroom on the desktop cap is about 3.5× against the worst Firefox tick and about 8× natively. On the weak cap it is about 4.5×, against the worst 2,048-unit tick.

**Draw calls in the reference collapses.** These are counted by the renderers themselves, standing (the frame before the hit), at the collapse's peak (the most draws of any frame while pieces fall) and settled (the last frame). The counts come from tests only; nothing is added to a shipped or default path.
- **The game's draw path:** `engine/examples/breaking_wall.rs` `tests::draws` (ignored; it needs a GPU adapter).
  - It runs the sample game, and the dollhouse fixture as a game destructible, with `RenderPlugin`'s extract systems and `Renderer::render_frame` on an offscreen target.
  - It reads `RenderFrameStats::draw_calls` and the sprite batches.
  - The dollhouse wears a plain 192 by 160 frame, cut by the same sledgehammer; its run is not the pinned `RUIN_PIN` loop.
- **Studio's Play frame:** `engine_editor` `viewport_gpu` `a_collapsing_wall_adds_no_draws_to_studios_play_frame`. It counts the draw runs the Play frame submits, for the 210-brick wall drawn from its PNG art and a 60 kJ charge. It is skipped without a GPU adapter.
- **MCP's capture** rasterises on the CPU (`DestructionArt::rasterize`), so it submits no GPU draws.

| Scene | Path | Without destruction | Standing | Collapse peak | Settled | Added |
|---|---|---|---|---|---|---|
| 2D wall, 60 kJ (sample) | game renderer | 3 draws, 2 sprite batches | 3, 2 (69 sprites) | 3, 2 | 3, 2 | 0 |
| 2D dollhouse cut | game renderer | 3 draws, 2 sprite batches | 3, 2 (27 sprites) | 3, 2 | 3, 2 | 0 |
| 2D wall, 60 kJ (210 bricks) | Studio Play frame | | 3 runs (1 of art) | 3 (1) | 3 (1) | 0 |

The collapse adds no draws against the gate of 50 (30 on WebGL2). Every piece is a quad cut from its structure's one art texture, and the renderers merge consecutive quads that share an image into one draw.

The counts were taken on Vulkan llvmpipe (Mesa 26.2.4, LLVM 22.1.2). The game renderer's batching rule depends only on image, palette, mask and layer split, not on the backend or device limits, so WebGPU and WebGL2 submit the same count. That count was not read back in a browser.

**Not measured.**
- Weak devices, aarch64, other machines, Safari and physical devices are not measured. So the 2,048-unit budget is unproven on a real weak device. It holds only if that device is no more than about 4× slower than this desktop.
- WebGPU and WebGL2 frame time and the 60 fps p99 frame gate need real GPU hardware. The CPU-only browser runs say nothing about them.
- The Multiplayer Safe bandwidth gates wait for networking.
- The house, tower, street and multiplayer reference scenes wait for their phases.

## Make Destructible (Phase 1, built)

- **Component:** `engine.destructible` is reflected and registered by `engine_scene`'s `destruction` feature, which Studio and MCP enable and games do not. It has four fields:
  - `preset`: cosmetic, cover, structural (the default), full collapse, multiplayer safe or custom;
  - `material`: concrete (the default), brick, rock, wood, metal or glass, used for cooked pieces;
  - `structure`: a project-relative cooked `*.structure.json` (a `StructureDef`) for structures authored elsewhere;
  - `recipe`: how to cook the structure, or null. Only one of `structure` and `recipe` may be set (`destruction.source_conflict`).
- **Cooking** (`engine_destruction::cook`) is deterministic pre-fracture from a recipe, in metres local to the entity, with `y` up:
  - `brick_wall { size_m, brick_m }` is running bond, with half bricks at the ends of odd courses;
  - `grid { size_m, cells }` covers slabs, panels, crates and columns.

  IDs are assigned in a fixed order and the content hash is pinned. Each ground anchor carries at most 64 bonds, so a 40 m wall gets two anchors. Sizes, the piece limit and the bond limit are checked before allocating (`destruction.recipe_invalid`). Because the recipe is a reflected field, cooking is one undoable `component.set` everywhere, and there is no separate cook tool.
- **Damage** (`Structure::damage`, `Hit`):
  - A hit has a type, an energy in joules, a position and a direction. Each intact bond within the type's reach takes the energy scaled down linearly with distance. Reach is 0.05 m for a bullet, 0.3 m for melee, 0.4 m for debris, 0.6 m for an impact and 1.5 m for an explosive.
  - A bond breaks once its damage reaches its tensile capacity × 1 mm (`TOUGHNESS_M`). With that toughness a brick joint takes 30 J, and a 30 cm concrete column joint 270 J.
  - Damage returns the journal events (the damage, then each bond broken, by ID). Pieces that come loose are reported by `Structure::detach` only from a finished analysis of the current revision, so analysis stays budgeted. Pieces already loose are not reported again.
  - The journal for a set of hits is pinned and identical native and on `wasm32-wasip1`.
  - Partial bond damage is in the save diff (version 2 `wear`).

  The structure is named by its owning entity's ID, whatever ID the file was cooked with. Discovery, `schema_describe`, `docs_search`, `entity_get`, `transaction_apply` (`component.set`, with dry run), validation, undo, redo and save come from the generic reflected tools, with no destruction-specific write tool.
- **Checks:** `engine_scene::destruction::inspect` runs for every destructible entity, or for one. A destructible with no `engine.transform` has nowhere to stand (`engine_scene::preview::destructible_has_place`, the judgement export and validation share): its finding is `scene.destructible_no_transform`, an error at `scene/entities/<id>/components/engine.transform`, and its structure is not judged or analysed, as validation and export do not judge it (since hub #2743; before, the inspector and the tool judged only its structure, so a good recipe or file read as `ok`). Settings that do not read are still reported after it (`destruction.component_invalid`), as validation reports the registry's problem beside it; export refuses the missing transform alone. Placed, it reads the cooked file inside the project (bounded at `MAX_STRUCTURE_BYTES`), runs the data checks and, for structural presets, the load checks, then analyses the structure at rest. Findings are `{ severity, code, entity, path, expected, got, hint }`. `path` names the component field (`scene/entities/<id>/components/engine.destructible/structure`) or a value in the cooked file (`house.structure.json#bonds[3].area_m2`). Codes:
  - `destruction.not_cooked`, an error, as Play, `debug_session`, validation and export refuse it (it was a warning before hub #2740);
  - `destruction.structure_path`, `destruction.structure_missing`, `destruction.structure_too_large`, `destruction.structure_invalid`, `destruction.no_project` and `destruction.component_invalid`;
  - every `StructureDef` issue code (`destruction.no_anchor`, `destruction.overloaded_at_rest`, and so on);
  - for a recipe alone: a recipe that does not cook (`destruction.recipe_invalid`, at `.../recipe#recipe...`), which validation leaves to the recipe field's own check, so it is reported once, in the field's words; and for a recipe that cooks, every refusal above, judged on the cooked structure at `.../recipe#...` (a recipe can reach `destruction.absurd_mass` and, for a structural preset, `destruction.overloaded_at_rest`). Validation reports the first as `scene.structure_unusable` ("Entity #N's recipe cannot be used, …", no `asset_ref`), as it reports a file's;
  - the side view's own refusals, judged last and only when nothing else is wrong, in the order `SideView2d::build` judges them. Each structure gets at most one. The structure is still analysed and can be previewed, but Play does not stand it, validation reports it (`scene.structure_unusable`) and export refuses it, all with this finding:
    - `destruction.not_side_view` (`<file>#gravity`): gravity not along -y (`StructureDef::not_side_view`, built only with `engine_destruction`'s `side-view-2d` feature). This judgement is 2D-only, since a 3D view stands any gravity. It applies to a scene destructible because the 2D side view is what stands one: Studio's Play, MCP's `debug_session` and the exported game. Gravity along -y at any strength stands, and zero or non-finite gravity is the data checks' `destruction.bad_gravity`;
    - `destruction.shapeless_piece` (`<file>#pieces[i].shape`): a structural piece with no shape (`StructureDef::shapeless`), which neither side view, 2D or 3D, can stand. Anchors need none.
    - `destruction.out_of_range_2d` (`<source>#pieces[id=N].shape.half_m[a]` or `.centre_of_mass[a]`), where the destructible is placed: a structural piece the side view would place beyond 1,000,000 px of the world origin (`StructureDef::out_of_range_2d`, built only with `side-view-2d`). It checks each piece in ID order, half sizes first, then its centre (pixels run y down). The placement is the destructible's resolved `engine.transform` `xy`, read as the game reads it, in a world at the default 32 pixels per metre: the world Studio's Play, MCP's `debug_session` and the exported game stand it in. Play passes its own world's scale. A recipe is judged here too. Without a transform there is no placement, and export refuses that first (`scene.destructible_no_transform`). The map's own bounds warning is separate and unchanged.
    - `destruction.solver_refused` (the body's name, `destruct-<entity>-p<piece>`, which is no place in the source; the solver's own words), where the destructible is placed: a body the 2D solver would refuse as the side view stands it (`StructureDef::solver_refuses_2d`, built only with `side-view-2d`), judged after the range without spawning anything. In piece ID order, a structural piece's fixed body (`side_view_fixed_body_2d`) failing the solver's own `RigidBody2d::validate` (a half extent outside 0.01-8,192 px, so above 256 m or below 0.0003125 m at 32 px/m; the structure allows up to 500 m), then no room for it in a world of at most `MAX_BODIES` (4,096) bodies. The world counts the destructibles before it: every host stands destructibles first, one at a time in scene ID order, into a fresh world, and each that stands adds one body per structural piece with a box (`SideViewStanding`), whatever its source or preset. One that does not stand, for any reason, adds nothing. Validation in both hosts, export, the inspector and preview carry that count; Play passes its own world's. A recipe is judged here too.
- **Preview:** a destructible with no transform previews nothing: it leads with `scene.destructible_no_transform`, with no events. Otherwise `engine_scene::destruction::preview` applies up to 64 hits to a sandbox copy at ticks 1, 2, and so on, then analyses within the preset's budget. It returns the journal, bonds broken, pieces loose and the analysis afterwards. It never changes the scene. MCP `destruction` with `operation: "preview"` and Studio's **Test hit** call it.
- **MCP:** one read-tier `destruction` tool, keeping tools/list inside its 32 KiB budget, with `operation`:
  - `validate` returns `{ ok, destructibles, errors, warnings, findings }` (no destruction finding is a warning today, so `warnings` is 0; the count is kept);
  - `preview` needs `entity` and `hits`, and passing `hits` to another operation is refused (`invalid_arguments`);
  - `report` returns the same per structure, plus the analysis:
  - pieces, anchors, bonds and mass;
  - unsupported pieces and islands, and overloaded bonds;
  - up to 8 weak points, worst first;
  - the cooked hash, the centre of mass (a default aim point), analysis work units and ticks at the desktop budget;
  - the preset's 2D and 3D budgets on desktop and on weak devices.

  Both are read tools, so read-only sessions can use them. They take `{ entity? }` and refuse an unknown or non-destructible entity with `unknown_entity` or `not_destructible`.
- **Studio:** the inspector has a **Make destructible** button, which uses the same `set_entity_property` path as any reflected field. For a destructible entity it shows a **Destruction check** section built from the same `inspect`. The check reruns on every scene revision, including undo, and **Check again** re-reads the file. The section also has:
  - **Cook as brick wall** and **Cook as crate**, which set the reflected recipe;
  - **Test hit**, which takes a damage type and an energy and hits a sandbox copy at the centre of mass.
- **Tests:**
  - `crates/engine_mcp/tests/cases/destruction.rs`: discovery, read-only reads and denied writes, refused invalid values, dry run, apply, undo, redo and save, plus each finding class. Studio makes the same edits, gets the same scene document, and gets the same report bytes.
  - The same file: a recipe cooks a 211-piece wall. Five sledgehammer previews break bonds and free pieces only near the hit, and the scene and history stay unchanged. Studio's preview gives the same result. The test also covers refusals: a recipe and a file at once, too many hits, an unknown entity, an unknown piece, and a recipe the cooker refuses.
  - `crates/engine_destruction/tests/breakable.rs` (7 tests, native and `wasm32-wasip1`):
    - cooking is deterministic and keeps to the anchor cap;
    - recipes are refused by count, before allocating;
    - a hole appears where the hammer hits and nowhere else;
    - explosives reach further than hammers, and bullets do not break concrete;
    - a crate breaks into planks;
    - bad hits are refused;
    - the journal is pinned.

    Mutation: with damage ignoring reach, three of these fail.
  - `crates/engine_editor/src/destruction_panel.rs`: the inspector check equals the shared check and follows undo. A cook and a test hit change nothing but the recipe.
  - Fixtures are in `testdata/destruction/`: the 6 m floor on four corner pillars (valid), and on one corner pillar (`destruction.overloaded_at_rest`).
- **Export:** see "Exported games" under the side view.

## Side view on the 2D solver (2D A, in progress)

`engine_destruction_2d` is a separate optional crate, so `engine_destruction` keeps no solver dependency. It stands a structure in a `DynamicsWorld` (`SideView2d::build`). Structure metres run `y` up from `origin_px`, while pixels run `y` down, at the world's pixels per metre. A structure whose gravity is not along -y is refused (`destruction.not_side_view`, from `StructureDef::not_side_view`), and the scene check reports that before Play. So is a piece placed beyond 1,000,000 px (`destruction.out_of_range_2d`, from `StructureDef::out_of_range_2d`), which the view judges before spawning anything and the scene check judges where the destructible's transform places it. So is a body the solver would refuse (`destruction.solver_refused`, from `StructureDef::solver_refuses_2d`): a piece too wide or high for it, or no room in the world after the bodies already standing. The view judges that before spawning too, with the solver's own body check and its world's body count, and the scene check judges it in the world every host stands scene destructibles in.
- **Intact pieces:** each is a fixed body, `destruct-{structure}-p{piece}`.
- **Loose islands:** each `Detached` island swaps its fixed bodies for one dynamic compound body at its centre of mass, `destruct-{structure}-c{lowest piece}`, with every piece's mass. A section falls as one body, not fifty.
- **The cap:** at most the preset's 2D active-body cap fall at once. Islands over the cap wait in journal order and keep their fixed bodies, so nothing vanishes under a player. A cap of zero takes loose pieces out of collision.
- **Rubble:** after each solver step, `SideView2d::tick` turns sleeping sections into fixed rubble where they lie, which frees their slots. Rubble stays until the view is removed (decision 7).
- **Refusals:** a structural piece without a shape, a value beyond 1,000,000 px, and an island event applied twice. A refused build spawns nothing.

**Proof:** `crates/engine_destruction_2d/tests/dollhouse.rs`, 5 tests, native and `wasm32-wasip1`, with a pinned ruin digest. It uses a two-storey concrete dollhouse, built from columns of 0.5 m segments under five-piece slabs.
- It stands for 120 ticks without an event.
- One sledgehammer blow breaks the left ground-floor column's middle joint. The next two analyses fail the floor's joint and then the roof's joint next to the right column.
- The whole left side, 14 pieces, then comes loose as one section, falls, and settles into one rubble body. The right column and the roof's right end still stand.
- Other tests cover the cap queue (one at a time, in order, never over the cap), a cap of zero, and the refusals.
- Mutation checks: removing overload failure, the cap or settling fails tests.

**Falling debris:** a falling section damages what it lands on (`debris_hits`), in Studio's Play, in `debug_session` and in any game loop.
- **What counts:** the first touch between a falling section and an intact piece of any structure. A structure's own lower floors count too.
- **The hit:** the section's kinetic energy from before the step, linear plus rotational, of which half (`DEBRIS_SHARE`) becomes a `debris` hit. It lands on the struck piece's joint nearest the impactor.
- **Several pieces at once:** a section touching several pieces in one step shares its energy among them.
- **Bounds:**
  - touches under 50 J (`DEBRIS_MIN_J`) deal nothing, so settling rubble and slow contacts cost no damage;
  - at most 16 debris hits per tick (`MAX_DEBRIS_HITS`);
  - rubble and the ground absorb hits.
- **Order:** debris lands after the solver step, and before settling and analysis.
- **Proof:** `a_toppled_tower_crushes_the_roof_and_the_roof_pancakes_onto_the_floor`, pinned native and wasip1.
  - An 11 m concrete tower beside the dollhouse is cut at its base, topples, and lands on the roof.
  - Roof pieces come loose and fall onto the first floor. The house's own debris then breaks the floor, which falls too.
  - The ground-floor columns stand among the rubble.
  - Mutation checks: removing the energy floor or the energy split fails tests.

**Characters and rubble:** standing pieces, waiting sections and settled rubble are published to the `CollisionWorld2d` static layer `COLLISION_LAYER` ("DEST").
- **Who collides:** kinematic characters (`Character2d`), `move_and_slide`, overlaps and raycasts all collide with them, so a character can walk up to the wall, stand on it and climb its rubble.
- **Shape:** tilted rubble is published as its axis-aligned bounds. Falling sections are left out while they move.
- **When:** `publish_collision` runs when a session starts, and `step_destruction` republishes only when a body changed (`SideView2d::changes`). There are at most 65,536 boxes; past that it is refused with `destruction.too_many_boxes`.
- **Studio and MCP:** Studio's Play walker is blocked by the same boxes as MCP's `debug_session` movement.
- **Proof:**
  - the `engine_ecs` static-layer test: a walk is blocked at a step, then the character jumps and stands on it;
  - the runtime test: the wall blocks a walker, rubble is republished after the collapse, and a dropped character lands on it;
  - the MCP test: a runner gets `collision_blocked` at the wall's face;
  - the Studio test: the Play walker stops at the face. Mutation-checked.

**Running it, in Studio and over MCP:** `engine_destruction_2d::runtime` (feature `ecs`) is the one runtime both use.
- **Standing:** `Destruction2d::build` stands every `engine.destructible` with a transform, at the entity's position. It is cooked from its recipe or read from its structure file. Destructibles that cannot stand are listed with their findings (`skipped`), in scene ID order; the session still starts. One with no transform is listed once as `scene.destructible_no_transform` (at `scene/entities/<id>/components/engine.transform`, "Give it a position."), the code and finding validation, the inspector and the `destruction` tool give (`engine_scene::destruction::no_place`; validation's problem carries it as its `finding`, with its own message, since hub #2749; export refuses in its own sentence); it adds no body and its structure is not judged. Studio's Play logs it as it logs every skipped destructible, and `debug_session inspect` lists it. Before hub #2746 both skipped it without a word.
- **Each fixed tick:** `step_destruction` runs after `step_dynamics`. It settles sleeping sections, analyses within budget, fails overloaded joints and drops loose sections. It does nothing without a destructible.
- **Hits:** `Destruction2d::hit` strikes the structural piece nearest a world pixel position. `prepare` checks the same hit without changing anything.
  - MCP: `debug_session(op="hit", entity, position, kind, amount)` steps one tick with the hit. It is recorded in the rolling replay, so `scrub` and `debug_pins verify_replay` reproduce it.
  - Studio: the destruction panel's "Hit in Play" queues the hit. The Play recorder lands it after the tick and journals it as a `hit` intent.
  - Refusals: `destruction.not_playing`, `destruction.none_standing`, `destruction.unknown_structure`, `destruction.hit_invalid`, and `invalid_arguments` naming a missing field.
- **Seeing it:**
  - `debug_session inspect` lists each structure's intact, falling, waiting and rubble counts, skipped destructibles, the journal length and a digest.
  - Destructibles with art (`engine.sprite_source`) are drawn piece by piece from it, below. Studio's Play view and `capture` draw the same pieces.
  - Destructibles without art, or with art that cannot be cut, are drawn as boxes. `capture` draws them in the colours Studio's physics gizmos use (`PieceState::debug_colour`): intact stone grey, waiting amber, falling orange, rubble brown.
  - Replay canonical states gain a `destruction` digest only when destructibles exist.
- **Contacts:** intact pieces and rubble skip contacts with other fixed bodies (`DynamicsWorld::set_fixed_pair_contacts`). A standing wall costs no narrow-phase work; moving bodies still land on it.
- **Proof:**
  - `tests/runtime.rs`, native and wasip1, pinned;
  - the MCP stdio test `a_debug_session_hit_knocks_bricks_loose_that_fall_are_drawn_and_replay_from_a_pin`. It also proves Studio's Play gives the same destruction digest mid-fall and settled;
  - the Studio test `hits_in_play_are_journaled_and_a_fresh_studio_replays_the_wall_coming_down`.

**In a game (`engine` feature `destruction-2d`, off by default):** the same runtime, drawn with the game's own art.
- **Setup:** add `DynamicsPlugin`, then `destruction2d::Destruction2dPlugin` (`destruction.step` after `dynamics.step` each fixed tick), then `DestructionSpritesPlugin`. After instantiating the scene, call `destruction2d::start(world, res, &ids, root)` with the scene-to-live entity map. Recipes cook without files, so `root` is `None` on the web. Without a `DynamicsWorld` it is refused (`destruction.no_dynamics`).
- **Drawing:** each standing destructible's `Sprite` is taken over. Every standing piece, falling section part and piece of rubble becomes its own sprite: the crop of that art where the piece stood when the structure was whole (`SideView2d::piece_frame_px`), at the solver's pose, lowered by its sag. Sprites are synced in `Update` and never feed the simulation.
- **Art that cannot be cut:** a rotated, scaled or flipped sprite, or an image not loaded yet, is listed in `DestructionSprites::issues` (`destruction.sprite_not_cut`, `destruction.sprite_not_loaded`). It keeps its whole sprite and is still simulated.
- **Blast push:** described in the next part. Games that throw pieces themselves call `Destruction2d::set_blast_push(false)`.
- **Proof:** the `breaking_wall` sample.
  - A 4 m brick wall is drawn as 68 bricks cropped from one 128 by 64 image.
  - Space fires a charge in the wall's left end. The engine's blast push throws the bricks it frees clear, and they settle as rubble on screen. The rest stands unmoved. The sample has no push code of its own.
  - Real browsers: `tools/destruction_verify/wall.mjs` checks the whole wall, the clear ground, the thrown rubble, the open hole and the standing remainder on Chromium WebGPU (Dawn) and WebGL2 (ANGLE), asserting which backend wgpu selected. CI runs it in the browser-2d matrix. Firefox 159 (both backends) and WebKit 27.2 (WebGL2; WebKitGTK has no WebGPU) pass locally.
  - Engine unit tests: the crop maths, a rotated destructible keeping its sprite, and the refusal without dynamics.
- **Studio and MCP:** Play and `debug_session` run this runtime and draw the same crops, below.

**Art crops in Studio's Play view and MCP's `capture`:** the crops games draw, from the same function. `SideView2d::art_quads` turns a structure's bodies into one `ArtQuad` per piece. Each quad holds the piece's crop of the art, its world centre and rotation, and a tint.
- **Art:** when Play or `debug_session start` stands the destructibles, `DestructionArt::load` reads the still frame of each one's `engine.sprite_source`: the first frame of its clip, from project files. It reads nothing again while the session runs. The `engine_destruction_2d` feature `art-files` (Studio and MCP only, native only) does the reading.
- **Cues stay readable:** a sagging piece's crop is drawn lowered by its sag, and a stressed piece's crop is tinted toward red from half capacity (`art::stress_tint`, the same ramp as the box colours). Games draw the crops untinted.
- **Drawing:**
  - Studio's GPU viewport draws each crop as a textured quad turned about its centre, in place of the destructible's whole sprite. The shader turns only quads that ask for it, so every other quad is drawn exactly as before.
  - `capture` rasterizes the same quads on the CPU (`art::rasterize`: nearest texel, source-over).
  - Physics gizmos and `capture` draw boxes only for structures without art.
- **Falling back to boxes:** a destructible whose art cannot be cut is drawn as boxes and still simulated. Studio logs why. `debug_session inspect` lists it under `destruction.art_fallback`, with a code, path, expected value, actual value and hint:
  - `destruction.sprite_not_cut`: turned or scaled, or not one source pixel per world pixel;
  - `destruction.sprite_not_loaded`: no project open, a missing or unreadable sprite, or a build without `art-files`;
  - `destruction.bad_art`: a frame of zero pixels, more than 4096 pixels a side, or a bad pivot.
  A destructible with no sprite at all is simply drawn as boxes.
- **No new MCP tool or argument:** `capture` pixels and one `inspect` field.
- **Proof:**
  - The MCP stdio test `studio_play_and_mcp_capture_draw_a_breaking_wall_from_its_own_art` stands a wall whose PNG recipe encodes each pixel's position. `capture` shows the standing wall as its art, pixel for pixel, and no boxes over it after three blows. After the same blows on the same ticks, Studio's Play quads give exactly MCP's capture pixels, and the two digests match. Studio's GPU viewport frame (llvmpipe Vulkan on Homebase) shows those pixels within one pixel and two levels, for at least 99% of interior pixels. A turned wall is reported as `sprite_not_cut`.
  - Mutations caught: wrong UVs in Studio's viewport, and `capture` skipping the art.
  - Unit tests cover the crop, `Art` refusals, the tint ramp and the rasterizer (turned a quarter, tinted, clear). The dollhouse test checks that a sagging joint's crop is lowered by its sag and tinted, and that a calm one sits on its own part of the art.
  - The game's `breaking_wall` sample draws through the same `art_quads`.
  - With the blast push, the same test fires a charge: thrown bricks turn in flight, both draw them the same, and Studio's GPU frame turns them as MCP's capture does (see Blast push).

**Blast push (`BlastPush`, preset-level):** an explosive hit throws the sections it frees. Melee, bullet, impact and debris hits never push.
- **Which hits:** a `Destruction2d::hit` of kind `Explosive` that breaks at least one bond, on a structure whose preset has a push (`Preset::blast_push`). Every preset except Cosmetic has one. The hit waits on its structure (`pending_blasts`).
- **When:** the step in which that structure next settles: its analysis is done for the revision that includes the broken bonds (`StructureSet::is_settled`). Then every falling section holding a piece that came loose in that step is pushed once, in body-ID order, and the blast is dropped. Analysis budgets change when that step comes, but not what is pushed. Sections still waiting for a slot are not pushed.
- **How hard:** a section of mass `m` whose centre is `d` from the charge takes `fraction * energy * (1 - d / radius_m)` of kinetic energy, so `speed = sqrt(2 E / m)`. It is thrown outward from the charge, tipped up by `lift`. The default (`DEFAULT_BLAST_PUSH`) is 1% of the charge's energy, out to 3 m, lift 0.3, provisional until presets are tuned on measured scenes. Speed is capped at `MAX_BLAST_SPEED_MPS` (30 m/s), a named policy cap; non-finite values push nothing.
- **Off:** `Destruction2d::set_blast_push(false)`, for a game that pushes pieces itself, so nothing is pushed twice. It also drops blasts not yet applied. This is a game-code switch. Studio's Play and MCP's `debug_session` always use the preset's push, so explosive hits land the same in both.
- **State:** blasts still waiting are part of the runtime digest (hashed only when there are some, so runs without explosives keep their digests) and of the game save (`PDR1` version 2).
- **Proof:**
  - `tests/blast.rs`, native and wasip1, final digest pinned and identical on both:
    - a charge throws the freed sections outward, and with the push off the same sections barely move;
    - rubble lands clear of the wall only with the push;
    - melee and harmless charges push nothing;
    - a 1e30 J charge stays under the cap;
    - a save with a blast waiting loads and lands the same way;
    - bad blasts in a save are refused and change nothing.
  - Evidence the change is only this impulse: the melee runtime pin (`RUNTIME_DIGEST`) and every dollhouse pin are unchanged. The settled save pin changed only by the version byte and an empty blast count; written as version 1, the same record hashes to the old pin, and the test checks that.
  - The Studio/MCP art test fires a charge in both. Their digests match mid-flight, MCP's capture shows Studio's turned pieces exactly, and Studio's GPU frame turns them the same way. Reversing the shader's rotation fails it.
  - Mutation: a restore that drops waiting blasts fails.
  - Turned pieces save exactly. A turning body's rotation is not always one a spawn can make, so the side-view save stores `DynamicsWorld::savable_angle` and restore spawns at `DynamicsWorld::angle_to_restore`. A loaded game therefore saves back byte for byte, which the solver's compound test checks over 2000 angles and a spinning body.
  - `breaking_wall` in real browsers: the charge site keeps at most 0.7 of its brick (0.63 measured natively). Bricks freed to the right of the charge are pushed into the standing wall and settle in the breach.

**Game saves (`PDR1`):** a running `Destruction2d` saves as one record, `DestructionSave`: the runtime's tick and journal position, then each structure's save diff (`PDS1`) and side-view record (`PDV1`), by ascending structure ID. Version 2 then adds the blasts still waiting: a `u32` count, then per blast its structure `u64`, position `3 x f32` and energy `f32`. Version 1 records still load, with none waiting. Fixed-width little-endian, `u32` length prefixes, bounded by the bytes present.
- **In a game:** `destruction2d::save(res)` gives the record as lowercase hex text. A game stores it in its `engine_save` `WorldSnapshot::state` under `destruction2d::SAVE_KEY` (`"engine.destruction_2d"`). To load, start the same scene, call `destruction2d::start`, then `destruction2d::load(res, text)` before the first tick. Characters collide with the loaded pieces at once.
- **All or nothing:** every structure's diff is applied to a copy and every view record is checked before anything changes. Refusals:
  - `destruction.bad_save`: a runtime that has stepped or been hit, an unknown, repeated or mismatched structure, a waiting blast that is not finite, out of order or on a structure that does not push, a malformed, truncated or trailing record, a version other than 1 or 2, or text that is not lowercase hex;
  - each diff's and view's own codes (`destruction.diff_mismatch`, `destruction.bad_view_save`, `destruction.out_of_range_2d`, ...).
- **What is not saved:** the recent-events list for inspectors, and solver contact caches. A section saved mid-fall continues deterministically but not bit for bit as the unsaved run; settled rubble and standing pieces are exact. Stress cues return with the first analysis after loading, on the next tick, and a sagging joint gives way on the tick it would have.
- **Proof:**
  - `tests/runtime_save.rs`, native and wasip1. A wall saved mid-collapse loads into a fresh world with identical bodies, tick and journal, and saves back to the same bytes. Two loads continue identically and settle like the unsaved game, pinned across targets. A settled ruin reloads exactly. Refusals change nothing. The container layout is written out by hand.
  - Mutations (diff, views or journal digest not restored) fail.
  - The `breaking_wall` test saves mid-blast and loads into a fresh game: every brick is drawn where it was saved, and it lands like the unsaved game.
  - An engine test carries the text through `SaveArchive` bytes.
- **Studio and MCP:** neither has game-save slots for Play sessions, so this is not GUI-only. MCP's `save_archive` reads and edits archives carrying this state like any other game state.

**Not done yet:**
- debris from game bodies (vehicles, boulders) rather than destruction sections; chain reactions through barrels (Phase 3);
- the export gaps listed under "Exported games" below.

### Exported games (2D, hub #2621 and #2625)

Studio's **File → Export game…** and MCP's `scene_export` call the same `preflight_export` and `export_scene`. A scene with at least one `engine.destructible` exports with the **destruction player**, `authored_scene_destruction`. A scene with authored rigid bodies or hinge joints and no destructibles exports with the dynamics player, `authored_scene_dynamics` ([dynamics](dynamics-spike.md#exported-games)); every other scene keeps the plain `authored_scene` player. The destruction player steps authored bodies too, in the same solver, judged by the same check. `player_for_scene` names the choice; `template_for_scene` locates that player. No MCP tool, argument or plan field was added.

- **What it runs:** the plain player's code (`#[path]` to `authored_scene.rs`), plus, with `destruction-2d`:
  - `DynamicsPlugin`, `Destruction2dPlugin` and `DestructionSpritesPlugin`;
  - each destructible stood by `destruction2d::start_from` when the scene is instantiated, before its first fixed tick, as in Studio's Play and MCP's `debug_session`;
  - the preset's 1% blast push.

  The runtime, art crops, push, counts, caps, materials and solver are the engine feature's, unchanged.
- **Cooked structure files travel with the game (#2625):**
  - **In the export:** a destructible may stand from a cooked `*.structure.json` as well as from a recipe. The file is an asset of the export, like a material file: digest-verified, under its project-relative path, enrolled in the game's manifest.
  - **In the game:** the player reads each named file through its asset server (`load_enrolled_bytes`, bounded by `MAX_STRUCTURE_BYTES`), on the web too, before it instantiates the scene. Once the structures stand, it moves the bytes out and the asset server releases its copy.
  - **One check:** `StructureFiles::Carried` stands the structure from those bytes through the same check and runtime as `StructureFiles::Project`, the project folder Studio and MCP read. The checks are the suffix, the cap, parsing and the structure's validation.
- **Art that loads later:** only drawing waits for art. `destruction2d::take_loaded_art` takes a destructible's sprite once its image has loaded, and the player calls it each frame for up to 600 frames. The simulation, and every digest, is the same whenever the art arrives.
- **Not actors:** destructibles are left out of the actors the arrow keys drive and Tab selects.
- **Before (reproduced over stdio):**
  - At `01813dc`, `scene_export` refused any `engine.destructible` ("needs a game-specific engine entry point").
  - At `23c13ef` (#2621), it refused a cooked-file destructible: "Scene entity 1 is destructible from a cooked structure file, which export does not carry yet". This held for Web and Linux, dry run and export alike, with nothing written. The same scene stood in MCP's `debug_session`, 26 pieces intact.
- **Players:**
  - The Web player is found at `player-destruction/` in the SDK, `target/web-dist/authored_scene_destruction`, or `PATINA_WEB_PLAYER_DESTRUCTION`.
  - The native player is found at `player/patina-player-destruction`, the built example, or `PATINA_NATIVE_PLAYER_DESTRUCTION`. Its file name must end in `destruction`.
  - The SDK bundle and `release.yml` package both players.
- **Refusals (nothing written, dry run and export alike):**
  - A destructible the game could not stand. Export first runs the check Studio's inspector, Play and MCP use (`engine_scene::destruction::cooked` on the project) and names the first error:
    - uncooked (`destruction.not_cooked`, the component's defaults);
    - a recipe that does not cook;
    - overloaded at rest (`destruction.overloaded_at_rest`);
    - gravity not along -y (`destruction.not_side_view`), which the 2D side view cannot stand;
    - a structural piece with no shape (`destruction.shapeless_piece`), which no side view can stand;
    - a piece its transform places beyond the side view's 1,000,000 px (`destruction.out_of_range_2d`), a recipe's as well as a file's;
    - a body the 2D solver would refuse (`destruction.solver_refused`): a piece too wide or high for it, or no room for every piece in a world after the destructibles before it in scene ID order, a recipe's as well as a file's;
    - recipe and file both set (`destruction.source_conflict`);
    - no `engine.transform`;
    - for a file: missing (`destruction.structure_missing`), not a cooked structure (`destruction.structure_invalid`), over 64 MiB (`destruction.structure_too_large`), or not a `*.structure.json` inside the project, including a link out of it (`destruction.structure_path`).
  - A cooked file reached through any symlink, even one inside the project. Export reads the bytes it carries with its own reader, which follows no links, then checks those exact bytes again as the game will read them.
  - A destructible scene with the plain player, which would stand unrun; a scene without destructibles with the destruction player.
  - A destructible in a build of export without `engine_sprite`'s `destruction` feature. Studio and patina-mcp enable it; no player does.
- **Cost:**
  - The export's dry run counts the destruction player and any carried structure in `estimated_bytes`.
  - **Ruling (Peter, hub #2625):** no plan field for "destruction on" or a destructible count, and nothing in `warnings`. This keeps the tools/list budget, about 111 bytes; revisit only if budget is honestly freed.
  - **Profiles (hub #2627):**
    - `xtask web-build` with no flag builds Cargo's `dev` profile: opt-level 1, dependencies at 2 (`build_web_example_target` in `tools/xtask/src/main.rs`).
    - `--release` builds `wasm-release`, which inherits `release` with opt-level `"s"`, full LTO, one codegen unit and no strip. It then runs `wasm-opt -Oz` only if `wasm-opt` is on `PATH`.
    - `release.yml` ships the web players from `web-build --release` and the desktop players from `cargo build --release`: opt-level 3, thin LTO, symbols stripped.
    - No workflow installs Binaryen, and Homebase has no `wasm-opt`. So the release figures below are without `wasm-opt`. Whether GitHub's runner image has `wasm-opt` is not checked; if it does, the shipped players are smaller than these.
  - **Sizes:**
    - Measured on Homebase (AMD Ryzen 7 9700X, x86_64 Linux, rustc 1.98.1, `e8f07b4`), with `CARGO_INCREMENTAL=0` and no other overrides.
    - Commands:
      - `cargo run --offline --release -p xtask -- web-build --example <player> --release`;
      - `cargo run --offline -p xtask -- web-build --example <player>`;
      - `cargo build --offline --release -p engine --example <player> --features "<the player's features>"`.
    - Brotli is xtask's own (quality 11, window 22), as before. KB is 1,024 bytes.

    | Build | Plain Wasm | Plain Brotli | Destruction Wasm | Destruction Brotli | Destruction adds | JS (plain / destruction) |
    |---|---|---|---|---|---|---|
    | `web-build` (`dev`) | 14,986,945 B | 2,148.8 KB | 18,811,178 B | 2,750.7 KB | 3,824,233 B raw, 601.9 KB Brotli | 157,092 / 157,098 B |
    | `web-build --release` (`wasm-release`, no `wasm-opt`) | 7,854,381 B | 1,580.3 KB | 9,767,275 B | 2,001.0 KB | 1,912,894 B raw, 420.7 KB Brotli | 156,981 / 157,005 B |
    | `cargo build --release`, desktop player | 15,246,632 B | | 17,797,120 B | | 2,550,488 B | |

    - The `dev` figures given before (14,982,160 and 18,756,899 bytes; 2,147.9 and 2,749.5 KB Brotli) were built with `CARGO_PROFILE_DEV_DEBUG=0`. The off-gate comparison below uses that same setting.
  - **The release players are real (hub #2627):**
    - **Off gate:** the release plain Wasm and the release desktop plain player contain no `engine_destruction` string; the destruction builds contain 30 and 4. `tools/check_destruction_off.sh` passes.
    - **Native:** the release desktop destruction player, carried byte for byte by the `export_verify` `wall` and `cooked` Linux exports, breaks to the same digests as the `dev` build and MCP: `0xf3a52dd6e81add87` and `0x9acde81a0317bdc3` at tick 600. It is repeatable, and settled at 1,200 ticks.
    - **Browser:** the release web players, carried byte for byte by the Web exports, pass `wall.mjs`, `cooked.mjs` and, for the plain player, `painted.mjs`. They pass on WebGPU and WebGL2 with the same pixel counts as the `dev` build.
- **Off gate:** the plain player is unchanged.
  - Rebuilt from `01813dc` and with these changes, its Wasm is the same 14,982,160 bytes. Its JS is byte-identical.
  - The 20 bytes that differ are panic-location line numbers in `authored_scene.rs`, which moved down.
  - With the plain player's features, `cargo tree` shows no `engine_destruction` on native or `wasm32`, and `tools/check_destruction_off.sh` passes.
- **Proof:**
  - `engine_mcp` `a_destructible_scene_exports_with_the_destruction_player_from_studio_and_mcp_alike` (recipe wall, stub players):
    - the MCP dry run is ready and counts the destruction player;
    - MCP's export carries it and not the plain player;
    - with Studio's registry and prefabs, `player_for_scene` picks the destruction player, and the plain one without destructibles;
    - Studio's `export_scene` returns a receipt equal to MCP's, with the same files and sha256, and an equal plan;
    - the stand refusals leave the project's files unchanged.

    Mutation: with the stand check ignored, it fails.
  - `engine_mcp` `a_cooked_structure_file_travels_with_the_export_from_studio_and_mcp_alike` (testdata's dollhouse):
    - the dry run is ready;
    - the export carries `assets/structures/dollhouse.structure.json` byte for byte, enrolled in the manifest;
    - Studio's receipt and plan equal MCP's;
    - every file refusal above is checked in Studio's export and dry run, with a missing file over MCP too, and the project's files are unchanged after them all.

    Mutation: with export not carrying the file, it fails.
  - `engine` destruction tests:
    - `a_carried_structure_file_stands_as_the_project_file_does`: carried bytes stand, break and settle to the same digest and sections as the project file; not carried, it is skipped as `destruction.structure_missing`;
    - `art_that_arrives_after_destruction_starts_is_drawn_without_changing_the_simulation`.
  - `tools/export_verify`, built and exported through MCP, the real players:
    - `wall` (recipe): `--smoke-hit 1,100,90,explosive,60000` with `--smoke-ticks 600` gives `0xf3a52dd6e81add87` (180 intact, 0 falling, 70 rubble).
    - `cooked` (the dollhouse from its carried file): `--smoke-hit 2,230,192,explosive,60000` gives `0x9acde81a0317bdc3` (50 intact, 0 falling, 4 rubble).
    - Each digest is identical on repeat runs and at 1,200 ticks (settled), and equals MCP `debug_session` running the same hit for the same ticks on the project scene.
    - **Browser:** in Chromium (SwiftShader), on WebGPU and on WebGL2, with no GPU errors and no destructible skipped:
      - `wall.mjs`: the wall stands from its own art (5,333 brick, 2,859 mortar pixels) on the slab (3,840 rock pixels);
      - `cooked.mjs`: the house is drawn piece by piece (2,446 plaster, 1,938 timber pixels, where the whole sprite would show about 18,000 plaster).
    - CI's `browser-2d` job runs all of these.
  - `tools/distribution/bundle.py` `verify` (release CI) exports both proofs through the installed SDK's `patina-mcp`, with no player overrides:
    - the Web exports must carry the bundled destruction player byte for byte, and the cooked one its structure file;
    - the desktop exports must break to their pinned digests.

    This was run here against a staged SDK layout, not a release archive.
- **Unproven or not built:**
  - **Breaking in a browser:** now shown by a script hit (next section, hub #2629). Nothing else in an exported game hits a destructible.
  - **Not carried:** game saves of destruction state.
  - **Not tested:**
    - macOS and Windows exports (Linux only here);
    - the size after `wasm-opt -Oz` (no `wasm-opt` here or in the workflows);
    - the release job's bundle verify, which has not run on a tag yet;
    - CI results, which cannot be read from Homebase (no `gh`).

#### Profiling the exported wall

Use a release build of `authored_scene_destruction` and the same wall export as the
download smoke. Run its executable with `--smoke-ticks 600 --smoke-hit 1,100,90,explosive,60000`.
Check destruction tick 600, digest `0xf3a52dd6e81add87`, 180 intact pieces, none
falling and 70 rubble. The smoke deliberately sleeps 5 ms between frames. On a
Linux Ryzen 7 9700X, four uninstrumented runs at the baseline took 3.10 s each,
including startup and sleeps. Median process CPU time divided by 600 was 212 µs.

For a breakdown, locally build with `profiling`, insert `FrameProfiler::default()`
before startup and collect the latest report after each smoke frame. Keep report
serialization and sleep outside the measured frame. The wall ran 590 frames,
with 601 app fixed steps and 600 destruction ticks. Compare per-frame system times separately from
process time per requested tick. The first trace spent 286 µs per frame updating
piece sprites, 94 µs stepping dynamics and 22 µs in the destruction step.

The sprite update now walks the already ordered structure and piece IDs beside
the live sprites. If the keys change or an entity disappears it reconciles the
sets as before. Every frame still reads current crops, poses and sag.

In eight concurrent pairs under build load, the old and new players traded
logical CPUs 3 and 7 each round. Mean `destruction.sprites` time was lower
in every pair, with a median paired reduction of 16.4%. After local builds finished,
all eight further pairs improved too (median paired reduction 15.0%, median
run means 208 to 180 µs). Sequential runs also
showed lower median sprite time (190 to 181 µs unpinned, 391 to 350 µs pinned,
six runs per build in each set). The whole-frame medians moved in opposite
directions in those sets. All runs matched the digest and piece counts above.
This measures one system on Linux. The roughly 23 ms per tick inferred from
the hosted macOS arm64 timeout still needs a profile on that runner.

### Script hits (2D, single-player, hub #2629)

A `.pscript` behavior hits a destructible with one action, registered with the other built-in actions in `BehaviorRegistry::with_patina_defaults`:

```text
do patina.destruction_damage(entity: self, x: 160, y: 168, kind: "explosive", amount: 60000)
```

- **Arguments:** these mirror `debug_session` `op="hit"` and `Destruction2d::hit`: the entity, a world position, a damage kind and an amount.
  - The script language has no fractions, so the position is in whole world pixels and the amount in whole joules.
  - `kind` is `melee`, `bullet`, `explosive`, `impact` or `debris`.
  - The compiler refuses wrong or missing argument types (`PS0`, with the line). Studio, `scene_export` and its dry run all refuse such a script and write nothing.
- **One runtime path:** `engine_destruction_2d::runtime::land_script_hits` takes a script tick's hits in the order the script tick committed them. For each one it checks the arguments and calls the same `Destruction2d::hit` that Studio's Hit in Play and `debug_session` call, with source 0 as theirs.
  - The hit lands on the destruction runtime's current tick, through the same journal, caps, blast push and stand checks.
  - Every outcome is reported. The exported game prints `PATINA_DESTRUCTION_DAMAGE landed …` or `refused …`; Studio's Play logs it and keeps the last 64 in `LivePieRuntime::script_damage`.
- **Bounded:** at most `MAX_SCRIPT_HITS_PER_TICK` (8) hits land per script tick. Later ones are refused with `destruction.too_many_hits`.
- **Refused, changing nothing:**

  | Refusal | Code |
  |---|---|
  | An unknown kind | `destruction.damage_kind_unknown` |
  | A position outside ±2^24 px | `destruction.hit_out_of_range` |
  | An amount outside 0..=2^24 J | `destruction.hit_out_of_range` |
  | An entity with no destructible standing | `destruction.unknown_structure` |
  | No destruction runtime in the session | `destruction.none_standing` |
  | The plain player, built without destruction | `destruction.not_built` (reported for every hit; the plain player has no destruction crate) |
  | A command whose arguments did not arrive typed | `script.damage_arguments` |

  Each refusal carries a path, expected, got and a hint.
- **Who runs scripts:**
  - **Exported game:** native and Web. Scripts run at 20 Hz in `FixedUpdate`, and only in a scene with a Player Spawn; without one the game says "This scene's scripts need a player spawn to talk to". Before this slice, the player read only a script tick's dialogue and dropped its commands and camera cues; it now lands its destructible hits. Since hub #2631 it also plays tweens and reports what it cannot play (`docs/design/SCRIPTING_DESIGN.md` "Scene hosts").
  - **Studio's Play:** lands hits at every script tick: the Play step, Interact and UI actions. Studio built for the web has no destruction runtime, so there each hit is logged as `destruction.not_built` and changes nothing.
  - **MCP:** MCP runs no scene scripts. `debug_session` steps physics and destruction, and `playtest_bot_run` runs registered scenarios. So MCP's part is authoring and exporting the scripted scene, plus `debug_session` `hit` with the same arguments. There is no new MCP tool or argument, which keeps the tools/list budget.
- **Before (reproduced at `cb34ab2`, exported Linux games):**
  - `say` reached the player (`PATINA_DIALOGUE Wall: Stand back!`).
  - `do patina.camera_shake` compiled and did nothing.
  - `do patina.destruction_damage(...)` was refused at export with "PS0103 Unknown action `patina.destruction_damage`".
- **What a script can hit:** a script names only `self` and its event's parameters (such as `player`), so it hits the destructible it is attached to. A lever cannot name a wall elsewhere: the language has no entity references, and adding them is a language change not made here.
- **Proof:**
  - `engine_destruction_2d` `script_hits_land_as_play_and_debug_session_hits_do`: script hits at ticks 30 to 32 give the same journal and digest as direct `hit` calls, pinned at `0x128f57edbcca39e2` on native and `wasm32-wasip1`.
  - `refused_script_hits_change_nothing_and_a_script_tick_lands_at_most_the_cap`: every refusal above leaves the journal and digest unchanged, and a tick of 10 hits lands 8.
  - `engine_editor` `a_script_hit_in_play_lands_as_hit_in_play_does_and_replays_from_the_interaction`:
    - pressing Interact on a scripted wall in Play breaks it to the same digest as Studio's Hit in Play with the same arguments on the same tick;
    - the recorded Play journal holds the interaction and no hit, and `replay::verify` re-runs the script to the same canonical state;
    - a refused kind is reported and changes nothing.
  - `engine_script` `damage` tests: the arguments reach the host in order, and wrong argument types do not compile.
  - `engine_mcp` `a_scene_whose_script_hits_its_destructible_exports_from_studio_and_mcp_alike`:
    - Studio's and MCP's export of the scripted scene are equal, carry the script and pick the destruction player;
    - three badly typed scripts are refused by both, dry run and export, and the project is unchanged.
  - **Mutations:** with `land_script_hits` not calling `hit`, two runtime tests fail. With Studio's Play not landing script hits, the Studio test fails.
  - **Same digest, game and MCP:** `tools/export_verify` `scripthit` (README) is exported through MCP and run in the real native destruction player with `--smoke-ticks 600 --smoke-interact`.
    - The game prints `landed entity=1 at=160,168 kind=explosive amount=60000 tick=2 broke=402`, then `destruction=0x9c1fe4eb35ddb243 destruction_tick=600 intact=126 falling=0 rubble=124`, repeatably.
    - MCP `debug_session` on the same project scene (start, step 2, the same `hit`, step 597) reaches tick 600 with the same digest.
    - Studio's test compares against its own Hit in Play on a test wall, not against this scene's digest.
  - **Browser:** `scripthit.mjs` checks the Web export in Chromium (SwiftShader), with the selected backend asserted, on WebGPU and on WebGL2.
    - Before E, the wall stands whole and nothing is reported.
    - The check presses E, and the game reports exactly one landed hit.
    - After E: the wall's upper half is holed, at least 300 fewer brick and mortar pixels; bricks lie outside its outline; the lower wall beside the player still stands, within 80% of before.
    - Measured here: before, 4,096 upper and 1,408 lower pixels. After, on WebGL2 (ANGLE on SwiftShader) 3,456 upper and 138 outside; on WebGPU (SwiftShader) 3,483 and 152. The lower band stayed at 1,408 on both.
    - CI's `browser-2d` job runs both backends and the native digest. `bundle.py` `verify` runs the native digest from the installed SDK (staged here, not from a tag).
  - **Replay:** Studio's Play journal reproduces script hits, because it re-runs scripts from the recorded interaction. An exported game records no replay. MCP's `debug_session` replay covers its own `hit` ops, not scripts, which it does not run.
  - **Starter replay:** the new action changes the registry's schema hash, which every script artifact hash includes and checkpoints record. So the bundled starter replay was re-recorded with `record_starter_replay`. Only the tick-60 digest and the annotated frame changed; the clean frame is byte-identical.
  - **Cost:** the plain `dev` web player grows by 9,101 bytes (1.0 KB Brotli). This is the action's descriptor and the not-built report; it has no destruction crate, and `tools/check_destruction_off.sh` passes.
- **Not built:**
  - multiplayer or server-validated damage;
  - destruction saves in exports;
  - chain reactions;
  - debris from game bodies;
  - custom damage kinds from scripts;
  - hits on entities other than the script's own.

## Command shapes (Studio and MCP)

Rows marked built exist; the others are planned. They are shared, undoable commands on the scene command bus. Studio panels and MCP tools call the same commands, and each command declares a tier, an inverse, dry-run support and an audit actor. Reflected data goes through the generic reflected tools; domain verbs exist only where an agent needs a verb.

| Shape | Tier | Inverse and notes |
|---|---|---|
| `engine.destructible` component: preset, material, cooked-structure reference (built); network class (planned) | write, via generic reflected tools | Removing the component is the inverse. "Make Destructible" adds it. |
| Cooking, built as the reflected `recipe` field (deterministic) | write, via generic reflected tools | Undo restores the previous recipe. |
| `destruction` `validate` (the issues above, for a structure or a scene), built | read | |
| `destruction` `report` (supports, load paths, weak points, cost, budget use), built | read | |
| `destruction` `preview` (hits on a sandbox copy), built | read | Never dirties the scene. |
| `debug_session` `hit` (typed damage at a fixed tick in an isolated session), built; Studio's "Hit in Play" | execute | Journaled in the rolling replay and Play journal; never dirties the scene. A game-facing `patina.destruction_damage` script action lands through the same `hit` (built for single-player 2D, above); server-validated damage in multiplayer is planned. |
| `destruction_reset` (structure back to cooked state) | destructive | Journaled; the inverse restores the diff. |

## Journal and save diff, model

- **Journal events** are fixed-width and ordered by tick and then sequence:
  - `damage { tick: u64, structure: u64, piece: u32, kind: u16, amount: f32, position: [f32; 3], direction: [f32; 3], source: u64 }`
  - `bond_broken { tick, structure, bond: u32 }`
  - `detached { tick, structure, island: [u32] with a u32 count }`
  - `settled { tick, structure, island, transform }`
  - `reset { tick, structure }`

  Their cost scales with events, not with building size.
- **Network fit:** the journal rides `Lane::GameplayReliable`. Authoritative moving chunks ride `Lane::StateUnreliable` with the existing interest filtering. Settled rubble sends one reliable final record and then nothing. Cosmetic debris is not replicated; the event's seed is enough. There is no second network stack.
- **Save diff and late join**, per damaged structure:
  - a cooked content hash (`u64`), so an intact structure costs a version check;
  - broken bond IDs, sorted, with a `u32` count;
  - detached islands with their settled transforms;
  - the journal tail.

- **Built (`engine_destruction::journal`):**
  - `JournalEvent` covers damage, bond broken, detached and reset. `encode_journal` and `decode_journal` use the fixed-width little-endian form, with the magic `PDJ1`, a version byte and `u32` counts.
  - `SaveDiff` (`PDS1`) holds the structure, the cooked content hash, the sorted broken bonds and the journal position. `Structure::save_diff` and `apply_diff` produce and apply it.
    - **Version 2** (`DIFF_VERSION`) adds the pieces already reported loose (`u32` count, sorted IDs) and the intact bonds' wear (`u32` count; per bond `u32` ID, `f64` damage joules and `f64` strain).
    - **Why loose pieces are saved:** a loaded structure does not report them again, but still reports islands whose analysis was pending.
    - **Why wear is saved:** a sagging joint keeps creeping where it left off.
    - Version 1 bytes still decode, with neither. Version 3 is refused.
    - `apply_diff` checks everything before it changes anything. It refuses other cooked data, unknown bonds or pieces, wear on a bond the diff breaks, and wear at or past what the bond can take (`destruction.bad_wear`).
    - The v2 golden bytes were written independently with Python `struct`; native and `wasm32-wasip1` agree.
  - `StructureDef::content_hash` ignores listing order.
  - Decoding is bounded. Counts are checked against named caps and the bytes left before anything is allocated (a `u32::MAX` count is refused at once), and truncated, trailing, unknown or unsorted data is refused with structured issues.
  - Golden bytes are pinned in `tests/journal.rs`. The journal golden was written independently from this layout with Python `struct`, and it is identical native and on `wasm32-wasip1`.
- **Built (`engine_destruction_2d::save`):** the side-view record `SideViewSave` (`PDV1`, version 1) sits beside each structure's diff.
  - **Contents:** the sections that came loose (sorted pieces, settled or falling, position, rotation, velocity and spin in solver pixels and radians), the sections waiting for a slot in queue order, and the pieces gone. The layout is fixed-width little-endian, with `u32` counts.
  - **Save and restore:** `SideView2d::save(world)` writes it. `SideView2d::restore(world, record)` puts the sections back into a freshly built view of the same cooked structure, after that structure's `apply_diff`.
  - **Refusals:** everything is checked before anything changes (`destruction.bad_view_save`, `destruction.out_of_range_2d`). That covers another structure, unknown or repeated pieces, a view that is not fresh, empty sections, non-finite poses, and more falling sections than the cap. Decoding is bounded and refuses truncated, trailing, oversized and other-version data.
  - **Proof (dollhouse, through the bytes):**
    - A settled ruin saved and loaded into a fresh world is exactly the same ruin: the same bodies, states, collision boxes and change count 300 ticks later.
    - A collapse saved mid-fall, with the loose side shoved to over 20 px/s and spinning, loads with the same states, poses, velocity and spin. Two loads of the same bytes continue identically, and it settles with the same pieces standing and fallen as the unsaved run.
    - The record's golden bytes were written independently with Python `struct`; native and `wasm32-wasip1` agree.
  - **Exactness:** a section restored in mid-fall is not bit for bit the unsaved continuation, because the solver's contact caches are not saved. Rubble poses can differ slightly.
  - `DynamicsWorld::set_angular_velocity` was added to the 2D seam for the spin.
- **Wired since:** a running `Destruction2d` writes and reads these records inside its game-save record (`PDR1`, "Game saves" above), which a game keeps in its `engine_save` state. MCP's `save_archive` reads and edits archives carrying it. Studio's Play and MCP's `debug_session` have no game-save slots. The exported player does not save destruction state ("Exported games").
- **Not built yet:** the 3D `settled` record (it needs the 3D transform seam) and the journal tail with resume-after-ack (it comes with Phase 4 networking).

## Render seam (Antigravity's debris proof, hub #2581)

Antigravity's instanced debris proof is on main in `engine_gpu_3d` (`debris3d.rs`, the `debris_3d` example), merged from the `lean-graphics-first-slice` branch. Nothing uses it yet: the engine's current renderer, Studio and MCP do not draw through it. It takes `DebrisChunkInput3d { key: Option<PieceKey>, class, material_slot: u16, position_world: [f64; 3], rotation_quat: [f32; 4], ... }`, with three classes kept apart (`StructuralPiece`, `SettledRubble`, `CosmeticShard`) and cosmetic shards shed first. These match the plan's debris lifecycle:

- A piece is named by the pair `(StructureId u64, PieceId u32)`, which cannot be packed into one `u64` without loss. The render input carries `PieceKey { structure: u64, piece: u32 }`, matching `engine_destruction::PieceKey` (an earlier proof used a single `stable_piece_id: u64`).
- Cosmetic shards have no stable piece ID (`key: None`). They are seeded from the journal event and are never saved or sent.

## Seams at HEAD, reviewed

- **3D scene:** `engine.transform` has 3D fields (rotation and Z scale), and the camera, mesh, light and linear motion components exist. On main, after Preview 2, Studio and MCP create, open and edit 3D `.scene.json` maps with them, and play one with its camera, lights, meshes and linear motions. A 3D map has no scripts or physics. Studio has an interactive 3D gizmo viewport (`Translate`, `Rotate`, `Scale`, `Local`/`World`, undoable 3D camera) and `.glb` Model Inspector matched over MCP by `viewport.studio`, `viewport.set_camera_3d` and `glb_inspect`. `engine_render`'s `mesh3d` feature renders meshes. Studio uses it to preview a map and to draw it in Play. No exported game does yet. The destruction model is dimension-agnostic and needs none of these to be tested. The 3D runtime needs all of them.
- **Physics:** optional `engine_physics_rapier2d` (rapier2d 0.36.1, enhanced determinism, `solver` feature) is the 2D seam for 2D A. It now has convex polygon colliders, built for 2D A rubble; see [dynamics](dynamics-spike.md#convex-polygon-colliders). Optional `engine_physics_rapier3d` is the 3D boundary for loose pieces ([gates](#3d-rigid-body-gates)). Nothing in the default graph or in any engine feature enables it yet.
- **Networking:** the dedicated server is authoritative, the lanes match the journal and chunk split above, interest filtering exists, and the QUIC, WebTransport and WebSocket transports are shared. Destruction adds events and records, not a transport.
- **Save:** `engine_save::SaveArchive` stores game sections within `MAX_SAVE_BYTES`. The destruction save diff is one such section.

## 3D prerequisites that do not exist yet

These need to exist before any 3D destruction can be played:

- physics in a playing 3D scene (one plays with linear motions only, see [above](#seams-at-head-reviewed)), and 3D scenes in an exported game
- character collision in 3D
- cooked 3D assets (convex colliders and fracture hierarchies)

Phase 0 claims none of these.

## 3D structure view (solver side, built)

`engine_destruction_3d` is a separate optional crate. No engine feature links it yet, and `tools/check_destruction_off.sh` fails if the default engine graph does. `StructureView3d` stands a cooked structure in a `Bodies3d` world (the gated boundary below), the 3D twin of the side view. Structure metres are world metres, `y` up, offset by the view's origin; positions beyond 100,000 m are refused (`destruction.out_of_range_3d`).
- **Intact pieces:** each structural piece is a fixed box, `destruct-{structure}-p{piece}`. Fixed pieces never test contacts with each other.
- **Loose islands:** each `Detached` island comes loose as dynamic sections, `destruct-{structure}-c{first piece}`, each one body with every piece as a box part at its centre-of-mass offset.
- **Big islands:** a body holds at most 64 parts in 3D (256 in 2D). A larger island is cut into touching slabs by `engine_destruction::split_island`: halved along the axis its piece centres spread furthest, ties broken by piece ID, until every section fits. The cut depends only on cooked centres and IDs, so it is the same on every target. The 2D view now uses the same cut; before, an island over 256 pieces failed to spawn.
- **Cap, rubble and refusals:** these are as in 2D. At most the preset's 3D active-body cap move; sections over it wait in journal order and keep their fixed bodies. Sleeping sections become fixed rubble where they lie. A cap of zero removes loose pieces. Refused: shapeless structural pieces, out-of-range positions, and an island applied twice (`destruction.piece_not_intact`). Solver refusals come back as `destruction.solver_refused` with the boundary's code.
- **Render seam:** `chunks()` gives every piece's world pose keyed by `PieceKey` (structure `u64`, piece `u32`), as the render input should carry it (see "Render seam"). Poses are rotated with quaternion products only, never platform trigonometry.
- **Proof:** `tests/view.rs`, native and wasip1, with each final state pinned.
  - A 6 m concrete tower anchored 1 m above the ground stands 120 ticks without an event. A charge at its foot cuts it loose; it falls and settles as rubble on the ground.
  - A 125-piece block coming loose at once falls as sections of at most 64, one at a time under a cap of 1, in journal order, and every piece ends as rubble exactly once.
  - A cap of zero, other structures' events and the refusals are covered.
  - Mutation: without the cut, the big island is refused by the solver and the test fails.
- **Blast push (hub #2612):** the 2D push's semantics in the 3D view.
  - **Turning it on:** the host gives the view the preset's push, `set_blast_push(preset.blast_push())`. The view is built from budgets, not a preset, so it is off until set; `None` turns it off, for games that push pieces themselves, and drops blasts not yet applied. Cosmetic has no push.
  - **Which hits:** `StructureView3d::throw`, called each tick after `apply` with that tick's journal events and the `StructureSet` they came from, takes each Explosive `Damage` on its structure that is followed directly by a `BondBroken` of the same structure and tick (as `StructureSet::damage` returns them) as a waiting blast. Melee, bullet, impact, debris and custom hits never push; a charge that breaks nothing waits for nothing.
  - **When and how hard:** once the set reports the structure settled (`StructureSet::is_settled`, the same test the 2D runtime uses), every falling section holding a piece detached in that tick's events is pushed by every waiting blast, in body-ID order, and the blasts are dropped. Sections still waiting for a slot are not pushed. The speed is `BlastPush::speed_mps` from the section's mass and its centre's distance to the charge, capped at `MAX_BLAST_SPEED_MPS`. The direction is outward from the charge, tipped up by `lift`, straight up from a charge at the centre. Distances use products and square roots only.
  - **Why the set is passed in:** settling is not in the journal. `settle` reports nothing when a structure settles with no islands, so the view cannot tell from events alone when to drop a blast. The host already owns the set; passing it keeps waiting blasts in the view without a 3D runtime.
  - **Refused, changing nothing:** a blast that is not finite or lies outside the world's extent (`destruction.bad_blast`, at `events[i]`), and more than `MAX_PENDING_BLASTS` (64, a policy cap) waiting (`destruction.too_many_blasts`).
  - **Not saved:** the 3D view has no save record yet. Waiting blasts last from a hit to the next settle and will join that record when it exists.
  - **What a wall does with it:** a 4 MJ charge against a 4 m concrete wall frees 18 blocks. Those beside and below the charge are pushed into the standing wall and the ground, and friction stops them in the breach. Those above and in front are thrown up to about 6 m clear. With the push off, every block falls where it stood.
  - **Proof:** `tests/blast.rs`, native and wasip1, the settled ruin pinned and identical on both:
    - every pushed section is thrown away from the charge and back from the face, within the cap; with the push off, the same sections come loose and are not thrown;
    - rubble lands clear of the face only with the push;
    - other kinds never push;
    - a spent blast never pushes what a later hit frees;
    - a 1e30 J charge throws at the cap and no faster;
    - turning the push off drops waiting blasts;
    - bad and too many blasts are refused.
  - The existing tower and block pins are unchanged (the push is off unless set). Mutations fail it: dropping the impulse, never clearing a blast, and applying the impulse twice.
- **Not yet, and the surface it will need:** a 3D `engine.destructible`, which a playing 3D scene does not stand yet. Then a 3D runtime beside `Destruction2d`. Then MCP and Studio:
  - `debug_session` `hit` taking a 3D position;
  - `inspect` counting 3D structures;
  - `capture` drawing `chunks()` through the 3D renderer.
  These should reuse the existing tools' arguments rather than add tools, because the MCP tool list is 3 bytes under its limit (see the [handoff](HANDOFF.md)), so anything added to it must first shorten something. Character collision in 3D and cooked convex fragments come later.

## 3D rigid-body gates

`engine_physics_rapier3d` holds 3D bodies for pieces that have come loose. Callers see Patina types only: string IDs, metres, `[x, y, z, w]` quaternions, `Piece3` made of box or convex-hull parts, and `Refusal { code, path, expected, got, hint }`. No solver handle leaves the crate. The types and their validation are always built. The solver is behind the `solver` feature, and `tools/check_destruction_off.sh` fails if `rapier3d` reaches the default `engine` graph, natively or on wasm32.

**Pinned version.** `rapier3d = "=0.36.1"` with `enhanced-determinism`, the same version as the 2D seam. It brings in parry3d 0.31.1 and glamx 0.3.1, as `Cargo.lock` records.

**Determinism: failed as specified, then fixed in our boundary.**
- **The failure:** the gate scene's native and `wasm32-wasip1` runs first diverged at tick 13, by 1 ulp in one wedge hull's position. By tick 900, 37 sections were asleep natively and 36 on wasip1.
- **The cause:** glamx 0.3.1's analytic 3×3 symmetric eigen solver calls `f32::acos` and `f32::cos`, which use the platform's libm. `enhanced-determinism` routes glam and simba maths through `libm`, but not these calls.
  - parry seeds every convex hull from that solver, so the same points gave different triangles: same vertices, different faces, and so a different centre of mass and inertia.
  - parry also runs it when it adds the mass properties of a body's several colliders.
  - A scene of only boxes and two-part box bodies matched bit for bit, by luck of the inputs.
- **The fix**, in `engine_physics_rapier3d::mass`, using only `+ - * /` and `sqrt` in f64, rounded to f32 once:
  - Our own incremental convex hull for at most 64 points, passed to parry as a convex mesh. With `enhanced-determinism`, parry's maps there are insertion-ordered.
  - Our own mass properties: boxes in closed form, hulls from tetrahedra, multi-part bodies by the parallel-axis rule. The principal frame comes from a cyclic Jacobi solver.
  - Each body has exactly one collider (a compound for multi-part bodies) carrying these explicit mass properties. parry's mass addition then returns them unchanged, and the eigen solver never runs.
  - Flat hulls are refused (`physics3d.flat_hull`): parry accepted four coplanar points.
- **The gate scene** (`examples/common/gate.rs`, shared by the tests and the browser module):
  - 48 loose sections (boxes, wedge and shard hulls, two-part bodies) drop onto a slab beside a wall of 8 touching fixed bricks, with pushes every 120 ticks, for 900 ticks.
  - Every input is exact data: seeded integers, and quaternions normalized by `sqrt`, with no `sin` or `cos`.
  - It is pinned in `tests/gate.rs` as the last digest, the trail of every 30th tick's digest, 229 contact starts and 41 sections asleep.
- **Results:**
  - Native x86_64 and `wasm32-wasip1` under Wasmtime match the pin, and their per-tick digests are identical on all 900 ticks.
  - Real browsers match it (final digest, every-30th-tick trail, contact starts, sleepers) through `tools/physics3d_gate/browser.mjs`, which reads the pin from the test file: Chromium 159, Firefox 159 and WebKit 27.2 (Playwright, Homebase), each in 120 to 130 ms for the whole run. CI runs it in Chromium.
  - Mutation checks: with parry's own hull and mass, wasip1 diverges. With a wrong pin, the browser harness fails.
- **Other checks:**
  - The fixed bricks never report contacts with each other, and never move.
  - Every section ends on the slab, none through it.
  - An impulse gives velocity impulse ÷ mass.
  - Bad IDs, poses, parts, masses, frictions, flat hulls, duplicates and impulses on fixed bodies are refused with a code and path, and change nothing.
  - Hull and mass properties are checked against closed forms (`tests/mass.rs`).
- **Not covered:** aarch64 and other native hosts are not measured. Joints, CCD, ray casts and kinematic bodies are not part of the boundary yet. The rule for new code: any shape or mass the solver would compute through its own eigen path is computed here instead.

**Wasm size.** `python3 tools/physics3d_gate/size.py` builds the gate module (rapier3d, parry3d, the boundary, the scene, std and alloc) for `wasm32-unknown-unknown` with the `wasm-release` profile. Brotli uses quality 11, window 22. Binaryen was unavailable.

| Gate module | Wasm bytes | Brotli bytes |
| --- | ---: | ---: |
| Names kept | 2,120,381 | 563,662 |
| Stripped | 1,519,814 | 453,495 |

Even counted in full on top of the 2D depot with dynamics (1,351,379 Brotli bytes), that is 1,804,874 bytes, inside the 5,000,000-byte export budget. A game already carries std and alloc, so the real addition is smaller. The script fails if the sum exceeds the budget.

**MCP and Studio.** The boundary is a library seam with no editor capability yet: a 3D scene plays without physics, so no host drives it yet (see [3D prerequisites](#3d-prerequisites-that-do-not-exist-yet)). It gets MCP and Studio exposure with the 3D destruction view that spawns into it, through the same `debug_session` and Play paths as 2D.

