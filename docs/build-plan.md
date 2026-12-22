# Patina build order and acceptance

18 December 2026. This is the plan for future work. [Status](../STATUS.md)
records the evidence, [the handoff](HANDOFF.md) tracks current work and
[the changelog](../CHANGELOG.md) separates releases from development.

## Current priority

The automated 2D work is complete. Matthew deferred playthroughs, visual
approval, physical checks and the network soak. Keep these results open
until tested. Implement storage in the order in `docs/storage-plan.md`.
Begin with the current formats and release fixtures, then prove migration,
authoring, spatial storage, cooking, loading and export in sequence.
3D map editing is on main. Playing and exporting 3D maps is next.

## What closes the 2D gate

Start with an empty project. An agent must be able to make a small game,
play it to its ending, break it deliberately, find the first failure, repair
it and prove the fix in CI. A person also plays the game and decides whether
it is enjoyable. Record which builds a person actually played.

Use the same commands in Studio, MCP, scripts, the CLI and tests. Keep one
writer per area, with up to four people or agents working concurrently,
including the integrator. Decide shared APIs first. Keep each change small,
test the integrated revision, and fix any red build before further integration.
Apply [the repository rules](../AGENTS.md) to every slice. Each handoff names
the responsible lanes, exact commit, tests, hosted results, visual evidence
and hardware limits. Check the README before each push.

### 1. Restore green builds and prove playable isometric maps

1. Verify [CI](../.github/workflows/ci.yml), [browser rendering](../.github/workflows/browser-2d.yml),
   [frame budgets](../.github/workflows/performance-2d.yml) and
   [desktop downloads](../.github/workflows/release.yml) on the same pushed
   revision. Record the Windows test result and all three extracted bundles.
2. Persist top-down or diamond projection through the shared scene schema.
   Test a [reviewed upgrade](project-upgrades.md), ordinary saves of old maps,
   unknown keys, future versions and unsupported values. Preserve the
   independent view controls and undo history.
3. Use one projection in Studio Edit, Play, the clean game frame, and the
   native and web players. Test tile corners, imported offsets, Aseprite,
   actor feet, tall props, depth crossings, light and particle placement.
   Refuse unsupported combinations at export with a repair.
4. Test keyboard and controller directions, logical collision, follow and
   clamping, camera shake, near and distant picking, and round trips across
   screen, world and tile coordinates. Discover, set, read, place, pick and
   export through MCP. Inspect real images and movement from a small playable
   map in Studio, a native export and both browser backends. Identify WebGPU
   and WebGL2 explicitly.

### 2. Make the play and repair loop work headlessly

Use the [play and repair design](play-and-repair.md) for shared scene identity,
revision, checkpoints, ticks and evidence limits. Reuse the [shared host](../crates/engine_mcp/src/embed.rs),
[replay](crash-replay.md) and [playtest runner](../crates/engine_playtest/src/lib.rs).

| Area | Work and acceptance |
| --- | --- |
| Observe | A single call returns the rendered image, camera, live entities, errors and checkpoint at the same tick. Bound crops, strips and encoded size. Repeat a named scene, seed and checkpoint without a GUI and match the visible actor to its state. |
| Play | Execute start, ending, save, close, reopen and restart. Keep seed, input and state hashes. Step through a failure, bisect a known regression, identify the breaking change and replay the same inputs after repair. |
| Discover and diagnose | Start with about ten workflow tools, count them, search for specialists on demand and bound results. Match docs and skills to the running build. Seed unreachable goals, bad input and excess cost. Return a stable code, offender, expected values, alternatives, specific repair and mutation status. |
| Change safely | Show semantic entity and property differences for a known edit. Apply a named atomic transaction and roll back on a failing check. Use existing revisions and leases to prove a second writer gets a conflict without losing edits. Exercise import, validation, build, play, image capture and budgets in headless CI. |

A manifest must lead each asset through provenance, style, palette, pivot,
contact sheet and an in-game check. Per-scene budgets must name the offending
system. Use the existing [frame probes](frame-budgets.md) and extend their
coverage to authored games.

### 3. Finish recipes and example games

- Build platformer and top-down combat recipes, then inventory, dialogue and
  boss encounters. Each needs public commands and executable checkpoints from
  the start through an ending and across a save and reopen in CI.
- Finish small games including an isometric RPG. Let creators find examples by
  the systems they demonstrate. Use the existing templates and script runtime.
- Run the empty-project acceptance journey above. Keep the failed evidence,
  the reported fix, the repaired replay and the headless CI result together.
  Record play feedback separately.

### 4. Review visuals, movement and cost

Run these reviews alongside steps 2 and 3 where the files are independent.

- **Art direction.** Define palette tokens, silhouettes, outline weights,
  lighting presets, examples and counterexamples. Review the same deterministic
  scene in greybox, albedo, lighting and final views. A person approves the
  reference images. Record provenance and reject unedited generated art.
- **Lighting.** Check linear HDR, exposure, tone mapping, restrained bloom,
  grade presets and UI compositing after grading. Agree on a sun direction
  and the normal, mask and emissive conventions. Inspect contact shadows,
  parallax contrast, fog, ambient particles and palette or gradient controls.
- **Response and import.** Test hit-stop, camera impulses, flashes, trails,
  squash and stretch, and animation events. Check atlases, padding, mipmaps,
  BC and ASTC support, KTX2 choices and color spaces on the selected adapter.
- **Review evidence.** Keep reference, new image and diff with GPU timings.
  Describe defects by location. Check for mixed styles, conflicting baked
  highlights or shadows, floating objects, noisy silhouettes, generic colored
  glow or crystals, mismatched fonts, sliding feet, excess gloss or emission,
  crowded frames and competing effects. Watch camera moves, shadow edges,
  shimmer, LOD transitions and isometric crossings in motion.

The 60 Hz target is 16.67 ms. Report the worst frame, CPU and GPU pass costs,
draws, overdraw and residency with device, driver, backend, resolution and
sample count. Identify missing counters and estimates explicitly. Test
integrated GPUs, web and RTX 5080-class hardware. Try dynamic render scale
and fewer shadow casters first on smaller devices. Preserve silhouettes,
palette, contact and motion feedback. Use extra capacity for density or fewer
artifacts. Label offscreen results and software adapters.

### 5. Collect release evidence

| Check | Evidence required |
| --- | --- |
| Network | Run the [bounded private soak](netem-soak.md) only after green pushed main and fresh approval for the exact revision and plan. Record both reconnect milestones for every outage, teardown and any blocker. |
| Preview 2 | Prepare reversible candidate notes after playable isometric passes on main. Keep the four held changes out. Scope physical benchmark results to the tested build. Matthew makes the final tag and publication decision. |
| Download | Repeat [bundle checks](../tools/distribution/README.md) on the final revision for Windows, macOS and Linux. Verify the uploaded archives, checksums, extraction, recorded play and web export. Desktop export currently needs the matching host OS. |
| Physical tests | Record a real network with separate machines, physical Safari, controller and screen-reader checks or name each gap and the device run needed. Hosted checks alone cannot establish these results. |

Give the reviewer a checklist with links to every result, remaining blockers,
the README and handoff, and the exact parked M7 starting point. Record any
later physical results separately from the automated checks.

## Follow-on 2D work

These items remain after acceptance. Take them in order when assigned.

1. Export cutscene timelines, cover the remaining allowlist one component at
   a time and support point and spot illumination beyond glow. Keep precise
   refusals until supported. Finish input remapping including controller and
   versioned migration coverage. Verify the same game in Play and both exports.
2. Build authored multiplayer on [the networking foundation](networking.md).
   Test prediction, dedicated deployment and a small finished game with two
   real clients over the internet. Record loss and latency. Any additional
   soak requires its own approval.
3. Extend per-pass profiling, readable frame capture and worst-frame diagnosis.
   Reproduce a slow frame and a crash with local reports. Keep collection
   explicit and local. Test versioned tutorials built from the recipes.
4. Produce all three desktop packages from one host and smoke-test each on
   its OS. Prepare signing, notarization and Steam deployment. Matthew handles
   credentials, certificates, store setup and publication.
5. Add visual scripting after recipes, then shader and effects graphs,
   deterministic procedural rules, a behavior-tree editor, timeline cinematics,
   versioned content packs and addressables, and basic modelling and CSG.
   Any generated assets follow the manifest and art review process. Prove
   each extension through a public recipe, checkpoint and supported export or
   documented refusal.
6. Evaluate native mobile with touch and real device budgets after desktop
   distribution. Retain the existing 2D destruction implementation. Consider
   cloth, soft bodies, motion matching and real-time indirect lighting only
   with a later approved 3D scope and proof.

## Conditional 3D sequence

M7 and 3D map editing are on main. What remains of step 1 is playing and exporting
a 3D map, with its image and frame-cost comparison. Reuse the 2D authoring and
evidence loop. See [the milestone details](../TODO.md) for M8 and M9.

1. **Author first.** Report the preserved state. Combine M7 native resolution,
   MSAA, 2D overlay, LUT and bloom with viewport orbit, pan, zoom, gizmos,
   picking and snapping. Add reflected scenes and prefabs with migrations.
   Build a scene through MCP, edit it in Studio and compare Play with native
   and web exports, images and frame costs.
2. **Compare renderers.** Measure the unwired GPU prototypes against the
   integrated path on identical scenes and devices, including web and discrete
   hardware. Compare the worst frame, passes, draws, residency and images.
   Review the table before porting winners or cutting code. Maintain one renderer.
3. **M8.** Prove weather on surfaces and precipitation with clear, rain and
   snow captures, motion and timings.
4. **M9.** Add upright cards, skeletal skinning and streamed, bundled `.glb`
   assets. Then prove state machines, blending, root motion, IK and retargeting
   with idle, walk, run and jump on two rigs. Inspect transitions and foot slip.
5. **Motion and navigation.** Evaluate existing Rapier3D groundwork first.
   Prove a character controller on steps and slopes, queries, stacks, joints,
   ragdolls, navmesh paths and avoidance.
6. **World scale.** Test terrain, foliage scatter, LOD and HLOD, culling,
   instancing, compression, streaming, cooking and capability tiers. Include
   water where needed. Measure residency and inspect transitions in motion.
7. **Appearance and audio.** Cover particles, trails, decals and spatial sound.
   Choose probes, baked light or IBL. Review a stylized PBR reference scene
   with ramped diffuse, rim light, simple albedo, coherent sky, fog and grade,
   stable cascades, contact shadows, restrained AO and consistent texel density.
   Select antialiasing by style. Temporal methods need motion vectors.
8. **Finish a game.** Carry UI, cutscenes and remappable controls into 3D,
   scope fracture to gameplay, finish a third-person recipe and repeat the
   entire empty-project journey. Reuse networking for a small multiplayer
   game with real-internet evidence.
9. **Distribute.** Extend profiling, local crash reports and docs. Repeat
   three-OS downloads, checksums and smoke tests with the same signing, store
   and release approvals.

## Deferred work

Console and XR require SDK access and certification. Defer marketplace work
until there are users and large-world or MMO scale until a small multiplayer
game ships. Exclude film-scale virtual geometry and lighting, HDR ray tracing,
digital humans, motion capture, virtual production, cinematic destruction,
hundreds of individual MCP tools, a second renderer, and hex or 2.5D expansion
of diamond maps. Defer full modelling software until games ship in both
dimensions and Matthew approves a separate research plan. Licensing and any
paid services remain his decisions.
