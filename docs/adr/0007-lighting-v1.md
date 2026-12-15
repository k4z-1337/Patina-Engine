# ADR-0007: Lighting v1 — Light Model, Proxy Shadows, Lit World2d, and a Light-Driven Day/Night Rig

- **Status:** Accepted (T-136; engine program owner gate, decisions D1-D14). Delivered in milestones (table below). L1, the first, lands the data types, the gating, the extract, the counters and the CPU-mirror module, with **no pass, shader or pixel change**.
  - Amends ADR-0006 §3 (shadows) and §8 (lights), and ADR-0002 §4 (3D path). See "Amendments".
  - Builds on ADR-0008 §1-§3 (lighting space, light directions, oblique projection) and §4-§5 (world clock, `Environment`).
- **Date:** 2026-12-04

## Context

ADR-0006 shadows are flipped, sheared sprite silhouettes. They are not the light projection of any volume, so in 3/4 pixel art they detach from their objects, point the same way for a tree and a house, and cannot be received by sprites. Games built on `engine_render` need a real lighting system:
- shadows cast from 3D extents that stand on each object's foot, so they stay attached;
- one light model for sprites, tiles and, later, meshes;
- day and night driven by lights rather than by colour LUTs alone;
- WebGL2 safety, pixel-art integrity (banded light, binary visibility, whole-texel evaluation);
- and an `Off` path that stays byte-identical to today.

A float32 CPU reference implementation of the whole model was built and approved before any engine code (milestone L0). The engine copies its decisions exactly; game data (rigs, calibration, proxy tables, light presets) stays in the game.

## Decisions

### 1. Space and units
- Lighting space is the ADR-0008 (X, Y, H) contract: a point is drawn at (X, Y − H). Directions are unit vectors toward the light. `engine_render` re-exports `light_direction`, `from_shadow_screen_angle`, `shadow_offset_per_height` and `shadow_ground_point` from `engine_core::world_space`; it never re-implements them.
- Proxy parts, emissive rects, light heights and radii are world px (1x logical art px), independent of texture texel density.
- Rig terms (`DirectionalLight::color`, `SkyLight`, `LightReference`) are **linear** RGB `Vec3`s and may exceed 1 (a calibrated sky usually does).
- Light-source colours (`PointLight2d`, `SpotLight`, the `SpriteEmissive` tint) stay sRGB `Color`s. Consumers round them to bytes and decode them through the exact sRGB table; the extract keeps the authored `Color`.
- Intensities are ratios. Games normally scale their rig so the reference up-facing ground has luma 1.
- The shadow direction d and the light vector L are **inputs** to every decision: the GPU and the CPU mirror read the same `f32` values, so differences between routes that compute them never move a decision.

### 2. Light model
Per receiver art texel, with P = (X, Y, H), normal N and own part (§5):
```
vis_k  = Ground: zq_k(Q) > base_height + bias        ? 0 : 1
         Card:   zq_k(Q) > H + bias && id_k(Q) != own ? 0 : 1
         Proxy:  zq_k(Q) > max(H, t_exit_k) + bias   ? 0 : 1
v_k    = max(vis_k, readability_floor)                       // directional term only
ao_t   = ao.strength * AO(floor(P.xy)) * Band_ao(max(0, 1 - H / ao.reach))
E_env  = Σ_k C_k I_k v_k Band_s(wrap(N·L_k)) + Sky(N) * (1 - ao_t)
E      = E_env + Σ_j g C_j I_j light_band(|P_j - P|, r_j, b_j) cone_j Band_s(wrap(N·l_j))
E_ref  = Sky_ref(N_ref) + C_ref I_ref Band_s(wrap(N_ref·L_ref))   // N_ref = N (Relative) or up (Absolute)
ratio  = min(E / (E_ref * exposure), max_gain)                     // Unlit: 1
lin    = a * max(ratio, e)                                         // untinted emissive or none
lin    = a * ratio * (1 - e_t) + G_t * luma709(a) * tint_u * e_t   // tinted emissive, e_t = clamp(e, 0, 1)
out    = passthrough ? albedo bytes : encode_srgb(lin)
```
- Wrap factor w: `LightingSettings::wrap` for every receiver without a `LightProxy` (ground tiles, `Ground`- and `Card`-mode sprites) and for the reference rig's up-facing ground ratio; proxy receivers use `LightProxy::wrap`.
- `wrap(x) = clamp((x + w)/(1 + w), 0, 1)`; `Band_s(x) = ceil(x·s)/s` with `s = sun_bands`; `light_band` is the existing PostLights quantiser on the 3D distance; `Sky(N) = mix(bounce, sky, 0.5 + 0.5·N.h) × intensity`.
- `cone_j = 1` for `PointLight2d`; for `SpotLight` (unit axis `axis_j`, light-to-receiver unit vector `-l_j`), cones with `outer_deg <= 0` or non-finite angles drop at extract, `outer_deg` clamps to `(0°, 180°]` and `inner_deg` to `[0°, outer_deg]`, evaluating a hard step `((-l_j)·axis_j >= cos_outer) ? 1 : 0` when `cos_inner <= cos_outer + 1e-5` and **unbanded** cubic Hermite `smoothstep` `t^2·(3 - 2·t)` (`t = clamp(((-l_j)·axis_j - cos_outer)/(cos_inner - cos_outer), 0, 1)`) otherwise (see [ADR-0010](0010-phase2-3d-pipeline.md) §3.3).
- Shading normal: `normalize(mix(N_base, N_part, normal_strength))` on texels whose camera ray hits a part; card-fallback texels keep `N_base` (up for Ground, (0, 0.6, 0.8) for cards).
- Emissive: e = `SpriteEmissive::strength` × g inside the rects, with g the global light scale `LookSettings::lights.intensity` (the ADR-0006 `LightSettings`, not the new `LightingSettings`). Without a tint the ratio floor applies; with a tint the texel mixes toward `emissive_tint_gain × luma709(a) × tint_u` (unit-luma linear tint). With g = 0 both are the identity.
- **Structural passthrough.** The painted bytes pass through when `rig_is_reference` (the rig equals `LightReference` bit for bit and exposure is 1), the surface is Relative, every raw vis is 1, ao_t = 0, no point or spot light reaches P, and the emissive rule allows it (untinted e ≤ 1, tinted e = 0). The shader never tests `ratio == 1` after a division.
- Point and spot lights are unshadowed in v1. `LightGlow` marks lights whose source is itself visible; only they get a post-grade halo in `Lit`.

### 3. Proxies
- `LightProxy { parts: Arc<[ProxyPart]>, casts, wrap, normal_strength, alpha_cutoff, texel_scale, receiver_mask }` with at most `MAX_PROXY_PARTS = 8` parts, enforced by `LightProxy::validate` (invalid proxies are dropped at extract, counted in `invalid_proxies` and warned about once; once the passes land, such a sprite is lit as a card).
- Six convex shapes in pivot-relative world px: `Box`, `Gable` (walls and roof as one part, ridge along Y or X), elliptic `Cylinder`, unclipped `Ellipsoid`, `Capsule` (flat sole, round top) and `Silhouette` (a thin slab, always carved).
- Each `ProxyPart` has `carve` (the sprite's alpha gates it while casting), `casts` (`false` = receiver-only: reconstruction and exit sets only) and `exit_group: Option<ExitGroup>`.
- `ReceiverMask { image, group }`: an image of the sprite image's size whose **red** channel byte > 127 marks texels that reconstruct on `group`'s parts first. Masks are greyscale or R8 (R = G = B), so the red byte equals the luma the reference thresholds; a coloured mask is undefined. `group` must hold some but not all of the proxy's parts (`ProxyError::BadReceiverMask`): otherwise one side of the mask has no parts, which the reference leaves undefined.
- `LightGroup(u32)` is a **standalone component**, so a card sprite without a proxy can share an occluder id with its other half. It is an opaque key: each frame the engine maps the keys present, together with per-instance ids of sprites without one, to dense 16-bit map ids (0 = no occluder, 0xFFFF = meshes).
- The lighting passes (L3-L5) apply `flip_x` and the transform scale divided by `texel_scale`, so one proxy serves 1x and HD art. `SpriteEmissive` rects use the same frame and carry their own `texel_scale` (keep it equal to the proxy's).
- Attachment: every casting proxy has a ground-touching part whose front edge lies on the foot line, so its shadow touches the object by construction. Bare `ShadowCaster`s get an implicit slab plus a feet ellipsoid (L3).

### 4. Casting
- One occlusion map per shadowed directional light: an `Rgba8Unorm` target holding zmax as 16 bits (1/16 px steps, `zq = clamp(floor(z·16 + 0.5), 0, 65535)/16`) and a 16-bit group id, one texel per world px on the art grid, world-snapped, covering the asymmetric region the visible receivers can read.
- One conservative quad per casting part (its AABB swept along d). Per texel, the light ray meets the part in [t0, t1] and covers the texel iff t1 ≥ max(t0, 0). Uncarved parts write t1; carved parts write the largest of 8 chord-midpoint samples that is opaque in the sprite.
- On equal zmax the earlier part keeps the texel and its id (strict `>` update; parts are drawn in the mirror's order).
- Bias 15/32 px: the quantised ground test `zq > bias` is then exactly `zmax ≥ 15/32`.
- `ProxyMask` (Low) writes the same per-part test in binary form into the existing R8 screen mask with `Max`; contacts are max-combined; the ADR-0006 resolve is unchanged.
- The engine checks `max_texture_dimension_2d` and raises the frame's effective elevation if a map would exceed it (counted in `LookFrameStats`).

### 5. Receiving and self-shadowing
- Ground: P at the texel centre, H = `base_height`, N up.
- Proxy sprites: the camera ray from the texel centre is cast against the parts (≤ 8, receiver-only included); the largest t1 with t1 ≥ max(t0, 0) wins, ties keep the earlier part. With a receiver mask, inside texels try the mask group first and then all parts; outside texels try the other parts only. Misses fall back to the card (H = max(0, plane_y − sy)).
- Own-part exit: a texel on part i is shadowed iff `zq(Q) > max(H, t_exit) + bias`, with t_exit the largest exit over every part of i's exit group, measured on the light ray through the **centre of the map texel** the receiver reads.
- Card texels: shadowed iff `zq(Q) > H + bias` and the map id is not the sprite's own.

### 6. Contact (sky) occlusion
- Ground-touching casting parts draw a footprint ellipse into the R8 mask through the ADR-0006 contact pipeline (Pillow-exact rows). The ellipse shape is owned by `ShadowSettings::contact_pad_x / contact_height / contact_offset_y` in every tier; `AoSettings` holds only `reach` (7.75 px, off the integer grid), `strength` (0.5) and `bands` (2). The contact maths is integer (width `round(x1 − x0) + pad`, half to even; left `floor(foot + x0) − pad / 2`), so the three settings must be whole numbers, and the height at least 2 because Pillow draws nothing for a 1×1 ellipse (`lighting::cpu::contact::ContactGeometry::from_shadow_settings`).
- AO darkens the sky term only.

### 7. Tiers and gating
- `LightingTier { Off, ProxyMask, Lit }`. `LightingSettings::tier(quality)`: `Off` unless `enabled`; Low → `ProxyMask`; Medium and High → `Lit`; then `min(mode_cap)`. `ActiveLook::resolve` passes the GPU quality, already capped by `gl_quality_cap` on GL and browser WebGPU.
- `ActiveLook` gains `lighting` and `silhouettes`. `shadows` keeps its meaning "build the R8 mask", so caster extraction runs in every tier.
- Extract-time callers resolve with `backend: None` (no GL cap), like the caster gate. `ExtractedLighting` stores no tier; every consumer resolves its own with its backend. `LookFrameStats::lighting` is filled only when the render-time tier is not `Off`.

| `ActiveLook` field | `Off` | `ProxyMask` | `Lit` | lands |
|---|---|---|---|---|
| `lighting` | `Off` | `ProxyMask` | `Lit` | L1 |
| `silhouettes` | `= shadows` | L1: `= shadows`; target `false` | L1: `= shadows`; target `false` | L3, with `ShadowPass` honouring it |
| `shadows` | as ADR-0006 | L1: as ADR-0006; target `true` | L1: as ADR-0006; target `true` (contacts-only mask feeding AO) | L3 / L5 |
| `lights` | as ADR-0006 | as ADR-0006 | L1: as ADR-0006; target: `PostLights` draws only `LightGlow` halos | L6 |
| `needs_post_target()` | as ADR-0006 | as ADR-0006 | target: only for glow lights or other post effects | L6 |
| grade, sway, palette cycle, bloom, fog, vignette, `force_post_target` | as ADR-0006 | as ADR-0006 | as ADR-0006 | — |

Each target value lands together with the pass that consumes it, so in L1 every configuration, including `enabled = true`, records today's passes.

### 8. Pass plan
- `RenderPhase::ORDERED` is unchanged.
- `Opaque3d` records only light-space prepasses (occlusion maps; mesh casters from L10). Meshes are drawn inside `World2d` after the ground batches, with depth test and write.
- `World2d` gets lit pipelines (`sprite_lit`, `sprite_lit_palette`, `sprite_lit_ground`) next to today's; `prepare_split`, the existing pipelines and the 64 B `SpriteInstance` are untouched (a separate 32 B lit instance stream is added).
- `LightingAndGrade` keeps the LUT code; a grade-bypass variant lets lamp-dominated texels partly skip the LUT (`light_grade_bypass`).
- `PostLights` draws only `LightGlow` halos in `Lit`.

### 9. Day/night
- The game drives `DirectionalLight`s, `SkyLight` and the lamp scale every frame from the ADR-0008 clock; the engine picks the shadow casters (the brightest one on Low/Medium, two on High) and hands over between them while both are near zero.
- `shadow_step_deg` (default 1°) quantises the shadow direction; reduced motion freezes it per period.
- `min_shadow_elevation_deg` (default 50°) is the only bound on shadow length: |d| ≤ cot 50° = 0.839. Shadows are never truncated.
- `exposure` divides the ratio; the game's rule is its own (the reference model uses the maximum channel of the unshadowed ground ratio).
- The colour LUT first becomes a re-based interim grade, then tone-only.

### 10. Exactness and the CPU mirror
- Decisions (part coverage, carve samples, zmax rounding and comparison, band, light-band and AO-band ceilings, sRGB encode thresholds) follow the reference's operation order. The CPU mirror (`engine_render::lighting::cpu`) is exact IEEE `f32` in that order: no fused multiply-add, explicit left-to-right sums from a `+0` accumulator, values the reference computes in `f64` rounded once at the same points, numpy-compatible `min`/`max` and rounding (half-to-even where the reference uses it). The GPU follows the same order but may contract to FMA, and WGSL/GLSL ES division is only accurate to 2.5 ULP; the tie band (below) and the structural passthrough (§2) absorb this.
- sRGB tables are exact: `decode[i] = f32(srgb_to_linear(i/255))` and 255 thresholds `f32(srgb_to_linear((i + 0.5)/255))`, computed in `f64` and rounded once; encode counts the thresholds ≤ v.
- **Chain of trust:** reference → CPU mirror → GPU.
  - Reference → mirror (L1, on generic numeric fixtures with synthetic art): equal on every texel, ties included (visibility per light, own part, H, output bytes, lamp share, tie codes), with tie texels at most 0.1% of each run. `lighting_cpu_mirror_matches_reference_fixtures` asserts exactly this: zero tie-band mismatches and zero tie-code differences. A residual reference quirk, if ever found, is listed per texel with its reason, never covered by a blanket band.
  - The reference is bit-defined only for sprite receivers with at least two texels: numpy's single-row (N = 1) matmul in `shade` and `e_ref` does not sum left to right, so a one-texel receiver whose normal has three non-zero components can differ in its last bit. The fixture exporter refuses one-texel receivers.
  - L1 result: bit-exact on every texel of the three fixture cases at the four reference rigs (occlusion maps, ProxyMask masks, ground and sprite receivers: outside the tie band every value including normals and decision margins; on tie texels the decision code, bytes, lamp share, H and tie code), on 67k part-interval rays covering every shape variant and ray family, and on the 32 connectivity cases. The fixtures (`crates/engine_render/tests/fixtures/lighting_l1`, README) hold numbers, generic names and synthetic art only, with the reference and exporter hashes in every header.
  - Signed zeros follow the reference: sums and dot products start from `+0`, as numpy's reductions and matmuls do (an all-`−0` row sums to `+0`); plane constants of zero are `+0`, as the reference's negated **integer** table values are (a float-typed `0.0` would negate to `−0`; the exporter refuses one); `np_max`/`np_min` return the second operand on equal values.
  - Mirror → GPU (L3-L5): equal outside the tie band; tie-band texels ≤ 0.1% and at most one decision step apart.
- **Tie band** (GPU vs mirror). A texel is a tie when: the ground depth margin |zmax − bias| < 2^-10 px; the sprite depth margin |zq − threshold| < 2^-10 px (plus the zmax rounding margin within one step); the decision flips when the map's sample points move by ±2^-10 px in x or y; Q or the AO row lies within 2^-10 px of a texel edge and the neighbour decides differently; a band, light-band or AO-band argument is within 2^-12 steps of a ceiling; the linear value is within 2^-12 threshold spacings of an encode threshold; **reconstruction ties**: the camera-ray part or hit changes when the texel centre moves by ±2^-10 px; **map ties**: a perturbed map differs in zq or id. The last two are additions to the approved scope.
- Data stays off decision edges (e.g. AO reach 7.75 px, half-pixel-free part extents where possible).

### 11. WebGL2
- Uniform buffers and per-instance vertex streams only; `Rgba8Unorm`, `R8Unorm`, `Depth16Unorm` (render-only) and `Rgba32Float` read with `textureLoad`; no storage buffers, compute, `textureStore`, float targets or comparison sampling in v1.
- `LightingUniform` ≤ 16 KiB, ≤ 32 lights in one per-instance mask, fixed 8-step part loops.
- The GLSL ES 3.00 builtin deny-list (`findLSB`, `findMSB`, `bitCount`, `bitfieldExtract`, `bitfieldInsert`) joins shader validation; a headless-browser WebGL2 compile smoke runs from L4.

### 12. Off is unchanged
- No `LookSettings`, `LookQuality::Off`, `lighting.enabled = false` or `mode_cap = Off`: `extract_lighting` removes its resource and returns without a query or an allocation; `extract_sprites` removes `ExtractedLitSprites`; no lighting GPU object exists.
- Lighting components move entities between ECS archetypes, which reorders extraction; every consumer is order-independent (the sprite sort key is total, the shadow mask uses `Max`, `PostLights` adds into a unorm target).
- Pinned by `lighting_disabled_with_proxies_present_is_byte_identical` (native and GL) and by the existing ADR-0006 off pins.

### 13. Game-agnostic
- The rig, its calibration, period anchors, light presets, proxy tables and per-class `normal_strength` are game data. Engine defaults are generic reference values.

### 14. Public API and corrections to the approved scope
- Three existing structs gain public fields: `LookSettings::lighting`, `ActiveLook::{lighting, silhouettes}` and `LookFrameStats::lighting`. They are not `#[non_exhaustive]`, so a full struct literal or an exhaustive destructuring outside the engine needs the new fields; `..Default::default()` call sites compile unchanged. `LookFrame` is crate-private. No function signature changes.
- `LightProxy::parts` is `Arc<[ProxyPart]>` (no new dependency); the part cap is enforced by `validate`.
- `LightGroup` is a component, not a `LightProxy` field.
- Two cases the reference leaves undefined are rejected rather than given a mirror-only meaning: a receiver mask whose group holds no part or every part (`ProxyError::BadReceiverMask`), and a contact height below 2 (Pillow draws nothing for a 1×1 ellipse, which `shadow::pillow_ellipse_rows` fills).
- `LightingSettings` has no `normal_strength` (no receiver would read it: card texels keep `N_base` and proxies carry their own); `AoSettings` has no `pad` (§6).
- `LightHeight`, `LightGlow` and `SpotLight` are `#[non_exhaustive]` with constructors, so later fields (for example a softer falloff) are additive. `PointLight2d` gains no field; new light behaviour goes on side components.
- **Lamp snapping** (settled in L6): the reference snaps lamp centres with `floor(v + 0.5)` on X, Y and H. The engine snaps X and Y like sprite origins (whole scene texels) and H to whole world px; the reference rule is the zoom = density = 1 case.
- `LightingSettings::default_point_height` (16 world px) is provisional until L6; small lights should author a `LightHeight` of at most half their radius.
- **Ground-level lamps** (settled in L6): a lamp at H = 0 makes N·l = 0 on every ground texel in its reach, and with wrap 0.5 and 3 bands that lands on a band edge (f32 gives 1.0000001 steps), so the whole reach disk is a tie and its band depends on GPU division rounding. L6 either requires a positive height (for example at least 0.5 world px) or exempts ground-level lamps from the tie budget explicitly; one H = 0 lamp joins the GPU parity fixtures.

## Amendments
- **ADR-0006 §3.** The R8 mask keeps its meaning: `ActiveLook::shadows` = build the mask, so caster extraction runs in every tier. Silhouettes become optional (`ActiveLook::silhouettes`). `ProxyMask` fills the mask from proxy occluders, implicit slabs and contacts, with the same resolve. `Lit` uses a contacts-only mask that feeds AO, with no split or resolve: every receiver is lit per texel. `Lit`'s light-space depth is its own render-only `Depth16`, so scene depth stays reserved.
- **ADR-0006 §8.** In `Lit`, `PostLights` draws only `LightGlow` halos. Surface light from `PointLight2d` + `LightHeight` and from `SpotLight` comes from `World2d`; centres snap as in §14.
- **ADR-0006 §8 below `Lit` (spot glows).** Below `Lit`, `PostLights` also draws `SpotLight`s, as additive glows on the ground; exported games use this tier. Each art texel is taken as ground (`H = 0`). It receives the light's radial band at its lighting-space distance from the light's centre (placed by `LightHeight`, or by the spot's own height with the `Screen` anchor), times the cone falloff of §1. No normal, sky, bounce, readability floor or shadow takes part, so this is a glow, not `Lit` shading. Cones are dropped or clamped as in §1. A point light's glow is unchanged (`engine_render::light_glow` is the CPU mirror). `Lit` handles spots as before.
- **ADR-0002 §4.** `Opaque3d` records only light-space prepasses (occlusion maps; mesh casters from L10). Meshes are drawn inside `World2d` after the ground batches, with depth test and write, because sprite pipelines never depth-test. Sprites with a proxy (`SpriteSpace::World3d`) write their reconstructed depth with `SceneView::oblique_depth`. `RenderPhase::ORDERED` is unchanged.

### L2: proxy sidecar v1 and the fit tool (L2a, part 1)
Source: the L2a addendum to the approved scope (art-inbox `lighting_v1/L2/L2a_ADDENDUM.md`). Part 2 (L2a-2) adds the fit templates, the exit-group proposer, the baked-light estimator, overlays and the L2 milestone row.

- **Home.** A tools crate, `tools/proxy_fit` (package `patina_proxy_fit`, binary `patina-proxy-fit`). No engine crate changes: the sidecar schema lives in the tool crate, so `engine_render`'s dependency set, and every game's `--locked` lock that records it, stay as they are. The library does no file I/O and builds for `wasm32`.
- **Runtime home.** The game loads the sidecar and spawns `LightProxy` (beside `ShadowCaster`) until L9 moves the loader into `engine_scene` as a descriptor.
- **Sidecar v1** (`<kit>.lighting.json`): `{version: 1, units: "world_px", source?: {file, sha256}, objects: {name: object}}`. Every struct rejects unknown fields; objects are sorted. Numbers are `f64` in JSON and are cast once to `f32` for `LightProxy`.
  - Object fields: `image` (relative to the art root) and `image_sha256` (checked fail-closed), `crop_to_bbox`, `kit_name`, `pivot_px`, `class` (`building`, `tree`, `bush`, `small_prop`, `post`, `character`, `flat`), `fit` (`auto`, `reviewed`, `override`), `reviewed`, `casts`, `receiver` (`proxy` or `ground`), `light_group` (joins split sprites; absent = per instance), `wrap`, `normal_strength`, `alpha_cutoff`, `texel_scale`, `proxy`, `emissive_rects`, `emissive_strength`, `emissive_tint`, `lights`, `proposed_lights` (review data, never lit), `receiver_mask` (`{group, rule, path}`, the path relative to the sidecar), `art_rows`, `attachment_exception`, `screenfit` (derived by `check --write-report`, never read back) and `notes`.
  - Parts use the r2 encoding, type-tagged: `box`, `gable`, `cylinder`, `ellipsoid`, `capsule` and `silhouette` (r2's `slab`, always carved), with `carve` (default false), `casts` (default true), `exit_group` and `role` (free text, never read). At most 8 parts: the tool checks its own cap before `LightProxy::validate()`.
  - Exit-group names map to `ExitGroup(k)` in first-appearance order within the object; the receiver mask's group is one of those names.
  - A light holds only `kind`, `pos` (the `LightHeight` anchor), `glow` and `note`. Colour, radius, intensity and bands come from the game's preset table (`{kind: {color, radius, intensity, bands}}`, game data); a v1 light carrying them fails to parse.
- **`import-r2`** turns the L0 r2 table into v1 losslessly: kept fields round-trip to the same JSON value; derived fields are recomputed and must equal r2 (`pivot_px` by the pivot rule, `contact` from the casting ground parts, `screenfit_pass` from the screen-fit report); and these fields are dropped:
  - top level: `version` (becomes 1 plus `source`), `conventions` (prose, carried by this ADR) and `scene_map` (L0 scene data);
  - object: `scene_ref`, `group` (L0's per-instance `LightGroup` id, the engine's default), `contact` and `screenfit_pass` (both derived);
  - light: `color`, `intensity`, `radius` and `bands`, each asserted equal to the preset of its kind first, and `preset` (a citation).

  Images resolve through `kit_index.json` by `kit_name`, or `--extra name=path:sha256`. `art_rows` and `attachment_exception` come from the L0 screen-fit report or a rows file; a building without rows is an input error.
- **Pivot and registration.** The 1x pivot is `((x0 + x1 + 1) div 2, y1)` of the `alpha > 8` bbox (exclusive right and bottom), after `crop_to_bbox` (the `alpha > 0` bbox, as Pillow's `getbbox`); `check` requires it to equal `pivot_px`. HD art never derives its own pivot: it is the 1x `foot_anchor` divided by `texel_scale`. The screen sample of texel (c, r) is `((c + ½)·s − px·s, (r + ½)·s − py·s)` world px (`s = texel_scale`), exactly L0's at s = 1; edge and row thresholds are world px.
- **Screen fit** (L0 `screen_fit`; scope §4.2). Projected with (X, Y − H): `a` = opaque art (`alpha > 8`); `U` and `Cr` = the raw camera-ray coverage (`t1 ≥ max(t0, 0)`, the L1 CPU mirror's closed forms) of the uncarved and the carved parts, receiver-only parts included.
  - (i) The bbox of `U ∪ (Cr ∧ a)` is within ±2 world px of the opaque bbox on every edge.
  - (ii) `U ∧ ¬a` is at most 1 % of the opaque px; it applies iff some part is uncarved.
  - (iii) `a ∧ ¬(U ∪ Cr)` is at most 10 % of the opaque px, on **every** caster and with raw coverage (alpha-gating the carved parts here would change nothing: `a ∧ ¬(U ∪ (Cr ∧ a)) = a ∧ ¬(U ∪ Cr)`). The report field is `art_px_covered_by_no_part`.
  - **Attachment.** Ground fronts in `f64` over the casting parts: box `max.y` if `min.h ≤ 0`; silhouette `plane_y` if `h0 ≤ 0`; gable `y1`; cylinder `cy + ry` if `h0 ≤ 0`; capsule `cy + r` if `h0 ≤ 0`; ellipsoid none if `cz − rz > 0`, else `cy + ry·√max(0, 1 − (cz/rz)²)`. It passes iff a front exists, `|max front| ≤ 0.5` and the raw coverage's exclusive bottom row is at or above the foot row. A non-empty `attachment_exception` excuses only the 0.5 tolerance (and is echoed); a part projecting below the foot is never excused.
  - (iv) Buildings: the author's `art_rows` (`wall_base`, `eave`, `apex`, `back_ridge`; row boundaries in image texels, row r between pixel rows r − 1 and r) against L0 `gable_rows` of the object's first gable in `f64`: axis Y `py + y1`, `py + y1 − eave`, `py + y1 − ridge`, `py + y0 − ridge`; axis X the same wall base and eave, and apex = back ridge = `py + cy − ridge`. Each within ±2. The tool never measures rows from the art. For an axis-X gable with `(ridge − eave)/half < 1` the back eave projects above the ridge line; (iv) keeps L0's definition and (i) catches the bbox.
  - An object passes iff (i), (ii), (iii), attachment and, for buildings, (iv) pass. The report keeps L0's keys and rounding (`fraction` to 5 decimals, `max_front_y` to 3, rows to 2; half to even on the exact binary value), so `check --expect` compares it with an L0 `screenfit.json` key for key (fractions within 1e-5, `max_front_y` within 5e-4; `sun_attachment_option_a`, prose and `limit` constants skipped).
- **Row helper** `fit_building(rows, wall_cols, axis, ridge_h)`: `x0 = c0 − px`, `x1 = c1 + 1 − px` for the outer wall columns `c0..=c1`; `y1 = wall_base − py`; `eave = wall_base − eave_row`. Axis Y: `ridge = wall_base − apex`, `depth = (wall_base − back_ridge) − ridge` (the scope's formula), `y0 = y1 − depth`. Axis X needs apex = back ridge and the authored `ridge_h`: `half = (wall_base − back_ridge) − ridge_h`, `y0 = y1 − 2·half`. Errors: no depth, eave above ridge. Overhangs and steps stay authored parts.
- **Receiver masks.** Rule grammar: `rule := term ("and" term)*`, `term := operand op operand` with at least one channel, `operand := alpha | R | G | B | 0..255`, `op := > | >= | < | <= | ==`, on integer bytes (L0's willow: `alpha > 8 and R >= G and R < 180`). A mask image read back must be greyscale (L/R8, or R = G = B; a coloured mask is rejected), the sprite's size, and `byte > 127` must equal the rule on every texel.
- **`patina-proxy-fit`.** `check SIDECAR --art-root DIR [--presets] [--expect] [--report] [--write-report]` and `import-r2 --r2 --kit-index [--art-root] [--extra]... --presets (--screenfit | --rows) --out`. Exit 0 = pass; 1 = a check failed (screen fit, attachment, the part cap, `validate()`, a coloured or mismatched mask, the pivot, a derived field, a preset, an `--expect` difference), reports still written; 2 = input error (usage, I/O, sha256, schema, missing rows or gable).
- **SHA-256.** The tool hand-rolls FIPS 180-4 (the lock has no `sha2`; the engine's test helper is test-only), pinned by the NIST vectors. Image digests fail closed; decoded pixels are pinned as `sha256(u32le w ‖ u32le h ‖ RGBA)`, never encoded PNG bytes.
- **Fixtures and the L0 cross-check.** The L2 exporter (art-inbox `lighting_v1/L2/ref/export_l2_fixtures.py`, run on the L0 machine under `python -I`) imports the reference read-only and writes generic fixtures (`tools/proxy_fit/tests/fixtures/l2`, README): L1's synthetic proxies on screen-fit art with authored rows, eight near misses (bbox 2 and 3 px off, eave 12 rows high, front 1 px back with and without an exception, 1 px below the foot with an exception, a carved overhang, an outside count between 1 % of the opaque px and 1 % of the bbox area) and an odd x0 + x1 object. Gate 7 runs `import-r2` and `check --expect` on the 18 L0 objects (17 kit images by `kit_name` and sha256, the traveller from `L2/inputs/scale_char.png`) and must reproduce L0's `screenfit.json` exactly.
- **Corrections to the approved scope** (addendum §6):
  - The linden neck is **147**: width is the opaque span, and the neck is the canopy's bottom row boundary (0-based); the scope's "148" is the 1-based first trunk row.
  - The receiver-mask test compares with the reference rule on boundary bytes, not with L1 `objects.plf` masks (those are patterns); template tests are rule properties without `f32`-bit claims.
  - The scope's `proxy_scale_is_density_independent` stays open for L2b (spawn) or L3 (GPU); the tool's own test is `fit_is_density_independent` (L2a-2).
  - The L0 cross-check has 18 objects; the GPU rerun has 18 binaries; the Keepkin gate equals its 9a824a5 baseline.
  - The exporter runs under `python -I` with numpy 2.5.4; the numpy probes and the reference's 18/18 re-derivation are the guard, not a version pin.

## Consequences
- **Positive:** shadows are projections of volumes that stand on each object's foot, so they attach, follow the light and fall on sprites; one equation lights sprites, tiles and meshes; day and night come from lights; the reference rig reproduces the painted art byte for byte; every decision is mirrored on the CPU and checked texel by texel.
- **Negative / trade-offs:** two shadow paths coexist until the silhouette path is retired (after L7b); exit groups, receiver masks and proxies are data that must be authored and reviewed; the per-fragment cost grows with part count (measured at L8); tie-band accounting is needed for every GPU golden; the extract-time tier ignores the GL cap, so on a capped GL device lighting data may be extracted (CPU only) for a frame that renders a lower tier.

## Milestones

| Milestone | Lands |
|---|---|
| L0 | Float32 reference implementation, approved stills and metrics (outside the engine). |
| **L1** | This ADR; settings, components, proxies, gating, `extract_lighting`, `ExtractedLitSprites`, counters, P0 re-exports; the float32 CPU mirror with generic fixture tests. No pass, shader or pixel change. |
| L2 | Proxy fit tool (templates, screen-fit check, exit groups, receiver masks); game proxy data. |
| L3 | `ProxyMask` (`fs_proxy_mask` with carving into the R8 mask), proxy-sized contacts, implicit slabs; `ShadowPass` honours `silhouettes`; connectivity on the GPU. |
| L4 | Occlusion map pass (`light_occlusion.wgsl`: height + id map, shared `Depth16`, per-part quads, carving), world-snapped asymmetric region, culling, group ids, max-dimension check; browser WebGL2 smoke. |
| L5 | Lit `World2d` pipelines; receiver masks; emissive; GPU = mirror goldens at D = 1, 2, 3. |
| L6 | Lit point and spot lights, glow-only `PostLights`, lamp snapping, softer pools. |
| L7a / L7b | Day/night rig, re-based then tone-only LUTs, grade bypass. |
| L8 | Performance probes and fallbacks. |
| L9 | Editor descriptors and gizmos; silhouette retirement. |
| L10 | Meshes on the oblique projection (Absolute mode). |
| L11 | Optional deferred High tier and spot-light shadows. |
