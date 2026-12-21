# Patina storage plan

**Implementation plan · 18 December 2026 · [source baseline `6b58cd84`][baseline]**

[Implementation order](#implementation-order) · [Acceptance evidence](#acceptance-evidence) · [Current formats](project-upgrades.md)

[Authoring](#authoring-contract) · [Migrations](#migrations-and-recovery) · [Spatial storage](#spatial-storage) · [Cooked games](#cooked-games) · [Saves](#saves-come-later) · [Commands](#commands-and-tools)

The formats below are settled. The file layouts, limits, interfaces and
rollout are proposals for review. Preview 2 and the source baseline still
export loose game files. This plan changes no reader, writer, dependency
or download.

Matthew cleared storage work to begin on 18 December. The remaining
[2D checks](2d-acceptance.md) are deferred and still unverified. Finish
the storage integration before starting 3D. Keep SQLite saves in a later,
separately directed project.

| Data | Decision | What a creator works with |
| --- | --- | --- |
| Projects, maps, prefabs and authored metadata | A strict JSONC profile | Reviewable text, stable string IDs, comments, inheritance and patches |
| Settings and configuration | TOML 1.0 | Typed, versioned settings with per-key edits |
| Large tile layers | JSONC manifest and one binary sidecar per occupied chunk | Small text diffs and bounded spatial reads in Studio and games |
| Shipped content | Verified FlatBuffers payloads inside indexed packs, zstd per chunk | A player and the packs its game needs |
| Local progress, later | SQLite per game profile | Slots, migration and portable transfer through the existing save interface |

**First deliverable.** The [compatibility baseline](storage-baseline.md)
records original project bytes, reader and writer paths, command checks,
startup observations and export receipts. Keep the existing default
writer and player until each replacement has a verified reader,
migration and rollback path.

## Where the work starts

| Current behavior | Constraint for the change |
| --- | --- |
| [Scene documents][document] keep components as JSON values and tile data as ordered sparse chunks. The [reader][numbers] reparses decimal tokens to preserve exact numbers. | Keep source tokens through validation, upgrade, editing, history and save. Preserve integer identity and the bits of typed floating-point values. |
| The [upgrade registry][formats] consumes JSON values and produces text. The [filesystem transaction][upgrade-fs] checks reviewed plans, keeps originals and can recover an interrupted upgrade. | Extend its inputs and outputs to cover source spans, binary files, creation and retirement. Keep owners in charge of adjacent steps. |
| [Desktop preferences][settings] rewrite a map of JSON-encoded strings in `settings.json`. Browsers use origin-local keys. WASI can refuse persistence. | Inventory each registered value and preserve opaque values before switching stores. A malformed file must never become an empty replacement. |
| [Studio][panel] and [MCP][mcp-session] use [one exporter][export]. It flattens prefabs, embeds script source, builds a scene payload, checks source hashes, stages files and verifies an existing destination before reuse. | Replace the payload and copy stages. Preserve validation, binding to the reviewed inputs, atomic publication, relocation and refusal to overwrite changed files. |
| [The player][player] reads `assets/scene.json`. [AssetManifest][assets] resolves logical paths and lists groups. [Browser PNG loading][browser-png] has its own fetch path. | Put all reads, including optional sidecars and browser image decode, behind a single content source. A list of names alone cannot load an archive. |
| [Atlas][atlas], [sprite][sprite-cook] and [destruction][destruction-cook] cookers already derive runtime data. The [`.patina` release bundle][transfer] is a separate ZIP transport. | Reuse domain cookers. Preserve the delivery ZIP, SDK and their existing checksums as separate outer layers. |

### Why these boundaries matter

A lossless JSONC syntax tree can project onto today's registered JSON
values. Existing JSON is valid input. Comments and original token spelling
cannot survive a round trip through `serde_json::Value` alone. The
[JSONC draft][jsonc] makes trailing commas optional. Patina explicitly
accepts them and excludes other JSON5 extensions. This preserves direct
text editing. RON would require a different bridge to the editor's
generic values. Permissive JSON5 would allow multiple spellings for
the same keys and numbers across tools. Neither change helps preserve
the source during edits.

[TOML 1.0][toml] suits named settings and typed values. It has no native
null and its interoperable integer range is signed 64-bit. Specify the
mapping in the registry. Keep the arbitrary nested values of reflected
project components in JSONC.

FlatBuffers provides a schema for each runtime type and [rules for evolving
tables][evolution]. A small outer index supports large offsets and selective
loading. No bincode payloads. Keep application-owned binary layouts limited
to dense sidecars and the pack container.

## Authoring contract

### Read, edit and format

1. Keep the current project-relative names for the first migration. This
   avoids breaking references, discovery, autosaves and third-party paths.
   Use the registered file kind and version to choose the reader. Publish
   JSONC file associations for Patina-owned patterns. Third-party JSON,
   script syntax, API envelopes, JSON schemas and receipts keep their
   existing grammars.
2. Parse UTF-8 JSON with quoted keys, `//` and non-nested `/* ... */`
   comments, and one optional trailing comma in each nonempty object or
   array. Reject duplicate keys, invalid escapes, unquoted names, single
   quotes, nonfinite numbers and implicit type coercions. Diagnose the
   file, span, key path, expected type, actual value and repair. An older
   strict-JSON version still requires strict JSON on disk.
3. Keep source bytes, tokens, comments, a stable node map and the typed
   projection together. Decode from the original number spans. Preserve
   unknown subtrees and their comments. Normal Save patches touched nodes
   only. A no-op save is byte-identical. If removing a node would orphan a
   comment, show the proposed attachment in the diff and require a decision
   when ambiguous. Keep raw-byte fingerprints distinct from semantic hashes.
4. For new files and explicit format operations use UTF-8, LF, two spaces,
   a final newline, fixed schema order then sorted extension keys, and no
   emitted trailing commas. Preserve ordered arrays. Canonicalize known
   numbers with type-aware round trips. Do not round unknown numbers.
   Attach comments to their fields through reordering. A second format
   must produce zero edits.
5. Keep a document's own version, IDs, inheritance and explicit overrides.
   Elide only known fields equal to their versioned defaults when absence
   has the same meaning. Pin the old default in a migration if it changes.
   Preserve false, zero, empty, null, absent and reset as distinct cases
   wherever the registered type distinguishes them.

[Studio's map tracker][document] currently fingerprints a reserialized
map when it can parse one. A [lent MCP session][mcp-session] uses that
tracker. Standalone MCP compares the original bytes. Require the original
byte baseline in both hosts for Save, format, autosave and recovery. If
a collaborator changed only a comment, keep both versions and refuse
a stale write. Reapplying edits to the latest tokens needs a new preview.

### Stable references and composition

Preserve existing prefab keys and the [command bus][bus] decimal entity
IDs. Encode an old numeric entity `1` as `"1"` everywhere it is referenced,
including counters and overrides where appropriate. Round-trip through
checked `u64`, never JavaScript numbers. Validate the record against its map
key. Use a versioned namespace and stored allocator for new document,
asset and layer IDs. Assign missing IDs once in deterministic order in
the reviewed migration. Persist them across renames and moves. Reuse the
recorded allocations on redo. Reject collisions and ambiguous references.

Resolve a single `extends` parent by stable ID. Validate the dependency
graph first, report missing parents and full cycle paths, and enforce
named limits on depth, edges and total expanded bytes. Resolve parents
before children. Apply ordered, typed patches to stable IDs and field
paths, then materialize defaults and validate the effective document.
Replace arrays as a unit unless their elements have registered IDs.

| Child intent | Stored change | What happens when the parent changes |
| --- | --- | --- |
| Inherit the parent's speed | No local operation | The new parent value flows through |
| Pin speed to the current default | An explicit set with that value | The child keeps that speed |
| Use the schema's default | Reset the inherited field | The versioned default wins |
| Remove an optional component | A tombstone for the component ID | It stays absent until the override is removed |

Expose the raw patch, effective value and origin in Studio and MCP. Editing
a child adds a local override. Editing the base is a separate command with
an impact preview. Keep the hierarchy editable, flatten once for Play and
cook, and reject an unresolved override before either runs. Verify that
undo, reconnect and reopening preserve the same identities and origins.

### Settings

Move engine and project configuration to versioned TOML 1.0. Separate
project-owned options from machine-local choices. Keep the game's public
settings API. Use a typed table per registered namespace. Encode wider
unsigned values as validated decimal strings, represent optional absence
by omission and explicit null by a registered tagged value where needed.
Keep unknown legacy values verbatim in a namespaced compatibility table
until their owner can decode them. Reject normalization collisions.
Preserve comments and versioned defaults as for JSONC.

The [current store][settings] and [accessibility preferences][prefs]
provide the first migration cases. On desktop, preview `settings.json`
to `settings.toml` with a recoverable backup. On web, stage a versioned
value beside the old keys, validate it and switch a generation pointer
only if the baseline is unchanged. Preserve the old generation on quota,
write or parse failure. Serialize competing writers or refuse a conflict.
Keep the WASI no-store error explicit. Do not invent a settings file for
a Studio value that exists only in memory.

Project settings belong to the project transaction below. Desktop user
preferences and browser origin storage each need a separate reviewed
transaction, grant, backup and restore path. A project upgrade must
never reach outside its root to rewrite a user's preferences.

## Migrations and recovery

Use [the eight registered formats](project-upgrades.md#versions-in-this-source-revision)
as the inventory. The following numbers are proposed adjacent steps against
the baseline. Refresh them against the merge base before each slice.

| Owner and input | Proposed next step | Required fixture |
| --- | --- | --- |
| [Project manifest][scene-upgrade] v1 | 1 → 2 declares the authoring profile and stable document identities | Legacy manifest, missing manifest, Preview 2 template |
| [Map and prefab][scene-upgrade] v4 and v3 | Map 4 → 5 and prefab 3 → 4 convert references, definitions and overrides together | Numeric IDs above 2⁵³, both projection modes, inherited filter target |
| Map v5 with inline tiles | 5 → 6 adds layer storage descriptors and v1 sidecars | Exactly 4,096 cells, the first larger grid and negative seams |
| [Sprite recipe and import settings][sprite-upgrade], lighting, material and audio metadata, all v1 | Each owner registers 1 → 2 when adopting the new text profile | Per-kind legacy version key, missing key behavior, opaque extensions |
| Existing preferences | A settings owner registers the unversioned layout as 0 → 1 | Real desktop values and a browser origin snapshot, including unknown keys |
| New binary objects | Start sidecars, pack, catalog and each payload schema at 1 | A frozen first-version example of each before a second version ships |

**Version policy.** Use `format_version: u32` in every new durable format,
including manifests, chunks, payloads and saves. Use separate payload and
container versions. The owner reads legacy `schema_version` or `version`
with its current missing-key rules. Keep an equal legacy discriminator
where older software needs it to refuse a newer file. A conflict or a
preexisting extension using a reserved key blocks conversion. Test that
older readers refuse before writing, even when the new file is valid plain
JSON. A future version anywhere blocks the operation and leaves bytes intact.

Keep scripts and existing `*.structure.json` inputs readable. They currently
lack an authoring version. Version the cooked representation separately.
A later change to those source formats requires a registered legacy step,
fixture and tests first. Preserve the separate version domains of saves,
recordings, protocols and delivery manifests.

### One reviewed transaction

- **Inspect.** Extend [`engine_upgrade::Format`][formats] with owner-provided
  decoding, source-preserving edits and typed output files. Retain the
  JSON adapter for unchanged formats. Keep the orchestrator generic.
  Detect versions before interpreting new fields. Run pure adjacent steps
  in memory, preserve unknown keys and validate each result. Retain the
  original file until reviewed apply. Ordinary Save keeps the destination
  schema or reports `upgrade_required`.
- **Preview.** Reuse [`project_upgrade`][upgrade-mcp] and the same report in
  Studio. Include the complete dependency and output set, versions, byte
  and semantic diffs, old and proposed hashes, files created or retired,
  storage requirements and decisions. Bind `plan_id` to the exact source
  bytes, absent paths, chosen options and migration versions. A concurrent
  comment-only save must invalidate apply.
- **Apply.** Acquire the writer lease. Reject unsaved drafts and stale plans.
  Stage and verify every file, including sidecars, relative to the approved
  root. Back up every original and record expected absence for new paths.
  Publish under the [upgrade journal][upgrade-fs] with readers excluded,
  dependencies before manifests. Recover the journal before opening any
  mixed generation. A set of independent renames alone is insufficient.
- **Recover.** On failure restore only files still matching the transaction's
  output hashes, remove its creations and preserve unrelated edits. Report
  conflicts with repair instructions. Validate the backup before restore.
  Prove idempotence after successful apply by reopening and inspecting
  again for zero edits. After restore, compare every original byte and
  absence. With unchanged inputs and options, inspection must offer the
  original plan again with the same ID. Exercise interrupted apply and
  restore, damaged backups and competing saves. Apply the same multi-file
  guarantees to ordinary chunk saves, undo, redo, autosave and recovery.

Add immutable release inputs with provenance under `testdata/upgrade/<release>/`.
Keep constructed edge cases separate. Start with [Preview 1][preview-one]
and add genuine Preview 2 bytes from the verified archives when implementing.
Never regenerate legacy inputs with the new writer. Every new durable
meaning ships its version bump, adjacent owner step, fixture and tests
in the same change. Document an impossible conversion as a named blocking
decision. Rust API evolution gets separate deprecation and changelog notes.

## Spatial storage

Keep the [existing 16 × 16 grid][document], signed coordinates, Euclidean
division and row-major `i32` cell values. An absent chunk is entirely zero.
A missing **declared file** is an error. Preserve grid size, pixel offset,
layer kind, bounds, legend and unknown metadata. Keep [terrain IDs][terrain]
authoritative and rebuild derived graphics, collision and navigation from
the same edits.

**Choose storage per layer.** Take the smallest rectangle containing both
the declared bounds, if present, and all occupied chunks. [Paint][paint]
can reach beyond the declared bounds. Never drop a painted cell. Empty
layers without bounds need no storage. Up to 4,096 cells may stay inline.
Apply the threshold once per layer.

Use checked `i64` endpoints for `i32` cells and `u64` width and height.
A full span in both axes covers 2⁶⁴ cells. The test
`w != 0 && h > 4096 / w` selects sidecars without multiplication.
For larger or widely separated data, list occupied chunks only. Check
byte budgets before allocation. Replace the saturating capacity and
narrowing in `extract_dense_grid` before using it on growing layers.
Stream bounded windows to dense consumers. Keep navigation and collision
limits visible.

The [Preview 2 Firefly Crossing map][crossing], a v3 file, is 131,515 bytes. Ground
and Decor each span sixteen 256-cell chunks, exactly 4,096 cells.
Collision spans four, or 1,024. Use a copy for the following two checks.

1. Upgrade through v4 and v5 to v6 with inline data. In one session paint a
   Ground cell beyond the envelope, preview conversion and save. Undo
   and save again. Compare the original v6 inline bytes and verify only
   the new sidecars disappeared. Redo and resave the converted layer.
2. Open each saved state in a fresh session and compare cells and
   dependency hashes. Restore the upgrade backup to the exact v3 input
   in a separate untouched upgrade trial. No cold open relies on undo
   history. Require explicit review to compact a layer after erasing.

### Proposed v1 chunk layout

Keep one JSONC descriptor per occupied coordinate with layer ID,
`(cx, cy)`, relative path, bounds, codec, byte lengths, content digest
and dependencies. Sort by signed row then column. Use little-endian
fields in the sidecar. Hash the version, layer ID, coordinate, dimensions
and decoded cells in row order. Track the exact file bytes separately.
Use stable paths derived from validated IDs and signed coordinates.
Acquire locks for the descriptor and affected chunks together. Merge
independent edits by coordinate and expected hash. Conflicting edits
to the same cells require review.

| Part | Encoding and checks |
| --- | --- |
| Header | Magic, `format_version u32`, flags and codec, layer binding, signed `i32` coordinates, `u32` dimensions, palette count and bit width, `u64` stored and decoded byte lengths. Bind the header back to the descriptor. |
| Palette | Write zero first for empty, then distinct nonzero `i32` values in ascending signed order. Reject duplicate values, noncanonical order and palettes over 257 entries. |
| Indices | Use the minimum bit width for the palette. Pack row-major, low bit first, padding high bits with zero. Reject invalid indices, padding, extra bytes and inconsistent cell counts. Omit an all-zero chunk. |
| Body | Store raw bytes or one independent [LZ4 frame][lz4] with bounded output. Pin the encoder profile. Use raw bytes when compression doesn't save space. Verify the declared lengths and content hash before exposing cells. |

With zero and two other values in the palette, 256 × 2 bits
takes 64 bytes. Three `i32` entries add 12 bytes. These 76 bytes exclude
the header and optional compression. Include a new maximum-palette case
with 256 different nonzero values and one reserved zero, requiring nine
bits per index. Treat sparse runs or delta encodings as a separately
versioned optimization only if measured wins justify them.

Load the visible window and a bounded halo in the editor. Pin dirty and
undo-referenced chunks until safe to evict. A brush crossing a seam stages
both sides and any derived neighbours. Use [the same transaction][bus]
for Studio and MCP. Validate navigation and collision before publication.
On failure restore both the old cells and derived state. For simulation,
schedule required regions by stable IDs and fixed ticks. Pause advancement
at a missing required region. Rendering, I/O completion order and cache
eviction must never decide a tick.

## Cooked games

### Build and publish

1. Have [Studio][panel], CLI and [MCP][mcp-session] call the same
   `scene_export` preflight. Resolve inheritance, registry data, prefabs,
   referenced scenes, scripts and assets against one snapshot. Include
   optional sidecars, embedded references and generated starter art.
   Report unsupported features before writing. Refuse stale source hashes
   at publication.
2. Build a dependency graph keyed by stable logical IDs, with explicit
   policies for reachable content, shared assets and editor-only fields.
   Keep unknown authoring data in source. Refuse to drop unresolved
   runtime data. Run the domain cookers, validate script links using
   [the scene script compiler][compiler], and encode a versioned portable
   runtime representation. Never serialize native IR layout or ship
   loose script source. Cross-check script effects against Play.
3. Emit one bounded FlatBuffers root per typed chunk. The catalog maps
   stable game, scene, asset, layer and coordinate keys to content IDs.
   Encode large textures, audio and other blobs as typed segments with
   ordered references. Deduplicate identical logical payloads. Group
   bootstrap content, shared assets and spatial regions into a small
   number of independently downloadable packs. Pin the recipe version,
   schema versions and stable grouping rules. One changed tile should
   recook only dependent content and affected indexes.
4. Start each export with a bootstrap pack beside the player or web
   shell, or in macOS `Contents/Resources`. Each data pack has a local
   catalog. Only the bootstrap catalog lists the entry scene and required
   packs, with their extents, header and table digests and complete file
   hashes. Keep the shell, executable, icons and platform metadata.
   Game content lives entirely in packs.
   Fail the release check if `assets/scene.json`, a loose `assets/` tree,
   authored scripts or project sources remain in a new game export.
5. Stage in a fresh sibling directory. Stream-verify each pack, publish
   the existing sorted file receipt and atomically rename only after all
   checks pass. Refuse changes to a prior export. Preserve source-change
   checks, output containment and repeatable digest-derived destinations.
   Keep SDK templates editable and old exports in their original folders.

### Proposed v1 pack

Write little-endian fields explicitly. No native struct dumps. Candidate
sizes below are byte counts, with no implicit padding. Name every cap
and check it before allocation.

| Location | Wire fields, in order |
| --- | --- |
| 112-byte header | Magic `[u8; 8]`, `format_version u32`, flags `u32`, table offset and table byte length `u64` each, entry count and stride `u32` each, total bytes `u64`, catalog ID and table SHA-256 `[u8; 32]` each |
| 104-byte row, sorted by content ID | ID `[u8; 32]`, type and payload version `u32` each, data offset, stored length and decoded length `u64` each, stored SHA-256 `[u8; 32]`, codec and flags `u32` each |
| Data | One independent [zstd frame][zstd] per payload. Align starts to eight bytes with explicit zero padding. Include the root catalog as a typed chunk. |

Derive the chunk ID with SHA-256 over a fixed domain tag, little-endian
`u32` type and payload version, `u64` decoded length and canonical
uncompressed payload. The stored hash covers compressed bytes. Keep the
bootstrap's own file hash in the outer receipt to avoid self-reference.
Use logical references for cyclic scene links. The package dependency
graph itself must be acyclic.

Hash the logical catalog separately. Include its version, ordered mount
identities and sorted mappings from logical slots to chunk IDs. Specify
fixed-width counts, length-prefixed UTF-8 keys and bytewise ordering in
the first golden fixture. Exclude physical catalogs, file names, offsets
and compression. Recompression changes distribution hashes and leaves
the logical digest and patch applicability intact.

**Width boundary.** Standard [FlatBuffers offsets][flat] are 32-bit inside
a buffer. Keep each buffer independently bounded. All file and streaming
offsets, lengths, running totals and ticks remain `u64`. Propose an initial
8 MiB decoded payload and zstd window ceiling, 4 MiB blob segments and
65,536 rows per pack. Measure and revise down for constrained adapters.
Never use a FlatBuffer to address the whole pack. Keep fixed-width IDs,
counts and prefixes. Check `count × stride`, every range, alignment and
aggregate expansion in `u64` before converting to a local index. Use
platform bindings that keep wide offsets exact through the browser seam.

[Today's exporter][export] caps scene JSON at 8 MiB, each asset at 64 MiB,
a native player at 512 MiB and the full export at 768 MiB. Its prior-output
comparison also uses the player cap. Keep source and total limits in force
and replace whole-file comparison with bounded streamed hashing. Exercise
offsets above 4 GiB through a synthetic reader without raising product caps.

### Read, mount and inspect

- Verify the bounded bootstrap against the host-approved outer receipt.
  Treat an unsigned receipt from the same server as consistency evidence
  only. Apply host trust policy independently. For each data pack, check
  the header, file extent and table against the bootstrap before mounting.
  Validate magic, version, flags, stride, count, table digest and catalog.
  Reject duplicate or unsorted IDs, unknown codecs, gaps outside the
  alignment policy, overlaps, truncation and out-of-file ranges.
- Bound reads, decompression window, output, object count, depth and
  bytes in flight. Check stored hashes before decoding. Require one
  complete frame and the exact declared output. Verify the content ID,
  use [checked FlatBuffers access with explicit limits][verifier], then
  check type, schema, asset dimensions, counts, references and engine
  invariants. Check metadata before mount and each requested chunk
  before use. Verify whole-file hashes at publication, during full
  validation and on completion of a cached download. A range read
  establishes integrity only for the bytes checked.
- **Immutable content has immutable IDs.** A replacement has a different
  hash. A patch declares the immediately preceding logical catalog
  digest, the slot, the expected current ID and the replacement ID.
  Never put changed bytes under an old hash. If grass and moss share
  chunk A, a grass override A → B leaves moss at A. A subsequent override
  for grass must expect B. A patch that still expects A fails preflight.
- Mount base, ordered official patches, selected DLC and then permitted
  mods in explicit profile order. Use stable mount IDs and dependencies.
  Reject cycles, conflicting unordered overrides, absent targets, wrong
  bases, missing required DLC, disallowed namespaces and removal of a
  required reference. Declare additions and tombstones explicitly.
  Unmount in reverse dependency order. Publish an immutable validated
  snapshot between sessions. Retain the previous snapshot on failure.
- Separate the raw edit fingerprint, the normalized effective game digest,
  individual chunk IDs and exact distribution hashes. Preserve
  [`play_content_digest`][export] semantics for old replay versions.
  [Session negotiation][session] and [replay evidence][replay] currently
  use `u64` content hashes. Version both bindings to carry the full
  logical digest, with adjacent steps and fixtures for durable data.
  Never truncate it or invent missing bits. Restrict old bindings to
  compatible legacy content. If the original inputs cannot be verified,
  refuse conversion and preserve the recording. Require matching versions
  and digests in Play, runtime and networking before stepping. Exclude
  comments, compression, filesystem order, handles, adapter and cache state.

### Native and browser loading

Introduce a shared read-only content source below logical lookup and
above decoding. Expose resolved ID, provenance, metadata, dependencies,
bounded range reads and cancellations. Studio supplies a project source
with observed loose files and hot reload. Exports supply a mounted pack
source. Key caches by resolved identity and mount generation. Prevent a
late async completion from repopulating a retired handle. Keep actual
loads, resident bytes, peak Wasm memory, evictions and failures readable
in Studio and MCP.

Native readers can seek or map bounded regions. Web readers fetch the
index first and request exact byte ranges against a pinned content
generation. Require matching `206`, `Content-Range`, extent and identity.
Serve packs without transparent HTTP recompression. [HTTP permits a
server to ignore Range][range]. The [current local server][host] serves
whole files. Size the default game's region packs to work on that host.
Allow a complete `200` response under a named cap, check extent and file
hash, then slice locally. Limit the stream before buffering. Explain how
to enable ranges or split oversized packs. Test both modes on loopback,
stale or mismatched ranges, interrupted reads, truncated `200` responses
and offline restart with the required packs already present. Never mix
generations or advance a tick on incomplete required data. The [web
shell][shell] currently supplies a manifest and icons. It provides no
automatic service worker or offline guarantee.

Use a shared byte decoder for enrolled assets, including the browser
image path. Preserve alpha, palette, loop metadata, filtered atlas edges,
GPU capability checks and exact imports. Fetch and decode off the render
path within measured budgets. Keep WebGPU primary and WebGL2 working.
Do not feed display results into simulation. Keep the old loose reader for
legacy exports selected by their version or legacy entry point. A corrupt
new pack must never fall back to stale loose files.

## Saves come later

Keep [`PATNSAVE` v1][save-archive], the game-owned schema migration chain,
desktop slots, [IndexedDB generations][indexed] and [portable transfer][save]
working during the storage rollout. SQLite is a distinct persistence
project. Large-world changes do not become durable gameplay progress
automatically. Define terrain deltas, source chunk IDs and conflict rules
with the game's save owner before promising persisted edits.

Use one SQLite database per game and profile. Keep slots, generations,
logical game versions, thumbnails, deltas and optional versioned
FlatBuffers blobs separate. Carry `format_version` in the application
metadata and a matching [`PRAGMA user_version`][sqlite-version] for an
adjacent transaction chain. Preserve unsigned ticks and IDs losslessly
with fixed-width encodings. Retain the public portable archive and
validate imports before changing any live slot.

Before upgrading, make a consistent [backup snapshot][sqlite-backup],
rotate verified generations and check free space. Run
[`integrity_check`][sqlite-check], foreign-key checks and game-level
validation before and after migration. Refuse future databases without
writing. Recover interruption, stale writes, quota failures or corruption
without replacing the last known good generation. Preserve legacy slot
bytes until a verified import and restore succeed.

Gate browser SQLite persistence independently on a supported durable
backend, concurrent-tab behavior, reload, quota and offline tests. Retain
the existing store until parity. Require identical portable bytes and
canonical logical dumps on native and Wasm. Compare the bytes of a
deterministic database golden fixture with pinned SQLite version,
page size and transaction sequence. Live page layouts can vary with
write history. Use the portable format for transfer. Extend today's
[browser-to-desktop runner][save-transfer] with desktop export, browser
import, reload and game digest comparison. An in-memory pass leaves the
persistence gate open.

## Commands and tools

The table proposes new CLI verbs and extensions to existing operations
such as `project_upgrade` and `scene_export`. Preview 2 lacks the new
verbs and extensions. Register types, permissions, schemas and docs. Use
[the shared command bus][bus] for changes, [MCP discovery][discovery] for
agents and the same reports in Studio, CLI and scripts.

| Proposed surface | Contract |
| --- | --- |
| `project validate` and `project fmt --check` | Read. Return locations, defaults, patch origins, comment moves, affected chunks and expected changes. Include versions and actionable diagnostics. |
| `project fmt`, preference edits and layer conversion | Write. Preview a bounded transaction, require the current revision and hashes, then apply the reviewed edits with inverse, undo, redo and audit. No direct CLI rewrites. |
| `project_upgrade` and restore | Reuse existing operations and grants. Preserve decision reports, backup identity, rollback and restore. Replacement or retirement requires destructive authorization. |
| `scene_export` and game launch | Route preflight and publication through the exporter. Inspect the receipt without starting the game. Keep writes, destructive actions and execution separately authorized. |
| `pack validate`, `pack dump <id>` and mount inspection | Read. Check an entire pack or one ID. Report versions, effective mount order, provenance, hashes, lengths, dependencies and a bounded deterministic text view. Never execute a payload. Paginate large results and omit opaque bytes by default. |
| Change an active content profile | Use a separate reviewed command to plan, validate, publish or revert a complete mount set. Audit the actor and effective digest. Never change a running replay. |

Every persisted change has a stable command ID, serializable input,
validation, permission tier, dry run, atomic application, inverse and actor
audit. Use generic reflected edits for registered fields. Keep MCP-only
dependencies out of games and Wasm. Publish structured failures with a
stable code, path or chunk ID, expected and actual values, and repair.
Expose progress, source attribution, resident chunks, read errors, logs,
captures, timings and diagnostics over the same read surface. Ship
`docs_search` entries and tests in each capability change.

## Implementation order

Each row is a separately verified change or a short sequence of gated
commits. Each writer switches only after the matching readers work.
Maintain a usable release at every boundary.

| Step | Change | Evidence required before advancing |
| --- | --- | --- |
| 1 | Inventory every reader, writer and byte consumer. Pin old releases and capture cold and warm baselines. | Open both templates and [legacy projects][preview-one]. Record hashes, Play digests, scene bytes, startup, memory, screenshots and current export receipts. Clean checkout and supported SDK builds must reproduce the samples. |
| 2 | Extend owner codecs and the multi-file transaction without changing default output. | [Upgrade tests][upgrade-tests] and [MCP upgrade tests][mcp-upgrade-tests] plus interruption at every transition, race refusal, zero edits after apply, exact bytes and original plan ID after restore. |
| 3 | Introduce JSONC and the semantic profile with adjacent owner migrations. Add TOML in a separate preferences change. | Round-trip annotated files, legacy decimals and unknown keys through both hosts. Exercise inheritance, resets, ID collisions and a stale comment edit. Verify native and browser preference recovery. |
| 4 | Introduce the v6 layer descriptor, sidecar reader, spatial editor and reviewed conversion. | [Chunk writes][chunk-tests], [MCP tile tests][mcp-tiles] and [live terrain rollback][terrain-tests] plus threshold, seam, signed-origin, undo, huge sparse extent and eviction tests. |
| 5 | Build the pure cooker, FlatBuffers schemas, pack validator, dump and logical resolver beside current export. | Golden packs and semantic dumps across widths. Reproducible output from reordered inputs. Measure recook fan-out and prove the shared grass/moss patch example. |
| 6 | Load the same packs in native, web and Studio preview. Exercise mounts, streams and cache generations before changing the default. | Legacy versus packed content parity, relocation, range and whole-response paths, offline behavior, bounded memory, screenshots, deterministic ticks and replay. |
| 7 | Switch publication and release verification to packed games. Preserve older readers and captured legacy inputs. | No loose game assets. Extract and play real Windows, Linux and macOS packages, verify all three player variants and SDK rebuilds, and complete every gate below. |
| Later | Plan and authorize SQLite separately. | Backup restore, upgrade fixtures, cross-width and cross-device transfer, interrupted writes and browser persistence before replacement. |

### Acceptance evidence

- **Parity and migration.** Keep the [registration acceptance test][reflection]
  and [unknown-key tests][unknown] green. Cover discover, read, validate,
  dry-run, write, re-read, undo, redo and audited denied operations through
  stdio MCP and Studio. Check generated schema budgets. Test read-only
  opening of older fixtures, refusal of future versions and restoration
  of every original hash, including unmodified files.
- **Repeatable bytes.** Pin schema compiler, generated bindings, build
  order, encoder versions, parameters and dictionary policy. Enforce
  [schema evolution][evolution] in CI. Sort inputs by stable bytes. Exclude
  absolute paths, file dates, account names and job order. Compare raw and
  compressed fixtures, hashes and canonical dumps on 64-bit native and
  `wasm32`. Test the production writer against a portable reference fixture
  path without adding the editor toolchain to the browser player. Include
  sizes immediately below, at and beyond 2³² and near `u64::MAX`. Reject
  before overflow or allocation.
- **Reader reliability.** Maintain a bounded malformed-input corpus for
  project files, streams, mods and DLC. Exercise truncation, invalid
  references, expansion caps, invalid palette data and cancelled reads.
  Include parser fuzz testing in the format owner's release gate. Fail
  with a structured error and unchanged mounted state. Block unaudited
  format changes. Record actual memory peaks and any unverified platform.
- **Exports.** Change [`export_verify`][verify], [browser fixtures][browser],
  [timing harness][perf] and [frame workflow][perf-ci] together. Replace
  direct reads of loose scene JSON with verified catalog and payload
  checks. Compare the same native and web scene chunk IDs, decoded bytes
  and script effects. Serve the actual packs to real players. Exercise
  clicks, movement, hitboxes, menus, mask and filter behavior, destruction,
  dynamics, Firefly Crossing and [all six game recipes][recipes].
- **Distribution.** Update [bundle inputs][bundle], [authored smoke][smoke],
  [release workflow][release-ci] and transport verification in the same
  publication change. Include schemas, pinned generated code and licensed
  runtime dependencies in the SDK. Verify the extracted SDK offline.
  Replace the exported-PNG modification check with changed, missing and
  truncated pack checks. Keep independent source-change and legacy tests.
  Verify downloaded checksums, game relocation, the three native entry
  layouts and the browser ZIP wrapping a packed export.
- **Cost and visuals.** Compare identical routes and inputs on named
  hardware and versions. Publish load to first playable frame, cold and
  warm requests and bytes, p95/p99 chunk latency and tick time, CPU/GPU
  frame tails, memory, decompression, allocations, eviction and patch
  volume. Keep [frame budgets](frame-budgets.md), web Brotli limits,
  licenses and all four push workflows green. Report selected adapters
  and actual WebGPU and fallback WebGL2 frames. Keep physical Safari,
  integrated GPU and discrete GPU gaps explicit. A software pass cannot
  close those checks.

**Stop conditions.** Hold the affected writer or export switch if a format
loses unknown data or comments, a migration cannot restore, a reader
needs width-dependent bytes, any mount can expose mixed generations, a
required browser path fails, or measured costs exceed budget. Preserve
previous outputs and source data. Record the exact blocked step, fixture
and repair in the handoff.

[baseline]: https://github.com/k4z-1337/Patina-Engine/commit/6b58cd840d52dc09721fa50b3dc42d193c4996a2
[document]: ../crates/engine_scene/src/document.rs
[numbers]: ../crates/engine_scene/src/document/numbers.rs
[formats]: ../crates/engine_upgrade/src/lib.rs
[upgrade-fs]: ../crates/engine_upgrade/src/fs.rs
[settings]: ../crates/engine_core/src/storage.rs
[panel]: ../crates/engine_editor/src/export_panel.rs
[mcp-session]: ../crates/engine_mcp/src/session.rs
[export]: ../crates/engine_sprite/src/project/export.rs
[player]: ../crates/engine/examples/authored_scene.rs
[assets]: ../crates/engine_assets/src/lib.rs
[browser-png]: ../crates/engine_assets/src/browser_png.rs
[atlas]: ../tools/xtask/src/atlas.rs
[sprite-cook]: ../crates/engine_sprite_import/src/cook.rs
[destruction-cook]: ../crates/engine_destruction/src/cook.rs
[transfer]: ../tools/release_bundle/README.md
[jsonc]: https://jsonc.org/#trailing-commas
[toml]: https://toml.io/en/v1.0.0
[evolution]: https://flatbuffers.dev/evolution/
[bus]: ../crates/engine_scene/src/command_bus.rs
[prefs]: ../crates/engine_ui/src/accessibility/preferences.rs
[scene-upgrade]: ../crates/engine_scene/src/upgrade.rs
[sprite-upgrade]: ../crates/engine_sprite/src/upgrade.rs
[upgrade-mcp]: ../crates/engine_mcp/src/upgrade.rs
[preview-one]: ../testdata/upgrade/preview1/README.md
[terrain]: ../crates/engine_scene/src/terrain/live.rs
[paint]: ../crates/engine_scene/src/commands.rs
[crossing]: ../testdata/upgrade/preview2/FireflyCrossing/scenes/main.scene.json
[lz4]: https://github.com/lz4/lz4/blob/dev/doc/lz4_Frame_format.md
[compiler]: ../crates/engine_script/src/compiler.rs
[zstd]: https://www.rfc-editor.org/rfc/rfc8878.html#section-3.1.1
[flat]: https://flatbuffers.dev/internals/
[verifier]: https://docs.rs/flatbuffers/latest/flatbuffers/struct.VerifierOptions.html
[session]: ../crates/engine_net/src/session.rs
[replay]: ../crates/engine_net/src/replay_evidence.rs
[range]: https://www.rfc-editor.org/rfc/rfc9110.html#section-14.2
[host]: ../tools/xtask/src/main.rs
[shell]: ../tools/xtask/src/web_bundle.rs
[save-archive]: ../crates/engine_save/src/archive.rs
[indexed]: ../crates/engine_save/src/indexeddb.js
[save]: save-slots.md
[sqlite-version]: https://www.sqlite.org/pragma.html#pragma_user_version
[sqlite-backup]: https://www.sqlite.org/backup.html
[sqlite-check]: https://www.sqlite.org/pragma.html#pragma_integrity_check
[save-transfer]: ../tools/save_verify/transfer.mjs
[discovery]: ../crates/engine_mcp/src/discovery.rs
[upgrade-tests]: ../crates/engine_upgrade/tests/core.rs
[mcp-upgrade-tests]: ../crates/engine_mcp/tests/cases/project_upgrade.rs
[chunk-tests]: ../crates/engine_scene/tests/tile_chunk_writes.rs
[mcp-tiles]: ../crates/engine_mcp/tests/cases/tile_chunks.rs
[terrain-tests]: ../crates/engine_scene/tests/terrain_live.rs
[reflection]: ../crates/engine_mcp/tests/registered_component.rs
[unknown]: ../crates/engine_mcp/tests/cases/save_unknown_keys.rs
[verify]: ../tools/export_verify/README.md
[browser]: ../tools/browser_verify/game.mjs
[perf]: ../tools/performance_verify/authored.mjs
[perf-ci]: ../.github/workflows/performance-2d.yml
[recipes]: authoring-checks.md
[bundle]: ../tools/distribution/bundle.py
[smoke]: ../tools/distribution/authored_smoke.py
[release-ci]: ../.github/workflows/release.yml
