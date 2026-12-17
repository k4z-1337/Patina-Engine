# Testing an authored game and repairing a regression

This design defines the acceptance exercise in the [build plan](build-plan.md).
The running tool catalogue describes what the installed build supports.

## One scene, one clock

An author edits a scene through the existing command bus. A test plays an
isolated copy of that scene in Studio's real Play runtime. Studio can render
it offscreen. The test never drives the editor's active world, adopts an
unsaved file silently, or writes to a player's save slots.

Use the project-relative scene path, decimal revision, content digest and
build identity to identify the input. Include the resolved inputs used by
Play in the content check. A run adds a session-local ID, seed, ordered
inputs and named checkpoints. Use decimal strings for 64-bit values on
the MCP wire. Tick zero is the initial world. Take later samples after
one fixed step and its ordered intents. The journey step increases across
restarts and reloads. The world tick can return to a saved tick. Record
the script clock separately because an interaction can advance it.

Keep input and simulation digests independent of graphics, timestamps and
host word size. Require an actual seed consumed by the game or report the
supported fixed seed. A stale or unavailable input, unsupported action or
incomplete result needs an explicit diagnostic. Never label a cached run
with a different scene or revision.

## Observe a checkpoint

- `game_frame` reads Studio's current display without advancing it. Keep the
  existing empty request. With state requested, capture the image and
  live actor positions, camera, projection, game errors and checkpoint
  while Studio still holds the same map at the same step. In Play, keep
  the revision at entry distinct from subsequent edits. Include the player
  even when it has no authored entity ID.
- `playtest_bot_run` executes a journey with optional captures. Use the same
  readback and state extraction. The saved scene path goes through the
  existing strict project opener. The sibling Studio executable can run
  a bounded request from standard input and exit without opening a window.
  The MCP host checks execute permission and records the run. A missing
  renderer or executable is an error. Never substitute a schematic.
- A frame uses the 640 × 360 game presentation. Accept a checked pixel
  rectangle inside it and at most four ordered captures. Return one PNG
  with adjacent crops and a state entry for each rectangle. Limit the PNG
  to 1 MiB before base64 and the frame metadata to 64 KiB. Give counts
  for omitted entities and errors. Report a requested subject that cannot
  be sampled. Test the crops against the full frame and each strip cell
  against a separate replay at its tick.

## Prove an ending

Keep the existing built-in scenarios and journals readable. Extend the
playtest request with a bounded journey, named assertions and optional
checkpoint captures. Run the same inputs as the player, including nearest
interactions. A checkpoint must test an observable fact such as a position,
line of dialogue or completed objective. A successful launch alone proves
no ending.

Save to an isolated slot through the existing storage interface. Close the
world and storage handles, open the scene again and load the slot. Compare
the restored state and subsequent steps against uninterrupted play. Restart
from the original seed and check the initial state. Verify position, script
state, timers, active actors and other state used by the game. Refuse
unsupported restores and preserve old data. Use existing migrations for
any change to durable data.

Keep input, state and rolling prefix digests. A binary search of prefix
digests finds a first divergent step even when the worlds later agree.
To locate a breaking edit, replay one schedule against ordered, identified
candidates and verify the adjacent passing and failing revisions. Keep the
failing receipt, transaction label, affected paths and repaired replay.
Report multiple transitions honestly. A changed input requires an explicit
comparison between candidates.

## Find and diagnose

Offer about ten workflow tools by default. Search the grant-filtered registry
for exact specialist schemas and call the registered names directly.
Keep existing calls and batches working. Clients that need the previous
single-page list or the complete paged catalogue select that during
initialization. Count and bound each response, including annotations and
protocol framing. Match embedded guides and skills to the running catalogue.

A diagnostic names its code, path, offender, expected and actual values,
valid alternatives, repair and mutation outcome. Use the shared Problems
checks. Explicit journey checks cover actor and input availability, route
search and measured cost. Distinguish an exhausted search from an
unreachable goal. A route is only a precondition for the actual playtest.
A measurement needs a matching scene, revision, build and profile.

## Publish an edit only after review

Extend `transaction_apply` with optional review. Compute a bounded semantic
difference from the original and the fully staged scene. Identify scene
properties, stable entities, components and painted cells. Compare final
values so repeated edits cannot invent intermediate changes. Distinguish
deletion from a value of null. Run requested checks on the staged scene
before publishing. A failed check discards the batch without a transient
write, revision change, lost redo history or dirty file. Retain actionable
evidence. A successful named transaction has one inverse and a recorded
actor. Keep leases, revision checks and idempotent retries.

Exercise the same operations headlessly. Import declared art with source,
license, palette, style and pivot, check the contact sheet and the sprite
in game, validate, export, reach the ending, inspect a frame and measure
the scene. Show the offending system and frame on a budget failure. Verify
that a second writer on a stale revision cannot lose the first writer's
work. Break a known route, diagnose the obstruction, repair it and replay
the identical inputs. Keep the failed and repaired evidence together.
