# Preview 1 project fixtures

Real project data from the Patina Preview 1 release (tag `v0.1.0-preview.1`, commit `fa0551ea9804247560a0be6c57438dab06e433d2`), copied byte for byte. Upgrade tests copy these folders into a temporary directory and upgrade the copy.

- `meadowbrook/` is the Meadowbrook starter project that shipped in the Preview 1 download, as Studio's Meadowbrook template wrote it. It has no `patina.project.json`, because Preview 1 never wrote one.
  - `scenes/meadowbrook.scene.json` is `tools/distribution/templates/Meadowbrook/scenes/meadowbrook.scene.json` (blob `d257c4f974080bcc34dd866dba2c6d8b14fdc723`).
  - `behaviors/guide.pscript` is `tools/distribution/templates/Meadowbrook/behaviors/guide.pscript` (blob `747deb31c7471655587b21ad3eaaa547ea4604b9`).
- `floodgate/` puts together two Preview 1 files that were never in one project folder:
  - `patina.project.json` is `testdata/timeline/patina.project.json` (blob `720209d360c728138fb8ee5acf5077772bdae733`): a Preview-era manifest with custom script triggers, no `format_version` and no `default_scene`.
  - `Maps/gatehouse.scene.json` is `testdata/tweens/gatehouse.scene.json` (blob `fcc61a1581aaf0a51b440f9ab3ae6414428d5cfc`).
- `materials/` holds the three material definitions and their WGSL hooks from Preview 1's `testdata/materials/`, from before material files recorded a version:
  - `damage.material.json` (blob `fc0727a3627024193348ef7fc3ac3a74e002eb69`) and `damage.wgsl` (blob `b28440439ed1635566ae5b20a82a37343b77c6f3`);
  - `heat.material.json` (blob `a9cfb73451d7f663a91fe08861012c1522907885`) and `heat.wgsl` (blob `4f340545a99c473a9ce44a683848aeedfca6cb66`);
  - `water.material.json` (blob `063c7098218873b43b78138b8183210dd4e1ccb1`) and `water.wgsl` (blob `b16cc9bccb8fa3703102a0561a9b84ea2ff842d1`).

Do not edit these files. A fixture for a newer release goes in its own folder.
