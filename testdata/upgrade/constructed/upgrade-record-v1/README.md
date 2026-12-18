# Interrupted version 1 upgrade

This constructed fixture uses the journal layout and plan digest from
`crates/engine_upgrade/src/{fs,lib}.rs` at
`25eb855b93a11dd69b072c2fb57bd6481bfa6750`. A Studio upgrade stopped
after publishing the audio loop metadata and before marking the record
applied. The record ID, actor and timestamp are fixed test inputs.

The before bytes match `../sound-loop-v0/sounds/bell.wav.meta.json` with
LF line endings. The after bytes follow the version 0 to 1 step in
`crates/engine_assets/src/upgrade.rs` at the same revision. That step adds
`version` equal to 1 and writes sorted, indented JSON with a final LF.
The reviewed plan ID uses the old file report and both byte strings with
the original little-endian length framing.

Keep `record.json` unchanged. Its SHA-256 is
`1544b2c99ab683f56fad6e51cc96c1829a6f846f6e0cccfc6b67fe96109bbf4f`.
