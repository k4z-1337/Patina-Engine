# Meadowbrook before game projection

The scene in this fixture is an exact copy of the version 2 template from
`tools/distribution/templates/Meadowbrook/scenes/meadowbrook.scene.json`
at commit `86737ba0c840b1074977e9972777bf0894501ed5`, blob
`8cc79ab456c7ef87b5698b13dd5e4ca2908ff250`.

Version 2 maps play in the orthogonal projection. The adjacent step to
version 3 keeps this default and all authored coordinates. The tests use
only the map for format checks and verify that restoring an upgrade
recovers the original bytes.
