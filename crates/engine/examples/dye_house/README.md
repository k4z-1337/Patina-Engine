# Dye House

Run `cargo run -p engine --features materials --example dye_house` from the workspace root. For a browser build, run `cargo xtask web-build --example dye_house` and serve `target/web-dist/dye_house`.

Press **1** for ochre, **2** for teal, **0** for the original color and **M** to mirror the pattern. The right swatch and alternating tiles on the woven border use the selected dye. The left swatch shares the same source image, which makes it a reference for the undyed weave. The border comes from the **Weave** layer in the [LDtk project](../../../../testdata/materials/loom.ldtk).

The example attaches `MaterialInstance2d` to the right sprite and the tilemap. Each instance points to the [ink definition](../../../../testdata/materials/ink.material.json) and overrides its `color` and `mirror` uniforms. The tilemap also carries `TileSurfaceFilter { target: TileFilterTarget::Entity, layer: "Weave".into(), tile_id: 1 }`. The [artist shader](../../../../testdata/materials/ink.wgsl) mirrors UV in the vertex hook and multiplies the frame’s color in the fragment hook.

The renderer caches shaded regions in GPU atlas pages, shares identical material settings, and retires unused pages. Insert `engine::render::material::SurfaceBudget(bytes)` to set the memory limit for generated pages. The default is 64 MiB. A bound instance draws its source artwork when its page exceeds that limit. In Studio, the same instance and tile filter can be assigned in the [2D material editor and Inspector](../../../../docs/material-authoring.md).
