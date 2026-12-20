//! Validates the WGSL shaders with `naga` (re-exported by `wgpu`) and translates every entry
//! point to GLSL ES 3.00 for WebGL2, so WebGL2 regressions fail `cargo test` without a GPU.

use wgpu::naga;

fn check(name: &str, source: &str, entry_points: &[(naga::ShaderStage, &str)]) {
    let module = naga::front::wgsl::parse_str(source)
        .unwrap_or_else(|e| panic!("{name}: WGSL parse error: {}", e.emit_to_string(source)));
    let info = naga::valid::Validator::new(
        naga::valid::ValidationFlags::all(),
        naga::valid::Capabilities::empty(),
    )
    .validate(&module)
    .unwrap_or_else(|e| panic!("{name}: validation error: {e:?}"));
    let options = naga::back::glsl::Options {
        version: naga::back::glsl::Version::Embedded {
            version: 300,
            is_webgl: true,
        },
        ..naga::back::glsl::Options::default()
    };
    for (stage, entry) in entry_points {
        let pipeline = naga::back::glsl::PipelineOptions {
            shader_stage: *stage,
            entry_point: (*entry).to_owned(),
            multiview: None,
        };
        let mut glsl = String::new();
        naga::back::glsl::Writer::new(
            &mut glsl,
            &module,
            &info,
            &options,
            &pipeline,
            naga::proc::BoundsCheckPolicies::default(),
        )
        .and_then(|mut w| w.write())
        .unwrap_or_else(|e| panic!("{name}:{entry}: GLSL ES 300 translation failed: {e:?}"));
        assert!(glsl.starts_with("#version 300 es"), "{name}:{entry}");
        // Guard against naga emitting integer/uint vector `mix(...)` from `select(ivecN, ...)`,
        // which GLSL ES 3.00 (WebGL2 / ANGLE) rejects at shader compile time.
        for (line_no, line) in glsl.lines().enumerate() {
            if let Some(rest) = line.split("mix(").nth(1) {
                assert!(
                    !rest.trim_start().starts_with("ivec")
                        && !rest.trim_start().starts_with("uvec"),
                    "{name}:{entry}: invalid WebGL2 integer vector mix on GLSL line {}: {line}",
                    line_no + 1
                );
            }
            // ADR-0007 §11 GLSL ES 3.00 deny-list: desktop GLSL 330+ bitfield builtins rejected by WebGL2.
            for forbidden in [
                "findLSB(",
                "findMSB(",
                "bitCount(",
                "bitfieldExtract(",
                "bitfieldInsert(",
            ] {
                assert!(
                    !line.contains(forbidden),
                    "{name}:{entry}: forbidden WebGL2 GLSL ES 3.00 builtin `{forbidden}` on line {}: {line}",
                    line_no + 1
                );
            }
        }
    }
}

#[test]
#[cfg(feature = "glyph-atlas")]
fn msdf_shader_is_valid_and_webgl2_translatable() {
    check(
        "glyph_msdf.wgsl",
        crate::sprite_batch::SPRITE_SHADER,
        &[(naga::ShaderStage::Fragment, "fs_msdf")],
    );
}

#[test]
fn sprite_shader_is_valid_and_webgl2_translatable() {
    check(
        "sprite.wgsl",
        include_str!("shaders/sprite.wgsl"),
        &[
            (naga::ShaderStage::Vertex, "vs_main"),
            (naga::ShaderStage::Fragment, "fs_main"),
            (naga::ShaderStage::Fragment, "fs_palette"),
        ],
    );
}

#[test]
fn composite_shader_is_valid_and_webgl2_translatable() {
    check(
        "composite.wgsl",
        include_str!("shaders/composite.wgsl"),
        &[
            (naga::ShaderStage::Vertex, "vs_main"),
            (naga::ShaderStage::Fragment, "fs_bars"),
            (naga::ShaderStage::Fragment, "fs_integer"),
            (naga::ShaderStage::Fragment, "fs_sharp"),
        ],
    );
}

#[test]
fn ui_composite_shader_is_valid_and_webgl2_translatable() {
    check(
        "ui_composite.wgsl",
        include_str!("shaders/ui_composite.wgsl"),
        &[
            (naga::ShaderStage::Vertex, "vs_main"),
            (naga::ShaderStage::Fragment, "fs_main"),
        ],
    );
}

#[test]
fn fullscreen_shader_is_valid_and_webgl2_translatable() {
    check(
        "fullscreen.wgsl",
        include_str!("shaders/fullscreen.wgsl"),
        &[(naga::ShaderStage::Vertex, "vs_fullscreen")],
    );
}

#[test]
fn shadow_shader_is_valid_and_webgl2_translatable() {
    check(
        "SHADOW_WGSL",
        crate::shadow::SHADOW_WGSL,
        &[
            (naga::ShaderStage::Vertex, "vs_main"),
            (naga::ShaderStage::Fragment, "fs_shadow"),
            (naga::ShaderStage::Fragment, "fs_shadow_palette"),
            (naga::ShaderStage::Fragment, "fs_shadow_contact"),
        ],
    );
}

#[test]
fn shadow_resolve_shader_is_valid_and_webgl2_translatable() {
    check(
        "SHADOW_RESOLVE_WGSL",
        crate::shadow::SHADOW_RESOLVE_WGSL,
        &[
            (naga::ShaderStage::Vertex, "vs_fullscreen"),
            (naga::ShaderStage::Fragment, "fs_shadow_resolve"),
        ],
    );
}

#[test]
fn grade_shader_is_valid_and_webgl2_translatable() {
    check(
        "GRADE_WGSL",
        crate::grade::GRADE_WGSL,
        &[
            (naga::ShaderStage::Vertex, "vs_fullscreen"),
            (naga::ShaderStage::Fragment, "fs_grade"),
        ],
    );
}

#[test]
fn post_lights_shader_is_valid_and_webgl2_translatable() {
    check(
        "LIGHTS_WGSL",
        crate::lights::LIGHTS_WGSL,
        &[
            (naga::ShaderStage::Vertex, "vs_light"),
            (naga::ShaderStage::Fragment, "fs_light"),
        ],
    );
}

#[test]
fn post_bloom_shader_is_valid_and_webgl2_translatable() {
    check(
        "BLOOM_WGSL",
        crate::bloom::BLOOM_WGSL,
        &[
            (naga::ShaderStage::Vertex, "vs_fullscreen"),
            (naga::ShaderStage::Fragment, "fs_bloom_bright"),
            (naga::ShaderStage::Fragment, "fs_bloom_down"),
            (naga::ShaderStage::Fragment, "fs_bloom_up"),
        ],
    );
}

#[test]
fn post_resolve_shader_is_valid_and_webgl2_translatable() {
    check(
        "POST_RESOLVE_WGSL",
        crate::post::POST_RESOLVE_WGSL,
        &[
            (naga::ShaderStage::Vertex, "vs_fullscreen"),
            (naga::ShaderStage::Fragment, "fs_post_resolve"),
            (naga::ShaderStage::Fragment, "fs_post_resolve_raw"),
        ],
    );
}

#[cfg(feature = "mesh3d")]
#[test]
fn native_bloom_shader_is_valid_and_webgl2_translatable() {
    check(
        "BLOOM_NATIVE_WGSL",
        crate::bloom::BLOOM_NATIVE_WGSL,
        &[
            (naga::ShaderStage::Vertex, "vs_fullscreen"),
            (naga::ShaderStage::Fragment, "fs_bloom_bright_native"),
        ],
    );
}

#[cfg(feature = "mesh3d")]
#[test]
fn mesh3d_shader_is_valid_and_webgl2_translatable() {
    check(
        "MESH3D_WGSL",
        crate::mesh3d::MESH3D_WGSL,
        &[
            (naga::ShaderStage::Vertex, "vs_main"),
            (naga::ShaderStage::Fragment, "fs_main"),
        ],
    );
}

#[test]
fn world2d_light_shaders_translate_to_webgl2() {
    use naga::ShaderStage::{Fragment, Vertex};
    check(
        "proxy_mask",
        crate::lighting::gpu_proxy::SHADER,
        &[
            (Vertex, "vs_proxy"),
            (Fragment, "fs_proxy_mask"),
            (Fragment, "fs_proxy_palette"),
            (Fragment, "fs_occlusion"),
            (Fragment, "fs_occlusion_palette"),
        ],
    );
    check(
        "lit_world2d",
        crate::lighting::lit_pass::SHADER,
        &[
            (Vertex, "vs_lit"),
            (Fragment, "fs_lit"),
            (Fragment, "fs_lit_palette"),
            (Fragment, "fs_graded_sprite"),
            (Fragment, "fs_graded_palette"),
            (Fragment, "fs_oblique_card"),
            (Fragment, "fs_oblique_palette"),
            (Fragment, "fs_graded_oblique_card"),
            (Fragment, "fs_graded_oblique_palette"),
            (Vertex, "vs_mesh"),
            (Fragment, "fs_mesh"),
            (Fragment, "fs_mesh_caster"),
            (Fragment, "fs_lit_mesh"),
            (Fragment, "fs_graded_mesh"),
        ],
    );
}
