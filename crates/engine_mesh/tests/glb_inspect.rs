//! Portable tests for `engine_mesh::gltf_loader::inspect` (native + `wasm32-wasip1`).
use engine_core::Color;
use engine_mesh::{
    box_mesh,
    gltf_loader::{
        encode_single_mesh_glb, extract_wireframe_segments, inspect_authored_glb,
        inspect_authored_glb_with_document,
    },
};
use glam::Vec3;
use serde_json::{Value, json};

fn pack_glb(doc: &Value, bin: &[u8]) -> Vec<u8> {
    let mut json_bytes = serde_json::to_vec(doc).unwrap();
    while !json_bytes.len().is_multiple_of(4) {
        json_bytes.push(b' ');
    }
    let json_len = u32::try_from(json_bytes.len()).unwrap();
    let bin_len = u32::try_from(bin.len()).unwrap();
    let total = 12_u32 + 8 + json_len + 8 + bin_len;
    let mut out = Vec::with_capacity(usize::try_from(total).unwrap());
    out.extend_from_slice(b"glTF");
    out.extend_from_slice(&2_u32.to_le_bytes());
    out.extend_from_slice(&total.to_le_bytes());
    out.extend_from_slice(&json_len.to_le_bytes());
    out.extend_from_slice(b"JSON");
    out.extend_from_slice(&json_bytes);
    out.extend_from_slice(&bin_len.to_le_bytes());
    out.extend_from_slice(b"BIN\0");
    out.extend_from_slice(bin);
    out
}

#[test]
fn inspect_authored_glb_summarizes_bounds_meshes_materials_nodes_and_wireframe() {
    let mesh = box_mesh(Vec3::new(2.0, 4.0, 6.0));
    let bytes = encode_single_mesh_glb(&mesh, Color::rgba(0.8, 0.6, 0.35, 1.0), None);
    let (authored, report) = inspect_authored_glb_with_document(&bytes).unwrap();

    assert!(report.admitted);
    assert_eq!(report.file_bytes, bytes.len().to_string());
    assert_eq!(report.sha256.len(), 64);
    assert_eq!(report.totals.scene_roots, 1);
    assert_eq!(report.totals.nodes, 1);
    assert_eq!(report.totals.meshes, 1);
    assert_eq!(report.totals.primitives, 1);
    assert_eq!(report.totals.scene_instances, 1);
    assert_eq!(report.totals.vertices, 24);
    assert_eq!(report.totals.triangles, 12);
    assert_eq!(report.totals.materials, 1);
    assert_eq!(report.totals.images, 0);
    assert_eq!(report.totals.decoded_rgba_bytes, "0");
    assert!(report.totals.webgl2_2048_safe);

    let bounds = report.scene_bounds.expect("scene bounds");
    assert_eq!(bounds.min_m, [-1.0, -2.0, -3.0]);
    assert_eq!(bounds.max_m, [1.0, 2.0, 3.0]);
    assert_eq!(bounds.center_m, [0.0, 0.0, 0.0]);
    assert_eq!(bounds.size_m, [2.0, 4.0, 6.0]);

    assert_eq!(report.materials[0].name.as_deref(), Some("Mat0"));
    assert_eq!(report.materials[0].alpha_mode, "opaque");
    assert!(!report.materials[0].double_sided);
    assert!(
        (report.materials[0].base_color_srgb[0] - 0.8).abs() < 1e-4
            && (report.materials[0].base_color_srgb[3] - 1.0).abs() < 1e-6
    );
    assert_eq!(report.materials[0].emissive_srgb, [0.0, 0.0, 0.0]);
    assert_eq!(report.meshes[0].index_type, "u16");
    assert_eq!(report.meshes[0].primitives[0].material_index, Some(0));

    let segments = extract_wireframe_segments(&authored.document, 64);
    assert!(!segments.is_empty() && segments.len() <= 64);
}

#[test]
fn inspect_authored_glb_reports_diagnostics_and_structured_refusals() {
    let mut tri_bin = Vec::new();
    for p in [Vec3::ZERO, Vec3::X, Vec3::Y] {
        for c in p.to_array() {
            tri_bin.extend_from_slice(&c.to_le_bytes());
        }
    }
    let with_optional_ext = json!({
        "asset": {"version": "2.0"},
        "extensionsUsed": ["KHR_materials_unlit", "EXT_mesh_gpu_instancing"],
        "buffers": [{"byteLength": 36}],
        "bufferViews": [{"buffer": 0, "byteLength": 36}],
        "accessors": [{
            "bufferView": 0,
            "componentType": 5126,
            "type": "VEC3",
            "count": 3,
            "min": [0, 0, 0],
            "max": [1, 1, 0]
        }],
        "materials": [{"name": "Ink", "extensions": {"KHR_materials_unlit": {}}}],
        "meshes": [{"primitives": [{"attributes": {"POSITION": 0}, "material": 0}]}],
        "nodes": [{"name": "Leaf", "mesh": 0, "translation": [3.0, 4.0, 5.0]}],
        "scenes": [{"nodes": [0]}],
        "scene": 0
    });
    let ok = inspect_authored_glb(&pack_glb(&with_optional_ext, &tri_bin)).unwrap();
    assert!(ok.materials[0].unlit);
    assert_eq!(ok.diagnostics.len(), 1);
    assert_eq!(ok.diagnostics[0].code, "ignored_gltf_feature");
    assert_eq!(ok.diagnostics[0].feature, "EXT_mesh_gpu_instancing");
    let shifted = ok.scene_bounds.unwrap();
    assert_eq!(shifted.min_m, [3.0, 4.0, 5.0]);
    assert_eq!(shifted.max_m, [4.0, 5.0, 5.0]);

    // Unsupported skins produce a structured `unsupported_gltf_feature` refusal.
    let with_skin = json!({
        "asset": {"version": "2.0"},
        "buffers": [{"byteLength": 36}],
        "bufferViews": [{"buffer": 0, "byteLength": 36}],
        "accessors": [{
            "bufferView": 0,
            "componentType": 5126,
            "type": "VEC3",
            "count": 3
        }],
        "skins": [{"joints": [0]}],
        "meshes": [{"primitives": [{"attributes": {"POSITION": 0}}]}],
        "nodes": [{"mesh": 0}],
        "scenes": [{"nodes": [0]}],
        "scene": 0
    });
    let refusal = inspect_authored_glb(&pack_glb(&with_skin, &tri_bin)).unwrap_err();
    assert_eq!(refusal.code, "unsupported_gltf_feature");
    assert_eq!(refusal.path.as_ref(), "skins");
    assert!(!refusal.expected.is_empty() && !refusal.got.is_empty() && !refusal.hint.is_empty());

    // Truncated / non-GLB header produces a structured `glb_invalid_header` refusal.
    let bad_header = inspect_authored_glb(b"not-a-glb").unwrap_err();
    assert_eq!(bad_header.code, "glb_invalid_header");
    assert_eq!(bad_header.path.as_ref(), "header");
}

#[test]
fn inspect_authored_glb_distinguishes_zero_materials_srgb_colors_and_world_bounds_overflow() {
    let mut tri_bin = Vec::new();
    for p in [Vec3::ZERO, Vec3::X, Vec3::Y] {
        for c in p.to_array() {
            tri_bin.extend_from_slice(&c.to_le_bytes());
        }
    }

    // 1. Source `.glb` with zero authored materials reports `totals.materials == 0`,
    //    `materials.is_empty()`, and `primitives[0].material_index == None` (never counting the
    //    loader's internal fallback material as an authored material).
    let no_materials = json!({
        "asset": {"version": "2.0"},
        "buffers": [{"byteLength": 36}],
        "bufferViews": [{"buffer": 0, "byteLength": 36}],
        "accessors": [{
            "bufferView": 0,
            "componentType": 5126,
            "type": "VEC3",
            "count": 3
        }],
        "meshes": [{"primitives": [{"attributes": {"POSITION": 0}}]}],
        "nodes": [{"mesh": 0}],
        "scenes": [{"nodes": [0]}],
        "scene": 0
    });
    let zero_mat_report = inspect_authored_glb(&pack_glb(&no_materials, &tri_bin)).unwrap();
    assert_eq!(zero_mat_report.totals.materials, 0);
    assert!(zero_mat_report.materials.is_empty());
    assert_eq!(zero_mat_report.meshes[0].primitives[0].material_index, None);

    // 2. Material RGB factors (authored in linear space in glTF) are converted to sRGB on
    //    `StandardMaterial3d` and labelled `base_color_srgb` / `emissive_srgb`.
    let linear_half = json!({
        "asset": {"version": "2.0"},
        "buffers": [{"byteLength": 36}],
        "bufferViews": [{"buffer": 0, "byteLength": 36}],
        "accessors": [{
            "bufferView": 0,
            "componentType": 5126,
            "type": "VEC3",
            "count": 3
        }],
        "materials": [{
            "name": "HalfLinear",
            "pbrMetallicRoughness": {"baseColorFactor": [0.5, 0.25, 0.0, 0.75]},
            "emissiveFactor": [0.5, 0.0, 1.0]
        }],
        "meshes": [{"primitives": [{"attributes": {"POSITION": 0}, "material": 0}]}],
        "nodes": [{"mesh": 0}],
        "scenes": [{"nodes": [0]}],
        "scene": 0
    });
    let color_report = inspect_authored_glb(&pack_glb(&linear_half, &tri_bin)).unwrap();
    let expected_srgb_half = engine_mesh::linear_channel_to_srgb(0.5);
    assert!((color_report.materials[0].base_color_srgb[0] - expected_srgb_half).abs() < 1e-5);
    assert!((color_report.materials[0].base_color_srgb[3] - 0.75).abs() < 1e-6);
    assert!((color_report.materials[0].emissive_srgb[0] - expected_srgb_half).abs() < 1e-5);

    // 3. Finite local mesh + finite world_matrix whose combined world-space bounds/size overflow
    //    `f32` returns a structured `gltf_invalid_bounds` refusal at `scene_bounds` rather than
    //    silent `None` or JSON serialization failure.
    let mut wide_bin = Vec::new();
    for p in [
        Vec3::new(-2.0e18, 0.0, 0.0),
        Vec3::new(2.0e18, 0.0, 0.0),
        Vec3::new(0.0, 1.0, 0.0),
    ] {
        for c in p.to_array() {
            wide_bin.extend_from_slice(&c.to_le_bytes());
        }
    }
    let overflow_world = json!({
        "asset": {"version": "2.0"},
        "buffers": [{"byteLength": 36}],
        "bufferViews": [{"buffer": 0, "byteLength": 36}],
        "accessors": [{
            "bufferView": 0,
            "componentType": 5126,
            "type": "VEC3",
            "count": 3
        }],
        "meshes": [{"primitives": [{"attributes": {"POSITION": 0}}]}],
        "nodes": [{"mesh": 0, "scale": [1.0e20, 1.0, 1.0]}],
        "scenes": [{"nodes": [0]}],
        "scene": 0
    });
    let err = inspect_authored_glb(&pack_glb(&overflow_world, &wide_bin)).unwrap_err();
    assert_eq!(err.code, "gltf_invalid_bounds");
    assert_eq!(err.path.as_ref(), "scene_bounds");
}
