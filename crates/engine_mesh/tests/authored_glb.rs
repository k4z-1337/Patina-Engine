//! Portable authored mesh admission. All source bytes and failures are generated in memory.
use engine_core::Color;
use engine_mesh::{
    box_mesh,
    gltf_loader::{
        GltfError, MAX_GLB_FILE_BYTES, MAX_GLTF_JSON_DEPTH, MAX_GLTF_NODES, check_glb_file_bytes,
        decode_authored_glb, decode_glb_bytes, encode_single_mesh_glb,
    },
};
use glam::Vec3;
use serde_json::{Value, json};

fn model() -> Value {
    json!({
        "asset":{"version":"2.0"},
        "buffers":[{"byteLength":36}],
        "bufferViews":[{"buffer":0,"byteLength":36}],
        "accessors":[{"bufferView":0,"componentType":5126,"type":"VEC3","count":3,
                      "min":[0,0,0],"max":[1,1,0]}],
        "materials":[{"name":"Clay"},{"name":"Ink","extensions":{"KHR_materials_unlit":{}}}],
        "extensionsUsed":["KHR_materials_unlit"],
        "extensionsRequired":["KHR_materials_unlit"],
        "meshes":[{"primitives":[
            {"attributes":{"POSITION":0},"material":1},
            {"attributes":{"POSITION":0},"mode":4,"material":0},
            {"attributes":{"POSITION":0},"material":1}
        ]}],
        "nodes":[{"mesh":0,"translation":[0,1,0]},{"children":[0],"translation":[2,0,0]}],
        "scenes":[{"nodes":[1]}],"scene":0
    })
}

fn glb(doc: &Value) -> Vec<u8> {
    let mut json = serde_json::to_vec(doc).unwrap();
    while !json.len().is_multiple_of(4) {
        json.push(b' ');
    }
    let json_size = u32::try_from(json.len()).unwrap();
    let len = json_size.checked_add(12 + 8 + 8 + 36).unwrap();
    let mut bytes = Vec::new();
    bytes.extend_from_slice(b"glTF");
    for n in [2, len, json_size] {
        bytes.extend_from_slice(&n.to_le_bytes());
    }
    bytes.extend_from_slice(b"JSON");
    bytes.extend_from_slice(&json);
    bytes.extend_from_slice(&36_u32.to_le_bytes());
    bytes.extend_from_slice(b"BIN\0");
    for point in [Vec3::ZERO, Vec3::X, Vec3::Y] {
        for n in point.to_array() {
            bytes.extend_from_slice(&n.to_le_bytes());
        }
    }
    assert_eq!(bytes.len(), usize::try_from(len).unwrap());
    bytes
}

fn refused(doc: &Value, code: &str, path: &str) -> GltfError {
    let error = decode_authored_glb(&glb(doc)).unwrap_err();
    let detail = error
        .authored_refusal()
        .unwrap_or_else(|| panic!("{error}"));
    assert_eq!(detail.code, code);
    assert_eq!(detail.path, path);
    assert!(!detail.got.is_empty() && !detail.expected.is_empty() && !detail.hint.is_empty());
    error
}

#[test]
fn authored_slots_survive_hierarchy_and_repeated_unlit_materials() {
    let bytes = glb(&model());
    let authored = decode_authored_glb(&bytes).unwrap();
    assert!(authored.diagnostics.is_empty());
    let doc = authored.document;
    assert_eq!(doc.scene_roots, [1]);
    assert_eq!(doc.nodes[0].parent, Some(1));
    assert_eq!(doc.nodes[0].mesh_index, Some(0));
    assert_eq!(
        doc.nodes[0].world_matrix.transform_point3(Vec3::ZERO),
        Vec3::new(2., 1., 0.)
    );
    let palette = &doc.mesh_material_indices[0];
    assert_eq!(palette, &[1, 0]);
    let mesh = &doc.meshes[0];
    assert_eq!(mesh.submeshes.len(), 3);
    for (i, sub) in mesh.submeshes.iter().enumerate() {
        assert_eq!(sub.material_slot, [0, 1, 0][i]);
        assert_eq!(palette[sub.material_slot], [1, 0, 1][i]);
        assert_eq!(sub.index_count, 3);
        assert_eq!(sub.first_index, [0, 3, 6][i]);
    }
    assert!(!doc.materials[0].material.unlit);
    assert!(doc.materials[1].material.unlit);
    assert_eq!(doc.materials[1].material.label.as_deref(), Some("Ink"));
}

#[test]
fn omitted_and_empty_materials_share_gltf_factors_but_keep_distinct_slots() {
    let mut doc = model();
    doc.as_object_mut().unwrap().remove("extensionsUsed");
    doc.as_object_mut().unwrap().remove("extensionsRequired");
    doc["materials"] = json!([{}]);
    for i in [0_usize, 2] {
        doc["meshes"][0]["primitives"][i]
            .as_object_mut()
            .unwrap()
            .remove("material");
    }
    let bytes = glb(&doc);
    let authored = decode_authored_glb(&bytes).unwrap().document;
    assert_eq!(authored.materials.len(), 2);
    assert_eq!(authored.mesh_material_indices[0], [1, 0]);
    assert_eq!(authored.meshes[0].submeshes.len(), 3);
    for (submesh, expected) in authored.meshes[0].submeshes.iter().zip([1, 0, 1]) {
        assert_eq!(
            authored.mesh_material_indices[0][submesh.material_slot],
            expected
        );
    }
    let empty = &authored.materials[0].material;
    let omitted = &authored.materials[1].material;
    assert_eq!((omitted.metallic, omitted.roughness), (1.0, 1.0));
    assert_eq!(omitted.to_uniform(), empty.to_uniform());

    doc.as_object_mut().unwrap().remove("materials");
    doc["meshes"][0]["primitives"][1]
        .as_object_mut()
        .unwrap()
        .remove("material");
    let implicit = decode_authored_glb(&glb(&doc)).unwrap().document;
    assert_eq!(implicit.mesh_material_indices[0], [0]);
    assert_eq!(
        implicit.materials[0].material.to_uniform(),
        empty.to_uniform()
    );

    let legacy = decode_glb_bytes(&bytes).unwrap();
    assert_eq!(
        legacy.materials[0].material.to_uniform(),
        empty.to_uniform()
    );
    let fallback = &legacy.materials[1].material;
    assert_eq!((fallback.metallic, fallback.roughness), (0.0, 0.65));
}

#[test]
fn old_encoder_with_an_embedded_png_decodes_through_both_paths() {
    let mut png = Vec::new();
    {
        let mut encoder = png::Encoder::new(&mut png, 1, 1);
        encoder.set_color(png::ColorType::Rgba);
        encoder.set_depth(png::BitDepth::Eight);
        encoder
            .write_header()
            .unwrap()
            .write_image_data(&[255, 64, 32, 255])
            .unwrap();
    }
    let bytes = encode_single_mesh_glb(&box_mesh(Vec3::ONE), Color::WHITE, Some(&png));
    let old = decode_glb_bytes(&bytes).unwrap();
    let doc = decode_authored_glb(&bytes).unwrap().document;
    assert_eq!(doc.images[0].rgba8, [255, 64, 32, 255]);
    assert_eq!(doc.materials[0].base_color_image, Some(0));
    assert_eq!(doc.mesh_material_indices, old.mesh_material_indices);
    assert_eq!(doc.scene_roots, old.scene_roots);
    assert_eq!(doc.images[0].rgba8, old.images[0].rgba8);
}

#[test]
fn optional_metadata_has_precise_locations_and_extras_are_opaque() {
    let mut doc = model();
    doc["cameras"] = json!([{"type":"perspective","perspective":{"yfov":1.2,"znear":0.1}}]);
    doc["nodes"][1]["camera"] = json!(0);
    doc["nodes"][0]["extensions"] = json!({"EXT_paint":{"skins":[{}]}});
    doc["extensionsUsed"] = json!(["KHR_materials_unlit", "EXT_paint"]);
    doc["materials"][0]["extensions"] = json!({"EXT_paint":{"texCoord":8}});
    doc["extras"] = json!({"animations":[{}],"nodes":[{"skin":0}],"extensions":{"EXT_hidden":{}}});
    let source = glb(&doc);
    let result = decode_authored_glb(&source).unwrap();
    let mut observed = result
        .diagnostics
        .iter()
        .map(|d| {
            assert_eq!(d.code, "ignored_gltf_feature");
            (d.path.as_str(), d.feature.as_str())
        })
        .collect::<Vec<_>>();
    observed.sort_unstable();
    assert_eq!(
        observed,
        [
            ("cameras", "cameras"),
            ("extensionsUsed[1]", "EXT_paint"),
            ("materials[0].extensions.EXT_paint", "EXT_paint"),
            ("nodes[0].extensions.EXT_paint", "EXT_paint"),
            ("nodes[1].camera", "camera"),
        ]
    );
    assert_eq!(
        decode_authored_glb(&source).unwrap().diagnostics,
        result.diagnostics
    );
    doc["extensionsRequired"] = json!(["KHR_materials_unlit", "EXT_paint"]);
    let err = refused(&doc, "gltf_required_extension", "extensionsRequired[1]");
    assert_eq!(err.authored_refusal().unwrap().got, "EXT_paint");
    assert!(decode_glb_bytes(&glb(&doc)).is_ok());
}

#[test]
fn static_admission_refuses_each_deformation_path_before_decoding_geometry() {
    for (pointer, field, path) in [
        ("", "skins", "skins"),
        ("", "animations", "animations"),
        ("/nodes/0", "skin", "nodes[0].skin"),
        ("/nodes/1", "weights", "nodes[1].weights"),
        ("/meshes/0", "weights", "meshes[0].weights"),
        (
            "/meshes/0/primitives/2",
            "targets",
            "meshes[0].primitives[2].targets",
        ),
    ] {
        let mut doc = model();
        doc.pointer_mut(pointer).unwrap()[field] = json!([{}]);
        assert!(decode_glb_bytes(&glb(&doc)).is_ok());
        refused(&doc, "unsupported_gltf_feature", path);
        doc.pointer_mut(pointer).unwrap()[field] = Value::Null;
        doc["accessors"][0]["count"] = json!(1);
        refused(&doc, "unsupported_gltf_feature", path);
    }
}

#[test]
fn every_material_texture_selector_requires_set_zero() {
    let mut doc = model();
    // Three unit triangle UVs as little-endian f32 pairs and a one-pixel RGBA PNG.
    doc["buffers"].as_array_mut().unwrap().push(json!({
        "uri":"data:application/octet-stream;base64,AAAAAAAAAAAAAIA/AAAAAAAAAAAAAIA/",
        "byteLength":24
    }));
    doc["bufferViews"]
        .as_array_mut()
        .unwrap()
        .push(json!({"buffer":1,"byteLength":24}));
    doc["accessors"]
        .as_array_mut()
        .unwrap()
        .push(json!({"bufferView":1,"componentType":5126,"type":"VEC2","count":3}));
    for primitive in doc["meshes"][0]["primitives"].as_array_mut().unwrap() {
        primitive["attributes"]["TEXCOORD_0"] = json!(1);
    }
    doc["images"] = json!([{
        "uri":"data:image/png;base64,iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAYAAAAfFcSJAAAADUlEQVR4nGP476DwHwAGAAJfNM1AwAAAAABJRU5ErkJggg=="
    }]);
    doc["textures"] = json!([{"source":0}]);
    let slots = [
        "pbrMetallicRoughness/baseColorTexture",
        "pbrMetallicRoughness/metallicRoughnessTexture",
        "emissiveTexture",
        "normalTexture",
        "occlusionTexture",
    ];
    for path in slots {
        let mut slot = &mut doc["materials"][1];
        for key in path.split('/') {
            slot = &mut slot[key];
        }
        *slot = json!({"index":0,"texCoord":0});
    }
    let decoded = decode_authored_glb(&glb(&doc)).unwrap().document;
    let material = &decoded.materials[1];
    assert_eq!(decoded.images[0].rgba8, [255, 64, 32, 255]);
    assert_eq!(
        [
            material.base_color_image,
            material.metallic_roughness_image,
            material.emissive_image,
            material.normal_image,
            material.occlusion_image
        ],
        [Some(0); 5]
    );
    for slot in slots {
        let pointer = format!("/materials/1/{slot}/texCoord");
        let path = format!("materials[1].{}.texCoord", slot.replace('/', "."));
        for set in [1, 4_294_967_297_u64] {
            let mut invalid = doc.clone();
            *invalid.pointer_mut(&pointer).unwrap() = json!(set);
            let err = refused(&invalid, "unsupported_gltf_texcoord", &path);
            assert_eq!(err.authored_refusal().unwrap().got, set.to_string());
            assert!(matches!(err, GltfError::UnsupportedTexCoord(_)));
        }
    }
}

#[test]
fn references_and_missing_geometry_name_the_source_without_disclosing_uris() {
    let mut doc = model();
    doc["asset"]["version"] = json!("2.1");
    refused(&doc, "gltf_version", "asset.version");
    doc = model();
    doc["asset"]["minVersion"] = json!("2.1");
    refused(&doc, "gltf_version", "asset.minVersion");
    doc["asset"]["minVersion"] = json!("2.0");
    assert!(decode_authored_glb(&glb(&doc)).is_ok());
    doc["buffers"][0]["uri"] = json!("elsewhere/other.bin");
    let external = refused(&doc, "gltf_external_uri", "buffers[0].uri");
    assert!(!external.to_string().contains("elsewhere"));
    doc = model();
    doc["images"] = json!([{"uri":"elsewhere/albedo.png"}]);
    refused(&doc, "gltf_external_uri", "images[0].uri");
    doc["images"] = json!([{"uri":"data:image/jpeg;base64,abcd"}]);
    refused(&doc, "gltf_image_format", "images[0].uri");
    doc["images"] = json!([{"uri":"data:image/png;base64,abcd", "bufferView":0}]);
    refused(&doc, "gltf_image_source", "images[0]");
    doc["images"] = json!([{"bufferView":0,"mimeType":"image/jpeg"}]);
    refused(&doc, "gltf_image_format", "images[0].mimeType");
    doc = model();
    doc["meshes"][0]["primitives"][1]["mode"] = json!(1);
    refused(&doc, "gltf_primitive_mode", "meshes[0].primitives[1].mode");
    doc = model();
    doc["scenes"] = json!([{"nodes":[1]}, {"nodes":[]}]);
    doc["scene"] = json!(1);
    assert!(decode_glb_bytes(&glb(&doc)).is_ok());
    refused(&doc, "gltf_missing_geometry", "scenes[1].nodes");
}

#[test]
fn source_lengths_are_checked_before_narrowing_including_the_header_and_actual_body() {
    const CAP: u64 = 160 * 1024 * 1024;
    assert_eq!(MAX_GLB_FILE_BYTES, CAP);
    for n in [0, CAP - 1, CAP] {
        check_glb_file_bytes(n).unwrap();
    }
    for n in [CAP + 1, u64::from(u32::MAX), 1_u64 << 32, u64::MAX] {
        let error = check_glb_file_bytes(n).unwrap_err();
        let detail = error.authored_refusal().unwrap();
        assert_eq!(detail.code, "glb_file_too_large");
        assert_eq!(detail.got, n.to_string());
    }
    let mut bytes = glb(&model());
    bytes.extend_from_slice(&[0; 4]);
    assert!(decode_glb_bytes(&bytes).is_ok());
    assert!(matches!(
        decode_authored_glb(&bytes),
        Err(GltfError::InvalidGlbHeader(_))
    ));
    bytes[8..12].copy_from_slice(&u32::try_from(CAP).unwrap().to_le_bytes());
    assert!(matches!(
        decode_authored_glb(&bytes),
        Err(GltfError::InvalidGlbHeader(_))
    ));
    bytes[8..12].copy_from_slice(&u32::try_from(CAP + 1).unwrap().to_le_bytes());
    for source in [&bytes[..12], &bytes] {
        let error = decode_authored_glb(source).unwrap_err();
        assert_eq!(error.authored_refusal().unwrap().code, "glb_file_too_large");
    }
}

#[test]
fn tighter_streaming_preflight_still_runs_before_the_authored_policy() {
    let mut doc = model();
    doc["skins"] = json!([]);
    doc["nodes"] = Value::Array(vec![json!({}); MAX_GLTF_NODES.checked_add(1).unwrap()]);
    assert!(matches!(
        decode_authored_glb(&glb(&doc)),
        Err(GltfError::LimitExceeded(_))
    ));
    doc = model();
    let mut extras = Value::Null;
    for _ in 0..MAX_GLTF_JSON_DEPTH {
        extras = json!([extras]);
    }
    doc["extras"] = extras;
    assert!(matches!(
        decode_authored_glb(&glb(&doc)),
        Err(GltfError::LimitExceeded(_))
    ));
    doc = model();
    doc["extensionsUsed"] = Value::Array(vec![json!("EXT_x"); 513]);
    assert!(matches!(
        decode_authored_glb(&glb(&doc)),
        Err(GltfError::LimitExceeded(_))
    ));
}
