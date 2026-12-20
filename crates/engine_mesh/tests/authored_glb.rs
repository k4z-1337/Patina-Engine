//! Portable authored mesh admission. All source bytes and failures are generated in memory.
use engine_core::Color;
use engine_mesh::{
    AlphaMode3d, box_mesh,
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
    let mut triangle = Vec::new();
    for point in [Vec3::ZERO, Vec3::X, Vec3::Y] {
        for n in point.to_array() {
            triangle.extend_from_slice(&n.to_le_bytes());
        }
    }
    glb_with_bin(doc, &triangle)
}

fn glb_with_bin(doc: &Value, bin: &[u8]) -> Vec<u8> {
    let mut json = serde_json::to_vec(doc).unwrap();
    while !json.len().is_multiple_of(4) {
        json.push(b' ');
    }
    let json_size = u32::try_from(json.len()).unwrap();
    let bin_size = u32::try_from(bin.len()).unwrap();
    let len = json_size
        .checked_add(12 + 8 + 8)
        .unwrap()
        .checked_add(bin_size)
        .unwrap();
    let mut bytes = Vec::new();
    bytes.extend_from_slice(b"glTF");
    for n in [2, len, json_size] {
        bytes.extend_from_slice(&n.to_le_bytes());
    }
    bytes.extend_from_slice(b"JSON");
    bytes.extend_from_slice(&json);
    bytes.extend_from_slice(&bin_size.to_le_bytes());
    bytes.extend_from_slice(b"BIN\0");
    bytes.extend_from_slice(bin);
    assert_eq!(bytes.len(), usize::try_from(len).unwrap());
    bytes
}

fn refused(doc: &Value, code: &str, path: &str) -> GltfError {
    refused_bytes(&glb(doc), code, path)
}

fn refused_bytes(bytes: &[u8], code: &str, path: &str) -> GltfError {
    let error = decode_authored_glb(bytes).unwrap_err();
    let detail = error
        .authored_refusal()
        .unwrap_or_else(|| panic!("{error}"));
    assert_eq!(detail.code, code);
    assert_eq!(detail.path, path);
    assert!(!detail.got.is_empty() && !detail.expected.is_empty() && !detail.hint.is_empty());
    error
}

#[test]
fn authored_attributes_are_checked_before_normal_or_tangent_generation() {
    // The last word of each vertex is padding. A decoder that scans the raw
    // buffer for nonfinite floats instead of decoding attributes would fail here.
    for (semantic, kind, lane) in [
        ("POSITION", "VEC3", 2),
        ("NORMAL", "VEC3", 1),
        ("TEXCOORD_0", "VEC2", 0),
        ("TANGENT", "VEC4", 3),
        ("COLOR_0", "VEC4", 3),
    ] {
        let mut doc = model();
        doc["buffers"][0]["byteLength"] = json!(96);
        doc["bufferViews"][0] = json!({"buffer":0,"byteLength":96,"byteStride":32});
        doc["accessors"].as_array_mut().unwrap().push(json!({
            "bufferView":0, "byteOffset":12, "componentType":5126, "type":kind, "count":3
        }));
        if semantic == "POSITION" {
            doc["accessors"][1]["min"] = json!([0, 0, 0]);
            doc["accessors"][1]["max"] = json!([1, 1, 0]);
        }
        doc["meshes"][0]["primitives"][1]["attributes"][semantic] = json!(1);
        let mut bin = Vec::new();
        for point in [Vec3::ZERO, Vec3::X, Vec3::Y] {
            let values = match semantic {
                "POSITION" => point.extend(0.).to_array(),
                "NORMAL" => [0., 0., 1., 0.],
                "TANGENT" => [1., 0., 0., 1.],
                _ => [1.; 4],
            };
            for x in point.to_array().into_iter().chain(values).chain([f32::NAN]) {
                bin.extend_from_slice(&x.to_le_bytes());
            }
        }
        decode_authored_glb(&glb_with_bin(&doc, &bin)).unwrap();
        // Zero a direction or its handedness while keeping every value finite.
        let direction_offsets: &[usize] = match semantic {
            "NORMAL" => &[20],
            "TANGENT" => &[12, 24],
            _ => &[],
        };
        for &offset in direction_offsets {
            let mut zeroed = bin.clone();
            zeroed[offset..][..4].copy_from_slice(&0_f32.to_le_bytes());
            let bytes = glb_with_bin(&doc, &zeroed);
            refused_bytes(
                &bytes,
                "gltf_invalid_direction",
                &format!("meshes[0].primitives[1].attributes.{semantic}"),
            );
            decode_glb_bytes(&bytes).unwrap();
        }
        for value in [f32::NAN, f32::INFINITY, f32::NEG_INFINITY] {
            let offset = 2 * 32 + 12 + 4 * lane;
            bin[offset..][..4].copy_from_slice(&value.to_le_bytes());
            let bytes = glb_with_bin(&doc, &bin);
            let err = refused_bytes(
                &bytes,
                "gltf_nonfinite_attribute",
                &format!("meshes[0].primitives[1].attributes.{semantic}"),
            );
            assert!(
                err.authored_refusal()
                    .unwrap()
                    .got
                    .starts_with(&format!("vertex 2 component {lane} "))
            );
            let generic = decode_glb_bytes(&bytes).unwrap();
            if semantic == "NORMAL" {
                assert!(
                    generic.meshes[0].vertices[5]
                        .normal
                        .iter()
                        .all(|x| x.is_finite())
                );
            }
        }
    }
}

#[test]
fn authored_geometry_checks_unindexed_vertices_and_finite_positions_with_overflowing_bounds() {
    let mut doc = model();
    doc["buffers"][0]["byteLength"] = json!(52);
    doc["bufferViews"] =
        json!([{"buffer":0,"byteLength":48},{"buffer":0,"byteOffset":48,"byteLength":3}]);
    doc["accessors"][0]["count"] = json!(4);
    doc["accessors"][0]["max"] = json!([1, 1, 1]);
    doc["accessors"]
        .as_array_mut()
        .unwrap()
        .push(json!({"bufferView":1,"componentType":5121,"type":"SCALAR","count":3}));
    for primitive in doc["meshes"][0]["primitives"].as_array_mut().unwrap() {
        primitive["indices"] = json!(1);
    }
    let mut bin = Vec::new();
    for point in [Vec3::ZERO, Vec3::X, Vec3::Y, Vec3::Z] {
        for x in point.to_array() {
            bin.extend_from_slice(&x.to_le_bytes());
        }
    }
    bin.extend_from_slice(&[0, 1, 2, 0]);
    decode_authored_glb(&glb_with_bin(&doc, &bin)).unwrap();
    bin[36..40].copy_from_slice(&f32::NAN.to_le_bytes());
    refused_bytes(
        &glb_with_bin(&doc, &bin),
        "gltf_nonfinite_attribute",
        "meshes[0].primitives[0].attributes.POSITION",
    );
    bin[36..40].copy_from_slice(&1e20_f32.to_le_bytes());
    doc["accessors"][0]["max"] = json!([1e20_f32, 1, 1]);
    let bytes = glb_with_bin(&doc, &bin);
    let generic = decode_glb_bytes(&bytes).unwrap();
    assert!(generic.meshes[0].aabb.is_valid());
    assert!(generic.meshes[0].bounding_sphere.radius.is_infinite());
    refused_bytes(&bytes, "gltf_invalid_bounds", "meshes[0]");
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

const TEXTURE_SLOTS: [&str; 5] = [
    "pbrMetallicRoughness/baseColorTexture",
    "pbrMetallicRoughness/metallicRoughnessTexture",
    "emissiveTexture",
    "normalTexture",
    "occlusionTexture",
];

fn textured_model() -> Value {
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
    for path in TEXTURE_SLOTS {
        let mut slot = &mut doc["materials"][1];
        for key in path.split('/') {
            slot = &mut slot[key];
        }
        *slot = json!({"index":0,"texCoord":0});
    }
    doc
}

#[test]
fn every_material_texture_selector_requires_set_zero() {
    let mut doc = textured_model();
    // Give each slot a distinct image index in a different order from its
    // texture index so an accidental swap is observable even with one PNG.
    doc["images"] = Value::Array(vec![doc["images"][0].clone(); 5]);
    let sources = [4_u32, 2, 3, 1, 0];
    doc["textures"] = json!(sources.map(|source| json!({"source":source})));
    for (index, slot) in (0_u32..).zip(TEXTURE_SLOTS) {
        *doc.pointer_mut(&format!("/materials/1/{slot}/index"))
            .unwrap() = json!(index);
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
        sources.map(|i| Some(usize::try_from(i).unwrap()))
    );
    for slot in TEXTURE_SLOTS {
        let pointer = format!("/materials/1/{slot}/texCoord");
        let path = format!("materials[1].{}.texCoord", slot.replace('/', "."));
        for set in [1, 4_294_967_297_u64] {
            let mut invalid = doc.clone();
            *invalid.pointer_mut(&pointer).unwrap() = json!(set);
            let err = refused(&invalid, "unsupported_gltf_texcoord", &path);
            assert_eq!(err.authored_refusal().unwrap().got, set.to_string());
            assert!(matches!(err, GltfError::UnsupportedTexCoord(_)));
            assert!(decode_glb_bytes(&glb(&invalid)).is_ok());
        }
    }
}

#[test]
fn authored_materials_validate_the_source_before_rounding_to_f32() {
    let mut doc = textured_model();
    let mat = &mut doc["materials"][1];
    mat["alphaMode"] = json!("MASK");
    mat["alphaCutoff"] = json!(1.5);
    mat["normalTexture"]["scale"] = json!(-0.5);
    mat["occlusionTexture"]["strength"] = json!(0);
    mat["emissiveFactor"] = json!([0, 0.5, 1]);
    let pbr = &mut mat["pbrMetallicRoughness"];
    pbr["baseColorFactor"] = json!([1, 0, 0, 1]);
    pbr["metallicFactor"] = json!(0);
    pbr["roughnessFactor"] = json!(1);
    let valid = decode_authored_glb(&glb(&doc)).unwrap().document;
    let material = &valid.materials[1].material;
    assert_eq!(material.alpha_mode, AlphaMode3d::Mask(1.5));
    assert_eq!(
        (material.normal_scale, material.occlusion_strength),
        (-0.5, 0.0)
    );
    assert_eq!((material.metallic, material.roughness), (0.0, 1.0));

    for (field, component, bad) in [
        ("pbrMetallicRoughness.metallicFactor", None, -0.1),
        ("pbrMetallicRoughness.roughnessFactor", None, 1.00000001),
        ("pbrMetallicRoughness.baseColorFactor", Some(0_u32), -0.1),
        ("pbrMetallicRoughness.baseColorFactor", Some(3), 1.00000001),
        ("emissiveFactor", Some(1), 1.25),
        ("occlusionTexture.strength", None, -0.1),
        ("normalTexture.scale", None, 1e40),
        ("alphaCutoff", None, -1e-50),
    ] {
        let mut invalid = doc.clone();
        let mut path = format!("materials[1].{field}");
        let mut value = invalid["materials"][1]
            .pointer_mut(&format!("/{}", field.replace('.', "/")))
            .unwrap();
        if let Some(i) = component {
            value = &mut value[usize::try_from(i).unwrap()];
            path = format!("{path}[{i}]");
        }
        *value = json!(bad);
        refused(&invalid, "gltf_material_factor", &path);
    }

    for (name, mode) in [
        ("OPAQUE", AlphaMode3d::Opaque),
        ("BLEND", AlphaMode3d::Blend),
    ] {
        doc["materials"][1]["alphaMode"] = json!(name);
        let result = decode_authored_glb(&glb(&doc)).unwrap();
        assert_eq!(result.document.materials[1].material.alpha_mode, mode);
    }
    doc["materials"][1]["alphaMode"] = json!("mask");
    refused(&doc, "gltf_alpha_mode", "materials[1].alphaMode");
    let legacy = decode_glb_bytes(&glb(&doc)).unwrap();
    assert_eq!(legacy.materials[1].material.alpha_mode, AlphaMode3d::Opaque);
}

#[test]
fn referenced_textures_require_a_real_index_and_image_source() {
    let doc = textured_model();
    for slot in TEXTURE_SLOTS {
        let path = format!("materials[1].{}.index", slot.replace('/', "."));
        let mut invalid = doc.clone();
        let pointer = format!("/materials/1/{slot}");
        *invalid.pointer_mut(&pointer).unwrap() = json!({});
        refused(&invalid, "gltf_texture_index", &path);
        assert!(decode_glb_bytes(&glb(&invalid)).is_ok());
        *invalid.pointer_mut(&pointer).unwrap() = json!({"index":1});
        refused(&invalid, "gltf_texture_index", &path);
        assert!(matches!(
            decode_glb_bytes(&glb(&invalid)),
            Err(GltfError::InvalidReference(_))
        ));
    }

    let mut invalid = doc;
    invalid["textures"][0] = json!({});
    refused(&invalid, "gltf_texture_source", "textures[0].source");
    let legacy = decode_glb_bytes(&glb(&invalid)).unwrap();
    assert_eq!(legacy.materials[1].base_color_image, None);
    invalid["textures"][0]["source"] = json!(1);
    refused(&invalid, "gltf_texture_source", "textures[0].source");
    assert!(matches!(
        decode_glb_bytes(&glb(&invalid)),
        Err(GltfError::InvalidReference(_))
    ));
}

#[test]
fn material_references_cannot_wrap_or_fall_back_to_slot_zero() {
    let mut doc = textured_model();
    for value in [Value::Null, json!(1_u64 << 32), json!(u64::MAX)] {
        doc["textures"][0]["source"] = value.clone();
        refused(&doc, "gltf_texture_source", "textures[0].source");
        doc["textures"][0]["source"] = json!(0);
        doc["materials"][1]["normalTexture"]["index"] = value.clone();
        refused(
            &doc,
            "gltf_texture_index",
            "materials[1].normalTexture.index",
        );
        doc["materials"][1]["normalTexture"]["index"] = json!(0);
        doc["meshes"][0]["primitives"][0]["material"] = value.clone();
        let error = refused(
            &doc,
            "gltf_material_index",
            "meshes[0].primitives[0].material",
        );
        assert_eq!(error.authored_refusal().unwrap().got, value.to_string());
        let generic = decode_glb_bytes(&glb(&doc));
        if value.is_null() {
            assert!(generic.is_ok());
        } else {
            assert!(matches!(generic, Err(GltfError::InvalidReference(_))));
        }
        doc["meshes"][0]["primitives"][0]["material"] = json!(1);
    }
}

#[test]
fn policy_errors_keep_string_previews_short_and_printable() {
    let hostile = "\u{001b}\n\t\u{007f}".repeat(1024);
    for (pointer, value, code) in [
        ("/asset/version", hostile.clone(), "gltf_version"),
        ("/materials/1/alphaMode", hostile, "gltf_alpha_mode"),
        (
            "/extensionsRequired/0",
            "X".repeat(128),
            "gltf_required_extension",
        ),
    ] {
        let mut doc = model();
        doc["materials"][1]["alphaMode"] = json!("BLEND");
        *doc.pointer_mut(pointer).unwrap() = json!(value);
        let error = decode_authored_glb(&glb(&doc)).unwrap_err();
        assert_eq!(error.authored_refusal().unwrap().code, code);
        let message = error.to_string();
        assert!(message.len() < 200, "{message:?}");
        assert!(
            message.bytes().all(|b| (0x20..=0x7e).contains(&b)),
            "{message:?}"
        );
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
        assert_eq!(detail.path, "file");
        assert_eq!(detail.expected, "at most 160 MiB");
        assert_eq!(detail.got, n.to_string());
    }
    let mut bytes = glb(&model());
    bytes.extend_from_slice(&[0; 4]);
    assert!(decode_glb_bytes(&bytes).is_ok());
    refused_bytes(&bytes, "glb_length_mismatch", "header.length");
    bytes[8..12].copy_from_slice(&u32::try_from(CAP).unwrap().to_le_bytes());
    refused_bytes(&bytes, "glb_length_mismatch", "header.length");
    assert!(matches!(
        decode_glb_bytes(&bytes),
        Err(GltfError::InvalidGlbHeader(_))
    ));
    bytes[8..12].copy_from_slice(&u32::try_from(CAP + 1).unwrap().to_le_bytes());
    for source in [&bytes[..12], &bytes] {
        let error = refused_bytes(source, "glb_file_too_large", "header.length");
        let detail = error.authored_refusal().unwrap();
        assert_eq!(detail.got, (CAP + 1).to_string());
        assert!(matches!(
            decode_glb_bytes(source),
            Err(GltfError::InvalidGlbHeader(_))
        ));
    }
}

#[test]
#[ignore = "allocates 160 MiB + 1 to prove the received-byte limit on a real slice"]
fn received_size_limit_precedes_a_smaller_declared_length() {
    let received = MAX_GLB_FILE_BYTES.checked_add(1).unwrap();
    let mut bytes = glb(&model());
    let end_of_bin = bytes.len();
    // Keep the valid, much smaller header length as the backing slice grows.
    bytes.resize(usize::try_from(received).unwrap(), 0);
    let cap = usize::try_from(MAX_GLB_FILE_BYTES).unwrap();
    refused_bytes(&bytes[..cap], "glb_length_mismatch", "header.length");
    let error = refused_bytes(&bytes, "glb_file_too_large", "file");
    assert_eq!(error.authored_refusal().unwrap().got, received.to_string());
    decode_glb_bytes(&bytes).unwrap();

    // Use the same allocation to prove that the limit itself is inclusive.
    // An opaque chunk fills the file without exceeding the smaller BIN limit.
    let exact = &mut bytes[..cap];
    update_file_length(exact);
    let (header, payload) = exact[end_of_bin..].split_at_mut(8);
    header[..4].copy_from_slice(&u32::try_from(payload.len()).unwrap().to_le_bytes());
    header[4..].copy_from_slice(b"XTRA");
    let result = decode_authored_glb(exact).unwrap();
    assert_eq!(result.document.meshes.len(), 1);
    assert_eq!(result.diagnostics.len(), 1);
    assert_eq!(result.diagnostics[0].path, "chunks[2]");
}

const EXTRA_CHUNK: &[u8] = b"\x04\0\0\0XTRAdata";

fn update_file_length(bytes: &mut [u8]) {
    let len = u32::try_from(bytes.len()).unwrap();
    bytes[8..12].copy_from_slice(&len.to_le_bytes());
}

fn only_authored_rejects_framing(bytes: &[u8], code: &str, path: &str) {
    decode_glb_bytes(bytes).unwrap();
    refused_bytes(bytes, code, path);
}

#[test]
fn authored_chunks_require_aligned_complete_headers_and_unique_ordered_payloads() {
    let original = glb(&model());
    let bin = original.len().checked_sub(8 + 36).unwrap();
    assert_eq!(&original[bin..][..8], b"\x24\0\0\0BIN\0");
    // A complete, aligned unknown chunk is allowed after the core chunks.
    let mut extended = original.clone();
    extended.extend_from_slice(EXTRA_CHUNK);
    update_file_length(&mut extended);
    let notices = decode_authored_glb(&extended).unwrap().diagnostics;
    assert_eq!(notices.len(), 1);
    assert_eq!(notices[0].code, "ignored_gltf_feature");
    assert_eq!(notices[0].path, "chunks[2]");
    assert_eq!(notices[0].feature, "GLB chunk 0x41525458");
    for (offset, path) in [(12, "chunks[0]"), (bin, "chunks[2]")] {
        let mut invalid = original.clone();
        invalid.splice(offset..offset, EXTRA_CHUNK.iter().copied());
        update_file_length(&mut invalid);
        only_authored_rejects_framing(&invalid, "glb_chunk_layout", path);
    }
    for tail in [
        &original[12..bin],                  // duplicate JSON
        &original[bin..],                    // duplicate BIN
        b"\x04\0\0\0",                       // truncated chunk header
        b"\x01\0\0\0XTRA!\x03\0\0\0XTRA???", // unaligned chunks in an aligned file
    ] {
        let mut invalid = original.clone();
        invalid.extend_from_slice(tail);
        update_file_length(&mut invalid);
        only_authored_rejects_framing(&invalid, "glb_chunk_layout", "chunks[2]");
    }
    // Corrupt magic, version, or either chunk length. The aligned u32 lengths
    // overflow a 32-bit cursor or exceed the actual file.
    for offset in [0, 4, 12, bin] {
        let mut invalid = original.clone();
        invalid[offset..][..4].copy_from_slice(&(u32::MAX - 3).to_le_bytes());
        assert!(matches!(
            decode_authored_glb(&invalid),
            Err(GltfError::InvalidGlbHeader(_))
        ));
        assert!(matches!(
            decode_glb_bytes(&invalid),
            Err(GltfError::InvalidGlbHeader(_))
        ));
    }
}

#[test]
fn authored_bin_allows_only_zero_padding_to_the_next_word() {
    for logical in 36..=39_u32 {
        let mut doc = model();
        doc["buffers"][0]["byteLength"] = json!(logical);
        let mut bytes = glb(&doc);
        let bin = bytes.len().checked_sub(8 + 36).unwrap();
        bytes[bin..][..4].copy_from_slice(&40_u32.to_le_bytes());
        bytes.extend_from_slice(&[0; 4]);
        update_file_length(&mut bytes);
        if logical == 36 {
            only_authored_rejects_framing(&bytes, "glb_bin_padding", "chunks[1].padding");
        } else {
            // Unused bytes inside buffer.byteLength are payload and may be nonzero.
            let data = &mut bytes[bin..][8..];
            let logical = usize::try_from(logical).unwrap();
            data[36..logical].fill(255);
            decode_authored_glb(&bytes).unwrap();
            *bytes.last_mut().unwrap() = 1;
            only_authored_rejects_framing(&bytes, "glb_bin_padding", "chunks[1].padding");
        }
    }
}

#[test]
fn ignored_feature_diagnostics_are_complete_through_8192_and_never_truncated() {
    let mut doc = model();
    // 64 declared names plus 127 nodes with one location for each name.
    let extensions = (0..64_u32)
        .map(|i| (format!("EXT_mark_{i:02}"), json!({})))
        .collect::<serde_json::Map<_, _>>();
    doc["extensionsUsed"]
        .as_array_mut()
        .unwrap()
        .extend(extensions.keys().cloned().map(Value::String));
    let node = json!({"extensions":extensions});
    doc["nodes"]
        .as_array_mut()
        .unwrap()
        .extend(std::iter::repeat_n(node, 127));
    let evidence = decode_authored_glb(&glb(&doc)).unwrap().diagnostics;
    assert_eq!(evidence.len(), 8192);
    assert!(evidence.iter().all(|d| d.code == "ignored_gltf_feature"));
    let paths = evidence
        .iter()
        .map(|d| &d.path)
        .collect::<std::collections::BTreeSet<_>>();
    assert_eq!(paths.len(), 8192);
    assert!(
        evidence
            .iter()
            .any(|d| d.path == "nodes[128].extensions.EXT_mark_63" && d.feature == "EXT_mark_63")
    );

    // Unknown GLB chunks and optional JSON features share one diagnostic budget.
    let mut combined = glb(&doc);
    combined.extend_from_slice(EXTRA_CHUNK);
    update_file_length(&mut combined);
    refused_bytes(&combined, "gltf_diagnostics_limit", "diagnostics[8192]");
    doc["nodes"][128]["extensions"]
        .as_object_mut()
        .unwrap()
        .remove("EXT_mark_63")
        .unwrap();
    let mut combined = glb(&doc);
    combined.extend_from_slice(EXTRA_CHUNK);
    update_file_length(&mut combined);
    let mixed = decode_authored_glb(&combined).unwrap().diagnostics;
    assert_eq!(mixed.len(), 8192);
    assert!(mixed.iter().any(|d| d.path == "chunks[2]"));

    doc["extensions"] = json!({"EXT_mark_00":{}, "EXT_mark_01":{}});
    let bytes = glb(&doc);
    decode_glb_bytes(&bytes).unwrap();
    refused_bytes(&bytes, "gltf_diagnostics_limit", "diagnostics[8192]");
}

#[test]
fn authored_name_limit_counts_utf8_bytes_and_reports_the_containing_object() {
    let mut doc = model();
    let valid = "X".repeat(128);
    let over = format!("{}é", "X".repeat(127));
    doc["extensionsUsed"] = json!([valid.as_str(), "KHR_materials_unlit"]);
    let result = decode_authored_glb(&glb(&doc)).unwrap();
    assert_eq!(result.diagnostics[0].path, "extensionsUsed[0]");
    doc["extensionsUsed"][0] = json!(over.as_str());
    let error = refused(&doc, "gltf_name_too_long", "extensionsUsed[0]");
    assert_eq!(error.authored_refusal().unwrap().got, "129 bytes");
    let mut doc = model();
    doc["extensionsRequired"][0] = json!(over.as_str());
    refused(&doc, "gltf_name_too_long", "extensionsRequired[0]");
    let mut doc = model();
    doc["asset"]["minVersion"] = json!(over.as_str());
    refused(&doc, "gltf_name_too_long", "asset.minVersion");
    let mut doc = model();
    doc[over.as_str()] = json!({});
    refused(&doc, "gltf_name_too_long", "json");

    let mut doc = model();
    doc["extensionsUsed"] = json!([valid.as_str(), "KHR_materials_unlit"]);
    doc["nodes"][0]["extensions"][valid.as_str()] = json!({});
    decode_authored_glb(&glb(&doc)).unwrap();
    doc["nodes"][0]["extensions"][over.as_str()] = json!({});
    refused(&doc, "gltf_name_too_long", "nodes[0].extensions");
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
    // The existing supported unlit name counts towards the list limit too.
    doc["extensionsUsed"]
        .as_array_mut()
        .unwrap()
        .extend((1..512_u32).map(|i| json!(format!("EXT_mark_{i}"))));
    let result = decode_authored_glb(&glb(&doc)).unwrap();
    assert_eq!(result.diagnostics.len(), 511);
    doc["extensionsUsed"]
        .as_array_mut()
        .unwrap()
        .push(json!("EXT_mark_512"));
    refused(&doc, "gltf_extension_limit", "extensionsUsed[512]");
}

#[test]
fn authored_transforms_refuse_undefined_rotations_and_singular_matrices() {
    let mut doc = model();
    let mut mixed = doc.clone();
    mixed["nodes"][0]["matrix"] = json!(glam::Mat4::IDENTITY.to_cols_array());
    refused(&mixed, "gltf_invalid_transform", "nodes[0].matrix");
    assert!(decode_glb_bytes(&glb(&mixed)).is_ok());
    for rotation in [
        json!([0, 0, 0, 0]),
        json!([0, 0, 0, 2]),
        // The first fails only before f32 rounding, the second only after.
        json!([0, 0, 0, 1.00005]),
        json!([0, 0, 0, 0.99995]),
        json!([1e30, 1e30, 1e30, 1e30]),
    ] {
        doc["nodes"][0]["rotation"] = rotation;
        refused(&doc, "gltf_invalid_transform", "nodes[0].rotation");
    }
    doc["nodes"][0] = json!({
        "mesh":0, "matrix":[1,0,0,0, 0,0,0,0, 0,0,1,0, 0,1,0,1]
    });
    refused(&doc, "gltf_invalid_transform", "nodes[0].matrix");
}

#[test]
fn authored_transforms_distinguish_local_shear_from_composition() {
    let mut doc = model();
    doc["nodes"][0] = json!({
        "mesh":0, "matrix":[1,0,0,0, 1,1,0,0, 0,0,1,0, 0,0,0,1]
    });
    refused(&doc, "gltf_invalid_transform", "nodes[0].matrix");
    doc["nodes"][0] = json!({
        "mesh":0, "rotation":[0, 0, 0.3826834323650898, 0.9238795325112867]
    });
    doc["nodes"][1]["scale"] = json!([3, 1, 1]);
    let result = decode_authored_glb(&glb(&doc)).unwrap();
    let world = result.document.nodes[0].world_matrix;
    assert!(world.x_axis.dot(world.y_axis).abs() > 1.0);
}

#[test]
fn authored_transforms_refuse_overflow_at_the_composed_child() {
    let mut doc = model();
    doc["nodes"][0]["scale"] = json!([1e20, 1, 1]);
    doc["nodes"][1]["scale"] = json!([1e20, 1, 1]);
    let generic = decode_glb_bytes(&glb(&doc)).unwrap();
    assert!(generic.nodes[0].local_matrix.is_finite());
    assert!(generic.nodes[1].world_matrix.is_finite());
    assert!(!generic.nodes[0].world_matrix.is_finite());
    refused(&doc, "gltf_invalid_transform", "nodes[0]");
}

#[test]
fn authored_transforms_preserve_mirrored_and_zero_scale_trs_and_valid_matrices() {
    let mut doc = model();
    for scale in [-2.0_f32, 0.0] {
        doc["nodes"][0]["scale"] = json!([scale, 3, 4]);
        let bytes = glb(&doc);
        let generic = decode_glb_bytes(&bytes).unwrap();
        let authored = decode_authored_glb(&bytes).unwrap().document;
        let node = &authored.nodes[0];
        assert_eq!(node.local_transform.scale, Vec3::new(scale, 3., 4.));
        assert_eq!(node.mirrored_winding, scale < 0.);
        assert_eq!(node.world_matrix, generic.nodes[0].world_matrix);
        assert_eq!(
            node.world_matrix.transform_point3(Vec3::ONE),
            Vec3::new(2. + scale, 4., 4.)
        );
    }

    doc["nodes"][0] = json!({
        "mesh":0, "matrix":[0,2,0,0, -3,0,0,0, 0,0,4,0, 5,6,7,1]
    });
    let bytes = glb(&doc);
    let generic = decode_glb_bytes(&bytes).unwrap();
    let authored = decode_authored_glb(&bytes).unwrap().document;
    let node = &authored.nodes[0];
    assert!(!node.mirrored_winding);
    assert_eq!(node.world_matrix, generic.nodes[0].world_matrix);
    assert_eq!(
        node.world_matrix.transform_point3(Vec3::ONE),
        Vec3::new(4., 8., 11.)
    );
}

// Insert literal members into the JSON object so ordering and duplicate keys
// survive serialization. The triangle BIN and its offsets stay unchanged.
fn with_sampler_members(mut doc: Value, members: &str) -> Vec<u8> {
    doc.as_object_mut().unwrap().remove("textures");
    let mut bytes = glb(&doc);
    assert_eq!(bytes[20], b'{');
    let mut extra = format!("{members},").into_bytes();
    while !extra.len().is_multiple_of(4) {
        extra.push(b' ');
    }
    let json_size = u32::from_le_bytes(bytes[12..16].try_into().unwrap())
        .checked_add(u32::try_from(extra.len()).unwrap())
        .unwrap();
    bytes.splice(21..21, extra);
    bytes[12..16].copy_from_slice(&json_size.to_le_bytes());
    update_file_length(&mut bytes);
    bytes
}

#[test]
fn sampler_diagnostics_follow_explicit_texture_references_in_either_table_order() {
    let mut doc = textured_model();
    let material = &mut doc["materials"][1];
    material["normalTexture"]["index"] = json!(1);
    material["emissiveTexture"]["index"] = json!(2);
    material["occlusionTexture"]["index"] = json!(3);
    // Texture 0 serves two material slots. Textures 0 and 2 share sampler 1.
    // Texture 1 explicitly selects a default sampler, texture 3 omits it.
    let textures = r#""textures":[{"source":0,"sampler":1},{"sampler":0,"source":0},
        {"source":0,"sampler":1},{"source":0}]"#;
    let samplers = r#""samplers":[{},
        {"magFilter":9728,"minFilter":9987,"wrapS":33071,"wrapT":33648},
        {"wrapS":10497}]"#;
    for members in [
        format!("{samplers},{textures}"),
        format!("{textures},{samplers}"),
    ] {
        let bytes = with_sampler_members(doc.clone(), &members);
        let result = decode_authored_glb(&bytes).unwrap();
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
                ("textures[0].sampler", "samplers[1]"),
                ("textures[1].sampler", "samplers[0]"),
                ("textures[2].sampler", "samplers[1]"),
            ]
        );
        let generic = decode_glb_bytes(&bytes).unwrap();
        assert_eq!(result.document.images[0].rgba8, generic.images[0].rgba8);
        assert_eq!(result.document.materials[1].normal_image, Some(0));
    }
}

#[test]
fn authored_sampler_references_require_one_existing_unsigned_index() {
    let mut doc = textured_model();
    doc["textures"][0]["sampler"] = json!(0);
    let check = |bytes: &[u8]| {
        refused_bytes(bytes, "gltf_sampler_index", "textures[0].sampler");
        decode_glb_bytes(bytes).unwrap();
    };
    check(&glb(&doc));
    doc["samplers"] = json!([]);
    check(&glb(&doc));
    doc["samplers"] = json!([{}]);
    for bad in [
        json!(1),
        json!(1_u64 << 32),
        json!(u64::MAX),
        Value::Null,
        json!(-1),
        json!(0.5),
    ] {
        doc["textures"][0]["sampler"] = bad;
        check(&glb(&doc));
    }
    // Both indices resolve individually. Duplicating the field is the error.
    check(&with_sampler_members(
        textured_model(),
        r#""textures":[{"source":0,"sampler":0,"sampler":1}],"samplers":[{},{}]"#,
    ));
}

#[test]
fn null_node_transform_fields_cannot_silently_select_the_identity() {
    let mut doc = model();
    doc["nodes"][0] = json!({"mesh":0});
    let identity = decode_authored_glb(&glb(&doc)).unwrap().document;
    for field in ["matrix", "translation", "rotation", "scale"] {
        let mut invalid = doc.clone();
        invalid["nodes"][0][field] = Value::Null;
        refused(
            &invalid,
            "gltf_invalid_transform",
            &format!("nodes[0].{field}"),
        );
        let generic = decode_glb_bytes(&glb(&invalid)).unwrap();
        assert_eq!(
            generic.nodes[0].local_matrix,
            identity.nodes[0].local_matrix
        );
    }
}

#[test]
fn missing_geometry_distinguishes_an_empty_scene_table_from_implicit_roots() {
    let mut doc = model();
    doc.as_object_mut().unwrap().remove("scene");
    doc["scenes"] = json!([]);
    refused(&doc, "gltf_missing_geometry", "scenes");
    assert!(decode_glb_bytes(&glb(&doc)).unwrap().scene_roots.is_empty());

    doc.as_object_mut().unwrap().remove("scenes");
    let implicit = decode_authored_glb(&glb(&doc)).unwrap().document;
    assert_eq!(implicit.scene_roots, [1]);
    doc["nodes"][0].as_object_mut().unwrap().remove("mesh");
    refused(&doc, "gltf_missing_geometry", "nodes");
    assert_eq!(decode_glb_bytes(&glb(&doc)).unwrap().scene_roots, [1]);
}

#[test]
fn explicit_null_material_factors_are_distinct_from_omissions() {
    for field in [
        "pbrMetallicRoughness.baseColorFactor",
        "pbrMetallicRoughness.metallicFactor",
        "pbrMetallicRoughness.roughnessFactor",
        "emissiveFactor",
        "normalTexture.scale",
        "occlusionTexture.strength",
        "alphaCutoff",
    ] {
        let mut doc = textured_model();
        let mut value = &mut doc["materials"][1];
        for key in field.split('.') {
            value = &mut value[key];
        }
        *value = Value::Null;
        let err = refused(
            &doc,
            "gltf_material_factor",
            &format!("materials[1].{field}"),
        );
        assert_eq!(err.authored_refusal().unwrap().got, "null");
        decode_glb_bytes(&glb(&doc)).unwrap();
    }
}

#[test]
fn negative_and_fractional_texture_coordinates_cannot_select_set_zero() {
    let mut doc = textured_model();
    for slot in TEXTURE_SLOTS {
        let pointer = format!("/materials/1/{slot}/texCoord");
        let path = format!("materials[1].{}.texCoord", slot.replace('/', "."));
        for bad in [json!(-1), json!(0.5)] {
            *doc.pointer_mut(&pointer).unwrap() = bad;
            let err = refused(&doc, "unsupported_gltf_texcoord", &path);
            assert!(matches!(err, GltfError::UnsupportedTexCoord(_)));
            decode_glb_bytes(&glb(&doc)).unwrap();
        }
        *doc.pointer_mut(&pointer).unwrap() = json!(0);
    }
}
