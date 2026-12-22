//! GPU-free authored resolution from the exact in-memory source payload.
use engine_assets::{AssetEvent, AssetServer, ImageAsset};
use engine_core::{
    Color, Entity, GlobalTransform, InheritedVisibility, PreviousTransform,
    RenderOrderKey3d as Key, Resources, Transform, Visibility, World,
};
use engine_ecs::{Children, Name, Parent, propagate_hierarchy_3d};
use engine_mesh::{
    MAX_GLTF_HIERARCHY_DEPTH, MAX_HIERARCHY_DEPTH_3D, Mesh3d, MeshAsset, MeshRequest3d as Request,
    MeshSource3d as Source, StandardMaterial3d, resolve_meshes_3d, validate_meshes_3d,
};
use glam::Vec3;
use serde_json::{Value, json};

fn owner(world: &mut World, id: u64) -> Entity {
    world.spawn((Key::root(id), Transform::from_xyz(10., 0., 0.)))
}

fn model() -> Value {
    // One triangle (three f32 positions and UVs), a repeated material and a
    // one-pixel PNG in all five slots. Node 0 is outside the selected scene.
    let mut doc = json!({
        "asset":{"version":"2.0"},
        "buffers":[{"uri":"data:application/octet-stream;base64,AAAAAAAAAAAAAAAAAACAPwAAAAAAAAAAAAAAAAAAgD8AAAAAAAAAAAAAAAAAAIA/AAAAAAAAAAAAAIA/","byteLength":60}],
        "bufferViews":[{"buffer":0,"byteLength":36},{"buffer":0,"byteOffset":36,"byteLength":24}],
        "accessors":[{"bufferView":0,"componentType":5126,"type":"VEC3","count":3,"min":[0,0,0],"max":[1,1,0]},
                     {"bufferView":1,"componentType":5126,"type":"VEC2","count":3}],
        "images":[{"uri":"data:image/png;base64,iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAYAAAAfFcSJAAAADUlEQVR4nGP476DwHwAGAAJfNM1AwAAAAABJRU5ErkJggg=="}],
        "textures":[{"source":0}],
        "materials":[{"name":"Stone"},{"name":"Gold",
            "pbrMetallicRoughness":{"baseColorTexture":{"index":0},"metallicRoughnessTexture":{"index":0}},
            "emissiveTexture":{"index":0},"occlusionTexture":{"index":0},"normalTexture":{"index":0}}],
        "nodes":[{"name":"Unused","mesh":0},{"name":"Leaf","mesh":0,"translation":[0,2,0]},
                 {"name":"Parent","children":[1],"translation":[0,0,3]}],
        "scenes":[{"nodes":[0]},{"nodes":[2]}],"scene":1,
        "extensionsUsed":["EXT_example"]
    });
    let primitives: Vec<_> = [1, 0, 1]
        .into_iter()
        .map(|material| json!({"attributes":{"POSITION":0,"TEXCOORD_0":1},"material":material}))
        .collect();
    doc["meshes"] = json!([{"primitives":primitives}]);
    doc
}

fn encode(doc: &Value) -> Vec<u8> {
    let mut payload = serde_json::to_vec(doc).unwrap();
    while !payload.len().is_multiple_of(4) {
        payload.push(b' ');
    }
    let len = u32::try_from(payload.len()).unwrap();
    let mut bytes = Vec::from(b"glTF");
    for n in [2, len.checked_add(20).unwrap(), len] {
        bytes.extend_from_slice(&n.to_le_bytes());
    }
    bytes.extend_from_slice(b"JSON");
    bytes.extend(payload);
    bytes
}

fn glb(bytes: &[u8]) -> Source<'_> {
    Source::Glb {
        path: "art/test.glb",
        bytes,
    }
}

#[test]
fn selected_nodes_keep_hierarchy_slots_and_owner_settings_while_sharing_assets() {
    let bytes = encode(&model());
    let mut world = World::new();
    let mut assets = AssetServer::default();
    let later = owner(&mut world, u64::MAX);
    let first = owner(&mut world, 7);
    let sibling = world.spawn((Parent(first), Transform::IDENTITY));
    world
        .insert(first, (Children(vec![sibling]), Visibility::HIDDEN))
        .unwrap();
    let original = world.entity(first).unwrap().component_types().count();
    let mut tinted = Request::new(7, first, glb(&bytes));
    tinted.tint = Color::rgba(0.5, 0.75, 0.25, 0.5);
    tinted.cast_shadows = false;
    tinted.receive_shadows = false;
    let requests = [Request::new(u64::MAX, later, glb(&bytes)), tinted];
    let preview = validate_meshes_3d(&world, &requests).unwrap();
    assert_eq!(world.len(), 3);
    assert_eq!(preview.len(), 1);
    assert_eq!(preview[0].scene_entity, 7);
    assert_eq!(preview[0].detail.path, "extensionsUsed[0]");
    let resolved = resolve_meshes_3d(&mut world, &mut assets, &requests).unwrap();
    assert_eq!(resolved.diagnostics, preview);
    assert_eq!(world.len(), 7);
    assert_eq!(
        resolved.totals.source_bytes,
        u64::try_from(bytes.len()).unwrap()
    );
    assert_eq!(resolved.totals.image_bytes, 4);
    assert_eq!(resolved.totals.derived_nodes, 4);
    assert_eq!(resolved.totals.submeshes, 6);
    assert_eq!(resolved.totals.indices, 18);
    assert_eq!(resolved.totals.vertices, 18);
    assert!(!resolved.nodes().contains_key(&Key::glb(7, 0, 0)));
    let root = resolved.nodes()[&Key::glb(7, 2, 0)];
    let leaf = resolved.nodes()[&Key::glb(7, 1, 0)];
    assert_eq!(world.get::<&Parent>(root).unwrap().0, first);
    assert_eq!(world.get::<&Parent>(leaf).unwrap().0, root);
    assert_eq!(world.get::<&Children>(first).unwrap().0, [sibling, root]);
    assert_eq!(world.get::<&Children>(root).unwrap().0, [leaf]);
    assert_eq!(world.get::<&Name>(leaf).unwrap().0, "Leaf");
    assert_eq!(
        world.get::<&PreviousTransform>(leaf).unwrap().0,
        *world.get::<&Transform>(leaf).unwrap()
    );
    assert!(!world.get::<&InheritedVisibility>(leaf).unwrap().0);
    assert_eq!(
        world.get::<&GlobalTransform>(leaf).unwrap().translation(),
        Vec3::new(10., 2., 3.)
    );
    assert!(world.get::<&Mesh3d>(first).is_err());
    assert!(world.get::<&Mesh3d>(root).is_err());
    let other = resolved.nodes()[&Key::glb(u64::MAX, 1, 0)];
    {
        let a = world.get::<&Mesh3d>(leaf).unwrap();
        let b = world.get::<&Mesh3d>(other).unwrap();
        assert_eq!(a.tint, tinted.tint);
        assert!(!a.cast_shadows && !a.receive_shadows);
        assert!(b.cast_shadows && b.receive_shadows);
        assert_eq!(b.tint, Color::WHITE);
        assert_eq!(a.mesh, b.mesh);
        assert_eq!(a.materials, b.materials);
    }
    for (i, draw) in resolved.draws().iter().enumerate() {
        let id = if i < 3 { 7 } else { u64::MAX };
        assert_eq!(draw.key, Key::glb(id, 1, u32::try_from(i % 3).unwrap()));
        assert_eq!(draw.material_slot, [0, 1, 0][i % 3]);
        assert_eq!(draw.material_index, Some([1, 0, 1][i % 3]));
        let (_, handle) = draw.handles(&world).unwrap();
        let material = assets.get(&handle).unwrap();
        assert_eq!(
            material.label.as_deref(),
            Some(["Gold", "Stone", "Gold"][i % 3])
        );
    }
    resolved.check_resident(&world, &assets).unwrap();
    let (_, handle) = resolved.draws()[0].handles(&world).unwrap();
    let maps = assets.get(&handle).unwrap().texture_handles();
    assert!(maps.iter().all(Option::is_some));
    let texture = maps[4].unwrap().id();
    assert!(assets.unload(texture));
    let error = resolved.check_resident(&world, &assets).unwrap_err();
    assert_eq!(error.code, "mesh3d_asset_not_resident");
    assert_eq!(error.key, Key::glb(7, 1, 0));
    resolved.detach(&mut world);
    assert_eq!(world.len(), 3);
    assert_eq!(world.get::<&Children>(first).unwrap().0, [sibling]);
    assert_eq!(
        world.entity(first).unwrap().component_types().count(),
        original
    );
    assert!(world.get::<&Children>(later).is_err());
}

#[test]
fn a_different_asset_server_cannot_attest_to_residency_via_matching_local_ids() {
    let mut worlds = [World::new(), World::new()];
    let mut servers = [AssetServer::default(), AssetServer::default()];
    let mut sets = worlds
        .iter_mut()
        .zip(&mut servers)
        .map(|(world, server)| {
            let requests = [Request::new(7, owner(world, 7), Source::Box)];
            resolve_meshes_3d(world, server, &requests).unwrap()
        })
        .collect::<Vec<_>>();
    let first = sets[0].draws()[0].handles(&worlds[0]).unwrap();
    let second = sets[1].draws()[0].handles(&worlds[1]).unwrap();
    assert_eq!(first.0.id().raw(), second.0.id().raw());
    assert_eq!(first.1.id().raw(), second.1.id().raw());
    sets[0].check_resident(&worlds[0], &servers[0]).unwrap();
    let error = sets[0].check_resident(&worlds[0], &servers[1]).unwrap_err();
    assert_eq!(error.code, "mesh3d_asset_not_resident");
    assert_eq!(error.key, Key::root(7));

    let stale = sets.remove(0);
    let current = &sets[0];
    let draw = &stale.draws()[0];
    assert_eq!(draw.entity, current.draws()[0].entity);
    assert!(stale.check_resident(&worlds[1], &servers[1]).is_err());
    // Each foreign handle separately has exactly the expected numeric ID.
    for replacement in [
        Mesh3d::single(second.0.clone(), first.1.clone()),
        Mesh3d::single(first.0.clone(), second.1.clone()),
    ] {
        worlds[0].insert_one(draw.entity, replacement).unwrap();
        assert!(draw.handles(&worlds[0]).is_err());
        assert!(stale.check_resident(&worlds[0], &servers[0]).is_err());
    }
    // Even the very same handles in the other world cannot prove membership.
    worlds[1]
        .insert_one(draw.entity, Mesh3d::single(first.0, first.1))
        .unwrap();
    assert!(draw.handles(&worlds[1]).is_err());
    assert!(stale.check_resident(&worlds[1], &servers[0]).is_err());
    let entity = draw.entity;
    stale.detach(&mut worlds[1]);
    assert!(worlds[1].get::<&Mesh3d>(entity).is_ok());
    worlds[1]
        .insert_one(entity, Mesh3d::single(second.0, second.1))
        .unwrap();
    current.check_resident(&worlds[1], &servers[1]).unwrap();
}

#[test]
fn stale_detach_preserves_a_replacement_on_the_same_owner() {
    let mut world = World::new();
    let mut assets = AssetServer::default();
    let entity = owner(&mut world, 7);
    let req = Request::new(7, entity, Source::Box);
    let stale = resolve_meshes_3d(&mut world, &mut assets, &[req]).unwrap();
    world.remove_one::<Mesh3d>(entity).unwrap();
    let current = resolve_meshes_3d(&mut world, &mut assets, &[req]).unwrap();
    assert!(stale.draws()[0].handles(&world).is_err());
    stale.detach(&mut world);
    current.check_resident(&world, &assets).unwrap();
    current.detach(&mut world);
    assert_eq!(world.entity(entity).unwrap().component_types().count(), 2);
}

#[test]
fn changed_derived_binding_blocks_the_entire_detach_including_sibling_owners() {
    let bytes = encode(&model());
    for replace_material in [false, true] {
        let mut world = World::new();
        let mut assets = AssetServer::default();
        let sibling = owner(&mut world, 1);
        let owner = owner(&mut world, 7);
        let requests = [
            Request::new(1, sibling, Source::Box),
            Request::new(7, owner, glb(&bytes)),
        ];
        let batch = resolve_meshes_3d(&mut world, &mut assets, &requests).unwrap();
        let root = batch.nodes()[&Key::glb(7, 2, 0)];
        let leaf = batch.nodes()[&Key::glb(7, 1, 0)];
        if replace_material {
            // This other material is also resident on the same server.
            let mut mesh = world.get::<&mut Mesh3d>(leaf).unwrap();
            mesh.materials[1] = mesh.materials[0].clone();
        } else {
            // Non-drawing intermediate nodes also belong to the attachment.
            world.insert_one(root, Key::glb(7, 3, 0)).unwrap();
        }
        let error = batch.check_resident(&world, &assets).unwrap_err();
        assert_eq!(error.code, "mesh3d_asset_not_resident");
        assert_eq!(error.key.scene_entity, 7);
        batch.detach(&mut world);
        assert_eq!(world.len(), 4);
        assert!(world.get::<&Mesh3d>(sibling).is_ok());
        assert_eq!(world.get::<&Children>(owner).unwrap().0, [root]);
        assert_eq!(world.get::<&Children>(root).unwrap().0, [leaf]);
        assert_eq!(world.get::<&Parent>(leaf).unwrap().0, root);
        assert!(world.get::<&Mesh3d>(leaf).is_ok());
    }
}

#[test]
fn newer_child_on_a_derived_parent_is_never_orphaned() {
    let bytes = encode(&model());
    let mut world = World::new();
    let mut assets = AssetServer::default();
    let owner = owner(&mut world, 7);
    let req = Request::new(7, owner, glb(&bytes));
    let batch = resolve_meshes_3d(&mut world, &mut assets, &[req]).unwrap();
    let root = batch.nodes()[&Key::glb(7, 2, 0)];
    let child = world.spawn((Parent(root),));
    batch.detach(&mut world);
    assert_eq!(world.len(), 4);
    assert_eq!(world.get::<&Parent>(child).unwrap().0, root);
    assert_eq!(world.get::<&Children>(owner).unwrap().0, [root]);
}

#[test]
fn primitives_attach_in_place_and_share_the_default_pbr_material() {
    let mut world = World::new();
    let mut assets = AssetServer::default();
    let mut requests = Vec::new();
    for (id, source) in [
        (4, Source::Box),
        (1, Source::Box),
        (3, Source::Sphere),
        (2, Source::Plane),
    ] {
        requests.push(Request::new(id, owner(&mut world, id), source));
    }
    let batch = resolve_meshes_3d(&mut world, &mut assets, &requests).unwrap();
    assert_eq!(world.len(), 4);
    assert!(batch.nodes().is_empty());
    assert_eq!(batch.totals.derived_nodes, 0);
    let handles = batch
        .draws()
        .iter()
        .map(|d| d.handles(&world).unwrap())
        .collect::<Vec<_>>();
    assert_eq!(handles[0], handles[3]);
    let mat = assets.get(&handles[0].1).unwrap();
    assert_eq!(
        (mat.metallic, mat.roughness, mat.double_sided),
        (0.0, 0.65, false)
    );
    for (i, draw) in batch.draws().iter().enumerate() {
        assert_eq!(draw.key, Key::root(u64::try_from(i).unwrap() + 1));
        assert_eq!(handles[i].1, handles[0].1);
        let mesh = assets.get(&handles[i].0).unwrap();
        assert_eq!(mesh.vertices.len(), [24, 4, 33 * 17, 24][i]);
        if i == 1 {
            assert!(mesh.vertices.iter().all(|v| v.normal == [0., 1., 0.]));
        }
        assert!(mesh.aabb.center().length_squared() < 1e-10);
        assert!((mesh.aabb.half_extents().x - 0.5).abs() < 1e-6);
    }
    assert_eq!(
        resolve_meshes_3d(&mut world, &mut assets, &requests)
            .unwrap_err()
            .code,
        "mesh3d_already_resolved"
    );
    batch.detach(&mut world);
    assert_eq!(world.len(), 4);
    assert_eq!(world.query::<&Mesh3d>().iter().count(), 0);
}

#[test]
fn failed_later_source_preserves_world_siblings_and_asset_event_queues() {
    let mut world = World::new();
    let first = owner(&mut world, 1);
    let second = owner(&mut world, 2);
    let mut assets = AssetServer::default();
    let bytes = encode(&model());
    let mut bad = model();
    bad["nodes"][1]["skin"] = json!(0);
    let invalid = encode(&bad);
    let requests = [
        Request::new(
            2,
            second,
            Source::Glb {
                path: "art/broken.glb",
                bytes: &invalid,
            },
        ),
        Request::new(1, first, glb(&bytes)),
    ];
    let checked = validate_meshes_3d(&world, &requests).unwrap_err();
    let error = resolve_meshes_3d(&mut world, &mut assets, &requests).unwrap_err();
    assert_eq!(error.to_string(), checked.to_string());
    assert_eq!(error.code, "unsupported_gltf_feature");
    assert_eq!(error.key, Key::root(2));
    assert_eq!(
        error.path,
        "scene/entities/2/components/engine.mesh3d/glb#nodes[1].skin"
    );
    assert_eq!(
        error.gltf.unwrap().authored_refusal().unwrap().path,
        "nodes[1].skin"
    );
    let conflicting = [requests[1], Request::new(2, second, glb(&invalid))];
    assert_eq!(
        resolve_meshes_3d(&mut world, &mut assets, &conflicting)
            .unwrap_err()
            .code,
        "mesh3d_source_changed"
    );
    let repeated = [requests[1], requests[1]];
    assert_eq!(
        resolve_meshes_3d(&mut world, &mut assets, &repeated)
            .unwrap_err()
            .code,
        "render_order_key_duplicate"
    );
    let wrong = [Request::new(1, second, glb(&bytes))];
    assert_eq!(
        resolve_meshes_3d(&mut world, &mut assets, &wrong)
            .unwrap_err()
            .code,
        "render_order_key_missing"
    );
    assert_eq!(world.len(), 2);
    assert!(world.get::<&Children>(first).is_err());
    assert_eq!(world.query::<&Mesh3d>().iter().count(), 0);
    let mut events = Resources::default();
    assets.pump(&mut events);
    assert!(
        events
            .events::<AssetEvent<MeshAsset>>()
            .is_none_or(|e| e.is_empty())
    );
    assert!(
        events
            .events::<AssetEvent<StandardMaterial3d>>()
            .is_none_or(|e| e.is_empty())
    );
    assert!(
        events
            .events::<AssetEvent<ImageAsset>>()
            .is_none_or(|e| e.is_empty())
    );
}

#[test]
fn hidden_deep_ancestors_propagate_and_over_depth_is_rejected_before_publication() {
    let mut document = model();
    let end = u32::try_from(MAX_GLTF_HIERARCHY_DEPTH).unwrap();
    document["nodes"] = Value::Array(
        (1..=end)
            .map(|next| {
                if next == end {
                    json!({"mesh":0,"translation":[1,0,0]})
                } else {
                    json!({"children":[next],"translation":[1,0,0]})
                }
            })
            .collect(),
    );
    document["scenes"] = json!([{"nodes":[0]}]);
    document["scene"] = json!(0);
    let bytes = encode(&document);
    for authored_depth in [16, 17] {
        let mut world = World::new();
        let mut assets = AssetServer::default();
        let top = world.spawn((Visibility::HIDDEN, Transform::IDENTITY));
        let mut parent = top;
        for _ in 1..authored_depth {
            parent = world.spawn((Parent(parent), Transform::IDENTITY));
        }
        world.insert_one(parent, Key::root(3)).unwrap();
        let request = Request::new(3, parent, glb(&bytes));
        let result = resolve_meshes_3d(&mut world, &mut assets, &[request]);
        let leaf_key = Key::glb(3, end - 1, 0);
        if authored_depth == 17 {
            let err = result.unwrap_err();
            assert_eq!(err.code, "hierarchy_depth_exceeded");
            assert_eq!(err.key, leaf_key);
            assert!(
                err.expected.contains("272") && err.got.contains("17") && err.got.contains("256")
            );
            assert_eq!(world.len(), 17);
            assert!(world.get::<&Children>(parent).is_err());
        } else {
            let batch = result.unwrap();
            let leaf = batch.nodes()[&leaf_key];
            assert_eq!(world.len(), 272);
            assert!(!world.get::<&InheritedVisibility>(leaf).unwrap().0);
            *world.get::<&mut Visibility>(top).unwrap() = Visibility::VISIBLE;
            propagate_hierarchy_3d(&mut world, MAX_HIERARCHY_DEPTH_3D).unwrap();
            assert!(world.get::<&InheritedVisibility>(leaf).unwrap().0);
            assert_eq!(
                world.get::<&GlobalTransform>(leaf).unwrap().translation().x,
                256.0
            );
            batch.detach(&mut world);
            assert_eq!(world.len(), 16);
        }
    }
}

#[test]
fn invalid_material_or_combined_transform_is_not_published() {
    let mut world = World::new();
    let first = owner(&mut world, 100);
    let mut assets = AssetServer::default();
    for (path, value, code) in [
        (
            "/materials/1/pbrMetallicRoughness",
            json!({"metallicFactor":1.25}),
            "gltf_material_factor",
        ),
        (
            "/nodes/1",
            json!({"mesh":0,"rotation":[0,0,0,0]}),
            "gltf_invalid_transform",
        ),
    ] {
        let mut source = model();
        *source.pointer_mut(path).unwrap() = value;
        let bytes = encode(&source);
        let request = Request::new(100, first, glb(&bytes));
        let error = resolve_meshes_3d(&mut world, &mut assets, &[request]).unwrap_err();
        assert_eq!(error.code, code);
        assert_eq!(error.key.scene_entity, 100);
        assert_eq!(world.len(), 1);
        assert!(world.get::<&Children>(first).is_err());
    }

    // Valid local TRS on both owner and GLB node that overflows when composed:
    world.get::<&mut Transform>(first).unwrap().scale = Vec3::splat(1e20);
    let mut source = model();
    source["nodes"][1] = json!({"mesh":0,"scale":[1e20,1e20,1e20]});
    let bytes = encode(&source);
    let request = Request::new(100, first, glb(&bytes));
    let error = resolve_meshes_3d(&mut world, &mut assets, &[request]).unwrap_err();
    assert_eq!(error.code, "hierarchy_non_finite");
    assert_eq!(error.key.scene_entity, 100);
    assert_eq!(world.len(), 1);
    assert!(world.get::<&Children>(first).is_err());
}

/// A mesh flattened to nothing has no normals to light it by, so it is named before Play starts
/// instead of being missing. A flat node with no mesh under it draws nothing either way.
#[test]
fn a_mesh_a_model_scales_to_nothing_is_refused_by_node() {
    for (node, scale, refused) in [
        (1, [1., 0., 1.], true),
        (2, [0., 1., 1.], true),
        (1, [1., -1., 1.], false),
        (0, [0., 0., 0.], false),
    ] {
        let mut doc = model();
        doc["nodes"][node]["scale"] = json!(scale);
        let bytes = encode(&doc);
        let mut world = World::new();
        let entity = owner(&mut world, 7);
        let request = [Request::new(7, entity, glb(&bytes))];
        let checked = validate_meshes_3d(&world, &request);
        if refused {
            let error = checked.unwrap_err();
            assert_eq!(error.code, "mesh_scale_zero", "{node} {scale:?}");
            assert!(
                error.path.ends_with("/glb#nodes[1]/scale"),
                "{}",
                error.path
            );
        } else {
            checked.unwrap();
        }
    }
}

#[test]
fn ignored_metadata_is_bounded_across_unique_files_but_shared_between_instances() {
    let mut source = model();
    source["extensionsUsed"] = Value::Array(
        (0..512_u32)
            .map(|i| json!(format!("EXT_example_{i}")))
            .collect(),
    );
    let bytes = encode(&source);
    let mut world = World::new();
    let mut assets = AssetServer::default();
    let paths: Vec<_> = (1..=17_u64).map(|i| format!("art/{i}.glb")).collect();
    let mut requests = Vec::new();
    for (id, path) in (1..=17_u64).zip(&paths) {
        requests.push(Request::new(
            id,
            owner(&mut world, id),
            Source::Glb {
                path,
                bytes: &bytes,
            },
        ));
    }
    let overflow = requests.pop().unwrap();
    requests.push(Request::new(18, owner(&mut world, 18), requests[0].source));
    let result = resolve_meshes_3d(&mut world, &mut assets, &requests).unwrap();
    assert_eq!(result.totals.decoded.diagnostics, 8192);
    assert_eq!(result.diagnostics.len(), 8192);
    assert_eq!(result.totals.decoded.nodes, 16 * 3);
    assert_eq!(result.totals.derived_nodes, 17 * 2);
    result.detach(&mut world);
    requests.push(overflow);
    let err = resolve_meshes_3d(&mut world, &mut assets, &requests).unwrap_err();
    assert_eq!(err.key, Key::root(17));
    assert_eq!(err.code, "mesh3d_limit_exceeded");
    assert_eq!(world.len(), 18);
}
