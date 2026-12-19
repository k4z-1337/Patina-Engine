use super::*;
use crate::MAX_GLTF_HIERARCHY_DEPTH;

#[test]
fn hierarchy_and_aggregate_limits_use_checked_totals_without_large_allocations() {
    assert_eq!(
        MAX_HIERARCHY_DEPTH_3D,
        u32::try_from(MAX_GLTF_HIERARCHY_DEPTH).unwrap() + 16
    );
    assert_eq!(MAX_MESH_SOURCE_BYTES_3D, 768 * 1024 * 1024);
    let key = RenderOrderKey3d::root(u64::MAX);
    for cap in [
        MAX_MESH_SOURCE_BYTES_3D,
        MAX_DERIVED_NODES_3D,
        MAX_MESH_DIAGNOSTICS_3D,
        u64::try_from(MAX_GLTF_TOTAL_IMAGE_BYTES).unwrap(),
        u64::try_from(MAX_GLTF_SCENE_SUBMESH_INSTANCES).unwrap(),
        u64::try_from(MAX_GLTF_SCENE_INSTANCED_VERTICES).unwrap(),
        u64::try_from(MAX_GLTF_SCENE_INSTANCED_INDICES).unwrap(),
        1_u64 << 32,
        u64::MAX,
    ] {
        let mut count = cap - 1;
        charge(&mut count, 1_u64, cap, key, "test").unwrap();
        assert_eq!(count, cap);
        let error = charge(&mut count, 1_u64, cap, key, "test").unwrap_err();
        assert_eq!(error.code, "mesh3d_limit_exceeded");
        assert_eq!(error.key, key);
        assert_eq!(count, cap);
    }
}

#[test]
fn geometry_counts_every_instance_and_submesh() {
    let mesh = plane(Vec2::ONE);
    let mut totals = MeshTotals3d::default();
    let key = RenderOrderKey3d::root(7);
    for _ in 0..MAX_GLTF_SCENE_SUBMESH_INSTANCES {
        totals.instance(&mesh, key).unwrap();
    }
    assert_eq!(totals.vertices, 4 * totals.submeshes);
    assert_eq!(totals.indices, 6 * totals.submeshes);
    assert_eq!(
        totals.instance(&mesh, key).unwrap_err().code,
        "mesh3d_limit_exceeded"
    );
}

#[test]
fn decoded_tables_bound_unreferenced_entries_independently_of_draw_cost() {
    let bytes = crate::encode_single_mesh_glb(&plane(Vec2::ONE), Color::WHITE, None);
    let mut doc = decode_authored_glb(&bytes).unwrap().document;
    doc.images.push(ImageAsset {
        width: 1,
        height: 1,
        rgba8: vec![255; 4],
    });
    let key = RenderOrderKey3d::root(13);
    let almost = MAX_GLB_TABLE_ENTRIES_3D - 1;
    let mut totals = MeshTableCounts3d {
        nodes: almost,
        meshes: almost,
        submeshes: almost,
        materials: almost,
        images: almost,
        diagnostics: MAX_MESH_DIAGNOSTICS_3D - 1,
    };
    totals.include(&doc, 1, key).unwrap();
    let empty = MeshTableCounts3d::default();
    for (mut counts, label) in [
        (
            MeshTableCounts3d {
                nodes: totals.nodes,
                ..empty
            },
            "decoded nodes",
        ),
        (
            MeshTableCounts3d {
                meshes: totals.meshes,
                ..empty
            },
            "decoded meshes",
        ),
        (
            MeshTableCounts3d {
                submeshes: totals.submeshes,
                ..empty
            },
            "decoded submeshes",
        ),
        (
            MeshTableCounts3d {
                materials: totals.materials,
                ..empty
            },
            "decoded materials",
        ),
        (
            MeshTableCounts3d {
                images: totals.images,
                ..empty
            },
            "decoded images",
        ),
        (
            MeshTableCounts3d {
                diagnostics: totals.diagnostics,
                ..empty
            },
            "source diagnostics",
        ),
    ] {
        let err = counts.include(&doc, 1, key).unwrap_err();
        assert_eq!(err.code, "mesh3d_limit_exceeded");
        assert!(err.expected.starts_with(label), "{}", err.expected);
    }
}
