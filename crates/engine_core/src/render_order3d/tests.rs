use super::*;
use crate::{Resources, World};

fn key_in(world: &World, entity: Entity) -> Option<RenderOrderKey3d> {
    world.get::<&RenderOrderKey3d>(entity).ok().map(|key| *key)
}

#[test]
fn canonical_keys_sort_by_unsigned_source_indices_across_spawn_orders() {
    let upper = u64::from(u32::MAX) + 1;
    let keys = [
        RenderOrderKey3d::root(0),
        RenderOrderKey3d::glb(0, u32::MAX, u32::MAX),
        RenderOrderKey3d::root(upper),
        RenderOrderKey3d::glb(upper, 0, 0),
        RenderOrderKey3d::glb(upper, 0, u32::MAX),
        RenderOrderKey3d::glb(upper, 1, 0),
        RenderOrderKey3d::glb(upper, u32::MAX, 0),
        RenderOrderKey3d::root(u64::MAX),
        RenderOrderKey3d::glb(u64::MAX, u32::MAX, u32::MAX),
    ];
    assert_eq!(
        keys[2],
        RenderOrderKey3d {
            scene_entity: upper,
            gltf_node: None,
            primitive: 0
        }
    );
    assert_eq!(keys[3].gltf_node, Some(0));
    let mut reverse = keys;
    reverse.reverse();
    for mut order in [keys, reverse] {
        order.rotate_left(3);
        let mut world = World::new();
        let entities = order.map(|key| world.spawn((key,)));
        let audit = RenderOrderAudit3d::inspect(entities, |e| key_in(&world, e)).unwrap();
        assert_eq!((audit.rejected, audit.first_error), (0, None));
        let mut sorted = entities.map(|e| audit.key(e).unwrap());
        sorted.sort_unstable();
        assert_eq!(sorted, keys);
    }
}

#[test]
fn overlapping_role_queries_look_up_each_entity_only_once() {
    struct Camera;
    struct Mesh;
    let mut resources = Resources::new();
    assert!(!resources.contains::<RenderOrderContract3d>());
    resources.insert(RenderOrderContract3d);
    let mut world = World::new();
    let key = RenderOrderKey3d::root(8);
    let shared = world.spawn((key, Camera, Mesh));
    let child_key = RenderOrderKey3d::glb(8, 0, 0);
    let child = world.spawn((child_key, Mesh));
    let outside = world.spawn((key,));
    let mut cameras = world.query::<(Entity, &Camera)>();
    let mut meshes = world.query::<(Entity, &Mesh)>();
    let roles = cameras
        .iter()
        .map(|(e, _)| e)
        .chain(meshes.iter().map(|(e, _)| e));
    let mut seen = HashSet::new();
    let audit = resources
        .get::<RenderOrderContract3d>()
        .map(|_| {
            RenderOrderAudit3d::inspect(roles, |e| {
                assert!(seen.insert(e));
                key_in(&world, e)
            })
            .unwrap()
        })
        .unwrap();
    assert_eq!(seen, HashSet::from([shared, child]));
    assert_eq!(audit.key(shared), Some(key));
    assert_eq!(audit.key(child), Some(child_key));
    assert_eq!(audit.key(outside), None);
    assert_eq!((audit.rejected, audit.first_error), (0, None));
}

#[test]
fn all_claimants_are_excluded_and_diagnostic_priority_ignores_query_order() {
    let mut world = World::new();
    let low = RenderOrderKey3d::root(9);
    let high = RenderOrderKey3d::glb(9, 3, 0);
    let unique = RenderOrderKey3d::glb(9, 3, 1);
    let keep = world.spawn((unique,));
    let duplicates = [high, low, high, low, high].map(|key| world.spawn((key,)));
    let a = world.spawn(());
    let b = world.spawn(());
    let first_missing = if a.to_bits() < b.to_bits() { a } else { b };
    for (missing, expected, count, code) in [
        (
            &[][..],
            RenderOrderError3d::Duplicate { key: low },
            5,
            "render_order_key_duplicate",
        ),
        (
            &[b, a][..],
            RenderOrderError3d::Missing {
                entity: first_missing,
            },
            7,
            "render_order_key_missing",
        ),
    ] {
        let mut order = duplicates.to_vec();
        order.extend(missing);
        order.push(keep);
        for _ in 0..order.len() {
            order.rotate_left(1);
            // A second visit includes both the first rejected owner and all
            // later claimants after they have been removed from eligibility.
            let repeated = order.iter().chain(order.iter().rev()).copied();
            let mut seen = HashSet::new();
            let audit = RenderOrderAudit3d::inspect(repeated, |e| {
                assert!(seen.insert(e));
                key_in(&world, e)
            })
            .unwrap();
            assert_eq!(audit.rejected, count);
            assert_eq!(audit.first_error, Some(expected));
            assert_eq!(expected.code(), code);
            assert_eq!(audit.key(keep), Some(unique));
            for &rejected in duplicates.iter().chain(missing) {
                assert_eq!(audit.key(rejected), None);
            }
        }
    }
}

#[test]
fn rejection_count_is_checked_without_an_oversized_world() {
    let max = u64::from(u32::MAX);
    assert_eq!(rejected_count(max), Ok(u32::MAX));
    for count in [max + 1, u64::MAX] {
        let error = rejected_count(count).unwrap_err();
        assert_eq!(error, RenderOrderError3d::RejectedCountOverflow);
        assert_eq!(error.code(), "render_order_rejected_overflow");
    }
    let empty = RenderOrderAudit3d::inspect([], |_| unreachable!()).unwrap();
    assert_eq!((empty.rejected, empty.first_error), (0, None));
}
