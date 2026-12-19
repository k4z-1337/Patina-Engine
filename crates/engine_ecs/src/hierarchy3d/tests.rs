use super::*;
use crate::Children;
use glam::{Quat, Vec3};

const LIMIT: u32 = 272;
const OLD: GlobalTransform = GlobalTransform(Mat4::ZERO);

fn cached(world: &World, e: Entity) -> (GlobalTransform, bool) {
    (
        *world.get::<&GlobalTransform>(e).unwrap(),
        world.get::<&InheritedVisibility>(e).unwrap().0,
    )
}

fn invalid(world: &mut World, code: &str, entity: Entity) -> HierarchyError3d {
    let error = preflight_hierarchy_3d(world, LIMIT).unwrap_err();
    assert_eq!(error.code, code);
    assert_eq!(error.entity, entity);
    assert_eq!(
        error.key,
        world.get::<&RenderOrderKey3d>(entity).ok().map(|k| *k)
    );
    assert_eq!(propagate_hierarchy_3d(world, LIMIT).unwrap_err(), error);
    error
}

#[test]
fn depth_counts_owner_and_every_imported_node_even_when_a_leaf_sorts_first() {
    for reversed in [false, true] {
        let mut world = World::new();
        let key = |depth: u32| {
            if depth == 1 {
                RenderOrderKey3d::root(10)
            } else {
                let node = if reversed {
                    LIMIT + 1 - depth
                } else {
                    depth - 2
                };
                RenderOrderKey3d::glb(10, node, 0)
            }
        };
        let mut order: Vec<_> = (1..=LIMIT).collect();
        if reversed {
            order.reverse();
        }
        let mut chain: Vec<_> = order
            .into_iter()
            .map(|d| world.spawn((key(d), Transform::from_xyz(1., 0., 0.))))
            .collect();
        if reversed {
            chain.reverse();
        }
        for links in chain.windows(2) {
            world.insert_one(links[1], Parent(links[0])).unwrap();
        }
        let owner = chain[0];
        let leaf = *chain.last().unwrap();
        world.insert_one(owner, Visibility::HIDDEN).unwrap();
        let snapshot = preflight_hierarchy_3d(&world, LIMIT).unwrap();
        assert_eq!(snapshot.state(owner).unwrap().depth, 1);
        let state = snapshot.state(leaf).unwrap();
        assert_eq!(state.depth, LIMIT);
        assert_eq!(
            state.global,
            Mat4::from_translation(Vec3::new(272., 0., 0.))
        );
        assert!(!state.visible);
        assert!(world.get::<&GlobalTransform>(owner).is_err());
        assert!(world.get::<&InheritedVisibility>(leaf).is_err());
        propagate_hierarchy_3d(&mut world, LIMIT).unwrap();
        assert_eq!(cached(&world, leaf), (GlobalTransform(state.global), false));

        world.insert_one(owner, Visibility::VISIBLE).unwrap();
        let too_deep = world.spawn((key(LIMIT + 1), Parent(leaf), Transform::IDENTITY));
        let error = invalid(&mut world, "hierarchy_depth_exceeded", too_deep);
        assert_eq!(error.max_depth, LIMIT);
        assert_eq!(error.parent, Some(leaf));
        assert!(!cached(&world, owner).1);
        assert!(!cached(&world, leaf).1);
        assert!(world.get::<&GlobalTransform>(too_deep).is_err());
    }
}

#[test]
fn reparenting_detaching_and_clearing_local_fields_refresh_both_caches() {
    let mut world = World::new();
    let old = world.spawn((
        Transform::from_xyz(2., 3., 4.),
        Visibility::HIDDEN,
        OLD,
        InheritedVisibility(true),
    ));
    let new_local = Transform {
        scale: Vec3::new(3., 2., 4.),
        rotation: Quat::from_rotation_y(std::f32::consts::FRAC_PI_2),
        ..Transform::from_xyz(9., 2., 5.)
    };
    let new = world.spawn((new_local, InheritedVisibility(false)));
    let child_local = Transform::from_xyz(-1., 2., 3.);
    let child = world.spawn((Parent(old), child_local, OLD));
    let tip = world.spawn((Parent(child),));
    // This cache deliberately remains stale when the child moves.
    world.insert_one(old, Children(vec![child])).unwrap();
    propagate_hierarchy_3d(&mut world, LIMIT).unwrap();
    assert_eq!(cached(&world, old).0.translation(), Vec3::new(2., 3., 4.));
    assert_eq!(cached(&world, tip).0.translation(), Vec3::new(1., 5., 7.));
    assert!(!cached(&world, tip).1);
    world.insert_one(child, Parent(new)).unwrap();
    propagate_hierarchy_3d(&mut world, LIMIT).unwrap();
    let expected = GlobalTransform(new_local.compute_matrix() * child_local.compute_matrix());
    assert_eq!(cached(&world, child), (expected, true));
    assert_eq!(cached(&world, tip), (expected, true));
    world.remove_one::<Parent>(child).unwrap();
    world.remove_one::<Visibility>(old).unwrap();
    world.insert_one(child, Visibility::HIDDEN).unwrap();
    propagate_hierarchy_3d(&mut world, LIMIT).unwrap();
    assert!(cached(&world, old).1);
    assert_eq!(
        cached(&world, child),
        (GlobalTransform::from(child_local), false)
    );
    assert!(!cached(&world, tip).1);
    world.remove_one::<Transform>(child).unwrap();
    world.remove_one::<Visibility>(child).unwrap();
    propagate_hierarchy_3d(&mut world, LIMIT).unwrap();
    assert_eq!(cached(&world, child), (GlobalTransform::IDENTITY, true));
    assert_eq!(cached(&world, tip), (GlobalTransform::IDENTITY, true));
}

#[test]
fn failures_are_key_ordered_and_atomic_across_other_roots() {
    for reverse in [true, false] {
        let mut world = World::new();
        let good = world.spawn((
            RenderOrderKey3d::root(1),
            Transform::IDENTITY,
            OLD,
            InheritedVisibility(false),
        ));
        let done_first = world.spawn((RenderOrderKey3d::root(2), Parent(good)));
        let key = RenderOrderKey3d::root(3);
        let other = RenderOrderKey3d::root(4);
        let broken = world.spawn(());
        let a = world.spawn((if reverse { other } else { key },));
        let b = world.spawn((if reverse { key } else { other },));
        let (low, high) = if reverse { (b, a) } else { (a, b) };
        world.insert_one(low, Parent(high)).unwrap();
        world.insert_one(high, Parent(low)).unwrap();
        invalid(&mut world, "hierarchy_cycle", low);
        world.insert_one(high, Parent(high)).unwrap();
        invalid(&mut world, "hierarchy_cycle", high);
        world.insert_one(low, Parent(broken)).unwrap();
        world.despawn(broken).unwrap();
        let error = invalid(&mut world, "hierarchy_parent_missing", low);
        assert_eq!(error.parent, Some(broken));
        assert_eq!(error.key, Some(key));
        assert_eq!(cached(&world, good), (OLD, false));
        assert!(world.get::<&GlobalTransform>(done_first).is_err());
        assert!(world.get::<&InheritedVisibility>(done_first).is_err());
    }
}

#[test]
fn nonfinite_local_or_composed_matrices_never_reach_the_world() {
    let mut world = World::new();
    let mut parent = world.spawn((
        RenderOrderKey3d::root(1),
        Transform::IDENTITY,
        OLD,
        InheritedVisibility(false),
    ));
    let root = parent;
    for local in [
        Transform::from_xyz(f32::INFINITY, 0., 0.),
        Transform {
            rotation: Quat::from_xyzw(0., 0., 0., f32::NAN),
            ..Transform::IDENTITY
        },
    ] {
        world.insert_one(root, local).unwrap();
        invalid(&mut world, "hierarchy_non_finite", root);
    }
    // Valid authored scales in isolation, but the tenth product overflows f32.
    let scale = Transform {
        scale: Vec3::splat(10_000.),
        ..Transform::IDENTITY
    };
    world.insert_one(root, scale).unwrap();
    for i in 0..9 {
        parent = world.spawn((RenderOrderKey3d::glb(1, i, 0), Parent(parent), scale));
    }
    invalid(&mut world, "hierarchy_non_finite", parent);
    assert_eq!(cached(&world, root), (OLD, false));
    assert!(world.get::<&GlobalTransform>(parent).is_err());
}
