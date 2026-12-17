use super::{NativeSource, NativeSpriteLibrary};
use crate::{AnimationPlayer, AnimationSet};
use engine_assets::{AssetServer, Handle};
use engine_core::{Entity, Transform, World};
use engine_render::Sprite;
use engine_scene::sprite_source::{SpriteSource, native};

/// A binding owns the animation it installed. Games can change the active clip while the
/// same authored reference remains in place.
struct Bound {
    reference: SpriteSource,
    source: Handle<NativeSource>,
    applied: Option<Handle<AnimationSet>>,
    density: f32,
    dirty: bool,
}

/// Return a confirmed native source, cook or clip failure after scene binding.
/// A pending load has no diagnostic. Check for an installed animation player
/// separately before starting a game that depends on sprite collision shapes.
pub fn scene_binding_error(
    world: &World,
    res: &engine_core::Resources,
    entity: Entity,
) -> Option<String> {
    let bound = world.get::<&Bound>(entity).ok()?;
    let source = &bound.source;
    if let engine_assets::AssetLoadState::Failed(reason) = res.get::<AssetServer>()?.state(source) {
        return Some(reason);
    }
    let lib = res.get::<NativeSpriteLibrary>()?;
    if let Some(error) = lib.error(source) {
        return Some(error.to_owned());
    }
    if !lib.ready(source) || bound.applied.is_some() {
        return None;
    }
    let r = &bound.reference;
    if lib.animation(source, &r.sheet).is_none() {
        Some(format!("{} has no sheet {:?}", r.source, r.sheet))
    } else {
        Some(format!(
            "{} sheet {:?} has no clip {:?}",
            r.source, r.sheet, r.clip
        ))
    }
}

pub(super) fn bind(world: &mut World, server: &mut AssetServer, lib: &mut NativeSpriteLibrary) {
    let changed: Vec<_> = world
        .query::<(Entity, &SpriteSource, Option<&Bound>)>()
        .iter()
        .filter(|(_, r, b)| {
            !r.source.is_empty() && native(&r.source) && b.is_none_or(|b| b.reference != **r)
        })
        .map(|(id, r, _)| (id, r.clone()))
        .collect();
    for (id, reference) in changed {
        let source = lib.scene_source(server, &reference.source);
        let old = world.remove_one::<Bound>(id).ok();
        let (density, applied) = old.map_or((1., None), |b| (b.density, b.applied));
        let _ = world.insert_one(
            id,
            Bound {
                reference,
                source,
                applied,
                density,
                dirty: true,
            },
        );
    }
    let stale: Vec<_> = world
        .query::<(Entity, &Bound, Option<&SpriteSource>)>()
        .iter()
        .filter(|(_, _, r)| r.is_none_or(|r| r.source.is_empty() || !native(&r.source)))
        .map(|(e, _, _)| e)
        .collect();
    for e in stale {
        if let Ok(b) = world.remove_one::<Bound>(e) {
            detach(world, e, &b);
        }
    }
    let missing: Vec<_> = world
        .query::<(Entity, &Bound)>()
        .iter()
        .filter(|(_, b)| {
            b.applied.is_some()
                && lib.ready(&b.source)
                && lib
                    .animation(&b.source, &b.reference.sheet)
                    .and_then(|h| server.get(h))
                    .is_none_or(|set| !set.has_clip(&b.reference.clip))
        })
        .map(|(e, _)| e)
        .collect();
    for id in missing {
        if let Ok(mut b) = world.remove_one::<Bound>(id) {
            detach(world, id, &b);
            b.applied = None;
            b.density = 1.;
            b.dirty = true;
            let _ = world.insert_one(id, b);
        }
    }
    let mut installs = Vec::new();
    for (id, b) in world.query::<(Entity, &mut Bound)>().iter() {
        let Some(handle) = lib.animation(&b.source, &b.reference.sheet) else {
            continue;
        };
        let Some(set) = server.get(handle) else {
            continue;
        };
        let density = set.pixels_per_unit();
        if !b.dirty && b.applied.as_ref() == Some(handle) && b.density == density {
            continue;
        }
        let Some(sprite) = set.sprite_for_clip(&b.reference.clip) else {
            continue;
        };
        installs.push((
            id,
            AnimationPlayer::new(handle.clone()).with_clip(&b.reference.clip),
            sprite,
            b.density / density,
        ));
        b.applied = Some(handle.clone());
        b.dirty = false;
        b.density = density;
    }
    for (id, player, sprite, ratio) in installs {
        let _ = world.insert_one(id, player);
        if world.get::<&Sprite>(id).is_err() {
            let _ = world.insert_one(id, sprite);
        }
        scale(world, id, ratio);
    }
}
fn detach(world: &mut World, id: Entity, b: &Bound) {
    if world
        .get::<&AnimationPlayer>(id)
        .is_ok_and(|p| Some(&p.set) == b.applied.as_ref())
    {
        let _ = world.remove_one::<AnimationPlayer>(id);
        let _ = world.remove_one::<Sprite>(id);
        scale(world, id, b.density);
    }
}
fn scale(world: &mut World, id: Entity, ratio: f32) {
    if ratio == 1. {
        return;
    }
    if let Ok(mut transform) = world.get::<&mut Transform>(id) {
        transform.scale.x *= ratio;
        transform.scale.y *= ratio;
        return;
    }
    let _ = world.insert_one(id, Transform::IDENTITY.with_scale_2d(ratio));
}
