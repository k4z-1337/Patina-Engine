//! The coordinate space of a spawned entity. `engine.transform` reads it, so a 3D entity's
//! rotation and depth scale are never read or written as a 2D entity's are.

use crate::document::Space;
use engine_core::{Entity, World};

/// Marks an entity of a 3D scene. No component describes it: it is not stored, not offered and
/// not part of a digest.
struct InThreeD;

/// Spawns an empty entity of a scene in `space`. Attach its components to it afterwards
/// ([`crate::ComponentDescriptor::attach`]), which check and store them for that space.
pub fn spawn_marked(world: &mut World, space: Space) -> Entity {
    match space {
        Space::TwoD => world.spawn(()),
        Space::ThreeD => world.spawn((InThreeD,)),
    }
}

/// The space `entity` was spawned for. One that [`spawn_marked`] did not spawn is 2D, as is an
/// entity that no longer exists.
#[must_use]
pub fn space_of(world: &World, entity: Entity) -> Space {
    match world.get::<&InThreeD>(entity) {
        Ok(_) => Space::ThreeD,
        Err(_) => Space::TwoD,
    }
}
