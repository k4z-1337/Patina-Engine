//! Native diamond Play runs the same fixed-step emitter and projection as the player.
//! Studio owns the project-confined image cache, including temporary Inspector paths.
use super::{GridProjection, SceneEntityId, SceneSdkError, StudioState};
use engine_assets::AssetServer;
use engine_core::{ParticleEmitterConfig2d, Resources};
use engine_render::particles::{ParticlePlugin, ParticleTextures};
use engine_scene::{PreviewSession, particles::COMPONENT};
use std::path::Path;

pub(super) fn install(
    studio: &StudioState,
    session: &mut PreviewSession,
) -> Result<(), SceneSdkError> {
    let res = &mut session.app.resources;
    res.insert(GridProjection::Isometric2to1);
    res.get_or_insert_default::<AssetServer>();
    // A closed set of handles prevents the game asset server from resolving
    // an editor path itself. Blank images use the plugin's built-in white quad.
    res.insert(ParticleTextures::default());
    let root = std::cell::LazyCell::new(|| studio.validation_root());
    for &id in studio.doc.entities.keys() {
        if let Some(&entity) = session.map.scene_to_ecs.get(&id)
            && let Ok(cfg) = session.app.world.get::<&ParticleEmitterConfig2d>(entity)
            && !cfg.image.is_empty()
        {
            register_image(res, root.as_deref(), id, &cfg.image)?;
        }
    }
    // Add this before Physics2dPlugin, as in the game, so a moving emitter's
    // birth position is read at the same point in the fixed update.
    session.app.add_plugin(ParticlePlugin);
    Ok(())
}

pub(super) fn register_image(
    res: &mut Resources,
    root: Option<&Path>,
    id: SceneEntityId,
    file: &str,
) -> Result<(), SceneSdkError> {
    if file.is_empty()
        || res
            .get::<ParticleTextures>()
            .is_some_and(|m| m.0.contains_key(file))
    {
        return Ok(());
    }
    // Validate up front, dropping the decoded pixels. The viewport caches
    // its own GPU copy and reloads it when the project image changes.
    root.ok_or_else(|| "Open a project to resolve particle images.".to_owned())
        .and_then(|root| engine_sprite::project::export::particle_image(root, file))
        .map_err(|why| SceneSdkError::ValidationFailed {
            component: COMPONENT.into(),
            field: format!("scene/entities/{}/components/{COMPONENT}/image", id.0),
            reason: format!("Cannot use particle image `{file}` in Play. {why} Choose a readable project PNG or clear the image field."),
        })?;
    let handle = res
        .get_or_insert_default::<AssetServer>()
        .gpu_image_handle();
    res.get_or_insert_default::<ParticleTextures>()
        .0
        .insert(file.to_owned(), handle);
    Ok(())
}
