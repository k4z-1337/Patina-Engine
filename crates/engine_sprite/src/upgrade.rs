//! The project upgrade registry Studio and the MCP server share: `engine_scene`'s formats
//! (manifest, maps, prefabs) and the asset formats their owning crates register (sprite
//! recipes, native import settings, lighting sidecars, materials, audio loop sidecars).
use engine_upgrade::{Registry, RegistryError};

/// Registers the asset formats.
pub fn register(registry: &mut Registry) -> Result<(), RegistryError> {
    registry.register(Box::new(engine_sprite_import::upgrade::RecipeFormat))?;
    registry.register(Box::new(engine_aseprite::upgrade::ImportSettingsFormat))?;
    registry.register(Box::new(crate::proxy_sidecar::LightingSidecarFormat))?;
    registry.register(Box::new(engine_material::upgrade::MaterialFormat))?;
    registry.register(Box::new(engine_assets::upgrade::AudioLoopMetaFormat))
}

/// Every project format Studio and the MCP server know. Maps are judged against the components
/// both open maps with: the engine's, the starter pack's and scripted behaviors.
pub fn project_registry() -> Result<Registry, RegistryError> {
    let mut registry = engine_scene::upgrade::project_registry_with(project_components)?;
    register(&mut registry)?;
    Ok(registry)
}

fn project_components() -> engine_scene::ComponentRegistry {
    let mut components = engine_scene::ComponentRegistry::with_engine_defaults();
    let mut prefabs = engine_scene::PrefabRegistry::new();
    engine_scene::starter::register_starter_pack(&mut components, &mut prefabs);
    components.register(engine_script::patina_behavior_descriptor());
    components
}

/// Whether `root` holds a project with something to upgrade or an interrupted upgrade to restore.
/// Missing, empty, non-project, and already-current folders return `false`.
#[cfg(not(target_family = "wasm"))]
pub fn offers_upgrade(root: &std::path::Path) -> bool {
    let Ok(registry) = project_registry() else {
        return false;
    };
    engine_upgrade::fs::inspect(root, &registry).is_ok_and(|i| {
        i.plan.status != engine_upgrade::PlanStatus::Current || !i.interrupted.is_empty()
    })
}
