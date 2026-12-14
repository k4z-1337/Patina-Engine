//! The project upgrade registry Studio and the MCP server share: `engine_scene`'s formats
//! (manifest, maps, prefabs) and the sprite formats their owning crates register (recipes,
//! native import settings, lighting sidecars).
use engine_upgrade::{Registry, RegistryError};

/// Registers the sprite formats.
pub fn register(registry: &mut Registry) -> Result<(), RegistryError> {
    registry.register(Box::new(engine_sprite_import::upgrade::RecipeFormat))?;
    registry.register(Box::new(engine_aseprite::upgrade::ImportSettingsFormat))?;
    registry.register(Box::new(crate::proxy_sidecar::LightingSidecarFormat))
}

/// Every project format Studio and the MCP server know.
pub fn project_registry() -> Result<Registry, RegistryError> {
    let mut registry = engine_scene::upgrade::project_registry()?;
    register(&mut registry)?;
    Ok(registry)
}
