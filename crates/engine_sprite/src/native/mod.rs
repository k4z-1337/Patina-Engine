//! Native Aseprite source, deterministic atlas cooking and stable animation handles.
pub use engine_aseprite::import::{ImportSettings, Layers, Pivot, PivotSpace};
pub use engine_aseprite::{SpriteFile, decode};
mod cook;
pub use cook::{CookedSheet, cook, cook_with_palette};
mod library;
pub use library::{NativeSource, NativeSpriteLibrary, NativeSpritePlugin};
#[cfg(feature = "scene")]
mod scene;
#[cfg(feature = "scene")]
pub use scene::scene_binding_error;
