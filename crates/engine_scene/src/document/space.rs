use serde::{Deserialize, Serialize};

/// The coordinate space chosen when creating a scene or prefab.
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum Space {
    /// Existing 2D coordinates, including diamond-isometric maps.
    #[default]
    #[serde(rename = "2d")]
    TwoD,
    /// Three-dimensional world coordinates.
    #[serde(rename = "3d")]
    ThreeD,
}
