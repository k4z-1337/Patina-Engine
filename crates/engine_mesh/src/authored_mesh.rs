//! The mesh as a scene stores it: a built-in shape or the path of a `.glb` file. It holds no
//! asset handle and reads no file; the host that owns the assets resolves it.

use crate::authored::{Authored3dError, Authored3dProblem, refused, scalar};
use serde::{Deserialize, Serialize};

/// The extension of a [`AuthoredMesh3d::glb`] path, in any letter case.
pub const GLB_EXTENSION: &str = ".glb";

/// Where a mesh comes from. The built-in shapes are one metre across and centred on the
/// entity, whose transform sizes them.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum AuthoredMeshSource3d {
    /// A cube.
    Box,
    /// A one-sided square facing up (+Y).
    Plane,
    /// A sphere.
    Sphere,
    /// The file at [`AuthoredMesh3d::glb`].
    Glb,
}

/// The complete `engine.mesh3d` component. Decoding fills a missing field with its default and
/// checks only shape: [`Self::validate`] checks the values.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct AuthoredMesh3d {
    /// Where the mesh comes from.
    pub source: AuthoredMeshSource3d,
    /// Project-relative path of a `.glb` file. Kept while `source` is a built-in shape.
    pub glb: String,
    /// sRGB RGBA the material's colour is multiplied by.
    pub tint: [f64; 4],
    /// Whether it casts shadows.
    pub cast_shadows: bool,
    /// Whether shadows fall on it.
    pub receive_shadows: bool,
}

impl Default for AuthoredMesh3d {
    fn default() -> Self {
        Self {
            source: AuthoredMeshSource3d::Box,
            glb: String::new(),
            tint: [1.0; 4],
            cast_shadows: true,
            receive_shadows: true,
        }
    }
}

/// Whether the last part of `path` is a name followed by [`GLB_EXTENSION`]. Both separators
/// count on every system, where `std::path` would answer by the one it runs on.
fn names_glb(path: &str) -> bool {
    let name = path.rsplit(['/', '\\']).next().unwrap_or(path);
    name.len() > GLB_EXTENSION.len() && name.to_ascii_lowercase().ends_with(GLB_EXTENSION)
}

impl AuthoredMesh3d {
    /// Checks the settings, a stored `glb` path included when `source` leaves it unused.
    /// Whether the path stays inside the project, and whether the file exists and can be read,
    /// is for the host to check.
    ///
    /// # Errors
    /// The first setting refused.
    pub fn validate(&self) -> Result<(), Authored3dError> {
        if self.glb.is_empty() {
            if self.source == AuthoredMeshSource3d::Glb {
                return Err(refused(
                    "glb",
                    None,
                    Authored3dProblem::RequiredInMode {
                        mode_field: "source",
                        mode: "glb",
                    },
                ));
            }
        } else if !names_glb(&self.glb) {
            return Err(refused(
                "glb",
                None,
                Authored3dProblem::WrongExtension {
                    expected: GLB_EXTENSION,
                },
            ));
        }
        for (index, channel) in (0_u32..).zip(self.tint) {
            scalar("tint", Some(index), channel, Some(0.0), Some(1.0))?;
        }
        Ok(())
    }

    /// Validated `tint` narrowed to `f32` [`engine_core::Color`] for [`crate::MeshRequest3d`].
    ///
    /// # Errors
    /// The first setting refused by [`Self::validate`].
    pub fn tint_color(&self) -> Result<engine_core::Color, Authored3dError> {
        self.validate()?;
        let mut rgba = [0.0_f32; 4];
        for (index, &channel) in self.tint.iter().enumerate() {
            let i = u32::try_from(index).expect("4 RGBA channels fit in u32");
            rgba[index] = scalar("tint", Some(i), channel, Some(0.0), Some(1.0))?;
        }
        Ok(engine_core::Color::rgba(rgba[0], rgba[1], rgba[2], rgba[3]))
    }
}
