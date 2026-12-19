//! Asset-server handles are lookup keys, never a tie breaker for authored
//! content. Assign dense positions on the first visit in sorted source order,
//! before frustum or cascade culling. Both passes share this one table.

use std::collections::{HashMap, HashSet};

use engine_assets::AssetServer;
use engine_core::RenderOrderKey3d;

use super::{
    ExtractedScene3d, GpuContext, Mesh3dFrameStats, Mesh3dGpuCache, Mesh3dLimitError, limits,
};

/// An authored draw cannot be reproduced with its declared inputs. The
/// complete frame is refused, including material or texture substitutions.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Mesh3dInputError {
    pub code: &'static str,
    pub key: RenderOrderKey3d,
    pub expected: &'static str,
    pub fix: &'static str,
}

impl Mesh3dInputError {
    fn new(key: RenderOrderKey3d, code: &'static str, expected: &'static str) -> Self {
        Self {
            key,
            code,
            expected,
            fix: "Revalidate the resolved source and reload its dependencies before drawing.",
        }
    }

    pub(super) fn nonfinite(key: RenderOrderKey3d) -> Self {
        Self::new(
            key,
            "nonfinite_draw",
            "finite transformed bounds and camera distance",
        )
    }
}

impl std::fmt::Display for Mesh3dInputError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(
            f,
            "{} at {:?}, expected {}. {}",
            self.code, self.key, self.expected, self.fix
        )
    }
}

impl std::error::Error for Mesh3dInputError {}

#[derive(Debug)]
pub(super) enum PrepareError {
    Limit(Mesh3dLimitError),
    Input(Mesh3dInputError),
}

impl From<Mesh3dLimitError> for PrepareError {
    fn from(e: Mesh3dLimitError) -> Self {
        Self::Limit(e)
    }
}

impl From<Mesh3dInputError> for PrepareError {
    fn from(e: Mesh3dInputError) -> Self {
        Self::Input(e)
    }
}

impl Mesh3dFrameStats {
    /// No image from this attempt is usable, even when an older target exists.
    pub fn preparation_failed(&self) -> bool {
        self.limit_error.is_some() || self.input_error.is_some()
    }

    /// Capture/READY also require an unambiguous key audit and valid extraction.
    pub fn proof_error_code(&self) -> Option<&'static str> {
        if let Some(e) = self.report.first_error {
            return Some(e.code());
        }
        if let Some(e) = self.input_error {
            return Some(e.code);
        }
        if self.limit_error.is_some() {
            return Some("mesh3d_limit_exceeded");
        }
        if self.report.invalid_transforms > 0 {
            return Some("invalid_render_transform");
        }
        if self.report.invalid_lights > 0 {
            return Some("invalid_render_light");
        }
        if self.shadow_unplannable {
            return Some("shadow_unplannable");
        }
        if self.report.authored && self.report.camera.is_none() {
            return Some("no_active_camera");
        }
        None
    }
}

/// Full source key for an actual indexed primitive. The glTF loader keeps
/// submeshes in original primitive order. A root mesh starts at primitive 0.
fn primitive_key(
    key: RenderOrderKey3d,
    ordinal: usize,
) -> Result<RenderOrderKey3d, Mesh3dLimitError> {
    let index = limits::count(ordinal, "primitive_index")?;
    Ok(RenderOrderKey3d {
        primitive: limits::add(key.primitive, index, "primitive_index")?,
        ..key
    })
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
pub(super) struct DrawKey {
    material: Option<u64>,
    mesh: u64,
    first: u32,
    count: u32,
    pub source: Option<RenderOrderKey3d>,
}

#[derive(Default)]
pub(super) struct Order {
    authored: bool,
    meshes: HashMap<u64, u64>,
    materials: HashMap<u64, u64>,
    draws: HashSet<RenderOrderKey3d>,
}

fn record(table: &mut HashMap<u64, u64>, raw: u64) -> Result<(), Mesh3dLimitError> {
    let next = limits::count(table.len(), "dense_asset_index")?;
    table.entry(raw).or_insert(u64::from(next));
    Ok(())
}

impl Order {
    pub fn prepare(
        &mut self,
        scene: &ExtractedScene3d,
        gpu: &GpuContext,
        cache: &mut Mesh3dGpuCache,
        assets: &AssetServer,
    ) -> Result<(), PrepareError> {
        cache.bind_server(assets);
        self.authored = scene.report.authored;
        self.meshes.clear();
        self.materials.clear();
        self.draws.clear();
        for item in &scene.meshes {
            if !self.authored {
                let _ = cache.ensure_mesh(gpu, &item.mesh, assets);
                for handle in &item.materials {
                    let _ = cache.ensure_material(gpu, handle, assets);
                }
                continue;
            }
            if !bytemuck::cast_slice::<_, f32>(std::slice::from_ref(&item.instance))
                .iter()
                .all(|v| v.is_finite())
            {
                return Err(Mesh3dInputError::nonfinite(item.order_key).into());
            }
            let err = || {
                Mesh3dInputError::new(
                    item.order_key,
                    "mesh_unavailable",
                    "a loaded, valid and uploadable mesh",
                )
            };
            if assets.get(&item.mesh).is_none() {
                return Err(err().into());
            }
            let mesh = cache.ensure_mesh(gpu, &item.mesh, assets).ok_or_else(err)?;
            record(&mut self.meshes, item.mesh.id().raw())?;
            for (ordinal, sm) in mesh.submeshes.iter().enumerate() {
                let key = primitive_key(item.order_key, ordinal)?;
                if !self.draws.insert(key) {
                    return Err(Mesh3dInputError::new(
                        key,
                        "render_order_key_duplicate",
                        "one source node and primitive per draw",
                    )
                    .into());
                }
                if item.materials.get(sm.material_slot).is_none() {
                    return Err(Mesh3dInputError::new(
                        key,
                        "material_slot_missing",
                        "a material at the referenced submesh slot",
                    )
                    .into());
                }
                let bounds = sm.local_aabb.transformed(item.world_matrix);
                if !bounds.is_valid()
                    || !(bounds.center() - scene.camera.transform.position)
                        .length_squared()
                        .is_finite()
                {
                    return Err(Mesh3dInputError::nonfinite(key).into());
                }
            }
            for handle in &item.materials {
                let id = cache
                    .ensure_complete_material(gpu, handle, assets)
                    .ok_or_else(|| {
                        Mesh3dInputError::new(
                            item.order_key,
                            "material_unavailable",
                            "a valid loaded material and every referenced texture resident",
                        )
                    })?;
                record(&mut self.materials, id)?;
            }
        }
        Ok(())
    }

    pub fn key(
        &self,
        key: RenderOrderKey3d,
        ordinal: usize,
        material: Option<u64>,
        mesh: u64,
        first: u32,
        count: u32,
    ) -> Result<DrawKey, PrepareError> {
        if !self.authored {
            return Ok(DrawKey {
                material,
                mesh,
                first,
                count,
                source: None,
            });
        }
        let key = primitive_key(key, ordinal)?;
        let missing = || {
            Mesh3dInputError::new(
                key,
                "asset_order_missing",
                "all referenced assets present at preflight",
            )
        };
        let mesh = *self.meshes.get(&mesh).ok_or_else(missing)?;
        let material = material
            .map(|id| self.materials.get(&id).copied().ok_or_else(missing))
            .transpose()?;
        Ok(DrawKey {
            material,
            mesh,
            first,
            count,
            source: Some(key),
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn source_primitive_overflow_is_rejected_before_draws_can_alias() {
        let last = RenderOrderKey3d::glb(u64::MAX, 0, u32::MAX);
        assert_eq!(primitive_key(last, 0), Ok(last));
        assert!(primitive_key(last, 1).is_err());
        if let Ok(large) = usize::try_from(1_u64 << 32) {
            assert!(primitive_key(RenderOrderKey3d::root(1), large).is_err());
        }
    }
    #[test]
    fn first_visit_is_dense_and_independent_of_the_raw_id() {
        let mut table = HashMap::new();
        for raw in [u64::MAX, u64::MAX, 0, 3, 0] {
            record(&mut table, raw).unwrap();
        }
        assert_eq!(table.get(&u64::MAX), Some(&0));
        assert_eq!(table.get(&0), Some(&1));
        assert_eq!(table.get(&3), Some(&2));
    }
}
