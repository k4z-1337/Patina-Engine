//! Resolve an authored mesh batch from already verified, immutable source bytes.
//! The caller owns file access, scene bindings, and GPU upload. Validation and
//! installation share the same read-only plan. No source is reopened here.
//!
//! Both decoded geometry and active instances use the existing 4M vertex and
//! 12M index ceilings. Active draws use MAX_GLTF_SCENE_SUBMESH_INSTANCES.
//! All unique GLBs together may retain MAX_GLTF_TOTAL_IMAGE_BYTES of RGBA.
//! Counting each decoded table separately also bounds inactive scene content.

use std::collections::{BTreeMap, HashSet};
use std::sync::{Arc, Weak};

use engine_assets::{AssetServer, Handle, ImageAsset};
use engine_core::{
    Color, Entity, GlobalTransform, InheritedVisibility, PreviousTransform, RenderOrderKey3d,
    Visibility, World,
};
use engine_ecs::{Children, HierarchyState3d, Name, Parent, preflight_hierarchy_3d};
use glam::{Mat4, Vec2, Vec3};

use crate::gltf_loader::{GltfDiagnostic, decode_authored_glb};
use crate::{
    AlphaMode3d, DecodedGltfDocument, GltfError, GltfSceneAsset, MAX_GLTF_SCENE_INSTANCED_INDICES,
    MAX_GLTF_SCENE_INSTANCED_VERTICES, MAX_GLTF_SCENE_SUBMESH_INSTANCES,
    MAX_GLTF_TOTAL_IMAGE_BYTES, Mesh3d, MeshAsset, StandardMaterial3d, box_mesh, plane, uv_sphere,
};

#[cfg(test)]
mod tests;

/// Includes the authored parent chain. The first root has depth one.
pub const MAX_HIERARCHY_DEPTH_3D: u32 = 272;
/// The total verified GLB file budget counts each distinct source path once.
pub const MAX_MESH_SOURCE_BYTES_3D: u64 = 768 * 1024 * 1024;
/// Cap repeated expansion of non-drawing GLB parents as well as drawing nodes.
pub const MAX_DERIVED_NODES_3D: u64 = 16_384;
/// Per-table aggregate across unique GLBs. Even unselected nodes, submeshes,
/// materials, meshes and images count toward their respective ceilings.
pub const MAX_GLB_TABLE_ENTRIES_3D: u64 = 16_384;
/// Optional metadata is reported once per source and source location.
pub const MAX_MESH_DIAGNOSTICS_3D: u64 = 8192;

/// GLB paths are the canonical, project-relative keys of the verified source set.
#[derive(Debug, Clone, Copy)]
pub enum MeshSource3d<'a> {
    Box,
    Plane,
    Sphere,
    Glb { path: &'a str, bytes: &'a [u8] },
}

/// One resolved authored component. The owner already carries its root render key.
#[derive(Debug, Clone, Copy)]
pub struct MeshRequest3d<'a> {
    pub scene_entity: u64,
    pub owner: Entity,
    pub source: MeshSource3d<'a>,
    pub tint: Color,
    pub cast_shadows: bool,
    pub receive_shadows: bool,
}

impl<'a> MeshRequest3d<'a> {
    #[must_use]
    pub fn new(scene_entity: u64, owner: Entity, source: MeshSource3d<'a>) -> Self {
        Self {
            scene_entity,
            owner,
            source,
            tint: Color::WHITE,
            cast_shadows: true,
            receive_shadows: true,
        }
    }
}

/// Attributes a source diagnostic to its first owner in render order.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct MeshDiagnostic3d {
    pub scene_entity: u64,
    pub detail: GltfDiagnostic,
}

/// The key identifies the owner and, where applicable, the specific derived draw.
/// A decoder error retains its original typed details and source-local JSON path.
#[derive(Debug, thiserror::Error)]
#[error("{code} at {path}. Expected {expected}, got {got}. {hint}")]
pub struct MeshResolveError3d {
    pub code: &'static str,
    pub key: RenderOrderKey3d,
    pub path: String,
    pub expected: String,
    pub got: String,
    pub hint: &'static str,
    #[source]
    pub gltf: Option<GltfError>,
}

type Result3d<T> = Result<T, Box<MeshResolveError3d>>;

fn issue(
    key: RenderOrderKey3d,
    code: &'static str,
    field: &str,
    expected: impl Into<String>,
    got: impl Into<String>,
    hint: &'static str,
) -> Box<MeshResolveError3d> {
    Box::new(MeshResolveError3d {
        key,
        code,
        path: format!(
            "scene/entities/{}/components/engine.mesh3d/{field}",
            key.scene_entity
        ),
        expected: expected.into(),
        got: got.into(),
        hint,
        gltf: None,
    })
}

fn inspect_failure_error(
    key: RenderOrderKey3d,
    failure: crate::gltf_loader::GlbInspectFailure,
    gltf: Option<GltfError>,
) -> Box<MeshResolveError3d> {
    let field = if failure.path.is_empty() || &*failure.path == "file" {
        "glb".to_owned()
    } else {
        format!("glb#{}", failure.path)
    };
    let mut result = issue(
        key,
        failure.code,
        &field,
        failure.expected.into_string(),
        failure.got.into_string(),
        failure.hint,
    );
    result.gltf = gltf;
    result
}

fn source_error(key: RenderOrderKey3d, error: GltfError) -> Box<MeshResolveError3d> {
    let failure = crate::gltf_loader::GlbInspectFailure::from_gltf_error(&error);
    inspect_failure_error(key, failure, Some(error))
}

fn not_resident(key: RenderOrderKey3d, missing: &'static str) -> Box<MeshResolveError3d> {
    issue(
        key,
        "mesh3d_asset_not_resident",
        "source",
        "a loaded mesh, material and all referenced images",
        missing,
        "Resolve the complete mesh batch before presenting a frame.",
    )
}

/// Retained table entries in unique GLBs, independent of active instance counts.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct MeshTableCounts3d {
    pub nodes: u64,
    pub meshes: u64,
    pub submeshes: u64,
    pub materials: u64,
    pub images: u64,
    pub diagnostics: u64,
}

impl MeshTableCounts3d {
    fn include(
        &mut self,
        doc: &DecodedGltfDocument,
        diagnostics: usize,
        key: RenderOrderKey3d,
    ) -> Result3d<()> {
        for (total, count, label) in [
            (&mut self.nodes, doc.nodes.len(), "decoded nodes"),
            (&mut self.meshes, doc.meshes.len(), "decoded meshes"),
            (
                &mut self.materials,
                doc.materials.len(),
                "decoded materials",
            ),
            (&mut self.images, doc.images.len(), "decoded images"),
        ] {
            charge(total, count, MAX_GLB_TABLE_ENTRIES_3D, key, label)?;
        }
        for mesh in &doc.meshes {
            charge(
                &mut self.submeshes,
                mesh.submeshes.len(),
                MAX_GLB_TABLE_ENTRIES_3D,
                key,
                "decoded submeshes",
            )?;
        }
        charge(
            &mut self.diagnostics,
            diagnostics,
            MAX_MESH_DIAGNOSTICS_3D,
            key,
            "source diagnostics",
        )
    }
}

/// Instancing counts include every reachable node of every request. Repeated
/// source bytes and decoded images are charged only once, including unused images.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct MeshTotals3d {
    pub decoded: MeshTableCounts3d,
    pub source_bytes: u64,
    pub image_bytes: u64,
    pub derived_nodes: u64,
    pub submeshes: u64,
    pub vertices: u64,
    pub indices: u64,
}

/// Draws are keyed by source primitive ordinal, independent of material reuse.
#[derive(Debug, Clone)]
pub struct ResolvedDraw3d {
    pub key: RenderOrderKey3d,
    pub entity: Entity,
    pub material_slot: u32,
    /// Index in the decoded document's material table, including its fallback if used.
    pub material_index: Option<u32>,
    binding: Weak<Binding>,
}

impl ResolvedDraw3d {
    /// Resolve the current handles without trusting a cached ECS component or slot.
    pub fn handles(
        &self,
        world: &World,
    ) -> Result3d<(Handle<MeshAsset>, Handle<StandardMaterial3d>)> {
        let missing = || not_resident(self.key, "missing or changed mesh binding");
        let node = RenderOrderKey3d {
            primitive: 0,
            ..self.key
        };
        let binding = self.binding.upgrade().ok_or_else(missing)?;
        if binding.entity != self.entity || binding.key != node || !binding.is_current(world) {
            return Err(missing());
        }
        let expected = binding.mesh.as_ref().ok_or_else(missing)?;
        let mesh = world.get::<&Mesh3d>(self.entity).map_err(|_| missing())?;
        let slot = usize::try_from(self.material_slot).map_err(|_| missing())?;
        let material = mesh.materials.get(slot).ok_or_else(missing)?;
        if !mesh.mesh.same_binding(&expected.mesh)
            || !material.same_binding(expected.materials.get(slot).ok_or_else(missing)?)
        {
            return Err(missing());
        }
        Ok((mesh.mesh.clone(), material.clone()))
    }
}

impl StandardMaterial3d {
    /// Texture flags and GPU bindings follow this order. Base colour and emissive
    /// use sRGB. Metallic/roughness, normal and occlusion use linear sampling.
    #[must_use]
    pub fn texture_handles(&self) -> [Option<&Handle<ImageAsset>>; 5] {
        [
            self.base_color_texture.as_ref(),
            self.metallic_roughness_texture.as_ref(),
            self.normal_texture.as_ref(),
            self.occlusion_texture.as_ref(),
            self.emissive_texture.as_ref(),
        ]
    }
}

// Entity IDs and source keys can recur when a world is rebuilt. This private
// marker witnesses only membership in the live attachment, never render order.
// Neither a copied draw nor an abandoned marker keeps old asset handles alive.
struct Attached(Weak<Binding>);

#[derive(Debug)]
struct Binding {
    entity: Entity,
    key: RenderOrderKey3d,
    // Some only for derived nodes. Authored owners keep their own hierarchy.
    parent: Option<Entity>,
    had_children: bool,
    // One handle set per drawing entity, shared by all its primitives.
    mesh: Option<Mesh3d>,
}

impl Binding {
    fn is_current(self: &Arc<Self>, world: &World) -> bool {
        world.get::<&Attached>(self.entity).is_ok_and(|marker| {
            marker
                .0
                .upgrade()
                .is_some_and(|current| Arc::ptr_eq(self, &current))
        }) && world
            .get::<&RenderOrderKey3d>(self.entity)
            .is_ok_and(|key| *key == self.key)
            && self.parent.is_none_or(|parent| {
                world
                    .get::<&Parent>(self.entity)
                    .is_ok_and(|p| p.0 == parent)
            })
    }

    fn same_mesh(&self, world: &World) -> bool {
        match (&self.mesh, world.get::<&Mesh3d>(self.entity)) {
            (None, Err(_)) => true,
            (Some(expected), Ok(current)) => {
                expected.mesh.same_binding(&current.mesh)
                    && expected.materials.len() == current.materials.len()
                    && expected
                        .materials
                        .iter()
                        .zip(&current.materials)
                        .all(|(a, b)| a.same_binding(b))
            }
            _ => false,
        }
    }
}

/// Session-local attachments only. No entry in this set is a new authored actor.
#[derive(Debug, Default)]
pub struct ResolvedMeshes3d {
    pub totals: MeshTotals3d,
    pub diagnostics: Vec<MeshDiagnostic3d>,
    draws: Vec<ResolvedDraw3d>,
    nodes: BTreeMap<RenderOrderKey3d, Entity>,
    bindings: Vec<Arc<Binding>>,
}

impl ResolvedMeshes3d {
    /// Every selected primitive, including hidden owners, in stable key order.
    pub fn draws(&self) -> &[ResolvedDraw3d] {
        &self.draws
    }

    /// Only derived GLB nodes, including non-drawing parents, in source index order.
    pub fn nodes(&self) -> &BTreeMap<RenderOrderKey3d, Entity> {
        &self.nodes
    }

    fn check_bindings(&self, world: &World) -> Result3d<()> {
        for binding in &self.bindings {
            if !binding.is_current(world) || !binding.same_mesh(world) {
                return Err(not_resident(binding.key, "missing or changed mesh binding"));
            }
        }
        Ok(())
    }

    /// Check CPU residency after setup or asset eviction. GPU upload is checked
    /// separately by the renderer using the same handles.
    pub fn check_resident(&self, world: &World, assets: &AssetServer) -> Result3d<()> {
        self.check_bindings(world)?;
        for draw in &self.draws {
            let (geometry, material) = draw.handles(world)?;
            let primitive = usize::try_from(draw.key.primitive)
                .map_err(|_| not_resident(draw.key, "primitive index"))?;
            if !assets.owns_handle(&geometry) || !assets.owns_handle(&material) {
                return Err(not_resident(
                    draw.key,
                    "mesh or material belongs to a different asset server",
                ));
            }
            let slot = assets
                .get(&geometry)
                .and_then(|m| m.submeshes.get(primitive))
                .and_then(|s| u32::try_from(s.material_slot).ok());
            if slot != Some(draw.material_slot) {
                return Err(not_resident(draw.key, "mesh or primitive material slot"));
            }
            let material = assets
                .get(&material)
                .ok_or_else(|| not_resident(draw.key, "material"))?;
            if material
                .texture_handles()
                .into_iter()
                .flatten()
                .any(|h| !assets.owns_handle(h) || assets.get(h).is_none())
            {
                return Err(not_resident(draw.key, "material texture"));
            }
        }
        Ok(())
    }

    /// Remove only this batch's bindings. Authored entities and their original
    /// children remain in the world. The server retires unused assets on pump.
    /// A foreign or superseded batch leaves the entire graph untouched.
    pub fn detach(self, world: &mut World) {
        if self.check_bindings(world).is_err() {
            return;
        }
        let derived = self.derived_entities();
        // A later child attached to a derived node must not be orphaned.
        if !derived.is_empty()
            && world
                .query::<(Entity, &Parent)>()
                .iter()
                .any(|(child, parent)| derived.contains(&parent.0) && !derived.contains(&child))
        {
            return;
        }
        self.remove_installed(world, &derived);
    }

    fn derived_entities(&self) -> HashSet<Entity> {
        self.nodes.values().copied().collect()
    }

    // Also used to roll back an incomplete install under exclusive access.
    fn remove_installed(&self, world: &mut World, derived: &HashSet<Entity>) {
        for binding in self.bindings.iter().filter(|b| b.parent.is_none()) {
            let owner = binding.entity;
            let _ = world.remove_one::<Attached>(owner);
            if binding.mesh.is_some() {
                let _ = world.remove_one::<Mesh3d>(owner);
            } else {
                let empty = if let Ok(mut children) = world.get::<&mut Children>(owner) {
                    children.0.retain(|child| !derived.contains(child));
                    children.0.is_empty()
                } else {
                    false
                };
                if empty && !binding.had_children {
                    let _ = world.remove_one::<Children>(owner);
                }
            }
        }
        for &entity in self.nodes.values() {
            let _ = world.despawn(entity);
        }
    }
}

/// The three instanced geometry limits apply across the entire scene, including
/// primitives. A reused GLB still contributes its full drawing work per owner.
fn charge(
    current: &mut u64,
    amount: impl TryInto<u64>,
    limit: impl TryInto<u64>,
    key: RenderOrderKey3d,
    label: &'static str,
) -> Result3d<()> {
    let next = amount.try_into().ok().and_then(|n| current.checked_add(n));
    let limit = limit.try_into().ok();
    match (next, limit) {
        (Some(n), Some(max)) if n <= max => {
            *current = n;
            Ok(())
        }
        _ => Err(issue(
            key,
            "mesh3d_limit_exceeded",
            "source",
            format!("{label} <= {}", limit.unwrap_or(u64::MAX)),
            next.map_or_else(|| "u64 overflow".into(), |n| n.to_string()),
            "Reduce mesh complexity, repeated instances or source size.",
        )),
    }
}

fn index(value: usize, key: RenderOrderKey3d) -> Result3d<u32> {
    u32::try_from(value).map_err(|_| {
        issue(
            key,
            "mesh3d_limit_exceeded",
            "source",
            "a u32 source index",
            "index exceeds u32",
            "Split the source into smaller meshes.",
        )
    })
}

fn valid_rgba(color: Color) -> bool {
    [color.r, color.g, color.b, color.a]
        .into_iter()
        .all(|c| (0.0..=1.0).contains(&c))
}

#[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
enum SourceId<'a> {
    Box,
    Plane,
    Sphere,
    Glb(&'a str),
}

enum Geometry {
    Primitive(MeshAsset),
    Glb(DecodedGltfDocument),
}

#[derive(Default)]
struct Batch<'a> {
    sources: Vec<Geometry>,
    instances: Vec<Instance<'a>>,
    result: ResolvedMeshes3d,
    // Unused geometry still consumes memory in the decoded source.
    decoded_vertices: u64,
    decoded_indices: u64,
}

struct Instance<'a> {
    request: MeshRequest3d<'a>,
    source: usize,
    visible: bool,
    nodes: Vec<Node>,
}

struct Node {
    key: RenderOrderKey3d,
    index: usize,
    parent: Option<usize>,
    global: Mat4,
    draws: Vec<Draw>,
}

struct Draw {
    key: RenderOrderKey3d,
    material_slot: u32,
    material_index: u32,
}

impl Batch<'_> {
    fn add_source(&mut self, source: MeshSource3d<'_>, key: RenderOrderKey3d) -> Result3d<usize> {
        let geometry = match source {
            MeshSource3d::Box => Geometry::Primitive(box_mesh(Vec3::ONE)),
            MeshSource3d::Plane => Geometry::Primitive(plane(Vec2::ONE)),
            MeshSource3d::Sphere => Geometry::Primitive(uv_sphere(0.5, 32, 16)),
            MeshSource3d::Glb { bytes, .. } => {
                let raw_len = u64::try_from(bytes.len()).map_err(|_| {
                    issue(
                        key,
                        "glb_file_too_large",
                        "glb",
                        format!("at most {} bytes", crate::gltf_loader::MAX_GLB_FILE_BYTES),
                        "overflow",
                        "Split or decimate the asset below the 160 MiB single-.glb ceiling.",
                    )
                })?;
                crate::gltf_loader::check_glb_file_bytes(raw_len)
                    .map_err(|e| source_error(key, e))?;
                charge(
                    &mut self.result.totals.source_bytes,
                    bytes.len(),
                    MAX_MESH_SOURCE_BYTES_3D,
                    key,
                    "source bytes",
                )?;
                let glb = decode_authored_glb(bytes).map_err(|e| source_error(key, e))?;
                crate::gltf_loader::summarize_authored_glb(&glb, raw_len, String::new())
                    .map_err(|f| inspect_failure_error(key, f, None))?;
                self.result
                    .totals
                    .decoded
                    .include(&glb.document, glb.diagnostics.len(), key)?;
                self.result
                    .diagnostics
                    .extend(glb.diagnostics.into_iter().map(|detail| MeshDiagnostic3d {
                        scene_entity: key.scene_entity,
                        detail,
                    }));
                Geometry::Glb(glb.document)
            }
        };
        let meshes = match &geometry {
            Geometry::Primitive(m) => std::slice::from_ref(m),
            Geometry::Glb(doc) => {
                for image in &doc.images {
                    charge(
                        &mut self.result.totals.image_bytes,
                        image.rgba8.len(),
                        MAX_GLTF_TOTAL_IMAGE_BYTES,
                        key,
                        "decoded RGBA bytes",
                    )?;
                }
                validate_materials(doc, key)?;
                &doc.meshes[..]
            }
        };
        for (i, mesh) in meshes.iter().enumerate() {
            charge(
                &mut self.decoded_vertices,
                mesh.vertices.len(),
                MAX_GLTF_SCENE_INSTANCED_VERTICES,
                key,
                "decoded vertices",
            )?;
            charge(
                &mut self.decoded_indices,
                mesh.indices.len(),
                MAX_GLTF_SCENE_INSTANCED_INDICES,
                key,
                "decoded indices",
            )?;
            let position = index(i, key)?;
            mesh.validate().map_err(|e| {
                issue(
                    key,
                    "mesh3d_invalid_geometry",
                    &format!("glb#meshes[{position}]"),
                    "finite triangle geometry",
                    e.to_string(),
                    "Repair the mesh attributes and triangle indices.",
                )
            })?;
            if !mesh.aabb.is_valid()
                || !mesh.bounding_sphere.radius.is_finite()
                || mesh
                    .submeshes
                    .iter()
                    .any(|s| s.index_count < 3 || !s.aabb.is_valid())
            {
                return Err(issue(
                    key,
                    "mesh3d_invalid_geometry",
                    &format!("glb#meshes[{position}]"),
                    "non-empty triangles with finite bounds",
                    "empty or unbounded geometry",
                    "Check vertex positions and the indexed triangle ranges.",
                ));
            }
        }
        let i = self.sources.len();
        self.sources.push(geometry);
        Ok(i)
    }
}

fn validate_materials(doc: &DecodedGltfDocument, key: RenderOrderKey3d) -> Result3d<()> {
    for (i, d) in doc.materials.iter().enumerate() {
        let position = index(i, key)?;
        let m = &d.material;
        let valid_images = [
            d.base_color_image,
            d.metallic_roughness_image,
            d.normal_image,
            d.occlusion_image,
            d.emissive_image,
        ]
        .into_iter()
        .flatten()
        .all(|j| j < doc.images.len());
        if !valid_images
            || !valid_rgba(m.base_color)
            || !valid_rgba(m.emissive)
            || !m.normal_scale.is_finite()
            || [m.metallic, m.roughness, m.occlusion_strength]
                .into_iter()
                .any(|v| !(0.0..=1.0).contains(&v))
            || matches!(m.alpha_mode, AlphaMode3d::Mask(c) if !c.is_finite() || c<0.0)
        {
            return Err(issue(
                key,
                "mesh3d_invalid_material",
                &format!("glb#materials[{position}]"),
                "valid PBR factors and embedded image references",
                "invalid material",
                "Check colour, metallic, roughness, alpha and texture settings.",
            ));
        }
    }
    Ok(())
}

impl MeshTotals3d {
    fn instance(&mut self, mesh: &MeshAsset, key: RenderOrderKey3d) -> Result3d<()> {
        charge(
            &mut self.submeshes,
            mesh.submeshes.len(),
            MAX_GLTF_SCENE_SUBMESH_INSTANCES,
            key,
            "submesh instances",
        )?;
        charge(
            &mut self.vertices,
            mesh.vertices.len(),
            MAX_GLTF_SCENE_INSTANCED_VERTICES,
            key,
            "instanced vertices",
        )?;
        charge(
            &mut self.indices,
            mesh.indices.len(),
            MAX_GLTF_SCENE_INSTANCED_INDICES,
            key,
            "instanced indices",
        )
    }

    fn nodes(
        &mut self,
        geometry: &Geometry,
        owner: HierarchyState3d,
        root: RenderOrderKey3d,
    ) -> Result3d<Vec<Node>> {
        let doc = match geometry {
            Geometry::Primitive(mesh) => {
                self.instance(mesh, root)?;
                return Ok(Vec::new());
            }
            Geometry::Glb(doc) => doc,
        };
        // The decoder proved the root and child indices describe a bounded forest.
        // Walk only the selected scene, retaining original (possibly sparse) node IDs.
        let mut stack = Vec::new();
        for &i in doc.scene_roots.iter().rev() {
            stack.push((i, None, owner.global, 1_u32));
        }
        let mut nodes = Vec::new();
        while let Some((i, parent, parent_global, depth)) = stack.pop() {
            let key = RenderOrderKey3d::glb(root.scene_entity, index(i, root)?, 0);
            charge(
                &mut self.derived_nodes,
                1_u64,
                MAX_DERIVED_NODES_3D,
                key,
                "derived nodes",
            )?;
            if !owner
                .depth
                .checked_add(depth)
                .is_some_and(|n| n <= MAX_HIERARCHY_DEPTH_3D)
            {
                return Err(issue(
                    key,
                    "hierarchy_depth_exceeded",
                    "glb",
                    format!("combined depth <= {MAX_HIERARCHY_DEPTH_3D}"),
                    format!("authored depth {}, GLB depth {depth}", owner.depth),
                    "Reduce the parent chain or flatten the GLB hierarchy.",
                ));
            }
            let node = &doc.nodes[i];
            let global = parent_global * node.local_transform.compute_matrix();
            if !node.local_matrix.is_finite()
                || !node.local_transform.rotation.is_normalized()
                || !node.world_matrix.is_finite()
                || !global.is_finite()
            {
                return Err(issue(
                    key,
                    "hierarchy_non_finite",
                    &format!("glb#nodes[{}]", index(i, root)?),
                    "finite local and world transforms",
                    "invalid GLB transform",
                    "Check rotations, scale and the cumulative transform of each parent.",
                ));
            }
            let mut draws = Vec::new();
            if let Some(mi) = node.mesh_index {
                // The renderer has no normals for a flattened mesh, so it would only be missing.
                if global.determinant() == 0.0 {
                    return Err(issue(
                        key,
                        "mesh_scale_zero",
                        &format!("glb#nodes[{}]/scale", index(i, root)?),
                        "a scale other than zero on every axis",
                        "a mesh flattened to nothing",
                        "Give the node a scale in the model's own program, or delete it there.",
                    ));
                }
                let mesh = &doc.meshes[mi];
                self.instance(mesh, key)?;
                for (j, sub) in mesh.submeshes.iter().enumerate() {
                    let draw = RenderOrderKey3d {
                        primitive: index(j, key)?,
                        ..key
                    };
                    let material = doc.mesh_material_indices[mi]
                        .get(sub.material_slot)
                        .filter(|&&m| m < doc.materials.len())
                        .ok_or_else(|| not_resident(draw, "invalid primitive material slot"))?;
                    draws.push(Draw {
                        key: draw,
                        material_slot: index(sub.material_slot, key)?,
                        material_index: index(*material, key)?,
                    });
                }
            }
            let position = nodes.len();
            nodes.push(Node {
                key,
                index: i,
                parent,
                global,
                draws,
            });
            for &child in node.children.iter().rev() {
                // Depth already passed the combined bound of 272.
                stack.push((child, Some(position), global, depth + 1));
            }
        }
        Ok(nodes)
    }
}

fn prepare<'a>(world: &World, requests: &[MeshRequest3d<'a>]) -> Result3d<Batch<'a>> {
    let mut batch = Batch::default();
    if requests.is_empty() {
        return Ok(batch);
    }
    let mut requests = requests.to_vec();
    requests.sort_unstable_by_key(|r| r.scene_entity);
    let first = RenderOrderKey3d::root(requests[0].scene_entity);
    let hierarchy = preflight_hierarchy_3d(world, MAX_HIERARCHY_DEPTH_3D).map_err(|e| {
        issue(
            e.key.unwrap_or(first),
            e.code,
            "source",
            "a finite acyclic parent chain",
            e.to_string(),
            e.hint,
        )
    })?;
    let mut existing = BTreeMap::new();
    for (e, key) in world.query::<(Entity, &RenderOrderKey3d)>().iter() {
        existing
            .entry(key.scene_entity)
            .and_modify(|binding| *binding = None)
            .or_insert((*key == RenderOrderKey3d::root(key.scene_entity)).then_some(e));
    }
    let mut cache: BTreeMap<SourceId<'_>, (usize, Option<&[u8]>)> = BTreeMap::new();
    let mut previous = None;
    for request in requests {
        let key = RenderOrderKey3d::root(request.scene_entity);
        if previous == Some(request.scene_entity)
            || existing.get(&request.scene_entity) == Some(&None)
        {
            return Err(issue(
                key,
                "render_order_key_duplicate",
                "source",
                "one unresolved owner",
                "duplicate owner or existing derived nodes",
                "Detach the old mesh batch before resolving again.",
            ));
        }
        previous = Some(request.scene_entity);
        if existing.get(&request.scene_entity) != Some(&Some(request.owner)) {
            return Err(issue(
                key,
                "render_order_key_missing",
                "source",
                "an existing matching root key",
                "missing or mismatched owner key",
                "Bind the authored scene entity before resolving meshes.",
            ));
        }
        if world.get::<&Mesh3d>(request.owner).is_ok() {
            return Err(issue(
                key,
                "mesh3d_already_resolved",
                "source",
                "an owner without runtime geometry",
                "existing Mesh3d",
                "Detach the old mesh batch before resolving again.",
            ));
        }
        if !valid_rgba(request.tint) {
            return Err(issue(
                key,
                "out_of_range",
                "tint",
                "sRGB RGBA in [0,1]",
                format!("{:?}", request.tint),
                "Set every tint channel in the unit interval.",
            ));
        }
        let state = hierarchy.state(request.owner).ok_or_else(|| {
            issue(
                key,
                "hierarchy_parent_missing",
                "source",
                "an authored transform",
                "owner transform missing",
                "Instantiate the 3D owner first.",
            )
        })?;
        let (id, bytes) = match request.source {
            MeshSource3d::Box => (SourceId::Box, None),
            MeshSource3d::Plane => (SourceId::Plane, None),
            MeshSource3d::Sphere => (SourceId::Sphere, None),
            MeshSource3d::Glb { path, bytes } => (SourceId::Glb(path), Some(bytes)),
        };
        let source = if let Some(&(slot, previous_bytes)) = cache.get(&id) {
            // One file drawn many times is one slice, so its bytes need no comparing.
            let one_slice = |(before, now): (&[u8], &[u8])| std::ptr::eq(before, now);
            if !previous_bytes.zip(bytes).is_some_and(one_slice) && previous_bytes != bytes {
                return Err(issue(
                    key,
                    "mesh3d_source_changed",
                    "glb",
                    "one verified version of each source",
                    "different bytes for the same path",
                    "Rebuild the source set from one project generation.",
                ));
            }
            slot
        } else {
            let slot = batch.add_source(request.source, key)?;
            cache.insert(id, (slot, bytes));
            slot
        };
        let nodes = batch
            .result
            .totals
            .nodes(&batch.sources[source], state, key)?;
        batch.instances.push(Instance {
            request,
            source,
            visible: state.visible,
            nodes,
        });
    }
    let mut total = u64::from(world.len());
    charge(
        &mut total,
        batch.result.totals.derived_nodes,
        u32::MAX,
        first,
        "live entities",
    )?;
    Ok(batch)
}

enum Installed {
    Primitive(Mesh3d),
    Glb(GltfSceneAsset),
}

impl Geometry {
    fn register(
        self,
        assets: &mut AssetServer,
        shared: &mut Option<Handle<StandardMaterial3d>>,
    ) -> Installed {
        match self {
            Self::Primitive(geometry) => {
                let material = shared.get_or_insert_with(|| {
                    let h = assets.insert(StandardMaterial3d::default());
                    assets.release_when_unused(&h);
                    h
                });
                let mesh = assets.insert(geometry);
                assets.release_when_unused(&mesh);
                Installed::Primitive(Mesh3d::single(mesh, material.clone()))
            }
            Self::Glb(doc) => {
                let scene = doc.register(assets);
                for h in &scene.images {
                    assets.release_when_unused(h);
                }
                for h in &scene.materials {
                    assets.release_when_unused(h);
                }
                for h in &scene.meshes {
                    assets.release_when_unused(h);
                }
                Installed::Glb(scene)
            }
        }
    }
}

impl ResolvedMeshes3d {
    fn bind(
        &mut self,
        world: &mut World,
        entity: Entity,
        key: RenderOrderKey3d,
        parent: Option<Entity>,
        mesh: Option<Mesh3d>,
    ) -> Result3d<Weak<Binding>> {
        let binding = Arc::new(Binding {
            entity,
            key,
            parent,
            had_children: parent.is_none() && world.get::<&Children>(entity).is_ok(),
            mesh,
        });
        let marker = Attached(Arc::downgrade(&binding));
        match &binding.mesh {
            Some(mesh) => world.insert(entity, (marker, mesh.clone())),
            None => world.insert_one(entity, marker),
        }
        .map_err(|_| not_resident(key, "entity disappeared during installation"))?;
        let weak = Arc::downgrade(&binding);
        self.bindings.push(binding);
        Ok(weak)
    }

    fn install(
        &mut self,
        world: &mut World,
        instance: Instance<'_>,
        source: &Installed,
    ) -> Result3d<()> {
        let r = instance.request;
        let key = RenderOrderKey3d::root(r.scene_entity);
        let missing = |_| not_resident(key, "owner disappeared during installation");
        match source {
            Installed::Primitive(mesh) => {
                let mesh = Mesh3d {
                    tint: r.tint,
                    cast_shadows: r.cast_shadows,
                    receive_shadows: r.receive_shadows,
                    ..mesh.clone()
                };
                let binding = self.bind(world, r.owner, key, None, Some(mesh))?;
                self.draws.push(ResolvedDraw3d {
                    key,
                    entity: r.owner,
                    material_slot: 0,
                    material_index: None,
                    binding,
                });
            }
            Installed::Glb(scene) => {
                self.bind(world, r.owner, key, None, None)?;
                let mut created = Vec::with_capacity(instance.nodes.len());
                for plan in instance.nodes {
                    let node = &scene.nodes[plan.index];
                    // Preorder guarantees the parent already exists, including when its
                    // source node index is higher than this child's.
                    let parent = plan.parent.map_or(r.owner, |i| created[i]);
                    let transform = node.local_transform;
                    let entity = world.spawn((
                        plan.key,
                        Name::new(node.name.as_deref().unwrap_or("GLB node")),
                        Parent(parent),
                        transform,
                        PreviousTransform(transform),
                        GlobalTransform(plan.global),
                        Visibility::VISIBLE,
                        InheritedVisibility(instance.visible),
                    ));
                    created.push(entity);
                    self.nodes.insert(plan.key, entity);
                    let needs_children = match world.get::<&mut Children>(parent) {
                        Ok(mut children) => {
                            children.0.push(entity);
                            false
                        }
                        Err(_) => true,
                    };
                    if needs_children {
                        world
                            .insert_one(parent, Children(vec![entity]))
                            .map_err(missing)?;
                    }
                    let mesh = node.mesh_index.map(|mi| Mesh3d {
                        mesh: scene.meshes[mi].clone(),
                        materials: scene.mesh_materials[mi].clone(),
                        tint: r.tint,
                        cast_shadows: r.cast_shadows,
                        receive_shadows: r.receive_shadows,
                    });
                    let binding = self.bind(world, entity, plan.key, Some(parent), mesh)?;
                    self.draws
                        .extend(plan.draws.into_iter().map(|d| ResolvedDraw3d {
                            key: d.key,
                            entity,
                            material_slot: d.material_slot,
                            material_index: Some(d.material_index),
                            binding: binding.clone(),
                        }));
                }
            }
        }
        Ok(())
    }
}

/// Validate all owners, verified GLBs and combined budgets without publishing
/// assets or entities. Optional metadata notices have the same paths as Play.
pub fn validate_meshes_3d(
    world: &World,
    requests: &[MeshRequest3d<'_>],
) -> Result3d<Vec<MeshDiagnostic3d>> {
    Ok(prepare(world, requests)?.result.diagnostics)
}

/// Resolve one complete batch after authored entities have been attached and
/// before tick zero. The world stays exclusively borrowed from preflight through
/// publication. Each unique asset is registered at its first use in key order.
pub fn resolve_meshes_3d(
    world: &mut World,
    assets: &mut AssetServer,
    requests: &[MeshRequest3d<'_>],
) -> Result3d<ResolvedMeshes3d> {
    let Batch {
        sources,
        instances,
        mut result,
        ..
    } = prepare(world, requests)?;
    let mut shared = None;
    let sources: Vec<_> = sources
        .into_iter()
        .map(|s| s.register(assets, &mut shared))
        .collect();
    for instance in instances {
        let source = &sources[instance.source];
        // Every insertion targets a live, exclusively held entity. If the ECS
        // reports a lost owner nevertheless, remove all attachments in this batch.
        if let Err(error) = result.install(world, instance, source) {
            result.remove_installed(world, &result.derived_entities());
            return Err(error);
        }
    }
    result.draws.sort_unstable_by_key(|draw| draw.key);
    Ok(result)
}
