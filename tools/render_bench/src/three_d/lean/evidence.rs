//! Evidence assembled outside timed work. Pass names describe the restricted B workload
//! and can be checked against timestamp labels when the backend exposes them.
use super::{Lean, SHADOW_ATLAS};
use engine_gpu_3d::{Frame3dStats, MAX_OBJECTS_3D, MAX_POINT_LIGHTS_3D};
use serde_json::{Value, json};

impl Lean {
    pub fn settings(&self) -> Value {
        let reference = self.normal.is_some();
        let mut differences = Vec::new();
        if !self.scene.point_lights.is_empty() {
            differences.push("B uses smooth local attenuation (1-(d/r)^2)^2/(d^2+0.25), without A's distance bands.");
            differences.push("B uses Lambert diffuse / pi and its own Smith term. Punctual light values are unchanged.");
        }
        if reference {
            differences.extend([
                "B uses a different procedural sky, a black specular environment and a scalar stylized reference and rim model.",
                "B generates filtered mips for the normal map. The translucent blend and one half-resolution bloom level precede the final tone curve.",
                "B requests four directional cascades in a 2x2 atlas, with four linear depth comparisons per tile instead of A's 3x3 PCF.",
            ]);
        }
        let s = &self.scene;
        let sky = if s.sky_atmosphere.enabled {
            json!(s.sky_atmosphere.sanitized())
        } else {
            json!({"enabled":false, "zenith":s.sky_zenith, "horizon":s.sky_horizon, "ground":s.ground_ambient})
        };
        json!({
            "input_sha256":self.digest,
            "size":self.renderer.viewport_size_px(),
            "output_format":self.target.format,
            "output_transfer":"sRGB",
            "viewport":self.target.viewport_rect_px,
            "msaa_samples":self.renderer.active_msaa_samples(),
            "resource_table":self.renderer.resource_table_mode(),
            "vertex_layout":"56-byte rigid, white input vertex colours, u32 indices",
            "camera":s.camera,
            "projection":s.projection,
            "camera_relative_view_cols":s.camera.view_matrix_camera_relative().to_cols_array_2d(),
            "coordinates":"right-handed Y-up metres, f64 camera-relative translation, Z in [0,1]",
            "tonemap":s.tonemap_mode,
            "exposure":s.exposure,
            "lamp_scale":s.global_lamp_scale,
            "sun":s.sun,
            "ambient_sh":s.custom_sh_irradiance.map(|sh|sh.coeffs),
            "specular_ibl":"black, all five mips",
            "sky":sky,
            "fog":s.fog,
            "bloom":reference.then_some([s.bloom_threshold,s.bloom_intensity]),
            "stylized_reference_gain":reference.then_some([s.stylized_ref_ratio,s.stylized_max_gain]),
            "normal_map_size":reference.then_some([32_u32,32]),
            "differences":differences,
        })
    }

    /// Interpret B's frame counters only for the allowed workloads. Report indirect
    /// commands separately because a culled command can execute zero instances.
    pub fn counters(&self, stats: &Frame3dStats) -> Result<Value, String> {
        let count = |n| u32::try_from(n).map_err(|_| "benchmark count exceeds u32");
        let regular = count(self.scene.items.len())?;
        let batches = count(self.scene.instanced_batches.len())?;
        let slots = regular
            .checked_add(batches)
            .ok_or("object count overflow")?;
        let accepted = regular.min(MAX_OBJECTS_3D);
        let instances = self
            .scene
            .instanced_batches
            .iter()
            .try_fold(0_u32, |n, batch| {
                n.checked_add(count(batch.instances.len())?)
                    .ok_or("instance count overflow")
            })?;
        let lights = count(self.scene.point_lights.len())?
            .checked_add(count(self.scene.spot_lights.len())?)
            .ok_or("light count overflow")?;
        let submitted = stats
            .forward_draws
            .checked_add(stats.transparent_draws)
            .ok_or("forward draw count overflow")?;
        let regular_draws = submitted
            .checked_sub(stats.instanced_batches_drawn)
            .ok_or("instanced draw count exceeds forward and transparent draws")?;
        let indirect = if stats.used_gpu_frustum_culling {
            regular_draws
        } else {
            0
        };
        let cpu_culled = if stats.used_gpu_frustum_culling {
            None
        } else {
            Some(
                accepted
                    .checked_sub(regular_draws)
                    .ok_or("regular draws exceed accepted slots")?,
            )
        };
        let capped_lights = lights
            .checked_sub(stats.active_point_lights)
            .ok_or("pack count exceeds offered local lights")?;
        let mut passes = Vec::new();
        if stats.shadows_enabled {
            passes.push("shadow_depth_3d");
        }
        if stats.used_compute_clusters {
            passes.push("cluster_cull_3d");
        }
        if stats.used_gpu_frustum_culling {
            passes.push("frustum_cull_3d");
        }
        passes.push("forward_plus_hdr_3d");
        if stats.bloom_enabled {
            passes.extend(["bloom_extract_3d", "bloom_blur_h_3d", "bloom_blur_v_3d"]);
        }
        passes.extend(["tonemap_ldr_3d", "tonemap_ext_3d"]);
        // Each present fixture has one sky triangle, both tone passes and optionally
        // three bloom draws. An instanced batch is already a forward draw.
        let fullscreen = if stats.bloom_enabled { 6_u32 } else { 3 };
        let draws = submitted
            .checked_add(stats.shadow_draws)
            .and_then(|n| n.checked_add(fullscreen))
            .ok_or("draw count overflow")?;
        Ok(json!({
            "expected_external_passes":passes,
            "hdr_format": if stats.used_hdr_float {"Rgba16Float"} else {"Rgba8Unorm"},
            "hdr_encode_scale": if stats.used_hdr_float {1.0} else {0.25},
            "shadow_cascades": if stats.shadows_enabled {4_u32} else {0_u32},
            "shadow_atlas_px":stats.shadows_enabled.then_some([SHADOW_ATLAS;2]),
            "regular_offered":regular,
            "regular_accepted_inferred":accepted,
            "regular_cpu_culled_inferred":cpu_culled,
            "regular_visible":Value::Null,
            "batch_slots_offered":batches,
            "instances_offered":instances,
            "object_slot_cap":MAX_OBJECTS_3D,
            "objects_capped_inferred":slots.saturating_sub(MAX_OBJECTS_3D),
            "lights_offered":lights,
            "lights_packed":stats.active_point_lights,
            "lights_capped":capped_lights,
            "light_cap":MAX_POINT_LIGHTS_3D,
            "light_order":"point then spot, source prefix inferred from packing. No per-light visibility readback.",
            "input_triangles":self.triangles,
            "rasterized_triangles":Value::Null,
            "triangle_limit":"Indirect counts and per-pixel visibility are not exposed by Frame3dStats.",
            "sky_draws":1_u32,
            "tonemap_draws":2_u32,
            "draws_estimate":draws,
            "indirect_commands_inferred":indirect,
            "dispatches_inferred":u32::from(stats.used_compute_clusters) + u32::from(stats.used_gpu_frustum_culling),
        }))
    }
}
