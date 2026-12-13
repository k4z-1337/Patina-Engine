//! Coarse statically-linked render feature plugins and registry.
//!
//! Implements the adaptability contract from the lean graphics plan (§5.2 & §9):
//! features are coarse units (pass group, lighting, post-processing, debug overlay — never
//! a callback per sprite). Removing or disabling an optional feature must leave core
//! features and sibling features compiling, validating, and running without editing their code.

use std::collections::BTreeMap;

use serde::{Deserialize, Serialize};
use thiserror::Error;

use crate::capabilities::{GpuCapabilities, GpuTier};
use crate::error::GpuError;
use crate::pass_plan::{
    DeclaredPass, DeclaredTarget, PassPlan, PassValidationError, ResolvedPassPlan,
};

/// Declarative metadata published by every coarse [`RenderFeature`].
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct FeatureManifest {
    /// Stable unique feature identifier (e.g. `"core_scene"`, `"hdr_bloom"`, `"gpu_cull"`).
    pub name: String,
    /// Feature contract version.
    pub version: u32,
    /// Minimum capability tier required by this feature's primary path.
    pub required_tier: GpuTier,
    /// Whether this feature requires compute shaders.
    pub requires_compute: bool,
    /// Whether this feature requires storage buffers.
    pub requires_storage_buffers: bool,
    /// Whether this feature requires indirect draw / dispatch.
    pub requires_indirect_draw: bool,
    /// Whether this feature requires renderable+filterable HDR (`Rgba16Float`) targets.
    pub requires_hdr: bool,
    /// Whether this feature may be disabled or skipped cleanly on unsupported tiers.
    pub optional: bool,
    /// Plain-language description of what happens when this feature falls back or disables.
    pub fallback_description: String,
    /// Logical targets introduced by this feature.
    pub declared_targets: Vec<DeclaredTarget>,
    /// Declared passes contributed by this feature in execution order.
    pub declared_passes: Vec<DeclaredPass>,
}

impl Default for FeatureManifest {
    fn default() -> Self {
        Self {
            name: String::new(),
            version: 1,
            required_tier: GpuTier::Tier0WebGl2Compat,
            requires_compute: false,
            requires_storage_buffers: false,
            requires_indirect_draw: false,
            requires_hdr: false,
            optional: true,
            fallback_description: "disables cleanly".to_owned(),
            declared_targets: Vec::new(),
            declared_passes: Vec::new(),
        }
    }
}

/// Coarse statically-linked render feature plugin.
pub trait RenderFeature {
    /// Returns this feature's static capability & pass manifest.
    fn manifest(&self) -> FeatureManifest;
}

/// Resolution status of one registered feature for a specific [`GpuCapabilities`].
#[non_exhaustive]
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub enum FeatureStatus {
    /// Feature is enabled and all required capabilities are satisfied.
    Active,
    /// Feature was explicitly disabled by configuration or user toggle.
    Disabled,
    /// Optional feature was cleanly skipped because the active device lacks a requirement.
    SkippedUnsupported {
        /// Missing capability description.
        reason: String,
        /// Documented fallback behavior from the feature manifest.
        fallback_description: String,
    },
}

/// Errors returned while compiling a [`RenderFeatureRegistry`] into a [`CompiledFeaturePlan`].
#[non_exhaustive]
#[derive(Debug, Clone, PartialEq, Eq, Error)]
pub enum FeaturePlanError {
    /// A required (non-optional) feature is unsupported on the active device.
    #[error("required render feature `{feature}` is unsupported on {active_tier:?}: {reason}")]
    UnsupportedRequiredFeature {
        /// Feature name.
        feature: String,
        /// Missing capability description.
        reason: String,
        /// Active device tier.
        active_tier: GpuTier,
    },
    /// Assembled pass plan failed ordering or target validation.
    #[error("assembled pass plan invalid: {0}")]
    InvalidPassPlan(#[from] PassValidationError),
}

/// Validated frame plan compiled from all registered features for one [`GpuCapabilities`].
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct CompiledFeaturePlan {
    /// Resolved active pass order and per-pass status.
    pub pass_plan: ResolvedPassPlan,
    /// Per-feature status in deterministic ascending name order.
    pub feature_statuses: BTreeMap<String, FeatureStatus>,
}

struct RegisteredFeature {
    feature: Box<dyn RenderFeature>,
    enabled: bool,
}

/// Ordered registry of coarse [`RenderFeature`] plugins.
#[derive(Default)]
pub struct RenderFeatureRegistry {
    features: Vec<RegisteredFeature>,
}

impl RenderFeatureRegistry {
    /// Creates an empty feature registry.
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// Registers a coarse render feature. Rejects empty or duplicate feature names.
    pub fn register(&mut self, feature: Box<dyn RenderFeature>) -> Result<(), GpuError> {
        let manifest = feature.manifest();
        if manifest.name.trim().is_empty() {
            return Err(GpuError::InvalidDescriptor {
                field: "FeatureManifest.name",
                detail: "render feature name cannot be empty".to_owned(),
            });
        }
        if self
            .features
            .iter()
            .any(|f| f.feature.manifest().name == manifest.name)
        {
            return Err(GpuError::InvalidDescriptor {
                field: "FeatureManifest.name",
                detail: format!("duplicate render feature `{}`", manifest.name),
            });
        }
        self.features.push(RegisteredFeature {
            feature,
            enabled: true,
        });
        Ok(())
    }

    /// Removes a feature completely by name. Returns `true` if found and removed.
    pub fn unregister(&mut self, name: &str) -> bool {
        let before = self.features.len();
        self.features
            .retain(|entry| entry.feature.manifest().name != name);
        self.features.len() != before
    }

    /// Enables or disables a registered feature by name. Returns `true` if found.
    pub fn set_enabled(&mut self, name: &str, enabled: bool) -> bool {
        if let Some(entry) = self
            .features
            .iter_mut()
            .find(|entry| entry.feature.manifest().name == name)
        {
            entry.enabled = enabled;
            true
        } else {
            false
        }
    }

    /// Number of currently registered features.
    #[must_use]
    pub fn len(&self) -> u32 {
        u32::try_from(self.features.len()).unwrap_or(u32::MAX)
    }

    /// Returns `true` when no features are registered.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.features.is_empty()
    }

    /// Evaluates every registered feature against `caps` and compiles their declared targets
    /// and passes into a validated [`CompiledFeaturePlan`] without touching the GPU.
    pub fn compile_plan(
        &self,
        caps: &GpuCapabilities,
    ) -> Result<CompiledFeaturePlan, FeaturePlanError> {
        struct ReconcileFeatureEntry {
            name: String,
            optional: bool,
            fallback_description: String,
            pass_names: Vec<String>,
            missing_req: Option<String>,
        }

        let mut plan = PassPlan::new();
        let mut seen_targets: BTreeMap<String, DeclaredTarget> = BTreeMap::new();
        let mut feature_statuses = BTreeMap::new();
        let mut reconcile_features: Vec<ReconcileFeatureEntry> = Vec::new();

        for entry in &self.features {
            let manifest = entry.feature.manifest();
            for target in &manifest.declared_targets {
                match seen_targets.get(&target.name) {
                    None => {
                        seen_targets.insert(target.name.clone(), target.clone());
                        plan.add_target(target.clone());
                    }
                    Some(existing) if existing == target => {}
                    Some(_) => {
                        return Err(PassValidationError::DuplicateTarget {
                            name: target.name.clone(),
                        }
                        .into());
                    }
                }
            }

            if !entry.enabled {
                if !manifest.optional {
                    return Err(FeaturePlanError::UnsupportedRequiredFeature {
                        feature: manifest.name,
                        reason: "required feature is disabled".to_owned(),
                        active_tier: caps.tier,
                    });
                }
                for mut pass in manifest.declared_passes {
                    pass.optional = true;
                    pass.enabled = false;
                    plan.add_pass(pass);
                }
                feature_statuses.insert(manifest.name, FeatureStatus::Disabled);
                continue;
            }
            let has_any_fallback = manifest
                .declared_passes
                .iter()
                .any(|p| p.fallback_pass.is_some());
            let missing_req = missing_feature_requirement(&manifest, caps);
            if let Some(reason) = missing_req.clone()
                && !has_any_fallback
            {
                if manifest.optional {
                    for mut pass in manifest.declared_passes {
                        pass.optional = true;
                        pass.required_tier = pass.required_tier.max(manifest.required_tier);
                        pass.requires_compute |= manifest.requires_compute;
                        pass.requires_storage_buffers |= manifest.requires_storage_buffers;
                        pass.requires_indirect_draw |= manifest.requires_indirect_draw;
                        pass.requires_hdr |= manifest.requires_hdr;
                        plan.add_pass(pass);
                    }
                    feature_statuses.insert(
                        manifest.name,
                        FeatureStatus::SkippedUnsupported {
                            reason,
                            fallback_description: manifest.fallback_description,
                        },
                    );
                    continue;
                }
                return Err(FeaturePlanError::UnsupportedRequiredFeature {
                    feature: manifest.name,
                    reason,
                    active_tier: caps.tier,
                });
            }

            let fallback_targets: std::collections::BTreeSet<String> = manifest
                .declared_passes
                .iter()
                .filter_map(|p| p.fallback_pass.clone())
                .collect();
            let pass_names: Vec<String> = manifest
                .declared_passes
                .iter()
                .map(|p| p.name.clone())
                .collect();
            let fallback_desc = manifest.fallback_description.clone();
            for mut pass in manifest.declared_passes {
                pass.optional |= manifest.optional;
                if !fallback_targets.contains(&pass.name) {
                    pass.required_tier = pass.required_tier.max(manifest.required_tier);
                    pass.requires_compute |= manifest.requires_compute;
                    pass.requires_storage_buffers |= manifest.requires_storage_buffers;
                    pass.requires_indirect_draw |= manifest.requires_indirect_draw;
                    pass.requires_hdr |= manifest.requires_hdr;
                }
                plan.add_pass(pass);
            }
            feature_statuses.insert(manifest.name.clone(), FeatureStatus::Active);
            reconcile_features.push(ReconcileFeatureEntry {
                name: manifest.name,
                optional: manifest.optional,
                fallback_description: fallback_desc,
                pass_names,
                missing_req,
            });
        }

        let resolved = match plan.resolve(caps) {
            Ok(r) => r,
            Err(PassValidationError::UnsupportedRequiredPass {
                pass,
                requirement: pass_reason,
                active_tier,
            }) => {
                if let Some(entry) = reconcile_features
                    .iter()
                    .find(|e| !e.optional && e.pass_names.contains(&pass))
                {
                    return Err(FeaturePlanError::UnsupportedRequiredFeature {
                        feature: entry.name.clone(),
                        reason: entry.missing_req.clone().unwrap_or(pass_reason),
                        active_tier,
                    });
                }
                return Err(FeaturePlanError::InvalidPassPlan(
                    PassValidationError::UnsupportedRequiredPass {
                        pass,
                        requirement: pass_reason,
                        active_tier,
                    },
                ));
            }
            Err(e) => return Err(FeaturePlanError::InvalidPassPlan(e)),
        };
        for entry in reconcile_features {
            if entry.pass_names.is_empty() && entry.optional {
                continue;
            }
            let any_active = entry.pass_names.iter().any(|pn| {
                matches!(
                    resolved.statuses.get(pn),
                    Some(
                        crate::pass_plan::ResolvedPassStatus::Active
                            | crate::pass_plan::ResolvedPassStatus::SubstitutedByFallback { .. }
                    )
                )
            });
            if !any_active {
                let first_skip_reason = entry
                    .pass_names
                    .iter()
                    .find_map(|pn| match resolved.statuses.get(pn) {
                        Some(crate::pass_plan::ResolvedPassStatus::SkippedUnsupported {
                            reason,
                        }) => Some(reason.clone()),
                        _ => None,
                    })
                    .or(entry.missing_req);
                if !entry.optional {
                    return Err(FeaturePlanError::UnsupportedRequiredFeature {
                        feature: entry.name,
                        reason: first_skip_reason
                            .unwrap_or_else(|| "required feature has no active passes".to_owned()),
                        active_tier: caps.tier,
                    });
                }
                let reconciled = match first_skip_reason {
                    Some(reason) => FeatureStatus::SkippedUnsupported {
                        reason,
                        fallback_description: entry.fallback_description,
                    },
                    None => FeatureStatus::Disabled,
                };
                feature_statuses.insert(entry.name, reconciled);
            }
        }
        Ok(CompiledFeaturePlan {
            pass_plan: resolved,
            feature_statuses,
        })
    }
}

fn missing_feature_requirement(
    manifest: &FeatureManifest,
    caps: &GpuCapabilities,
) -> Option<String> {
    if !caps.satisfies_tier(manifest.required_tier) {
        return Some(format!("tier >= {:?}", manifest.required_tier));
    }
    if manifest.requires_compute && !caps.has_compute {
        return Some("compute shaders".to_owned());
    }
    if manifest.requires_storage_buffers && !caps.has_storage_buffers {
        return Some("storage buffers".to_owned());
    }
    if manifest.requires_indirect_draw && !caps.has_indirect_draw {
        return Some("indirect draw/dispatch".to_owned());
    }
    if manifest.requires_hdr && !caps.has_hdr_render_targets {
        return Some("renderable filterable Rgba16Float HDR targets".to_owned());
    }
    None
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::capabilities::{BackendKind, DeviceKind, ResourceTableMode};
    use crate::pass_plan::PassKind;
    use crate::types::TextureFormat;

    struct CoreSceneFeature;
    impl RenderFeature for CoreSceneFeature {
        fn manifest(&self) -> FeatureManifest {
            FeatureManifest {
                name: "core_scene".to_owned(),
                version: 1,
                required_tier: GpuTier::Tier0WebGl2Compat,
                optional: false,
                fallback_description: "required core raster path".to_owned(),
                declared_targets: vec![DeclaredTarget {
                    name: "scene_color".to_owned(),
                    format: TextureFormat::Rgba8Unorm,
                    external: false,
                }],
                declared_passes: vec![DeclaredPass {
                    name: "scene_main".to_owned(),
                    kind: PassKind::Render,
                    outputs: vec!["scene_color".to_owned()],
                    ..DeclaredPass::default()
                }],
                ..FeatureManifest::default()
            }
        }
    }

    struct OptionalBloomFeature;
    impl RenderFeature for OptionalBloomFeature {
        fn manifest(&self) -> FeatureManifest {
            FeatureManifest {
                name: "hdr_bloom".to_owned(),
                version: 1,
                required_tier: GpuTier::Tier1WebGpuCore,
                requires_hdr: true,
                optional: true,
                fallback_description: "bloom disabled on SDR/WebGL2 fallback".to_owned(),
                declared_targets: vec![DeclaredTarget {
                    name: "bloom_out".to_owned(),
                    format: TextureFormat::Rgba16Float,
                    external: false,
                }],
                declared_passes: vec![DeclaredPass {
                    name: "bloom_pass".to_owned(),
                    kind: PassKind::Render,
                    required_tier: GpuTier::Tier1WebGpuCore,
                    inputs: vec!["scene_color".to_owned()],
                    outputs: vec!["bloom_out".to_owned()],
                    optional: true,
                    ..DeclaredPass::default()
                }],
                ..FeatureManifest::default()
            }
        }
    }

    struct OptionalOverlayFeature;
    impl RenderFeature for OptionalOverlayFeature {
        fn manifest(&self) -> FeatureManifest {
            FeatureManifest {
                name: "ui_overlay".to_owned(),
                version: 1,
                required_tier: GpuTier::Tier0WebGl2Compat,
                optional: true,
                fallback_description: "overlay omitted when disabled".to_owned(),
                declared_targets: vec![DeclaredTarget {
                    name: "ui_out".to_owned(),
                    format: TextureFormat::Rgba8Unorm,
                    external: false,
                }],
                declared_passes: vec![DeclaredPass {
                    name: "ui_pass".to_owned(),
                    kind: PassKind::Render,
                    inputs: vec!["scene_color".to_owned()],
                    outputs: vec!["ui_out".to_owned()],
                    optional: true,
                    ..DeclaredPass::default()
                }],
                ..FeatureManifest::default()
            }
        }
    }

    fn caps(tier: GpuTier, hdr: bool) -> GpuCapabilities {
        let modern = tier >= GpuTier::Tier1WebGpuCore;
        GpuCapabilities {
            tier,
            backend: if modern {
                BackendKind::BrowserWebGpu
            } else {
                BackendKind::Gl
            },
            device_kind: DeviceKind::IntegratedGpu,
            adapter_name: "test".to_owned(),
            has_compute: modern,
            has_storage_buffers: modern,
            has_indirect_draw: modern,
            has_timestamps: false,
            has_hdr_render_targets: hdr,
            has_texture_binding_arrays: false,
            has_subgroups: false,
            resource_table_mode: if modern {
                ResourceTableMode::WebGpuBounded
            } else {
                ResourceTableMode::CompatBatched
            },
            max_texture_dimension_2d: 8192,
            max_texture_array_layers: 256,
            max_bind_groups: 4,
            max_sampled_textures_per_stage: 16,
            max_storage_buffers_per_stage: if modern { 8 } else { 0 },
            max_binding_array_elements: 0,
            max_uniform_buffer_binding_bytes: 65_536,
            max_storage_buffer_binding_bytes: if modern { 128 * 1024 * 1024 } else { 0 },
            max_buffer_size_bytes: 256 * 1024 * 1024,
            max_compute_workgroups_per_dim: if modern { 65_535 } else { 0 },
            max_compute_invocations_per_workgroup: if modern { 256 } else { 0 },
            max_msaa_samples_rgba8: 4,
            max_msaa_samples_hdr: if hdr { 4 } else { 1 },
            min_uniform_buffer_offset_alignment: 256,
            min_storage_buffer_offset_alignment: 256,
            fallback_reason: None,
        }
    }

    #[test]
    fn delete_or_disable_optional_feature_keeps_core_and_siblings_valid() {
        let mut reg = RenderFeatureRegistry::new();
        reg.register(Box::new(CoreSceneFeature)).unwrap();
        reg.register(Box::new(OptionalBloomFeature)).unwrap();
        reg.register(Box::new(OptionalOverlayFeature)).unwrap();

        // Modern HDR device runs all 3 features.
        let full = reg
            .compile_plan(&caps(GpuTier::Tier1WebGpuCore, true))
            .unwrap();
        assert_eq!(
            full.pass_plan.active_passes,
            vec!["scene_main", "bloom_pass", "ui_pass"]
        );
        assert_eq!(full.feature_statuses["hdr_bloom"], FeatureStatus::Active);

        // Tier0 SDR fallback automatically skips optional HDR bloom cleanly.
        let tier0 = reg
            .compile_plan(&caps(GpuTier::Tier0WebGl2Compat, false))
            .unwrap();
        assert_eq!(tier0.pass_plan.active_passes, vec!["scene_main", "ui_pass"]);
        assert!(matches!(
            tier0.feature_statuses["hdr_bloom"],
            FeatureStatus::SkippedUnsupported { .. }
        ));

        // Disabling bloom leaves core + ui running untouched.
        assert!(reg.set_enabled("hdr_bloom", false));
        let disabled = reg
            .compile_plan(&caps(GpuTier::Tier1WebGpuCore, true))
            .unwrap();
        assert_eq!(
            disabled.pass_plan.active_passes,
            vec!["scene_main", "ui_pass"]
        );
        assert_eq!(
            disabled.feature_statuses["hdr_bloom"],
            FeatureStatus::Disabled
        );

        // Unregistering bloom completely leaves core + ui intact with zero core edits!
        assert!(reg.unregister("hdr_bloom"));
        let removed = reg
            .compile_plan(&caps(GpuTier::Tier1WebGpuCore, true))
            .unwrap();
        assert_eq!(
            removed.pass_plan.active_passes,
            vec!["scene_main", "ui_pass"]
        );
        assert!(!removed.feature_statuses.contains_key("hdr_bloom"));
    }
}
