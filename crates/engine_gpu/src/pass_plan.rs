//! Declared pass list and GPU-free pass validation.
//!
//! Starts lean per the graphics plan (§5.6): a declared ordered list of passes with named
//! inputs/outputs, capability tier requirements, optional fallback pass substitution, and
//! clean disable/removal semantics. Validating a pass plan requires zero GPU hardware and
//! proves the core adaptability invariant: disabling or removing an optional pass leaves
//! the remaining frame plan valid without editing core code.

use std::collections::{BTreeMap, BTreeSet, VecDeque};

use serde::{Deserialize, Serialize};
use thiserror::Error;

use crate::capabilities::{GpuCapabilities, GpuTier};
use crate::types::TextureFormat;

/// Execution kind of a declared pass.
#[non_exhaustive]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum PassKind {
    /// Raster graphics render pass.
    Render,
    /// Compute shader dispatch pass (requires `has_compute`).
    Compute,
    /// Transfer / copy pass.
    Transfer,
}

/// Logical resource declared inside a [`PassPlan`].
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct DeclaredTarget {
    /// Unique target name referenced by pass inputs/outputs.
    pub name: String,
    /// Target texture format.
    pub format: TextureFormat,
    /// Whether this target is externally supplied (e.g. swapchain surface or uploaded asset).
    pub external: bool,
}

/// One declared pass in a frame plan.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct DeclaredPass {
    /// Unique pass identifier (e.g. `"compute_tile_lit"`, `"scene_main"`, `"post_tint"`).
    pub name: String,
    /// Pass execution kind.
    pub kind: PassKind,
    /// Minimum capability tier required to execute this pass.
    pub required_tier: GpuTier,
    /// Whether this pass specifically requires compute shaders (`capabilities.has_compute`).
    pub requires_compute: bool,
    /// Whether this pass specifically requires storage buffers (`capabilities.has_storage_buffers`).
    pub requires_storage_buffers: bool,
    /// Whether this pass specifically requires indirect draw/dispatch (`capabilities.has_indirect_draw`).
    #[serde(default)]
    pub requires_indirect_draw: bool,
    /// Whether this pass specifically requires float16 HDR render targets (`capabilities.has_hdr_render_targets`),
    /// as opposed to logical HDR targets that transparently fall back to scaled SDR on Tier0.
    #[serde(default)]
    pub requires_hdr: bool,
    /// Logical target names read by this pass.
    pub inputs: Vec<String>,
    /// Logical target names written by this pass.
    pub outputs: Vec<String>,
    /// Whether this pass is currently enabled (disabled passes are cleanly culled).
    pub enabled: bool,
    /// Whether disabling or skipping this pass on lower tiers is permitted without failing the frame.
    pub optional: bool,
    /// Optional fallback pass name that replaces this pass when the active device lacks its capability.
    pub fallback_pass: Option<String>,
}

impl Default for DeclaredPass {
    fn default() -> Self {
        Self {
            name: String::new(),
            kind: PassKind::Render,
            required_tier: GpuTier::Tier0WebGl2Compat,
            requires_compute: false,
            requires_storage_buffers: false,
            requires_indirect_draw: false,
            requires_hdr: false,
            inputs: Vec::new(),
            outputs: Vec::new(),
            enabled: true,
            optional: false,
            fallback_pass: None,
        }
    }
}

/// Why a [`PassPlan`] failed validation against active [`GpuCapabilities`].
#[non_exhaustive]
#[derive(Debug, Clone, PartialEq, Eq, Error)]
pub enum PassValidationError {
    /// Empty or whitespace-only target or pass declaration name.
    #[error("declared {kind} name must not be empty or whitespace")]
    EmptyName {
        /// Either `"target"` or `"pass"`.
        kind: &'static str,
    },
    /// Duplicate target declaration name.
    #[error("duplicate declared target `{name}`")]
    DuplicateTarget {
        /// Conflicting target name.
        name: String,
    },
    /// Duplicate pass declaration name.
    #[error("duplicate declared pass `{name}`")]
    DuplicatePass {
        /// Conflicting pass name.
        name: String,
    },
    /// A pass references an undeclared resource target.
    #[error("pass `{pass}` references undeclared target `{target}`")]
    UnknownTarget {
        /// Offending pass name.
        pass: String,
        /// Missing target name.
        target: String,
    },
    /// A pass reads a non-external target before any active pass has written it.
    #[error("pass `{pass}` reads target `{target}` before any active pass writes it")]
    UninitializedRead {
        /// Reader pass name.
        pass: String,
        /// Target read before being produced.
        target: String,
    },
    /// A pass reads and writes the same target simultaneously (hazard).
    #[error("pass `{pass}` both reads and writes target `{target}` in the same pass")]
    ReadWriteHazard {
        /// Offending pass name.
        pass: String,
        /// Conflicting target name.
        target: String,
    },
    /// A required pass needs a capability/tier unavailable on the active device and has no fallback.
    #[error(
        "required pass `{pass}` needs {requirement} (active tier={active_tier:?}) and declares no fallback"
    )]
    UnsupportedRequiredPass {
        /// Offending pass name.
        pass: String,
        /// Description of the missing capability or tier.
        requirement: String,
        /// Active device tier.
        active_tier: GpuTier,
    },
    /// A pass names a fallback pass that does not exist in the plan.
    #[error("pass `{pass}` names missing fallback pass `{fallback}`")]
    MissingFallbackPass {
        /// Pass naming the fallback.
        pass: String,
        /// Missing fallback pass name.
        fallback: String,
    },
    /// One or more passes form a cycle in their `fallback_pass` chain (e.g. `A -> A` or `A -> B -> A`).
    #[error("pass `{pass}` participates in a cyclic fallback_pass chain")]
    CyclicFallbackPass {
        /// First offending pass name in declaration order.
        pass: String,
    },
}

/// Action taken for one pass during plan resolution.
#[non_exhaustive]
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub enum ResolvedPassStatus {
    /// Pass will execute on the active device.
    Active,
    /// Pass was explicitly disabled by the caller/feature toggle.
    Disabled,
    /// Optional pass was skipped because the active device lacks its required capability.
    SkippedUnsupported {
        /// Reason the pass was skipped.
        reason: String,
    },
    /// Pass was substituted by its declared fallback pass on this device.
    SubstitutedByFallback {
        /// Name of the fallback pass selected instead.
        fallback: String,
        /// Reason the modern pass could not run.
        reason: String,
    },
}

/// Validated, deterministic execution order for a frame on a specific [`GpuCapabilities`].
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ResolvedPassPlan {
    /// Active pass names in exact execution order.
    pub active_passes: Vec<String>,
    /// Per-pass resolution status in deterministic name order.
    pub statuses: BTreeMap<String, ResolvedPassStatus>,
}

/// Ordered declaration of targets and passes for a renderer or scene.
#[derive(Debug, Default, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct PassPlan {
    /// Declared logical targets.
    pub targets: Vec<DeclaredTarget>,
    /// Declared passes in execution order.
    pub passes: Vec<DeclaredPass>,
}

impl PassPlan {
    /// Creates an empty pass plan.
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// Declares a logical target.
    pub fn add_target(&mut self, target: DeclaredTarget) -> &mut Self {
        self.targets.push(target);
        self
    }

    /// Appends a declared pass.
    pub fn add_pass(&mut self, pass: DeclaredPass) -> &mut Self {
        self.passes.push(pass);
        self
    }

    /// Enables or disables a pass by name. Returns `true` if the pass existed.
    pub fn set_enabled(&mut self, name: &str, enabled: bool) -> bool {
        if let Some(pass) = self.passes.iter_mut().find(|p| p.name == name) {
            pass.enabled = enabled;
            true
        } else {
            false
        }
    }

    /// Removes a pass by name (e.g. feature-removal test). Returns `true` if removed.
    pub fn remove_pass(&mut self, name: &str) -> bool {
        let before = self.passes.len();
        self.passes.retain(|p| p.name != name);
        self.passes.len() != before
    }

    /// Validates targets, capabilities, fallback substitutions, and read-after-write ordering
    /// against `caps` without touching any GPU object.
    pub fn resolve(&self, caps: &GpuCapabilities) -> Result<ResolvedPassPlan, PassValidationError> {
        let mut target_external: BTreeMap<&str, bool> = BTreeMap::new();
        for target in &self.targets {
            if target.name.trim().is_empty() {
                return Err(PassValidationError::EmptyName { kind: "target" });
            }
            if target_external
                .insert(target.name.as_str(), target.external)
                .is_some()
            {
                return Err(PassValidationError::DuplicateTarget {
                    name: target.name.clone(),
                });
            }
        }

        let mut pass_index: BTreeMap<&str, usize> = BTreeMap::new();
        for (idx, pass) in self.passes.iter().enumerate() {
            if pass.name.trim().is_empty() {
                return Err(PassValidationError::EmptyName { kind: "pass" });
            }
            if pass_index.insert(pass.name.as_str(), idx).is_some() {
                return Err(PassValidationError::DuplicatePass {
                    name: pass.name.clone(),
                });
            }
        }

        // First validate references and build fallback in-degrees for topological chain resolution.
        let mut fallback_targets: BTreeSet<&str> = BTreeSet::new();
        let mut fallback_in_degree = vec![0usize; self.passes.len()];
        for pass in &self.passes {
            for target in pass.inputs.iter().chain(pass.outputs.iter()) {
                if !target_external.contains_key(target.as_str()) {
                    return Err(PassValidationError::UnknownTarget {
                        pass: pass.name.clone(),
                        target: target.clone(),
                    });
                }
            }
            for input in &pass.inputs {
                if pass.outputs.iter().any(|out| out == input) {
                    return Err(PassValidationError::ReadWriteHazard {
                        pass: pass.name.clone(),
                        target: input.clone(),
                    });
                }
            }
            let mut seen_outputs: BTreeSet<&str> = BTreeSet::new();
            for out in &pass.outputs {
                if !seen_outputs.insert(out.as_str()) {
                    return Err(PassValidationError::ReadWriteHazard {
                        pass: pass.name.clone(),
                        target: out.clone(),
                    });
                }
            }
            if let Some(fb) = &pass.fallback_pass {
                let Some(&fb_idx) = pass_index.get(fb.as_str()) else {
                    return Err(PassValidationError::MissingFallbackPass {
                        pass: pass.name.clone(),
                        fallback: fb.clone(),
                    });
                };
                fallback_targets.insert(fb.as_str());
                fallback_in_degree[fb_idx] = fallback_in_degree[fb_idx].saturating_add(1);
            }
        }

        // Detect any cycle in the `fallback_pass` graph BEFORE resolving so a cyclic fallback can
        // never silently drop a required pass.
        {
            let mut rem_in_deg = fallback_in_degree.clone();
            let mut q: VecDeque<usize> = rem_in_deg
                .iter()
                .enumerate()
                .filter_map(|(i, &deg)| (deg == 0).then_some(i))
                .collect();
            let mut visited = 0usize;
            while let Some(idx) = q.pop_front() {
                visited += 1;
                if let Some(fb) = &self.passes[idx].fallback_pass {
                    let fb_idx = pass_index[fb.as_str()];
                    rem_in_deg[fb_idx] -= 1;
                    if rem_in_deg[fb_idx] == 0 {
                        q.push_back(fb_idx);
                    }
                }
            }
            if visited < self.passes.len() {
                let cycle_idx = rem_in_deg.iter().position(|&deg| deg > 0).unwrap_or(0);
                return Err(PassValidationError::CyclicFallbackPass {
                    pass: self.passes[cycle_idx].name.clone(),
                });
            }
        }

        // Resolve primary passes and arbitrary-depth multi-hop fallback chains in topological order.
        let mut statuses = BTreeMap::new();
        let mut will_run = vec![false; self.passes.len()];
        let mut requested: Vec<bool> = self
            .passes
            .iter()
            .map(|p| !fallback_targets.contains(p.name.as_str()))
            .collect();
        let mut must_run: Vec<bool> = self
            .passes
            .iter()
            .map(|p| !fallback_targets.contains(p.name.as_str()) && !p.optional)
            .collect();
        let mut queue: VecDeque<usize> = fallback_in_degree
            .iter()
            .enumerate()
            .filter_map(|(i, &deg)| (deg == 0).then_some(i))
            .collect();

        while let Some(idx) = queue.pop_front() {
            let pass = &self.passes[idx];
            if !requested[idx] {
                statuses.insert(pass.name.clone(), ResolvedPassStatus::Disabled);
            } else if !pass.enabled {
                if must_run[idx] {
                    let requirement = if fallback_targets.contains(pass.name.as_str()) {
                        "fallback pass is disabled".to_owned()
                    } else {
                        "required pass is disabled".to_owned()
                    };
                    return Err(PassValidationError::UnsupportedRequiredPass {
                        pass: pass.name.clone(),
                        requirement,
                        active_tier: caps.tier,
                    });
                }
                statuses.insert(pass.name.clone(), ResolvedPassStatus::Disabled);
            } else if let Some(reason) = missing_requirement(pass, caps) {
                if let Some(fb_name) = &pass.fallback_pass {
                    let fb_idx = pass_index[fb_name.as_str()];
                    requested[fb_idx] = true;
                    must_run[fb_idx] |= must_run[idx];
                    statuses.insert(
                        pass.name.clone(),
                        ResolvedPassStatus::SubstitutedByFallback {
                            fallback: fb_name.clone(),
                            reason,
                        },
                    );
                } else if !must_run[idx] {
                    statuses.insert(
                        pass.name.clone(),
                        ResolvedPassStatus::SkippedUnsupported { reason },
                    );
                } else {
                    return Err(PassValidationError::UnsupportedRequiredPass {
                        pass: pass.name.clone(),
                        requirement: reason,
                        active_tier: caps.tier,
                    });
                }
            } else {
                will_run[idx] = true;
                statuses.insert(pass.name.clone(), ResolvedPassStatus::Active);
            }

            if let Some(fb_name) = &pass.fallback_pass {
                let fb_idx = pass_index[fb_name.as_str()];
                fallback_in_degree[fb_idx] -= 1;
                if fallback_in_degree[fb_idx] == 0 {
                    queue.push_back(fb_idx);
                }
            }
        }

        // Reconcile `SubstitutedByFallback`: if a pass's terminal fallback did not execute
        // (e.g. an optional fallback chain skipped on a lower tier), report `SkippedUnsupported`
        // rather than claiming substitution by a pass that never ran; if a multi-hop chain did
        // resolve to an executing terminal fallback, point `fallback` directly at that active pass.
        let mut stale_substitutions = Vec::new();
        let mut transitive_substitutions = Vec::new();
        for (idx, pass) in self.passes.iter().enumerate() {
            if let Some(ResolvedPassStatus::SubstitutedByFallback { reason, .. }) =
                statuses.get(pass.name.as_str())
            {
                let mut cur_idx = idx;
                while let Some(fb_name) = &self.passes[cur_idx].fallback_pass {
                    let next_idx = pass_index[fb_name.as_str()];
                    if matches!(
                        statuses.get(self.passes[cur_idx].name.as_str()),
                        Some(ResolvedPassStatus::SubstitutedByFallback { .. })
                    ) {
                        cur_idx = next_idx;
                    } else {
                        break;
                    }
                }
                if !will_run[cur_idx] {
                    stale_substitutions.push((pass.name.clone(), reason.clone()));
                } else if cur_idx != idx {
                    transitive_substitutions.push((
                        pass.name.clone(),
                        self.passes[cur_idx].name.clone(),
                        reason.clone(),
                    ));
                }
            }
        }
        for (name, reason) in stale_substitutions {
            statuses.insert(name, ResolvedPassStatus::SkippedUnsupported { reason });
        }
        for (name, terminal_fb, reason) in transitive_substitutions {
            statuses.insert(
                name,
                ResolvedPassStatus::SubstitutedByFallback {
                    fallback: terminal_fb,
                    reason,
                },
            );
        }

        // Verify deterministic read-after-write ordering across active passes, substituting any
        // activated fallback pass into the execution slot of the primary pass that triggered it,
        // and cascade-skipping optional downstream passes whose upstream optional producer was
        // disabled or skipped on this capability tier.
        let mut produced: BTreeSet<&str> = target_external
            .iter()
            .filter_map(|(&name, &external)| external.then_some(name))
            .collect();
        let mut inactive_outputs: BTreeMap<&str, ResolvedPassStatus> = BTreeMap::new();
        let mut emitted: BTreeSet<usize> = BTreeSet::new();
        let mut active_passes = Vec::new();
        let mut chain_indices = Vec::new();
        for (root_idx, root_pass) in self.passes.iter().enumerate() {
            if fallback_targets.contains(root_pass.name.as_str()) {
                continue;
            }
            chain_indices.clear();
            chain_indices.push(root_idx);
            let mut cur_idx = root_idx;
            while let Some(ResolvedPassStatus::SubstitutedByFallback { fallback, .. }) =
                statuses.get(&self.passes[cur_idx].name)
            {
                cur_idx = pass_index[fallback.as_str()];
                chain_indices.push(cur_idx);
            }
            if !will_run[cur_idx] {
                if let Some(st) = statuses.get(self.passes[cur_idx].name.as_str()).cloned() {
                    for &hop_idx in &chain_indices {
                        if hop_idx != cur_idx {
                            statuses.insert(self.passes[hop_idx].name.clone(), st.clone());
                        }
                        for output in &self.passes[hop_idx].outputs {
                            inactive_outputs
                                .entry(output.as_str())
                                .or_insert_with(|| st.clone());
                        }
                    }
                    let mut unused_fb = self.passes[cur_idx].fallback_pass.as_deref();
                    while let Some(fb_name) = unused_fb {
                        let fb_idx = pass_index[fb_name];
                        if !will_run[fb_idx] {
                            for output in &self.passes[fb_idx].outputs {
                                inactive_outputs
                                    .entry(output.as_str())
                                    .or_insert_with(|| st.clone());
                            }
                        }
                        unused_fb = self.passes[fb_idx].fallback_pass.as_deref();
                    }
                }
                continue;
            }
            if !emitted.insert(cur_idx) {
                continue;
            }
            let pass = &self.passes[cur_idx];
            let mut cascaded_skip: Option<ResolvedPassStatus> = None;
            for input in &pass.inputs {
                if !produced.contains(input.as_str()) {
                    if !must_run[cur_idx]
                        && let Some(up_st) = inactive_outputs.get(input.as_str())
                    {
                        let st = match up_st {
                            ResolvedPassStatus::Disabled => ResolvedPassStatus::Disabled,
                            ResolvedPassStatus::SkippedUnsupported { reason } => {
                                ResolvedPassStatus::SkippedUnsupported {
                                    reason: format!(
                                        "upstream producer of `{input}` skipped ({reason})"
                                    ),
                                }
                            }
                            _ => ResolvedPassStatus::SkippedUnsupported {
                                reason: format!("upstream producer of `{input}` inactive"),
                            },
                        };
                        cascaded_skip = Some(st);
                        break;
                    }
                    return Err(PassValidationError::UninitializedRead {
                        pass: pass.name.clone(),
                        target: input.clone(),
                    });
                }
            }
            if let Some(cascade_st) = cascaded_skip {
                will_run[cur_idx] = false;
                for &hop_idx in &chain_indices {
                    statuses.insert(self.passes[hop_idx].name.clone(), cascade_st.clone());
                    for output in &self.passes[hop_idx].outputs {
                        inactive_outputs
                            .entry(output.as_str())
                            .or_insert_with(|| cascade_st.clone());
                    }
                }
                continue;
            }
            for output in &pass.outputs {
                produced.insert(output.as_str());
            }
            for &hop_idx in &chain_indices {
                if hop_idx == cur_idx {
                    continue;
                }
                let hop_reason = match statuses.get(self.passes[hop_idx].name.as_str()) {
                    Some(ResolvedPassStatus::SubstitutedByFallback { reason, .. })
                    | Some(ResolvedPassStatus::SkippedUnsupported { reason }) => reason.clone(),
                    _ => format!(
                        "`{}` substituted by `{}`",
                        self.passes[hop_idx].name, pass.name
                    ),
                };
                for output in &self.passes[hop_idx].outputs {
                    if !produced.contains(output.as_str()) {
                        inactive_outputs.entry(output.as_str()).or_insert_with(|| {
                            ResolvedPassStatus::SkippedUnsupported {
                                reason: hop_reason.clone(),
                            }
                        });
                    }
                }
            }
            let mut unused_fb = pass.fallback_pass.as_deref();
            while let Some(fb_name) = unused_fb {
                let fb_idx = pass_index[fb_name];
                if !will_run[fb_idx] {
                    for output in &self.passes[fb_idx].outputs {
                        if !produced.contains(output.as_str()) {
                            inactive_outputs.entry(output.as_str()).or_insert_with(|| {
                                ResolvedPassStatus::SkippedUnsupported {
                                    reason: format!(
                                        "fallback pass `{fb_name}` not activated because primary pass `{}` ran",
                                        pass.name
                                    ),
                                }
                            });
                        }
                    }
                }
                unused_fb = self.passes[fb_idx].fallback_pass.as_deref();
            }
            active_passes.push(pass.name.clone());
        }

        // Second sweep over any late/shared fallback links (e.g. when `sib_a -> hop_c` was visited
        // before or after `hop_c` cascade-skipped, or intermediate hops point to a skipped pass) so
        // no pass ever retains `SubstitutedByFallback` pointing at an inactive pass.
        let active_set: BTreeSet<&str> = active_passes.iter().map(String::as_str).collect();
        for idx in 0..self.passes.len() {
            let Some(ResolvedPassStatus::SubstitutedByFallback { fallback, .. }) =
                statuses.get(self.passes[idx].name.as_str()).cloned()
            else {
                continue;
            };
            let mut terminal_idx = pass_index[fallback.as_str()];
            while let Some(ResolvedPassStatus::SubstitutedByFallback {
                fallback: next_fb, ..
            }) = statuses.get(self.passes[terminal_idx].name.as_str())
            {
                terminal_idx = pass_index[next_fb.as_str()];
            }
            let terminal_name = self.passes[terminal_idx].name.as_str();
            if !active_set.contains(terminal_name)
                && let Some(term_st) = statuses.get(terminal_name).cloned()
            {
                statuses.insert(self.passes[idx].name.clone(), term_st);
            }
        }

        Ok(ResolvedPassPlan {
            active_passes,
            statuses,
        })
    }
}

fn missing_requirement(pass: &DeclaredPass, caps: &GpuCapabilities) -> Option<String> {
    if !caps.satisfies_tier(pass.required_tier) {
        return Some(format!("tier >= {:?}", pass.required_tier));
    }
    if (pass.kind == PassKind::Compute || pass.requires_compute) && !caps.has_compute {
        return Some("compute shaders".to_owned());
    }
    if pass.requires_storage_buffers && !caps.has_storage_buffers {
        return Some("storage buffers".to_owned());
    }
    if pass.requires_indirect_draw && !caps.has_indirect_draw {
        return Some("indirect draw".to_owned());
    }
    if pass.requires_hdr && !caps.has_hdr_render_targets {
        return Some("hdr_render_targets".to_owned());
    }
    None
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::capabilities::{BackendKind, DeviceKind, ResourceTableMode};

    fn caps_for_tier(tier: GpuTier) -> GpuCapabilities {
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
            has_timestamps: tier >= GpuTier::Tier2WebGpuEnhanced,
            has_hdr_render_targets: modern,
            has_texture_binding_arrays: tier == GpuTier::Tier3NativeModern,
            has_subgroups: false,
            resource_table_mode: if tier == GpuTier::Tier3NativeModern {
                ResourceTableMode::NativeBindingArray
            } else if modern {
                ResourceTableMode::WebGpuBounded
            } else {
                ResourceTableMode::CompatBatched
            },
            max_texture_dimension_2d: if modern { 8192 } else { 2048 },
            max_texture_array_layers: 256,
            max_bind_groups: 4,
            max_sampled_textures_per_stage: 16,
            max_storage_buffers_per_stage: if modern { 8 } else { 0 },
            max_binding_array_elements: if tier == GpuTier::Tier3NativeModern {
                256
            } else {
                0
            },
            max_uniform_buffer_binding_bytes: if modern { 65_536 } else { 16_384 },
            max_storage_buffer_binding_bytes: if modern { 128 * 1024 * 1024 } else { 0 },
            max_buffer_size_bytes: 256 * 1024 * 1024,
            max_compute_workgroups_per_dim: if modern { 65_535 } else { 0 },
            max_compute_invocations_per_workgroup: if modern { 256 } else { 0 },
            max_msaa_samples_rgba8: 4,
            max_msaa_samples_hdr: if modern { 4 } else { 1 },
            min_uniform_buffer_offset_alignment: 256,
            min_storage_buffer_offset_alignment: 256,
            fallback_reason: None,
        }
    }

    fn sample_dual_tier_plan() -> PassPlan {
        let mut plan = PassPlan::new();
        plan.add_target(DeclaredTarget {
            name: "scene_color".to_owned(),
            format: TextureFormat::Rgba8Unorm,
            external: false,
        })
        .add_target(DeclaredTarget {
            name: "scene_depth".to_owned(),
            format: TextureFormat::Depth24Plus,
            external: false,
        })
        .add_target(DeclaredTarget {
            name: "post_color".to_owned(),
            format: TextureFormat::Rgba8Unorm,
            external: false,
        })
        .add_pass(DeclaredPass {
            name: "compute_scene_data".to_owned(),
            kind: PassKind::Compute,
            required_tier: GpuTier::Tier1WebGpuCore,
            requires_compute: true,
            requires_storage_buffers: true,
            fallback_pass: Some("cpu_scene_data_fallback".to_owned()),
            ..DeclaredPass::default()
        })
        .add_pass(DeclaredPass {
            name: "cpu_scene_data_fallback".to_owned(),
            kind: PassKind::Transfer,
            required_tier: GpuTier::Tier0WebGl2Compat,
            ..DeclaredPass::default()
        })
        .add_pass(DeclaredPass {
            name: "scene_raster".to_owned(),
            kind: PassKind::Render,
            required_tier: GpuTier::Tier0WebGl2Compat,
            outputs: vec!["scene_color".to_owned(), "scene_depth".to_owned()],
            ..DeclaredPass::default()
        })
        .add_pass(DeclaredPass {
            name: "post_tint".to_owned(),
            kind: PassKind::Render,
            required_tier: GpuTier::Tier0WebGl2Compat,
            inputs: vec!["scene_color".to_owned()],
            outputs: vec!["post_color".to_owned()],
            optional: true,
            ..DeclaredPass::default()
        });
        plan
    }

    #[test]
    fn resolves_modern_compute_on_tier1_and_fallback_on_tier0() {
        let plan = sample_dual_tier_plan();

        let webgpu = plan
            .resolve(&caps_for_tier(GpuTier::Tier1WebGpuCore))
            .unwrap();
        assert_eq!(
            webgpu.active_passes,
            vec!["compute_scene_data", "scene_raster", "post_tint"]
        );

        let webgl2 = plan
            .resolve(&caps_for_tier(GpuTier::Tier0WebGl2Compat))
            .unwrap();
        assert_eq!(
            webgl2.active_passes,
            vec!["cpu_scene_data_fallback", "scene_raster", "post_tint"]
        );
        assert!(matches!(
            webgl2.statuses.get("compute_scene_data"),
            Some(ResolvedPassStatus::SubstitutedByFallback { fallback, .. }) if fallback == "cpu_scene_data_fallback"
        ));
    }

    #[test]
    fn disabling_or_removing_optional_pass_keeps_plan_valid() {
        let mut plan = sample_dual_tier_plan();
        assert!(plan.set_enabled("post_tint", false));
        let disabled = plan
            .resolve(&caps_for_tier(GpuTier::Tier1WebGpuCore))
            .unwrap();
        assert_eq!(
            disabled.active_passes,
            vec!["compute_scene_data", "scene_raster"]
        );

        assert!(plan.remove_pass("post_tint"));
        let removed = plan
            .resolve(&caps_for_tier(GpuTier::Tier0WebGl2Compat))
            .unwrap();
        assert_eq!(
            removed.active_passes,
            vec!["cpu_scene_data_fallback", "scene_raster"]
        );
    }

    #[test]
    fn detects_read_before_write_and_read_write_hazards() {
        let mut plan = PassPlan::new();
        plan.add_target(DeclaredTarget {
            name: "a".to_owned(),
            format: TextureFormat::Rgba8Unorm,
            external: false,
        })
        .add_pass(DeclaredPass {
            name: "bad_reader".to_owned(),
            inputs: vec!["a".to_owned()],
            ..DeclaredPass::default()
        });
        assert_eq!(
            plan.resolve(&caps_for_tier(GpuTier::Tier1WebGpuCore)),
            Err(PassValidationError::UninitializedRead {
                pass: "bad_reader".to_owned(),
                target: "a".to_owned(),
            })
        );

        let mut hazard = PassPlan::new();
        hazard
            .add_target(DeclaredTarget {
                name: "x".to_owned(),
                format: TextureFormat::Rgba8Unorm,
                external: true,
            })
            .add_pass(DeclaredPass {
                name: "rw".to_owned(),
                inputs: vec!["x".to_owned()],
                outputs: vec!["x".to_owned()],
                ..DeclaredPass::default()
            });
        assert_eq!(
            hazard.resolve(&caps_for_tier(GpuTier::Tier1WebGpuCore)),
            Err(PassValidationError::ReadWriteHazard {
                pass: "rw".to_owned(),
                target: "x".to_owned(),
            })
        );
    }

    #[test]
    fn required_compute_pass_without_fallback_fails_on_tier0() {
        let mut plan = PassPlan::new();
        plan.add_pass(DeclaredPass {
            name: "compute_only".to_owned(),
            kind: PassKind::Compute,
            required_tier: GpuTier::Tier1WebGpuCore,
            requires_compute: true,
            optional: false,
            fallback_pass: None,
            ..DeclaredPass::default()
        });
        assert!(matches!(
            plan.resolve(&caps_for_tier(GpuTier::Tier0WebGl2Compat)),
            Err(PassValidationError::UnsupportedRequiredPass { .. })
        ));
    }
}
