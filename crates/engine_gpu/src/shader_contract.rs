//! Tier-tagged WGSL shader contract validation, WebGL2 GLSL ES 3.00 checks,
//! deterministic content hashing, and CPU/WGSL struct layout verification.
//!
//! Enabled via the opt-in `naga-validate` Cargo feature using `wgpu::naga` (zero extra
//! third-party dependencies). Runs cleanly without a GPU in `cargo test`.

use std::collections::BTreeMap;

use serde::{Deserialize, Serialize};
use wgpu::naga;

use crate::error::GpuError;

/// Shader compatibility tier declared by a [`ShaderContract`].
#[non_exhaustive]
#[derive(
    Debug, Default, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize,
)]
pub enum ShaderTier {
    /// Must validate with core WGSL, use zero compute/storage, and translate cleanly to
    /// WebGL2 GLSL ES 3.00 (no integer vector `mix()`, no GLSL 330+ bitfield builtins).
    #[default]
    WebGl2Compat = 0,
    /// Standard WebGPU core WGSL (compute shaders & storage buffers permitted).
    /// Shaders using compute or storage buffers must name their `fallback_shader`.
    WebGpuCore = 1,
    /// Native modern WGSL (permits texture/sampler binding arrays & non-uniform indexing).
    /// Must also name its `fallback_shader`.
    NativeModern = 2,
}

impl ShaderTier {
    /// Stable tag used in diagnostics and cache keys.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::WebGl2Compat => "WebGl2Compat",
            Self::WebGpuCore => "WebGpuCore",
            Self::NativeModern => "NativeModern",
        }
    }
}

/// Logical shader stage for contract entry-point declarations.
#[non_exhaustive]
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
pub enum ShaderStage {
    /// Vertex shader entry point (`@vertex`).
    Vertex,
    /// Fragment shader entry point (`@fragment`).
    Fragment,
    /// Compute shader entry point (`@compute`).
    Compute,
}

impl ShaderStage {
    fn to_naga(self) -> naga::ShaderStage {
        match self {
            Self::Vertex => naga::ShaderStage::Vertex,
            Self::Fragment => naga::ShaderStage::Fragment,
            Self::Compute => naga::ShaderStage::Compute,
        }
    }

    fn from_naga(stage: naga::ShaderStage) -> Option<Self> {
        match stage {
            naga::ShaderStage::Vertex => Some(Self::Vertex),
            naga::ShaderStage::Fragment => Some(Self::Fragment),
            naga::ShaderStage::Compute => Some(Self::Compute),
            _ => None,
        }
    }
}

/// Expected entry point declared by a [`ShaderContract`].
#[derive(Debug, Clone, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct EntryPointSpec {
    /// Expected shader stage.
    pub stage: ShaderStage,
    /// Exact WGSL function name.
    pub name: String,
}

impl EntryPointSpec {
    /// Creates an entry-point declaration.
    #[must_use]
    pub fn new(stage: ShaderStage, name: impl Into<String>) -> Self {
        Self {
            stage,
            name: name.into(),
        }
    }
}

/// Versioned, tier-tagged WGSL shader contract.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ShaderContract {
    /// Logical shader name used in diagnostics and cache keys.
    pub name: String,
    /// Patina shader interface contract version (default `1`).
    pub contract_version: u32,
    /// Target tier enforced during validation.
    pub tier: ShaderTier,
    /// Canonical WGSL source text.
    pub wgsl: String,
    /// Required entry points verified against the parsed WGSL module.
    pub entry_points: Vec<EntryPointSpec>,
    /// Paired fallback shader/path name. Mandatory whenever a `WebGpuCore` or `NativeModern`
    /// shader uses compute stages, storage buffers, or binding arrays.
    pub fallback_shader: Option<String>,
}

impl Default for ShaderContract {
    fn default() -> Self {
        Self {
            name: "unnamed_shader".to_owned(),
            contract_version: 1,
            tier: ShaderTier::WebGl2Compat,
            wgsl: String::new(),
            entry_points: Vec::new(),
            fallback_shader: None,
        }
    }
}

/// Byte layout of one WGSL struct member extracted by `naga::proc::Layouter`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct StructFieldLayout {
    /// Member name in WGSL.
    pub name: String,
    /// Byte offset from start of struct.
    pub offset_bytes: u32,
    /// Member byte size.
    pub size_bytes: u32,
}

/// Byte layout of a WGSL `struct` extracted by `naga::proc::Layouter`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct StructLayout {
    /// Total struct size in bytes (`span`).
    pub size_bytes: u32,
    /// Required struct alignment in bytes.
    pub align_bytes: u32,
    /// Members in declaration order.
    pub fields: Vec<StructFieldLayout>,
}

/// Validation result and reflection metadata produced by [`validate_contract`].
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ValidatedShader {
    /// Shader contract name.
    pub name: String,
    /// Validated tier.
    pub tier: ShaderTier,
    /// Contract version.
    pub contract_version: u32,
    /// Deterministic SHA-256 hex cache key covering `(contract_version, tier, wgsl)`.
    pub content_hash_hex: String,
    /// Discovered entry points in the WGSL module (`name -> stage`).
    pub entry_points: BTreeMap<String, ShaderStage>,
    /// Translated GLSL ES 3.00 source per entry point (populated for `ShaderTier::WebGl2Compat`).
    pub glsl_es300_sources: BTreeMap<String, String>,
    /// WGSL struct memory layouts keyed by struct name.
    pub structs: BTreeMap<String, StructLayout>,
    /// Whether the module contains any `@compute` entry point.
    pub uses_compute: bool,
    /// Whether the module declares any `var<storage>` global variable.
    pub uses_storage_buffers: bool,
    /// Whether the module declares any `binding_array<...>` resource.
    pub uses_binding_arrays: bool,
}

impl ValidatedShader {
    /// Verifies that a Rust `#[repr(C)]` type `T` matches a WGSL `struct`'s total byte size
    /// and member offsets without needing a GPU.
    ///
    /// Pass `(wgsl_field_name, core::mem::offset_of!(T, field))` pairs for each field to pin.
    pub fn assert_struct_layout<T>(
        &self,
        wgsl_struct_name: &str,
        rust_fields: &[(&str, usize)],
    ) -> Result<(), GpuError> {
        let Some(layout) = self.structs.get(wgsl_struct_name) else {
            return Err(GpuError::ShaderValidation {
                name: self.name.clone(),
                detail: format!("WGSL struct `{wgsl_struct_name}` not found in validated module"),
            });
        };
        let rust_size =
            u32::try_from(std::mem::size_of::<T>()).map_err(|_| GpuError::ArithmeticOverflow {
                context: "assert_struct_layout::rust_size",
            })?;
        if rust_size != layout.size_bytes {
            return Err(GpuError::ShaderValidation {
                name: self.name.clone(),
                detail: format!(
                    "struct `{wgsl_struct_name}` size mismatch: Rust size_of={} bytes, WGSL span={} bytes (align={})",
                    rust_size, layout.size_bytes, layout.align_bytes
                ),
            });
        }
        for &(field_name, rust_offset_usize) in rust_fields {
            let rust_offset =
                u32::try_from(rust_offset_usize).map_err(|_| GpuError::ArithmeticOverflow {
                    context: "assert_struct_layout::rust_offset",
                })?;
            let Some(wgsl_field) = layout.fields.iter().find(|f| f.name == field_name) else {
                return Err(GpuError::ShaderValidation {
                    name: self.name.clone(),
                    detail: format!("struct `{wgsl_struct_name}` has no WGSL field `{field_name}`"),
                });
            };
            if rust_offset != wgsl_field.offset_bytes {
                return Err(GpuError::ShaderValidation {
                    name: self.name.clone(),
                    detail: format!(
                        "struct `{wgsl_struct_name}.{field_name}` offset mismatch: Rust offset={rust_offset} bytes, WGSL offset={} bytes",
                        wgsl_field.offset_bytes
                    ),
                });
            }
        }
        Ok(())
    }
}

/// Validates a [`ShaderContract`] with `wgpu::naga`, enforcing tier capabilities, fallback
/// declarations, GLSL ES 3.00 compatibility (for `WebGl2Compat`), and struct layout extraction.
pub fn validate_contract(contract: &ShaderContract) -> Result<ValidatedShader, GpuError> {
    if contract.wgsl.trim().is_empty() {
        return Err(GpuError::ShaderValidation {
            name: contract.name.clone(),
            detail: "WGSL source is empty".to_owned(),
        });
    }

    let module =
        naga::front::wgsl::parse_str(&contract.wgsl).map_err(|e| GpuError::ShaderValidation {
            name: contract.name.clone(),
            detail: format!("WGSL parse error:\n{}", e.emit_to_string(&contract.wgsl)),
        })?;

    let capabilities =
        match contract.tier {
            ShaderTier::WebGl2Compat | ShaderTier::WebGpuCore => naga::valid::Capabilities::empty(),
            ShaderTier::NativeModern => naga::valid::Capabilities::TEXTURE_AND_SAMPLER_BINDING_ARRAY
                | naga::valid::Capabilities::TEXTURE_AND_SAMPLER_BINDING_ARRAY_NON_UNIFORM_INDEXING
                | naga::valid::Capabilities::STORAGE_TEXTURE_BINDING_ARRAY
                | naga::valid::Capabilities::STORAGE_TEXTURE_BINDING_ARRAY_NON_UNIFORM_INDEXING,
        };

    let info = naga::valid::Validator::new(naga::valid::ValidationFlags::all(), capabilities)
        .validate(&module)
        .map_err(|e| GpuError::ShaderValidation {
            name: contract.name.clone(),
            detail: format!("naga validation error: {e}"),
        })?;

    let mut discovered_entries = BTreeMap::new();
    let mut uses_compute = false;
    for ep in &module.entry_points {
        if let Some(stage) = ShaderStage::from_naga(ep.stage) {
            if stage == ShaderStage::Compute {
                uses_compute = true;
            }
            discovered_entries.insert(ep.name.clone(), stage);
        }
    }
    if discovered_entries.is_empty() {
        return Err(GpuError::ShaderValidation {
            name: contract.name.clone(),
            detail: "WGSL module defines zero @vertex/@fragment/@compute entry points".to_owned(),
        });
    }

    let mut uses_storage_buffers = false;
    let mut uses_binding_arrays = false;
    let mut uses_storage_textures = false;
    let mut uses_multisampled_textures = false;
    let mut uses_sample_builtins = false;
    let is_sample_builtin = |binding: Option<&naga::Binding>| -> bool {
        matches!(
            binding,
            Some(naga::Binding::BuiltIn(
                naga::BuiltIn::SampleIndex | naga::BuiltIn::SampleMask
            ))
        )
    };
    for (_, ty) in module.types.iter() {
        if let naga::TypeInner::Struct { members, .. } = &ty.inner
            && members
                .iter()
                .any(|m| is_sample_builtin(m.binding.as_ref()))
        {
            uses_sample_builtins = true;
        }
    }
    for (_, func) in module.functions.iter() {
        if func
            .arguments
            .iter()
            .any(|a| is_sample_builtin(a.binding.as_ref()))
            || func
                .result
                .as_ref()
                .is_some_and(|r| is_sample_builtin(r.binding.as_ref()))
        {
            uses_sample_builtins = true;
        }
    }
    for ep in &module.entry_points {
        if ep
            .function
            .arguments
            .iter()
            .any(|a| is_sample_builtin(a.binding.as_ref()))
            || ep
                .function
                .result
                .as_ref()
                .is_some_and(|r| is_sample_builtin(r.binding.as_ref()))
        {
            uses_sample_builtins = true;
        }
    }
    for (_, gv) in module.global_variables.iter() {
        if matches!(gv.space, naga::AddressSpace::Storage { .. }) {
            uses_storage_buffers = true;
        }
        match module.types[gv.ty].inner {
            naga::TypeInner::BindingArray { .. } => {
                uses_binding_arrays = true;
            }
            naga::TypeInner::Image {
                class: naga::ImageClass::Storage { .. },
                ..
            } => {
                uses_storage_textures = true;
            }
            naga::TypeInner::Image {
                class:
                    naga::ImageClass::Sampled { multi: true, .. }
                    | naga::ImageClass::Depth { multi: true },
                ..
            } => {
                uses_multisampled_textures = true;
            }
            _ => {}
        }
    }

    // Enforce tier capability rules.
    match contract.tier {
        ShaderTier::WebGl2Compat => {
            if uses_compute {
                return Err(GpuError::ShaderValidation {
                    name: contract.name.clone(),
                    detail: "ShaderTier::WebGl2Compat forbids @compute entry points; tag as WebGpuCore and declare fallback_shader".to_owned(),
                });
            }
            if uses_storage_buffers {
                return Err(GpuError::ShaderValidation {
                    name: contract.name.clone(),
                    detail: "ShaderTier::WebGl2Compat forbids var<storage> buffers; use uniforms/textures or tag as WebGpuCore with fallback_shader".to_owned(),
                });
            }
            if uses_binding_arrays {
                return Err(GpuError::ShaderValidation {
                    name: contract.name.clone(),
                    detail: "ShaderTier::WebGl2Compat forbids binding_array resources".to_owned(),
                });
            }
            if uses_storage_textures {
                return Err(GpuError::ShaderValidation {
                    name: contract.name.clone(),
                    detail: "ShaderTier::WebGl2Compat forbids storage textures; use render attachments/sampled textures or tag as WebGpuCore with fallback_shader".to_owned(),
                });
            }
            if uses_multisampled_textures {
                return Err(GpuError::ShaderValidation {
                    name: contract.name.clone(),
                    detail: "ShaderTier::WebGl2Compat forbids multisampled textures (`sampler2DMS` requires GLSL ES 3.10+)".to_owned(),
                });
            }
            check_webgl2_naga_ir(&contract.name, &module, &info)?;
        }
        ShaderTier::WebGpuCore | ShaderTier::NativeModern => {
            let has_fallback = contract
                .fallback_shader
                .as_deref()
                .is_some_and(|s| !s.trim().is_empty());
            let mut needs_fallback = uses_compute
                || uses_storage_buffers
                || uses_binding_arrays
                || uses_storage_textures
                || uses_multisampled_textures
                || uses_sample_builtins;
            let mut webgl2_incompat_reason: Option<String> = None;
            if !needs_fallback && !has_fallback {
                if let Err(err) = check_webgl2_naga_ir(&contract.name, &module, &info) {
                    needs_fallback = true;
                    webgl2_incompat_reason = Some(err.to_string());
                } else {
                    let glsl_options = naga::back::glsl::Options {
                        version: naga::back::glsl::Version::Embedded {
                            version: 300,
                            is_webgl: true,
                        },
                        ..naga::back::glsl::Options::default()
                    };
                    for (ep_name, &stage) in &discovered_entries {
                        let pipeline_opts = naga::back::glsl::PipelineOptions {
                            shader_stage: stage.to_naga(),
                            entry_point: ep_name.clone(),
                            multiview: None,
                        };
                        let mut glsl = String::new();
                        match naga::back::glsl::Writer::new(
                            &mut glsl,
                            &module,
                            &info,
                            &glsl_options,
                            &pipeline_opts,
                            naga::proc::BoundsCheckPolicies::default(),
                        )
                        .and_then(|mut writer| writer.write())
                        {
                            Ok(_) => {
                                if let Err(err) =
                                    check_webgl2_glsl_denylist(&contract.name, ep_name, &glsl)
                                {
                                    needs_fallback = true;
                                    webgl2_incompat_reason = Some(err.to_string());
                                    break;
                                }
                            }
                            Err(e) => {
                                needs_fallback = true;
                                webgl2_incompat_reason = Some(format!(
                                    "GLSL ES 3.00 translation failed for `{ep_name}`: {e:?}"
                                ));
                                break;
                            }
                        }
                    }
                }
            }
            if needs_fallback && !has_fallback {
                let extra = webgl2_incompat_reason
                    .map(|r| format!(", webgl2_incompat={r}"))
                    .unwrap_or_default();
                return Err(GpuError::ShaderValidation {
                    name: contract.name.clone(),
                    detail: format!(
                        "shader tagged {:?} uses modern GPU features (compute={uses_compute}, storage={uses_storage_buffers}, binding_arrays={uses_binding_arrays}, storage_textures={uses_storage_textures}, msaa={uses_multisampled_textures}, sample_builtins={uses_sample_builtins}{extra}) without declaring a non-empty `fallback_shader`",
                        contract.tier
                    ),
                });
            }
        }
    }

    // Verify all declared entry points exist with matching stages.
    for spec in &contract.entry_points {
        match discovered_entries.get(&spec.name) {
            Some(&stage) if stage == spec.stage => {}
            Some(&other) => {
                return Err(GpuError::ShaderValidation {
                    name: contract.name.clone(),
                    detail: format!(
                        "entry point `{}` expected stage {:?}, found {:?}",
                        spec.name, spec.stage, other
                    ),
                });
            }
            None => {
                return Err(GpuError::ShaderValidation {
                    name: contract.name.clone(),
                    detail: format!(
                        "declared {:?} entry point `{}` not found in WGSL module",
                        spec.stage, spec.name
                    ),
                });
            }
        }
    }

    // Translate WebGl2Compat entry points to GLSL ES 3.00 and apply WebGL2 deny-lists.
    let mut glsl_es300_sources = BTreeMap::new();
    if contract.tier == ShaderTier::WebGl2Compat {
        let glsl_options = naga::back::glsl::Options {
            version: naga::back::glsl::Version::Embedded {
                version: 300,
                is_webgl: true,
            },
            ..naga::back::glsl::Options::default()
        };
        let to_translate: Vec<(String, ShaderStage)> = discovered_entries
            .iter()
            .map(|(n, &s)| (n.clone(), s))
            .collect();
        for (ep_name, stage) in to_translate {
            let pipeline_opts = naga::back::glsl::PipelineOptions {
                shader_stage: stage.to_naga(),
                entry_point: ep_name.clone(),
                multiview: None,
            };
            let mut glsl = String::new();
            naga::back::glsl::Writer::new(
                &mut glsl,
                &module,
                &info,
                &glsl_options,
                &pipeline_opts,
                naga::proc::BoundsCheckPolicies::default(),
            )
            .and_then(|mut writer| writer.write())
            .map_err(|e| GpuError::ShaderValidation {
                name: contract.name.clone(),
                detail: format!("GLSL ES 3.00 translation failed for `{ep_name}`: {e:?}"),
            })?;
            check_webgl2_glsl_denylist(&contract.name, &ep_name, &glsl)?;
            if contract.entry_points.is_empty()
                || contract.entry_points.iter().any(|e| e.name == ep_name)
            {
                glsl_es300_sources.insert(ep_name, glsl);
            }
        }
    }

    // Extract WGSL struct layouts via naga::proc::Layouter.
    let mut layouter = naga::proc::Layouter::default();
    layouter
        .update(module.to_ctx())
        .map_err(|e| GpuError::ShaderValidation {
            name: contract.name.clone(),
            detail: format!("naga layout calculation failed: {e:?}"),
        })?;

    let mut structs = BTreeMap::new();
    for (handle, ty) in module.types.iter() {
        let Some(struct_name) = &ty.name else {
            continue;
        };
        if let naga::TypeInner::Struct { members, span } = &ty.inner {
            let type_layout = layouter[handle];
            let align_bytes = type_layout.alignment.round_up(1);
            let mut fields = Vec::with_capacity(members.len());
            for member in members {
                let member_layout = layouter[member.ty];
                fields.push(StructFieldLayout {
                    name: member
                        .name
                        .clone()
                        .unwrap_or_else(|| format!("_unnamed_{}", member.offset)),
                    offset_bytes: member.offset,
                    size_bytes: member_layout.size,
                });
            }
            structs.insert(
                struct_name.clone(),
                StructLayout {
                    size_bytes: *span,
                    align_bytes,
                    fields,
                },
            );
        }
    }

    let content_hash_hex = hash_contract_parts_hex(
        contract.contract_version,
        contract.tier,
        &contract.wgsl,
        &contract.entry_points,
        contract.fallback_shader.as_deref(),
    );

    Ok(ValidatedShader {
        name: contract.name.clone(),
        tier: contract.tier,
        contract_version: contract.contract_version,
        content_hash_hex,
        entry_points: discovered_entries,
        glsl_es300_sources,
        structs,
        uses_compute,
        uses_storage_buffers,
        uses_binding_arrays,
    })
}

#[cfg(feature = "naga-validate")]
fn check_webgl2_naga_ir(
    shader_name: &str,
    module: &naga::Module,
    info: &naga::valid::ModuleInfo,
) -> Result<(), GpuError> {
    let check_binding = |ctx: &str, binding: Option<&naga::Binding>| -> Result<(), GpuError> {
        match binding {
            Some(naga::Binding::BuiltIn(
                builtin @ (naga::BuiltIn::SampleIndex | naga::BuiltIn::SampleMask),
            )) => {
                return Err(GpuError::ShaderValidation {
                    name: shader_name.to_owned(),
                    detail: format!(
                        "{ctx}: WebGL2 GLSL ES 3.00 forbids per-sample builtin `{builtin:?}` (`GL_OES_sample_variables` is unavailable in WebGL2)"
                    ),
                });
            }
            Some(naga::Binding::Location {
                interpolation: Some(naga::Interpolation::Linear),
                ..
            }) => {
                return Err(GpuError::ShaderValidation {
                    name: shader_name.to_owned(),
                    detail: format!(
                        "{ctx}: WebGL2 GLSL ES 3.00 forbids `@interpolate(linear)` (`noperspective` is unavailable in GLSL ES 3.00)"
                    ),
                });
            }
            Some(naga::Binding::Location {
                sampling: Some(naga::Sampling::Sample),
                ..
            }) => {
                return Err(GpuError::ShaderValidation {
                    name: shader_name.to_owned(),
                    detail: format!(
                        "{ctx}: WebGL2 GLSL ES 3.00 forbids `@interpolate(..., sample)` (`GL_OES_shader_multisample_interpolation` is unavailable in WebGL2)"
                    ),
                });
            }
            _ => {}
        }
        Ok(())
    };

    for (_, ty) in module.types.iter() {
        match &ty.inner {
            naga::TypeInner::Struct { members, .. } => {
                let sname = ty.name.as_deref().unwrap_or("<struct>");
                for m in members {
                    check_binding(sname, m.binding.as_ref())?;
                }
            }
            naga::TypeInner::Image {
                dim: naga::ImageDimension::D1,
                ..
            } => {
                return Err(GpuError::ShaderValidation {
                    name: shader_name.to_owned(),
                    detail: "WebGL2 GLSL ES 3.00 forbids 1D textures (`texture_1d` / `sampler1D` is unavailable in WebGL2)".to_owned(),
                });
            }
            naga::TypeInner::Image {
                dim: naga::ImageDimension::Cube,
                arrayed: true,
                ..
            } => {
                return Err(GpuError::ShaderValidation {
                    name: shader_name.to_owned(),
                    detail: "WebGL2 GLSL ES 3.00 forbids cube-array textures (`texture_cube_array` / `samplerCubeArray` is unavailable in WebGL2)".to_owned(),
                });
            }
            naga::TypeInner::Array { base, .. } => {
                if matches!(module.types[*base].inner, naga::TypeInner::Array { .. }) {
                    return Err(GpuError::ShaderValidation {
                        name: shader_name.to_owned(),
                        detail: "WebGL2 GLSL ES 3.00 forbids multi-dimensional / nested arrays (`array<array<...>>` requires GLSL ES 3.10+)".to_owned(),
                    });
                }
            }
            _ => {}
        }
    }

    const WEBGL2_MAX_UNIFORM_BLOCK_BYTES: u32 = 16_384;
    for (_, gv) in module.global_variables.iter() {
        if gv.space == naga::AddressSpace::Uniform {
            let byte_size = module.types[gv.ty].inner.size(module.to_ctx());
            if byte_size > WEBGL2_MAX_UNIFORM_BLOCK_BYTES {
                let gname = gv.name.as_deref().unwrap_or("<uniform>");
                return Err(GpuError::ShaderValidation {
                    name: shader_name.to_owned(),
                    detail: format!(
                        "WebGL2 uniform block `{gname}` size {byte_size} bytes exceeds guaranteed WebGL2 `MAX_UNIFORM_BLOCK_SIZE` ({WEBGL2_MAX_UNIFORM_BLOCK_BYTES} bytes)"
                    ),
                });
            }
        }
    }

    let check_fn = |fn_label: &str,
                    func: &naga::Function,
                    fn_info: &naga::valid::FunctionInfo|
     -> Result<(), GpuError> {
        for arg in &func.arguments {
            check_binding(fn_label, arg.binding.as_ref())?;
        }
        if let Some(res) = &func.result {
            check_binding(fn_label, res.binding.as_ref())?;
        }
        for (expr_handle, expr) in func.expressions.iter() {
            match *expr {
                naga::Expression::ImageSample {
                    gather: Some(_), ..
                } => {
                    return Err(GpuError::ShaderValidation {
                        name: shader_name.to_owned(),
                        detail: format!(
                            "{fn_label}: WebGL2 GLSL ES 3.00 forbids `textureGather` / `textureGatherCompare` (expr {expr_handle:?}; requires GLSL ES 3.10+)"
                        ),
                    });
                }
                naga::Expression::Derivative {
                    ctrl: ctrl @ (naga::DerivativeControl::Fine | naga::DerivativeControl::Coarse),
                    ..
                } => {
                    return Err(GpuError::ShaderValidation {
                        name: shader_name.to_owned(),
                        detail: format!(
                            "{fn_label}: WebGL2 GLSL ES 3.00 lacks fine/coarse derivative control `{ctrl:?}` (`dpdxFine`/`dpdyFine`/`fwidthFine`/`dpdxCoarse`/`dpdyCoarse`/`fwidthCoarse`; use `dpdx`/`dpdy`/`fwidth`)"
                        ),
                    });
                }
                naga::Expression::Select {
                    condition, accept, ..
                } => {
                    let cond_inner = fn_info[condition].ty.inner_with(&module.types);
                    let acc_inner = fn_info[accept].ty.inner_with(&module.types);
                    if matches!(cond_inner, naga::TypeInner::Vector { .. })
                        && let naga::TypeInner::Vector { scalar, .. } = acc_inner
                        && matches!(
                            scalar.kind,
                            naga::ScalarKind::Sint
                                | naga::ScalarKind::Uint
                                | naga::ScalarKind::Bool
                        )
                    {
                        return Err(GpuError::ShaderValidation {
                            name: shader_name.to_owned(),
                            detail: format!(
                                "{fn_label}: WebGL2 GLSL ES 3.00 forbids component-wise vector `select(...)` on {:?} vectors (expr {:?}); use scalar/component `select` or `if`",
                                scalar.kind, expr_handle
                            ),
                        });
                    }
                }
                naga::Expression::Math {
                    fun:
                        fun @ (naga::MathFunction::ReverseBits
                        | naga::MathFunction::CountOneBits
                        | naga::MathFunction::CountTrailingZeros
                        | naga::MathFunction::CountLeadingZeros
                        | naga::MathFunction::FirstTrailingBit
                        | naga::MathFunction::FirstLeadingBit
                        | naga::MathFunction::ExtractBits
                        | naga::MathFunction::InsertBits
                        | naga::MathFunction::Pack4x8snorm
                        | naga::MathFunction::Pack4x8unorm
                        | naga::MathFunction::Unpack4x8snorm
                        | naga::MathFunction::Unpack4x8unorm
                        | naga::MathFunction::Pack4xI8
                        | naga::MathFunction::Pack4xU8
                        | naga::MathFunction::Pack4xI8Clamp
                        | naga::MathFunction::Pack4xU8Clamp
                        | naga::MathFunction::Unpack4xI8
                        | naga::MathFunction::Unpack4xU8
                        | naga::MathFunction::Ldexp
                        | naga::MathFunction::Frexp
                        | naga::MathFunction::Dot4I8Packed
                        | naga::MathFunction::Dot4U8Packed),
                    ..
                } => {
                    return Err(GpuError::ShaderValidation {
                        name: shader_name.to_owned(),
                        detail: format!(
                            "{fn_label}: WebGL2 GLSL ES 3.00 forbids `{fun:?}` (requires GLSL ES 3.10+)"
                        ),
                    });
                }
                _ => {}
            }
        }
        Ok(())
    };

    for (fn_handle, func) in module.functions.iter() {
        let label = func.name.as_deref().unwrap_or("<fn>");
        check_fn(label, func, &info[fn_handle])?;
    }
    for (ep_idx, ep) in module.entry_points.iter().enumerate() {
        check_fn(&ep.name, &ep.function, info.get_entry_point(ep_idx))?;
    }
    Ok(())
}

fn check_webgl2_glsl_denylist(
    shader_name: &str,
    entry_point: &str,
    glsl: &str,
) -> Result<(), GpuError> {
    if !glsl.starts_with("#version 300 es") {
        return Err(GpuError::ShaderValidation {
            name: shader_name.to_owned(),
            detail: format!("{entry_point}: translated GLSL does not start with `#version 300 es`"),
        });
    }
    for (idx, line) in glsl.lines().enumerate() {
        let line_no = idx.saturating_add(1);
        if line.trim_start().starts_with("#extension ") {
            return Err(GpuError::ShaderValidation {
                name: shader_name.to_owned(),
                detail: format!(
                    "{entry_point}: non-core WebGL2 GLSL ES 3.00 extension directive on line {line_no}: {line}"
                ),
            });
        }
        for rest in line.split("mix(").skip(1) {
            let trimmed = rest.trim_start();
            if trimmed.starts_with("ivec")
                || trimmed.starts_with("uvec")
                || trimmed.starts_with("bvec")
            {
                return Err(GpuError::ShaderValidation {
                    name: shader_name.to_owned(),
                    detail: format!(
                        "{entry_point}: invalid WebGL2 integer/bool vector mix() on GLSL line {line_no}: {line}"
                    ),
                });
            }
        }
        for forbidden in [
            "findLSB(",
            "findMSB(",
            "bitCount(",
            "bitfieldExtract(",
            "bitfieldInsert(",
            "bitfieldReverse(",
            "sampler2DMS",
            "GL_OES_sample_variables",
            "gl_SampleID",
            "gl_SampleMask",
            "packUnorm4x8(",
            "packSnorm4x8(",
            "unpackUnorm4x8(",
            "unpackSnorm4x8(",
            "ldexp(",
            "frexp(",
            "textureGather(",
            "textureGatherOffset(",
            "sampler1D",
        ] {
            if line.contains(forbidden) {
                return Err(GpuError::ShaderValidation {
                    name: shader_name.to_owned(),
                    detail: format!(
                        "{entry_point}: forbidden WebGL2 GLSL ES 3.00 builtin `{forbidden}` on line {line_no}: {line}"
                    ),
                });
            }
        }
    }
    Ok(())
}

/// Pure-Rust FIPS 180-4 SHA-256 over fixed-width framed contract metadata + WGSL bytes
/// (pointer-width clean: explicit `u32`/`u64` framing, zero `usize` hashing).
#[cfg(test)]
fn hash_contract_hex(contract_version: u32, tier: ShaderTier, wgsl: &str) -> String {
    hash_contract_parts_hex(contract_version, tier, wgsl, &[], None)
}

#[cfg(any(test, feature = "naga-validate"))]
fn hash_contract_parts_hex(
    contract_version: u32,
    tier: ShaderTier,
    wgsl: &str,
    entry_points: &[EntryPointSpec],
    fallback_shader: Option<&str>,
) -> String {
    let wgsl_bytes = wgsl.as_bytes();
    let wgsl_len = u64::try_from(wgsl_bytes.len()).unwrap_or(u64::MAX);
    let mut sorted_eps: Vec<&EntryPointSpec> = entry_points.iter().collect();
    sorted_eps.sort_by(|a, b| a.stage.cmp(&b.stage).then_with(|| a.name.cmp(&b.name)));
    sorted_eps.dedup_by(|a, b| a.stage == b.stage && a.name == b.name);
    let ep_count = u64::try_from(sorted_eps.len()).unwrap_or(u64::MAX);
    let mut payload = Vec::with_capacity(32 + wgsl_bytes.len());
    payload.extend_from_slice(&contract_version.to_le_bytes());
    payload.extend_from_slice(&(tier as u32).to_le_bytes());
    payload.extend_from_slice(&wgsl_len.to_le_bytes());
    payload.extend_from_slice(wgsl_bytes);
    payload.extend_from_slice(&ep_count.to_le_bytes());
    for ep in sorted_eps {
        let name_bytes = ep.name.as_bytes();
        let name_len = u64::try_from(name_bytes.len()).unwrap_or(u64::MAX);
        payload.extend_from_slice(&(ep.stage as u32).to_le_bytes());
        payload.extend_from_slice(&name_len.to_le_bytes());
        payload.extend_from_slice(name_bytes);
    }
    match fallback_shader.map(str::trim).filter(|s| !s.is_empty()) {
        Some(fb) => {
            let fb_bytes = fb.as_bytes();
            let fb_len = u64::try_from(fb_bytes.len()).unwrap_or(u64::MAX);
            payload.push(1_u8);
            payload.extend_from_slice(&fb_len.to_le_bytes());
            payload.extend_from_slice(fb_bytes);
        }
        None => payload.push(0_u8),
    }
    crate::capture::sha256_hex(&payload)
}

#[cfg(test)]
mod tests {
    use std::mem::offset_of;

    use super::*;

    const WEBGL2_WGSL: &str = r#"
struct FrameUniform {
    tint: vec4<f32>,
    scale_pad: vec4<f32>,
};

@group(0) @binding(0) var<uniform> frame: FrameUniform;

@vertex
fn vs_main(@builtin(vertex_index) vid: u32) -> @builtin(position) vec4<f32> {
    var pos = array<vec2<f32>, 3>(
        vec2<f32>(-1.0, -3.0),
        vec2<f32>(3.0, 1.0),
        vec2<f32>(-1.0, 1.0)
    );
    return vec4<f32>(pos[vid], 0.0, 1.0);
}

@fragment
fn fs_main() -> @location(0) vec4<f32> {
    return frame.tint * frame.scale_pad.x;
}
"#;

    const COMPUTE_WGSL: &str = r#"
@group(0) @binding(0) var<storage, read_write> values: array<u32>;

@compute @workgroup_size(4)
fn cs_main(@builtin(global_invocation_id) gid: vec3<u32>) {
    values[gid.x] = gid.x;
}
"#;

    const BINDING_ARRAY_WGSL: &str = r#"
enable wgpu_binding_array;

@group(0) @binding(0) var textures: binding_array<texture_2d<f32>, 4>;
@group(0) @binding(1) var samp: sampler;

@vertex
fn vs_main(@builtin(vertex_index) vid: u32) -> @builtin(position) vec4<f32> {
    return vec4<f32>(0.0, 0.0, 0.0, 1.0);
}

@fragment
fn fs_main() -> @location(0) vec4<f32> {
    return textureSample(textures[1], samp, vec2<f32>(0.5, 0.5));
}
"#;

    #[repr(C)]
    struct MatchingFrameUniform {
        tint: [f32; 4],
        scale_pad: [f32; 4],
    }

    #[repr(C)]
    struct MismatchedFrameUniform {
        tint: [f32; 3],
        scale_pad: [f32; 4],
    }

    #[test]
    fn webgl2_contract_validates_translates_es300_and_checks_struct_layout() {
        let contract = ShaderContract {
            name: "webgl2_basic".to_owned(),
            contract_version: 1,
            tier: ShaderTier::WebGl2Compat,
            wgsl: WEBGL2_WGSL.to_owned(),
            entry_points: vec![
                EntryPointSpec::new(ShaderStage::Vertex, "vs_main"),
                EntryPointSpec::new(ShaderStage::Fragment, "fs_main"),
            ],
            fallback_shader: None,
        };
        let validated = validate_contract(&contract).unwrap();
        assert!(!validated.uses_compute);
        assert!(!validated.uses_storage_buffers);
        assert_eq!(validated.glsl_es300_sources.len(), 2);
        assert!(validated.glsl_es300_sources["vs_main"].starts_with("#version 300 es"));
        assert!(validated.glsl_es300_sources["fs_main"].starts_with("#version 300 es"));
        assert_eq!(validated.content_hash_hex.len(), 64);

        // Matching Rust #[repr(C)] layout succeeds.
        validated
            .assert_struct_layout::<MatchingFrameUniform>(
                "FrameUniform",
                &[
                    ("tint", offset_of!(MatchingFrameUniform, tint)),
                    ("scale_pad", offset_of!(MatchingFrameUniform, scale_pad)),
                ],
            )
            .unwrap();

        // Mismatched Rust layout fails cleanly with exact size mismatch diagnostic.
        let mismatch = validated
            .assert_struct_layout::<MismatchedFrameUniform>(
                "FrameUniform",
                &[
                    ("tint", offset_of!(MismatchedFrameUniform, tint)),
                    ("scale_pad", offset_of!(MismatchedFrameUniform, scale_pad)),
                ],
            )
            .unwrap_err();
        assert!(
            matches!(mismatch, GpuError::ShaderValidation { ref detail, .. } if detail.contains("size mismatch")),
            "unexpected error: {mismatch:?}"
        );
    }

    #[test]
    fn compute_shader_rejected_on_webgl2_and_requires_fallback_on_webgpu() {
        let on_webgl2 = ShaderContract {
            name: "bad_webgl2_compute".to_owned(),
            tier: ShaderTier::WebGl2Compat,
            wgsl: COMPUTE_WGSL.to_owned(),
            entry_points: vec![EntryPointSpec::new(ShaderStage::Compute, "cs_main")],
            ..ShaderContract::default()
        };
        assert!(matches!(
            validate_contract(&on_webgl2),
            Err(GpuError::ShaderValidation { .. })
        ));

        let missing_fallback = ShaderContract {
            name: "compute_without_fallback".to_owned(),
            tier: ShaderTier::WebGpuCore,
            wgsl: COMPUTE_WGSL.to_owned(),
            entry_points: vec![EntryPointSpec::new(ShaderStage::Compute, "cs_main")],
            fallback_shader: None,
            ..ShaderContract::default()
        };
        assert!(matches!(
            validate_contract(&missing_fallback),
            Err(GpuError::ShaderValidation { ref detail, .. }) if detail.contains("fallback_shader")
        ));

        let valid_compute = ShaderContract {
            fallback_shader: Some("cpu_fallback".to_owned()),
            ..missing_fallback
        };
        let validated = validate_contract(&valid_compute).unwrap();
        assert!(validated.uses_compute);
        assert!(validated.uses_storage_buffers);
        assert!(validated.glsl_es300_sources.is_empty());
    }

    #[test]
    fn native_binding_array_shader_requires_native_modern_tier() {
        let on_webgpu = ShaderContract {
            name: "bindless_tex".to_owned(),
            tier: ShaderTier::WebGpuCore,
            wgsl: BINDING_ARRAY_WGSL.to_owned(),
            entry_points: vec![
                EntryPointSpec::new(ShaderStage::Vertex, "vs_main"),
                EntryPointSpec::new(ShaderStage::Fragment, "fs_main"),
            ],
            fallback_shader: Some("bounded_tex".to_owned()),
            ..ShaderContract::default()
        };
        assert!(validate_contract(&on_webgpu).is_err());

        let on_native = ShaderContract {
            tier: ShaderTier::NativeModern,
            ..on_webgpu
        };
        let validated = validate_contract(&on_native).unwrap();
        assert!(validated.uses_binding_arrays);
    }

    #[test]
    fn broken_wgsl_reports_structured_parse_diagnostic() {
        let broken = ShaderContract {
            name: "broken_syntax".to_owned(),
            tier: ShaderTier::WebGl2Compat,
            wgsl: "@fragment fn fs_main() -> @location(0) vec4<f32> { return vec4<f32>(1.0; }"
                .to_owned(),
            entry_points: vec![EntryPointSpec::new(ShaderStage::Fragment, "fs_main")],
            ..ShaderContract::default()
        };
        let err = validate_contract(&broken).unwrap_err();
        assert!(
            matches!(err, GpuError::ShaderValidation { ref detail, .. } if detail.contains("WGSL parse error")),
            "unexpected error: {err:?}"
        );
    }

    #[test]
    fn content_hash_changes_with_contract_version_tier_or_source() {
        let a = hash_contract_hex(1, ShaderTier::WebGl2Compat, WEBGL2_WGSL);
        let b = hash_contract_hex(2, ShaderTier::WebGl2Compat, WEBGL2_WGSL);
        let c = hash_contract_hex(1, ShaderTier::WebGpuCore, WEBGL2_WGSL);
        assert_ne!(a, b);
        assert_ne!(a, c);
        assert_eq!(
            a,
            hash_contract_hex(1, ShaderTier::WebGl2Compat, WEBGL2_WGSL)
        );
    }
}
