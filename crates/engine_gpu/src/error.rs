//! Structured, actionable errors returned by `engine_gpu`.

use thiserror::Error;

use crate::capabilities::GpuTier;

/// Structured error returned across every `engine_gpu` boundary.
///
/// Never panics on stale handles, oversized uploads, missing capabilities, or failed
/// shader reloads. Every variant carries concrete diagnostic fields so callers, Studio,
/// and agents can act on failures directly.
#[non_exhaustive]
#[derive(Debug, Clone, PartialEq, Eq, Error)]
pub enum GpuError {
    /// No GPU adapter matched the requested platform/power preferences.
    #[error("no suitable GPU adapter available: {detail}")]
    NoAdapter {
        /// Backend diagnostic message.
        detail: String,
    },

    /// Window or canvas surface creation failed.
    #[error("failed to create presentation surface: {detail}")]
    SurfaceCreation {
        /// Underlying surface error message.
        detail: String,
    },

    /// The selected adapter cannot present to the target surface.
    #[error("selected adapter cannot present to surface: {detail}")]
    SurfaceUnsupported {
        /// Diagnostic detail.
        detail: String,
    },

    /// Device creation failed even after any reduced fallback attempt.
    #[error("GPU device request failed (primary: {primary}; fallback: {fallback:?})")]
    DeviceRequest {
        /// Primary negotiation failure message.
        primary: String,
        /// Reduced fallback retry failure message, if a retry was attempted.
        fallback: Option<String>,
    },

    /// A caller passed a destroyed, unallocated, or stale-generation handle.
    #[error("invalid or stale {kind} handle (index={index}, generation={generation})")]
    InvalidHandle {
        /// Resource kind name (`"buffer"`, `"texture"`, `"pipeline"`, ...).
        kind: &'static str,
        /// Fixed-width slot index.
        index: u32,
        /// Fixed-width handle generation.
        generation: u32,
    },

    /// Resource handle pool reached its configured fixed-width capacity.
    #[error("{kind} pool exhausted at capacity {capacity}")]
    PoolExhausted {
        /// Resource kind name.
        kind: &'static str,
        /// Maximum slots allowed in the pool.
        capacity: u32,
    },

    /// A requested byte size, offset, texture dimension, or count exceeded a queried limit.
    #[error("resource `{label}` size/offset {requested} exceeds limit {limit}")]
    SizeOutOfBounds {
        /// Resource or operation label.
        label: String,
        /// Requested fixed-width `u64` value.
        requested: u64,
        /// Active device or buffer limit in `u64`.
        limit: u64,
    },

    /// Checked `u64` or target-width arithmetic overflowed.
    #[error("checked arithmetic overflow in {context}")]
    ArithmeticOverflow {
        /// Operation where overflow was caught.
        context: &'static str,
    },

    /// Operation requires a GPU capability not granted by the active tier/adapter.
    #[error(
        "capability `{capability}` is unavailable on active tier {active_tier:?} (hint: {fix_hint})"
    )]
    UnsupportedCapability {
        /// Name of the missing capability.
        capability: &'static str,
        /// Active negotiated tier.
        active_tier: GpuTier,
        /// Actionable fallback or remediation hint.
        fix_hint: &'static str,
    },

    /// Caller supplied an inconsistent or empty descriptor.
    #[error("invalid descriptor field `{field}`: {detail}")]
    InvalidDescriptor {
        /// Field path or name.
        field: &'static str,
        /// Explanation of what was expected vs. received.
        detail: String,
    },

    /// WGSL parse, validation, GLSL ES 3.00 compatibility, or layout check failed.
    #[error("shader `{name}` validation failed: {detail}")]
    ShaderValidation {
        /// Shader contract or module name.
        name: String,
        /// Structured diagnostic details (including line/column when available).
        detail: String,
    },

    /// Hot-reload validation failed; the previous good resource remains active.
    #[error("hot reload rejected for `{name}` (previous good resource preserved): {detail}")]
    HotReloadRejected {
        /// Shader or pipeline label.
        name: String,
        /// Failure diagnostic.
        detail: String,
    },

    /// Texture or buffer readback failed.
    #[error("GPU readback failed: {detail}")]
    ReadbackFailed {
        /// Underlying failure reason.
        detail: String,
    },

    /// The GPU device was lost or is unavailable for submission.
    #[error("GPU device lost: {detail}")]
    DeviceLost {
        /// Diagnostic detail.
        detail: String,
    },
}
