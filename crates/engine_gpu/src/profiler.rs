//! Honest GPU timestamp query profiler with explicit CPU-only fallback reporting.
//!
//! Per the lean graphics plan (§6 Capability answers), GPU pass timestamps are queried
//! ONLY when `capabilities.has_timestamps` is granted; otherwise timings are explicitly
//! labelled [`TimingSource::CpuOnly`] so callers never mistake CPU recording time for GPU time.

use serde::{Deserialize, Serialize};

/// Whether pass timings came from real hardware/driver GPU timestamp queries or CPU fallback.
#[non_exhaustive]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum TimingSource {
    /// Real GPU pass begin/end timestamps resolved from `wgpu::QuerySet`.
    GpuTimestamp,
    /// Adapter lacked `TIMESTAMP_QUERY` (or profiling was not requested); timings are CPU-only.
    CpuOnly,
}

/// Timing entry for one declared pass.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct PassTiming {
    /// Pass name label.
    pub pass_name: String,
    /// GPU execution duration in nanoseconds when [`TimingSource::GpuTimestamp`] is active.
    pub gpu_ns: Option<u64>,
    /// Source of this timing measurement.
    pub source: TimingSource,
}

/// Resolved per-frame pass timing report.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct FrameTimings {
    /// Whether this frame used real GPU timestamp queries or CPU-only fallback.
    pub source: TimingSource,
    /// Timestamp tick period in nanoseconds reported by the GPU queue (`0.0` when CPU-only).
    pub timestamp_period_ns: f32,
    /// Recorded pass timings in submission order.
    pub passes: Vec<PassTiming>,
}

/// Converts raw `(begin_tick, end_tick)` GPU timestamp ticks and `period_ns` into nanoseconds
/// using exact 128-bit IEEE-754 mantissa arithmetic (preserves full 64-bit precision above `2^53`
/// without `f64` significand loss, handling wraparound/inverted ticks safely without panicking).
#[must_use]
pub fn ticks_to_nanos(begin_tick: u64, end_tick: u64, period_ns: f32) -> u64 {
    if !period_ns.is_finite() || period_ns <= 0.0 || end_tick <= begin_tick {
        return 0;
    }
    let delta = end_tick - begin_tick;
    let bits = period_ns.to_bits();
    let raw_exp = i32::try_from((bits >> 23) & 0xff).unwrap_or(0);
    let raw_mant = bits & 0x007f_ffff;
    let (mant, exp2): (u128, i32) = if raw_exp == 0 {
        (u128::from(raw_mant), -149)
    } else {
        (u128::from(raw_mant | 0x0080_0000), raw_exp - 150)
    };
    let prod = u128::from(delta) * mant;
    if prod == 0 {
        return 0;
    }
    if exp2 >= 0 {
        let Ok(shift) = u32::try_from(exp2) else {
            return u64::MAX;
        };
        if shift >= 64 {
            return u64::MAX;
        }
        prod.checked_shl(shift)
            .and_then(|v| u64::try_from(v).ok())
            .unwrap_or(u64::MAX)
    } else {
        let shift = u32::try_from(-exp2).unwrap_or(150);
        if shift > 128 {
            return 0;
        }
        if shift == 128 {
            return u64::from(prod >= (1_u128 << 127));
        }
        let half = 1_u128 << (shift - 1);
        let rounded = prod.saturating_add(half) >> shift;
        u64::try_from(rounded).unwrap_or(u64::MAX)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn ticks_to_nanos_handles_valid_zero_inverted_and_non_finite_periods() {
        assert_eq!(ticks_to_nanos(100, 350, 1.0), 250);
        assert_eq!(ticks_to_nanos(100, 200, 12.5), 1250);
        assert_eq!(ticks_to_nanos(300, 100, 1.0), 0);
        assert_eq!(ticks_to_nanos(10, 20, f32::NAN), 0);
        assert_eq!(ticks_to_nanos(10, 20, -1.0), 0);
    }
}
