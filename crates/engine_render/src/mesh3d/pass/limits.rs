//! One instance stream is shared by the colour and shadow passes. A range must
//! fit the vertex API, the CPU vector and the actual device's buffer limit.
use engine_mesh::MeshInstanceGpu;

/// A frame failed preflight. No draw or partial instance upload was submitted.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Mesh3dLimitError {
    /// Stable resource name.
    pub resource: &'static str,
    /// Requested count or bytes, absent on arithmetic overflow.
    pub requested: Option<u64>,
    /// Maximum in the same units as the request.
    pub maximum: u64,
}

impl std::fmt::Display for Mesh3dLimitError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(
            f,
            "mesh3d_limit_exceeded at {}: maximum {}, got ",
            self.resource, self.maximum
        )?;
        match self.requested {
            Some(n) => write!(f, "{n}")?,
            None => f.write_str("an overflowing count")?,
        }
        f.write_str(". Reduce visible meshes, lights or shadow casters.")
    }
}
impl std::error::Error for Mesh3dLimitError {}

pub(super) fn count(n: usize, resource: &'static str) -> Result<u32, Mesh3dLimitError> {
    u32::try_from(n).map_err(|_| Mesh3dLimitError {
        resource,
        requested: u64::try_from(n).ok(),
        maximum: u64::from(u32::MAX),
    })
}

pub(super) fn add(a: u32, b: u32, resource: &'static str) -> Result<u32, Mesh3dLimitError> {
    a.checked_add(b).ok_or_else(|| Mesh3dLimitError {
        resource,
        requested: Some(u64::from(a) + u64::from(b)),
        maximum: u64::from(u32::MAX),
    })
}

pub(super) fn instance_range(
    prior: usize,
    added: usize,
    device_bytes: u64,
) -> Result<std::ops::Range<u32>, Mesh3dLimitError> {
    let start = count(prior, "instances")?;
    let end = add(start, count(added, "instances")?, "instances")?;
    // A Rust Vec cannot contain more than isize::MAX bytes. Check that
    // independently of the driver's advertised memory (in particular on Wasm).
    let cpu_bytes = u64::try_from(isize::MAX).unwrap_or(u64::MAX);
    allocation_bytes(end, device_bytes.min(cpu_bytes))?;
    Ok(start..end)
}

/// Prefer spare capacity but never reject a legal exact allocation just
/// because rounding the element count up would exceed the device limit.
pub(super) fn allocation_bytes(n: u32, maximum: u64) -> Result<u64, Mesh3dLimitError> {
    let n = u64::from(n);
    let bytes = n.checked_mul(MeshInstanceGpu::STRIDE);
    let required = bytes.filter(|&x| x <= maximum).ok_or(Mesh3dLimitError {
        resource: "instance_buffer_bytes",
        requested: bytes,
        maximum,
    })?;
    Ok(n.checked_next_power_of_two()
        .and_then(|rounded| rounded.checked_mul(MeshInstanceGpu::STRIDE))
        .filter(|&x| x <= maximum)
        .unwrap_or(required))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn instance_growth_uses_device_limits_before_rounding() {
        let stride = MeshInstanceGpu::STRIDE;
        assert_eq!(allocation_bytes(65, 128 * stride), Ok(128 * stride));
        assert_eq!(allocation_bytes(65, 100 * stride), Ok(65 * stride));
        assert_eq!(instance_range(32, 33, 65 * stride), Ok(32..65));
        let error = instance_range(32, 33, 65 * stride - 1).unwrap_err();
        assert_eq!(error.requested, Some(65 * stride));
        assert_eq!(error.maximum, 65 * stride - 1);
    }

    #[test]
    fn instance_offsets_survive_four_gib_and_draw_counts_never_wrap() {
        let four_gib = 1_u64 << 32;
        let n = u32::try_from(four_gib / MeshInstanceGpu::STRIDE + 1).unwrap();
        let bytes = u64::from(n) * MeshInstanceGpu::STRIDE;
        assert_eq!(allocation_bytes(n, bytes), Ok(bytes));
        assert_eq!(
            allocation_bytes(n, four_gib).unwrap_err().requested,
            Some(bytes)
        );
        assert_eq!(
            add(u32::MAX, 1, "instances").unwrap_err().requested,
            Some(four_gib)
        );
        assert_eq!(add(u32::MAX - 1, 1, "draws"), Ok(u32::MAX));
    }
}
