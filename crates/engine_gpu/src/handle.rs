//! Fixed-width generational handles and internal slot storage.
//!
//! Every handle is exactly 8 bytes (`u32` index + `u32` generation) on both 32-bit and
//! 64-bit targets — never `usize`, never a raw pointer, and never a shader binding index.
//! Destroying a resource bumps the slot generation so stale handles return
//! [`GpuError::InvalidHandle`] instead of aliasing a newly allocated object.

use std::fmt;

use serde::{Deserialize, Serialize};

use crate::error::GpuError;

macro_rules! define_handle {
    ($name:ident, $kind:literal, $doc:literal) => {
        #[doc = $doc]
        #[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
        pub struct $name {
            index: u32,
            generation: u32,
        }

        impl $name {
            /// Human-readable resource kind label used in errors and diagnostics.
            pub const KIND: &'static str = $kind;

            /// Constructs a handle from fixed-width `(index, generation)` parts.
            #[must_use]
            pub const fn from_raw_parts(index: u32, generation: u32) -> Self {
                Self { index, generation }
            }

            /// Returns `(index, generation)` as fixed-width `u32` values.
            #[must_use]
            pub const fn raw_parts(self) -> (u32, u32) {
                (self.index, self.generation)
            }

            /// Slot index inside its device pool.
            #[must_use]
            pub const fn index(self) -> u32 {
                self.index
            }

            /// Non-zero generation counter that prevents ABA aliasing after destruction.
            #[must_use]
            pub const fn generation(self) -> u32 {
                self.generation
            }

            /// Sentinel invalid handle (`generation == 0`) that never matches a live slot.
            #[must_use]
            pub const fn invalid() -> Self {
                Self {
                    index: 0,
                    generation: 0,
                }
            }
        }

        impl fmt::Debug for $name {
            fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
                write!(
                    f,
                    "{}({}:g{})",
                    stringify!($name),
                    self.index,
                    self.generation
                )
            }
        }
    };
}

define_handle!(
    BufferHandle,
    "buffer",
    "Generational handle to a GPU buffer owned by [`crate::GpuDevice`]."
);
define_handle!(
    TextureHandle,
    "texture",
    "Generational handle to a GPU texture owned by [`crate::GpuDevice`]."
);
define_handle!(
    SamplerHandle,
    "sampler",
    "Generational handle to a GPU sampler owned by [`crate::GpuDevice`]."
);
define_handle!(
    ShaderHandle,
    "shader",
    "Generational handle to a compiled WGSL shader module owned by [`crate::GpuDevice`]."
);
define_handle!(
    BindGroupLayoutHandle,
    "bind_group_layout",
    "Generational handle to a bind group layout owned by [`crate::GpuDevice`]."
);
define_handle!(
    BindGroupHandle,
    "bind_group",
    "Generational handle to a bind group owned by [`crate::GpuDevice`]."
);
define_handle!(
    RenderPipelineHandle,
    "render_pipeline",
    "Generational handle to a graphics render pipeline owned by [`crate::GpuDevice`]."
);
define_handle!(
    ComputePipelineHandle,
    "compute_pipeline",
    "Generational handle to a compute pipeline owned by [`crate::GpuDevice`]."
);

// Compile-time guard: handles are 8 bytes on every pointer width (32-bit wasm32 & 64-bit native).
const _: () = {
    assert!(std::mem::size_of::<BufferHandle>() == 8);
    assert!(std::mem::size_of::<TextureHandle>() == 8);
    assert!(std::mem::size_of::<SamplerHandle>() == 8);
    assert!(std::mem::size_of::<ShaderHandle>() == 8);
    assert!(std::mem::size_of::<BindGroupLayoutHandle>() == 8);
    assert!(std::mem::size_of::<BindGroupHandle>() == 8);
    assert!(std::mem::size_of::<RenderPipelineHandle>() == 8);
    assert!(std::mem::size_of::<ComputePipelineHandle>() == 8);
};

#[derive(Debug)]
struct SlotEntry<T> {
    generation: u32,
    value: Option<T>,
}

/// Generational resource pool keyed by fixed-width `(u32, u32)` handles.
#[derive(Debug)]
pub(crate) struct SlotMap<T> {
    kind: &'static str,
    entries: Vec<SlotEntry<T>>,
    free_list: Vec<u32>,
    live_count: u32,
    max_capacity: u32,
}

impl<T> SlotMap<T> {
    /// Default fixed-width slot ceiling (`u32::MAX - 1`).
    pub(crate) const DEFAULT_MAX_CAPACITY: u32 = u32::MAX - 1;

    pub(crate) fn new(kind: &'static str) -> Self {
        Self::with_max_capacity(kind, Self::DEFAULT_MAX_CAPACITY)
    }

    pub(crate) fn with_max_capacity(kind: &'static str, max_capacity: u32) -> Self {
        Self {
            kind,
            entries: Vec::new(),
            free_list: Vec::new(),
            live_count: 0,
            max_capacity,
        }
    }

    pub(crate) fn insert(&mut self, value: T) -> Result<(u32, u32), GpuError> {
        if let Some(index) = self.free_list.pop() {
            let slot_idx = usize::try_from(index).map_err(|_| GpuError::ArithmeticOverflow {
                context: "slot_map::insert_reuse",
            })?;
            let entry = &mut self.entries[slot_idx];
            debug_assert!(entry.value.is_none());
            entry.value = Some(value);
            self.live_count = self
                .live_count
                .checked_add(1)
                .ok_or(GpuError::PoolExhausted {
                    kind: self.kind,
                    capacity: self.max_capacity,
                })?;
            return Ok((index, entry.generation));
        }

        let current_len =
            u32::try_from(self.entries.len()).map_err(|_| GpuError::PoolExhausted {
                kind: self.kind,
                capacity: self.max_capacity,
            })?;
        if current_len >= self.max_capacity {
            return Err(GpuError::PoolExhausted {
                kind: self.kind,
                capacity: self.max_capacity,
            });
        }
        let generation = 1;
        self.entries.push(SlotEntry {
            generation,
            value: Some(value),
        });
        self.live_count = self
            .live_count
            .checked_add(1)
            .ok_or(GpuError::PoolExhausted {
                kind: self.kind,
                capacity: self.max_capacity,
            })?;
        Ok((current_len, generation))
    }

    pub(crate) fn get(&self, index: u32, generation: u32) -> Result<&T, GpuError> {
        if generation == 0 {
            return Err(GpuError::InvalidHandle {
                kind: self.kind,
                index,
                generation,
            });
        }
        let Ok(slot_idx) = usize::try_from(index) else {
            return Err(GpuError::InvalidHandle {
                kind: self.kind,
                index,
                generation,
            });
        };
        let Some(entry) = self.entries.get(slot_idx) else {
            return Err(GpuError::InvalidHandle {
                kind: self.kind,
                index,
                generation,
            });
        };
        if entry.generation != generation {
            return Err(GpuError::InvalidHandle {
                kind: self.kind,
                index,
                generation,
            });
        }
        entry.value.as_ref().ok_or(GpuError::InvalidHandle {
            kind: self.kind,
            index,
            generation,
        })
    }

    #[allow(dead_code)]
    pub(crate) fn get_mut(&mut self, index: u32, generation: u32) -> Result<&mut T, GpuError> {
        if generation == 0 {
            return Err(GpuError::InvalidHandle {
                kind: self.kind,
                index,
                generation,
            });
        }
        let Ok(slot_idx) = usize::try_from(index) else {
            return Err(GpuError::InvalidHandle {
                kind: self.kind,
                index,
                generation,
            });
        };
        let Some(entry) = self.entries.get_mut(slot_idx) else {
            return Err(GpuError::InvalidHandle {
                kind: self.kind,
                index,
                generation,
            });
        };
        if entry.generation != generation {
            return Err(GpuError::InvalidHandle {
                kind: self.kind,
                index,
                generation,
            });
        }
        entry.value.as_mut().ok_or(GpuError::InvalidHandle {
            kind: self.kind,
            index,
            generation,
        })
    }

    pub(crate) fn remove(&mut self, index: u32, generation: u32) -> Result<T, GpuError> {
        if generation == 0 {
            return Err(GpuError::InvalidHandle {
                kind: self.kind,
                index,
                generation,
            });
        }
        let Ok(slot_idx) = usize::try_from(index) else {
            return Err(GpuError::InvalidHandle {
                kind: self.kind,
                index,
                generation,
            });
        };
        let Some(entry) = self.entries.get_mut(slot_idx) else {
            return Err(GpuError::InvalidHandle {
                kind: self.kind,
                index,
                generation,
            });
        };
        if entry.generation != generation {
            return Err(GpuError::InvalidHandle {
                kind: self.kind,
                index,
                generation,
            });
        }
        let value = entry.value.take().ok_or(GpuError::InvalidHandle {
            kind: self.kind,
            index,
            generation,
        })?;
        self.live_count = self.live_count.saturating_sub(1);
        // Never wrap generation back to 1 (which could alias a long-lived stale handle).
        // If generation hits u32::MAX, retire this slot permanently.
        if let Some(next_gen) = entry.generation.checked_add(1) {
            entry.generation = next_gen;
            self.free_list.push(index);
        }
        Ok(value)
    }

    /// Replaces the stored value behind a live handle without changing its `(index, generation)`.
    /// Used by hot-reload and device-loss recovery so external handles remain stable.
    #[allow(dead_code)]
    pub(crate) fn replace(
        &mut self,
        index: u32,
        generation: u32,
        new_value: T,
    ) -> Result<T, GpuError> {
        let slot = self.get_mut(index, generation)?;
        Ok(std::mem::replace(slot, new_value))
    }

    /// Iterates live `(index, generation, &T)` entries in deterministic ascending index order.
    #[allow(dead_code)]
    pub(crate) fn iter_live(&self) -> impl Iterator<Item = (u32, u32, &T)> {
        self.entries.iter().enumerate().filter_map(|(idx, entry)| {
            let value = entry.value.as_ref()?;
            let index = u32::try_from(idx).ok()?;
            Some((index, entry.generation, value))
        })
    }

    pub(crate) fn live_count(&self) -> u32 {
        self.live_count
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn handle_reuse_invalidates_stale_generation() {
        let mut pool = SlotMap::new("buffer");
        let (idx1, gen1) = pool.insert("first").unwrap();
        assert_eq!((idx1, gen1), (0, 1));
        assert_eq!(pool.live_count(), 1);
        assert_eq!(pool.get(idx1, gen1).copied(), Ok("first"));

        assert_eq!(pool.remove(idx1, gen1), Ok("first"));
        assert_eq!(pool.live_count(), 0);
        assert!(matches!(
            pool.get(idx1, gen1),
            Err(GpuError::InvalidHandle {
                kind: "buffer",
                index: 0,
                generation: 1
            })
        ));
        // Double-remove returns InvalidHandle cleanly.
        assert!(matches!(
            pool.remove(idx1, gen1),
            Err(GpuError::InvalidHandle { .. })
        ));

        let (idx2, gen2) = pool.insert("second").unwrap();
        assert_eq!(idx2, 0);
        assert_eq!(gen2, 2);
        assert_eq!(pool.get(idx2, gen2).copied(), Ok("second"));
        // Stale handle pointing to the reused slot must still fail!
        assert!(matches!(
            pool.get(idx1, gen1),
            Err(GpuError::InvalidHandle {
                kind: "buffer",
                index: 0,
                generation: 1
            })
        ));
    }

    #[test]
    fn generation_exhaustion_retires_slot_instead_of_wrapping() {
        let mut pool = SlotMap::new("texture");
        let (idx, _) = pool.insert("v").unwrap();
        pool.entries[0].generation = u32::MAX;
        assert_eq!(pool.remove(idx, u32::MAX), Ok("v"));
        assert!(pool.free_list.is_empty());
        // Next insert takes slot 1 instead of wrapping slot 0.
        let (idx2, gen2) = pool.insert("w").unwrap();
        assert_eq!((idx2, gen2), (1, 1));
    }

    #[test]
    fn pool_capacity_limit_is_enforced() {
        let mut pool = SlotMap::with_max_capacity("sampler", 2);
        let _ = pool.insert(1u32).unwrap();
        let _ = pool.insert(2u32).unwrap();
        assert_eq!(
            pool.insert(3u32),
            Err(GpuError::PoolExhausted {
                kind: "sampler",
                capacity: 2
            })
        );
    }

    #[test]
    fn replace_preserves_stable_handle() {
        let mut pool = SlotMap::new("shader");
        let (idx, generation) = pool.insert("old").unwrap();
        assert_eq!(pool.replace(idx, generation, "new"), Ok("old"));
        assert_eq!(pool.get(idx, generation).copied(), Ok("new"));
    }

    #[test]
    fn invalid_sentinel_handle_never_resolves() {
        let mut pool = SlotMap::new("buffer");
        let _ = pool.insert(42u32).unwrap();
        let sentinel = BufferHandle::invalid();
        assert!(matches!(
            pool.get(sentinel.index(), sentinel.generation()),
            Err(GpuError::InvalidHandle { generation: 0, .. })
        ));
    }
}
