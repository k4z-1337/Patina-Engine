//! The scene-size resource cache (camera ADR-0009 §10).
//!
//! A zoom step renders a smaller scene, so the resources sized by the scene would be
//! reallocated on every step and again on the way back. The renderer keeps them for up to
//! [`SCENE_SLOTS`] scene sizes instead: slot 0 is the unzoomed (base) size and slots 1 to 3 hold
//! zoom sizes of the current base size. [`PerSlot`] caches resources by scene generation.
//! With `mesh3d`, grade, bloom and resolve share a fifth, output-sized slot for native 3D.
//! A zoom step can evict a scene target without evicting those native resources.
//!
//! Policy:
//! - A frame at the base size uses slot 0, which behaves exactly as the single scene target
//!   did before the cache: it is reallocated when the base size changes.
//! - A change of the base size (a resize, or `Expand` growing the view) evicts every slot, so a
//!   game that resizes and never zooms holds no stale texture set.
//! - A zoom size reuses its slot, or takes a free zoom slot, or replaces the least recently used
//!   zoom slot.

use glam::UVec2;

use crate::scene_target::SceneTarget;

/// Scene sizes kept at once: the base size and three zoom sizes (4K at density 1 stepped
/// through `S' = 7, 8, 9` uses all four).
pub(crate) const SCENE_SLOTS: usize = 4;

/// The slot a frame renders into: its index (0 = the base size) and its id, the generation of
/// its scene target (process-wide unique, so a reallocated slot never matches an old tag).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct SlotRef {
    pub index: usize,
    pub id: u64,
}

/// Bit `i` set: the resources of slot `i` were dropped this frame.
pub(crate) type SlotMask = u8;

/// One optional entry per scene slot, plus the native output slot with `mesh3d`.
#[derive(Debug)]
pub(crate) struct PerSlot<T>([Option<T>; EFFECT_SLOTS]);

impl<T> Default for PerSlot<T> {
    fn default() -> Self {
        Self(std::array::from_fn(|_| None))
    }
}

impl<T> PerSlot<T> {
    pub(crate) fn get(&self, index: usize) -> Option<&T> {
        self.0.get(index).and_then(Option::as_ref)
    }

    pub(crate) fn get_mut(&mut self, index: usize) -> Option<&mut T> {
        self.0.get_mut(index).and_then(Option::as_mut)
    }

    /// Stores `value` in slot `index` (dropping what was there) and returns it.
    pub(crate) fn set(&mut self, index: usize, value: T) -> &mut T {
        self.0[index.min(EFFECT_SLOTS - 1)].insert(value)
    }

    /// Drops every entry for which `keep` is false.
    pub(crate) fn retain(&mut self, keep: impl Fn(&T) -> bool) {
        for entry in &mut self.0 {
            if entry.as_ref().is_some_and(|e| !keep(e)) {
                *entry = None;
            }
        }
    }

    /// Drops the entries of every slot in `mask`.
    pub(crate) fn evict(&mut self, mask: SlotMask) {
        for (i, entry) in self.0.iter_mut().enumerate() {
            if mask & (1 << i) != 0 {
                *entry = None;
            }
        }
    }

    #[cfg(feature = "mesh3d")]
    pub(crate) fn iter(&self) -> impl Iterator<Item = &T> {
        self.0.iter().flatten()
    }

    pub(crate) fn iter_mut(&mut self) -> impl Iterator<Item = &mut T> {
        self.0.iter_mut().filter_map(Option::as_mut)
    }
}

#[derive(Debug)]
struct Slot {
    target: SceneTarget,
    last_used: u64,
}

/// The scene targets, one per cached scene size (see the module docs).
#[derive(Debug)]
pub(crate) struct SceneCache {
    slots: [Option<Slot>; SCENE_SLOTS],
    base: UVec2,
    current: usize,
    clock: u64,
    allocations: u64,
}

impl SceneCache {
    /// A cache whose slot 0 holds a scene target of the base size `base`.
    pub(crate) fn new(device: &wgpu::Device, base: UVec2) -> Self {
        let base = base.max(UVec2::ONE);
        let mut slots: [Option<Slot>; SCENE_SLOTS] = std::array::from_fn(|_| None);
        slots[0] = Some(Slot {
            target: SceneTarget::new(device, base),
            last_used: 0,
        });
        Self {
            slots,
            base,
            current: 0,
            clock: 0,
            allocations: 1,
        }
    }

    /// Selects, allocating on a first visit, the slot of a frame whose unzoomed scene size is
    /// `base` and whose drawn scene size is `size`. Returns the slot and the mask of slots
    /// whose scene targets were dropped (the passes drop their entries for them too).
    pub(crate) fn select(
        &mut self,
        device: &wgpu::Device,
        base: UVec2,
        size: UVec2,
    ) -> (SlotRef, SlotMask) {
        let (base, size) = (base.max(UVec2::ONE), size.max(UVec2::ONE));
        let mut evicted: SlotMask = 0;
        self.clock += 1;
        if base != self.base {
            for (i, slot) in self.slots.iter_mut().enumerate() {
                if slot.take().is_some() {
                    evicted |= 1 << i;
                }
            }
            self.base = base;
        }
        let index = if size == base {
            0
        } else if let Some(i) = (1..SCENE_SLOTS).find(|&i| {
            self.slots[i]
                .as_ref()
                .is_some_and(|s| s.target.logical_size() == size)
        }) {
            i
        } else {
            let free = (1..SCENE_SLOTS).find(|&i| self.slots[i].is_none());
            let i = free.unwrap_or_else(|| {
                (1..SCENE_SLOTS)
                    .min_by_key(|&i| self.slots[i].as_ref().map_or(0, |s| s.last_used))
                    .unwrap_or(1)
            });
            if self.slots[i].take().is_some() {
                evicted |= 1 << i;
            }
            i
        };
        let allocations = &mut self.allocations;
        let slot = self.slots[index].get_or_insert_with(|| {
            *allocations += 1;
            Slot {
                target: SceneTarget::new(device, size),
                last_used: 0,
            }
        });
        slot.last_used = self.clock;
        self.current = index;
        let id = slot.target.generation();
        (SlotRef { index, id }, evicted)
    }

    /// The scene target of the last selected slot (slot 0 before the first frame).
    pub(crate) fn current(&self) -> &SceneTarget {
        self.get(self.current)
    }

    /// The scene target of slot `index`; the last selected slot when `index` is empty.
    fn get(&self, index: usize) -> &SceneTarget {
        match self.slots.get(index).and_then(Option::as_ref) {
            Some(slot) => &slot.target,
            // `select` always fills the slot it selects, and `new` fills slot 0, so the
            // current slot is never empty.
            None => self
                .slots
                .iter()
                .flatten()
                .next()
                .map(|s| &s.target)
                .expect("the scene cache always holds the current slot"),
        }
    }

    /// The scene size held by each slot.
    pub(crate) fn sizes(&self) -> [Option<UVec2>; SCENE_SLOTS] {
        std::array::from_fn(|i| self.slots[i].as_ref().map(|s| s.target.logical_size()))
    }

    /// The id (scene target generation) of every allocated slot.
    pub(crate) fn live_ids(&self) -> [Option<u64>; SCENE_SLOTS] {
        std::array::from_fn(|i| self.slots[i].as_ref().map(|s| s.target.generation()))
    }

    /// The index of the last selected slot.
    pub(crate) fn current_index(&self) -> usize {
        self.current
    }

    /// Scene targets created so far (slot allocations).
    pub(crate) fn allocations(&self) -> u64 {
        self.allocations
    }
}

// Native grade, bloom and resolve follow the output, independent of the scene
// LRU. The extra entry never owns a scene target. Grade checks its dimensions
// and bloom replaces the sentinel id with the actual post generation.
const EFFECT_SLOTS: usize = if cfg!(feature = "mesh3d") {
    SCENE_SLOTS + 1
} else {
    SCENE_SLOTS
};
#[cfg(feature = "mesh3d")]
pub(crate) const NATIVE_OUTPUT: SlotRef = SlotRef {
    index: SCENE_SLOTS,
    id: 0,
};
