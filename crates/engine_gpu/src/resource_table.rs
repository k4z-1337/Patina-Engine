//! Logical texture resource table with three physical lowerings, reserved error slot 0,
//! deferred slot retirement, and hot texture replacement behind stable handles.
//!
//! Per the lean graphics plan (§5.6), a caller's [`TextureSlotHandle`] is **never** a raw
//! shader index. Internally, [`TextureTable`] lowers the exact same logical operations to:
//! - [`ResourceTableMode::CompatBatched`] (`Tier0WebGl2Compat`): per-slot cached bind groups
//!   using `@binding(0) texture_2d<f32>` + `@binding(1) sampler`.
//! - [`ResourceTableMode::WebGpuBounded`] (`Tier1WebGpuCore`/`Tier2WebGpuEnhanced`): bounded
//!   bind groups with deferred slot retirement.
//! - [`ResourceTableMode::NativeBindingArray`] (`Tier3NativeModern`): one table-wide
//!   `binding_array<texture_2d<f32>, N>` bind group with empty/retired slots filled by the
//!   reserved error texture at slot `0`.

use std::collections::VecDeque;
use std::fmt;

use serde::{Deserialize, Serialize};

use crate::capabilities::ResourceTableMode;
use crate::device::GpuDevice;
use crate::error::GpuError;
use crate::handle::{BindGroupHandle, BindGroupLayoutHandle, SamplerHandle, TextureHandle};
use crate::types::{
    AddressMode, BindGroupDesc, BindGroupEntry, BindGroupLayoutDesc, BindGroupLayoutEntry,
    BindingKind, BindingResource, FilterMode, SamplerDesc, ShaderStages, TextureDesc,
    TextureFormat, TextureUsage,
};

/// Generational 8-byte handle to a logical texture slot inside a [`TextureTable`].
///
/// Explicitly **not** a shader binding index; use [`TextureTable::resolve`] to obtain the
/// active bind group and physical shader index for the current lowering.
#[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
pub struct TextureSlotHandle {
    index: u32,
    generation: u32,
}

impl TextureSlotHandle {
    /// Fixed-width logical slot index.
    #[must_use]
    pub const fn index(self) -> u32 {
        self.index
    }

    /// Non-zero generation counter preventing stale-slot aliasing.
    #[must_use]
    pub const fn generation(self) -> u32 {
        self.generation
    }

    /// Sentinel invalid handle (`generation == 0`).
    #[must_use]
    pub const fn invalid() -> Self {
        Self {
            index: 0,
            generation: 0,
        }
    }
}

impl fmt::Debug for TextureSlotHandle {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "TextureSlotHandle({}:g{})", self.index, self.generation)
    }
}

const _: () = {
    assert!(std::mem::size_of::<TextureSlotHandle>() == 8);
};

/// Hard policy ceiling on [`TextureTableDesc::max_slots`] across all [`ResourceTableMode`] lowerings
/// (`4,096` slots), preventing unbounded multi-GiB slot/free-list allocations from untrusted inputs.
pub const MAX_TEXTURE_TABLE_SLOTS: u32 = 4_096;

#[derive(Deserialize)]
struct TextureTableDescWire {
    label: String,
    max_slots: u32,
    retirement_frames: u32,
    force_mode: Option<ResourceTableMode>,
    filter: FilterMode,
    address_mode: AddressMode,
}

impl TryFrom<TextureTableDescWire> for TextureTableDesc {
    type Error = String;

    fn try_from(wire: TextureTableDescWire) -> Result<Self, Self::Error> {
        if wire.max_slots < 2 {
            return Err(format!(
                "TextureTableDesc.max_slots must be >= 2, got {}",
                wire.max_slots
            ));
        }
        if wire.max_slots > MAX_TEXTURE_TABLE_SLOTS {
            return Err(format!(
                "TextureTableDesc.max_slots {} exceeds MAX_TEXTURE_TABLE_SLOTS ({MAX_TEXTURE_TABLE_SLOTS})",
                wire.max_slots
            ));
        }
        Ok(Self {
            label: wire.label,
            max_slots: wire.max_slots,
            retirement_frames: wire.retirement_frames,
            force_mode: wire.force_mode,
            filter: wire.filter,
            address_mode: wire.address_mode,
        })
    }
}

/// Descriptor for creating a [`TextureTable`].
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(try_from = "TextureTableDescWire")]
pub struct TextureTableDesc {
    /// Debug label prefix.
    pub label: String,
    /// Total slot capacity including reserved error slot `0` (must be `2..=MAX_TEXTURE_TABLE_SLOTS`).
    pub max_slots: u32,
    /// Number of [`TextureTable::begin_frame`] advances before a removed physical slot is
    /// eligible for reuse (prevents racing in-flight GPU work).
    pub retirement_frames: u32,
    /// Optional explicit lowering override (for testing fallback modes on modern adapters).
    /// When `None`, uses `gpu.capabilities().resource_table_mode`.
    pub force_mode: Option<ResourceTableMode>,
    /// Min/mag filter mode for the table's default sampler (default `Nearest` for crisp 2D).
    pub filter: FilterMode,
    /// UV wrap/clamp address mode for the table's default sampler (default `ClampToEdge`).
    pub address_mode: AddressMode,
}

impl Default for TextureTableDesc {
    fn default() -> Self {
        Self {
            label: "engine_gpu_texture_table".to_owned(),
            max_slots: 64,
            retirement_frames: 2,
            force_mode: None,
            filter: FilterMode::Nearest,
            address_mode: AddressMode::ClampToEdge,
        }
    }
}

/// Fixed-width (`u32`, zero `usize`) slot occupancy telemetry for a [`TextureTable`].
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct TextureTableStats {
    /// Debug label of the texture table.
    pub label: String,
    /// Active lowering mode (`CompatBatched`, `WebGpuBounded`, or `NativeBindingArray`).
    pub mode: ResourceTableMode,
    /// Total configured slots (`>= 2`, including reserved error slot `0`).
    pub max_slots: u32,
    /// User-allocated live texture slots (`0..max_slots - 1`).
    pub live_slots: u32,
    /// Removed slots currently waiting for their retirement window before reuse.
    pub pending_retirements: u32,
    /// Immediately allocatable free user slots.
    pub free_slots: u32,
}

/// Physical binding information resolved for a logical slot on the active lowering.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ResolvedTextureBinding {
    /// Bind group to bind at the texture-table `@group` slot.
    pub bind_group: BindGroupHandle,
    /// Shader index inside the binding array (`0` for single-texture bind groups, `0..max_slots`
    /// for [`ResourceTableMode::NativeBindingArray`]).
    pub shader_index: u32,
    /// Active lowering mode.
    pub mode: ResourceTableMode,
}

#[derive(Debug, Clone)]
struct SlotRecord {
    generation: u32,
    texture: Option<TextureHandle>,
    /// Per-slot cached bind group used by `CompatBatched` and `WebGpuBounded`.
    bind_group: Option<BindGroupHandle>,
    dirty: bool,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct RetiredSlot {
    index: u32,
    reclaim_at_frame: u64,
}

/// Logical texture table abstracting over `CompatBatched`, `WebGpuBounded`, and
/// `NativeBindingArray` lowerings.
#[derive(Debug)]
pub struct TextureTable {
    label: String,
    mode: ResourceTableMode,
    max_slots: u32,
    retirement_frames: u64,
    frame_index: u64,
    layout: BindGroupLayoutHandle,
    default_sampler: SamplerHandle,
    error_texture: TextureHandle,
    /// Shared binding-array bind group (used only in `NativeBindingArray` mode).
    array_bind_group: Option<BindGroupHandle>,
    array_dirty: bool,
    slots: Vec<SlotRecord>,
    free_list: Vec<u32>,
    retired_queue: VecDeque<RetiredSlot>,
    retired_bind_groups: VecDeque<(BindGroupHandle, u64)>,
    live_user_slots: u32,
    recovery_epoch: u32,
}

/// Deterministic 2×2 magenta/black error checkerboard texels (`Rgba8Unorm`).
pub const ERROR_TEXTURE_RGBA8: [u8; 16] = [
    255, 0, 255, 255, // (0,0) magenta
    0, 0, 0, 255, // (1,0) black
    0, 0, 0, 255, // (0,1) black
    255, 0, 255, 255, // (1,1) magenta
];

impl TextureTable {
    /// Creates a new logical texture table on `gpu`, reserving slot `0` for the built-in
    /// magenta/black error texture.
    pub fn new(gpu: &mut GpuDevice, desc: &TextureTableDesc) -> Result<Self, GpuError> {
        if desc.max_slots < 2 {
            return Err(GpuError::InvalidDescriptor {
                field: "TextureTableDesc.max_slots",
                detail: format!(
                    "texture table `{}` max_slots must be >= 2 (slot 0 is reserved for error texture), got {}",
                    desc.label, desc.max_slots
                ),
            });
        }
        if desc.max_slots > MAX_TEXTURE_TABLE_SLOTS {
            return Err(GpuError::SizeOutOfBounds {
                label: format!("{}.max_slots", desc.label),
                requested: u64::from(desc.max_slots),
                limit: u64::from(MAX_TEXTURE_TABLE_SLOTS),
            });
        }

        let mode = desc
            .force_mode
            .unwrap_or(gpu.capabilities().resource_table_mode);
        if mode == ResourceTableMode::NativeBindingArray {
            if !gpu.capabilities().has_texture_binding_arrays {
                return Err(GpuError::UnsupportedCapability {
                    capability: "texture_binding_arrays",
                    active_tier: gpu.capabilities().tier,
                    fix_hint: "use ResourceTableMode::WebGpuBounded or ResourceTableMode::CompatBatched",
                });
            }
            if desc.max_slots > gpu.capabilities().max_binding_array_elements {
                return Err(GpuError::SizeOutOfBounds {
                    label: format!("{}.max_slots", desc.label),
                    requested: u64::from(desc.max_slots),
                    limit: u64::from(gpu.capabilities().max_binding_array_elements),
                });
            }
        }

        let capacity_usize =
            usize::try_from(desc.max_slots).map_err(|_| GpuError::ArithmeticOverflow {
                context: "TextureTable::new::capacity_usize",
            })?;

        let error_texture = gpu.create_texture(&TextureDesc {
            label: format!("{}_error_slot0", desc.label),
            width: 2,
            height: 2,
            format: TextureFormat::Rgba8Unorm,
            usage: TextureUsage::SAMPLED | TextureUsage::COPY_DST | TextureUsage::COPY_SRC,
            ..TextureDesc::default()
        })?;
        if let Err(err) = gpu.write_texture_2d(error_texture, &ERROR_TEXTURE_RGBA8) {
            let _ = gpu.destroy_texture(error_texture);
            return Err(err);
        }

        let default_sampler = match gpu.create_sampler(&SamplerDesc {
            label: format!("{}_default_sampler", desc.label),
            min_filter: desc.filter,
            mag_filter: desc.filter,
            mipmap_filter: desc.filter,
            address_u: desc.address_mode,
            address_v: desc.address_mode,
            address_w: desc.address_mode,
            ..SamplerDesc::default()
        }) {
            Ok(s) => s,
            Err(err) => {
                let _ = gpu.destroy_texture(error_texture);
                return Err(err);
            }
        };

        let layout = match gpu.create_bind_group_layout(&BindGroupLayoutDesc {
            label: format!("{}_bgl", desc.label),
            entries: vec![
                BindGroupLayoutEntry {
                    binding: 0,
                    visibility: ShaderStages::FRAGMENT,
                    kind: BindingKind::Texture2d,
                    array_count: (mode == ResourceTableMode::NativeBindingArray)
                        .then_some(desc.max_slots),
                },
                BindGroupLayoutEntry {
                    binding: 1,
                    visibility: ShaderStages::FRAGMENT,
                    kind: BindingKind::Sampler,
                    array_count: None,
                },
            ],
        }) {
            Ok(l) => l,
            Err(err) => {
                let _ = gpu.destroy_sampler(default_sampler);
                let _ = gpu.destroy_texture(error_texture);
                return Err(err);
            }
        };

        let mut slots = Vec::with_capacity(capacity_usize);
        // Slot 0: permanently reserved for built-in error texture.
        slots.push(SlotRecord {
            generation: 1,
            texture: Some(error_texture),
            bind_group: None,
            dirty: true,
        });
        for _ in 1..desc.max_slots {
            slots.push(SlotRecord {
                generation: 1,
                texture: None,
                bind_group: None,
                dirty: false,
            });
        }
        // Push user slots in reverse so first insert gets deterministic slot index 1, then 2, ...
        let mut free_list = Vec::with_capacity(capacity_usize.saturating_sub(1));
        for idx in (1..desc.max_slots).rev() {
            free_list.push(idx);
        }

        let mut table = Self {
            label: desc.label.clone(),
            mode,
            max_slots: desc.max_slots,
            retirement_frames: u64::from(desc.retirement_frames),
            frame_index: 0,
            layout,
            default_sampler,
            error_texture,
            array_bind_group: None,
            array_dirty: true,
            slots,
            free_list,
            retired_queue: VecDeque::new(),
            retired_bind_groups: VecDeque::new(),
            live_user_slots: 0,
            recovery_epoch: gpu.recovery_epoch(),
        };
        if let Err(err) = table.flush(gpu) {
            let _ = table.destroy(gpu);
            return Err(err);
        }
        Ok(table)
    }

    /// Active physical lowering mode for this table.
    #[must_use]
    pub const fn mode(&self) -> ResourceTableMode {
        self.mode
    }

    /// Bind group layout matching this table's active physical lowering.
    #[must_use]
    pub const fn bind_group_layout(&self) -> BindGroupLayoutHandle {
        self.layout
    }

    /// Handle to the reserved error texture in slot `0`.
    #[must_use]
    pub const fn error_texture(&self) -> TextureHandle {
        self.error_texture
    }

    /// Total capacity including reserved slot `0`.
    #[must_use]
    pub const fn max_slots(&self) -> u32 {
        self.max_slots
    }

    /// Number of currently live caller-inserted textures (excluding reserved slot `0`).
    #[must_use]
    pub const fn live_count(&self) -> u32 {
        self.live_user_slots
    }

    /// Number of removed slots still waiting in the deferred retirement queue.
    #[must_use]
    pub fn pending_retired_count(&self) -> u32 {
        u32::try_from(self.retired_queue.len()).unwrap_or(u32::MAX)
    }

    /// Inserts a texture into a free user slot (`1..max_slots`) and returns a stable
    /// generational [`TextureSlotHandle`].
    pub fn insert(
        &mut self,
        gpu: &mut GpuDevice,
        texture: TextureHandle,
    ) -> Result<TextureSlotHandle, GpuError> {
        if gpu.is_device_lost() {
            return Err(GpuError::DeviceLost {
                detail: format!(
                    "texture table `{}` insert refused on lost device",
                    self.label
                ),
            });
        }
        let Some(index) = self.free_list.pop() else {
            return Err(GpuError::PoolExhausted {
                kind: "texture_table",
                capacity: self.max_slots.saturating_sub(1),
            });
        };
        let Ok(slot_usize) = usize::try_from(index) else {
            self.free_list.push(index);
            return Err(GpuError::ArithmeticOverflow {
                context: "TextureTable::insert",
            });
        };
        let prev_array_dirty = self.array_dirty;
        let generation = {
            let slot = &mut self.slots[slot_usize];
            slot.texture = Some(texture);
            slot.dirty = true;
            slot.generation
        };
        self.live_user_slots = self.live_user_slots.saturating_add(1);
        self.array_dirty = true;
        if let Err(err) = self.flush(gpu) {
            self.slots[slot_usize].texture = None;
            self.slots[slot_usize].dirty = false;
            self.live_user_slots = self.live_user_slots.saturating_sub(1);
            self.array_dirty = prev_array_dirty;
            self.free_list.push(index);
            return Err(err);
        }
        Ok(TextureSlotHandle { index, generation })
    }

    /// Hot-replaces the GPU texture behind an existing live [`TextureSlotHandle`] without
    /// changing its handle identity.
    pub fn replace(
        &mut self,
        gpu: &mut GpuDevice,
        handle: TextureSlotHandle,
        new_texture: TextureHandle,
    ) -> Result<(), GpuError> {
        if gpu.is_device_lost() {
            return Err(GpuError::DeviceLost {
                detail: format!(
                    "texture table `{}` replace refused on lost device",
                    self.label
                ),
            });
        }
        let prev_array_dirty = self.array_dirty;
        let (prev_texture, prev_dirty) = {
            let slot = self.validate_user_slot_mut(handle)?;
            let prev = (slot.texture, slot.dirty);
            slot.texture = Some(new_texture);
            slot.dirty = true;
            prev
        };
        self.array_dirty = true;
        if let Err(err) = self.flush(gpu) {
            if let Ok(slot) = self.validate_user_slot_mut(handle) {
                slot.texture = prev_texture;
                slot.dirty = prev_dirty;
            }
            self.array_dirty = prev_array_dirty;
            return Err(err);
        }
        Ok(())
    }

    /// Removes a texture slot, bumps its generation immediately (invalidating stale handles),
    /// points the physical slot at the reserved error texture, and schedules the slot for
    /// deferred reuse after `retirement_frames` calls to [`Self::begin_frame`].
    pub fn remove(
        &mut self,
        gpu: &mut GpuDevice,
        handle: TextureSlotHandle,
    ) -> Result<(), GpuError> {
        if gpu.is_device_lost() {
            return Err(GpuError::DeviceLost {
                detail: format!(
                    "texture table `{}` remove refused on lost device",
                    self.label
                ),
            });
        }
        let reclaim_at = self.frame_index.saturating_add(self.retirement_frames);
        let (old_bg, should_retire) = {
            let slot = self.validate_user_slot_mut(handle)?;
            slot.texture = None;
            slot.dirty = false;
            let should_retire = if let Some(next_gen) = slot.generation.checked_add(1) {
                slot.generation = next_gen;
                true
            } else {
                false
            };
            (slot.bind_group.take(), should_retire)
        };
        if should_retire {
            if self.retirement_frames == 0 {
                self.free_list.push(handle.index);
            } else {
                self.retired_queue.push_back(RetiredSlot {
                    index: handle.index,
                    reclaim_at_frame: reclaim_at,
                });
            }
        }
        if let Some(bg) = old_bg {
            self.retire_or_destroy_bind_group(gpu, bg);
        }
        self.live_user_slots = self.live_user_slots.saturating_sub(1);
        self.array_dirty = true;
        self.flush(gpu)
    }

    fn retire_or_destroy_bind_group(&mut self, gpu: &mut GpuDevice, bg: BindGroupHandle) {
        if self.retirement_frames == 0 {
            let _ = gpu.destroy_bind_group(bg);
        } else {
            self.retired_bind_groups
                .push_back((bg, self.frame_index.saturating_add(self.retirement_frames)));
        }
    }

    /// Advances the frame counter, reclaims retired slots whose frame delay has elapsed,
    /// and rebuilds any dirty physical bind groups.
    pub fn begin_frame(&mut self, gpu: &mut GpuDevice) -> Result<u32, GpuError> {
        self.frame_index = self.frame_index.saturating_add(1);
        while let Some(&(bg, reclaim_at)) = self.retired_bind_groups.front() {
            if reclaim_at <= self.frame_index {
                self.retired_bind_groups.pop_front();
                let _ = gpu.destroy_bind_group(bg);
            } else {
                break;
            }
        }
        let mut reclaimed = 0u32;
        while let Some(&front) = self.retired_queue.front() {
            if front.reclaim_at_frame <= self.frame_index {
                self.retired_queue.pop_front();
                self.free_list.push(front.index);
                reclaimed = reclaimed.saturating_add(1);
            } else {
                break;
            }
        }
        self.flush(gpu)?;
        Ok(reclaimed)
    }

    /// Resolves a live [`TextureSlotHandle`] into the concrete bind group and shader index
    /// for the active physical lowering. Returns [`GpuError::InvalidHandle`] if stale.
    pub fn resolve(&self, handle: TextureSlotHandle) -> Result<ResolvedTextureBinding, GpuError> {
        let slot = self.validate_user_slot(handle)?;
        match self.mode {
            ResourceTableMode::CompatBatched | ResourceTableMode::WebGpuBounded => {
                let bind_group = slot.bind_group.ok_or(GpuError::InvalidHandle {
                    kind: "texture_table_slot",
                    index: handle.index,
                    generation: handle.generation,
                })?;
                Ok(ResolvedTextureBinding {
                    bind_group,
                    shader_index: 0,
                    mode: self.mode,
                })
            }
            ResourceTableMode::NativeBindingArray => {
                let bind_group = self.array_bind_group.ok_or(GpuError::InvalidHandle {
                    kind: "texture_table_array",
                    index: handle.index,
                    generation: handle.generation,
                })?;
                Ok(ResolvedTextureBinding {
                    bind_group,
                    shader_index: handle.index,
                    mode: self.mode,
                })
            }
        }
    }

    /// Resolves a handle or falls back safely to reserved error slot `0` if stale/missing.
    #[must_use]
    pub fn resolve_or_error(&self, handle: TextureSlotHandle) -> ResolvedTextureBinding {
        self.resolve(handle)
            .unwrap_or_else(|_| self.error_binding())
    }

    /// Returns the physical [`TextureHandle`] stored in `handle`, or reserved slot `0`'s
    /// built-in error checkerboard texture if `handle` is stale or invalid.
    #[must_use]
    pub fn texture_or_error(&self, handle: TextureSlotHandle) -> TextureHandle {
        self.validate_user_slot(handle)
            .ok()
            .and_then(|slot| slot.texture)
            .unwrap_or(self.error_texture)
    }

    /// Returns the table's default sampler handle.
    #[must_use]
    pub const fn default_sampler(&self) -> SamplerHandle {
        self.default_sampler
    }

    /// Binding for the built-in magenta/black error texture at reserved slot `0`.
    #[must_use]
    pub fn error_binding(&self) -> ResolvedTextureBinding {
        match self.mode {
            ResourceTableMode::CompatBatched | ResourceTableMode::WebGpuBounded => {
                ResolvedTextureBinding {
                    bind_group: self.slots[0]
                        .bind_group
                        .expect("slot 0 error bind group initialized"),
                    shader_index: 0,
                    mode: self.mode,
                }
            }
            ResourceTableMode::NativeBindingArray => ResolvedTextureBinding {
                bind_group: self
                    .array_bind_group
                    .expect("binding-array bind group initialized"),
                shader_index: 0,
                mode: self.mode,
            },
        }
    }

    fn flush(&mut self, gpu: &mut GpuDevice) -> Result<(), GpuError> {
        let cur_epoch = gpu.recovery_epoch();
        if cur_epoch != self.recovery_epoch {
            gpu.write_texture_2d(self.error_texture, &ERROR_TEXTURE_RGBA8)?;
            self.recovery_epoch = cur_epoch;
            if let Some(slot0) = self.slots.first_mut() {
                slot0.dirty = true;
            }
            self.array_dirty = true;
        }
        self.retired_bind_groups
            .retain(|&(bg, _)| gpu.is_bind_group_alive(bg));
        let mut superseded_bgs: Vec<BindGroupHandle> = Vec::new();
        let mode = self.mode;
        let label = self.label.clone();
        let layout = self.layout;
        let default_sampler = self.default_sampler;
        let error_texture = self.error_texture;

        let flush_res: Result<(), GpuError> = (|| {
            match mode {
                ResourceTableMode::CompatBatched | ResourceTableMode::WebGpuBounded => {
                    for (idx, slot) in self.slots.iter_mut().enumerate() {
                        let is_active_slot = idx == 0 || slot.texture.is_some();
                        if !is_active_slot {
                            slot.dirty = false;
                            continue;
                        }
                        let tex_dead = !slot.dirty
                            && slot
                                .texture
                                .is_some_and(|th| gpu.texture_format(th).is_err());
                        if tex_dead {
                            slot.texture = Some(error_texture);
                        }
                        let bg_dead = slot
                            .bind_group
                            .is_none_or(|bg| !gpu.is_bind_group_alive(bg));
                        if !slot.dirty && !tex_dead && !bg_dead {
                            continue;
                        }
                        let Some(tex) = slot.texture else {
                            slot.dirty = false;
                            continue;
                        };
                        let new_bg = gpu.create_bind_group(&BindGroupDesc {
                            label: format!("{label}_slot{idx}"),
                            layout,
                            entries: vec![
                                BindGroupEntry {
                                    binding: 0,
                                    resource: BindingResource::Texture(tex),
                                },
                                BindGroupEntry {
                                    binding: 1,
                                    resource: BindingResource::Sampler(default_sampler),
                                },
                            ],
                        })?;
                        if let Some(old_bg) = slot.bind_group.replace(new_bg)
                            && gpu.is_bind_group_alive(old_bg)
                        {
                            superseded_bgs.push(old_bg);
                        }
                        slot.dirty = false;
                    }
                }
                ResourceTableMode::NativeBindingArray => {
                    let any_dead_tex = self.slots.iter().any(|s| {
                        !s.dirty && s.texture.is_some_and(|th| gpu.texture_format(th).is_err())
                    });
                    let bg_dead = self
                        .array_bind_group
                        .is_none_or(|bg| !gpu.is_bind_group_alive(bg));
                    if !self.array_dirty && !any_dead_tex && !bg_dead {
                        return Ok(());
                    }
                    let mut handles = Vec::with_capacity(self.slots.len());
                    for s in &mut self.slots {
                        if !s.dirty
                            && let Some(th) = s.texture
                            && gpu.texture_format(th).is_err()
                        {
                            s.texture = Some(error_texture);
                        }
                        let th = if s.dirty {
                            s.texture.unwrap_or(error_texture)
                        } else {
                            s.texture
                                .filter(|&h| gpu.texture_format(h).is_ok())
                                .unwrap_or(error_texture)
                        };
                        handles.push(th);
                    }
                    let new_bg = gpu.create_bind_group(&BindGroupDesc {
                        label: format!("{label}_array_bg"),
                        layout,
                        entries: vec![
                            BindGroupEntry {
                                binding: 0,
                                resource: BindingResource::TextureArray(handles),
                            },
                            BindGroupEntry {
                                binding: 1,
                                resource: BindingResource::Sampler(default_sampler),
                            },
                        ],
                    })?;
                    if let Some(old_bg) = self.array_bind_group.replace(new_bg)
                        && gpu.is_bind_group_alive(old_bg)
                    {
                        superseded_bgs.push(old_bg);
                    }
                    for slot in &mut self.slots {
                        slot.dirty = false;
                    }
                    self.array_dirty = false;
                }
            }
            Ok(())
        })();

        for old_bg in superseded_bgs {
            self.retire_or_destroy_bind_group(gpu, old_bg);
        }
        flush_res
    }

    /// Captures a fixed-width [`TextureTableStats`] occupancy snapshot (`u32`, zero `usize`).
    #[must_use]
    pub fn occupancy_stats(&self) -> TextureTableStats {
        let pending = u32::try_from(self.retired_queue.len()).unwrap_or(u32::MAX);
        let free = u32::try_from(self.free_list.len()).unwrap_or(u32::MAX);
        TextureTableStats {
            label: self.label.clone(),
            mode: self.mode,
            max_slots: self.max_slots,
            live_slots: self.live_user_slots,
            pending_retirements: pending,
            free_slots: free,
        }
    }

    /// Destroys all GPU bind groups, layout, default sampler, and the built-in error texture
    /// owned by this table (caller-inserted user textures remain owned by the caller).
    pub fn destroy(mut self, gpu: &mut GpuDevice) -> Result<(), GpuError> {
        let mut first_err: Option<GpuError> = None;
        let mut record = |res: Result<(), GpuError>| {
            if let Err(err) = res
                && first_err.is_none()
            {
                first_err = Some(err);
            }
        };
        let mut destroy_bg_if_alive = |gpu: &mut GpuDevice, bg: BindGroupHandle| {
            if gpu.is_bind_group_alive(bg) {
                record(gpu.destroy_bind_group(bg));
            }
        };
        for (bg, _) in self.retired_bind_groups.drain(..) {
            destroy_bg_if_alive(gpu, bg);
        }
        if let Some(bg) = self.array_bind_group.take() {
            destroy_bg_if_alive(gpu, bg);
        }
        for slot in &mut self.slots {
            if let Some(bg) = slot.bind_group.take() {
                destroy_bg_if_alive(gpu, bg);
            }
        }
        record(gpu.destroy_bind_group_layout(self.layout));
        record(gpu.destroy_sampler(self.default_sampler));
        record(gpu.destroy_texture(self.error_texture));
        match first_err {
            Some(err) => Err(err),
            None => Ok(()),
        }
    }

    fn validate_user_slot(&self, handle: TextureSlotHandle) -> Result<&SlotRecord, GpuError> {
        if handle.index == 0 || handle.generation == 0 {
            return Err(GpuError::InvalidHandle {
                kind: "texture_table_slot",
                index: handle.index,
                generation: handle.generation,
            });
        }
        let Ok(idx) = usize::try_from(handle.index) else {
            return Err(GpuError::InvalidHandle {
                kind: "texture_table_slot",
                index: handle.index,
                generation: handle.generation,
            });
        };
        let Some(slot) = self.slots.get(idx) else {
            return Err(GpuError::InvalidHandle {
                kind: "texture_table_slot",
                index: handle.index,
                generation: handle.generation,
            });
        };
        if slot.generation != handle.generation || slot.texture.is_none() {
            return Err(GpuError::InvalidHandle {
                kind: "texture_table_slot",
                index: handle.index,
                generation: handle.generation,
            });
        }
        Ok(slot)
    }

    fn validate_user_slot_mut(
        &mut self,
        handle: TextureSlotHandle,
    ) -> Result<&mut SlotRecord, GpuError> {
        if handle.index == 0 || handle.generation == 0 {
            return Err(GpuError::InvalidHandle {
                kind: "texture_table_slot",
                index: handle.index,
                generation: handle.generation,
            });
        }
        let Ok(idx) = usize::try_from(handle.index) else {
            return Err(GpuError::InvalidHandle {
                kind: "texture_table_slot",
                index: handle.index,
                generation: handle.generation,
            });
        };
        let Some(slot) = self.slots.get_mut(idx) else {
            return Err(GpuError::InvalidHandle {
                kind: "texture_table_slot",
                index: handle.index,
                generation: handle.generation,
            });
        };
        if slot.generation != handle.generation || slot.texture.is_none() {
            return Err(GpuError::InvalidHandle {
                kind: "texture_table_slot",
                index: handle.index,
                generation: handle.generation,
            });
        }
        Ok(slot)
    }
}
