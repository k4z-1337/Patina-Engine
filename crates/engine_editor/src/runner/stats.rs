//! Primary desktop presents only. Never advance the simulation, block on GPU
//! timestamps or reuse a previous scene's measurements to fill in missing data.
use crate::{ProjectItemKind, StudioState, ui::StudioUiInteraction};
use engine_debug::studio_stats::{
    Adapter, Cadence, Cpu, Gpu, Memory, Render, Resolution, Snapshot, World, unix_ms,
};
use std::time::Instant;

pub(super) struct Present {
    pub time: Instant,
    pub frame_id: u64,
    pub window_px: [u32; 2],
    pub cpu: Cpu,
    pub gpu: Option<(u64, Option<f64>, Option<f64>)>,
    pub counts: Option<(u32, u32)>,
}

pub(super) struct Recorder {
    adapter: Adapter,
    sequence: u64,
    cadence: Cadence,
    scope: Option<(u64, bool, u64)>,
}

impl Recorder {
    pub(super) fn new(adapter: &wgpu::Adapter) -> Self {
        let info = adapter.get_info();
        Self {
            adapter: Adapter {
                name: info.name,
                driver: (!info.driver.is_empty()).then_some(info.driver),
                driver_info: (!info.driver_info.is_empty()).then_some(info.driver_info),
                backend: info.backend.to_str().into(),
            },
            sequence: 0,
            cadence: Cadence::default(),
            scope: None,
        }
    }

    pub(super) fn next_frame(&mut self) -> u64 {
        self.sequence = self.sequence.saturating_add(1);
        self.sequence
    }

    pub(super) fn suspend(&mut self) {
        self.cadence.suspend();
        self.scope = None;
    }

    pub(super) fn record(
        &mut self,
        studio: &mut StudioState,
        ui: &StudioUiInteraction,
        p: Present,
    ) {
        let Some(captured_unix_ms) = unix_ms() else {
            studio.presented = None;
            self.suspend();
            return;
        };
        let origin = studio.undo.origin();
        let playing = studio.pie.is_some();
        let frame = self.cadence.presented(p.time, origin, playing);
        let first = match self.scope {
            Some((id, play, start)) if id == origin && play == playing => start,
            _ => p.frame_id,
        };
        self.scope = Some((origin, playing, first));
        let gpu = p
            .gpu
            .filter(|(id, ..)| (first..p.frame_id).contains(id))
            .map_or_else(Gpu::default, |(id, viewport_ms, ui_ms)| Gpu {
                frame_id: Some(id),
                viewport_ms,
                ui_ms,
            });
        let resolution = Resolution {
            window_px: p.window_px,
            viewport_px: ui.viewport_bounds(studio).map(|(_, _, w, h)| [w, h]),
        };
        let scenes = studio.files.project_root.as_ref().and_then(|_| {
            u32::try_from(
                studio
                    .files
                    .entries
                    .values()
                    .filter(|e| e.kind == ProjectItemKind::MapScene && !e.is_missing)
                    .count(),
            )
            .ok()
        });
        let snapshot = Snapshot {
            version: 1,
            frame_id: p.frame_id,
            captured_unix_ms,
            scene: studio.doc.name.clone(),
            playing,
            adapter: self.adapter.clone(),
            frame,
            cpu: p.cpu,
            gpu,
            resolution,
            memory: Memory {
                resident_bytes: resident_bytes(),
            },
            render: Render {
                viewport_draw_calls: p.counts.map(|(calls, _)| calls),
                viewport_instances: p.counts.map(|(_, instances)| instances),
            },
            world: World {
                entities: u32::try_from(studio.doc.entities.len()).ok(),
                layers: u32::try_from(studio.doc.tile_layers.len()).ok(),
                scenes,
            },
            network: ui.network_stats(origin),
        };
        studio.publish_display(snapshot, ui);
    }
}

#[cfg(target_os = "linux")]
fn resident_bytes() -> Option<u64> {
    // VmRSS is in KiB. Keep the unit explicit even on non-4K-page systems.
    let status = std::fs::read_to_string("/proc/self/status").ok()?;
    let mut fields = status
        .lines()
        .find_map(|s| s.strip_prefix("VmRSS:"))?
        .split_whitespace();
    let kib = fields.next()?.parse::<u64>().ok()?;
    if fields.next()? != "kB" {
        return None;
    }
    kib.checked_mul(1024)
}

#[cfg(windows)]
fn resident_bytes() -> Option<u64> {
    use windows_sys::Win32::System::{
        ProcessStatus::{GetProcessMemoryInfo, PROCESS_MEMORY_COUNTERS},
        Threading::GetCurrentProcess,
    };
    let mut counters = PROCESS_MEMORY_COUNTERS::default();
    let size = u32::try_from(std::mem::size_of_val(&counters)).ok()?;
    // SAFETY: synchronous native call, using this process's pseudo-handle
    // and an initialized SDK structure with its exact in-memory byte size.
    #[expect(
        unsafe_code,
        reason = "Windows exposes working-set bytes through PSAPI"
    )]
    let ok = unsafe { GetProcessMemoryInfo(GetCurrentProcess(), &mut counters, size) };
    if ok == 0 {
        return None;
    }
    u64::try_from(counters.WorkingSetSize).ok()
}

#[cfg(target_os = "macos")]
fn resident_bytes() -> Option<u64> {
    use mach2::{
        kern_return::KERN_SUCCESS,
        task::task_info,
        task_info::{MACH_TASK_BASIC_INFO, MACH_TASK_BASIC_INFO_COUNT, mach_task_basic_info},
        traps::mach_task_self,
    };
    let mut info = mach_task_basic_info::default();
    let mut count = MACH_TASK_BASIC_INFO_COUNT;
    // SAFETY: Mach receives the current task's send right and a live, writable
    // MACH_TASK_BASIC_INFO buffer. The count is in natural_t units, per Mach.
    #[expect(
        unsafe_code,
        reason = "Darwin exposes task resident bytes through Mach"
    )]
    let result = unsafe {
        task_info(
            mach_task_self(),
            MACH_TASK_BASIC_INFO,
            (&raw mut info).cast(),
            &mut count,
        )
    };
    if result != KERN_SUCCESS || count != MACH_TASK_BASIC_INFO_COUNT {
        return None;
    }
    Some(info.resident_size)
}

#[cfg(not(any(target_os = "linux", windows, target_os = "macos")))]
fn resident_bytes() -> Option<u64> {
    None
}

#[cfg(all(test, any(target_os = "linux", target_os = "macos", windows)))]
#[test]
fn resident_measurement_has_real_nonzero_bytes_when_supported() {
    assert!(resident_bytes().is_some_and(|b| b > 0));
}
