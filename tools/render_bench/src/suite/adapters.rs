//! Adapter proof: which GPUs each backend offers, which one both renderers will take, and
//! whether that is the GPU the run is meant to measure.
//!
//! Neither renderer can be pointed at an adapter: both ask wgpu for the high-performance
//! adapter of the backend `WGPU_BACKEND` names, with no surface and no fallback. The suite asks
//! the same question first, judges the answer before any benchmark, and then checks that every
//! run reports that same adapter.

use serde::Serialize;

/// One adapter as wgpu describes it.
#[derive(Debug, Clone, Serialize, PartialEq, Eq)]
pub struct AdapterRecord {
    /// wgpu backend (`Vulkan`, `Dx12`, `Gl`, `Metal`).
    pub backend: String,
    /// Adapter name.
    pub name: String,
    /// PCI vendor ID.
    pub vendor_id: u32,
    /// PCI device ID.
    pub device_id: u32,
    /// `DiscreteGpu`, `IntegratedGpu`, `VirtualGpu`, `Cpu` or `Other`.
    pub device_type: String,
    /// Driver name.
    pub driver: String,
    /// Driver version text.
    pub driver_info: String,
    /// A software rasterizer: device type `Cpu`, or a known software driver by name.
    pub software: bool,
}

impl AdapterRecord {
    /// The record of `info`.
    #[must_use]
    pub fn of(info: &wgpu::AdapterInfo) -> Self {
        let name = info.name.to_lowercase();
        let software = info.device_type == wgpu::DeviceType::Cpu
            || [
                "llvmpipe",
                "lavapipe",
                "swiftshader",
                "softpipe",
                "microsoft basic render",
                "warp",
            ]
            .iter()
            .any(|s| name.contains(s));
        Self {
            backend: format!("{:?}", info.backend),
            name: info.name.clone(),
            vendor_id: info.vendor,
            device_id: info.device,
            device_type: format!("{:?}", info.device_type),
            driver: info.driver.clone(),
            driver_info: info.driver_info.clone(),
            software,
        }
    }

    /// `name (type, vendor:device, driver driver_info)` on one line.
    #[must_use]
    pub fn line(&self) -> String {
        format!(
            "{} ({}{}, {:#06x}:{:#06x}, {} {})",
            self.name,
            self.device_type,
            if self.software {
                ", SOFTWARE RASTERIZER"
            } else {
                ""
            },
            self.vendor_id,
            self.device_id,
            self.driver,
            self.driver_info
        )
    }
}

/// What the suite found on one backend.
#[derive(Debug, Clone, Serialize, PartialEq, Eq)]
pub struct BackendProof {
    /// The backend as asked (`dx12`, `vulkan`, `gl`, `metal`).
    pub backend: String,
    /// Every adapter the backend lists.
    pub adapters: Vec<AdapterRecord>,
    /// The adapter both renderers will take, if any.
    pub selected: Option<AdapterRecord>,
    /// `None` when the run may go ahead; otherwise why it must not.
    pub refusal: Option<String>,
}

/// How strict the judgement is.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct Judgement {
    /// Text the chosen adapter's name must contain (case-insensitive), e.g. `5080`.
    pub expect: Option<String>,
    /// Let a software rasterizer run (CI and machines without a GPU); its times are labelled.
    pub allow_software: bool,
    /// Let an integrated GPU run while a discrete one is present.
    pub allow_integrated: bool,
}

/// The wgpu backend flag for `name`.
///
/// # Errors
/// An unknown name.
pub fn backend_flag(name: &str) -> Result<wgpu::Backends, String> {
    match name {
        "vulkan" => Ok(wgpu::Backends::VULKAN),
        "dx12" => Ok(wgpu::Backends::DX12),
        "gl" => Ok(wgpu::Backends::GL),
        "metal" => Ok(wgpu::Backends::METAL),
        _ => Err(format!(
            "unknown backend {name:?}: use dx12, vulkan, gl or metal"
        )),
    }
}

/// Lists `backend`'s adapters and asks for the one the renderers take.
///
/// # Errors
/// An unknown backend name.
pub fn probe(backend: &str) -> Result<(Vec<AdapterRecord>, Option<AdapterRecord>), String> {
    let flag = backend_flag(backend)?;
    // As both renderers build theirs: from the environment, here with the backend fixed.
    let mut desc = wgpu::InstanceDescriptor::new_without_display_handle_from_env();
    desc.backends = flag;
    let instance = wgpu::Instance::new(desc);
    let adapters = pollster::block_on(instance.enumerate_adapters(flag))
        .iter()
        .map(|a| AdapterRecord::of(&a.get_info()))
        .collect();
    let selected = pollster::block_on(instance.request_adapter(&wgpu::RequestAdapterOptions {
        power_preference: wgpu::PowerPreference::HighPerformance,
        force_fallback_adapter: false,
        compatible_surface: None,
        apply_limit_buckets: false,
    }))
    .ok()
    .map(|a| AdapterRecord::of(&a.get_info()));
    Ok((adapters, selected))
}

/// Judges what `backend` offers. `None` lets the run go ahead.
///
/// `elsewhere` holds the discrete GPUs the other backends list: GL lists only its one default
/// adapter, so an integrated GPU there is judged against the discrete GPU Vulkan sees.
#[must_use]
pub fn judge(
    backend: &str,
    adapters: &[AdapterRecord],
    selected: Option<&AdapterRecord>,
    elsewhere: &[AdapterRecord],
    rules: &Judgement,
) -> Option<String> {
    let list = || {
        if adapters.is_empty() {
            "  (none)".to_owned()
        } else {
            adapters
                .iter()
                .map(|a| format!("  - {}", a.line()))
                .collect::<Vec<_>>()
                .join("\n")
        }
    };
    let Some(chosen) = selected else {
        return Some(format!(
            "{backend}: wgpu offers no adapter here, so nothing can run on it. Adapters listed:\n{}\nLeave it out with --backends, or install or update the GPU driver.",
            list()
        ));
    };
    if chosen.software && !rules.allow_software {
        return Some(format!(
            "{backend}: wgpu would run on a SOFTWARE RASTERIZER, {}. Its times would be CPU times, not GPU times, so the run stops here. Adapters listed:\n{}\nUpdate or reinstall the GPU driver for this backend, or leave the backend out with --backends.",
            chosen.line(),
            list()
        ));
    }
    let discrete: Vec<&AdapterRecord> = adapters
        .iter()
        .filter(|a| a.device_type == "DiscreteGpu" && !a.software)
        .collect();
    if chosen.device_type != "DiscreteGpu"
        && !chosen.software
        && !discrete.is_empty()
        && !rules.allow_integrated
    {
        return Some(format!(
            "{backend}: wgpu would take {}, not the discrete GPU this machine has ({}). The run stops rather than measure the wrong GPU. Adapters listed:\n{}\nOn a laptop, set Windows Graphics settings to High performance for render-bench-current.exe and render-bench-lean.exe (on Linux, use the PRIME offload variables), or pass --allow-integrated to measure it anyway.",
            chosen.line(),
            discrete
                .iter()
                .map(|a| a.name.as_str())
                .collect::<Vec<_>>()
                .join(", "),
            list()
        ));
    }
    if chosen.device_type == "IntegratedGpu" && !elsewhere.is_empty() && !rules.allow_integrated {
        return Some(format!(
            "{backend}: wgpu would take the integrated GPU {}, while another backend lists the discrete GPU {}. The run stops rather than measure the wrong GPU. Adapters listed:\n{}\nOn a laptop, make the discrete GPU the default for this backend (Windows Graphics settings, or PRIME offload on Linux), leave the backend out with --backends, or pass --allow-integrated to measure it anyway.",
            chosen.line(),
            elsewhere
                .iter()
                .map(|a| format!("{} ({})", a.name, a.backend))
                .collect::<Vec<_>>()
                .join(", "),
            list()
        ));
    }
    if discrete.len() > 1 {
        let named = rules
            .expect
            .as_ref()
            .is_some_and(|e| chosen.name.to_lowercase().contains(&e.to_lowercase()));
        if !named {
            return Some(format!(
                "{backend}: this machine has {} discrete GPUs and wgpu picks one by its own preference; it would take {}. Neither renderer can be pointed at another. Adapters listed:\n{}\nIf that is the GPU to measure, say so with --expect-adapter \"<part of its name>\"; otherwise leave this backend out.",
                discrete.len(),
                chosen.line(),
                list()
            ));
        }
    }
    if let Some(expect) = &rules.expect
        && !chosen.name.to_lowercase().contains(&expect.to_lowercase())
    {
        return Some(format!(
            "{backend}: expected an adapter whose name contains {expect:?}, but wgpu would take {}. Adapters listed:\n{}\nIf this machine has no such GPU, run without --expect-adapter (or edit the .bat file).",
            chosen.line(),
            list()
        ));
    }
    None
}

/// Probes and judges each backend in `backends`.
#[must_use]
pub fn prove(backends: &[String], rules: &Judgement) -> Vec<BackendProof> {
    let probed: Vec<_> = backends.iter().map(|b| (b, probe(b))).collect();
    probed
        .iter()
        .map(|(backend, found)| match found {
            Ok((adapters, selected)) => {
                let elsewhere: Vec<AdapterRecord> = probed
                    .iter()
                    .filter(|(other, _)| other != backend)
                    .filter_map(|(_, f)| f.as_ref().ok())
                    .flat_map(|(list, _)| list.iter())
                    .filter(|a| a.device_type == "DiscreteGpu" && !a.software)
                    .cloned()
                    .collect();
                BackendProof {
                    backend: (*backend).clone(),
                    adapters: adapters.clone(),
                    selected: selected.clone(),
                    refusal: judge(backend, adapters, selected.as_ref(), &elsewhere, rules),
                }
            }
            Err(e) => BackendProof {
                backend: (*backend).clone(),
                adapters: Vec::new(),
                selected: None,
                refusal: Some(e.clone()),
            },
        })
        .collect()
}

/// Whether a run's report names `expected`: backend, name, vendor and device all equal.
#[must_use]
pub fn same_adapter(report: &serde_json::Value, expected: &AdapterRecord) -> bool {
    let env = &report["environment"];
    env["backend"].as_str() == Some(expected.backend.as_str())
        && env["adapter"].as_str() == Some(expected.name.as_str())
        && env["vendor_id"].as_u64() == Some(u64::from(expected.vendor_id))
        && env["device_id"].as_u64() == Some(u64::from(expected.device_id))
}

#[cfg(test)]
mod tests {
    use super::{AdapterRecord, Judgement, judge};

    fn adapter(name: &str, device_type: &str, software: bool) -> AdapterRecord {
        AdapterRecord {
            backend: "Dx12".to_owned(),
            name: name.to_owned(),
            vendor_id: 0x10de,
            device_id: 0x2c02,
            device_type: device_type.to_owned(),
            driver: String::new(),
            driver_info: String::new(),
            software,
        }
    }

    #[test]
    fn the_judgement_stops_every_wrong_adapter_before_measuring() {
        let rtx = adapter("NVIDIA GeForce RTX 5080", "DiscreteGpu", false);
        let igpu = adapter("AMD Radeon(TM) Graphics", "IntegratedGpu", false);
        let warp = adapter("Microsoft Basic Render Driver", "Cpu", true);
        let strict = Judgement {
            expect: Some("5080".to_owned()),
            ..Judgement::default()
        };
        // The right GPU goes ahead.
        let all = [rtx.clone(), igpu.clone(), warp.clone()];
        assert_eq!(judge("dx12", &all, Some(&rtx), &[], &strict), None);
        // No adapter, software, integrated beside a discrete GPU, or the wrong name: stopped.
        assert!(
            judge("dx12", &[], None, &[], &strict)
                .unwrap()
                .contains("no adapter")
        );
        assert!(
            judge(
                "dx12",
                std::slice::from_ref(&warp),
                Some(&warp),
                &[],
                &Judgement::default()
            )
            .unwrap()
            .contains("SOFTWARE RASTERIZER")
        );
        assert!(
            judge("dx12", &all, Some(&igpu), &[], &Judgement::default())
                .unwrap()
                .contains("not the discrete GPU")
        );
        let other = adapter("NVIDIA GeForce RTX 4060", "DiscreteGpu", false);
        assert!(
            judge(
                "dx12",
                std::slice::from_ref(&other),
                Some(&other),
                &[],
                &strict
            )
            .unwrap()
            .contains("expected an adapter whose name contains \"5080\"")
        );
        // Allowed on purpose: software for CI, integrated when asked.
        let lenient = Judgement {
            allow_software: true,
            allow_integrated: true,
            ..Judgement::default()
        };
        assert_eq!(
            judge(
                "dx12",
                std::slice::from_ref(&warp),
                Some(&warp),
                &[],
                &lenient
            ),
            None
        );
        assert_eq!(judge("dx12", &all, Some(&igpu), &[], &lenient), None);
    }

    #[test]
    fn two_discrete_gpus_need_the_chosen_one_named() {
        let a = adapter("NVIDIA GeForce RTX 5080", "DiscreteGpu", false);
        let b = adapter("NVIDIA GeForce RTX 3060", "DiscreteGpu", false);
        let both = [a.clone(), b];
        assert!(
            judge("vulkan", &both, Some(&a), &[], &Judgement::default())
                .unwrap()
                .contains("2 discrete GPUs")
        );
        let named = Judgement {
            expect: Some("rtx 5080".to_owned()),
            ..Judgement::default()
        };
        assert_eq!(judge("vulkan", &both, Some(&a), &[], &named), None);
    }

    #[test]
    fn an_integrated_gpu_on_gl_is_judged_against_the_discrete_gpu_vulkan_lists() {
        let intel = adapter("Mesa Intel(R) Graphics (RPL-P)", "IntegratedGpu", false);
        let rtx = adapter("NVIDIA GeForce RTX 5080", "DiscreteGpu", false);
        let gl = std::slice::from_ref(&intel);
        assert!(
            judge(
                "gl",
                gl,
                Some(&intel),
                std::slice::from_ref(&rtx),
                &Judgement::default()
            )
            .unwrap()
            .contains("another backend lists the discrete GPU NVIDIA GeForce RTX 5080")
        );
        // GL names an NVIDIA GPU's type `Other`: that is not refused for its type.
        let gl_rtx = adapter("NVIDIA GeForce RTX 5080/PCIe/SSE2", "Other", false);
        assert_eq!(
            judge(
                "gl",
                std::slice::from_ref(&gl_rtx),
                Some(&gl_rtx),
                std::slice::from_ref(&rtx),
                &Judgement {
                    expect: Some("5080".to_owned()),
                    ..Judgement::default()
                }
            ),
            None
        );
        let allowed = Judgement {
            allow_integrated: true,
            ..Judgement::default()
        };
        assert_eq!(
            judge("gl", gl, Some(&intel), std::slice::from_ref(&rtx), &allowed),
            None
        );
    }
}
