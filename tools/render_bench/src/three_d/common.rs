//! Shared CLI and evidence for the two benchmark clients. One fresh process/page, one run.
use serde::{Deserialize, Serialize};
use web_time::Instant;

#[derive(Debug, Clone, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
pub struct Request {
    pub scene: String,
    pub tick: u64,
    pub backend: String,
    pub device_class: String,
    pub mode: String,
    pub run: u32,
}

impl Request {
    pub fn parse(text: &str) -> Result<Self, String> {
        if text.len() > 1024 {
            return Err("request exceeds 1024 bytes".into());
        }
        let value: Self =
            serde_json::from_str(text).map_err(|e| format!("invalid run request: {e}"))?;
        value.validate()?;
        Ok(value)
    }

    fn validate(&self) -> Result<(), String> {
        let timed_scene = matches!(self.scene.as_str(), "flat" | "lit" | "grid");
        if !timed_scene
            && !matches!(
                self.scene.as_str(),
                "objects64"
                    | "objects65"
                    | "lights48"
                    | "fog"
                    | "clear"
                    | "motion"
                    | "resize"
                    | "recovery"
            )
        {
            return Err(format!("unknown scene {}", self.scene));
        }
        if self.tick > 300 || (self.scene != "motion" && self.tick != 0) {
            return Err("only motion supports nonzero ticks (0..=300)".into());
        }
        let allowed = match self.device_class.as_str() {
            "software" => matches!(self.backend.as_str(), "vulkan" | "gl" | "webgpu" | "webgl2"),
            "integrated" => matches!(self.backend.as_str(), "vulkan" | "webgpu" | "webgl2"),
            "5080" => matches!(
                self.backend.as_str(),
                "vulkan" | "dx12" | "webgpu" | "webgl2"
            ),
            _ => false,
        };
        let limit = match self.mode.as_str() {
            "smoke" | "diagnostic" => 1,
            "control" if timed_scene && self.device_class == "software" => 3,
            "ordinary" if timed_scene && self.device_class != "software" => 5,
            "timed" if timed_scene && self.device_class != "software" => 3,
            _ => 0,
        };
        if !allowed || !(1..=limit).contains(&self.run) {
            return Err(format!("unplanned device, series or repeat: {self:?}"));
        }
        Ok(())
    }

    pub fn fixture(&self) -> Result<crate::input::Fixture, String> {
        let name = match self.scene.as_str() {
            "recovery" | "resize" => "flat",
            other => other,
        };
        crate::input::build(name, self.tick)
    }

    pub fn counts(&self) -> (u32, u32) {
        match self.mode.as_str() {
            "control" => (30, 120),
            "ordinary" | "timed" => (60, 300),
            "smoke" => (1, 2),
            _ => (0, 0),
        }
    }

    pub fn timestamps(&self) -> bool {
        self.mode == "timed"
            || (self.mode == "diagnostic" && matches!(self.scene.as_str(), "flat" | "lit" | "grid"))
    }

    /// A software control must never be promotable to device evidence by a command-line flag.
    pub fn check_device(&self, actual: &str, name: &str, kind: &str) -> Result<(), String> {
        if self.backend != actual {
            return Err(format!("expected {}, got {actual} on {name}", self.backend));
        }
        let lower = name.to_ascii_lowercase();
        let software = kind == "Cpu"
            || [
                "swiftshader",
                "llvmpipe",
                "lavapipe",
                "softpipe",
                "software rasterizer",
                "microsoft basic render",
            ]
            .iter()
            .any(|id| lower.contains(id));
        let browser = matches!(actual, "webgpu" | "webgl2");
        let accepted = match self.device_class.as_str() {
            // On the web wgpu may hide the device name. The controller must independently
            // verify the software launch and backend. Never infer a physical adapter here.
            "software" => software || (browser && kind == "Other"),
            "integrated" => !software && kind == "IntegratedGpu" && !name.trim().is_empty(),
            "5080" => !software && lower.contains("5080") && (kind == "DiscreteGpu" || browser),
            _ => false,
        };
        if !accepted {
            return Err(format!(
                "expected {} adapter, got {kind} {name:?} on {actual}",
                self.device_class
            ));
        }
        Ok(())
    }
}

pub fn elapsed(start: Instant) -> Result<u64, String> {
    u64::try_from(start.elapsed().as_nanos()).map_err(|_| "clock interval exceeds u64 ns".into())
}

pub fn check_tags(
    count: u32,
    complete: impl Iterator<Item = u64>,
    dropped: &[u32],
) -> Result<(), String> {
    let mut tags: Vec<u64> = complete
        .chain(dropped.iter().copied().map(u64::from))
        .collect();
    tags.sort_unstable();
    if !tags.iter().copied().eq(0..u64::from(count)) {
        return Err("missing, duplicate or unexpected query tags".into());
    }
    Ok(())
}

#[derive(Serialize, Debug)]
pub struct Sample {
    pub frame: u32,
    pub prep_ns: u64,
    pub encode_ns: u64,
    pub submit_ns: u64,
    pub cpu_ns: u64,
    pub idle_ns: Option<u64>,
    pub allocs: Option<u64>,
    pub alloc_bytes: Option<u64>,
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn every_query_accounted_for_once() {
        assert!(check_tags(3, [2, 0].into_iter(), &[1]).is_ok());
        assert!(check_tags(3, [1, 0].into_iter(), &[1]).is_err());
        assert!(check_tags(3, [2, 0].into_iter(), &[]).is_err());
        assert!(check_tags(1, [1].into_iter(), &[]).is_err());
    }
    const CONTROL: &str = r#"{"scene":"flat","tick":0,"backend":"vulkan","device_class":"software","mode":"control","run":1}"#;
    #[test]
    fn refuses_unknown_inputs_and_relabelled_rows() {
        let r = Request::parse(CONTROL).unwrap();
        assert_eq!(r.counts(), (30, 120));
        assert!(r.check_device("gl", "llvmpipe", "Cpu").is_err());
        assert!(r.check_device("vulkan", "llvmpipe", "Cpu").is_ok());
        assert!(Request::parse(&CONTROL.replace("control", "ordinary")).is_err());
        for (from, to) in [
            ("flat", "alien"),
            ("flat", "lights48"),
            ("\":1}", "\":4}"),
            ("\":1}", "\":1,\"more\":2}"),
            ("tick\":0", "tick\":1"),
        ] {
            assert!(Request::parse(&CONTROL.replace(from, to)).is_err());
        }
        let hw = Request::parse(
            &CONTROL
                .replace("software", "5080")
                .replace("control", "ordinary"),
        )
        .unwrap();
        assert_eq!(hw.counts(), (60, 300));
        assert!(hw.check_device("vulkan", "llvmpipe 5080", "Cpu").is_err());
        assert!(hw.check_device("vulkan", "RTX 5080", "DiscreteGpu").is_ok());
    }
}
