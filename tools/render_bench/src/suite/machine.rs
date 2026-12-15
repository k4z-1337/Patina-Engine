//! The machine a suite ran on, read once at the start: OS, CPU, memory, power settings and,
//! where NVIDIA's own `nvidia-smi` is installed, the GPU's clocks and temperature. Every read
//! is local; nothing is sent anywhere.

use std::process::Command;
use std::time::{SystemTime, UNIX_EPOCH};

use serde::Serialize;

/// The machine.
#[derive(Debug, Clone, Serialize, PartialEq, Eq)]
pub struct Machine {
    /// OS name and version.
    pub os: String,
    /// `windows x86_64`, `linux x86_64`, ...
    pub target: String,
    /// CPU model.
    pub cpu: String,
    /// Logical CPUs the process may use.
    pub logical_cpus: u32,
    /// Physical memory, bytes.
    pub memory_bytes: u64,
    /// The power plan (Windows) or CPU frequency governor (Linux), as the OS reports it.
    pub power: String,
    /// The commit the package was built from, when the build recorded it.
    pub built_from: String,
}

impl Machine {
    /// Reads this machine.
    #[must_use]
    pub fn read() -> Self {
        Self {
            os: crate::platform::os_version(),
            target: format!("{} {}", std::env::consts::OS, std::env::consts::ARCH),
            cpu: crate::report::cpu_model(),
            logical_cpus: std::thread::available_parallelism()
                .ok()
                .and_then(|n| u32::try_from(n.get()).ok())
                .unwrap_or(0),
            memory_bytes: crate::platform::total_memory_bytes(),
            power: power_setting(),
            built_from: option_env!("PATINA_BUILD_COMMIT")
                .unwrap_or("a local build (no commit recorded)")
                .to_owned(),
        }
    }
}

fn power_setting() -> String {
    #[cfg(windows)]
    {
        let plan = command_text("powercfg", &["/getactivescheme"])
            .unwrap_or_else(|e| format!("power plan not read: {e}"));
        format!("{}; {}", plan.trim(), crate::platform::windows_power_mode())
    }
    #[cfg(not(windows))]
    {
        std::fs::read_to_string("/sys/devices/system/cpu/cpu0/cpufreq/scaling_governor")
            .map(|g| format!("CPU governor {}", g.trim()))
            .unwrap_or_else(|_| "not read (no cpufreq governor)".to_owned())
    }
}

/// The first line of the 1-, 5- and 15-minute load averages (Linux), or `None`.
#[must_use]
pub fn load_average() -> Option<String> {
    std::fs::read_to_string("/proc/loadavg")
        .ok()
        .map(|t| t.split_whitespace().take(3).collect::<Vec<_>>().join(" "))
}

/// `nvidia-smi`'s view of the GPUs now: clocks, temperature, power and utilisation, as CSV;
/// or why there is none.
#[must_use]
pub fn nvidia_smi() -> String {
    command_text(
        "nvidia-smi",
        &[
            "--query-gpu=name,driver_version,pstate,temperature.gpu,clocks.sm,clocks.max.sm,clocks.mem,clocks.max.mem,power.draw,power.limit,utilization.gpu,memory.used,memory.total",
            "--format=csv",
        ],
    )
    .unwrap_or_else(|e| format!("nvidia-smi not available: {e}"))
}

fn command_text(program: &str, args: &[&str]) -> Result<String, String> {
    let out = Command::new(program)
        .args(args)
        .output()
        .map_err(|e| e.to_string())?;
    let text = String::from_utf8_lossy(&out.stdout).trim().to_owned();
    if out.status.success() {
        Ok(text)
    } else {
        Err(format!(
            "{program} exited with {}: {}",
            out.status,
            String::from_utf8_lossy(&out.stderr).trim()
        ))
    }
}

/// Seconds since 1970 now, UTC.
#[must_use]
pub fn unix_now() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map_or(0, |d| d.as_secs())
}

/// `(year, month, day, hour, minute, second)` in UTC of `unix` seconds (proleptic Gregorian;
/// Howard Hinnant's days-to-civil).
#[must_use]
pub fn civil(unix: u64) -> (i64, u32, u32, u32, u32, u32) {
    let days = i64::try_from(unix / 86_400).unwrap_or(i64::MAX);
    let rem = unix % 86_400;
    let (hour, minute, second) = (rem / 3600, rem % 3600 / 60, rem % 60);
    let z = days + 719_468;
    let era = z.div_euclid(146_097);
    let doe = z.rem_euclid(146_097);
    let yoe = (doe - doe / 1460 + doe / 36_524 - doe / 146_096) / 365;
    let doy = doe - (365 * yoe + yoe / 4 - yoe / 100);
    let mp = (5 * doy + 2) / 153;
    let day = doy - (153 * mp + 2) / 5 + 1;
    let month = if mp < 10 { mp + 3 } else { mp - 9 };
    let year = yoe + era * 400 + i64::from(month <= 2);
    let small = |v: i64| u32::try_from(v).unwrap_or(0);
    let clock = |v: u64| u32::try_from(v).unwrap_or(0);
    (
        year,
        small(month),
        small(day),
        clock(hour),
        clock(minute),
        clock(second),
    )
}

/// `20261215-001234Z` for `unix` seconds.
#[must_use]
pub fn stamp(unix: u64) -> String {
    let (y, mo, d, h, mi, s) = civil(unix);
    format!("{y:04}{mo:02}{d:02}-{h:02}{mi:02}{s:02}Z")
}

#[cfg(test)]
mod tests {
    use super::{civil, stamp};

    #[test]
    fn civil_dates_are_right_across_leap_years() {
        assert_eq!(civil(0), (1970, 1, 1, 0, 0, 0));
        assert_eq!(civil(951_782_400), (2000, 2, 29, 0, 0, 0));
        assert_eq!(civil(1_798_675_200 + 3_723), (2026, 12, 31, 1, 2, 3));
        assert_eq!(stamp(1_797_294_754), "20261215-003234Z");
    }
}
