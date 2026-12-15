//! What the harness reads from the operating system for its reports: the CPU, memory and OS
//! version. Linux reads `/proc` and `/etc/os-release`; Windows asks the registry and kernel32.
//! Anything it cannot read comes back empty or zero, never guessed.

/// Physical memory installed, in bytes (zero where unreadable).
#[must_use]
pub fn total_memory_bytes() -> u64 {
    #[cfg(windows)]
    {
        windows::total_memory()
    }
    #[cfg(not(windows))]
    {
        std::fs::read_to_string("/proc/meminfo")
            .ok()
            .and_then(|text| {
                text.lines()
                    .find(|l| l.starts_with("MemTotal:"))
                    .and_then(|l| l.split_whitespace().nth(1))
                    .and_then(|kib| kib.parse::<u64>().ok())
            })
            .map_or(0, |kib| kib.saturating_mul(1024))
    }
}

/// The OS's own name for itself and its version, e.g. "Windows 11 Pro 24H2 (build 26100)" or
/// "Ubuntu 24.04.3 LTS (kernel 7.0.0-44-generic)".
#[must_use]
pub fn os_version() -> String {
    #[cfg(windows)]
    {
        const KEY: &str = "SOFTWARE\\Microsoft\\Windows NT\\CurrentVersion";
        let read = |name| registry_string(KEY, name).unwrap_or_default();
        let build = read("CurrentBuild");
        format!(
            "{} {} (build {build}.{})",
            windows_name(&read("ProductName"), &build),
            read("DisplayVersion"),
            windows::ubr()
        )
    }
    #[cfg(not(windows))]
    {
        let pretty = std::fs::read_to_string("/etc/os-release")
            .ok()
            .and_then(|text| {
                text.lines()
                    .find_map(|l| l.strip_prefix("PRETTY_NAME="))
                    .map(|v| v.trim_matches('"').to_owned())
            })
            .unwrap_or_else(|| std::env::consts::OS.to_owned());
        let kernel = std::fs::read_to_string("/proc/sys/kernel/osrelease").unwrap_or_default();
        format!("{pretty} (kernel {})", kernel.trim())
    }
}

/// A string value under `HKEY_LOCAL_MACHINE\subkey`, or `None`.
#[cfg(windows)]
#[must_use]
pub fn registry_string(subkey: &str, value: &str) -> Option<String> {
    windows::registry_string(subkey, value)
}

/// The product name Windows reports, corrected: Windows 11 still writes "Windows 10 …" in
/// `ProductName`, so builds from 22000 on are named 11.
#[must_use]
pub fn windows_name(product_name: &str, build: &str) -> String {
    match (
        product_name.strip_prefix("Windows 10"),
        build.parse::<u32>(),
    ) {
        (Some(edition), Ok(b)) if b >= 22_000 => format!("Windows 11{edition}"),
        _ => product_name.to_owned(),
    }
}

/// Windows 10 and 11's power mode (the Settings slider, which overlays the power plan), from
/// the active overlay GUID for mains power, with the GUID kept.
#[cfg(windows)]
#[must_use]
pub fn windows_power_mode() -> String {
    const KEY: &str = "SYSTEM\\CurrentControlSet\\Control\\Power\\User\\PowerSchemes";
    match registry_string(KEY, "ActiveOverlayAcPowerScheme") {
        Some(guid) => format!("{} ({guid}, on mains power)", power_mode_name(&guid)),
        None => "power mode not read (no overlay value)".to_owned(),
    }
}

/// The power-mode name of a Windows overlay GUID.
#[must_use]
pub fn power_mode_name(guid: &str) -> &'static str {
    match guid.trim().to_ascii_lowercase().as_str() {
        "ded574b5-45a0-4f42-8737-46345c09c238" => "power mode Best performance",
        "3af9b8d9-7c97-431d-ad78-34a8bfea439f" => "power mode Better performance",
        "00000000-0000-0000-0000-000000000000" => "power mode Balanced",
        "961cc777-2547-4f9d-8174-7d86181b8a7a" => "power mode Best power efficiency",
        _ => "power mode unknown",
    }
}

/// `(working set, peak working set)` bytes of this process.
#[cfg(windows)]
#[must_use]
pub fn working_set() -> (u64, u64) {
    windows::working_set()
}

#[cfg(windows)]
#[allow(unsafe_code)]
mod windows {
    use windows_sys::Win32::System::ProcessStatus::{
        K32GetProcessMemoryInfo, PROCESS_MEMORY_COUNTERS,
    };
    use windows_sys::Win32::System::Registry::{
        HKEY_LOCAL_MACHINE, RRF_RT_REG_DWORD, RRF_RT_REG_SZ, RegGetValueW,
    };
    use windows_sys::Win32::System::SystemInformation::{GlobalMemoryStatusEx, MEMORYSTATUSEX};
    use windows_sys::Win32::System::Threading::GetCurrentProcess;

    fn wide(text: &str) -> Vec<u16> {
        text.encode_utf16().chain(std::iter::once(0)).collect()
    }

    pub fn registry_string(subkey: &str, value: &str) -> Option<String> {
        let (subkey, value) = (wide(subkey), wide(value));
        // A bounded buffer: these values are short names, far below 1,024 UTF-16 units.
        let mut buffer = vec![0u16; 1024];
        let mut bytes = u32::try_from(buffer.len() * 2).ok()?;
        // SAFETY: both names are NUL-terminated UTF-16; `buffer` holds `bytes` bytes, and
        // RegGetValueW writes at most that many and reports how many it wrote.
        let status = unsafe {
            RegGetValueW(
                HKEY_LOCAL_MACHINE,
                subkey.as_ptr(),
                value.as_ptr(),
                RRF_RT_REG_SZ,
                std::ptr::null_mut(),
                buffer.as_mut_ptr().cast(),
                &raw mut bytes,
            )
        };
        if status != 0 {
            return None;
        }
        let units = usize::try_from(bytes / 2).ok()?.min(buffer.len());
        let text = String::from_utf16_lossy(&buffer[..units]);
        Some(text.trim_end_matches('\0').to_owned())
    }

    /// The update build revision (the number after the build's dot), or 0.
    pub fn ubr() -> u32 {
        let subkey = wide("SOFTWARE\\Microsoft\\Windows NT\\CurrentVersion");
        let value = wide("UBR");
        let mut data = 0u32;
        let mut bytes = 4u32;
        // SAFETY: NUL-terminated names; `data` is the 4 bytes a REG_DWORD needs.
        let status = unsafe {
            RegGetValueW(
                HKEY_LOCAL_MACHINE,
                subkey.as_ptr(),
                value.as_ptr(),
                RRF_RT_REG_DWORD,
                std::ptr::null_mut(),
                (&raw mut data).cast(),
                &raw mut bytes,
            )
        };
        if status == 0 { data } else { 0 }
    }

    pub fn working_set() -> (u64, u64) {
        // SAFETY: a zeroed PROCESS_MEMORY_COUNTERS is valid; `cb` gives its size, and the
        // pseudo-handle of the current process needs no closing.
        unsafe {
            let mut counters: PROCESS_MEMORY_COUNTERS = std::mem::zeroed();
            let Ok(size) = u32::try_from(std::mem::size_of::<PROCESS_MEMORY_COUNTERS>()) else {
                return (0, 0);
            };
            counters.cb = size;
            if K32GetProcessMemoryInfo(GetCurrentProcess(), &raw mut counters, size) == 0 {
                return (0, 0);
            }
            (
                u64::try_from(counters.WorkingSetSize).unwrap_or(u64::MAX),
                u64::try_from(counters.PeakWorkingSetSize).unwrap_or(u64::MAX),
            )
        }
    }

    pub fn total_memory() -> u64 {
        // SAFETY: a zeroed MEMORYSTATUSEX with `dwLength` set is what the call expects.
        unsafe {
            let mut status: MEMORYSTATUSEX = std::mem::zeroed();
            let Ok(size) = u32::try_from(std::mem::size_of::<MEMORYSTATUSEX>()) else {
                return 0;
            };
            status.dwLength = size;
            if GlobalMemoryStatusEx(&raw mut status) == 0 {
                return 0;
            }
            status.ullTotalPhys
        }
    }
}
