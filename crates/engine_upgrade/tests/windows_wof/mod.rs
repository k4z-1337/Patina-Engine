//! Test fixture verification only. The Windows Overlay Filter can make an externally
//! backed file look ordinary to file readers. A successful compact.exe invocation or a
//! generic reparse bit does not identify its backing provider.

const WOF_FILE: u32 = 2;
const XPRESS4K: u32 = 0;
const WOF_TAG: u32 = 0x8000_0017;
const REPARSE: u32 = 0x400;

#[derive(Debug)]
struct Backing {
    status: i32,
    external: i32,
    provider: u32,
    bytes: u32,
    algorithm: u32,
}

impl Backing {
    fn verify(&self, attrs: u32, tag: Option<u32>) -> Result<(), String> {
        // WofIsExternalFile can return S_OK and the required length without writing
        // the output buffer. Require a populated V0 or V1 record, including Algorithm.
        if self.status != 0
            || self.external != 1
            || self.provider != WOF_FILE
            || !matches!(self.bytes, 4 | 8)
            || self.algorithm != XPRESS4K
        {
            return Err(format!(
                "Expected WOF file provider and XPRESS4K, got {self:?}"
            ));
        }
        if tag.is_some_and(|value| value != WOF_TAG) || (tag.is_none() && attrs & REPARSE != 0) {
            return Err(format!(
                "Inconsistent WOF tag {tag:#x?} and attributes {attrs:#x}"
            ));
        }
        Ok(())
    }
}

#[cfg(windows)]
mod system {
    use super::*;
    use std::fs::{self, OpenOptions};
    use std::os::windows::{ffi::OsStrExt, fs::MetadataExt, fs::OpenOptionsExt, io::AsRawHandle};
    use std::path::Path;
    use std::ptr::{null, null_mut};
    use windows_sys::Win32::Foundation::ERROR_NOT_A_REPARSE_POINT;
    use windows_sys::Win32::Storage::FileSystem::{
        FILE_ATTRIBUTE_REPARSE_POINT, FILE_FLAG_OPEN_REPARSE_POINT,
        FILE_PROVIDER_COMPRESSION_XPRESS4K, MAXIMUM_REPARSE_DATA_BUFFER_SIZE,
        WOF_FILE_COMPRESSION_INFO_V1, WOF_PROVIDER_FILE, WofIsExternalFile,
    };
    use windows_sys::Win32::System::{
        IO::DeviceIoControl, Ioctl::FSCTL_GET_REPARSE_POINT, SystemServices::IO_REPARSE_TAG_WOF,
    };

    const _: () = {
        assert!(WOF_FILE == WOF_PROVIDER_FILE);
        assert!(XPRESS4K == FILE_PROVIDER_COMPRESSION_XPRESS4K);
        assert!(REPARSE == FILE_ATTRIBUTE_REPARSE_POINT);
        assert!(WOF_TAG == IO_REPARSE_TAG_WOF);
    };

    fn query(path: &Path) -> Backing {
        let wide: Vec<u16> = path.as_os_str().encode_wide().chain([0]).collect();
        let mut external = -1;
        let mut provider = u32::MAX;
        // Both versions begin with the four-byte Algorithm. An untouched buffer
        // must never look like XPRESS4K, whose Windows algorithm identifier is zero.
        let mut info = WOF_FILE_COMPRESSION_INFO_V1 {
            Algorithm: u32::MAX,
            Flags: u32::MAX,
        };
        let mut bytes = 8;
        let mut read = |bytes: &mut u32| {
            // SAFETY: the SDK call is synchronous. The NUL-terminated filename and
            // distinct outputs stay alive. Both accepted sizes fit the V1 SDK record.
            #[expect(unsafe_code, reason = "Generated Windows SDK query on our test file")]
            unsafe {
                WofIsExternalFile(
                    wide.as_ptr(),
                    &mut external,
                    &mut provider,
                    (&raw mut info).cast(),
                    bytes,
                )
            }
        };
        let mut status = read(&mut bytes);
        if status == 0 && bytes == 4 {
            status = read(&mut bytes);
        }
        Backing {
            status,
            external,
            provider,
            bytes,
            algorithm: info.Algorithm,
        }
    }

    fn raw_tag(path: &Path) -> Result<Option<u32>, String> {
        let file = OpenOptions::new()
            .read(true)
            .custom_flags(FILE_FLAG_OPEN_REPARSE_POINT)
            .open(path)
            .map_err(|e| format!("Open reparse point: {e}"))?;
        let mut data = vec![0_u8; usize::try_from(MAXIMUM_REPARSE_DATA_BUFFER_SIZE).unwrap()];
        let mut used = 0;
        // SAFETY: the live file owns this synchronous handle. The query has no
        // input and the initialized output spans exactly the specified byte count.
        #[expect(unsafe_code, reason = "Read the actual tag when the filter exposes it")]
        let ok = unsafe {
            DeviceIoControl(
                file.as_raw_handle(),
                FSCTL_GET_REPARSE_POINT,
                null(),
                0,
                data.as_mut_ptr().cast(),
                MAXIMUM_REPARSE_DATA_BUFFER_SIZE,
                &mut used,
                null_mut(),
            )
        };
        if ok == 0 {
            let error = std::io::Error::last_os_error();
            if error.raw_os_error() == i32::try_from(ERROR_NOT_A_REPARSE_POINT).ok() {
                return Ok(None);
            }
            return Err(format!("FSCTL_GET_REPARSE_POINT: {error}"));
        }
        if !(8..=MAXIMUM_REPARSE_DATA_BUFFER_SIZE).contains(&used)
            || u32::from(u16::from_le_bytes([data[4], data[5]])) > used - 8
        {
            return Err(format!("Invalid reparse response length ({used} bytes)"));
        }
        Ok(Some(u32::from_le_bytes([
            data[0], data[1], data[2], data[3],
        ])))
    }

    pub fn ordinary(path: &Path) -> Result<(), String> {
        let before = query(path);
        if before.status != 0 || before.external != 0 {
            return Err(format!(
                "Expected an ordinary file before compression, got {before:?}"
            ));
        }
        Ok(())
    }

    pub fn verified(path: &Path) -> Result<String, String> {
        let attrs = fs::symlink_metadata(path)
            .map_err(|e| e.to_string())?
            .file_attributes();
        let backing = query(path);
        let tag = raw_tag(path).map_err(|e| format!("{e}, attributes {attrs:#x}, {backing:?}"))?;
        let observed = tag.map_or_else(|| "not exposed".to_owned(), |t| format!("{t:#x}"));
        let evidence = format!("attributes {attrs:#x}, raw tag {observed}, {backing:?}");
        backing
            .verify(attrs, tag)
            .map_err(|e| format!("{e}. {evidence}"))?;
        Ok(evidence)
    }
}

#[cfg(windows)]
pub use system::{ordinary, verified};

#[test]
fn require_provider_and_algorithm_even_when_attributes_or_tags_are_visible() {
    let real = Backing {
        status: 0,
        external: 1,
        provider: WOF_FILE,
        bytes: 8,
        algorithm: XPRESS4K,
    };
    assert!(real.verify(0x20, None).is_ok());
    assert!(real.verify(0x420, Some(WOF_TAG)).is_ok());
    assert!(Backing { bytes: 4, ..real }.verify(0x20, None).is_ok());
    assert!(real.verify(0x420, None).is_err());
    assert!(real.verify(0x20, Some(0xa000_000c)).is_err());
    for invalid in [
        Backing { status: -1, ..real },
        Backing {
            external: 0,
            ..real
        },
        Backing {
            provider: 1,
            ..real
        },
        Backing {
            algorithm: u32::MAX,
            ..real
        },
        Backing {
            algorithm: 1,
            ..real
        },
        Backing { bytes: 0, ..real },
        Backing { bytes: 12, ..real },
    ] {
        assert!(invalid.verify(0x20, None).is_err());
        assert!(invalid.verify(0x420, Some(WOF_TAG)).is_err());
    }
}
