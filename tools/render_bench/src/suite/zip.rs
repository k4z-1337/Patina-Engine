//! A plain ZIP writer for the results folder: deflated entries, one central directory, no
//! ZIP64. Every size and count is checked against the classic format's 32- and 16-bit fields
//! before it is written; a results folder that outgrows them is refused, never truncated.

use std::io::Write;
use std::path::{Path, PathBuf};

/// Largest file, compressed or not, the classic format's 32-bit fields hold.
pub const MAX_ENTRY_BYTES: u64 = 0xFFFF_FFFE;
/// Most entries the classic format's 16-bit count holds.
pub const MAX_ENTRIES: u64 = 0xFFFE;

/// Every file under `dir`, sorted, as (path on disk, name in the archive with `/`).
fn files(dir: &Path, prefix: &str) -> Result<Vec<(PathBuf, String)>, String> {
    let mut out = Vec::new();
    let mut stack = vec![(dir.to_path_buf(), prefix.to_owned())];
    while let Some((at, name)) = stack.pop() {
        let mut entries = std::fs::read_dir(&at)
            .map_err(|e| format!("{}: {e}", at.display()))?
            .collect::<Result<Vec<_>, _>>()
            .map_err(|e| format!("{}: {e}", at.display()))?;
        entries.sort_by_key(std::fs::DirEntry::file_name);
        for entry in entries {
            let path = entry.path();
            let child = format!("{name}/{}", entry.file_name().to_string_lossy());
            let kind = entry
                .file_type()
                .map_err(|e| format!("{}: {e}", path.display()))?;
            if kind.is_dir() {
                stack.push((path, child));
            } else if kind.is_file() {
                out.push((path, child));
            } else {
                // The suite writes only files and folders; anything else is refused, not skipped.
                return Err(format!("{} is neither a file nor a folder", path.display()));
            }
        }
    }
    out.sort_by(|a, b| a.1.cmp(&b.1));
    Ok(out)
}

fn u16_of(value: u64, what: &str) -> Result<u16, String> {
    u16::try_from(value).map_err(|_| format!("{what} {value} does not fit the ZIP format"))
}

fn u32_of(value: u64, what: &str) -> Result<u32, String> {
    if value > MAX_ENTRY_BYTES {
        return Err(format!(
            "{what} {value} is over the {MAX_ENTRY_BYTES}-byte ZIP limit"
        ));
    }
    u32::try_from(value).map_err(|_| format!("{what} {value} does not fit the ZIP format"))
}

/// The DOS date and time fields of `unix` seconds (UTC); 1980-01-01 for anything earlier.
fn dos_time(unix: u64) -> (u16, u16) {
    let (y, mo, d, h, mi, s) = super::machine::civil(unix);
    let Ok(years) = u16::try_from(y - 1980) else {
        return (0, (1 << 5) | 1);
    };
    // Each field is in range by construction (month 1-12, day 1-31, hour < 24, ...).
    let field = |v: u32| u16::try_from(v).unwrap_or(0);
    let time = (field(h) << 11) | (field(mi) << 5) | (field(s) / 2);
    let date = (years.min(127) << 9) | (field(mo) << 5) | field(d);
    (time, date)
}

/// Writes every file under `dir` into a new ZIP at `zip`, inside a folder named after `dir`.
/// Returns the archive's size in bytes.
///
/// # Errors
/// A file that cannot be read, an archive that cannot be written, or a folder past the
/// format's limits.
pub fn write_dir(dir: &Path, zip: &Path, unix: u64) -> Result<u64, String> {
    let root = dir
        .file_name()
        .map(|n| n.to_string_lossy().into_owned())
        .ok_or_else(|| format!("{} has no folder name", dir.display()))?;
    let list = files(dir, &root)?;
    if u64::try_from(list.len()).unwrap_or(u64::MAX) > MAX_ENTRIES {
        return Err(format!(
            "{} files are more than the ZIP limit of {MAX_ENTRIES}",
            list.len()
        ));
    }
    let (time, date) = dos_time(unix);
    let mut out: Vec<u8> = Vec::new();
    let mut central: Vec<u8> = Vec::new();
    for (path, name) in &list {
        let data = std::fs::read(path).map_err(|e| format!("{}: {e}", path.display()))?;
        let mut encoder =
            flate2::write::DeflateEncoder::new(Vec::new(), flate2::Compression::default());
        encoder
            .write_all(&data)
            .map_err(|e| format!("compressing {name}: {e}"))?;
        let packed = encoder
            .finish()
            .map_err(|e| format!("compressing {name}: {e}"))?;
        let crc = crc32fast::hash(&data);
        let raw_len = u32_of(u64::try_from(data.len()).unwrap_or(u64::MAX), name)?;
        let packed_len = u32_of(u64::try_from(packed.len()).unwrap_or(u64::MAX), name)?;
        let name_len = u16_of(
            u64::try_from(name.len()).unwrap_or(u64::MAX),
            "a file name of length",
        )?;
        let offset = u32_of(
            u64::try_from(out.len()).unwrap_or(u64::MAX),
            "the archive offset",
        )?;
        // Local file header.
        out.extend_from_slice(&0x0403_4b50u32.to_le_bytes());
        out.extend_from_slice(&20u16.to_le_bytes()); // version needed
        out.extend_from_slice(&0x0800u16.to_le_bytes()); // UTF-8 names
        out.extend_from_slice(&8u16.to_le_bytes()); // deflate
        out.extend_from_slice(&time.to_le_bytes());
        out.extend_from_slice(&date.to_le_bytes());
        out.extend_from_slice(&crc.to_le_bytes());
        out.extend_from_slice(&packed_len.to_le_bytes());
        out.extend_from_slice(&raw_len.to_le_bytes());
        out.extend_from_slice(&name_len.to_le_bytes());
        out.extend_from_slice(&0u16.to_le_bytes());
        out.extend_from_slice(name.as_bytes());
        out.extend_from_slice(&packed);
        // Central directory entry.
        central.extend_from_slice(&0x0201_4b50u32.to_le_bytes());
        central.extend_from_slice(&20u16.to_le_bytes()); // made by
        central.extend_from_slice(&20u16.to_le_bytes()); // needed
        central.extend_from_slice(&0x0800u16.to_le_bytes());
        central.extend_from_slice(&8u16.to_le_bytes());
        central.extend_from_slice(&time.to_le_bytes());
        central.extend_from_slice(&date.to_le_bytes());
        central.extend_from_slice(&crc.to_le_bytes());
        central.extend_from_slice(&packed_len.to_le_bytes());
        central.extend_from_slice(&raw_len.to_le_bytes());
        central.extend_from_slice(&name_len.to_le_bytes());
        central.extend_from_slice(&[0; 8]); // extra, comment, disk, internal attributes
        central.extend_from_slice(&0u32.to_le_bytes()); // external attributes
        central.extend_from_slice(&offset.to_le_bytes());
        central.extend_from_slice(name.as_bytes());
    }
    let count = u16_of(
        u64::try_from(list.len()).unwrap_or(u64::MAX),
        "an entry count of",
    )?;
    let central_len = u32_of(
        u64::try_from(central.len()).unwrap_or(u64::MAX),
        "the central directory",
    )?;
    let central_at = u32_of(
        u64::try_from(out.len()).unwrap_or(u64::MAX),
        "the archive offset",
    )?;
    out.extend_from_slice(&central);
    out.extend_from_slice(&0x0605_4b50u32.to_le_bytes());
    out.extend_from_slice(&[0; 4]); // this disk, the central directory's disk
    out.extend_from_slice(&count.to_le_bytes());
    out.extend_from_slice(&count.to_le_bytes());
    out.extend_from_slice(&central_len.to_le_bytes());
    out.extend_from_slice(&central_at.to_le_bytes());
    out.extend_from_slice(&0u16.to_le_bytes());
    std::fs::write(zip, &out).map_err(|e| format!("{}: {e}", zip.display()))?;
    Ok(u64::try_from(out.len()).unwrap_or(u64::MAX))
}

#[cfg(test)]
mod tests {
    use std::io::Read;

    use super::write_dir;

    fn le16(b: &[u8], at: usize) -> usize {
        usize::from(u16::from_le_bytes([b[at], b[at + 1]]))
    }
    fn le32(b: &[u8], at: usize) -> u32 {
        u32::from_le_bytes([b[at], b[at + 1], b[at + 2], b[at + 3]])
    }

    #[test]
    fn sizes_and_counts_past_the_classic_fields_are_refused_not_wrapped() {
        // No allocation: the checks see only the numbers.
        assert_eq!(super::u32_of(0xFFFF_FFFE, "size"), Ok(0xFFFF_FFFE));
        for over in [0xFFFF_FFFF, 1 << 32, (1 << 32) + 1, u64::MAX] {
            let e = super::u32_of(over, "size").unwrap_err();
            assert!(e.contains("ZIP limit"), "{e}");
        }
        assert_eq!(super::u16_of(0xFFFF, "entries"), Ok(0xFFFF));
        assert!(super::u16_of(0x1_0000, "entries").is_err());
        assert!(super::u16_of(1 << 32, "entries").is_err());
    }

    #[test]
    fn a_folder_zips_and_reads_back_byte_for_byte() {
        let base = std::env::temp_dir().join(format!("render-bench-zip-{}", std::process::id()));
        let dir = base.join("results");
        std::fs::create_dir_all(dir.join("logs")).unwrap();
        std::fs::write(dir.join("summary.md"), "# Results\n".repeat(50)).unwrap();
        std::fs::write(dir.join("logs").join("a.txt"), [0u8, 1, 2, 255]).unwrap();
        let zip = base.join("results.zip");
        let size = write_dir(&dir, &zip, 1_797_294_754).unwrap();
        let bytes = std::fs::read(&zip).unwrap();
        assert_eq!(u64::try_from(bytes.len()).unwrap(), size);
        // The end record names two entries and where the directory starts.
        let end = bytes.len() - 22;
        assert_eq!(le32(&bytes, end), 0x0605_4b50);
        assert_eq!(le16(&bytes, end + 10), 2);
        let mut at = usize::try_from(le32(&bytes, end + 16)).unwrap();
        let mut seen = Vec::new();
        for _ in 0..2 {
            assert_eq!(le32(&bytes, at), 0x0201_4b50);
            let crc = le32(&bytes, at + 16);
            let packed = usize::try_from(le32(&bytes, at + 20)).unwrap();
            let name_len = le16(&bytes, at + 28);
            let local = usize::try_from(le32(&bytes, at + 42)).unwrap();
            let name = String::from_utf8(bytes[at + 46..at + 46 + name_len].to_vec()).unwrap();
            let data_at = local + 30 + le16(&bytes, local + 26) + le16(&bytes, local + 28);
            let mut data = Vec::new();
            flate2::read::DeflateDecoder::new(&bytes[data_at..data_at + packed])
                .read_to_end(&mut data)
                .unwrap();
            assert_eq!(crc32fast::hash(&data), crc);
            seen.push((name, data));
            at += 46 + name_len;
        }
        assert_eq!(seen[0].0, "results/logs/a.txt");
        assert_eq!(seen[0].1, vec![0u8, 1, 2, 255]);
        assert_eq!(seen[1].0, "results/summary.md");
        assert_eq!(seen[1].1, "# Results\n".repeat(50).into_bytes());
        std::fs::remove_dir_all(&base).unwrap();
    }
}
