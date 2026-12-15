//! Version 4 world edits. A patch starts with the SHA-256 of the result,
//! then the old length, new length and length of the unchanged suffix.
//! Copy the common-sized prefix, zero-fill growth, align the suffix to the
//! new end, then overwrite increasing non-overlapping runs (offset, length,
//! literal bytes). All lengths and offsets are little-endian u64.
use super::{MAX_CHECKPOINT_BYTES, MAX_REPLAY_FRAME_EVENT_BYTES, REPLAY_EVENT_OVERHEAD_BYTES};
use crate::sim_hook::{decode_b64, encode_b64};
use crate::traits::NetError;
use engine_core::digest::sha256_bytes;

const HASH: usize = 32;
const RUN_HEADER: usize = 16;
const MAX_TEXT: usize = MAX_REPLAY_FRAME_EVENT_BYTES - REPLAY_EVENT_OVERHEAD_BYTES;
const MAX_RAW: usize = MAX_TEXT / 4 * 3;

/// Return None if a full restore is at least as compact, or this edit
/// cannot fit a frame. Both inputs have passed the checkpoint size limit.
pub(super) fn encode(before: &[u8], after: &[u8]) -> Option<String> {
    if before.len() > MAX_CHECKPOINT_BYTES || after.len() > MAX_CHECKPOINT_BYTES {
        return None;
    }
    let suffix = if before.len() == after.len() {
        0
    } else {
        before
            .iter()
            .rev()
            .zip(after.iter().rev())
            .take_while(|(a, b)| a == b)
            .count()
    };
    let mut raw = vec![0; HASH];
    for length in [before.len(), after.len(), suffix] {
        raw.extend_from_slice(&u64::try_from(length).ok()?.to_le_bytes());
    }
    let old = &before[..before.len() - suffix];
    let new = &after[..after.len() - suffix];
    let mut start = None;
    let mut end = 0;
    // Coalesce nearby changes when another run header would cost more.
    let mut emit = |at: usize, end: usize| {
        let literal = new.get(at..end)?;
        let total = raw
            .len()
            .checked_add(RUN_HEADER)?
            .checked_add(literal.len())?;
        if total > MAX_RAW || total >= after.len() {
            return None;
        }
        raw.extend_from_slice(&u64::try_from(at).ok()?.to_le_bytes());
        raw.extend_from_slice(&u64::try_from(literal.len()).ok()?.to_le_bytes());
        raw.extend_from_slice(literal);
        Some(())
    };
    for (i, &value) in new.iter().enumerate() {
        if old.get(i).copied() == Some(value) {
            continue;
        }
        if let Some(at) = start
            && i.checked_sub(end)? > RUN_HEADER
        {
            emit(at, end)?;
            start = None;
        }
        start.get_or_insert(i);
        end = i.checked_add(1)?;
    }
    if let Some(at) = start {
        emit(at, end)?;
    }
    if raw.len().div_ceil(3) >= after.len().div_ceil(3) {
        return None;
    }
    raw[..HASH].copy_from_slice(&sha256_bytes(after));
    Some(encode_b64(&raw))
}

fn bad() -> NetError {
    NetError::Malformed {
        reason: "invalid replay checkpoint patch".into(),
    }
}

fn take<'a>(bytes: &mut &'a [u8], n: usize) -> Result<&'a [u8], NetError> {
    let (part, rest) = bytes.split_at_checked(n).ok_or_else(bad)?;
    *bytes = rest;
    Ok(part)
}

fn bounded(bytes: &mut &[u8]) -> Result<usize, NetError> {
    let n = u64::from_le_bytes(take(bytes, 8)?.try_into().map_err(|_| bad())?);
    if n > u64::try_from(MAX_CHECKPOINT_BYTES).map_err(|_| bad())? {
        return Err(bad());
    }
    usize::try_from(n).map_err(|_| bad())
}

/// Validate the run stream at load without expanding a checkpoint.
/// During replay apply it only to a bounded, same-sized base and verify
/// the complete result before handing any bytes to the simulation.
pub(super) fn decode(text: &str, base: Option<Vec<u8>>) -> Result<Option<Vec<u8>>, NetError> {
    if text.len() > MAX_TEXT {
        return Err(bad());
    }
    let raw = decode_b64(text)?;
    let mut bytes = raw.as_slice();
    let digest = take(&mut bytes, HASH)?;
    let old = bounded(&mut bytes)?;
    let new = bounded(&mut bytes)?;
    let suffix = bounded(&mut bytes)?;
    let from = old.checked_sub(suffix).ok_or_else(bad)?;
    let to = new.checked_sub(suffix).ok_or_else(bad)?;
    let mut output = base;
    if let Some(buf) = &mut output {
        if buf.len() != old {
            return Err(bad());
        }
        buf.resize(old.max(new), 0);
        buf.copy_within(from..old, to);
        buf.truncate(new);
        if to > from {
            buf[from..to].fill(0);
        }
    }
    let mut end = 0;
    while !bytes.is_empty() {
        let at = bounded(&mut bytes)?;
        let len = bounded(&mut bytes)?;
        if len == 0 || at < end {
            return Err(bad());
        }
        end = at.checked_add(len).filter(|&n| n <= to).ok_or_else(bad)?;
        let literal = take(&mut bytes, len)?;
        if let Some(buf) = &mut output {
            buf[at..end].copy_from_slice(literal);
        }
    }
    if let Some(buf) = &output
        && sha256_bytes(buf) != digest
    {
        return Err(NetError::Malformed {
            reason: "replay patch result does not match its checkpoint digest".into(),
        });
    }
    Ok(output)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn sparse_changes_insertions_deletions_and_over_budget_replacements() {
        let base: Vec<u8> = (0..=255).cycle().take(MAX_CHECKPOINT_BYTES - 128).collect();
        let mut inserted = base.clone();
        inserted.splice(32768..32768, [11, 22, 33]);
        inserted[8] = 99;
        let mut sparse = base.clone();
        for i in (0..base.len()).step_by(4096) {
            sparse[i] ^= 32;
        }
        for (before, after) in [
            (&base, &inserted),
            (&inserted, &base),
            (&base, &sparse),
            (&base, &base),
        ] {
            let patch = encode(before, after).unwrap();
            assert!(patch.len() < 2048);
            assert!(decode(&patch, None).unwrap().is_none());
            assert_eq!(
                decode(&patch, Some(before.clone())).unwrap().as_ref(),
                Some(after)
            );
        }
        assert!(encode(&base, &vec![99; MAX_CHECKPOINT_BYTES]).is_none());
        assert!(encode(&base, b"tiny").is_none());
    }

    #[test]
    fn malformed_patches_never_restore_an_unverified_state() {
        let base = vec![0; 512];
        let mut after = base.clone();
        after[4] = 3;
        after[410] = 2;
        let text = encode(&base, &after).unwrap();
        let raw = decode_b64(&text).unwrap();
        // All offsets and lengths are bounded before conversion, on wasm32 too.
        for pos in [32, 40, 48, 56, 64] {
            for large in [262145, 1u64 << 32, (1u64 << 32) + 1, u64::MAX] {
                let mut bad = raw.clone();
                bad[pos..pos + 8].copy_from_slice(&large.to_le_bytes());
                assert!(decode(&encode_b64(&bad), None).is_err());
            }
        }
        for (pos, value) in [(48, 512u64), (56, 512), (64, 0), (73, 4)] {
            let mut bad = raw.clone();
            bad[pos..pos + 8].copy_from_slice(&value.to_le_bytes());
            assert!(decode(&encode_b64(&bad), None).is_err());
        }
        for n in 0..raw.len() {
            assert!(decode(&encode_b64(&raw[..n]), Some(base.clone())).is_err());
        }
        let mut bad = raw;
        bad[72] ^= 1;
        assert!(decode(&encode_b64(&bad), Some(base.clone())).is_err());
        assert!(decode(&text, Some(vec![1; 512])).is_err());
        assert!(decode(&text, Some(vec![0; 511])).is_err());
        assert!(decode(&"A".repeat(MAX_TEXT + 4), None).is_err());
    }
}
