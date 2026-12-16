//! Operator-supplied admission for this process. Keep file contents out of diagnostics.
use engine_net::{AuthRefusal, Authenticator, ConnectionFacts, MAX_AUTH_TICKET_BYTES, PlayerId};
use ring::digest::{Digest, SHA256, digest};
use std::{fs, io::Read, path::Path};
use subtle::{ConditionallySelectable, ConstantTimeEq};

const MAX_FILE_BYTES: u64 = 1 << 20;
const MAX_ENTRIES: u32 = 1024;
/// The shortest ticket a roster may list: 128 bits, so a ticket cannot be guessed one
/// connection at a time. An in-memory length, compared with decoded byte counts only.
const MIN_TICKET_BYTES: usize = 16;

/// Keep only fixed-size digests in the live table. Deliberately no Debug or Serialize.
pub(super) struct Tickets(Vec<(PlayerId, Digest)>);

#[cfg(unix)]
fn open_roster(path: &Path) -> std::io::Result<fs::File> {
    use rustix::fs::{Mode, OFlags, open};
    // A FIFO with no writer would block before we could inspect its handle.
    let flags = OFlags::RDONLY | OFlags::NONBLOCK | OFlags::NOCTTY | OFlags::CLOEXEC;
    Ok(open(path, flags, Mode::empty())?.into())
}

#[cfg(not(unix))]
fn open_roster(path: &Path) -> std::io::Result<fs::File> {
    let mut options = fs::File::options();
    #[cfg(windows)]
    {
        use std::os::windows::fs::OpenOptionsExt;
        // Allow opening a directory so it gets the same regular-file diagnostic.
        const FILE_FLAG_BACKUP_SEMANTICS: u32 = 0x0200_0000;
        options.custom_flags(FILE_FLAG_BACKUP_SEMANTICS);
    }
    options.read(true).open(path)
}

impl Tickets {
    pub(super) fn load(path: &Path) -> Result<Self, String> {
        let file = open_roster(path).map_err(|e| format!("cannot open --ticket-file: {e}"))?;
        Self::read_roster(file)
    }

    fn read_roster(file: fs::File) -> Result<Self, String> {
        // The directory entry can change. Judge and read the same open file.
        let metadata = file
            .metadata()
            .map_err(|e| format!("cannot inspect --ticket-file: {e}"))?;
        if !metadata.is_file() {
            return Err("--ticket-file must name a regular file".into());
        }
        if metadata.len() > MAX_FILE_BYTES {
            return Err(format!("--ticket-file exceeds {MAX_FILE_BYTES} bytes"));
        }
        // Keep the read bounded even if the file grows after inspection.
        let mut bytes = Vec::new();
        file.take(MAX_FILE_BYTES + 1)
            .read_to_end(&mut bytes)
            .map_err(|e| format!("cannot read --ticket-file: {e}"))?;
        let len = u64::try_from(bytes.len()).map_err(|_| "--ticket-file size overflow")?;
        if len > MAX_FILE_BYTES {
            return Err(format!("--ticket-file exceeds {MAX_FILE_BYTES} bytes"));
        }
        if len != metadata.len() {
            return Err("--ticket-file changed size while reading".into());
        }
        let text = std::str::from_utf8(&bytes).map_err(|_| "--ticket-file must be UTF-8")?;
        Self::parse(text)
    }

    fn parse(text: &str) -> Result<Self, String> {
        let mut table = Self(Vec::new());
        for (number, line) in (1u32..).zip(text.lines()) {
            if number > MAX_ENTRIES {
                return Err(format!("--ticket-file exceeds {MAX_ENTRIES} entries"));
            }
            let problem = |reason: &str| format!("--ticket-file line {number}: {reason}");
            let (id, hex) = line
                .split_once('\t')
                .ok_or_else(|| problem("expected player ID, a tab and a hex ticket"))?;
            let player = id
                .parse::<u64>()
                .ok()
                .filter(|value| *value != 0 && value.to_string() == id)
                .map(PlayerId)
                .ok_or_else(|| problem("expected a nonzero decimal u64 player ID"))?;
            if hex.is_empty()
                || !hex.len().is_multiple_of(2)
                || hex.len() / 2 > MAX_AUTH_TICKET_BYTES
            {
                return Err(problem(&format!(
                    "expected {MIN_TICKET_BYTES} to {MAX_AUTH_TICKET_BYTES} bytes in hex"
                )));
            }
            if hex.len() / 2 < MIN_TICKET_BYTES {
                return Err(problem(&format!(
                    "a ticket needs at least {MIN_TICKET_BYTES} bytes ({} hex digits); \
                     generate each one at random",
                    MIN_TICKET_BYTES * 2
                )));
            }
            if !hex.bytes().all(|b| b.is_ascii_hexdigit()) {
                return Err(problem("invalid hex ticket"));
            }
            let bytes = (0..hex.len())
                .step_by(2)
                .map(|i| u8::from_str_radix(&hex[i..i + 2], 16))
                .collect::<Result<Vec<_>, _>>()
                .map_err(|_| problem("invalid hex ticket"))?;
            if table.0.iter().any(|(p, _)| *p == player) {
                return Err(problem("duplicate player ID"));
            }
            let hash = digest(&SHA256, &bytes);
            if table.lookup(&hash).is_some() {
                return Err(problem("duplicate ticket"));
            }
            table.0.push((player, hash));
        }
        if table.0.is_empty() {
            return Err("--ticket-file is empty".into());
        }
        Ok(table)
    }

    // Compare equal-length digests and visit every entry, including after a match.
    fn lookup(&self, candidate: &Digest) -> Option<PlayerId> {
        let mut id = 0u64;
        for (player, hash) in &self.0 {
            id.conditional_assign(&player.0, hash.as_ref().ct_eq(candidate.as_ref()));
        }
        (id != 0).then_some(PlayerId(id))
    }
}

impl Authenticator for Tickets {
    fn verify(&mut self, ticket: &[u8], _: &ConnectionFacts) -> Result<PlayerId, AuthRefusal> {
        if (MIN_TICKET_BYTES..=MAX_AUTH_TICKET_BYTES).contains(&ticket.len())
            && let Some(player) = self.lookup(&digest(&SHA256, ticket))
        {
            return Ok(player);
        }
        Err(AuthRefusal {
            code: "invalid_ticket",
            message: "Ticket not accepted.".into(),
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use engine_net::{NET_API_VERSION, PeerId, SessionMessage, TransportSecurity};

    #[cfg(unix)]
    #[test]
    fn special_files_are_opened_nonblocking_before_inspection() {
        use rustix::fs::{OFlags, fcntl_getfl};
        let file = open_roster(Path::new("/dev/null")).unwrap();
        assert!(fcntl_getfl(&file).unwrap().contains(OFlags::NONBLOCK));
        assert!(Tickets::read_roster(file).is_err_and(|e| e.contains("regular file")));
    }

    #[cfg(unix)]
    #[test]
    fn replacing_the_path_after_open_does_not_redirect_the_roster() {
        let mut nonce = [0; 8];
        getrandom::getrandom(&mut nonce).unwrap();
        let dir = std::env::temp_dir().join(format!("patina-roster-{}", u64::from_le_bytes(nonce)));
        fs::create_dir(&dir).unwrap();
        let path = dir.join("roster");
        let replacement = dir.join("next");
        let ticket = "ab".repeat(MIN_TICKET_BYTES);
        fs::write(&path, format!("1\t{ticket}\n")).unwrap();
        fs::write(&replacement, format!("2\t{ticket}\n")).unwrap();

        // Swap equal-length files exactly between the production open and handle inspection.
        let opened = open_roster(&path).unwrap();
        fs::rename(&replacement, &path).unwrap();
        let original = Tickets::read_roster(opened);
        let current = Tickets::load(&path);
        fs::remove_file(&path).unwrap();
        fs::remove_dir(&dir).unwrap();
        let bytes = [0xab; MIN_TICKET_BYTES];
        assert_eq!(original.unwrap().verify(&bytes, &facts()), Ok(PlayerId(1)));
        assert_eq!(current.unwrap().verify(&bytes, &facts()), Ok(PlayerId(2)));
    }

    fn facts() -> ConnectionFacts {
        ConnectionFacts {
            peer: PeerId(1),
            remote_label: "test".into(),
            protocol_version: NET_API_VERSION,
            schema_hash: 0,
            content_hash: 0,
            security: TransportSecurity::InProcess,
        }
    }

    #[test]
    fn the_public_test_key_is_only_for_loopback() {
        // Argument validation only. No socket is opened.
        let args = [
            "--dev-loopback-cert",
            "--ticket-file",
            "unused",
            "--bind",
            "0.0.0.0:0",
        ];
        assert!(
            super::super::parse_args(&args.map(str::to_owned))
                .is_err_and(|e| e.contains("requires a loopback --bind"))
        );
    }

    #[test]
    fn binary_tickets_match_full_width_ids_independently_of_order() {
        let mut bytes = [0u8; MAX_AUTH_TICKET_BYTES];
        getrandom::getrandom(&mut bytes).unwrap();
        let hex: String = bytes.iter().map(|b| format!("{b:02X}")).collect();
        let first = format!("{}\t{}", u64::MAX, &hex[..MIN_TICKET_BYTES * 2]);
        let last = format!("7\t{hex}");
        for text in [format!("{first}\r\n{last}"), format!("{last}\n{first}\n")] {
            let mut table = Tickets::parse(&text).unwrap();
            assert_eq!(
                table.verify(&bytes[..MIN_TICKET_BYTES], &facts()),
                Ok(PlayerId(u64::MAX))
            );
            assert_eq!(table.verify(&bytes, &facts()), Ok(PlayerId(7)));
            assert!(table.verify(&bytes[..bytes.len() - 1], &facts()).is_err());
        }
        let msg = SessionMessage::AuthTicket {
            is_resume: false,
            payload: bytes.to_vec(),
        };
        let encoded = msg.encode().unwrap();
        assert!(SessionMessage::decode(&encoded).is_ok_and(|decoded| decoded == msg));
    }

    #[test]
    fn size_checks_apply_before_lookup_and_before_transmission() {
        let mut oversized = vec![0; MAX_AUTH_TICKET_BYTES + 1];
        getrandom::getrandom(&mut oversized).unwrap();
        // Even a preloaded digest cannot bypass the authenticator's own size checks.
        for input in [&[][..], &oversized[..MIN_TICKET_BYTES - 1], &oversized[..]] {
            let mut table = Tickets(vec![(PlayerId(1), digest(&SHA256, input))]);
            assert!(table.verify(input, &facts()).is_err());
        }
        assert!(
            SessionMessage::AuthTicket {
                is_resume: false,
                payload: oversized
            }
            .encode()
            .is_err()
        );
    }

    #[test]
    fn a_ticket_shorter_than_sixteen_bytes_is_refused_without_echoing_it() {
        let short = "ab".repeat(MIN_TICKET_BYTES - 1);
        let refusal = Tickets::parse(&format!("1\t{short}\n")).err().unwrap();
        assert!(refusal.contains("line 1"), "{refusal}");
        assert!(
            refusal.contains("at least 16 bytes (32 hex digits)"),
            "{refusal}"
        );
        assert!(!refusal.contains(&short), "{refusal}");
        let enough = "ab".repeat(MIN_TICKET_BYTES);
        let mut table = Tickets::parse(&format!("1\t{enough}\n")).unwrap();
        assert_eq!(
            table.verify(&[0xab; MIN_TICKET_BYTES], &facts()),
            Ok(PlayerId(1))
        );
    }
}
