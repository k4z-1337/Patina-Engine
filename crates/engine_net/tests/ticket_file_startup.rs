#![cfg(all(feature = "quic", not(target_family = "wasm")))]
#![forbid(unsafe_code)]

use std::fs;
use std::path::PathBuf;
use std::process::Command;

struct Fixture(PathBuf);

impl Drop for Fixture {
    fn drop(&mut self) {
        let _ = fs::remove_file(self.0.join("tickets"));
        let _ = fs::remove_dir(&self.0);
    }
}

fn random_hex() -> String {
    let mut bytes = [0; 16];
    getrandom::getrandom(&mut bytes).unwrap();
    bytes.iter().map(|b| format!("{b:02x}")).collect()
}

#[test]
fn ticket_file_startup_refuses_invalid_configuration_without_revealing_tickets() {
    let dir = PathBuf::from(env!("CARGO_TARGET_TMPDIR")).join(random_hex());
    fs::create_dir(&dir).unwrap();
    let fixture = Fixture(dir);
    let file = fixture.0.join("tickets");
    let marker = random_hex();
    let first = random_hex();
    let second = random_hex();

    let refused = |args: &[&str], reason: &str| {
        let mut command = Command::new(env!("CARGO_BIN_EXE_patina-net-server"));
        command
            .args(["--bind", "127.0.0.1:0", "--dev-loopback-cert"])
            .args(["--max-ticks", "1"])
            .args(args);
        let output = command.output().unwrap();
        assert_eq!(output.status.code(), Some(1), "expected refusal: {reason}");
        assert!(output.stdout.is_empty(), "unexpected startup output");
        let stderr = String::from_utf8_lossy(&output.stderr);
        assert!(stderr.contains("--ticket-file"));
        assert!(stderr.contains(reason), "expected diagnostic: {reason}");
        // The first 30 hex digits also cover the 15-byte ticket written below.
        assert!(
            !stderr.contains(&marker)
                && !stderr.contains(&first[..30])
                && !stderr.contains(&second[..30])
        );
    };

    let path = file.to_str().unwrap();
    let args = ["--ticket-file", path];
    refused(&args, "cannot open");
    refused(&["--ticket-file"], "missing path");
    refused(&["--ticket-file", "--dev-browser-cert"], "missing path");
    refused(&["--preset", "--ticket-file"], "missing value before");
    refused(
        &["--ticket-file", fixture.0.to_str().unwrap()],
        "regular file",
    );
    refused(&[&format!("--ticket-file={marker}")], "--ticket-file");
    let good = format!("1\t{first}\n");
    fs::write(&file, &good).unwrap();
    refused(&["--ticket-file", path, "--ticket-file", path], "only once");
    refused(
        &["--ticket-file", path, "--ws-fallback-bind", "127.0.0.1:0"],
        "--ws-fallback-bind",
    );

    // Never let shutdown overwrite the server's admission file.
    refused(
        &["--ticket-file", path, "--export-replay", path],
        "--export-replay",
    );
    assert!(fs::read_to_string(&file).unwrap() == good);

    let invalid = |contents: &str, reason: &str| {
        fs::write(&file, contents).unwrap();
        refused(&args, reason);
    };
    invalid("", "empty");
    invalid(&format!("{good}2\t"), "line 2");
    invalid(&format!("{good}2\t{second}zz"), "invalid hex");
    // 15 random bytes: refused at startup, naming the minimum but never the ticket.
    invalid(&format!("{good}2\t{}", &second[..30]), "at least 16 bytes");
    invalid(
        &format!("{good}2\t{}", first.to_uppercase()),
        "duplicate ticket",
    );
    for bad_id in ["0", "+1", "01", "18446744073709551616", ""] {
        invalid(&format!("{bad_id}\t{first}"), "line 1");
    }
    invalid(&format!("{good}2\t{second}z\n"), "line 2");
    invalid(&format!("{good}2\t{}ff", second.repeat(256)), "line 2");
    invalid(&format!("{good}2\t{first}"), "duplicate ticket");
    invalid(&format!("{good}1\t{second}"), "duplicate player");
    let oversized = format!("{good}{}", " ".repeat(1_048_577 - good.len()));
    invalid(&oversized, "exceeds");
    let too_many: String = (1..=1025)
        .map(|id| format!("{id}\t{first}{id:04x}\n"))
        .collect();
    invalid(&too_many, "exceeds");
}
