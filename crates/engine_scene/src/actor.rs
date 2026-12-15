//! How Patina names who made a change, in audits, history entries, project-creation history
//! and upgrade records (ADR-0014 Phase 0). An actor is a label a client reports, not an
//! identity: nothing authenticates it.
//!
//! One spelling per kind of actor:
//! - Studio is [`STUDIO`];
//! - an MCP client over stdio is `stdio:<client name>` ([`stdio`]);
//! - a `patina-mcp --batch` command file is [`BATCH`].

/// Studio.
pub const STUDIO: &str = "studio";

/// A `patina-mcp --batch` command file.
pub const BATCH: &str = "batch";

/// The most characters of a client's self-reported name an actor keeps.
pub const MAX_CLIENT_NAME_CHARS: usize = 100;

/// An MCP client over stdio, named by the `clientInfo.name` it sent: `stdio:<name>`, cut to
/// [`MAX_CLIENT_NAME_CHARS`] characters.
#[must_use]
pub fn stdio(client: &str) -> String {
    format!(
        "stdio:{}",
        client
            .chars()
            .take(MAX_CLIENT_NAME_CHARS)
            .collect::<String>()
    )
}

#[cfg(test)]
mod tests {
    #[test]
    fn a_stdio_client_s_name_is_cut_by_characters() {
        assert_eq!(super::stdio("agent"), "stdio:agent");
        let long = "é".repeat(150);
        assert_eq!(super::stdio(&long), format!("stdio:{}", "é".repeat(100)));
    }
}
