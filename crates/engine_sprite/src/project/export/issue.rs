//! Export diagnostics are built where the check fails. The message is for people.
use super::{MAX_EXPORT_BYTES, files};
use serde::Serialize;

/// A refusal shared by the Export window, MCP and the Rust caller.
/// Scene IDs use canonical decimal strings, as in other editor responses.
#[derive(Clone, Debug, PartialEq, Eq, Serialize)]
pub struct ExportIssue {
    pub code: &'static str,
    pub path: String,
    pub entity: Option<String>,
    pub component: Option<String>,
    pub asset: Option<String>,
    pub expected: String,
    pub got: String,
    pub message: String,
    pub hint: String,
}

impl std::fmt::Display for ExportIssue {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(&self.message)
    }
}

impl std::error::Error for ExportIssue {}

impl ExportIssue {
    /// Construct a diagnostic for a host-side export failure.
    pub fn new(
        code: &'static str,
        path: impl Into<String>,
        message: impl Into<String>,
        hint: impl Into<String>,
    ) -> Box<Self> {
        let message = message.into();
        Box::new(Self {
            code,
            path: path.into(),
            entity: None,
            component: None,
            asset: None,
            expected: "a successful export operation".into(),
            got: message.clone(),
            message,
            hint: hint.into(),
        })
    }

    pub fn unsupported_target(reason: &str) -> Box<Self> {
        Self::new(
            "unsupported_target",
            "target",
            reason,
            "Choose a target available on this host OS.",
        )
        .values("a target supported by this host", reason)
    }

    pub fn player_unavailable(message: String) -> Box<Self> {
        Self::new(
            "player_unavailable",
            "player",
            message,
            "Install a complete Patina SDK or build the player the message names.",
        )
        .values(
            "an installed player for this scene",
            "no matching installation",
        )
    }

    pub(super) fn values(
        mut self: Box<Self>,
        expected: impl Into<String>,
        got: impl Into<String>,
    ) -> Box<Self> {
        self.expected = expected.into();
        self.got = got.into();
        self
    }

    pub(super) fn at(mut self: Box<Self>, id: u64, component: &str) -> Box<Self> {
        self.path = format!("scene/entities/{id}");
        self.with_owner(id, component)
    }

    pub(super) fn with_owner(mut self: Box<Self>, id: u64, component: &str) -> Box<Self> {
        self.entity = Some(id.to_string());
        if !component.is_empty() {
            self.component = Some(component.to_owned());
        }
        self
    }

    pub(super) fn asset(mut self: Box<Self>, asset: &str) -> Box<Self> {
        self.asset = Some(asset.to_owned());
        self
    }

    pub(super) fn component(id: u64, name: &str, message: impl Into<String>) -> Box<Self> {
        let mut issue = Self::new(
            "export_component_invalid",
            "scene",
            message,
            "Correct the component settings in the scene or its prefab.",
        )
        .at(id, name);
        issue.expected = format!("valid {name} settings");
        issue
    }

    pub(super) fn file(error: files::ReadError) -> Box<Self> {
        use files::ReadKind;
        let (code, expected, got, hint) = match error.kind {
            ReadKind::Missing => (
                "export_asset_missing",
                "an existing project file",
                "missing",
                "Restore the asset or update its reference.",
            ),
            ReadKind::BadPath => (
                "export_asset_bad_path",
                "a regular project file reached without symlinks",
                "invalid path",
                "Use a relative path inside the project without symlinks.",
            ),
            ReadKind::TooLarge => (
                "export_asset_too_large",
                "a file within the import limit",
                "over the limit",
                "Reduce the asset size or split it into smaller files.",
            ),
            ReadKind::Unreadable => (
                "export_asset_unreadable",
                "a readable project file",
                "read failed",
                "Check that the file is accessible and readable.",
            ),
            ReadKind::Changed => return Self::changed(&error.asset, error.message),
        };
        let expected = error
            .limit
            .filter(|_| matches!(error.kind, ReadKind::TooLarge))
            .map_or_else(|| expected.to_owned(), |n| format!("at most {n} bytes"));
        Self::new(code, format!("assets/{}", error.asset), error.message, hint)
            .asset(&error.asset)
            .values(expected, got)
    }

    pub(super) fn changed(asset: &str, message: String) -> Box<Self> {
        Self::new(
            "export_asset_changed",
            format!("assets/{asset}"),
            message,
            "Finish editing the asset and retry export.",
        )
        .asset(asset)
        .values("unchanged source file", "source changed during export")
    }

    pub(super) fn project(error: std::io::Error) -> Box<Self> {
        Self::new(
            "export_project_unreadable",
            "project",
            error.to_string(),
            "Open a readable project directory.",
        )
        .values("a readable project directory", error.kind().to_string())
    }

    pub(super) fn too_big() -> Box<Self> {
        Self::new(
            "export_too_large",
            "exports",
            "export exceeds 768 MiB",
            "Reduce the total size of the game files.",
        )
        .values(
            format!("at most {MAX_EXPORT_BYTES} bytes"),
            "over the export limit",
        )
    }

    pub(super) fn destination(message: impl ToString) -> Box<Self> {
        let mut issue = Self::new(
            "export_destination",
            "exports",
            message.to_string(),
            "Check the project lock and the exports directory. Move conflicting files aside.",
        );
        issue.expected = "a writable project export directory".into();
        issue
    }

    pub(super) fn write(path: &str, error: impl ToString) -> Box<Self> {
        let mut issue = Self::new(
            "export_write_failed",
            format!("exports/{path}"),
            error.to_string(),
            "Check available disk space and write permissions, then retry.",
        );
        issue.expected = "a writable export file or directory".into();
        issue
    }

    pub(super) fn player(message: impl ToString) -> Box<Self> {
        let mut issue = Self::new(
            "export_player_unreadable",
            "player",
            message.to_string(),
            "Check the player path, files and permissions or reinstall the SDK.",
        );
        issue.expected = "a complete readable player".into();
        issue
    }

    pub(super) fn invalid_sprite(asset: &str, error: super::super::OpenError) -> Box<Self> {
        match error {
            super::super::OpenError::File(e) => Self::file(e),
            super::super::OpenError::Sprite(message) => {
                let mut issue = Self::new(
                    "export_sprite_invalid",
                    "scene",
                    message,
                    "Open the sprite in the importer and correct the document or its sources.",
                )
                .asset(asset);
                issue.expected = "a valid sprite document or native tilemap".into();
                issue
            }
        }
    }

    pub(super) fn internal(error: impl ToString) -> Box<Self> {
        Self::new(
            "internal",
            "scene",
            error.to_string(),
            "Report this export serialization or platform error.",
        )
    }

    pub(super) fn reserved(asset: &str, message: impl Into<String>) -> Box<Self> {
        Self::new(
            "export_path_reserved",
            format!("assets/{asset}"),
            message,
            "Rename the project file and update its references.",
        )
        .asset(asset)
        .values("a path outside the player's reserved files", asset)
    }

    pub(super) fn count(what: &str) -> Box<Self> {
        Self::new(
            "export_count_limit",
            "scene",
            format!("too many {what} to export"),
            format!("Reduce the number of {what}."),
        )
        .values(format!("at most {} {what}", u32::MAX), "count exceeds u32")
    }
}
