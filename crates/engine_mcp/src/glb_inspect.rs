//! MCP `glb_inspect` specialist tool (`E4`, `#5451`).
//!
//! Shares the exact GPU-free `engine_mesh::inspect_authored_glb` validation and fixed-width
//! inspection report with Patina Studio's `.glb` Inspector tab.
#![warn(
    clippy::cast_possible_truncation,
    clippy::cast_possible_wrap,
    clippy::cast_sign_loss,
    clippy::cast_precision_loss,
    clippy::cast_lossless
)]

use std::fs;
use std::io::Read;
use std::path::Path;

use engine_mesh::gltf_loader::{
    GlbInspectFailure, MAX_GLB_FILE_BYTES, check_glb_file_bytes, inspect_authored_glb,
};
use engine_scene::project_path::{MAX_PROJECT_PATH_BYTES, confined_join};
use serde::Deserialize;
use serde_json::{Value, json};

use crate::schema::{Access, Tool};
use crate::session::{ToolResult, arguments, failure};

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Args {
    path: String,
}

pub(crate) fn tool() -> Tool {
    Tool {
        name: "glb_inspect",
        access: Access::Read,
        description: "Inspect a project .glb 3D model as Studio's .glb Inspector tab does.",
        input: json!({
            "type": "object",
            "additionalProperties": false,
            "required": ["path"],
            "properties": {
                "path": {
                    "type": "string",
                    "minLength": 1,
                    "maxLength": MAX_PROJECT_PATH_BYTES,
                    "description": "Project-relative .glb file path."
                }
            }
        }),
    }
}

fn refusal_value(f: GlbInspectFailure) -> Value {
    let mut err = failure(f.code, f.message, &f.path, f.hint);
    err["expected"] = json!(f.expected);
    err["got"] = json!(f.got);
    if matches!(
        f.code,
        "glb_not_found" | "not_a_glb_file" | "path_outside_project" | "glb_not_regular_file"
    ) {
        err["repair"] = json!({"tool": "project_files", "arguments": {}});
    }
    err
}

fn clip_echo(s: &str) -> String {
    let mut chars = s.chars();
    let head: String = chars.by_ref().take(256).collect();
    if chars.next().is_some() {
        format!("{head}…")
    } else {
        head
    }
}

/// Validates and inspects a confined project-relative `.glb` file.
pub(crate) fn inspect(root: &Path, args: Value) -> ToolResult {
    let a: Args = arguments(args)?;
    let rel_path = a.path.as_str();
    let echoed = clip_echo(rel_path);

    let full_path = confined_join(root, rel_path).map_err(|reason| {
        refusal_value(GlbInspectFailure {
            code: "path_outside_project",
            message: format!("Project files stay inside the project: {reason}.").into_boxed_str(),
            path: echoed.as_str().into(),
            expected: "a project-relative .glb path inside the project folder".into(),
            got: echoed.as_str().into(),
            hint: "Use a project-relative path without `..`, an absolute root or a link out of the project.",
        })
    })?;

    if !rel_path.to_ascii_lowercase().ends_with(".glb") {
        return Err(refusal_value(GlbInspectFailure {
            code: "not_a_glb_file",
            message: format!("`{echoed}` does not have a `.glb` extension.").into_boxed_str(),
            path: echoed.as_str().into(),
            expected: "a binary glTF 2.0 path ending in `.glb`".into(),
            got: echoed.into_boxed_str(),
            hint: "Pass a `.glb` asset path listed by `project_files`.",
        }));
    }

    let meta = fs::symlink_metadata(&full_path).map_err(|err| {
        if err.kind() == std::io::ErrorKind::NotFound {
            refusal_value(GlbInspectFailure {
                code: "glb_not_found",
                message: format!("`.glb` file `{rel_path}` was not found in the project.")
                    .into_boxed_str(),
                path: rel_path.into(),
                expected: "an existing `.glb` file inside the project".into(),
                got: "missing".into(),
                hint: "Check `project_files` for available `.glb` assets.",
            })
        } else {
            refusal_value(GlbInspectFailure {
                code: "glb_unreadable",
                message: format!("Could not read metadata for `{rel_path}`: {err}")
                    .into_boxed_str(),
                path: rel_path.into(),
                expected: "a readable regular `.glb` file".into(),
                got: err.to_string().into_boxed_str(),
                hint: "Verify file permissions and retry.",
            })
        }
    })?;

    let ft = meta.file_type();
    if ft.is_symlink() || !ft.is_file() {
        let kind_label = if ft.is_symlink() {
            "symlink"
        } else if ft.is_dir() {
            "directory"
        } else {
            "non-regular file"
        };
        return Err(refusal_value(GlbInspectFailure {
            code: "glb_not_regular_file",
            message: format!(
                "`{rel_path}` is a {kind_label}; `.glb` inspection requires a regular file."
            )
            .into_boxed_str(),
            path: rel_path.into(),
            expected: "a regular `.glb` file".into(),
            got: kind_label.into(),
            hint: "Replace the entry with a regular `.glb` file inside the project.",
        }));
    }

    if let Err(err) = check_glb_file_bytes(meta.len()) {
        return Err(refusal_value(GlbInspectFailure::from_gltf_error(&err)));
    }

    let file = fs::File::open(&full_path).map_err(|err| {
        refusal_value(GlbInspectFailure {
            code: "glb_unreadable",
            message: format!("Could not open `{rel_path}`: {err}").into_boxed_str(),
            path: rel_path.into(),
            expected: "a readable regular `.glb` file".into(),
            got: err.to_string().into_boxed_str(),
            hint: "Verify file permissions and retry.",
        })
    })?;

    let open_meta = file.metadata().map_err(|err| {
        refusal_value(GlbInspectFailure {
            code: "glb_unreadable",
            message: format!("Could not inspect open file `{rel_path}`: {err}").into_boxed_str(),
            path: rel_path.into(),
            expected: "a regular `.glb` file".into(),
            got: err.to_string().into_boxed_str(),
            hint: "Verify file permissions and retry.",
        })
    })?;
    if !open_meta.is_file() || !engine_scene::document::same_file(&meta, &open_meta) {
        return Err(refusal_value(GlbInspectFailure {
            code: "glb_not_regular_file",
            message: format!("`{rel_path}` changed while opening or is not a regular file.")
                .into_boxed_str(),
            path: rel_path.into(),
            expected: "a stable regular `.glb` file inside the project".into(),
            got: "replaced or non-regular file".into(),
            hint: "Replace the entry with a regular `.glb` file inside the project and retry.",
        }));
    }
    if let Err(err) = check_glb_file_bytes(open_meta.len()) {
        return Err(refusal_value(GlbInspectFailure::from_gltf_error(&err)));
    }

    let cap_plus_one = MAX_GLB_FILE_BYTES.saturating_add(1);
    let initial_cap = usize::try_from(open_meta.len().min(MAX_GLB_FILE_BYTES)).unwrap_or(0);
    let mut bytes = Vec::with_capacity(initial_cap);
    file.take(cap_plus_one)
        .read_to_end(&mut bytes)
        .map_err(|err| {
            refusal_value(GlbInspectFailure {
                code: "glb_unreadable",
                message: format!("Failed reading `{rel_path}`: {err}").into_boxed_str(),
                path: rel_path.into(),
                expected: "readable `.glb` bytes".into(),
                got: err.to_string().into_boxed_str(),
                hint: "Verify the `.glb` file on disk and retry.",
            })
        })?;

    let report = inspect_authored_glb(&bytes).map_err(refusal_value)?;
    let mut out = serde_json::to_value(report).map_err(|err| {
        failure(
            "glb_serialize_failed",
            format!("Failed serializing `.glb` report: {err}"),
            rel_path,
            "Retry `glb_inspect`.",
        )
    })?;
    if let Some(obj) = out.as_object_mut() {
        obj.insert("path".to_owned(), json!(rel_path));
    }
    Ok(out)
}
