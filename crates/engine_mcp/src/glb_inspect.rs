//! MCP `glb_inspect` specialist tool (`E4`, `#5451`, `#5486`).
//!
//! Shares the exact GPU-free `engine_mesh::inspect_authored_glb` validation and fixed-width
//! inspection report with Patina Studio's `.glb` Inspector tab, supporting deterministic
//! section/offset paging so every admitted `.glb` is inspectable in full over MCP within the
//! `1 MiB` wire reply envelope (`structuredContent` + `content` text).
#![warn(
    clippy::cast_possible_truncation,
    clippy::cast_possible_wrap,
    clippy::cast_sign_loss,
    clippy::cast_precision_loss,
    clippy::cast_lossless
)]

use std::fs;
use std::io::{self, Read, Write};
use std::path::Path;

use engine_mesh::gltf_loader::{
    GlbInspectFailure, GlbInspectionReport, MAX_GLB_FILE_BYTES, check_glb_file_bytes,
    inspect_authored_glb,
};
use engine_scene::project_path::{MAX_PROJECT_PATH_BYTES, confined_join};
use serde::{Deserialize, Serialize};
use serde_json::{Map, Value, json};

use crate::schema::{Access, Tool};
use crate::session::{ToolResult, arguments, failure};

/// Maximum serialized UTF-8 JSON byte payload for an MCP `glb_inspect` tool result envelope
/// (`protocol::tool_result(&data, None, false)`, covering both `structuredContent` and `content`
/// text after `f32 -> Value` conversion: `1 MiB`).
pub const MAX_GLB_INSPECT_REPLY_BYTES: u64 = 1_048_576;

/// Paged report array sections supported by `glb_inspect`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Deserialize, Serialize)]
#[serde(rename_all = "snake_case")]
pub(crate) enum GlbSection {
    Meshes,
    Materials,
    Images,
    Nodes,
    Diagnostics,
}

impl GlbSection {
    pub(crate) const ALL: [Self; 5] = [
        Self::Meshes,
        Self::Materials,
        Self::Images,
        Self::Nodes,
        Self::Diagnostics,
    ];

    pub(crate) const fn key(self) -> &'static str {
        match self {
            Self::Meshes => "meshes",
            Self::Materials => "materials",
            Self::Images => "images",
            Self::Nodes => "nodes",
            Self::Diagnostics => "diagnostics",
        }
    }
}

struct CountingWriter(u64);

impl Write for CountingWriter {
    fn write(&mut self, buf: &[u8]) -> io::Result<usize> {
        let chunk = u64::try_from(buf.len()).unwrap_or(u64::MAX);
        self.0 = self.0.saturating_add(chunk);
        Ok(buf.len())
    }

    fn flush(&mut self) -> io::Result<()> {
        Ok(())
    }
}

/// Measures the exact UTF-8 JSON byte count of the MCP `tools/call` `result` object
/// (`structuredContent` + `content[0].text` + `isError`) produced for `data`.
pub(crate) fn wire_tool_result_bytes(data: &Value) -> Result<u64, serde_json::Error> {
    let envelope = crate::protocol::tool_result(data, None, false);
    let mut counter = CountingWriter(0);
    serde_json::to_writer(&mut counter, &envelope)?;
    Ok(counter.0)
}

#[derive(Serialize)]
struct McpGlbReport<'a> {
    path: &'a str,
    #[serde(flatten)]
    report: &'a GlbInspectionReport,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Args {
    path: String,
    section: Option<GlbSection>,
    offset: Option<u32>,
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
                },
                "section": {
                    "enum": ["meshes", "materials", "images", "nodes", "diagnostics"],
                    "description": "Optional report array section to page through when a large model exceeds the 1 MiB reply cap."
                },
                "offset": {
                    "type": "integer",
                    "minimum": 0,
                    "maximum": u32::MAX,
                    "description": "Zero-based entry index within section (requires section; default 0)."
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
    if let Some(off) = a.offset
        && a.section.is_none()
    {
        let mut err = failure(
            "invalid_arguments",
            "`offset` requires `section` to select which `.glb` report array to page.",
            "offset",
            "Pass `section` (`meshes`, `materials`, `images`, `nodes`, or `diagnostics`) alongside `offset`, or omit `offset` for the overview report.",
        );
        err["expected"] =
            json!("section (`meshes`, `materials`, `images`, `nodes`, or `diagnostics`)");
        err["got"] = json!(off);
        return Err(err);
    }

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
    serialize_paged_report(
        rel_path,
        &report,
        a.section,
        a.offset,
        MAX_GLB_INSPECT_REPLY_BYTES,
    )
}

fn serialize_err(rel_path: &str, err: impl std::fmt::Display) -> Value {
    failure(
        "glb_serialize_failed",
        format!("Failed serializing `.glb` report: {err}"),
        rel_path,
        "Retry `glb_inspect`.",
    )
}

fn too_large_err(rel_path: &str, max_reply_bytes: u64) -> Value {
    refusal_value(GlbInspectFailure {
        code: "glb_report_too_large",
        message: format!(
            "Single `.glb` report entry for `{rel_path}` exceeds the {max_reply_bytes}-byte MCP reply budget."
        )
        .into_boxed_str(),
        path: rel_path.into(),
        expected: format!("MCP tool reply envelope of at most {max_reply_bytes} bytes")
            .into_boxed_str(),
        got: format!("more than {max_reply_bytes} bytes").into_boxed_str(),
        hint: "Request a smaller section or reduce oversized metadata on a single glTF entry.",
    })
}

fn section_len_u32(rel_path: &str, len: usize) -> Result<u32, Value> {
    u32::try_from(len).map_err(|_| {
        refusal_value(GlbInspectFailure {
            code: "gltf_limit_exceeded",
            message: format!("Section count in `{rel_path}` exceeds u32::MAX.").into_boxed_str(),
            path: rel_path.into(),
            expected: "count fitting in u32".into(),
            got: len.to_string().into_boxed_str(),
            hint: "Split or simplify the .glb asset.",
        })
    })
}

pub(crate) fn serialize_paged_report(
    rel_path: &str,
    report: &GlbInspectionReport,
    section: Option<GlbSection>,
    offset: Option<u32>,
    max_reply_bytes: u64,
) -> ToolResult {
    let mut full_val = serde_json::to_value(McpGlbReport {
        path: rel_path,
        report,
    })
    .map_err(|e| serialize_err(rel_path, e))?;

    let Some(sec) = section else {
        let full_bytes =
            wire_tool_result_bytes(&full_val).map_err(|e| serialize_err(rel_path, e))?;
        if full_bytes <= max_reply_bytes {
            return Ok(full_val);
        }

        // Full unpaged report exceeds `max_reply_bytes`: keep totals, `scene_bounds`, and fixed-width
        // counts, pack as many entries in canonical section order as fit under `max_reply_bytes`,
        // and publish fixed-width `u32` `next_offset` cursors for every section (`#5486` Item 1).
        let mut arrays: Vec<(GlbSection, Vec<Value>, u32)> =
            Vec::with_capacity(GlbSection::ALL.len());
        let mut sections_meta = Map::new();
        for s in GlbSection::ALL {
            let items = full_val
                .get_mut(s.key())
                .and_then(Value::as_array_mut)
                .map(std::mem::take)
                .unwrap_or_default();
            let total = section_len_u32(rel_path, items.len())?;
            let next_off = if total > 0 { json!(0_u32) } else { Value::Null };
            sections_meta.insert(
                s.key().to_owned(),
                json!({
                    "offset": 0_u32,
                    "returned": 0_u32,
                    "total": total,
                    "next_offset": next_off,
                }),
            );
            arrays.push((s, items, total));
        }
        full_val["truncated"] = json!(true);
        full_val["sections"] = Value::Object(sections_meta);

        let base_bytes =
            wire_tool_result_bytes(&full_val).map_err(|e| serialize_err(rel_path, e))?;
        if base_bytes > max_reply_bytes {
            return Err(too_large_err(rel_path, max_reply_bytes));
        }

        for (s, items, total) in arrays {
            if items.is_empty() {
                continue;
            }
            // Fast path: check if the entire section fits.
            full_val[s.key()] = Value::Array(items.clone());
            full_val["sections"][s.key()] = json!({
                "offset": 0_u32,
                "returned": total,
                "total": total,
                "next_offset": Value::Null,
            });
            let try_all =
                wire_tool_result_bytes(&full_val).map_err(|e| serialize_err(rel_path, e))?;
            if try_all <= max_reply_bytes {
                continue;
            }

            // Binary-search the largest prefix `0..items.len()` that fits within `max_reply_bytes`.
            let mut lo: usize = 0;
            let mut hi: usize = items.len().saturating_sub(1);
            let mut best: usize = 0;
            while lo <= hi {
                let mid = lo + (hi - lo) / 2;
                let mid_u32 = section_len_u32(rel_path, mid)?;
                full_val[s.key()] = Value::Array(items[..mid].to_vec());
                full_val["sections"][s.key()] = json!({
                    "offset": 0_u32,
                    "returned": mid_u32,
                    "total": total,
                    "next_offset": mid_u32,
                });
                let sz =
                    wire_tool_result_bytes(&full_val).map_err(|e| serialize_err(rel_path, e))?;
                if sz <= max_reply_bytes {
                    best = mid;
                    lo = mid.saturating_add(1);
                } else if mid == 0 {
                    break;
                } else {
                    hi = mid - 1;
                }
            }
            let best_u32 = section_len_u32(rel_path, best)?;
            full_val[s.key()] = Value::Array(items[..best].to_vec());
            full_val["sections"][s.key()] = json!({
                "offset": 0_u32,
                "returned": best_u32,
                "total": total,
                "next_offset": best_u32,
            });
            break;
        }
        return Ok(full_val);
    };

    // Explicit `section` + optional `offset` page request: always return totals, `scene_bounds`,
    // and fixed-width counts alongside the requested section slice and `next_offset`.
    let off = offset.unwrap_or(0);
    let mut target_items = Vec::new();
    if let Some(obj) = full_val.as_object_mut() {
        for s in GlbSection::ALL {
            if let Some(Value::Array(arr)) = obj.remove(s.key())
                && s == sec
            {
                target_items = arr;
            }
        }
    }
    let total = section_len_u32(rel_path, target_items.len())?;
    if off > total {
        let mut err = failure(
            "invalid_arguments",
            format!(
                "`offset` {off} exceeds `{}` count {total} in `{rel_path}`.",
                sec.key()
            ),
            "offset",
            "Start at `offset: 0` and advance using `next_offset` until `next_offset` is `null`.",
        );
        err["expected"] = json!(format!("an integer offset in 0..={total}"));
        err["got"] = json!(off);
        return Err(err);
    }

    let start = usize::try_from(off).map_err(|_| {
        failure(
            "invalid_arguments",
            "`offset` does not fit target pointer width.",
            "offset",
            "Pass a smaller `offset`.",
        )
    })?;
    let rem = &target_items[start..];

    let build_page = |count: usize| -> Result<Value, Value> {
        let count_u32 = section_len_u32(rel_path, count)?;
        let end_u32 = off.checked_add(count_u32).ok_or_else(|| {
            refusal_value(GlbInspectFailure {
                code: "gltf_limit_exceeded",
                message: "Page end offset overflowed u32.".into(),
                path: "offset".into(),
                expected: "offset + count fitting in u32".into(),
                got: format!("{off} + {count_u32}").into_boxed_str(),
                hint: "Split or simplify the .glb asset.",
            })
        })?;
        let more = end_u32 < total;
        let mut page = full_val.clone();
        page[sec.key()] = Value::Array(rem[..count].to_vec());
        page["section"] = json!(sec.key());
        page["offset"] = json!(off);
        page["returned"] = json!(count_u32);
        page["total"] = json!(total);
        page["truncated"] = json!(more);
        page["next_offset"] = if more { json!(end_u32) } else { Value::Null };
        Ok(page)
    };

    if rem.is_empty() {
        let page = build_page(0)?;
        let sz = wire_tool_result_bytes(&page).map_err(|e| serialize_err(rel_path, e))?;
        if sz > max_reply_bytes {
            return Err(too_large_err(rel_path, max_reply_bytes));
        }
        return Ok(page);
    }

    let all_page = build_page(rem.len())?;
    if wire_tool_result_bytes(&all_page).map_err(|e| serialize_err(rel_path, e))? <= max_reply_bytes
    {
        return Ok(all_page);
    }

    let one_page = build_page(1)?;
    if wire_tool_result_bytes(&one_page).map_err(|e| serialize_err(rel_path, e))? > max_reply_bytes
    {
        return Err(too_large_err(rel_path, max_reply_bytes));
    }

    let mut lo: usize = 1;
    let mut hi: usize = rem.len() - 1;
    let mut best_page = one_page;
    while lo <= hi {
        let mid = lo + (hi - lo) / 2;
        let candidate = build_page(mid)?;
        let sz = wire_tool_result_bytes(&candidate).map_err(|e| serialize_err(rel_path, e))?;
        if sz <= max_reply_bytes {
            best_page = candidate;
            lo = mid + 1;
        } else {
            hi = mid - 1;
        }
    }
    Ok(best_page)
}
