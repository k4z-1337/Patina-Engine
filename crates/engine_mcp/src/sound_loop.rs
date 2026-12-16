//! `sound_loop`: Studio's loop tab over MCP. It reads, checks and saves a track's loop points
//! with the code the loop tab runs ([`engine_sprite::project::sound_loop`]): the same sidecar,
//! limits, refusals and words. Studio lends its loop drafts. Standalone saves keep their own undo.
use crate::schema::{Access, Tool};
use crate::session::failure;
use engine_sprite::project::sound_loop;
use serde::Deserialize;
use serde_json::{Value, json};
use std::path::Path;

/// Loop saves `undo` can take back, as Studio's loop tab keeps its loop history.
const MAX_SAVES: usize = 128;

/// One loop save this session made: the sidecar text it replaced (`None` when there was none)
/// and the text it wrote.
struct Saved {
    sound: String,
    before: Option<String>,
    after: String,
}

#[derive(Default)]
pub(crate) struct Loops {
    saved: Vec<Saved>,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields, rename_all = "snake_case")]
enum Op {
    Read,
    Set,
    Undo,
    Redo,
    Save,
    Discard,
    Reload,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Args {
    op: Op,
    path: Option<String>,
    #[serde(rename = "loop")]
    range: Option<[u64; 2]>,
    expected_revision: Option<String>,
    #[serde(default)]
    dry_run: bool,
}

/// A loop-tab refusal, in the loop tab's words, pointed at the argument it concerns.
fn refused(message: String, path: &str) -> Value {
    failure(
        "sound_loop_refused",
        message,
        path,
        "Use a project WAV or Ogg Vorbis track within export's limits, with readable metadata, and a loop inside the track.",
    )
}

fn required<'a, T>(value: Option<&'a T>, name: &str) -> Result<&'a T, Value> {
    value.ok_or_else(|| {
        failure(
            "missing_argument",
            format!("`{name}` is required for this op"),
            name,
            "Pass it as the sound_loop schema describes.",
        )
    })
}

impl Loops {
    /// Runs one `sound_loop` call on the project at `root`. Returns the result and, for a
    /// committed change, the label to record in the audit log.
    pub(crate) fn call(
        &mut self,
        root: &Path,
        args: Value,
        writable: bool,
        hosted: Option<&mut sound_loop::LoopDrafts>,
        tabbed: Option<bool>,
    ) -> Result<(Value, Option<String>), Value> {
        let a: Args = crate::session::arguments(args)?;
        if !a.dry_run && !matches!(a.op, Op::Read) && !writable {
            return Err(failure(
                "permission_denied",
                "This session has read permission",
                "session",
                "The project owner can launch with --write to grant edits; dry_run previews need none.",
            ));
        }
        if let Some(drafts) = hosted {
            return lent(drafts, root, a, tabbed);
        }
        match a.op {
            Op::Save | Op::Redo | Op::Discard | Op::Reload => Err(failure(
                "sound_loop_not_hosted",
                "This session saves each set immediately",
                "op",
                "Use read for the current file, set or undo. Separate save, redo, discard and reload require Studio to host the draft.",
            )),
            Op::Read => {
                let path = required(a.path.as_ref(), "path")?;
                let track = sound_loop::read(root, path).map_err(|e| refused(e, "path"))?;
                let sound = &track.sound;
                Ok((
                    json!({"path": path, "sample_rate": sound.sample_rate, "channels": sound.channels,
                        "frames": sound.frames(), "duration_secs": sound.duration_secs(),
                        "loop": track.range(), "revision": sound_loop::revision(track.metadata.as_deref())}),
                    None,
                ))
            }
            Op::Set => {
                let path = required(a.path.as_ref(), "path")?;
                let range = *required(a.range.as_ref(), "loop")?;
                let expected = required(a.expected_revision.as_ref(), "expected_revision")?;
                let track = sound_loop::read(root, path).map_err(|e| refused(e, "path"))?;
                let revision = sound_loop::revision(track.metadata.as_deref());
                if *expected != revision {
                    let mut v = failure(
                        "revision_conflict",
                        "Audio metadata changed on disk",
                        "expected_revision",
                        "Read the track again and set its loop against the current revision.",
                    );
                    v["expected"] = json!(expected);
                    v["actual"] = json!(revision);
                    return Err(v);
                }
                sound_loop::check(range, track.sound.frames()).map_err(|e| refused(e, "loop"))?;
                let before = track.range();
                if a.dry_run {
                    return Ok((
                        json!({"path": path, "before": before, "loop": range, "revision": revision, "dry_run": true}),
                        None,
                    ));
                }
                let after = sound_loop::save(root, path, track.metadata.as_deref(), range)
                    .map_err(|e| refused(e, "path"))?;
                let revision = sound_loop::revision(Some(&after));
                if self.saved.len() == MAX_SAVES {
                    self.saved.remove(0);
                }
                self.saved.push(Saved {
                    sound: path.clone(),
                    before: track.metadata,
                    after,
                });
                Ok((
                    json!({"path": path, "before": before, "loop": range, "revision": revision, "dry_run": false}),
                    Some(format!("Edit loop points · {path}")),
                ))
            }
            Op::Undo => {
                let Some(last) = self.saved.last() else {
                    return Err(failure(
                        "nothing_to_undo",
                        "This session has saved no loop points to undo",
                        "op",
                        "Undo takes back this session's own sound_loop saves, newest first.",
                    ));
                };
                let path = last.sound.clone();
                let revision = sound_loop::revision(last.before.as_deref());
                if !a.dry_run {
                    sound_loop::restore(root, &last.sound, &last.after, last.before.as_deref())
                        .map_err(|e| refused(e, "path"))?;
                    self.saved.pop();
                }
                Ok((
                    json!({"path": path, "revision": revision, "dry_run": a.dry_run}),
                    (!a.dry_run).then(|| format!("Undo loop points · {path}")),
                ))
            }
        }
    }
}

fn draft_error(error: sound_loop::LoopDraftError) -> Value {
    let mut err = failure(error.code, error.message, &error.path, error.hint);
    err["expected"] = json!(error.expected);
    err["actual"] = json!(error.actual);
    err
}

/// Hosted edits live in the tab. Only an explicit save writes the sidecar.
fn lent(
    drafts: &mut sound_loop::LoopDrafts,
    root: &Path,
    a: Args,
    tabbed: Option<bool>,
) -> Result<(Value, Option<String>), Value> {
    let path = required(a.path.as_ref(), "path")?;
    if matches!(a.op, Op::Read) {
        let track = sound_loop::read(root, path).map_err(|e| refused(e, "path"))?;
        let (d, recovered) = drafts.open(path, || {
            sound_loop::LoopDraft::from_track(&track, root, path)
        });
        let sound = &track.sound;
        let mut result = view(path, d);
        result["sample_rate"] = json!(sound.sample_rate);
        result["channels"] = json!(sound.channels);
        result["frames"] = json!(sound.frames());
        result["duration_secs"] = json!(sound.duration_secs());
        result["recovered"] = json!(recovered);
        return Ok((result, None));
    }
    let expected = required(a.expected_revision.as_ref(), "expected_revision")?;
    let held = drafts.get_mut(path).ok_or_else(|| {
        failure(
            "sound_loop_not_open",
            format!("Loop points for `{path}` are not open"),
            "path",
            "Use sound_loop read first.",
        )
    })?;
    let revision = held.revision().to_string();
    if held.revision() == u64::MAX {
        return Err(failure(
            "sound_loop_revision_exhausted",
            format!("No revisions left for `{path}`"),
            "expected_revision",
            "Save drafts in Studio and restart the host.",
        ));
    }
    if *expected != revision {
        let mut v = failure(
            "revision_conflict",
            format!("Loop points for `{path}` changed"),
            "expected_revision",
            "Read the shared loop draft again before editing.",
        );
        v["expected"] = json!(expected);
        v["actual"] = json!(revision);
        return Err(v);
    }
    let before = held.range();
    let old_revision = held.revision();
    // Reload and discard need the real recovery ownership, even during preview.
    let mut preview;
    let draft = if a.dry_run && !matches!(a.op, Op::Discard | Op::Reload) {
        preview = held.preview();
        &mut preview
    } else {
        held
    };
    let action = match a.op {
        Op::Set => {
            let range = *required(a.range.as_ref(), "loop")?;
            let track = sound_loop::read(root, path).map_err(|e| refused(e, "path"))?;
            sound_loop::check(range, track.sound.frames()).map_err(|e| refused(e, "loop"))?;
            draft.set(range).map_err(|e| refused(e, "loop"))?;
            "Edit"
        }
        Op::Undo | Op::Redo => {
            let undo = matches!(a.op, Op::Undo);
            let step = if undo { draft.undo() } else { draft.redo() };
            if step.is_none() {
                return Err(failure(
                    if undo {
                        "nothing_to_undo"
                    } else {
                        "nothing_to_redo"
                    },
                    format!("No such history step for `{path}`"),
                    "op",
                    "Read the loop draft and check the undo and redo counts.",
                ));
            }
            if undo { "Undo" } else { "Redo" }
        }
        Op::Save => {
            if a.dry_run {
                draft.check_save()
            } else {
                draft.save()
            }
            .map_err(|e| refused(e, "path"))?;
            "Save"
        }
        Op::Discard => {
            let changed = drafts.discard(path, a.dry_run).map_err(draft_error)?;
            let discarded = changed && !a.dry_run;
            return Ok((
                json!({"path":path,"before":before,"draft":!discarded,"changed":changed,
                    "dry_run":a.dry_run,"discarded":discarded}),
                discarded.then(|| format!("Discard loop points · {path}")),
            ));
        }
        Op::Reload => {
            if tabbed != Some(false) {
                let (code, actual, hint) = if tabbed.is_some() {
                    (
                        "file_open_in_studio",
                        "open sound tab",
                        "Review the sound in Studio, close its tab and use sound_loop read to reopen from disk.",
                    )
                } else {
                    (
                        "sound_loop_tabs_unavailable",
                        "unknown tab state",
                        "Use a Studio host that lends its project files to check for open tabs.",
                    )
                };
                let mut err = failure(
                    code,
                    format!("Reload needs a tabless draft for `{path}`"),
                    path,
                    hint,
                );
                err["expected"] = json!("no open sound tab");
                err["actual"] = json!(actual);
                return Err(err);
            }
            let (projected, changed) = draft.reload(a.dry_run).map_err(draft_error)?;
            let mut result = view(path, &projected);
            result["before"] = json!(before);
            result["dry_run"] = json!(a.dry_run);
            result["changed"] = json!(changed);
            return Ok((
                result,
                (!a.dry_run && changed).then(|| format!("Reload loop points · {path}")),
            ));
        }
        Op::Read => return Ok((view(path, draft), None)),
    };
    let changed = old_revision != draft.revision() || matches!(a.op, Op::Save);
    let mut result = view(path, draft);
    result["before"] = json!(before);
    result["dry_run"] = json!(a.dry_run);
    result["changed"] = json!(changed);
    if a.dry_run {
        result["revision"] = json!(revision);
    }
    Ok((
        result,
        (!a.dry_run && changed).then(|| format!("{action} loop points · {path}")),
    ))
}

fn view(path: &str, d: &sound_loop::LoopDraft) -> Value {
    let (undo, redo) = d.history();
    // The tab retains at most 128 steps in either direction.
    json!({"path":path,"draft":true,"loop":d.range(),"saved":!d.dirty(),"revision":d.revision().to_string(),
        "undo":u64::try_from(undo).unwrap_or(u64::MAX).to_string(),"redo":u64::try_from(redo).unwrap_or(u64::MAX).to_string()})
}

pub(crate) fn tools() -> Vec<Tool> {
    vec![Tool {
        name: "sound_loop",
        description: "Loop points.",
        access: Access::PreviewOrWrite,
        input: json!({"type":"object","properties":{"op":{"enum":["read","set","undo","redo","save","discard","reload"]},"path":{"type":"string"},
            "loop":{"type":"array","items":{"type":"integer"},"minItems":2,"maxItems":2},
            "expected_revision":{"type":"string"},"dry_run":{"type":"boolean"}},
            "required":["op"],"additionalProperties":false}),
    }]
}
