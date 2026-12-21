//! The same versioned authoring documents used in the native Studio sprite importer.
use crate::{
    schema::{Access, Tool},
    session::{ToolResult, arguments, conflict, decimal, failure},
};
use base64::Engine;
use engine_sprite::project::{
    Edit, Preview, SpriteDocument, SpriteDraft, SpriteDrafts,
    art_review::{Manifest, Review},
};
use serde::Deserialize;
use serde_json::{Value, json};
use std::path::Path;

/// Shared by the discoverable sprite commands and the schema reader.
pub(crate) fn manifest_schema() -> Value {
    engine_sprite::project::art_review::schema()
}

/// This session's sprite source drafts: the same draft store Studio's sprite author uses.
#[derive(Default)]
pub struct Sprites(SpriteDrafts);
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Read {
    source: String,
    #[serde(default)]
    offset: u32,
    limit: Option<u32>,
}
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Apply {
    source: String,
    expected_revision: String,
    dry_run: bool,
    expected_source_digest: Option<String>,
    edit: Edit,
}
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct History {
    source: String,
    expected_revision: String,
    operation: String,
}
fn issue(path: &str, e: impl ToString) -> Value {
    failure(
        "sprite_import_error",
        e,
        path,
        "Check the source path, import schema, selected clip or frame ID, and source digest; reopen after external metadata changes.",
    )
}
/// Finish all fallible checks, including PNG encoding, before admitting a
/// staged document or committing the import command.
struct Proof {
    report: Value,
    image: Value,
}

impl Proof {
    fn prepare(Review { sheet, report }: Review) -> Result<Self, Value> {
        use crate::embed::{MAX_GAME_FRAME_METADATA_BYTES, MAX_GAME_FRAME_PNG_BYTES};
        let refused = |reason: String| {
            json!({
                "code":"art_sheet_unavailable","path":"art_review.contact_sheet","mutated":false,
                "message":"The sprite contact sheet cannot be returned.",
                "expected":format!("at most {MAX_GAME_FRAME_METADATA_BYTES} metadata bytes and {MAX_GAME_FRAME_PNG_BYTES} PNG bytes"),
                "got":reason, "hint":"Review fewer frames or images and shorten the declarations."
            })
        };
        let metadata = serde_json::to_vec(&report).map_err(|e| refused(e.to_string()))?;
        if !u64::try_from(metadata.len()).is_ok_and(|n| n <= MAX_GAME_FRAME_METADATA_BYTES) {
            return Err(refused("review metadata exceeds the limit".into()));
        }
        let png = engine_debug::RgbaImage::from_raw(sheet.width, sheet.height, sheet.rgba8)
            .and_then(|image| image.encode_png())
            .map_err(refused)?;
        if !u64::try_from(png.len()).is_ok_and(|n| n <= MAX_GAME_FRAME_PNG_BYTES) {
            return Err(refused("contact sheet exceeds the PNG limit".into()));
        }
        let image = json!({"type":"image","mimeType":"image/png",
            "data":base64::engine::general_purpose::STANDARD.encode(png)});
        Ok(Self { report, image })
    }

    fn attach(self, result: &mut Value) {
        result["art_review"] = self.report;
        result["image"] = self.image;
    }
}

fn reviewed_edit(
    draft: &mut SpriteDraft,
    version: u64,
    args: Apply,
    manifest: Manifest,
) -> Result<(Preview, Proof), Value> {
    // A second cook on commit keeps the existing command and writer guards.
    // Pin its digest to the reviewed cook, including edits without a caller
    // digest. A file replaced during review invalidates the command.
    let preview = draft
        .edit_at(
            version,
            args.edit.clone(),
            true,
            args.expected_source_digest.as_deref(),
        )
        .map_err(|e| issue(&args.source, e))?;
    let proof = Proof::prepare(manifest.review(&preview)?)?;
    if args.dry_run {
        return Ok((preview, proof));
    }
    let digest = preview.source_digest();
    drop(preview);
    let applied = draft
        .edit_at(version, args.edit, false, Some(&digest))
        .map_err(|e| issue(&args.source, e))?;
    Ok((applied, proof))
}

impl Sprites {
    /// The drafts themselves, for a lending program to swap its own in ([`crate::embed`]).
    pub(crate) fn drafts_mut(&mut self) -> &mut SpriteDrafts {
        &mut self.0
    }
    fn doc(&mut self, root: &Path, source: &str) -> Result<&mut SpriteDraft, Value> {
        self.0.open(root, source).map_err(|e| issue(source, e))
    }
    /// Every sprite source this session has edited and not saved, with its settings.
    pub fn unsaved(&self) -> Vec<engine_scene::drafts::UnsavedDraft> {
        self.0.read_unsaved()
    }
    pub fn call(&mut self, root: &Path, name: &str, mut args: Value, writer: bool) -> ToolResult {
        // Explicit null is a malformed declaration. Only an absent manifest
        // selects the existing workflow.
        let manifest = match name {
            "sprite_import_stage" | "sprite_reimport" | "sprite_import_edit" => args
                .as_object_mut()
                .and_then(|fields| fields.remove("manifest"))
                .map(Manifest::parse)
                .transpose()?,
            _ => None,
        };
        match name {
            "sprite_tilemap" => {
                #[derive(Deserialize)]
                #[serde(deny_unknown_fields)]
                struct Tiles {
                    source: String,
                    #[serde(default)]
                    frame: u32,
                    #[serde(default)]
                    include_hidden: bool,
                    #[serde(default)]
                    offset: u32,
                    limit: Option<u32>,
                }
                let a: Tiles = arguments(args)?;
                self.doc(root, &a.source)?
                    .tilemap(a.frame, a.include_hidden, a.offset, a.limit.unwrap_or(64))
                    .map_err(|e| issue(&a.source, e))
            }
            "sprite_import_stage" => {
                #[derive(Deserialize)]
                #[serde(deny_unknown_fields)]
                struct Stage {
                    name: String,
                    paths: Vec<String>,
                }
                let a: Stage = arguments(args)?;
                let (doc, reviewed) = if let Some(manifest) = manifest {
                    let (doc, preview, review) =
                        manifest.stage_project_files(root, &a.name, &a.paths)?;
                    (doc, Some((preview, Proof::prepare(review)?)))
                } else {
                    let doc = SpriteDocument::stage_project_files(root, &a.name, &a.paths)
                        .map_err(|e| issue(&a.name, e))?;
                    (doc, None)
                };
                if self.0.contains(root, doc.source()) {
                    return Err(issue(
                        &a.name,
                        "this sprite is already open in this session",
                    ));
                }
                let mut result = doc.inspect();
                let preview = if let Some((preview, proof)) = reviewed {
                    proof.attach(&mut result);
                    preview
                } else {
                    doc.preview().map_err(|e| issue(&a.name, e))?
                };
                result["preview"] = preview.report(0, 64);
                self.0.insert(root, doc);
                Ok(result)
            }
            "sprite_import_schema" => {
                #[derive(Deserialize)]
                #[serde(deny_unknown_fields)]
                struct Format {
                    format: String,
                }
                let a: Format = arguments(args)?;
                match a.format.as_str() {
                    "native" | "png" => Ok(engine_sprite::project::schema(a.format == "native")),
                    "manifest" => Ok(manifest_schema()),
                    _ => Err(issue("format", "choose native, png or manifest")),
                }
            }
            "sprite_import_read" | "sprite_reimport" => {
                let a: Read = arguments(args)?;
                let d = self.doc(root, &a.source)?.document();
                let mut result = d.inspect();
                if name == "sprite_reimport" {
                    let limit = a.limit.unwrap_or(64);
                    if !(1..=256).contains(&limit) {
                        return Err(issue("limit", "use 1..256"));
                    }
                    let preview = d.preview().map_err(|e| issue(&a.source, e))?;
                    if let Some(manifest) = manifest {
                        Proof::prepare(manifest.review(&preview)?)?.attach(&mut result);
                    }
                    result["preview"] = preview.report(
                        usize::try_from(a.offset).map_err(|e| issue("offset", e))?,
                        usize::try_from(limit).map_err(|e| issue("limit", e))?,
                    );
                }
                Ok(result)
            }
            "sprite_import_edit" => {
                let a: Apply = arguments(args)?;
                if !a.dry_run && !writer {
                    return Err(failure(
                        "permission_denied",
                        "Sprite commit needs project write scope",
                        "session",
                        "Use dry_run or grant --write.",
                    ));
                }
                let d = self.doc(root, &a.source)?;
                let version = decimal(&a.expected_revision, "expected_revision")?;
                if version != d.document().revision() {
                    return Err(conflict(version, d.document().revision()));
                }
                // Only Studio's sprite editors hold unapplied settings: an applied edit drops them.
                if !a.dry_run && d.unapplied() {
                    return Err(crate::session::unapplied_in_studio(
                        &a.source,
                        "sprite editor",
                    ));
                }
                let dry_run = a.dry_run;
                let (preview, proof) = if let Some(manifest) = manifest {
                    let (preview, proof) = reviewed_edit(d, version, a, manifest)?;
                    (preview, Some(proof))
                } else {
                    let preview = d
                        .edit_at(
                            version,
                            a.edit,
                            dry_run,
                            a.expected_source_digest.as_deref(),
                        )
                        .map_err(|e| issue(&a.source, e))?;
                    (preview, None)
                };
                let mut result = d.document().inspect();
                if let Some(proof) = proof {
                    proof.attach(&mut result);
                }
                result["dry_run"] = json!(dry_run);
                result["preview"] = preview.report(0, 64);
                Ok(result)
            }
            "sprite_import_history" => {
                let a: History = arguments(args)?;
                let d = self.doc(root, &a.source)?;
                let v = decimal(&a.expected_revision, "expected_revision")?;
                if v != d.document().revision() {
                    return Err(conflict(v, d.document().revision()));
                }
                if a.operation != "persist" && d.unapplied() {
                    return Err(crate::session::unapplied_in_studio(
                        &a.source,
                        "sprite editor",
                    ));
                }
                match a.operation.as_str() {
                    "persist" => d.persist(v),
                    "undo" | "redo" => d.undo_redo_at(v, a.operation == "redo"),
                    _ => Err("expected undo, redo or persist".into()),
                }
                .map_err(|e| issue(&a.source, e))?;
                Ok(d.document().inspect())
            }
            _ => Err(issue("tool", "unknown sprite import tool")),
        }
    }
}
pub fn tools() -> Vec<Tool> {
    let path = json!({"type":"string","minLength":1,"maxLength":1024});
    let rev = json!({"type":"string","pattern":"^(0|[1-9][0-9]*)$"});
    let object = |props, required: Vec<&str>| json!({"type":"object","properties":props,"required":required,"additionalProperties":false});
    let read = object(
        json!({"source":path,"offset":{"type":"integer","minimum":0},"limit":{"type":"integer","minimum":1,"maximum":256}}),
        vec!["source"],
    );
    let position = json!({"type":"array","minItems":2,"maxItems":2,"items":{"type":"number"}});
    vec![
        Tool {
            name: "sprite_place",
            description: "Place clip.",
            access: Access::PreviewOrWrite,
            input: object(
                json!({"source":path,"sheet":{"type":"string"},"clip":{"type":"string"},"position":position,"expected_revision":rev,"dry_run":{"type":"boolean"}}),
                vec![
                    "source",
                    "sheet",
                    "clip",
                    "position",
                    "expected_revision",
                    "dry_run",
                ],
            ),
        },
        Tool {
            name: "sprite_tilemap",
            description: "Inspect tilemap.",
            access: Access::Read,
            input: object(
                json!({"source":path,"frame":{"type":"integer","minimum":0},"include_hidden":{"type":"boolean"},"offset":{"type":"integer","minimum":0},"limit":{"type":"integer","minimum":1,"maximum":256}}),
                vec!["source"],
            ),
        },
        Tool {
            name: "sprite_place_tilemap",
            description: "Place tilemap.",
            access: Access::PreviewOrWrite,
            input: object(
                json!({"source":path,"frame":{"type":"integer","minimum":0},"include_hidden":{"type":"boolean"},"position":position,"expected_revision":rev,"dry_run":{"type":"boolean"}}),
                vec![
                    "source",
                    "frame",
                    "include_hidden",
                    "position",
                    "expected_revision",
                    "dry_run",
                ],
            ),
        },
        Tool {
            name: "sprite_import_stage",
            description: "Stage import.",
            access: Access::Read,
            input: object(
                json!({"name":{"type":"string"},"paths":{"type":"array","minItems":1,"maxItems":256,"items":path}}),
                vec!["name", "paths"],
            ),
        },
        Tool {
            name: "sprite_bind",
            description: "Preview or bind.",
            access: Access::PreviewOrWrite,
            input: object(
                json!({"entity":rev,"source":path,"sheet":{"type":"string"},"clip":{"type":"string"},"expected_revision":rev,"dry_run":{"type":"boolean"}}),
                vec![
                    "entity",
                    "source",
                    "sheet",
                    "clip",
                    "expected_revision",
                    "dry_run",
                ],
            ),
        },
        Tool {
            name: "sprite_import_schema",
            description: "Read import schema.",
            access: Access::Read,
            input: object(json!({"format":{"enum":["native","png"]}}), vec!["format"]),
        },
        Tool {
            name: "sprite_import_read",
            description: "Read import settings.",
            access: Access::Read,
            input: read.clone(),
        },
        Tool {
            name: "sprite_reimport",
            description: "Recook sprites.",
            access: Access::Read,
            input: read,
        },
        Tool {
            name: "sprite_import_edit",
            description: "Edit import settings.",
            access: Access::PreviewOrWrite,
            input: object(
                json!({"source":path,"expected_revision":rev,"dry_run":{"type":"boolean"},"expected_source_digest":{"type":"string","pattern":"^[0-9a-f]{64}$"},"edit":{"type":"object","required":["op"],"oneOf":[
        {"properties":{"op":{"const":"replace"},"definition":{"type":"object"}},"required":["definition"],"additionalProperties":false},
        {"properties":{"op":{"const":"set_clip"},"clip":{"type":"object"}},"required":["clip"],"additionalProperties":false},
        {"properties":{"op":{"const":"set_hitboxes"},"scope":{"enum":["frame","clip"]},"key":{"type":"string"},"rectangles":{"type":["array","null"],"maxItems":16,"items":engine_sprite::project::schema(false)["$defs"]["hitbox"]}},"required":["scope","key","rectangles"],"additionalProperties":false},
        {"properties":{"op":{"const":"remove_clip"},"id":{"type":"string"}},"required":["id"],"additionalProperties":false}]}}),
                vec!["source", "expected_revision", "dry_run", "edit"],
            ),
        },
        Tool {
            name: "sprite_import_history",
            description: "Undo, redo or save.",
            access: Access::Write,
            input: object(
                json!({"source":path,"expected_revision":rev,"operation":{"enum":["undo","redo","persist"]}}),
                vec!["source", "expected_revision", "operation"],
            ),
        },
    ]
}

pub fn binding_args(root: &Path, args: Value) -> ToolResult {
    #[derive(Deserialize)]
    #[serde(deny_unknown_fields)]
    struct Bind {
        entity: String,
        source: String,
        sheet: String,
        clip: String,
        expected_revision: String,
        dry_run: bool,
    }
    let a: Bind = arguments(args)?;
    let id = engine_scene::SceneEntityId(decimal(&a.entity, "entity")?);
    let r = engine_scene::sprite_source::SpriteSource {
        source: a.source,
        sheet: a.sheet,
        clip: a.clip,
    };
    let edits = engine_sprite::project::binding(root, id, &r).map_err(|e| issue(&r.source, e))?;
    Ok(
        json!({"label":"Bind sprite animation","expected_revision":a.expected_revision,"dry_run":a.dry_run,"edits":edits}),
    )
}

pub fn placement_args(name: &str, args: Value) -> ToolResult {
    use engine_scene::sprite_source::{SpriteSource, TileSource};
    let (edit, revision, dry) = if name == "sprite_place" {
        #[derive(Deserialize)]
        #[serde(deny_unknown_fields)]
        struct Place {
            source: String,
            sheet: String,
            clip: String,
            position: [f32; 2],
            expected_revision: String,
            dry_run: bool,
        }
        let a: Place = arguments(args)?;
        let edit = engine_scene::command_bus::SceneEdit::PlaceSprite {
            position: a.position,
            sprite: SpriteSource {
                source: a.source,
                sheet: a.sheet,
                clip: a.clip,
            },
        };
        (edit, a.expected_revision, a.dry_run)
    } else {
        #[derive(Deserialize)]
        #[serde(deny_unknown_fields)]
        struct Place {
            source: String,
            frame: u32,
            include_hidden: bool,
            position: [f32; 2],
            expected_revision: String,
            dry_run: bool,
        }
        let a: Place = arguments(args)?;
        let edit = engine_scene::command_bus::SceneEdit::PlaceTilemap {
            position: a.position,
            tilemap: TileSource {
                source: a.source,
                frame: a.frame,
                include_hidden: a.include_hidden,
            },
        };
        (edit, a.expected_revision, a.dry_run)
    };
    Ok(
        json!({"label":"Place imported artwork","expected_revision":revision,"dry_run":dry,"edits":[edit]}),
    )
}
