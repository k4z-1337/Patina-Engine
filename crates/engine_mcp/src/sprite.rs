//! The same versioned authoring documents used in the native Studio sprite importer.
use crate::{
    schema::{Access, Tool},
    session::{ToolResult, arguments, conflict, decimal, failure},
};
use engine_sprite::project::{Edit, SpriteDocument, SpriteDraft, SpriteDrafts};
use serde::Deserialize;
use serde_json::{Value, json};
use std::path::Path;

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
    pub fn call(&mut self, root: &Path, name: &str, args: Value, writer: bool) -> ToolResult {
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
                let doc = SpriteDocument::stage_project_files(root, &a.name, &a.paths)
                    .map_err(|e| issue(&a.name, e))?;
                if self.0.contains(root, doc.source()) {
                    return Err(issue(
                        &a.name,
                        "this sprite is already open in this session",
                    ));
                }
                let mut result = doc.inspect();
                result["preview"] = doc.preview().map_err(|e| issue(&a.name, e))?.report(0, 64);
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
                    _ => Err(issue("format", "choose native or png")),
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
                    result["preview"] = d
                        .preview()
                        .map_err(|e| issue(&a.source, e))?
                        .report(a.offset as usize, limit as usize);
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
                let preview = d
                    .edit_at(
                        version,
                        a.edit,
                        a.dry_run,
                        a.expected_source_digest.as_deref(),
                    )
                    .map_err(|e| issue(&a.source, e))?;
                let mut result = d.document().inspect();
                result["dry_run"] = json!(a.dry_run);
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
            description: "Place a saved sprite clip on the canvas at world pixel coordinates. Returns the stable scene entity ID.",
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
            description: "Inspect a native tilemap's layers, tileset pixels and a bounded page of cells.",
            access: Access::Read,
            input: object(
                json!({"source":path,"frame":{"type":"integer","minimum":0},"include_hidden":{"type":"boolean"},"offset":{"type":"integer","minimum":0},"limit":{"type":"integer","minimum":1,"maximum":256}}),
                vec!["source"],
            ),
        },
        Tool {
            name: "sprite_place_tilemap",
            description: "Place a validated native tilemap frame with its authored layer grids on the canvas.",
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
            description: "Stage one native source or ordered project PNGs as a new sprites/name bundle; save publishes its files and metadata together.",
            access: Access::Read,
            input: object(
                json!({"name":{"type":"string"},"paths":{"type":"array","minItems":1,"maxItems":256,"items":path}}),
                vec!["name", "paths"],
            ),
        },
        Tool {
            name: "sprite_bind",
            description: "Validate a saved sprite sheet/clip and preview or commit one scene entity binding.",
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
            description: "Get the complete native Aseprite settings or PNG recipe schema.",
            access: Access::Read,
            input: object(json!({"format":{"enum":["native","png"]}}), vec!["format"]),
        },
        Tool {
            name: "sprite_import_read",
            description: "Read authoritative sprite settings and the current revision.",
            access: Access::Read,
            input: read.clone(),
        },
        Tool {
            name: "sprite_reimport",
            description: "Re-cook source images: stable frame and clip IDs, durations, atlas pixel digests and source digest.",
            access: Access::Read,
            input: read,
        },
        Tool {
            name: "sprite_import_edit",
            description: "Preview or commit sprite settings, PNG clips and per-frame or clip rectangle hitboxes. Null removes a hitbox rule.",
            access: Access::PreviewOrWrite,
            input: object(
                json!({"source":path,"expected_revision":rev,"dry_run":{"type":"boolean"},"expected_source_digest":{"type":"string","pattern":"^[0-9a-f]{64}$"},"edit":{"oneOf":[
        object(json!({"op":{"const":"replace"},"definition":{"type":"object"}}),vec!["op","definition"]),
        object(json!({"op":{"const":"set_clip"},"clip":{"type":"object"}}),vec!["op","clip"]),
        object(json!({"op":{"const":"set_hitboxes"},"scope":{"enum":["frame","clip"]},"key":{"type":"string"},"rectangles":{"type":["array","null"],"maxItems":16,"items":engine_sprite::project::schema(false)["$defs"]["hitbox"]}}),vec!["op","scope","key","rectangles"]),
        object(json!({"op":{"const":"remove_clip"},"id":{"type":"string"}}),vec!["op","id"])]}}),
                vec!["source", "expected_revision", "dry_run", "edit"],
            ),
        },
        Tool {
            name: "sprite_import_history",
            description: "Undo, redo or atomically persist the current import document.",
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
