//! Built-in scenarios and isolated Play runs share session-local IDs.
mod authored;
mod studio;
use crate::session::{arguments, failure};
pub(crate) use authored::Context;
use engine_playtest::journey::issue;
use engine_scene::{ComponentRegistry, PrefabRegistry, SceneDocument};
use serde::Deserialize;
use serde_json::{Value, json};
use std::path::Path;

/// Studio and the host identify the same build, even when invoked separately.
pub fn journey_build_id() -> String {
    crate::discovery::build_id()
}

/// Identify the saved map as the session sees it, plus the project manifest, resolved prefabs,
/// scripts and source assets. This check is shared by the host, the child and budget evidence.
pub fn content_digest(
    root: &Path,
    scene: &Path,
    doc: &SceneDocument,
    registry: &ComponentRegistry,
    prefabs: &PrefabRegistry,
) -> Result<String, Value> {
    content_digest_for_doc(root, scene, doc, registry, prefabs, true, None)
}

/// Identify the held or saved map document together with the project manifest, resolved prefabs,
/// scripts and source assets, optionally checking the on-disk baseline SHA-256 and whether the
/// saved file on disk must equal `doc`.
pub fn content_digest_for_doc(
    root: &Path,
    scene: &Path,
    doc: &SceneDocument,
    registry: &ComponentRegistry,
    prefabs: &PrefabRegistry,
    require_saved_match: bool,
    expected_baseline: Option<&str>,
) -> Result<String, Value> {
    let stale = |why: &str| {
        issue(
            "journey_content",
            "scene",
            "the current saved project",
            why,
            "Save any drafts and reopen the matching scene before playing.",
        )
    };
    let rel = engine_scene::project_path::plain_rel(scene)
        .ok_or_else(|| stale("invalid project path"))?;
    let path = engine_scene::project::default_scene_in(root, &rel)
        .ok_or_else(|| stale("missing or outside project"))?;
    let text = crate::session::read_scene(&path).map_err(|e| stale(&e.to_string()))?;
    if let Some(expected) = expected_baseline
        && engine_core::digest::sha256_hex(text.as_bytes()) != expected
    {
        return Err(stale("scene differs on disk"));
    }
    let saved = SceneDocument::from_json(&text).map_err(|e| stale(&e.to_string()))?;
    if require_saved_match && &saved != doc {
        return Err(stale("scene differs on disk"));
    }
    let manifest =
        engine_scene::project::read_manifest_value(root).map_err(|e| stale(&e.to_string()))?;
    // A saved project file can shadow a starter prefab, change a held definition
    // or disappear without advancing the open map's revision. Apply the same
    // precedence as a cold Studio open. Unreferenced prefabs are immaterial.
    let used: std::collections::BTreeSet<_> = doc
        .entities
        .values()
        .filter_map(|e| e.prefab.as_deref())
        .collect();
    if !used.is_empty() {
        let mut disk = PrefabRegistry::new();
        engine_script::register_authoring(&mut ComponentRegistry::new(), &mut disk);
        let _warnings = disk.load_project_prefabs(root);
        for id in used {
            if disk.get(id) != prefabs.get(id) {
                return Err(stale(&format!("prefab {id} differs on disk")));
            }
        }
    }
    let folder = rel.rsplit_once('/').map_or("", |(folder, _)| folder);
    let resolved = engine_sprite::project::export::play_content_digest(
        root,
        Some(folder),
        doc,
        registry,
        prefabs,
    )
    .map_err(|err| {
        let mut value = json!(err);
        value["mutated"] = json!(false);
        value
    })?;
    engine_core::digest::canonical_digest(json!({
        "scene":rel,"manifest":manifest,"authored":doc,"resolved":resolved
    }))
    .map_err(|e| stale(&e))
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Run {
    scenario: String,
    #[serde(default)]
    profile: bool,
}
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Query {
    run_id: String,
    first_frame: Option<u32>,
    limit: Option<u32>,
}

#[derive(Default)]
pub struct Captures {
    id: u64,
    builtin_id: u64,
    recent: std::collections::VecDeque<authored::Receipt>,
    frames: Vec<engine_playtest::FrameReport>,
}

impl Captures {
    /// Discard the previous map's captures without reusing their run IDs.
    pub(crate) fn clear(&mut self) {
        self.frames.clear();
        self.recent.clear();
    }

    pub(crate) fn run(&mut self, args: Value, ctx: Context<'_>) -> Result<Value, Value> {
        if args.get("scenario").is_none() {
            return self.authored(args, ctx);
        }
        let request: Run = arguments(args)?;
        if !engine_playtest::SCENARIOS.contains(&request.scenario.as_str()) {
            return Err(failure(
                "unknown_scenario",
                &request.scenario,
                "scenario",
                "Choose a scenario from playtest_bot_run's schema.",
            ));
        }
        let id = self.id.checked_add(1).ok_or_else(|| {
            failure(
                "run_id_exhausted",
                "Run IDs exhausted",
                "run_id",
                "Open a fresh session.",
            )
        })?;
        let (report,frames)=engine_playtest::play(&request.scenario,request.profile)
            .map_err(|e| json!({"code":e.code,"path":"scenario","tick":e.tick,"message":e.message,"hint":"Inspect the first failed tick in the registered fixture."}))?;
        self.id = id;
        self.builtin_id = id;
        self.frames = frames;
        Ok(
            json!({"run_id":id.to_string(), "scenario":request.scenario, "captured":request.profile, "report":report}),
        )
    }

    pub fn get(&self, args: Value) -> Result<Value, Value> {
        let query: Query = arguments(args)?;
        if self.builtin_id == 0
            || query.run_id != self.builtin_id.to_string()
            || self.frames.is_empty()
        {
            return Err(failure(
                "no_capture",
                "No matching capture in this session",
                "run_id",
                "Run playtest_bot_run with profile set to true and use its run_id.",
            ));
        }
        let first = query.first_frame.unwrap_or(1);
        let limit = query.limit.unwrap_or(8);
        if !(1..=engine_playtest::MAX_TICKS).contains(&first) || !(1..=16).contains(&limit) {
            return Err(failure(
                "invalid_page",
                "Expected first_frame 1..=600 and limit 1..=16",
                "first_frame/limit",
                "Choose an in-range page.",
            ));
        }
        let rows: Vec<_> = self
            .frames
            .iter()
            .filter(|f| f.frame >= u64::from(first))
            .take(usize::try_from(limit).expect("page bound fits usize"))
            .collect();
        Ok(
            json!({"schema_version":1,"run_id":query.run_id,"units":"nanoseconds","total_frames":u32::try_from(self.frames.len()).expect("bounded capture"),"frames":rows}),
        )
    }
}
