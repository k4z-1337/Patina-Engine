//! Create a prefab file as one Files action, and check that undoing it loses nothing.
//!
//! Studio's **+ New** and MCP's `project_file_edit` both make a prefab here, so the file, its
//! ID and its first components are the same whoever asked.
use super::maps::{check_held, issue, no_recovery, path, project, write_new};
use super::{
    FileUndoRecord, MAP_UNPARSEABLE, MAP_UNREADABLE, ProjectFileHost, map_error, read_map,
};
use crate::document::Space;
use crate::project_files::ProjectItemKind;
use crate::project_path::portable_asset_path;
use crate::{ComponentRegistry, PrefabDocument, PrefabRegistry, SceneDocument, SceneSdkError};
use std::path::Path;

/// How a prefab file's name ends.
pub const SUFFIX: &str = ".prefab.json";
/// The folder a project's prefabs are read from, in any letter case.
const FOLDER: &str = "prefabs";
/// The Files category a new prefab is listed under.
const CATEGORY: &str = "Props";

/// A prefab made, or with a dry run the one that would be.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct CreatedPrefab {
    /// Project-relative path of its file.
    pub path: String,
    /// The ID maps place it by: the file's name without `.prefab.json`.
    pub prefab_id: String,
}

fn refused(
    code: &'static str,
    path: &str,
    expected: impl Into<String>,
    actual: impl Into<String>,
    hint: &'static str,
) -> SceneSdkError {
    issue(code, path, expected, actual, hint)
}

/// The path a new prefab asked for as `rel_path` gets: `.prefab.json` is added when left off,
/// and a bare name goes in the project's prefabs folder.
///
/// # Errors
/// When it has no name, or is in a folder prefabs are not read from.
pub fn new_prefab_path(
    host: &(impl ProjectFileHost + ?Sized),
    rel_path: &str,
) -> Result<String, SceneSdkError> {
    let mut rel = rel_path.trim().replace('\\', "/");
    let named = rel
        .len()
        .checked_sub(SUFFIX.len())
        .filter(|&at| rel.is_char_boundary(at) && rel[at..].eq_ignore_ascii_case(SUFFIX));
    // Prefabs are found by this exact ending.
    if let Some(at) = named {
        rel.truncate(at);
    }
    rel.push_str(SUFFIX);
    if !rel.contains('/') {
        // Beside the prefabs the project has, however it spells the folder.
        let folder = host
            .files()
            .entries
            .values()
            .filter(|e| e.kind == ProjectItemKind::Prefab)
            .filter_map(|e| e.rel_path.split_once('/'))
            .map(|(top, _)| top)
            .find(|top| top.eq_ignore_ascii_case(FOLDER))
            .unwrap_or(FOLDER);
        rel = format!("{folder}/{rel}");
    }
    let (top, name) = rel.split_once('/').unwrap_or_default();
    if !top.eq_ignore_ascii_case(FOLDER) {
        return Err(refused(
            "invalid_arguments",
            &rel,
            "a path in the project's prefabs folder",
            format!("a path in `{top}`"),
            "Prefabs are read only from the prefabs folder. Give a bare name, or a path that starts with prefabs/.",
        ));
    }
    if !portable_asset_path(&rel) || name.rsplit('/').next() == Some(SUFFIX) {
        return Err(refused(
            "invalid_arguments",
            &rel,
            "a prefab name with none of ? # % : or control characters",
            rel_path.trim(),
            "Give the prefab a plain name, such as lamp.",
        ));
    }
    Ok(rel)
}

/// The path a new prefab called `name` gets: lower case, with `_` between words.
///
/// # Errors
/// When the name has no letter or number.
pub fn named(host: &(impl ProjectFileHost + ?Sized), name: &str) -> Result<String, SceneSdkError> {
    let name = name.trim();
    let name = name.strip_suffix(SUFFIX).unwrap_or(name);
    new_prefab_path(host, &super::file_stem_for(name, "prefab")?)
}

/// A new prefab in `space`, called `id`: a name and a place, each at its defaults there.
fn blank(id: &str, space: Space) -> PrefabDocument {
    let words = id.replace(['_', '-', '.'], " ");
    let mut letters = words.trim().chars();
    let name: String = letters
        .next()
        .map(|first| first.to_uppercase().chain(letters).collect())
        .unwrap_or_else(|| id.to_owned());
    let mut prefab = match space {
        Space::TwoD => PrefabDocument::new(id, &name, CATEGORY),
        Space::ThreeD => PrefabDocument::new_3d(id, &name, CATEGORY),
    };
    // These are the engine's own components, whatever else the project registers.
    let registry = ComponentRegistry::with_engine_defaults();
    for component in ["engine.name", crate::coords::TRANSFORM] {
        if let Some(desc) = registry.get(component) {
            let mut fields = desc.added_object(space);
            if component == "engine.name" {
                fields["value"] = name.as_str().into();
            }
            prefab.components.insert(component.to_owned(), fields);
        }
    }
    prefab
}

/// Makes a prefab at `rel_path` ([`new_prefab_path`]) that maps in `space` can place, on disk
/// and in the host's registry, and records it for Undo File Action. With `dry_run` everything
/// is checked and nothing changes.
///
/// # Errors
/// When the path is taken, held open or outside the project, another prefab has the ID, or the
/// file cannot be written.
pub fn create(
    host: &mut (impl ProjectFileHost + ?Sized),
    rel_path: &str,
    space: Space,
    dry_run: bool,
) -> Result<CreatedPrefab, SceneSdkError> {
    let made = plan(host, rel_path, space).and_then(|(made, text)| {
        if !dry_run {
            // A folder made for it stays when the creation is undone, as a new script's does.
            write_new(project(host)?, &made.path, &text, &mut Vec::new())?;
        }
        Ok((made, text))
    });
    let (made, source) = made.inspect_err(|e| host.refused(e.to_string()))?;
    if !dry_run {
        let files = host.files_mut();
        files.register_prefab_entry(&made.path, Some(made.prefab_id.clone()));
        files.selected_row_key = Some(format!("file:{}", made.path));
        files.file_undo_stack.push(FileUndoRecord::Created {
            rel_path: made.path.clone(),
            wrote_disk: true,
            source,
        });
        host.reload_prefabs();
    }
    Ok(made)
}

fn plan(
    host: &mut (impl ProjectFileHost + ?Sized),
    rel_path: &str,
    space: Space,
) -> Result<(CreatedPrefab, String), SceneSdkError> {
    let rel = new_prefab_path(host, rel_path)?;
    let root = project(host)?;
    let target = path(root, &rel, SUFFIX, true)?;
    no_recovery(&target, &rel)?;
    check_held(host, root, &rel)?;
    let name = rel.rsplit('/').next().unwrap_or(&rel);
    let id = name.strip_suffix(SUFFIX).unwrap_or(name).to_owned();
    if host.prefab_drafts().is_some_and(|d| d.contains(&rel)) {
        return Err(refused(
            "document_busy",
            &rel,
            "a prefab that is not open",
            "an open prefab whose file is gone",
            "Save or close the open prefab first, or use another name.",
        ));
    }
    // As the project is now: a file put back since the host's last scan has its ID again.
    let mut on_disk = PrefabRegistry::new();
    // What is wrong with other prefabs is reported when the project opens.
    let _ = on_disk.load_project_prefabs(project(host)?);
    let mut owner = on_disk.project_source(&id).map(|rel| format!("`{rel}`"));
    if owner.is_none()
        && let Some(prefabs) = host.prefab_registry()
        && prefabs.get(&id).is_some()
        && !prefabs.source_is_gone(&id)
    {
        let file = prefabs.project_source(&id).map(|rel| format!("`{rel}`"));
        owner = Some(file.unwrap_or_else(|| "a built-in prefab".to_owned()));
    }
    if let Some(owner) = owner {
        return Err(refused(
            "prefab_id_duplicate",
            &rel,
            "a prefab ID nothing else uses",
            format!("`{id}`, which is {owner}"),
            "A new prefab's ID is its file name. Give the file another name.",
        ));
    }
    let prefab = blank(&id, space);
    crate::document::check_prefab_opens(&prefab)?;
    let text = prefab.to_json_pretty()?;
    Ok((
        CreatedPrefab {
            path: rel,
            prefab_id: id,
        },
        text,
    ))
}

/// Whether undoing the creation of prefab `rel`, written as `source`, would lose anything: its
/// draft's edits, its file's, or a map's use of it.
pub(super) fn check_undo(
    host: &mut (impl ProjectFileHost + ?Sized),
    rel: &str,
    source: &str,
) -> Result<(), SceneSdkError> {
    let edited = |actual: &str| {
        refused(
            "file_changed",
            rel,
            "the prefab as it was created",
            actual,
            "Move the prefab to Trash instead, or put it back as it was before undoing its creation.",
        )
    };
    if let Some(draft) = host.prefab_drafts().and_then(|d| d.get(rel))
        && draft.value().to_json_pretty()? != source
    {
        return Err(edited("unsaved edits in the open prefab"));
    }
    let root = project(host)?.to_owned();
    let target = path(&root, rel, SUFFIX, false)?;
    // Unsaved edits from another program or a crash, which only this prefab can bring back.
    no_recovery(&target, rel)?;
    match crate::document::read_regular_text(&target, super::MAX_REFERENCE_MAP_BYTES) {
        Ok(Some(text)) if text != source => return Err(edited("different contents on disk")),
        // One already gone is only taken off the list.
        Ok(_) => {}
        Err(why) => return Err(edited(&why)),
    }
    let id = PrefabDocument::from_json(source)?.prefab_id;
    if let Some(map) = used_in(host, &root, &id)? {
        return Err(refused(
            "file_in_use",
            rel,
            "a prefab no map uses",
            format!("`{map}` has an entity made from `{id}`"),
            "Delete those entities, save the map, and retry Undo.",
        ));
    }
    Ok(())
}

/// Whether `doc` has an entity made from prefab `id`.
#[must_use]
pub fn uses_prefab(doc: &SceneDocument, id: &str) -> bool {
    doc.entities
        .values()
        .any(|e| e.prefab.as_deref() == Some(id))
}

/// A map with an entity made from prefab `id`: one the host holds, or a file of the project or
/// its recovery copy.
fn used_in(
    host: &(impl ProjectFileHost + ?Sized),
    root: &Path,
    id: &str,
) -> Result<Option<String>, SceneSdkError> {
    if let Some(map) = host.held_prefab_users(id).into_iter().next() {
        return Ok(Some(map));
    }
    let maps = host
        .files()
        .entries
        .values()
        .filter(|e| e.kind == ProjectItemKind::MapScene && !e.is_missing);
    for map in maps.map(|e| &e.rel_path) {
        let recovery = format!("{map}{}", engine_upgrade::RECOVERY_COPY_SUFFIX);
        for file in [map, &recovery] {
            let unknown = |code, why: String| {
                map_error(
                    code,
                    file,
                    format!(
                        "Not undoing the creation of prefab `{id}`: `{file}` cannot be read ({why}), so it may use the prefab."
                    ),
                )
            };
            let Some(text) = read_map(root, file).map_err(|why| unknown(MAP_UNREADABLE, why))?
            else {
                continue;
            };
            match SceneDocument::from_json(&text) {
                Ok(doc) if uses_prefab(&doc, id) => return Ok(Some(file.clone())),
                Ok(_) => {}
                Err(why) if text.contains(id) => {
                    return Err(unknown(MAP_UNPARSEABLE, why.to_string()));
                }
                Err(_) => {}
            }
        }
    }
    Ok(None)
}
