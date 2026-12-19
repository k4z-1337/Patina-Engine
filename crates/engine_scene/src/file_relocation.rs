//! Relocate a native project file together with the companion opened by its editor tab.
use std::fs;
use std::io::{self, Write};
use std::path::Path;

use crate::{SceneSdkError, document::write_replacement};
use serde::Deserialize;
use serde_json::value::RawValue;

use crate::project_files::ProjectItemKind;

#[derive(Deserialize)]
struct Sheet<'a> {
    #[serde(borrow)]
    meta: Option<Meta<'a>>,
}

#[derive(Deserialize)]
struct Meta<'a> {
    #[serde(borrow)]
    image: Option<&'a RawValue>,
}

/// Replace just the image string. Re-encoding the full object could change Aseprite hash
/// frame order, which determines both clip indices and event timing.
fn renamed_atlas(text: String, old: &Path, new: &Path) -> Result<Option<String>, SceneSdkError> {
    if old.file_name() == new.file_name() {
        return Ok(None);
    }
    let sheet: Sheet<'_> = serde_json::from_str(&text)?;
    let Some(token) = sheet
        .meta
        .and_then(|m| m.image)
        .map(|raw| RawValue::get(raw).to_owned())
    else {
        return Ok(None);
    };
    let old_name: String = serde_json::from_str(&token)?;
    if Some(old_name.as_ref()) != old.file_name() {
        return Ok(None);
    }
    let new_name = new
        .file_name()
        .and_then(|v| v.to_str())
        .ok_or_else(|| SceneSdkError::Io("Invalid atlas basename".into()))?;
    let replacement = serde_json::to_string(new_name)?;
    let mut expected: serde_json::Value = serde_json::from_str(&text)?;
    expected["meta"]["image"] = serde_json::Value::String(new_name.to_owned());
    // The same text can appear elsewhere (a frame named after the image); take the occurrence
    // whose replacement changes exactly `meta.image`. Aseprite writes `meta` last.
    for (offset, _) in text.rmatch_indices(token.as_str()) {
        let mut candidate = text.clone();
        candidate.replace_range(offset..offset + token.len(), &replacement);
        if serde_json::from_str::<serde_json::Value>(&candidate).is_ok_and(|v| v == expected) {
            return Ok(Some(candidate));
        }
    }
    Err(SceneSdkError::Io(format!(
        "Could not rename the image `{old_name}` inside its atlas JSON."
    )))
}

fn io_error(e: io::Error) -> SceneSdkError {
    SceneSdkError::Io(e.to_string())
}

/// Whether `dst`, a spelling of `src` that differs only in letter case, names `src` itself
/// because the volume ignores case (default macOS; Windows is always taken as such). A folder
/// that lists `dst` under its own exact name holds a second file, as a Linux hard link does.
fn names_own_file_by_case(src: &Path, dst: &Path) -> Result<bool, SceneSdkError> {
    if cfg!(windows) {
        return Ok(true);
    }
    let (Ok(a), Ok(b)) = (fs::symlink_metadata(src), fs::symlink_metadata(dst)) else {
        return Ok(false);
    };
    if !crate::document::same_file(&a, &b) {
        return Ok(false);
    }
    let (Some(dir), Some(name)) = (dst.parent(), dst.file_name()) else {
        return Ok(false);
    };
    for entry in fs::read_dir(dir).map_err(io_error)? {
        if entry.map_err(io_error)?.file_name() == name {
            return Ok(false);
        }
    }
    Ok(true)
}

fn check_destination(dst: &Path, case_only: bool) -> Result<(), SceneSdkError> {
    if !case_only && dst.try_exists().map_err(io_error)? {
        return Err(SceneSdkError::Io(format!(
            "Destination already exists: {}",
            dst.display()
        )));
    }
    Ok(())
}

/// The project's Trash folder. Studio's scan skips dot-folders, so trashed files leave the
/// Files tree but stay on disk until the user empties the folder.
pub const TRASH_DIR: &str = ".patina-trash";

fn confined(root: &Path, rel: &str) -> Result<std::path::PathBuf, SceneSdkError> {
    crate::project_path::confined_join(root, rel).map_err(|reason| {
        SceneSdkError::ValidationFailed {
            component: "project".to_owned(),
            field: "rel_path".to_owned(),
            reason,
        }
    })
}

/// A `.json` beside a PNG larger than this, in bytes, is taken for its sheet without its
/// contents being checked, as every such sibling was before sheets were told apart; a rename
/// that changes the PNG's name still reads it to rewrite `meta.image`. A policy limit.
const MAX_SHEET_PROBE_BYTES: u64 = 64 * 1024 * 1024;

/// Whether `json`, beside the PNG named `png_name`, is that PNG's sheet: JSON with a `frames`
/// list or map (the shape Studio's viewport reads as a sheet), or whose `meta.image` names the
/// PNG. Anything else of that name is some other file and stays where it is: other JSON, a
/// file that is not JSON, a folder. A file that cannot be read is an error naming it.
fn is_sheet(json: &Path, png_name: Option<&std::ffi::OsStr>) -> Result<bool, SceneSdkError> {
    let meta = match fs::metadata(json) {
        Ok(meta) => meta,
        Err(e) if e.kind() == io::ErrorKind::NotFound => return Ok(false),
        Err(e) => return Err(unreadable_sibling(json, &e)),
    };
    if !meta.is_file() {
        return Ok(false);
    }
    if meta.len() > MAX_SHEET_PROBE_BYTES {
        return Ok(true);
    }
    let bytes = fs::read(json).map_err(|e| unreadable_sibling(json, &e))?;
    let Ok(value) = serde_json::from_slice::<serde_json::Value>(&bytes) else {
        return Ok(false);
    };
    let frames = value
        .get("frames")
        .is_some_and(|f| f.is_array() || f.is_object());
    let image = value
        .get("meta")
        .and_then(|m| m.get("image"))
        .and_then(serde_json::Value::as_str);
    Ok(frames || image.is_some_and(|i| png_name.is_some_and(|n| n == i)))
}

fn unreadable_sibling(json: &Path, e: &io::Error) -> SceneSdkError {
    SceneSdkError::Io(format!(
        "Cannot read `{}` to tell whether it is the sheet of the PNG beside it: {e}. Fix its \
         permissions or move it aside, then try again.",
        json.display()
    ))
}

/// The project-relative companions that travel with `rel`: a sound's `.meta.json`, a PNG
/// sprite's sheet ([`is_sheet`]).
fn companion_rels(
    root: &Path,
    rel: &str,
    kind: ProjectItemKind,
) -> Result<Vec<String>, SceneSdkError> {
    Ok(match kind {
        ProjectItemKind::Sound => vec![format!("{rel}.meta.json")],
        ProjectItemKind::Sprite if rel.to_ascii_lowercase().ends_with(".png") => {
            let sheet = format!("{}.json", &rel[..rel.len() - ".png".len()]);
            if is_sheet(&confined(root, &sheet)?, Path::new(rel).file_name())? {
                vec![sheet]
            } else {
                Vec::new()
            }
        }
        _ => Vec::new(),
    })
}

/// Move `rel` and its companions into a new numbered slot of the project's [`TRASH_DIR`],
/// returning where each went. Only a PNG's `.json` sibling is read, to tell whether it is the
/// sheet, and nothing is deleted, so the files survive Studio closing or crashing. On a failure, whatever moved is moved back.
pub fn move_to_trash(
    root: &Path,
    rel: &str,
    kind: ProjectItemKind,
) -> Result<Vec<(String, std::path::PathBuf)>, SceneSdkError> {
    if !confined(root, rel)?.try_exists().map_err(io_error)? {
        return Ok(Vec::new());
    }
    let mut rels = vec![rel.to_owned()];
    for companion in companion_rels(root, rel, kind)? {
        if confined(root, &companion)?.try_exists().map_err(io_error)? {
            rels.push(companion);
        }
    }
    let trash = root.join(TRASH_DIR);
    if fs::symlink_metadata(&trash).is_ok_and(|m| !m.file_type().is_dir()) {
        return Err(SceneSdkError::Io(format!(
            "`{TRASH_DIR}` in the project is not a folder; move it aside to use Trash."
        )));
    }
    fs::create_dir_all(&trash).map_err(io_error)?;
    let mut n: u64 = 1;
    let slot = loop {
        let slot = trash.join(n.to_string());
        match fs::create_dir(&slot) {
            Ok(()) => break slot,
            Err(e) if e.kind() == io::ErrorKind::AlreadyExists => {
                n = n
                    .checked_add(1)
                    .ok_or_else(|| SceneSdkError::Io("The project's Trash is full.".into()))?;
            }
            Err(e) => return Err(io_error(e)),
        }
    };
    let mut moved: Vec<(String, std::path::PathBuf)> = Vec::new();
    for r in rels {
        let from = confined(root, &r)?;
        let to = slot.join(&r);
        let result = to
            .parent()
            .map_or(Ok(()), fs::create_dir_all)
            .and_then(|()| fs::rename(&from, &to));
        if let Err(e) = result {
            for (back, held) in moved.iter().rev() {
                let _ = fs::rename(held, root.join(back));
            }
            return Err(io_error(e));
        }
        moved.push((r, to));
    }
    Ok(moved)
}

/// Move trashed files back. Refuses, changing nothing, if any original path is taken again.
pub fn restore_from_trash(
    root: &Path,
    trashed: &[(String, std::path::PathBuf)],
) -> Result<(), SceneSdkError> {
    for (rel, held) in trashed {
        if confined(root, rel)?.try_exists().map_err(io_error)? {
            return Err(SceneSdkError::Io(format!(
                "Cannot restore `{rel}` from Trash: a file now exists there. Rename or move it, then Undo again."
            )));
        }
        if !held.try_exists().map_err(io_error)? {
            return Err(SceneSdkError::Io(format!(
                "Cannot restore `{rel}`: it is no longer in the project's Trash ({}).",
                held.display()
            )));
        }
    }
    let mut restored: Vec<(&std::path::PathBuf, std::path::PathBuf)> = Vec::new();
    for (rel, held) in trashed {
        let to = confined(root, rel)?;
        let result = to
            .parent()
            .map_or(Ok(()), fs::create_dir_all)
            .and_then(|()| fs::rename(held, &to));
        if let Err(e) = result {
            for (held, to) in restored.iter().rev() {
                let _ = fs::rename(to, held);
            }
            return Err(io_error(e));
        }
        restored.push((held, to));
    }
    // Tidy the now-empty slot folders; anything left in them stays.
    let trash = root.join(TRASH_DIR);
    for (_, held) in trashed {
        let mut dir = held.parent();
        while let Some(d) = dir {
            if d == trash || !d.starts_with(&trash) || fs::remove_dir(d).is_err() {
                break;
            }
            dir = d.parent();
        }
    }
    Ok(())
}

pub fn relocate(
    root: &Path,
    old: &str,
    new: &str,
    kind: ProjectItemKind,
) -> Result<bool, SceneSdkError> {
    let confined = |rel: &str| {
        crate::project_path::confined_join(root, rel).map_err(|reason| {
            SceneSdkError::ValidationFailed {
                component: "project".to_owned(),
                field: "rel_path".to_owned(),
                reason,
            }
        })
    };
    let src = confined(old)?;
    let dst = confined(new)?;
    let case_only = old.eq_ignore_ascii_case(new)
        && (cfg!(windows) || (old != new && names_own_file_by_case(&src, &dst)?));
    check_destination(&dst, case_only)?;
    if !src.try_exists().map_err(io_error)? {
        return Ok(false);
    }
    let companions = match kind {
        ProjectItemKind::Sound => Some((
            src.with_added_extension("meta.json"),
            dst.with_added_extension("meta.json"),
        )),
        ProjectItemKind::Sprite
            if src
                .extension()
                .is_some_and(|e| e.eq_ignore_ascii_case("png")) =>
        {
            let to = dst.with_extension("json");
            if is_sheet(&src.with_extension("json"), src.file_name())? {
                Some((src.with_extension("json"), to))
            } else {
                // The PNG would take another sprite's sheet as its own, and an Undo would then
                // carry that sheet back with it.
                // An extension-case rename (`hero.png` to `hero.PNG`) keeps its own sheet.
                if !case_only && to != src.with_extension("json") && is_sheet(&to, dst.file_name())?
                {
                    return Err(SceneSdkError::Io(format!(
                        "`{}` is another sprite's sheet; the renamed PNG would take it as its \
                         own. Rename or move that sheet first.",
                        to.display()
                    )));
                }
                None
            }
        }
        _ => None,
    };
    let mut companion = None;
    if let Some((from, to)) = companions
        && from != to
    {
        check_destination(&to, case_only)?;
        if from.try_exists().map_err(io_error)? {
            // Only a new file name changes `meta.image`; a move keeps it.
            let replacement = if kind == ProjectItemKind::Sprite
                && src.file_name() != dst.file_name()
            {
                let text = fs::read_to_string(&from).map_err(|e| unreadable_sibling(&from, &e))?;
                renamed_atlas(text, &src, &dst).map_err(|e| {
                    SceneSdkError::Io(format!(
                        "Cannot rename the image inside the sheet `{}`: {e}",
                        from.display()
                    ))
                })?
            } else {
                None
            };
            companion = Some((from, to, replacement));
        }
    }
    if let Some(parent) = dst.parent() {
        fs::create_dir_all(parent).map_err(io_error)?;
    }
    fs::rename(&src, &dst).map_err(io_error)?;
    if let Some((from, to, replacement)) = companion {
        let metadata_result = fs::rename(&from, &to).map_err(io_error).and_then(|()| {
            if let Some(contents) = replacement
                && let Err(e) = write_replacement(&to, |w| w.write_all(contents.as_bytes()))
            {
                return Err(restore(io_error(e), &to, &from));
            }
            Ok(())
        });
        if let Err(e) = metadata_result {
            return Err(restore(e, &dst, &src));
        }
    }
    Ok(true)
}

fn restore(error: SceneSdkError, from: &Path, to: &Path) -> SceneSdkError {
    match fs::rename(from, to) {
        Ok(()) => error,
        Err(rollback) => SceneSdkError::Io(format!(
            "{error}. Restoring {} failed: {rollback}",
            to.display()
        )),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn renaming_an_atlas_changes_only_its_image_and_keeps_frame_order() {
        // A frame named like the image must not be the one renamed.
        let text = r#"{"frames":{"hero.png":{"x":1},"b":{"x":2}},"meta":{"image":"hero.png","size":{"w":2}}}"#;
        let out = renamed_atlas(
            text.to_owned(),
            Path::new("a/hero.png"),
            Path::new("a/knight.png"),
        )
        .unwrap()
        .unwrap();
        assert_eq!(
            out,
            r#"{"frames":{"hero.png":{"x":1},"b":{"x":2}},"meta":{"image":"knight.png","size":{"w":2}}}"#
        );
        let other = r#"{"meta":{"image":"other.png"}}"#;
        assert_eq!(
            renamed_atlas(other.to_owned(), Path::new("hero.png"), Path::new("k.png")).unwrap(),
            None
        );
    }

    /// A PNG's `.json` sibling travels with it only when it is the PNG's sheet: it lists
    /// frames, as the viewport reads one, or its `meta.image` names the PNG. Other JSON, or a
    /// file that is not JSON at all, stays where it is and never blocks the rename or Trash,
    /// and renaming back moves exactly what moved.
    #[test]
    fn only_a_sheet_travels_with_its_png() {
        let sheet = r#"{"frames":{"hero 0":{"frame":{"x":0,"y":0,"w":1,"h":1}}},"meta":{"image":"hero.png"}}"#;
        for (sibling, travels) in [
            (sheet.as_bytes(), true),
            (br#"{"frames":[]}"#.as_slice(), true),
            (br#"{"meta":{"image":"hero.png"}}"#.as_slice(), true),
            (br#"{"meta":{"image":"other.png"}}"#.as_slice(), false),
            (br#"{"meta":{}}"#.as_slice(), false),
            (br#"{"notes":"unrelated"}"#.as_slice(), false),
            (br#"{"frames":"no"}"#.as_slice(), false),
            (b"not json".as_slice(), false),
            (b"\xff\xfe".as_slice(), false),
        ] {
            let root = tempfile::tempdir().unwrap();
            let root = root.path();
            fs::create_dir(root.join("sprites")).unwrap();
            fs::write(root.join("sprites/hero.png"), b"png").unwrap();
            fs::write(root.join("sprites/hero.json"), sibling).unwrap();
            let what = String::from_utf8_lossy(sibling).into_owned();
            assert!(
                relocate(
                    root,
                    "sprites/hero.png",
                    "sprites/knight.png",
                    ProjectItemKind::Sprite
                )
                .unwrap(),
                "{what}"
            );
            assert!(root.join("sprites/knight.png").is_file());
            assert_eq!(root.join("sprites/knight.json").exists(), travels, "{what}");
            assert_eq!(root.join("sprites/hero.json").exists(), !travels, "{what}");
            if travels {
                let moved = fs::read_to_string(root.join("sprites/knight.json")).unwrap();
                assert!(!moved.contains("\"hero.png\""), "{moved}");
            } else {
                assert_eq!(fs::read(root.join("sprites/hero.json")).unwrap(), sibling);
            }
            // Renaming back, as Undo does, moves exactly what moved and restores its bytes.
            relocate(
                root,
                "sprites/knight.png",
                "sprites/hero.png",
                ProjectItemKind::Sprite,
            )
            .unwrap();
            assert!(!root.join("sprites/knight.json").exists(), "{what}");
            assert_eq!(
                fs::read(root.join("sprites/hero.json")).unwrap(),
                sibling,
                "{what}"
            );
            relocate(
                root,
                "sprites/hero.png",
                "sprites/knight.png",
                ProjectItemKind::Sprite,
            )
            .unwrap();

            let trashed =
                move_to_trash(root, "sprites/knight.png", ProjectItemKind::Sprite).unwrap();
            let rels: Vec<_> = trashed.iter().map(|(rel, _)| rel.as_str()).collect();
            if travels {
                assert_eq!(
                    rels,
                    ["sprites/knight.png", "sprites/knight.json"],
                    "{what}"
                );
            } else {
                assert_eq!(rels, ["sprites/knight.png"], "{what}");
                assert!(root.join("sprites/hero.json").is_file());
            }
        }
    }

    /// A PNG never takes another sprite's sheet as its own by a rename, while other JSON at
    /// the destination, or a folder of the sheet's name beside the PNG, blocks nothing.
    #[test]
    fn a_rename_never_adopts_another_sprites_sheet() {
        let root = tempfile::tempdir().unwrap();
        let root = root.path();
        fs::create_dir(root.join("sprites")).unwrap();
        fs::write(root.join("sprites/hero.png"), b"png").unwrap();
        for orphan in [r#"{"frames":[]}"#, r#"{"meta":{"image":"knight.png"}}"#] {
            fs::write(root.join("sprites/knight.json"), orphan).unwrap();
            let refused = relocate(
                root,
                "sprites/hero.png",
                "sprites/knight.png",
                ProjectItemKind::Sprite,
            )
            .unwrap_err()
            .to_string();
            assert!(refused.contains("another sprite's sheet"), "{refused}");
            assert!(root.join("sprites/hero.png").is_file());
            assert_eq!(
                fs::read_to_string(root.join("sprites/knight.json")).unwrap(),
                orphan
            );
        }
        fs::write(root.join("sprites/knight.json"), r#"{"notes":1}"#).unwrap();
        assert!(
            relocate(
                root,
                "sprites/hero.png",
                "sprites/knight.png",
                ProjectItemKind::Sprite
            )
            .unwrap()
        );
        assert_eq!(
            fs::read_to_string(root.join("sprites/knight.json")).unwrap(),
            r#"{"notes":1}"#
        );

        fs::remove_file(root.join("sprites/knight.json")).unwrap();
        fs::create_dir(root.join("sprites/knight.json")).unwrap();
        for (from, to) in [("knight", "hero"), ("hero", "knight")] {
            let (from, to) = (format!("sprites/{from}.png"), format!("sprites/{to}.png"));
            assert!(relocate(root, &from, &to, ProjectItemKind::Sprite).unwrap());
            assert!(root.join("sprites/knight.json").is_dir());
        }
        let trashed = move_to_trash(root, "sprites/knight.png", ProjectItemKind::Sprite).unwrap();
        assert_eq!(trashed.len(), 1);
        assert!(root.join("sprites/knight.json").is_dir());
    }

    /// A rename that changes only the extension's case keeps the sprite's own sheet, and
    /// renaming back is not refused as if that sheet were another sprite's.
    #[test]
    fn an_extension_case_rename_keeps_its_own_sheet_both_ways() {
        let root = tempfile::tempdir().unwrap();
        let root = root.path();
        fs::create_dir(root.join("sprites")).unwrap();
        fs::write(root.join("sprites/hero.png"), b"png").unwrap();
        let sheet = r#"{"meta":{"image":"hero.png"}}"#;
        fs::write(root.join("sprites/hero.json"), sheet).unwrap();
        if cfg!(windows) {
            return;
        }
        let ext = |from: &str, to: &str| {
            relocate(root, from, to, ProjectItemKind::Sprite).unwrap();
        };
        ext("sprites/hero.png", "sprites/hero.PNG");
        ext("sprites/hero.PNG", "sprites/hero.png");
        assert!(root.join("sprites/hero.png").is_file());
        assert_eq!(
            fs::read_to_string(root.join("sprites/hero.json")).unwrap(),
            sheet
        );
    }

    /// On a case-sensitive volume a name that differs only in case is another file, even a
    /// hard link to the same one, and a rename onto it is still refused.
    #[cfg(unix)]
    #[test]
    fn a_case_twin_on_a_case_sensitive_volume_is_another_file() {
        let root = tempfile::tempdir().unwrap();
        let root = root.path();
        fs::create_dir(root.join("sprites")).unwrap();
        fs::write(root.join("sprites/hero.png"), b"png").unwrap();
        if root.join("sprites/HERO.png").exists() {
            return; // A case-insensitive volume: covered by the extension-case test.
        }
        fs::hard_link(root.join("sprites/hero.png"), root.join("sprites/HERO.png")).unwrap();
        let src = root.join("sprites/hero.png");
        assert!(!names_own_file_by_case(&src, &root.join("sprites/HERO.png")).unwrap());
        assert!(!names_own_file_by_case(&src, &root.join("sprites/Hero.png")).unwrap());
        let refused = relocate(
            root,
            "sprites/hero.png",
            "sprites/HERO.png",
            ProjectItemKind::Sprite,
        )
        .unwrap_err();
        assert!(
            refused.to_string().contains("Destination already exists"),
            "{refused}"
        );
        assert!(root.join("sprites/hero.png").is_file());
    }

    /// A sibling too large to check is taken for the sheet, as every sibling was before, and
    /// travels to Trash without being read; one that cannot be read is refused by name.
    #[test]
    fn a_large_sibling_travels_unread_and_an_unreadable_one_is_named() {
        let root = tempfile::tempdir().unwrap();
        let root = root.path();
        fs::create_dir(root.join("sprites")).unwrap();
        fs::write(root.join("sprites/big.png"), b"png").unwrap();
        // Sparse: no space is used.
        fs::File::create(root.join("sprites/big.json"))
            .unwrap()
            .set_len(MAX_SHEET_PROBE_BYTES + 1)
            .unwrap();
        let trashed = move_to_trash(root, "sprites/big.png", ProjectItemKind::Sprite).unwrap();
        assert_eq!(trashed.len(), 2);
        assert!(!root.join("sprites/big.json").exists());

        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt;
            fs::write(root.join("sprites/shut.png"), b"png").unwrap();
            let shut = root.join("sprites/shut.json");
            fs::write(&shut, r#"{"frames":[]}"#).unwrap();
            fs::set_permissions(&shut, fs::Permissions::from_mode(0o000)).unwrap();
            // A superuser reads it anyway; only the refusal needs the permission to bite.
            if fs::read(&shut).is_err() {
                let refused = move_to_trash(root, "sprites/shut.png", ProjectItemKind::Sprite)
                    .unwrap_err()
                    .to_string();
                assert!(refused.contains("shut.json"), "{refused}");
                assert!(root.join("sprites/shut.png").is_file());
            }
            fs::set_permissions(&shut, fs::Permissions::from_mode(0o644)).unwrap();
        }
    }

    #[test]
    fn the_atlas_rename_uses_no_pointer_arithmetic() {
        // Pointer-width hard rule 1: no pointer-to-integer tricks.
        let source = include_str!("file_relocation.rs");
        assert!(!source.contains(concat!("as_ptr()", " as usize")));
    }
}
