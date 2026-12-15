//! Bounded, project-confined source reads and replace-on-save for sprite import metadata.
use engine_scene::sprite_source::relative;
use std::{
    fs,
    io::{Read, Write},
    path::{Path, PathBuf},
};

pub(super) fn resolve(root: &Path, name: &str, may_create: bool) -> Result<PathBuf, String> {
    if !relative(name) {
        return Err(format!("invalid sprite asset path {name:?}"));
    }
    let mut target = root.to_path_buf();
    for component in name.split('/') {
        target.push(component);
        if fs::symlink_metadata(&target).is_ok_and(|m| m.is_symlink()) {
            return Err(format!(
                "sprite project paths may not contain symlinks: {name}"
            ));
        }
    }
    let parent = target
        .parent()
        .ok_or("missing sprite directory")?
        .canonicalize()
        .map_err(|e| format!("{name}: {e}"))?;
    if !parent.starts_with(root) {
        return Err(format!("sprite asset outside the project: {name}"));
    }
    if target.is_file() || (may_create && !target.exists()) {
        Ok(target)
    } else {
        Err(format!("missing or invalid sprite file: {name}"))
    }
}
/// Opens the project file `name` for reading, as [`read`] does before it reads anything. The
/// file opened must be the regular file [`resolve`] checked: one swapped for a link or another
/// file in between is refused, never read in its place.
pub(super) fn open(root: &Path, name: &str) -> Result<fs::File, String> {
    let path = resolve(root, name, false)?;
    let checked = fs::symlink_metadata(&path).map_err(|e| format!("{name}: {e}"))?;
    let file = fs::File::open(&path).map_err(|e| format!("{name}: {e}"))?;
    let opened = file.metadata().map_err(|e| format!("{name}: {e}"))?;
    if !checked.is_file()
        || !opened.is_file()
        || !engine_scene::document::same_file(&checked, &opened)
    {
        return Err(format!("{name}: it changed while it was being read"));
    }
    Ok(file)
}
pub(super) fn read(root: &Path, name: &str, max: usize) -> Result<Vec<u8>, String> {
    let mut bytes = Vec::new();
    open(root, name)?
        .take(max as u64 + 1)
        .read_to_end(&mut bytes)
        .map_err(|e| format!("{name}: {e}"))?;
    if bytes.len() > max {
        return Err(too_large(name, max));
    }
    Ok(bytes)
}
/// The length of the project file `name` as [`read`] judges it with limit `max`, without
/// reading it: it opens the file as `read` does and refuses it in `read`'s words when it is
/// longer than `max`.
pub(super) fn measure(root: &Path, name: &str, max: usize) -> Result<u64, String> {
    let len = open(root, name)?
        .metadata()
        .map_err(|e| format!("{name}: {e}"))?
        .len();
    if u64::try_from(max).is_ok_and(|max| len > max) {
        return Err(too_large(name, max));
    }
    Ok(len)
}
fn too_large(name: &str, max: usize) -> String {
    format!("{name} exceeds the {max}-byte sprite import limit")
}
pub(super) fn json(root: &Path, name: &str) -> Result<Option<Vec<u8>>, String> {
    let path = resolve(root, name, true)?;
    if !path.exists() {
        return Ok(None);
    }
    read(root, name, engine_sprite_import::MAX_RECIPE_BYTES).map(Some)
}
pub(super) fn lock(root: &Path) -> Result<fs::File, String> {
    let lock = fs::OpenOptions::new()
        .create(true)
        .truncate(false)
        .read(true)
        .write(true)
        .open(resolve(root, ".patina-sprite.lock", true)?)
        .map_err(|e| e.to_string())?;
    lock.lock().map_err(|e| e.to_string())?;
    Ok(lock)
}
pub(super) fn save(
    root: &Path,
    name: &str,
    baseline: &Option<Vec<u8>>,
    next: Option<Vec<u8>>,
) -> Result<Option<Vec<u8>>, String> {
    let path = resolve(root, name, true)?;
    if json(root, name)? != *baseline {
        return Err(format!(
            "{name} changed on disk; reopen the sprite before saving"
        ));
    }
    if &next != baseline {
        if let Some(bytes) = &next {
            engine_scene::document::write_replacement(&path, |f| f.write_all(bytes))
                .map_err(|e| e.to_string())?;
        } else if baseline.is_some() {
            fs::remove_file(path).map_err(|e| e.to_string())?;
        }
    }
    Ok(next)
}
