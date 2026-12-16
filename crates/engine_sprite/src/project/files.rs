//! Bounded, project-confined source reads and replace-on-save for sprite import metadata.
use engine_scene::sprite_source::relative;
use std::{
    fs,
    io::{self, Read, Write},
    path::{Path, PathBuf},
};

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(super) enum ReadKind {
    Missing,
    BadPath,
    TooLarge,
    Unreadable,
    Changed,
}

#[derive(Debug)]
pub(super) struct ReadError {
    pub kind: ReadKind,
    pub message: String,
    pub asset: String,
    pub limit: Option<u64>,
}

impl ReadError {
    pub(super) fn new(kind: ReadKind, name: &str, message: impl Into<String>) -> Self {
        Self {
            kind,
            message: message.into(),
            asset: name.into(),
            limit: None,
        }
    }

    pub(super) fn io(name: &str, error: &io::Error, message: String) -> Self {
        let kind = match error.kind() {
            io::ErrorKind::NotFound => ReadKind::Missing,
            io::ErrorKind::NotADirectory
            | io::ErrorKind::IsADirectory
            | io::ErrorKind::InvalidInput => ReadKind::BadPath,
            _ => ReadKind::Unreadable,
        };
        Self::new(kind, name, message)
    }

    fn missing(name: &str) -> Self {
        Self::new(
            ReadKind::Missing,
            name,
            format!("missing or invalid sprite file: {name}"),
        )
    }

    fn too_large(name: &str, max: usize) -> Self {
        Self {
            kind: ReadKind::TooLarge,
            message: format!("{name} exceeds the {max}-byte sprite import limit"),
            asset: name.into(),
            limit: Some(u64::try_from(max).expect("sprite import limits fit u64")),
        }
    }
}

// Only a missing leaf is optional. Missing parent directories still fail resolution.
fn locate(root: &Path, name: &str) -> Result<(PathBuf, Option<fs::Metadata>), ReadError> {
    if !relative(name) {
        return Err(ReadError::new(
            ReadKind::BadPath,
            name,
            format!("invalid sprite asset path {name:?}"),
        ));
    }
    let symlink = || {
        ReadError::new(
            ReadKind::BadPath,
            name,
            format!("sprite project paths may not contain symlinks: {name}"),
        )
    };
    let mut target = root.to_path_buf();
    let mut components = name.split('/');
    let leaf = components
        .next_back()
        .expect("split always returns at least one component");
    for component in components {
        target.push(component);
        if fs::symlink_metadata(&target).is_ok_and(|m| m.is_symlink()) {
            return Err(symlink());
        }
    }
    let parent = target
        .canonicalize()
        .map_err(|e| ReadError::io(name, &e, format!("{name}: {e}")))?;
    if !parent.starts_with(root) {
        return Err(ReadError::new(
            ReadKind::BadPath,
            name,
            format!("sprite asset outside the project: {name}"),
        ));
    }
    target.push(leaf);
    match fs::symlink_metadata(&target) {
        Ok(meta) if meta.is_symlink() => Err(symlink()),
        Ok(meta) if meta.is_file() => Ok((target, Some(meta))),
        Ok(_) => Err(ReadError::new(
            ReadKind::BadPath,
            name,
            format!("missing or invalid sprite file: {name}"),
        )),
        Err(e) if e.kind() == io::ErrorKind::NotFound => Ok((target, None)),
        Err(e) => Err(ReadError::io(
            name,
            &e,
            format!("missing or invalid sprite file: {name}"),
        )),
    }
}
pub(super) fn resolve_checked(
    root: &Path,
    name: &str,
    may_create: bool,
) -> Result<PathBuf, ReadError> {
    let (path, metadata) = locate(root, name)?;
    if metadata.is_none() && !may_create {
        return Err(ReadError::missing(name));
    }
    Ok(path)
}
pub(super) fn resolve(root: &Path, name: &str, may_create: bool) -> Result<PathBuf, String> {
    resolve_checked(root, name, may_create).map_err(|e| e.message)
}
/// Opens the project file `name` for reading, as [`read`] does before it reads anything. The
/// file opened must be the regular file [`resolve`] checked: one swapped for a link or another
/// file in between is refused, never read in its place.
pub(super) fn open(root: &Path, name: &str) -> Result<fs::File, String> {
    open_checked(root, name).map_err(|e| e.message)
}
pub(super) fn open_checked(root: &Path, name: &str) -> Result<fs::File, ReadError> {
    open_measured(root, name).map(|(file, _)| file)
}
fn open_measured(root: &Path, name: &str) -> Result<(fs::File, u64), ReadError> {
    let (path, metadata) = locate(root, name)?;
    open_verified(
        &path,
        name,
        metadata.ok_or_else(|| ReadError::missing(name))?,
    )
}
fn open_verified(
    path: &Path,
    name: &str,
    checked: fs::Metadata,
) -> Result<(fs::File, u64), ReadError> {
    let file = fs::File::open(path).map_err(|e| {
        let kind = if e.kind() == io::ErrorKind::NotFound {
            ReadKind::Changed
        } else {
            ReadKind::Unreadable
        };
        ReadError::new(kind, name, format!("{name}: {e}"))
    })?;
    let opened = file
        .metadata()
        .map_err(|e| ReadError::new(ReadKind::Unreadable, name, format!("{name}: {e}")))?;
    if !checked.is_file()
        || !opened.is_file()
        || !engine_scene::document::same_file(&checked, &opened)
    {
        return Err(ReadError::new(
            ReadKind::Changed,
            name,
            format!("{name}: it changed while it was being read"),
        ));
    }
    Ok((file, opened.len()))
}
pub(super) fn read(root: &Path, name: &str, max: usize) -> Result<Vec<u8>, String> {
    read_checked(root, name, max).map_err(|e| e.message)
}
pub(super) fn read_checked(root: &Path, name: &str, max: usize) -> Result<Vec<u8>, ReadError> {
    read_bounded(open_checked(root, name)?, name, max)
}
fn read_bounded(file: fs::File, name: &str, max: usize) -> Result<Vec<u8>, ReadError> {
    let mut bytes = Vec::new();
    let bound = u64::try_from(max)
        .ok()
        .and_then(|n| n.checked_add(1))
        .ok_or_else(|| ReadError::new(ReadKind::Unreadable, name, "sprite read limit overflow"))?;
    file.take(bound)
        .read_to_end(&mut bytes)
        .map_err(|e| ReadError::new(ReadKind::Unreadable, name, format!("{name}: {e}")))?;
    if bytes.len() > max {
        return Err(ReadError::too_large(name, max));
    }
    Ok(bytes)
}
/// The length of the project file `name` as [`read`] judges it with limit `max`, without
/// reading it: it opens the file as `read` does and refuses it in `read`'s words when it is
/// longer than `max`.
pub(super) fn measure_checked(root: &Path, name: &str, max: usize) -> Result<u64, ReadError> {
    let (_, len) = open_measured(root, name)?;
    if u64::try_from(max).is_ok_and(|max| len > max) {
        return Err(ReadError::too_large(name, max));
    }
    Ok(len)
}
pub(super) fn json(root: &Path, name: &str) -> Result<Option<Vec<u8>>, String> {
    json_checked(root, name).map_err(|e| e.message)
}
pub(super) fn json_checked(root: &Path, name: &str) -> Result<Option<Vec<u8>>, ReadError> {
    read_optional_checked(root, name, engine_sprite_import::MAX_RECIPE_BYTES)
}
/// Only an absent leaf is optional. A missing parent is a resolution error.
pub(super) fn read_optional_checked(
    root: &Path,
    name: &str,
    max: usize,
) -> Result<Option<Vec<u8>>, ReadError> {
    let (path, metadata) = locate(root, name)?;
    let Some(checked) = metadata else {
        #[cfg(test)]
        tests::after_missing_leaf();
        // A NotFound lookup can also mean an intermediate component isn't a directory.
        if !path.parent().is_some_and(Path::is_dir) {
            return Err(ReadError::new(
                ReadKind::BadPath,
                name,
                format!("inaccessible parent directory for {name}"),
            ));
        }
        return Ok(None);
    };
    let (file, _) = open_verified(&path, name, checked)?;
    read_bounded(file, name, max).map(Some)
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

#[cfg(test)]
mod tests {
    use super::*;
    use crate::project::{OpenError, SpriteDocument};

    std::thread_local! {
        static REPLACE_PARENT: std::cell::Cell<Option<PathBuf>> = const { std::cell::Cell::new(None) };
    }

    pub(super) fn after_missing_leaf() {
        if let Some(parent) = REPLACE_PARENT.take() {
            fs::remove_dir(&parent).unwrap();
            fs::write(parent, b"replacement").unwrap();
        }
    }

    #[test]
    fn open_refuses_a_parent_replaced_after_the_missing_leaf_lookup() {
        let dir = tempfile::tempdir().unwrap();
        let parent = dir.path().join("folder");
        fs::create_dir(&parent).unwrap();
        let recipe = "folder/a.sprite.json";
        SpriteDocument::open(dir.path(), recipe).unwrap();

        // A pre-existing file parent fails earlier in locate on Linux.
        REPLACE_PARENT.set(Some(parent.clone()));
        let Err(message) = SpriteDocument::open(dir.path(), recipe) else {
            panic!("accepted a missing recipe under a regular file");
        };
        assert_eq!(
            message,
            format!("inaccessible parent directory for {recipe}")
        );
        assert_eq!(fs::read(parent).unwrap(), b"replacement");
    }

    #[test]
    fn read_and_measure_report_the_same_limit_and_keep_the_editor_message() {
        let dir = tempfile::tempdir().unwrap();
        let root = &dir.path().canonicalize().unwrap();
        fs::write(root.join("art.png"), b"art").unwrap();
        assert_eq!(read_checked(root, "art.png", 3).unwrap(), b"art");
        assert_eq!(measure_checked(root, "art.png", 3).unwrap(), 3);
        for error in [
            read_checked(root, "art.png", 2).unwrap_err(),
            measure_checked(root, "art.png", 2).unwrap_err(),
        ] {
            assert_eq!(error.kind, ReadKind::TooLarge);
            assert_eq!(error.asset, "art.png");
            assert_eq!(error.limit, Some(2));
            assert_eq!(
                error.message,
                "art.png exceeds the 2-byte sprite import limit"
            );
            assert_eq!(read(root, "art.png", 2).unwrap_err(), error.message);
        }
    }

    #[test]
    fn only_an_absent_leaf_is_optional_for_json() {
        let dir = tempfile::tempdir().unwrap();
        let root = &dir.path().canonicalize().unwrap();
        fs::create_dir(root.join("folder")).unwrap();
        assert_eq!(json_checked(root, "folder/a.json").unwrap(), None);
        let absent = json_checked(root, "absent/a.json").unwrap_err();
        assert_eq!(absent.kind, ReadKind::Missing);
        assert_eq!(absent.asset, "absent/a.json");
        fs::write(root.join("file"), b"regular file").unwrap();
        assert!(json_checked(root, "file/a.json").is_err());
        for name in ["../art.png", "folder", "/outside.png"] {
            let error = read_checked(root, name, 2).unwrap_err();
            assert_eq!(error.kind, ReadKind::BadPath);
            assert_eq!(error.asset, name);
            assert_eq!(error.limit, None);
        }
    }

    #[cfg(unix)]
    #[test]
    fn symlinked_parent_and_dangling_leaf_are_bad_paths() {
        let dir = tempfile::tempdir().unwrap();
        let root = &dir.path().canonicalize().unwrap();
        std::os::unix::fs::symlink("absent", root.join("link")).unwrap();
        for name in ["link", "link/recipe.json"] {
            let error = json_checked(root, name).unwrap_err();
            assert_eq!(error.kind, ReadKind::BadPath);
            assert_eq!(error.asset, name);
            assert!(error.message.contains("symlinks"));
        }
    }

    #[test]
    fn disappearance_after_resolution_is_a_change() {
        let dir = tempfile::tempdir().unwrap();
        let root = &dir.path().canonicalize().unwrap();
        let name = "art.png";
        fs::write(root.join(name), b"art").unwrap();
        let (path, metadata) = locate(root, name).unwrap();
        fs::remove_file(&path).unwrap();
        let error = open_verified(&path, name, metadata.unwrap()).unwrap_err();
        assert_eq!(error.kind, ReadKind::Changed);
        assert_eq!(
            open_checked(root, name).unwrap_err().kind,
            ReadKind::Missing
        );
        let denied = io::Error::from(io::ErrorKind::PermissionDenied);
        assert_eq!(
            ReadError::io(name, &denied, denied.to_string()).kind,
            ReadKind::Unreadable
        );
    }

    #[test]
    fn preview_distinguishes_missing_recipe_missing_media_and_malformed_data() {
        let dir = tempfile::tempdir().unwrap();
        let root = dir.path();
        let recipe = "test.sprite.json";
        let check_missing = |expected: &str| {
            let document = SpriteDocument::open_checked(root, recipe).unwrap();
            let Err(OpenError::File(error)) = document.preview_checked() else {
                panic!("expected missing {expected}");
            };
            assert_eq!(error.kind, ReadKind::Missing);
            assert_eq!(error.asset, expected);
            assert_eq!(document.preview().err().unwrap(), error.message);
        };
        check_missing(recipe);
        fs::write(root.join(recipe), br#"{"version":1,"id":"test","name":"Test","sources":[{"id":"art","path":"art.png"}],"layout":{"kind":"images"}}"#).unwrap();
        check_missing("art.png");
        fs::write(root.join(recipe), "{").unwrap();
        assert!(matches!(
            SpriteDocument::open_checked(root, recipe),
            Err(OpenError::Sprite(_))
        ));
    }

    #[test]
    fn native_preview_and_tilemap_keep_the_source_read_error() {
        let dir = tempfile::tempdir().unwrap();
        let name = "map.aseprite";
        let path = dir.path().join(name);
        fs::write(&path, b"").unwrap();
        let doc = SpriteDocument::open_checked(dir.path(), name).unwrap();
        fs::remove_file(path).unwrap();
        for result in [
            doc.preview_checked().map(|_| ()),
            doc.cooked_tilemap_checked(0, false, 128).map(|_| ()),
        ] {
            let Err(OpenError::File(error)) = result else {
                panic!("expected a missing native source");
            };
            assert_eq!(error.kind, ReadKind::Missing);
            assert_eq!(error.asset, name);
        }
    }
}
