//! Project-relative paths. Every file Studio, MCP or a game reads or writes for a project is
//! named by a path relative to the project folder, and must stay inside it: a scene, script
//! or command from an untrusted project must not read, overwrite, move or delete anything
//! else on the machine.
#![forbid(unsafe_code)]

use std::path::{Path, PathBuf};

/// Longest project-relative path accepted, in bytes. A policy limit.
pub const MAX_PROJECT_PATH_BYTES: usize = 1024;

/// Canonical extension for Patina scene documents (`*.scene.json`), matched
/// ASCII-case-insensitively across filesystem discovery and Studio document keys.
pub const SCENE_JSON_EXT: &str = ".scene.json";

/// Strips a trailing `.scene.json` suffix in any ASCII letter case (`".scene.json"`,
/// `".SCENE.JSON"`, `".Scene.Json"`).
pub fn strip_scene_json_suffix(s: &str) -> Option<&str> {
    let prefix_len = s.len().checked_sub(SCENE_JSON_EXT.len())?;
    // `SCENE_JSON_EXT` is pure ASCII, so matching tail bytes guarantees `prefix_len` lies on a
    // UTF-8 character boundary.
    s.as_bytes()[prefix_len..]
        .eq_ignore_ascii_case(SCENE_JSON_EXT.as_bytes())
        .then(|| &s[..prefix_len])
}

/// Whether `s` ends with `.scene.json` in any ASCII letter case.
pub fn has_scene_json_suffix(s: &str) -> bool {
    strip_scene_json_suffix(s).is_some()
}

/// Whether `path`'s file name ends with `.scene.json` in any ASCII letter case.
pub fn has_scene_json_ext(path: &Path) -> bool {
    path.file_name()
        .is_some_and(|name| has_scene_json_suffix(&name.to_string_lossy()))
}

/// Check that `rel` names a file inside the project: `/`-separated, not empty, not absolute,
/// with no `.`/`..`/empty segment, no `\`, `:`, NUL or control characters, and at most
/// [`MAX_PROJECT_PATH_BYTES`]. The error says what is wrong, for a validation message.
pub fn validate_rel(rel: &str) -> Result<(), String> {
    if rel.is_empty() {
        return Err("the path is empty".into());
    }
    if rel.len() > MAX_PROJECT_PATH_BYTES {
        return Err(format!(
            "the path is {} bytes; at most {MAX_PROJECT_PATH_BYTES} are allowed",
            rel.len()
        ));
    }
    if rel.starts_with('/') {
        return Err(format!(
            "`{rel}` is absolute; use a path relative to the project folder"
        ));
    }
    if let Some(c) = rel
        .chars()
        .find(|c| matches!(c, '\\' | ':') || c.is_control())
    {
        return Err(format!(
            "`{}` contains {c:?}; use `/` between folders and no drive letters",
            rel.escape_debug()
        ));
    }
    if rel.split('/').any(|seg| matches!(seg, "" | "." | "..")) {
        return Err(format!(
            "`{rel}` has an empty, `.` or `..` segment; name a file inside the project"
        ));
    }
    Ok(())
}

/// Resolve `rel`, written relative to the project folder `base` (itself project-relative,
/// `""` for the root), to a project-relative path. `..` may climb toward the root but not past
/// it: `("scenes", "../tiles/a.png")` is `tiles/a.png`, `("scenes", "../../a.png")` is an error.
pub fn resolve_rel(base: &str, rel: &str) -> Result<String, String> {
    if rel.starts_with('/') || rel.contains(['\\', ':']) || rel.chars().any(char::is_control) {
        return Err(format!(
            "`{}` must be a `/`-separated path relative to its folder",
            rel.escape_debug()
        ));
    }
    let mut out: Vec<&str> = Vec::new();
    for seg in base.split('/').chain(rel.split('/')) {
        match seg {
            "" | "." => {}
            ".." => {
                if out.pop().is_none() {
                    return Err(format!("`{rel}` climbs out of the project folder"));
                }
            }
            seg => out.push(seg),
        }
    }
    let joined = out.join("/");
    validate_rel(&joined)?;
    Ok(joined)
}

/// `path`, relative to the project folder, spelled by its names alone and `/`-separated: the
/// one spelling of a project path that Files lists and a map is keyed by. An empty or `.`
/// segment names no folder and is dropped, as the file system drops it, so
/// `./scenes/a.scene.json`, `scenes/./a.scene.json` and `scenes//a.scene.json` are all
/// `scenes/a.scene.json`. `None` for a path with a root, a drive or a `..` segment, a name that
/// is not UTF-8, or no name at all. Nothing is resolved: a link keeps its own name.
pub fn plain_rel(path: &Path) -> Option<String> {
    let mut names = Vec::new();
    for component in path.components() {
        match component {
            std::path::Component::Normal(name) => names.push(name.to_str()?),
            std::path::Component::CurDir => {}
            _ => return None,
        }
    }
    (!names.is_empty()).then(|| names.join("/"))
}

/// `root.join(rel)` once `rel` passes [`validate_rel`] and, where `root` exists on disk, once
/// the deepest existing folder on the way is still inside `root` after following symlinks, so
/// a link inside the project cannot lead a write outside it.
pub fn confined_join(root: &Path, rel: &str) -> Result<PathBuf, String> {
    validate_rel(rel)?;
    let full = root.join(rel);
    // Without a filesystem (the browser) there is nothing to follow.
    let Ok(real_root) = root.canonicalize() else {
        return Ok(full);
    };
    let mut probe = full.parent();
    while let Some(dir) = probe {
        if let Ok(real) = dir.canonicalize() {
            if !real.starts_with(&real_root) {
                return Err(format!("`{rel}` leads outside the project through a link"));
            }
            break;
        }
        probe = dir.parent();
    }
    // The file itself may be a link too.
    if let Ok(meta) = std::fs::symlink_metadata(&full)
        && meta.file_type().is_symlink()
        && !full
            .canonicalize()
            .is_ok_and(|real| real.starts_with(&real_root))
    {
        return Err(format!("`{rel}` is a link to a file outside the project"));
    }
    Ok(full)
}

/// Whether `path`, followed through every link, is inside `root`. A root the file system cannot
/// resolve has nothing to follow, as for [`confined_join`]: only the caller's lexical checks
/// apply then, and this is `true`. A path that cannot be resolved is not inside.
#[cfg(not(target_family = "wasm"))]
pub fn is_inside_project(root: &Path, path: &Path) -> bool {
    root.canonicalize().map_or(true, |real_root| {
        path.canonicalize()
            .is_ok_and(|real| real.starts_with(real_root))
    })
}

#[cfg(not(target_family = "wasm"))]
/// Resolves a project PNG asset (`"stone_house"`, `"player"`, or `"../assets/tiles/town_tiles.png"`),
/// preferring `1×` non-`/hd/` textures unless `wants_hd` is true. Only files inside `root` are
/// found: a path that leaves it (`..`, absolute, a drive) is looked up by its file name inside
/// the project, and no folder link is followed and no file link out of it is accepted.
pub fn find_project_png(root: &Path, stem_or_rel: &str, wants_hd: bool) -> Option<PathBuf> {
    let trimmed = stem_or_rel.trim();
    if trimmed.is_empty() {
        return None;
    }
    let rel_with_ext = if trimmed.to_ascii_lowercase().ends_with(".png") {
        trimmed.to_owned()
    } else {
        format!("{trimmed}.png")
    };

    let inside = |path: &Path| is_inside_project(root, path);
    let norm = rel_with_ext.replace('\\', "/");
    // `..` may move within the project (`a/../b.png`) but not out of it.
    if let Ok(rel) = resolve_rel("", &norm)
        && let Ok(direct) = confined_join(root, &rel)
        && direct.is_file()
        && inside(&direct)
    {
        return Some(direct);
    }

    let base = Path::new(&norm).file_name()?.to_str()?;
    let mut candidates = Vec::new();
    collect_files_by_name_recursive(root, base, 6, &mut candidates);
    candidates.retain(|c| inside(c));
    if candidates.is_empty() && !trimmed.contains('/') && !trimmed.contains('\\') {
        let alt = format!("npc_{base}");
        collect_files_by_name_recursive(root, &alt, 6, &mut candidates);
        candidates.retain(|c| inside(c));
    }
    if candidates.is_empty() {
        return None;
    }

    let norm_rel = rel_with_ext
        .replace('\\', "/")
        .trim_start_matches("../")
        .to_ascii_lowercase();
    candidates.sort_by_key(|cand| {
        let norm_c = cand
            .to_string_lossy()
            .replace('\\', "/")
            .to_ascii_lowercase();
        let is_hd = norm_c.contains("/hd/") || norm_c.contains("@2x");
        let is_raw_art_source = norm_c.contains("/art/")
            || norm_c.contains("/art-tests/")
            || norm_c.contains("/source/")
            || norm_c.contains("/mannequin/")
            || norm_c.contains("/masks/")
            || norm_c.contains("/candidates/")
            || norm_c.contains("/rejected/");
        let in_runtime_asset_dir = norm_c.contains("/sprites/")
            || norm_c.contains("/props/")
            || norm_c.contains("/tiles/");
        let hd_mismatch = usize::from(is_hd != wants_hd);
        let raw_art_penalty = usize::from(is_raw_art_source);
        let runtime_dir_penalty = usize::from(!in_runtime_asset_dir);
        let missing_sidecar_penalty = usize::from(
            !trimmed.contains('/')
                && !trimmed.contains('\\')
                && norm_c.contains("/sprites/")
                && !cand.with_extension("json").is_file(),
        );
        let suffix_mismatch = usize::from(!norm_c.ends_with(&norm_rel));
        let depth = cand.components().count();
        (
            hd_mismatch,
            raw_art_penalty,
            runtime_dir_penalty,
            missing_sidecar_penalty,
            suffix_mismatch,
            depth,
            norm_c,
        )
    });
    candidates.into_iter().next()
}

#[cfg(not(target_family = "wasm"))]
fn collect_files_by_name_recursive(
    dir: &Path,
    target_name: &str,
    max_depth: usize,
    out: &mut Vec<PathBuf>,
) {
    if max_depth == 0 {
        return;
    }
    let Ok(rd) = std::fs::read_dir(dir) else {
        return;
    };
    for entry in rd.flatten() {
        let p = entry.path();
        // A folder link is never followed: it can lead out of the project or loop.
        if entry.file_type().is_ok_and(|t| t.is_symlink()) && p.is_dir() {
            continue;
        }
        if p.is_file() {
            if p.file_name()
                .and_then(|n| n.to_str())
                .is_some_and(|n| n.eq_ignore_ascii_case(target_name))
            {
                out.push(p);
            }
        } else if p.is_dir()
            && p.file_name()
                .and_then(|n| n.to_str())
                .is_some_and(|n| !n.starts_with('.') && n != "target")
        {
            collect_files_by_name_recursive(&p, target_name, max_depth - 1, out);
        }
    }
}

/// Whether `path` is a project-relative asset path export reads (sprite sources, scripts):
/// `/`-separated, no empty, `.` or `..` segment, no `\`, `:`, NUL, `?`, `#`, `%` or control
/// character, and at most 1024 bytes. `sprite_source::relative` is this.
pub fn portable_asset_path(path: &str) -> bool {
    !path.contains(['\\', ':', '\0', '?', '#', '%'])
        && path.len() <= 1024
        && path
            .split('/')
            .all(|c| !matches!(c, "" | "." | "..") && !c.chars().any(char::is_control))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn plain_rel_drops_empty_and_dot_segments_only() {
        for (path, plain) in [
            ("scenes/a.scene.json", Some("scenes/a.scene.json")),
            ("./scenes/a.scene.json", Some("scenes/a.scene.json")),
            ("scenes/./a.scene.json", Some("scenes/a.scene.json")),
            ("scenes//a.scene.json", Some("scenes/a.scene.json")),
            (".//scenes/.//a.scene.json/", Some("scenes/a.scene.json")),
            ("a.scene.json", Some("a.scene.json")),
            ("scenes/../a.scene.json", None),
            ("../a.scene.json", None),
            ("./..", None),
            ("/scenes/a.scene.json", None),
            ("", None),
            (".", None),
            ("./", None),
        ] {
            assert_eq!(plain_rel(Path::new(path)).as_deref(), plain, "{path:?}");
        }
    }

    #[test]
    fn only_paths_inside_the_project_pass() {
        for ok in ["a.pscript", "behaviors/guide.pscript", "a/b/c d.png"] {
            assert_eq!(validate_rel(ok), Ok(()), "{ok}");
        }
        for bad in [
            "",
            "/etc/passwd",
            "../x.pscript",
            "behaviors/../../x",
            "./x",
            "a//b",
            "a/",
            "C:/x",
            "a\\b",
            "a\0b",
            "a\nb",
        ] {
            assert!(validate_rel(bad).is_err(), "{bad:?}");
        }
        assert!(validate_rel(&"a".repeat(MAX_PROJECT_PATH_BYTES)).is_ok());
        assert!(validate_rel(&"a".repeat(MAX_PROJECT_PATH_BYTES + 1)).is_err());
    }

    #[test]
    fn relative_references_resolve_without_leaving_the_project() {
        assert_eq!(
            resolve_rel("scenes", "../tiles/ground.png").unwrap(),
            "tiles/ground.png"
        );
        assert_eq!(resolve_rel("", "tiles/a.png").unwrap(), "tiles/a.png");
        assert_eq!(resolve_rel("a/b", "./../c.png").unwrap(), "a/c.png");
        for bad in [
            "../../outside.png",
            "../../../../tmp/x.png",
            "/abs.png",
            "..",
            "C:\\x",
        ] {
            assert!(resolve_rel("scenes", bad).is_err(), "{bad}");
        }
    }

    #[cfg(unix)]
    #[test]
    fn a_link_out_of_the_project_is_refused() {
        let outer = tempfile::tempdir().unwrap();
        let root = outer.path().join("proj");
        std::fs::create_dir_all(root.join("behaviors")).unwrap();
        std::fs::create_dir_all(outer.path().join("elsewhere")).unwrap();
        std::os::unix::fs::symlink(outer.path().join("elsewhere"), root.join("out")).unwrap();
        std::fs::write(outer.path().join("secret.txt"), "x").unwrap();
        std::os::unix::fs::symlink(outer.path().join("secret.txt"), root.join("s.txt")).unwrap();

        assert!(confined_join(&root, "behaviors/new.pscript").is_ok());
        assert!(confined_join(&root, "behaviors/deeper/new.pscript").is_ok());
        assert!(confined_join(&root, "out/new.pscript").is_err());
        assert!(confined_join(&root, "out/deeper/new.pscript").is_err());
        assert!(confined_join(&root, "s.txt").is_err());
        // A project that does not exist yet has nothing to follow.
        assert!(confined_join(&outer.path().join("none"), "a/b.png").is_ok());
    }

    /// A scene's tileset or sprite path is looked up inside the project only: a `..` or
    /// absolute path, or a folder link that leads out, never reaches a PNG outside it, while
    /// a path written from the scenes folder still finds the project's own file by name.
    #[cfg(not(target_family = "wasm"))]
    #[test]
    fn a_project_png_is_never_found_outside_the_project() {
        let outer = tempfile::tempdir().unwrap();
        let root = outer.path().join("proj");
        std::fs::create_dir_all(root.join("assets/tiles")).unwrap();
        std::fs::write(outer.path().join("outside.png"), b"png").unwrap();
        std::fs::write(root.join("assets/tiles/town.png"), b"png").unwrap();
        let outside = outer.path().join("outside.png");
        for path in ["../outside.png", "../outside", outside.to_str().unwrap()] {
            assert_eq!(find_project_png(&root, path, false), None, "{path}");
        }
        assert_eq!(
            find_project_png(&root, "../assets/tiles/town.png", false),
            Some(root.join("assets/tiles/town.png")),
            "a scene-relative path finds the project's file by name"
        );
        assert_eq!(
            find_project_png(&root, "assets/tiles/town", false),
            Some(root.join("assets/tiles/town.png"))
        );
        // A `..` that stays inside the project names its exact file, not another of that name.
        std::fs::create_dir_all(root.join("assets/props")).unwrap();
        std::fs::write(root.join("assets/props/town.png"), b"png").unwrap();
        assert_eq!(
            find_project_png(&root, "assets/props/../tiles/town.png", false),
            Some(root.join("assets/tiles/town.png"))
        );
        #[cfg(unix)]
        {
            let other = outer.path().join("other");
            std::fs::create_dir(&other).unwrap();
            std::fs::write(other.join("secret.png"), b"png").unwrap();
            std::os::unix::fs::symlink(&other, root.join("assets/linked")).unwrap();
            std::os::unix::fs::symlink(&outside, root.join("assets/leak.png")).unwrap();
            for path in [
                "secret",
                "assets/linked/secret.png",
                "leak",
                "assets/leak.png",
            ] {
                assert_eq!(find_project_png(&root, path, false), None, "{path}");
            }
            // A file link out does not hide the project's own `npc_` file of that name.
            std::fs::write(root.join("assets/npc_leak.png"), b"png").unwrap();
            assert_eq!(
                find_project_png(&root, "leak", false),
                Some(root.join("assets/npc_leak.png"))
            );
            // A link to a file inside the project is still the project's file.
            std::os::unix::fs::symlink(root.join("assets/tiles/town.png"), root.join("alias.png"))
                .unwrap();
            assert_eq!(
                find_project_png(&root, "alias", false),
                Some(root.join("alias.png"))
            );
        }
    }
}
