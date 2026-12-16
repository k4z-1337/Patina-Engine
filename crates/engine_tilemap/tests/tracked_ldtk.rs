//! Every LDtk file in the repository loads under the loader's rules, so a stricter
//! loader cannot strand an example or fixture that only fails when it runs.
#![cfg(not(target_family = "wasm"))]
#![forbid(unsafe_code)]

use engine_tilemap::LdtkProject;
use std::collections::BTreeSet;
use std::path::{Path, PathBuf};

fn ldtk_files(dir: &Path, out: &mut Vec<PathBuf>) {
    for entry in std::fs::read_dir(dir).unwrap() {
        let path = entry.unwrap().path();
        let name = path.file_name().unwrap().to_string_lossy();
        if path.is_dir() {
            if !name.starts_with('.') && name != "target" && name != "node_modules" {
                ldtk_files(&path, out);
            }
        } else if name.ends_with(".ldtk") || name.ends_with(".ldtkl") {
            out.push(path);
        }
    }
}

#[test]
fn every_ldtk_file_in_the_repository_loads() {
    let root = Path::new(env!("CARGO_MANIFEST_DIR")).join("../..");
    let root = root.canonicalize().unwrap();
    let mut files = Vec::new();
    ldtk_files(&root, &mut files);
    files.sort();
    let rel = |p: &Path| {
        p.strip_prefix(&root)
            .unwrap()
            .to_string_lossy()
            .replace('\\', "/")
    };
    assert!(
        files
            .iter()
            .any(|p| rel(p) == "testdata/quarry/quarry.ldtk"),
        "the walk must reach testdata: {files:?}"
    );

    let mut failures = Vec::new();
    let mut attached = BTreeSet::new();
    for path in files
        .iter()
        .filter(|p| p.extension().is_some_and(|e| e == "ldtk"))
    {
        let json = std::fs::read_to_string(path).unwrap();
        let mut project = match LdtkProject::from_json(&json, "") {
            Ok(project) => project,
            Err(error) => {
                failures.push(format!("{}: {error}", rel(path)));
                continue;
            }
        };
        let dir = path.parent().unwrap();
        for level in project.worlds.iter_mut().flat_map(|w| w.levels.iter_mut()) {
            let Some(external) = level.external_rel_path.clone() else {
                continue;
            };
            let level_path = dir.join(&external);
            let loaded = std::fs::read_to_string(&level_path)
                .map_err(|e| e.to_string())
                .and_then(|json| level.load_external_layers(&json).map_err(|e| e.to_string()));
            match loaded {
                Ok(()) => {
                    attached.insert(level_path.canonicalize().unwrap());
                }
                Err(error) => failures.push(format!("{} ({external}): {error}", rel(path))),
            }
        }
    }
    // A separate level file is checked through the project that owns it.
    for path in files
        .iter()
        .filter(|p| p.extension().is_some_and(|e| e == "ldtkl"))
    {
        if !attached.contains(&path.canonicalize().unwrap()) {
            failures.push(format!("{}: no .ldtk project attaches it", rel(path)));
        }
    }
    assert!(
        failures.is_empty(),
        "LDtk files the loader refuses:\n{}",
        failures.join("\n")
    );
}
