//! The bundled example projects a person or an agent copies into a folder of their own, so the
//! copy is theirs to edit and the bundled template is never opened or written.
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};

/// A bundled example project. Its files are the distribution's `templates/<folder>` files,
/// built in byte for byte, so a copy never depends on finding the install folder.
#[derive(Clone, Copy, Debug, Deserialize, Serialize, PartialEq, Eq)]
#[serde(rename_all = "snake_case")]
pub enum Template {
    /// A village with Rowan, who talks to the player.
    Meadowbrook,
    /// An isometric creek crossing.
    FireflyCrossing,
}

/// One file of a template: its path inside the project, `/`-separated, and its bytes.
pub type TemplateFile = (&'static str, &'static [u8]);

macro_rules! bundled {
    ($folder:literal, $($path:literal),+ $(,)?) => {
        &[$(($path, include_bytes!(concat!(
            "../../../../tools/distribution/templates/", $folder, "/", $path
        )))),+]
    };
}

const MEADOWBROOK: &[TemplateFile] = bundled!(
    "Meadowbrook",
    "behaviors/guide.pscript",
    "scenes/meadowbrook.scene.json",
);
const FIREFLY_CROSSING: &[TemplateFile] = bundled!("FireflyCrossing", "scenes/main.scene.json");

impl Template {
    pub const ALL: [Self; 2] = [Self::Meadowbrook, Self::FireflyCrossing];

    /// The wire name, as `project_create`'s `template` takes it.
    pub fn id(self) -> &'static str {
        match self {
            Self::Meadowbrook => "meadowbrook",
            Self::FireflyCrossing => "firefly_crossing",
        }
    }

    /// The name a person reads on Welcome and in New project.
    pub fn title(self) -> &'static str {
        match self {
            Self::Meadowbrook => "Meadowbrook",
            Self::FireflyCrossing => "Firefly Crossing",
        }
    }

    /// The bundled folder under the distribution's `templates/`.
    pub fn folder(self) -> &'static str {
        match self {
            Self::Meadowbrook => "Meadowbrook",
            Self::FireflyCrossing => "FireflyCrossing",
        }
    }

    /// The template's files other than its manifest, written before the manifest.
    pub fn files(self) -> &'static [TemplateFile] {
        match self {
            Self::Meadowbrook => MEADOWBROOK,
            Self::FireflyCrossing => FIREFLY_CROSSING,
        }
    }

    /// The template's own manifest, written last and unchanged.
    pub fn manifest(self) -> &'static [u8] {
        match self {
            Self::Meadowbrook => include_bytes!(
                "../../../../tools/distribution/templates/Meadowbrook/patina.project.json"
            ),
            Self::FireflyCrossing => include_bytes!(
                "../../../../tools/distribution/templates/FireflyCrossing/patina.project.json"
            ),
        }
    }

    /// The tile size of the template's map, in pixels, as its scene file records it.
    pub fn tile_size(self) -> u32 {
        32
    }

    /// The map the copy opens: its manifest's `default_scene`.
    pub fn scene(self) -> &'static str {
        match self {
            Self::Meadowbrook => "scenes/meadowbrook.scene.json",
            Self::FireflyCrossing => super::FIRST_SCENE,
        }
    }

    pub fn schema() -> Value {
        json!({"enum": Self::ALL.map(Self::id)})
    }

    /// Every file a copy writes in publication order, [`super::MANIFEST`] last.
    pub(super) fn published_files(self) -> Vec<&'static str> {
        super::manifest_last_files(self.files().iter().map(|(path, _)| *path))
    }

    /// What a preview reports: the files the copy writes, manifest last.
    pub(super) fn describe(self) -> Value {
        json!({
            "template": self,
            "title": self.title(),
            "scene": self.scene(),
            "tile_size": self.tile_size(),
            "files": self.published_files(),
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::path::Path;

    fn bundled_folder(template: Template) -> std::path::PathBuf {
        Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("../../tools/distribution/templates")
            .join(template.folder())
    }

    /// Every file the distribution ships in a template is built in, byte for byte, and the
    /// manifest names the map the copy opens: a file added to a template folder fails here
    /// until it is listed.
    #[test]
    fn each_template_builds_in_exactly_the_bundled_folders_files() {
        for template in Template::ALL {
            let root = bundled_folder(template);
            let mut on_disk = Vec::new();
            let mut stack = vec![root.clone()];
            while let Some(dir) = stack.pop() {
                for entry in std::fs::read_dir(dir).unwrap() {
                    let path = entry.unwrap().path();
                    if path.is_dir() {
                        stack.push(path);
                    } else {
                        let rel = path.strip_prefix(&root).unwrap();
                        let rel = rel.to_str().unwrap().replace('\\', "/");
                        on_disk.push((rel, std::fs::read(&path).unwrap()));
                    }
                }
            }
            on_disk.sort();
            let mut built: Vec<_> = template
                .files()
                .iter()
                .map(|(p, b)| ((*p).to_owned(), b.to_vec()))
                .collect();
            built.push((
                super::super::MANIFEST.to_owned(),
                template.manifest().to_vec(),
            ));
            built.sort();
            assert_eq!(on_disk, built, "{template:?}");
            let manifest: Value = serde_json::from_slice(template.manifest()).unwrap();
            assert_eq!(manifest["default_scene"], template.scene());
            let (_, scene) = template
                .files()
                .iter()
                .find(|(p, _)| *p == template.scene())
                .unwrap();
            let scene: Value = serde_json::from_slice(scene).unwrap();
            assert_eq!(scene["tile_size"], template.tile_size());
            assert_eq!(
                manifest["format_version"],
                crate::upgrade::MANIFEST_FORMAT_VERSION,
                "a copy is a current project, never one offered an upgrade"
            );
        }
    }
}
