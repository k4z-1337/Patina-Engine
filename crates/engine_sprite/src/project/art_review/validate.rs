//! Bound the request before copying declarations into a receipt.
use super::{
    MAX_COLORS, MAX_IMAGES, MAX_LICENSE, MAX_MANIFEST_BYTES, MAX_NAME, MAX_PROVENANCE,
    MAX_PROVIDER, MAX_STYLE, Manifest, Preview, issue, malformed,
};
use serde_json::{Value, json};
use std::collections::{BTreeMap, BTreeSet};

fn fields(input: &Value, path: &str, keys: &[&str]) -> Result<(), Value> {
    let Some(map) = input.as_object() else {
        return Err(malformed(path, "an object", json!("not an object")));
    };
    for key in keys {
        if !map.contains_key(*key) {
            return Err(malformed(
                &format!("{path}.{key}"),
                "a required field",
                json!("missing"),
            ));
        }
    }
    if let Some(extra) = map.keys().find(|k| !keys.contains(&k.as_str())) {
        return Err(malformed(
            path,
            "only documented fields",
            json!(extra.chars().take(64).collect::<String>()),
        ));
    }
    Ok(())
}

fn text<'a>(v: &'a Value, path: &str, max: u32) -> Result<&'a str, Value> {
    let valid = v.as_str().filter(|s| {
        u32::try_from(s.chars().count()).is_ok_and(|n| n <= max)
            && !s.chars().any(char::is_control)
            && !matches!(
                s.trim().to_ascii_lowercase().as_str(),
                "" | "?" | "-" | "none" | "n/a" | "unknown" | "tbd" | "noassertion"
            )
    });
    valid.ok_or_else(|| {
        malformed(
            path,
            &format!("a declaration of 1..{max} characters"),
            json!("blank, placeholder, wrong type or too long"),
        )
    })
}

fn list<'a>(v: &'a Value, path: &str, max: u32) -> Result<&'a [Value], Value> {
    v.as_array()
        .filter(|a| !a.is_empty() && u64::try_from(a.len()).is_ok_and(|n| n <= u64::from(max)))
        .map(Vec::as_slice)
        .ok_or_else(|| {
            malformed(
                path,
                &format!("an array with 1..{max} entries"),
                json!("missing or invalid list"),
            )
        })
}

fn pair(v: &Value, path: &str) -> Result<[u32; 2], Value> {
    <[u32; 2] as serde::Deserialize>::deserialize(v).map_err(|_| {
        malformed(
            path,
            "two unsigned pixel coordinates",
            json!("invalid pair"),
        )
    })
}

impl Manifest {
    /// Validate declarations before asking the importer to load media.
    pub fn parse(declared: Value) -> Result<Self, Value> {
        fields(
            &declared,
            "manifest",
            &["style", "images", "palette", "pivot"],
        )?;
        text(&declared["style"], "manifest.style", MAX_STYLE)?;
        let images = list(&declared["images"], "manifest.images", MAX_IMAGES)?;
        let mut names = BTreeSet::new();
        for (i, image) in (0u32..).zip(images) {
            let path = format!("manifest.images[{i}]");
            fields(
                image,
                &path,
                &[
                    "name",
                    "provider",
                    "provenance",
                    "license",
                    "sha256",
                    "size",
                ],
            )?;
            let name = text(&image["name"], &format!("{path}.name"), MAX_NAME)?;
            if name.contains(['/', '\\']) || !names.insert(name.to_ascii_lowercase()) {
                return Err(malformed(
                    &format!("{path}.name"),
                    "a unique file basename",
                    json!(name),
                ));
            }
            for (key, limit) in [
                ("provider", MAX_PROVIDER),
                ("provenance", MAX_PROVENANCE),
                ("license", MAX_LICENSE),
            ] {
                text(&image[key], &format!("{path}.{key}"), limit)?;
            }
            if !image["sha256"].as_str().is_some_and(|s| {
                s.len() == 64
                    && s.bytes()
                        .all(|b| b.is_ascii_hexdigit() && !b.is_ascii_uppercase())
            }) {
                return Err(malformed(
                    &format!("{path}.sha256"),
                    "64 lowercase hex digits",
                    json!("invalid SHA-256"),
                ));
            }
            let size = pair(&image["size"], &format!("{path}.size"))?;
            if size.contains(&0) {
                return Err(malformed(
                    &format!("{path}.size"),
                    "positive width and height",
                    json!(size),
                ));
            }
        }
        let pivot = pair(&declared["pivot"], "manifest.pivot")?;
        if pivot.iter().any(|&n| i32::try_from(n).is_err()) {
            return Err(malformed(
                "manifest.pivot",
                "coordinates within the sprite",
                json!(pivot),
            ));
        }
        let mut palette = BTreeSet::new();
        for (i, swatch) in (0u32..).zip(list(&declared["palette"], "manifest.palette", MAX_COLORS)?)
        {
            let rgb = swatch
                .as_str()
                .and_then(|s| s.strip_prefix('#'))
                .filter(|hex| hex.len() == 6 && hex.bytes().all(|b| b.is_ascii_hexdigit()))
                .and_then(|hex| u32::from_str_radix(hex, 16).ok());
            if !rgb.is_some_and(|rgb| palette.insert(rgb)) {
                return Err(malformed(
                    &format!("manifest.palette[{i}]"),
                    "a unique #RRGGBB color",
                    json!("invalid or duplicate"),
                ));
            }
        }
        let bytes = serde_json::to_vec(&declared)
            .ok()
            .and_then(|b| u64::try_from(b.len()).ok());
        if bytes.is_none_or(|n| n > MAX_MANIFEST_BYTES) {
            return Err(issue(
                "art_manifest_too_large",
                "manifest",
                json!(MAX_MANIFEST_BYTES.to_string()),
                json!(bytes.map(|n| n.to_string())),
                "Shorten the declarations or review fewer source images.",
            ));
        }
        Ok(Self {
            declared,
            palette,
            pivot,
        })
    }

    pub(super) fn check_sources(&self, preview: &Preview) -> Result<(), Value> {
        let mut by_name = BTreeMap::new();
        for (path, digest) in &preview.sources {
            let name = path.rsplit('/').next().unwrap_or_default();
            if by_name.insert(name, (path, digest)).is_some() {
                return Err(issue(
                    "art_name_conflict",
                    "manifest.images",
                    json!("distinct basenames"),
                    json!(name),
                    "Give each input a different basename before reviewing the sprite.",
                ));
            }
        }
        let inputs = list(&self.declared["images"], "manifest.images", MAX_IMAGES)?;
        for (i, image) in (0u32..).zip(inputs) {
            let path = format!("manifest.images[{i}]");
            let name = image["name"].as_str().unwrap_or_default();
            let Some((file, digest)) = by_name.remove(name) else {
                return Err(issue(
                    "art_source_mismatch",
                    &format!("{path}.name"),
                    json!(name),
                    json!(by_name.keys().take(16).collect::<Vec<_>>()),
                    "Match each declared basename to one input file, including case.",
                ));
            };
            if image["sha256"].as_str() != Some(digest.as_str()) {
                return Err(issue(
                    "art_identity_mismatch",
                    &format!("{path}.sha256"),
                    image["sha256"].clone(),
                    json!(digest),
                    "Restore the reviewed source file or obtain a new declaration for the replacement bytes.",
                ));
            }
            let size = if let Some(input) = preview.inputs.get(file) {
                json!([input.width, input.height])
            } else if let Some(native) = preview
                .native
                .as_ref()
                .filter(|_| preview.sources.len() == 1)
            {
                native["canvas"].clone()
            } else {
                return Err(issue(
                    "art_size_unavailable",
                    &format!("{path}.size"),
                    image["size"].clone(),
                    json!(file),
                    "Use a self-contained sprite. External Aseprite tileset dimensions cannot be verified.",
                ));
            };
            if image["size"] != size {
                return Err(issue(
                    "art_size_mismatch",
                    &format!("{path}.size"),
                    image["size"].clone(),
                    size,
                    "Compare the original file dimensions before cropping or packing and correct the declaration.",
                ));
            }
        }
        if let Some((name, _)) = by_name.first_key_value() {
            return Err(issue(
                "art_source_undeclared",
                "manifest.images",
                json!("a declaration for every input"),
                json!(name),
                "Add the missing source declaration or remove the undeclared input from the import.",
            ));
        }
        Ok(())
    }
}
