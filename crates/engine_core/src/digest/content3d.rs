//! The v1 player receipt covers the exact staged buffers. The play identity
//! includes the resolved scene and project sources. Generated art is checked
//! independently. This detects inconsistent files and makes no claim of authorship.

use super::{canonical_bytes, canonical_digest, sha256_hex};
use serde::de::{self, MapAccess, Visitor};
use serde::{Deserialize, Deserializer, Serialize};
use std::collections::BTreeMap;

pub const CONTENT_IDENTITY_PATH: &str = "content_identity.json";
pub const CONTENT_STARTER_ATLAS: &str = "patina/starter_atlas.png";
pub const MAX_CONTENT_PATH_BYTES: u64 = 1024;
pub const MAX_CONTENT_SOURCE_FILES: u64 = 4096;
pub const MAX_CONTENT_SCENE_BYTES: u64 = 8 << 20;
pub const MAX_CONTENT_FILE_BYTES: u64 = 64 << 20;
pub const MAX_CONTENT_GLB_BYTES: u64 = 160 << 20;
pub const MAX_CONTENT_IDENTITY_BYTES: u64 = 16 << 20;
pub const MAX_CONTENT_BYTES: u64 = 768 << 20;

const SCENE: &str = "scene.json";
const FILES: &str = "scene.json/manifest/files";
const INVALID: &str = "content_identity_invalid";
const VERSION: u64 = 1;
type Entries = BTreeMap<String, String>;
type Result<T> = std::result::Result<T, ContentIdentityError>;

#[derive(Debug, PartialEq, Eq, Serialize, thiserror::Error)]
#[error("{code} at {path}, expected {expected}, got {got}. {hint}")]
pub struct ContentIdentityError {
    pub code: &'static str,
    pub path: String,
    pub expected: String,
    pub got: String,
    pub hint: &'static str,
}

fn error(
    code: &'static str,
    path: &str,
    expected: impl ToString,
    got: impl ToString,
) -> ContentIdentityError {
    ContentIdentityError {
        code,
        path: path.chars().take(1100).collect(),
        expected: expected.to_string(),
        got: got.to_string().chars().take(1100).collect(),
        hint: match code {
            "content_identity_version" => "Use a player that supports this receipt version.",
            "content_identity_too_large" => "Use fewer or smaller files.",
            "export_reserved_path" => "Rename the project source and update its references.",
            "duplicate_asset_path" => "Rename one of the two files and update its references.",
            _ => "Export again and keep scene.json, the receipt and every listed file together.",
        },
    }
}

/// Upper bound to use before reading or fetching one source or generated file.
pub fn content_file_limit(path: &str) -> u64 {
    if path
        .rsplit_once('.')
        .is_some_and(|(_, ext)| ext.eq_ignore_ascii_case("glb"))
    {
        MAX_CONTENT_GLB_BYTES
    } else {
        MAX_CONTENT_FILE_BYTES
    }
}

fn limit(path: &str, size: usize, cap: u64) -> Result<u64> {
    let n = u64::try_from(size)
        .map_err(|_| error("content_identity_too_large", path, cap, "larger than u64"))?;
    if n > cap {
        return Err(error(
            "content_identity_too_large",
            path,
            format!("at most {cap}"),
            n,
        ));
    }
    Ok(n)
}

fn add_bytes(total: u64, bytes: u64) -> Result<u64> {
    total
        .checked_add(bytes)
        .filter(|&n| n <= MAX_CONTENT_BYTES)
        .ok_or_else(|| {
            error(
                "content_identity_too_large",
                "assets",
                format!("at most {MAX_CONTENT_BYTES} bytes"),
                format!("{total} + {bytes}"),
            )
        })
}

fn overlaps(a: &str, b: &str) -> bool {
    a == b || a.strip_prefix(b).is_some_and(|tail| tail.starts_with('/'))
}

// Compare simple case aliases for files and ancestors while retaining the original
// UTF-8 paths in the manifest and hashes. This does not model filesystem normalization.
fn collision_key(path: &str) -> String {
    if path.is_ascii() {
        return path.to_ascii_lowercase();
    }
    fn single(original: char, mut mapping: impl Iterator<Item = char>) -> char {
        match (mapping.next(), mapping.next()) {
            (Some(mapped), None) => mapped,
            _ => original,
        }
    }
    path.chars()
        .map(|c| {
            // Going through uppercase also unifies σ and ς. Ignore expansions like ß → SS.
            let upper = single(c, c.to_uppercase());
            single(upper, upper.to_lowercase())
        })
        .collect()
}

// Mirror project_path::validate_rel without a dependency from core on the scene SDK.
fn sources<'a>(paths: impl Iterator<Item = &'a String>) -> Result<()> {
    let mut names = BTreeMap::new();
    for path in paths {
        limit("source path", path.len(), MAX_CONTENT_PATH_BYTES)?;
        if path.split('/').any(|part| matches!(part, "" | "." | ".."))
            || path
                .chars()
                .any(|c| matches!(c, '\\' | ':') || c.is_control())
        {
            return Err(error(INVALID, FILES, "a project-relative file path", path));
        }
        let key = collision_key(path);
        for reserved in [SCENE, CONTENT_IDENTITY_PATH, CONTENT_STARTER_ATLAS] {
            if overlaps(&key, reserved) || overlaps(reserved, &key) {
                return Err(error(
                    "export_reserved_path",
                    path,
                    "a distinct project file",
                    reserved,
                ));
            }
        }
        if let Some(other) = names.insert(key, path) {
            return Err(error(
                "duplicate_asset_path",
                path,
                "file paths that differ by more than letter case",
                other,
            ));
        }
    }
    limit("sources", names.len(), MAX_CONTENT_SOURCE_FILES)?;
    for (name, path) in &names {
        if let Some((key, other)) = names.range(format!("{name}/")..).next()
            && overlaps(key, name)
        {
            return Err(error(
                "duplicate_asset_path",
                path,
                "a file, never also a folder",
                other,
            ));
        }
    }
    Ok(())
}

fn digest_bytes(path: &str, hex: &str) -> Result<[u8; 32]> {
    let digit = |b| match b {
        b'0'..=b'9' => Some(b - b'0'),
        b'a'..=b'f' => Some(b - b'a' + 10),
        _ => None,
    };
    let invalid = || error(INVALID, path, "64 lowercase hexadecimal digits", hex);
    if hex.len() != 64 {
        return Err(invalid());
    }
    let mut bytes = [0; 32];
    for (out, &[hi, lo]) in bytes.iter_mut().zip(hex.as_bytes().as_chunks::<2>().0) {
        *out = (digit(hi).ok_or_else(invalid)? << 4) | digit(lo).ok_or_else(invalid)?;
    }
    Ok(bytes)
}

/// Convert an identity to the 32-byte world-digest input on any host.
pub fn identity_bytes(content_sha256: &str) -> Result<[u8; 32]> {
    digest_bytes("content_sha256", content_sha256)
}

/// Hash already verified project sources using the same shape as play_content_digest.
pub fn play_identity(scene_sha256: &str, assets: &BTreeMap<String, String>) -> Result<String> {
    digest_bytes("scene_sha256", scene_sha256)?;
    limit("sources", assets.len(), MAX_CONTENT_SOURCE_FILES)?;
    sources(assets.keys())?;
    for (path, digest) in assets {
        digest_bytes(path, digest)?;
    }
    canonical_digest(serde_json::json!({"scene": scene_sha256, "assets": assets}))
        .map_err(|e| error(INVALID, "content_sha256", "canonical JSON", e))
}

// Decode the original JSON stream directly. Going through Value or an
// ordinary map first would silently keep the last duplicate key.
fn entries<'de, D: Deserializer<'de>>(de: D) -> std::result::Result<Entries, D::Error> {
    struct Unique;
    impl<'de> Visitor<'de> for Unique {
        type Value = Entries;
        fn expecting(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
            f.write_str("a bounded object of distinct paths")
        }
        fn visit_map<M: MapAccess<'de>>(
            self,
            mut map: M,
        ) -> std::result::Result<Entries, M::Error> {
            let mut entries = Entries::new();
            while let Some(key) = map.next_key::<String>()? {
                // Before insertion, allow room for one generated atlas in the manifest.
                limit("file count", entries.len(), MAX_CONTENT_SOURCE_FILES)
                    .map_err(de::Error::custom)?;
                limit("file path", key.len(), MAX_CONTENT_PATH_BYTES).map_err(de::Error::custom)?;
                if entries.contains_key(&key) {
                    return Err(de::Error::custom(format!("duplicate path {key:?}")));
                }
                entries.insert(key, map.next_value()?);
            }
            Ok(entries)
        }
    }
    de.deserialize_map(Unique)
}

#[derive(Deserialize)]
struct Payload {
    #[serde(deserialize_with = "manifest_object")]
    manifest: Manifest,
}

// Serde also accepts a sequence for a derived struct. A manifest on disk
// must be an object with named fields, just like its two path maps.
fn manifest_object<'de, D: Deserializer<'de>>(de: D) -> std::result::Result<Manifest, D::Error> {
    struct Object;
    impl<'de> Visitor<'de> for Object {
        type Value = Manifest;
        fn expecting(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
            f.write_str("an export manifest object")
        }
        fn visit_map<M: MapAccess<'de>>(self, map: M) -> std::result::Result<Manifest, M::Error> {
            Manifest::deserialize(de::value::MapAccessDeserializer::new(map))
        }
    }
    de.deserialize_map(Object)
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Manifest {
    #[serde(deserialize_with = "entries")]
    files: Entries,
    #[serde(deserialize_with = "entries")]
    bundles: Entries,
}

/// One-pass accumulator. Call each method with the same buffer being staged
/// or decoded. No retained copies of individual files and no filesystem reads.
#[derive(Debug)]
pub struct ContentBuilder3d {
    scene_sha256: String,
    remaining: Entries,
    sources: Entries,
    generated: Entries,
    total: u64,
}

impl ContentBuilder3d {
    pub fn new(scene: &[u8]) -> Result<Self> {
        let total = limit(SCENE, scene.len(), MAX_CONTENT_SCENE_BYTES)?;
        if !scene.trim_ascii_start().starts_with(b"{") {
            return Err(error(
                INVALID,
                SCENE,
                "an exported scene object",
                "no object",
            ));
        }
        let Payload { manifest } = serde_json::from_slice(scene)
            .map_err(|e| error(INVALID, "scene.json/manifest", "an export manifest", e))?;
        if !manifest.bundles.is_empty() {
            return Err(error(
                INVALID,
                "scene.json/manifest/bundles",
                "an empty object",
                "a bundle",
            ));
        }
        for (path, physical) in &manifest.files {
            if path != physical {
                return Err(error(INVALID, &format!("{FILES}/{path}"), path, physical));
            }
        }
        sources(
            manifest
                .files
                .keys()
                .filter(|p| p.as_str() != CONTENT_STARTER_ATLAS),
        )?;
        Ok(Self {
            scene_sha256: sha256_hex(scene),
            remaining: manifest.files,
            sources: Entries::new(),
            generated: Entries::new(),
            total,
        })
    }

    pub fn source(&mut self, path: &str, bytes: &[u8]) -> Result<()> {
        if path == CONTENT_STARTER_ATLAS {
            return Err(error(
                "export_reserved_path",
                path,
                "a generated file",
                "project source",
            ));
        }
        self.add(path, bytes, false)
    }

    pub fn starter_atlas(&mut self, bytes: &[u8]) -> Result<()> {
        self.add(CONTENT_STARTER_ATLAS, bytes, true)
    }

    fn add(&mut self, path: &str, bytes: &[u8], generated: bool) -> Result<()> {
        if !self.remaining.contains_key(path) {
            return Err(error(
                INVALID,
                path,
                "an outstanding manifest entry",
                "extra or duplicate",
            ));
        }
        let length = limit(path, bytes.len(), content_file_limit(path))?;
        self.total = add_bytes(self.total, length)?;
        self.remaining.remove(path);
        let target = if generated {
            &mut self.generated
        } else {
            &mut self.sources
        };
        target.insert(path.to_owned(), sha256_hex(bytes));
        Ok(())
    }

    pub fn finish(self) -> Result<ContentIdentity3d> {
        if let Some(path) = self.remaining.keys().next() {
            return Err(error(INVALID, path, "manifest file bytes", "missing"));
        }
        let content_sha256 = play_identity(&self.scene_sha256, &self.sources)?;
        ContentIdentity3d::from_fields(
            Receipt {
                version: VERSION,
                scene_sha256: self.scene_sha256,
                sources: self.sources,
                generated: self.generated,
                content_sha256,
            },
            self.total,
        )
    }
}

#[derive(Debug, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct Receipt {
    version: u64,
    scene_sha256: String,
    #[serde(deserialize_with = "entries")]
    sources: Entries,
    #[serde(deserialize_with = "entries")]
    generated: Entries,
    content_sha256: String,
}

// On a parse error distinguish a future schema, even if its fields have
// changed. Keep the offending top-level key for a v1 repair diagnostic.
fn malformed(raw: &[u8], reason: serde_json::Error) -> ContentIdentityError {
    struct Header;
    impl<'de> Visitor<'de> for Header {
        type Value = (Option<u64>, Option<String>);
        fn expecting(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
            f.write_str("a versioned receipt")
        }
        fn visit_map<M: MapAccess<'de>>(
            self,
            mut map: M,
        ) -> std::result::Result<Self::Value, M::Error> {
            let mut version = None;
            let mut unknown = None;
            while let Some(key) = map.next_key::<String>()? {
                match key.as_str() {
                    "version" if version.is_some() => {
                        return Err(de::Error::duplicate_field("version"));
                    }
                    "version" => version = Some(map.next_value()?),
                    other => {
                        map.next_value::<de::IgnoredAny>()?;
                        if !matches!(
                            other,
                            "scene_sha256" | "sources" | "generated" | "content_sha256"
                        ) && unknown.is_none()
                        {
                            unknown = Some(key);
                        }
                    }
                }
            }
            Ok((version, unknown))
        }
    }
    let mut header = serde_json::Deserializer::from_slice(raw);
    if let Ok((Some(version), key)) = header.deserialize_map(Header)
        && header.end().is_ok()
    {
        if version != VERSION {
            return error("content_identity_version", "version", VERSION, version);
        }
        if let Some(key) = key {
            return error(INVALID, &key, "a v1 receipt field", "unknown key");
        }
    }
    error(INVALID, CONTENT_IDENTITY_PATH, "a v1 receipt", reason)
}

/// A checked, canonical sidecar. Rebuild from the actual files before trusting
/// its hashes. The player must compare the two receipts before instantiation.
#[derive(Debug)]
pub struct ContentIdentity3d {
    fields: Receipt,
    encoded: Vec<u8>,
}

impl ContentIdentity3d {
    fn from_fields(fields: Receipt, total: u64) -> Result<Self> {
        let encoded = serde_json::to_value(&fields)
            .and_then(canonical_bytes)
            .map_err(|e| error(INVALID, CONTENT_IDENTITY_PATH, "canonical JSON", e))?;
        let length = limit(
            CONTENT_IDENTITY_PATH,
            encoded.len(),
            MAX_CONTENT_IDENTITY_BYTES,
        )?;
        add_bytes(total, length)?;
        Ok(Self { fields, encoded })
    }

    pub fn decode(sidecar: Option<&[u8]>) -> Result<Self> {
        let raw = sidecar.ok_or_else(|| {
            error(
                "content_identity_missing",
                CONTENT_IDENTITY_PATH,
                "a v1 receipt",
                "missing",
            )
        })?;
        limit(CONTENT_IDENTITY_PATH, raw.len(), MAX_CONTENT_IDENTITY_BYTES)?;
        let fields: Receipt = serde_json::from_slice(raw).map_err(|e| malformed(raw, e))?;
        if fields.version != VERSION {
            return Err(error(
                "content_identity_version",
                "version",
                VERSION,
                fields.version,
            ));
        }
        for (path, digest) in &fields.generated {
            if path != CONTENT_STARTER_ATLAS {
                return Err(error(INVALID, "generated", CONTENT_STARTER_ATLAS, path));
            }
            digest_bytes(path, digest)?;
        }
        let expected = play_identity(&fields.scene_sha256, &fields.sources)?;
        identity_bytes(&fields.content_sha256)?;
        check_hash("content_sha256", &expected, &fields.content_sha256)?;
        let receipt = Self::from_fields(fields, 0)?;
        if receipt.encode() != raw {
            return Err(error(
                INVALID,
                CONTENT_IDENTITY_PATH,
                "canonical JSON",
                "different encoding",
            ));
        }
        Ok(receipt)
    }

    pub fn encode(&self) -> &[u8] {
        &self.encoded
    }

    pub fn scene_sha256(&self) -> &str {
        &self.fields.scene_sha256
    }

    pub fn sources(&self) -> &BTreeMap<String, String> {
        &self.fields.sources
    }

    pub fn generated(&self) -> &BTreeMap<String, String> {
        &self.fields.generated
    }

    pub fn content_sha256(&self) -> &str {
        &self.fields.content_sha256
    }

    /// Check the scene and complete manifest before fetching any auxiliary files.
    /// Feed the returned builder the buffers that will be decoded, then call
    /// [Self::verify] on its finished receipt before publishing any assets.
    pub fn begin_verification(&self, scene: &[u8]) -> Result<ContentBuilder3d> {
        let builder = ContentBuilder3d::new(scene)?;
        check_hash(SCENE, self.scene_sha256(), &builder.scene_sha256)?;
        for path in self.sources().keys().chain(self.generated().keys()) {
            if !builder.remaining.contains_key(path) {
                return Err(error(
                    "content_identity_mismatch",
                    path,
                    "manifest entry",
                    "missing",
                ));
            }
        }
        for path in builder.remaining.keys() {
            if !self.sources().contains_key(path) && !self.generated().contains_key(path) {
                return Err(error(
                    "content_identity_mismatch",
                    path,
                    "receipt entry",
                    "missing",
                ));
            }
        }
        Ok(builder)
    }

    /// Compare this sidecar with a builder result from the shipped buffers.
    pub fn verify(&self, actual: &Self) -> Result<[u8; 32]> {
        check_hash(SCENE, self.scene_sha256(), actual.scene_sha256())?;
        for (expected, found) in [
            (self.sources(), actual.sources()),
            (self.generated(), actual.generated()),
        ] {
            for (path, hash) in expected {
                check_hash(
                    path,
                    hash,
                    found.get(path).map_or("missing", String::as_str),
                )?;
            }
            if let Some((path, hash)) = found.iter().find(|(path, _)| !expected.contains_key(*path))
            {
                return Err(error("content_identity_mismatch", path, "unlisted", hash));
            }
        }
        check_hash(
            "content_sha256",
            self.content_sha256(),
            actual.content_sha256(),
        )?;
        identity_bytes(self.content_sha256())
    }
}

fn check_hash(path: &str, expected: &str, got: &str) -> Result<()> {
    if expected == got {
        Ok(())
    } else {
        Err(error("content_identity_mismatch", path, expected, got))
    }
}

#[cfg(test)]
mod tests;
