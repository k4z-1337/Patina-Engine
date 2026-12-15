//! Cross-platform local key-value settings storage (JSON file on desktop, `localStorage` in the
//! browser). Game progress uses `engine_save` slots. This store holds client preferences (audio
//! volume, keybinds, reduced-motion, window/scaling mode).
//!
//! Other WebAssembly hosts (WASI, under Wasmtime) have no settings store: there, a store opened
//! with [`LocalStorage::new`] refuses to [`set`](LocalStorage::set) with [`StorageError::Io`]
//! rather than keep a value it cannot persist. [`LocalStorage::in_memory`] works on every target.

use std::collections::HashMap;
#[cfg(not(target_family = "wasm"))]
use std::path::PathBuf;

use serde::Serialize;
use serde::de::DeserializeOwned;
use thiserror::Error;

/// Errors raised during local settings persistence.
#[derive(Debug, Error)]
pub enum StorageError {
    /// Serialization or deserialization error.
    #[error("JSON serialization failed: {0}")]
    Json(#[from] serde_json::Error),
    /// Filesystem or browser `localStorage` failure, or no settings store on this host (WASI).
    #[error("Storage I/O error: {0}")]
    Io(String),
}

/// Key-value settings store namespaced by `app_namespace`.
#[derive(Debug)]
pub struct LocalStorage {
    namespace: String,
    cache: HashMap<String, String>,
    #[cfg(not(target_family = "wasm"))]
    file_path: Option<PathBuf>,
    /// Opened with [`Self::new`], so it persists (browser) or refuses (WASI); `false` for
    /// [`Self::in_memory`].
    #[cfg(target_family = "wasm")]
    persistent: bool,
}

impl LocalStorage {
    /// Opens or initializes local storage under `namespace` (e.g. `"engine_settings"`).
    pub fn new(namespace: impl Into<String>) -> Self {
        let namespace = namespace.into();
        #[cfg(not(target_family = "wasm"))]
        {
            let path = default_settings_path(&namespace);
            let cache = path
                .as_ref()
                .and_then(|p| std::fs::read_to_string(p).ok())
                .and_then(|s| serde_json::from_str::<HashMap<String, String>>(&s).ok())
                .unwrap_or_default();
            Self {
                namespace,
                cache,
                file_path: path,
            }
        }

        #[cfg(target_family = "wasm")]
        {
            Self {
                namespace,
                cache: HashMap::new(),
                persistent: true,
            }
        }
    }

    /// Creates an in-memory-only store for deterministic unit tests. It never reads or writes a
    /// file or the browser's `localStorage`, on any target.
    pub fn in_memory(namespace: impl Into<String>) -> Self {
        Self {
            namespace: namespace.into(),
            cache: HashMap::new(),
            #[cfg(not(target_family = "wasm"))]
            file_path: None,
            #[cfg(target_family = "wasm")]
            persistent: false,
        }
    }

    /// Reads and deserializes a typed setting under `key`.
    pub fn get<T: DeserializeOwned>(&self, key: &str) -> Result<Option<T>, StorageError> {
        #[cfg(all(target_family = "wasm", target_os = "unknown"))]
        if self.persistent
            && let Some(raw) = web_storage_get(&self.scoped_key(key))
        {
            return Ok(Some(serde_json::from_str(&raw)?));
        }

        match self.cache.get(key) {
            Some(raw) => Ok(Some(serde_json::from_str(raw)?)),
            None => Ok(None),
        }
    }

    /// Serializes and persists `value` under `key`.
    pub fn set<T: Serialize>(&mut self, key: &str, value: &T) -> Result<(), StorageError> {
        let raw = serde_json::to_string(value)?;
        #[cfg(all(target_family = "wasm", not(target_os = "unknown")))]
        if self.persistent {
            return Err(StorageError::Io(format!(
                "no settings store on this WebAssembly host to keep {key:?} in {:?}; \
                 LocalStorage persists on desktop and in the browser, and \
                 LocalStorage::in_memory works everywhere",
                self.namespace
            )));
        }
        self.cache.insert(key.to_owned(), raw.clone());

        #[cfg(all(target_family = "wasm", target_os = "unknown"))]
        if self.persistent {
            web_storage_set(&self.scoped_key(key), &raw)?;
        }

        #[cfg(not(target_family = "wasm"))]
        if let Some(path) = &self.file_path {
            if let Some(parent) = path.parent() {
                std::fs::create_dir_all(parent).map_err(|e| StorageError::Io(e.to_string()))?;
            }
            let all_json = serde_json::to_string_pretty(&self.cache)?;
            std::fs::write(path, all_json).map_err(|e| StorageError::Io(e.to_string()))?;
        }

        Ok(())
    }

    /// Removes `key` from storage.
    pub fn remove(&mut self, key: &str) -> Result<(), StorageError> {
        self.cache.remove(key);

        #[cfg(all(target_family = "wasm", target_os = "unknown"))]
        if self.persistent {
            web_storage_remove(&self.scoped_key(key))?;
        }

        #[cfg(not(target_family = "wasm"))]
        if let Some(path) = &self.file_path
            && path.exists()
        {
            let all_json = serde_json::to_string_pretty(&self.cache)?;
            std::fs::write(path, all_json).map_err(|e| StorageError::Io(e.to_string()))?;
        }
        Ok(())
    }

    /// Namespace string used by this store.
    pub fn namespace(&self) -> &str {
        &self.namespace
    }

    #[cfg(all(target_family = "wasm", target_os = "unknown"))]
    fn scoped_key(&self, key: &str) -> String {
        format!("{}:{}", self.namespace, key)
    }
}

#[cfg(not(target_family = "wasm"))]
fn default_settings_path(namespace: &str) -> Option<PathBuf> {
    let base = std::env::var_os("APPDATA")
        .or_else(|| std::env::var_os("XDG_CONFIG_HOME"))
        .map(PathBuf::from)
        .or_else(|| std::env::var_os("HOME").map(|h| PathBuf::from(h).join(".config")))?;
    let safe_ns: String = namespace
        .chars()
        .map(|c| {
            if c.is_ascii_alphanumeric() || c == '_' || c == '-' {
                c
            } else {
                '_'
            }
        })
        .collect();
    Some(base.join(&safe_ns).join("settings.json"))
}

#[cfg(all(target_family = "wasm", target_os = "unknown"))]
fn web_storage_get(scoped_key: &str) -> Option<String> {
    let window = web_sys::window()?;
    let storage = window.local_storage().ok().flatten()?;
    storage.get_item(scoped_key).ok().flatten()
}

#[cfg(all(target_family = "wasm", target_os = "unknown"))]
fn web_storage_set(scoped_key: &str, value: &str) -> Result<(), StorageError> {
    let window = web_sys::window().ok_or_else(|| StorageError::Io("no browser window".into()))?;
    let storage = window
        .local_storage()
        .map_err(|e| StorageError::Io(format!("{e:?}")))?
        .ok_or_else(|| StorageError::Io("localStorage unavailable".into()))?;
    storage
        .set_item(scoped_key, value)
        .map_err(|e| StorageError::Io(format!("{e:?}")))
}

#[cfg(all(target_family = "wasm", target_os = "unknown"))]
fn web_storage_remove(scoped_key: &str) -> Result<(), StorageError> {
    if let Some(window) = web_sys::window()
        && let Ok(Some(storage)) = window.local_storage()
    {
        let _ = storage.remove_item(scoped_key);
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn in_memory_storage_roundtrips_typed_values() {
        let mut store = LocalStorage::in_memory("test_ns");
        store.set("master_volume", &0.85_f32).unwrap();
        store.set("reduced_motion", &true).unwrap();

        assert_eq!(store.get::<f32>("master_volume").unwrap(), Some(0.85));
        assert_eq!(store.get::<bool>("reduced_motion").unwrap(), Some(true));
        store.remove("master_volume").unwrap();
        assert_eq!(store.get::<f32>("master_volume").unwrap(), None);
    }

    /// WASI has no settings store: a persistent store refuses plainly and keeps nothing, never
    /// calling the browser.
    #[cfg(all(target_family = "wasm", not(target_os = "unknown")))]
    #[test]
    fn a_settings_store_on_wasi_refuses_to_keep_values() {
        let mut store = LocalStorage::new("test_ns");
        let err = store.set("master_volume", &0.85_f32).unwrap_err();
        assert!(
            matches!(&err, StorageError::Io(why)
                if why.contains("\"master_volume\"") && why.contains("in_memory")),
            "{err}"
        );
        assert_eq!(store.get::<f32>("master_volume").unwrap(), None);
        store.remove("master_volume").unwrap();
    }
}
