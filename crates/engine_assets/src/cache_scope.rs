//! Runtime membership checks for caches that borrow assets across frames.

use std::sync::{Arc, Mutex, Weak};

use crate::{Asset, AssetServer, CompletedFetch, Handle};

/// Remembers which server owns a cache's current uploads. Raw asset IDs and
/// revisions can coincide across servers. This marker stays local to the cache
/// and has no effect on asset identities, ordering, or serialization.
#[derive(Debug, Default)]
pub struct AssetCacheScope {
    queue: Weak<Mutex<Vec<CompletedFetch>>>,
}

impl AssetCacheScope {
    /// Returns true on the first bind and whenever the server changes. Discard
    /// server-specific entries before any lookups in that case.
    pub fn bind(&mut self, assets: &AssetServer) -> bool {
        // Each server already owns a distinct queue for its full lifetime.
        // A weak reference needs no allocation or lock and survives server moves.
        let queue = Arc::downgrade(&assets.completed_queue);
        if self.queue.ptr_eq(&queue) {
            return false;
        }
        self.queue = queue;
        true
    }
}

impl<T: Asset> Handle<T> {
    /// Runtime ownership only. Two different servers can issue equal local IDs.
    /// The entry lives as long as its original handle guard, even after an unload.
    pub fn same_binding(&self, other: &Self) -> bool {
        Arc::ptr_eq(&self.ref_guard, &other.ref_guard)
    }
}

impl AssetServer {
    /// Whether the live storage entry belongs to this handle or one of its
    /// clones. Check load state separately. Unloaded and GPU-only handles have
    /// no storage entry and return false.
    pub fn owns_handle<T: Asset>(&self, handle: &Handle<T>) -> bool {
        self.storage::<T>()
            .and_then(|store| store.handles.get(&handle.id.raw))
            .is_some_and(|owned| owned.same_binding(handle))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ImageAsset;

    #[test]
    fn scope_follows_server_moves_without_keeping_the_queue_alive() {
        let mut scope = AssetCacheScope::default();
        let mut first = AssetServer::default();
        let mut second = AssetServer::default();
        assert!(scope.bind(&first));
        assert!(!scope.bind(&first));
        std::mem::swap(&mut first, &mut second);
        assert!(!scope.bind(&second));
        assert!(scope.bind(&first));
        assert!(scope.bind(&second));
        drop(second);
        assert!(scope.queue.upgrade().is_none());
        assert!(scope.bind(&AssetServer::default()));
    }

    #[test]
    fn storage_membership_distinguishes_equal_ids_and_revisions() {
        let mut first = AssetServer::default();
        let mut second = AssetServer::default();
        let a = first.insert(ImageAsset::solid(1, 1, [0; 4]));
        let b = second.insert(ImageAsset::solid(1, 1, [255; 4]));
        assert_eq!(a.id(), b.id());
        assert!(!a.same_binding(&b));
        assert!(a.same_binding(&a.clone()));
        assert_eq!(first.revision(&a), second.revision(&b));
        assert!(first.owns_handle(&a));
        assert!(!first.owns_handle(&b));
        assert!(!second.owns_handle(&a));
        let copy = b.clone();
        let count = b.strong_count();
        assert!(second.owns_handle(&copy));
        assert_eq!(b.strong_count(), count);
        assert!(second.unload(b.id()));
        assert!(!second.owns_handle(&copy));
        assert!(!first.owns_handle(&first.gpu_image_handle()));
    }
}
