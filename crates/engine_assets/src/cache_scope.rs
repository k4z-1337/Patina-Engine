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
    #[must_use = "discard cached entries when the server changes"]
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
    /// Checks whether two handles share the same original binding. Ordinary
    /// handle equality compares local IDs, which can coincide across servers.
    /// Clones keep their binding after unload. Use [`AssetServer::owns_handle`]
    /// to check whether the storage entry still exists.
    pub fn same_binding(&self, other: &Self) -> bool {
        Arc::ptr_eq(&self.ref_guard, &other.ref_guard)
    }
}

impl AssetServer {
    /// Whether the live storage entry belongs to this handle or one of its
    /// clones. Check this before ID-based lookups when switching servers.
    /// Loading and failed entries still belong to the server. Check [`Self::state`]
    /// separately for readiness. Unloaded and GPU-only handles return false.
    pub fn owns_handle<T: Asset>(&self, handle: &Handle<T>) -> bool {
        self.storage::<T>()
            .and_then(|store| store.handles.get(&handle.id.raw))
            .is_some_and(|owned| owned.same_binding(handle))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{AssetEvent, AssetLoadState, ImageAsset};
    use engine_core::Resources;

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
        assert_eq!(a, b);
        assert!(!a.same_binding(&b));
        assert!(a.same_binding(&a.clone()));
        assert_eq!(first.revision(&a), Some(1));
        assert_eq!(first.revision(&a), second.revision(&b));
        assert!(first.owns_handle(&a));
        assert!(!first.owns_handle(&b));
        assert!(!second.owns_handle(&a));
        let copy = b.clone();
        let count = b.strong_count();
        assert!(second.owns_handle(&copy));
        assert_eq!(b.strong_count(), count);
        assert!(second.unload(b.id()));
        assert!(copy.same_binding(&b));
        assert!(!second.owns_handle(&copy));
        assert!(!first.owns_handle(&first.gpu_image_handle()));
    }

    #[test]
    fn membership_is_independent_of_load_state() {
        let mut server = AssetServer::default();
        let (handle, _) = server.reserve_path::<ImageAsset>("hero.png").unwrap();
        assert_eq!(server.state(&handle), AssetLoadState::Loading);
        assert!(server.owns_handle(&handle));
        server.finish_decoded(handle.id(), false, || Err("invalid image".into()));
        assert!(matches!(server.state(&handle), AssetLoadState::Failed(_)));
        assert!(server.owns_handle(&handle));
        assert!(server.get(&handle).is_none());

        server.retry_failed_on_next_load(&handle);
        let (retry, _) = server.reserve_path::<ImageAsset>("hero.png").unwrap();
        assert!(!retry.same_binding(&handle));
        assert!(server.owns_handle(&handle));
        assert!(server.owns_handle(&retry));
    }

    #[test]
    fn retirement_waits_for_the_last_consumer_and_then_the_modified_event() {
        type Event = AssetEvent<ImageAsset>;
        let mut server = AssetServer::default();
        let mut resources = Resources::new();
        let image = server.insert(ImageAsset::solid(1, 1, [0; 4]));
        let id = image.id();
        let binding = Arc::downgrade(&image.ref_guard);
        server.release_when_unused(&image);
        server.pump(&mut resources);

        // Age Loaded out of both buffers. Only storage and the game retain the image.
        resources.events_mut::<Event>().update_buffers();
        resources.events_mut::<Event>().update_buffers();
        server.pump(&mut resources);
        assert!(server.owns_handle(&image));
        assert_eq!(binding.strong_count(), 2);

        // The queued event takes over the game's last lease before the next pump.
        assert!(server.get_mut(&image).is_some());
        drop(image);
        server.pump(&mut resources);
        resources.events_mut::<Event>().update_buffers();
        server.pump(&mut resources);
        let events = resources.events::<Event>().unwrap();
        assert_eq!(events.len(), 1);
        assert!(matches!(
            events.iter_all_live().next(),
            Some(Event::Modified(h)) if h.id() == id && server.owns_handle(h)
        ));

        resources.events_mut::<Event>().update_buffers();
        assert_eq!(binding.strong_count(), 1);
        server.pump(&mut resources);
        assert_eq!(binding.strong_count(), 0);
        let events = resources.events::<Event>().unwrap();
        assert_eq!(events.len(), 1);
        assert!(matches!(events.iter_current().next(), Some(Event::Unloaded(i)) if *i == id));
    }
}
