//! Per-encode resource copies for passes that queue-write into resources they keep.
//!
//! A queue write (`GpuDevice::write_buffer`) lands before the next submit, ahead of every command
//! buffer in it. A pass that writes its uniforms or vertices into one kept buffer and records a draw
//! reading it into a caller's [`FrameEncoder`] would therefore make an earlier, still-open recording
//! read a later encode's data. Replacing a kept buffer or texture (growth, resize) would likewise
//! destroy what that recording uses, and its submit would fail.
//!
//! [`EncodeCopies`] gives such an encode a set of its own when an open encoder already recorded with
//! the current one. The superseded set stays alive until every encoder that used it has been
//! submitted or dropped, and is then kept as a spare for the next overlapping encode, so a steady
//! pattern of several encodes per submit allocates nothing after its first round. One encode per
//! submitted encoder, the normal case, never copies. Once an encode has claimed its set, no open
//! encoder has recorded with that set, so it may grow or replace that set's resources at once.
use engine_gpu::{EncoderLifecycleToken, FrameEncoder, GpuDevice, GpuError};

/// The resources one encode writes and records with.
pub(crate) trait EncodeSet: Sized {
    /// Frees every resource in the set.
    fn destroy(self, gpu: &mut GpuDevice);
}

/// Tracks which open encoders recorded with a pass's current [`EncodeSet`], and the sets they
/// superseded. See the [module docs](self).
#[derive(Debug)]
pub(crate) struct EncodeCopies<S> {
    /// Open encoders that recorded with the current set.
    users: Vec<EncoderLifecycleToken>,
    /// Superseded sets, each with the encoders that recorded with it.
    in_flight: Vec<(Vec<EncoderLifecycleToken>, S)>,
    /// Superseded sets whose encoders have all finished, ready for reuse.
    spare: Vec<S>,
}

impl<S> Default for EncodeCopies<S> {
    fn default() -> Self {
        Self {
            users: Vec::new(),
            in_flight: Vec::new(),
            spare: Vec::new(),
        }
    }
}

impl<S: EncodeSet> EncodeCopies<S> {
    /// Call at the start of an encode into `encoder`, before it writes `current`. When an open
    /// encoder already recorded with `current`, swaps in a spare set (or one from `make`) and keeps
    /// the old one alive for those encoders. On an error `current` is left as it was.
    pub(crate) fn claim(
        &mut self,
        gpu: &mut GpuDevice,
        encoder: &FrameEncoder,
        current: &mut S,
        make: impl FnOnce(&mut GpuDevice) -> Result<S, GpuError>,
    ) -> Result<(), GpuError> {
        let mut still_open = Vec::with_capacity(self.in_flight.len());
        for (mut users, set) in self.in_flight.drain(..) {
            users.retain(|t| !t.is_finished());
            if users.is_empty() {
                self.spare.push(set);
            } else {
                still_open.push((users, set));
            }
        }
        self.in_flight = still_open;
        self.users.retain(|t| !t.is_finished());
        if !self.users.is_empty() {
            let fresh = match self.spare.pop() {
                Some(set) => set,
                None => gpu.run_transactional(make)?,
            };
            let old = std::mem::replace(current, fresh);
            self.in_flight.push((std::mem::take(&mut self.users), old));
        }
        self.users.push(encoder.lifecycle_token());
        Ok(())
    }

    /// Every superseded and spare set (not the pass's current one), for memory accounting.
    pub(crate) fn sets(&self) -> impl Iterator<Item = &S> {
        self.in_flight.iter().map(|(_, set)| set).chain(&self.spare)
    }

    /// Frees every superseded and spare set (not the pass's current one).
    pub(crate) fn destroy(&mut self, gpu: &mut GpuDevice) {
        self.users.clear();
        for (_, set) in self.in_flight.drain(..) {
            set.destroy(gpu);
        }
        for set in self.spare.drain(..) {
            set.destroy(gpu);
        }
    }
}

/// Hands each retired item whose encoders have all finished to `free`, and keeps the rest with the
/// encoders still open.
pub(crate) fn free_finished<T>(
    items: &mut Vec<(Vec<EncoderLifecycleToken>, T)>,
    mut free: impl FnMut(T),
) {
    let mut kept = Vec::with_capacity(items.len());
    for (mut users, item) in items.drain(..) {
        users.retain(|t| !t.is_finished());
        if users.is_empty() {
            free(item);
        } else {
            kept.push((users, item));
        }
    }
    *items = kept;
}
