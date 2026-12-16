#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn lease_expires_at_deadline_and_stale_heartbeats_cannot_revive_it() {
        let start = Instant::now();
        let mut state = LeaseState::default();
        let a = Some(42);
        let b = Some(43);
        state.acquire(a, "stdio:reused", start).unwrap();
        let tick = start + Duration::from_secs(10);
        state.renew(b, tick, tick);
        assert_eq!(state.held.as_ref().unwrap().until, start + TTL);
        state.renew(a, tick, tick);
        let expiry = tick + TTL;
        assert!(state.expire(expiry - Duration::from_nanos(1)).is_none());
        state.renew(a, expiry, expiry);
        assert_eq!(state.expire(expiry).unwrap().generation, 1);
        state.renew(a, expiry, expiry);
        assert!(state.held.is_none());
        state.acquire(b, "stdio:reused", expiry).unwrap();
        state.renew(a, expiry + TTL / 2, expiry + TTL / 2);
        state.renew(b, tick, expiry);
        assert_eq!(state.expire(expiry + TTL).unwrap().generation, 2);
        state.generation = u64::MAX;
        assert!(state.acquire(a, "studio", expiry + TTL).is_err());
        assert!(state.held.is_none());
    }
}
