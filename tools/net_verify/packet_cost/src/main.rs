//! Single-thread rustls QUIC AEAD comparison, excluding setup and header masking.
//! Both providers belong only in this standalone measurement tool.
#![forbid(unsafe_code)]

use rustls::crypto::{CryptoProvider, aws_lc_rs, ring};
use rustls::quic::{DirectionalKeys, Version};
use rustls::{CipherSuite, Side};
use std::hint::black_box;
use std::time::Instant;

const BATCH: u32 = 512;
const WARMUP_BLOCKS: u32 = 32;
const BLOCKS: u32 = 1_000;

struct Pair {
    tx: DirectionalKeys,
    rx: DirectionalKeys,
    next: u64,
}

impl Pair {
    fn new(provider: &CryptoProvider, cid: &[u8; 8]) -> Self {
        // Both native endpoints leave the provider's TLS 1.3 ordering intact.
        let preferred = provider.cipher_suites[0];
        assert_eq!(preferred.suite(), CipherSuite::TLS13_AES_256_GCM_SHA384);
        let suite = preferred.tls13().unwrap().quic_suite().unwrap();
        // Derive disposable matching keys with the public API before timing.
        // The packet shape and cipher are for application traffic.
        let tx = suite.keys(cid, Side::Client, Version::V1).local;
        let rx = suite.keys(cid, Side::Server, Version::V1).remote;
        assert_eq!(tx.packet.tag_len(), 16);
        Self { tx, rx, next: 1 }
    }

    fn sample(&mut self) -> f64 {
        // 10 associated bytes: short header, 8-byte CID and 1-byte PN.
        // 28 payload bytes: DATAGRAM type, length, lane and a 25-byte
        // movement frame placeholder. A 16-byte tag brings the total to 54.
        let mut header = [0x40, 1, 2, 3, 4, 5, 6, 7, 8, 0];
        let mut body = [0_u8; 44];
        body[..3].copy_from_slice(&[0x31, 26, 3]);
        let expected = body;
        let end = self.next.checked_add(u64::from(BATCH)).unwrap();
        let start = Instant::now();
        for pn in self.next..end {
            // Only the low byte travels in this short header. Both AEAD
            // operations receive the complete, strictly increasing number.
            header[9] = pn.to_le_bytes()[0];
            let (payload, tag) = body.split_at_mut(28);
            let mac = self
                .tx
                .packet
                .encrypt_in_place(pn, &header, payload)
                .unwrap();
            tag.copy_from_slice(mac.as_ref());
            let opened = self
                .rx
                .packet
                .decrypt_in_place(pn, &header, &mut body)
                .unwrap();
            black_box(opened);
        }
        let elapsed = start.elapsed();
        self.next = end;
        assert_eq!(body[..28], expected[..28]);
        elapsed.as_secs_f64() * 1e9 / f64::from(BATCH)
    }
}

fn main() {
    let mut a = Pair::new(&ring::default_provider(), b"ringtest");
    let mut b = Pair::new(&aws_lc_rs::default_provider(), b"awslctst");
    let mut rows = Vec::new();
    for block in 0..WARMUP_BLOCKS + BLOCKS {
        // Reverse the order in alternate blocks. Both providers appear twice
        // in every block and packet numbers advance across warmup.
        let (a1, b1, b2, a2) = if block % 2 == 0 {
            (a.sample(), b.sample(), b.sample(), a.sample())
        } else {
            let (b1, a1, a2, b2) = (b.sample(), a.sample(), a.sample(), b.sample());
            (a1, b1, b2, a2)
        };
        if block >= WARMUP_BLOCKS {
            rows.push((a1, b1));
            rows.push((a2, b2));
        }
    }
    println!("ring_ns,aws_lc_ns");
    for (a, b) in &rows {
        println!("{a:.4},{b:.4}");
    }
    for (name, mut times) in [
        ("Ring", rows.iter().map(|r| r.0).collect::<Vec<_>>()),
        ("AWS-LC", rows.iter().map(|r| r.1).collect::<Vec<_>>()),
    ] {
        times.sort_unstable_by(f64::total_cmp);
        let n = times.len();
        let median = (times[n / 2 - 1] + times[n / 2]) / 2.0;
        eprintln!(
            "{name} {n} batches of {BATCH} seal+open pairs, ns/pair median {median:.3} p95 {:.3} p99 {:.3}",
            times[n * 95 / 100 - 1],
            times[n * 99 / 100 - 1],
        );
    }
}
