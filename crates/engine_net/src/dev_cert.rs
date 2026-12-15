//! Short-lived self-signed certificates that browsers accept through WebTransport
//! `serverCertificateHashes` pinning: X.509 v3, ECDSA P-256 with SHA-256, valid for at most 14
//! days, SAN `DNS:localhost`, `IP:127.0.0.1` and `IP:::1`. Built with `ring` only.
//!
//! For local development and tests. A public server uses a certificate from a real CA.
#![forbid(unsafe_code)]

use crate::traits::NetError;
use crate::webtransport_adapter::CertSha256Pin;
use ring::rand::{SecureRandom, SystemRandom};
use ring::signature::{ECDSA_P256_SHA256_ASN1_SIGNING, EcdsaKeyPair, KeyPair};

/// Browsers reject a pinned certificate whose validity period exceeds 14 days.
pub const MAX_BROWSER_PIN_VALIDITY_SECS: u64 = 14 * 24 * 60 * 60;

/// The certificate starts this long before now, for clock skew.
const BACKDATE_SECS: u64 = 60;

/// The shortest validity accepted: the certificate is then still valid for a minute after it
/// is made, past the backdate.
pub const MIN_DEV_CERT_VALIDITY_SECS: u64 = 2 * BACKDATE_SECS;

/// A generated certificate, its PKCS#8 key and the SHA-256 pin a browser passes.
#[derive(Clone, Debug)]
pub struct DevCertificate {
    pub cert_der: Vec<u8>,
    pub key_pkcs8_der: Vec<u8>,
    pub pin: CertSha256Pin,
    pub not_before_unix: u64,
    pub not_after_unix: u64,
}

fn cert_error(detail: &'static str) -> NetError {
    NetError::Rejected {
        code: "dev_cert_failed",
        detail: detail.into(),
    }
}

/// Generate a browser-pinnable certificate valid for `validity_secs` from one minute before now.
pub fn generate_browser_dev_certificate(validity_secs: u64) -> Result<DevCertificate, NetError> {
    let now = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map_err(|_| cert_error("system clock is before 1970"))?;
    generate_dev_certificate(now.as_secs(), validity_secs)
}

fn der_len(len: usize, out: &mut Vec<u8>) -> Result<(), NetError> {
    if len < 0x80 {
        out.push(u8::try_from(len).map_err(|_| cert_error("len"))?);
    } else if len <= 0xFF {
        out.push(0x81);
        out.push(u8::try_from(len).map_err(|_| cert_error("len"))?);
    } else if len <= 0xFFFF {
        let l = u16::try_from(len).map_err(|_| cert_error("len"))?;
        out.push(0x82);
        out.extend_from_slice(&l.to_be_bytes());
    } else {
        return Err(cert_error("DER element too large"));
    }
    Ok(())
}

fn tlv(tag: u8, content: &[u8]) -> Result<Vec<u8>, NetError> {
    let mut out = Vec::with_capacity(content.len() + 4);
    out.push(tag);
    der_len(content.len(), &mut out)?;
    out.extend_from_slice(content);
    Ok(out)
}

fn seq(parts: &[&[u8]]) -> Result<Vec<u8>, NetError> {
    tlv(0x30, &parts.concat())
}

// OIDs (pre-encoded, tag included).
const OID_ECDSA_WITH_SHA256: &[u8] = &[0x06, 0x08, 0x2A, 0x86, 0x48, 0xCE, 0x3D, 0x04, 0x03, 0x02];
const OID_EC_PUBLIC_KEY: &[u8] = &[0x06, 0x07, 0x2A, 0x86, 0x48, 0xCE, 0x3D, 0x02, 0x01];
const OID_PRIME256V1: &[u8] = &[0x06, 0x08, 0x2A, 0x86, 0x48, 0xCE, 0x3D, 0x03, 0x01, 0x07];
const OID_COMMON_NAME: &[u8] = &[0x06, 0x03, 0x55, 0x04, 0x03];
const OID_SUBJECT_ALT_NAME: &[u8] = &[0x06, 0x03, 0x55, 0x1D, 0x11];

/// Howard Hinnant's civil_from_days, on i64 (fixed width).
fn civil_from_days(z: i64) -> (i64, u32, u32) {
    let z = z + 719_468;
    let era = z.div_euclid(146_097);
    let doe = z.rem_euclid(146_097);
    let yoe = (doe - doe / 1460 + doe / 36_524 - doe / 146_096) / 365;
    let y = yoe + era * 400;
    let doy = doe - (365 * yoe + yoe / 4 - yoe / 100);
    let mp = (5 * doy + 2) / 153;
    let d = doy - (153 * mp + 2) / 5 + 1;
    let m = if mp < 10 { mp + 3 } else { mp - 9 };
    let y = if m <= 2 { y + 1 } else { y };
    // d in 1..=31, m in 1..=12: provably fit in u32.
    (
        y,
        u32::try_from(m).unwrap_or(1),
        u32::try_from(d).unwrap_or(1),
    )
}

fn utc_time(unix: u64) -> Result<Vec<u8>, NetError> {
    let unix = i64::try_from(unix).map_err(|_| cert_error("time out of range"))?;
    let days = unix.div_euclid(86_400);
    let secs = unix.rem_euclid(86_400);
    let (y, m, d) = civil_from_days(days);
    if !(1950..2050).contains(&y) {
        return Err(cert_error("UTCTime only covers 1950..2049"));
    }
    let s = format!(
        "{:02}{:02}{:02}{:02}{:02}{:02}Z",
        y % 100,
        m,
        d,
        secs / 3600,
        (secs % 3600) / 60,
        secs % 60
    );
    tlv(0x17, s.as_bytes())
}

/// Generate a certificate valid from `now_unix - 60` for `validity_secs`
/// (`MIN_DEV_CERT_VALIDITY_SECS..=MAX_BROWSER_PIN_VALIDITY_SECS`).
pub fn generate_dev_certificate(
    now_unix: u64,
    validity_secs: u64,
) -> Result<DevCertificate, NetError> {
    if !(MIN_DEV_CERT_VALIDITY_SECS..=MAX_BROWSER_PIN_VALIDITY_SECS).contains(&validity_secs) {
        return Err(NetError::Rejected {
            code: "dev_cert_validity",
            detail: format!(
                "validity {validity_secs} s must be between {MIN_DEV_CERT_VALIDITY_SECS} s (the \
                 certificate starts {BACKDATE_SECS} s early, and must outlast now) and \
                 {MAX_BROWSER_PIN_VALIDITY_SECS} s (14 days, the browser limit for \
                 serverCertificateHashes)"
            ),
        });
    }
    let rng = SystemRandom::new();
    let pkcs8 = EcdsaKeyPair::generate_pkcs8(&ECDSA_P256_SHA256_ASN1_SIGNING, &rng)
        .map_err(|_| cert_error("keygen"))?;
    let key = EcdsaKeyPair::from_pkcs8(&ECDSA_P256_SHA256_ASN1_SIGNING, pkcs8.as_ref(), &rng)
        .map_err(|_| cert_error("key parse"))?;

    // Backdate one minute for clock skew; total window stays <= validity_secs.
    let not_before = now_unix
        .checked_sub(BACKDATE_SECS)
        .ok_or_else(|| cert_error("clock"))?;
    let not_after = not_before
        .checked_add(validity_secs)
        .ok_or_else(|| cert_error("clock overflow"))?;

    let mut serial = [0u8; 16];
    rng.fill(&mut serial).map_err(|_| cert_error("rng"))?;
    serial[0] &= 0x7F; // positive
    serial[0] |= 0x01; // non-zero leading byte => minimal encoding

    let version = tlv(0xA0, &tlv(0x02, &[0x02])?)?; // v3
    let serial = tlv(0x02, &serial)?;
    let sig_alg = seq(&[OID_ECDSA_WITH_SHA256])?;
    let cn = tlv(0x0C, b"patina-webtransport")?;
    let name = seq(&[&tlv(0x31, &seq(&[OID_COMMON_NAME, &cn])?)?])?;
    let validity = seq(&[&utc_time(not_before)?, &utc_time(not_after)?])?;
    let mut pubkey_bits = vec![0x00];
    pubkey_bits.extend_from_slice(key.public_key().as_ref());
    let spki = seq(&[
        &seq(&[OID_EC_PUBLIC_KEY, OID_PRIME256V1])?,
        &tlv(0x03, &pubkey_bits)?,
    ])?;
    let san_value = seq(&[
        &tlv(0x82, b"localhost")?,
        &tlv(0x87, &[127, 0, 0, 1])?,
        &tlv(0x87, &std::net::Ipv6Addr::LOCALHOST.octets())?,
    ])?;
    let san_ext = seq(&[OID_SUBJECT_ALT_NAME, &tlv(0x04, &san_value)?])?;
    let extensions = tlv(0xA3, &seq(&[&san_ext])?)?;

    let tbs = seq(&[
        &version,
        &serial,
        &sig_alg,
        &name,
        &validity,
        &name,
        &spki,
        &extensions,
    ])?;
    let sig = key.sign(&rng, &tbs).map_err(|_| cert_error("sign"))?;
    let mut sig_bits = vec![0x00];
    sig_bits.extend_from_slice(sig.as_ref());
    let cert_der = seq(&[&tbs, &sig_alg, &tlv(0x03, &sig_bits)?])?;

    let digest = ring::digest::digest(&ring::digest::SHA256, &cert_der);
    let mut sha256 = [0u8; 32];
    sha256.copy_from_slice(digest.as_ref());
    Ok(DevCertificate {
        cert_der,
        key_pkcs8_der: pkcs8.as_ref().to_vec(),
        pin: CertSha256Pin(sha256),
        not_before_unix: not_before,
        not_after_unix: not_after,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn utc_time_encodes_known_instants() {
        // 2026-12-11T13:27:42Z
        assert_eq!(utc_time(1_796_995_662).unwrap()[2..], *b"261211132742Z");
        // 2000-02-29T00:00:00Z, a leap day
        assert_eq!(utc_time(951_782_400).unwrap()[2..], *b"000229000000Z");
        // UTCTime stops at 2049.
        assert!(utc_time(2_524_608_000).is_err());
    }

    #[test]
    fn validity_is_capped_at_the_browser_limit() {
        assert!(generate_dev_certificate(1_796_995_662, MAX_BROWSER_PIN_VALIDITY_SECS).is_ok());
        let err = generate_dev_certificate(1_796_995_662, MAX_BROWSER_PIN_VALIDITY_SECS + 1);
        assert!(matches!(
            err,
            Err(NetError::Rejected {
                code: "dev_cert_validity",
                ..
            })
        ));
        assert!(generate_dev_certificate(1_796_995_662, 0).is_err());
    }

    /// A validity no longer than the backdate would make a certificate that has already
    /// expired.
    #[test]
    fn validity_must_outlast_the_backdate() {
        let now = 1_796_995_662;
        for short in [1, 30, BACKDATE_SECS, MIN_DEV_CERT_VALIDITY_SECS - 1] {
            assert!(
                matches!(
                    generate_dev_certificate(now, short),
                    Err(NetError::Rejected {
                        code: "dev_cert_validity",
                        ..
                    })
                ),
                "{short} s"
            );
        }
        let cert = generate_dev_certificate(now, MIN_DEV_CERT_VALIDITY_SECS).unwrap();
        assert_eq!(cert.not_after_unix, now + BACKDATE_SECS);
        assert!(cert.not_after_unix > now);
    }

    /// The certificate names IPv6 loopback as well as IPv4, so `https://[::1]:port` works.
    #[test]
    fn subject_alt_names_cover_both_loopbacks() {
        let cert = generate_dev_certificate(1_796_995_662, 3600).unwrap();
        let has = |name: &[u8]| cert.cert_der.windows(name.len()).any(|w| w == name);
        let mut v6 = vec![0x87, 16];
        v6.extend_from_slice(&std::net::Ipv6Addr::LOCALHOST.octets());
        assert!(has(&v6), "no IP:::1 SAN");
        assert!(has(&[0x87, 4, 127, 0, 0, 1]), "no IP:127.0.0.1 SAN");
        assert!(has(b"\x82\x09localhost"), "no DNS:localhost SAN");
    }

    #[test]
    fn certificate_loads_into_rustls_and_pins_its_der() {
        let cert = generate_dev_certificate(1_796_995_662, 3600).unwrap();
        assert_eq!(cert.not_after_unix - cert.not_before_unix, 3600);
        assert_eq!(
            cert.pin.0.as_slice(),
            ring::digest::digest(&ring::digest::SHA256, &cert.cert_der).as_ref()
        );
        let key = rustls::pki_types::PrivateKeyDer::try_from(cert.key_pkcs8_der.clone()).unwrap();
        rustls::ServerConfig::builder_with_provider(crate::quic_adapter::tls_provider())
            .with_protocol_versions(&[&rustls::version::TLS13])
            .unwrap()
            .with_no_client_auth()
            .with_single_cert(vec![cert.cert_der.into()], key)
            .expect("rustls accepts the generated pair");
    }
}
