//! The decoded-memory budget charges fixed per-entry costs, so the same document is
//! accepted or refused identically on 32-bit Wasm and 64-bit native targets.
#![forbid(unsafe_code)]

fn chunk(kind: u16, payload: &[u8]) -> Vec<u8> {
    let mut out = u32::try_from(payload.len() + 6)
        .unwrap()
        .to_le_bytes()
        .to_vec();
    out.extend_from_slice(&kind.to_le_bytes());
    out.extend_from_slice(payload);
    out
}

/// A 1 × 1 RGBA document whose frames each hold the given chunks.
fn document(frames: &[Vec<Vec<u8>>]) -> Vec<u8> {
    let mut out = vec![0; 128];
    out[4..6].copy_from_slice(&0xa5e0_u16.to_le_bytes());
    out[6..8].copy_from_slice(&u16::try_from(frames.len()).unwrap().to_le_bytes());
    out[8..10].copy_from_slice(&1_u16.to_le_bytes());
    out[10..12].copy_from_slice(&1_u16.to_le_bytes());
    out[12..14].copy_from_slice(&32_u16.to_le_bytes());
    out[18..20].copy_from_slice(&100_u16.to_le_bytes());
    for chunks in frames {
        let body: Vec<u8> = chunks.concat();
        let count = u16::try_from(chunks.len()).unwrap();
        out.extend_from_slice(&u32::try_from(body.len() + 16).unwrap().to_le_bytes());
        out.extend_from_slice(&0xf1fa_u16.to_le_bytes());
        out.extend_from_slice(&count.to_le_bytes());
        out.extend_from_slice(&[0; 4]);
        out.extend_from_slice(&u32::from(count).to_le_bytes());
        out.extend_from_slice(&body);
    }
    let len = u32::try_from(out.len()).unwrap();
    out[..4].copy_from_slice(&len.to_le_bytes());
    out
}

fn refused_for_budget(bytes: &[u8]) -> bool {
    match engine_aseprite::decode(bytes) {
        Ok(_) => false,
        Err(error) => {
            let message = error.to_string();
            assert!(message.contains("budget"), "unexpected refusal: {message}");
            true
        }
    }
}

#[test]
fn palette_copies_hit_the_budget_at_the_same_frame_on_every_target() {
    // A 65,536-entry palette whose first entry changes in every frame. Growing it in frame 0
    // charges 65,280 entries; each later frame copies all 65,536 at 24 bytes per entry, so
    // 84 copies fit within 128 MiB and the 85th does not.
    let mut palette = Vec::new();
    for v in [65_536_u32, 0, 0, 0, 0] {
        palette.extend_from_slice(&v.to_le_bytes());
    }
    palette.extend_from_slice(&[0, 0, 10, 20, 30, 255]);
    let frames = |n: usize| document(&vec![vec![chunk(0x2019, &palette)]; n]);
    assert!(!refused_for_budget(&frames(85)));
    assert!(refused_for_budget(&frames(86)));
}

#[test]
fn user_property_vectors_hit_the_budget_at_the_same_count_on_every_target() {
    // Sprite user data with one namespace of `n` vectors, each of 65,536 booleans. Each
    // vector charges 65,536 entries and the map one entry per vector, at 56 bytes per entry:
    // 36 vectors fit within 128 MiB and 37 do not.
    let vectors = |n: u32| {
        let mut map = n.to_le_bytes().to_vec();
        for i in 0..n {
            let name = format!("v{i}");
            map.extend_from_slice(&u16::try_from(name.len()).unwrap().to_le_bytes());
            map.extend_from_slice(name.as_bytes());
            map.extend_from_slice(&17_u16.to_le_bytes());
            map.extend_from_slice(&65_536_u32.to_le_bytes());
            map.extend_from_slice(&1_u16.to_le_bytes());
            map.extend(std::iter::repeat_n(1_u8, 65_536));
        }
        let mut maps = 1_u32.to_le_bytes().to_vec();
        maps.extend_from_slice(&0_u32.to_le_bytes());
        maps.extend_from_slice(&map);
        let mut user = 4_u32.to_le_bytes().to_vec();
        user.extend_from_slice(&u32::try_from(maps.len() + 4).unwrap().to_le_bytes());
        user.extend_from_slice(&maps);
        document(&[vec![chunk(0x2020, &user)]])
    };
    assert!(!refused_for_budget(&vectors(36)));
    assert!(refused_for_budget(&vectors(37)));
}
