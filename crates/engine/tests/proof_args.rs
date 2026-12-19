//! Exercise the player startup parsers directly, including on wasm32-wasip1.
#[path = "../examples/common/proof_args.rs"]
mod proof_args;

use proof_args::{StartupError, decimal, smoke_ticks};

fn refused(error: StartupError, path: &str) {
    assert_eq!(error.code, "invalid_input");
    assert_eq!(error.path, path);
    assert!(!error.expected.is_empty() && !error.hint.is_empty());
    let value = serde_json::to_value(&error).unwrap();
    assert_eq!(value["got"], error.got);
    assert_eq!(value.as_object().unwrap().len(), 5);
    assert_eq!(error.to_string().lines().count(), 1);
}

const BAD_DECIMALS: &[&str] = &[
    "",
    " ",
    " 6",
    "6 ",
    "6\n",
    "06",
    "00",
    "-1",
    "+6",
    "1.0",
    "6e2",
    "0xff",
    "1_000",
    "６",
    "١",
    "18446744073709551616",
    "100000000000000000000",
];

#[test]
fn smoke_2d_preserves_the_full_u64_range_and_existing_controls() {
    assert_eq!(smoke_ticks(std::iter::empty::<&str>()).unwrap(), None);
    assert_eq!(smoke_ticks(["--smoke-menu"]).unwrap(), None);
    for n in [0, 6, 1_000_001, 1 << 32, u64::MAX] {
        let value = n.to_string();
        assert_eq!(decimal(&value), Some(n));
        assert_eq!(
            smoke_ticks([
                "--smoke-move",
                "-11,-6",
                "--smoke-ticks",
                &value,
                "--smoke-interact",
                "--smoke-interact",
                "--smoke-hit",
                "1,100,90,explosive,60000"
            ])
            .unwrap(),
            Some(n)
        );
    }
}

#[test]
fn smoke_2d_rejects_malformed_or_repeated_flags_instead_of_entering_live_play() {
    const FLAG: &str = "--smoke-ticks";
    for &value in BAD_DECIMALS {
        assert_eq!(decimal(value), None);
        refused(smoke_ticks([FLAG, value]).unwrap_err(), FLAG);
    }
    for args in [
        &[FLAG][..],
        &["--smoke-ticks=6"],
        &[FLAG, "--smoke-menu"],
        &[FLAG, "6", FLAG],
        &[FLAG, "6", "--smoke-menu", FLAG, "6"],
    ] {
        refused(smoke_ticks(args).unwrap_err(), FLAG);
    }
}

#[path = "../examples/common/proof_args/three_d.rs"]
mod proof_args_3d;

use proof_args_3d::{
    MAX_PROOF_CHECKPOINTS, MAX_PROOF_TICKS, Mode, ProofArgs, parse_browser, parse_native,
};

#[test]
fn live_rendering_defaults_to_no_proof_and_smoke_to_its_final_tick() {
    let live = ProofArgs {
        mode: Mode::Live,
        digest_ticks: vec![],
    };
    assert_eq!(parse_native(std::iter::empty::<&str>()).unwrap(), live);
    for query in [
        "",
        "?",
        "?other=1&other=2&lang=en",
        "page=one%26freeze_tick%3D17",
    ] {
        assert_eq!(parse_browser(query).unwrap(), live);
    }
    for n in [0, MAX_PROOF_TICKS] {
        assert_eq!(
            parse_native(["--smoke-ticks", &n.to_string()]).unwrap(),
            ProofArgs {
                mode: Mode::Smoke(n),
                digest_ticks: vec![n]
            }
        );
    }
    let earlier = parse_native(["--digest-ticks", "0,1,59", "--smoke-ticks", "60"]).unwrap();
    assert_eq!(earlier.mode, Mode::Smoke(60));
    assert_eq!(earlier.digest_ticks, [0, 1, 59]);
    refused(
        parse_native(["--smoke-ticks", "60", "--digest-ticks", "0,61"]).unwrap_err(),
        "--digest-ticks",
    );
}

#[test]
fn freeze_requires_one_native_path_and_exactly_the_frozen_checkpoint() {
    let file = "Frame 7.png";
    let native = ProofArgs {
        mode: Mode::Freeze {
            tick: 7,
            capture: Some(file.into()),
        },
        digest_ticks: vec![7],
    };
    assert_eq!(
        parse_native(["--freeze-tick", "7", "--capture", file]).unwrap(),
        native
    );
    assert_eq!(
        parse_native([
            "--capture",
            file,
            "--digest-ticks",
            "7",
            "--freeze-tick",
            "7"
        ])
        .unwrap(),
        native
    );
    let web = ProofArgs {
        mode: Mode::Freeze {
            tick: 7,
            capture: None,
        },
        digest_ticks: vec![7],
    };
    for query in [
        "?freeze_tick=7",
        "digest_ticks=7&freeze_tick=7",
        "?%66reeze_tick=%37&x=%ff",
    ] {
        assert_eq!(parse_browser(query).unwrap(), web);
    }
    for list in ["0", "0,7", "7,8"] {
        refused(
            parse_native([
                "--capture",
                file,
                "--freeze-tick",
                "7",
                "--digest-ticks",
                list,
            ])
            .unwrap_err(),
            "--digest-ticks",
        );
        refused(
            parse_browser(&format!("?freeze_tick=7&digest_ticks={list}")).unwrap_err(),
            "digest_ticks",
        );
    }
}

#[test]
fn all_three_d_tick_inputs_enforce_the_same_canonical_limit() {
    for value in BAD_DECIMALS
        .iter()
        .copied()
        .chain(["1000001", "18446744073709551615"])
    {
        for flag in ["--smoke-ticks", "--freeze-tick", "--digest-ticks"] {
            refused(parse_native([flag, value]).unwrap_err(), flag);
        }
        for key in ["freeze_tick", "digest_ticks"] {
            refused(parse_browser(&format!("?{key}={value}")).unwrap_err(), key);
        }
    }
    let end = parse_browser("?freeze_tick=1000000").unwrap();
    assert_eq!(end.digest_ticks, [1_000_000]);
}

#[test]
fn checkpoint_count_order_and_separator_rules_match_on_both_paths() {
    let list: Vec<_> = (0..u64::from(MAX_PROOF_CHECKPOINTS)).collect();
    let csv = list
        .iter()
        .map(u64::to_string)
        .collect::<Vec<_>>()
        .join(",");
    let native = parse_native(["--digest-ticks", &csv]).unwrap();
    assert_eq!(native.mode, Mode::Live);
    assert_eq!(native.digest_ticks, list);
    assert_eq!(
        parse_browser(&format!("?digest_ticks={}", csv.replace(',', "%2C"))).unwrap(),
        native
    );
    let excess = format!("{csv},16");
    for bad in [
        excess.as_str(),
        ",1",
        "0,",
        "1,,2",
        "2,1",
        "2,2",
        "1, 2",
        "1,+2",
        "1,02",
        "1,1000001",
    ] {
        refused(
            parse_native(["--digest-ticks", bad]).unwrap_err(),
            "--digest-ticks",
        );
        refused(
            parse_browser(&format!("digest_ticks={bad}")).unwrap_err(),
            "digest_ticks",
        );
    }
}

#[test]
fn native_options_are_unique_complete_and_compatible() {
    for flag in [
        "--smoke-ticks",
        "--freeze-tick",
        "--digest-ticks",
        "--capture",
    ] {
        refused(parse_native([flag]).unwrap_err(), flag);
        refused(parse_native([flag, "1", flag, "1"]).unwrap_err(), flag);
        refused(
            parse_native([flag, "--capture", "shot.png"]).unwrap_err(),
            flag,
        );
    }
    for args in [
        &["--capture", "x"][..],
        &["--smoke-ticks", "0", "--capture", "x"],
        &["--freeze-tick", "0"],
        &["--freeze-tick", "0", "--capture", ""],
        &["--capture", " \t ", "--freeze-tick", "0"],
        &["--capture", "x", "--capture", "y", "--freeze-tick", "0"],
    ] {
        refused(parse_native(args).unwrap_err(), "--capture");
    }
    refused(
        parse_native(["--freeze-tick", "0", "--smoke-ticks", "0", "--capture", "x"]).unwrap_err(),
        "--freeze-tick",
    );
    for bad in [
        "--proof-fast",
        "--smoke-move",
        "--smoke-ticks=6",
        "--digest-tick",
        "extra",
    ] {
        refused(parse_native([bad]).unwrap_err(), "argv");
    }
}

#[test]
fn browser_decodes_once_and_refuses_malformed_or_duplicate_proof_keys() {
    let live = parse_browser("?unrelated=x&digest_ticks=0%2c6%2C1000000").unwrap();
    assert_eq!(live.digest_ticks, [0, 6, 1_000_000]);
    for query in [
        "?freeze_tick",
        "?freeze_tick=",
        "?freeze_tick=+1",
        "?freeze_tick=1%",
        "?freeze_tick=%FF",
        "?freeze_tick=1&%66reeze_tick=1",
        "?freeze_tick=6%26other=1",
    ] {
        refused(parse_browser(query).unwrap_err(), "freeze_tick");
    }
    for query in [
        "?digest_ticks",
        "?digest_ticks=1%252C2",
        "?digest_ticks=1%2",
        "?digest_ticks=1%2C%202",
        "?digest_ticks=1&x=y&digest%5Fticks=2",
    ] {
        refused(parse_browser(query).unwrap_err(), "digest_ticks");
    }
    for query in [
        "?proof_extra=1",
        "?proof%5Fmode=1",
        "?freeze_tick[]=2",
        "?digest_ticks%00=1",
        "?freeze_tick%zz=3",
    ] {
        refused(parse_browser(query).unwrap_err(), "query");
    }
}

#[cfg(unix)]
#[test]
fn native_ticks_reject_non_utf8_while_capture_preserves_os_paths() {
    use std::ffi::OsStr;
    use std::os::unix::ffi::OsStrExt;
    let raw = OsStr::from_bytes(b"\xff");
    let args = [OsStr::new("--smoke-ticks"), raw];
    refused(smoke_ticks(args).unwrap_err(), "--smoke-ticks");
    refused(parse_native(args).unwrap_err(), "--smoke-ticks");
    let args = [
        OsStr::new("--capture"),
        raw,
        OsStr::new("--freeze-tick"),
        OsStr::new("0"),
    ];
    assert_eq!(
        parse_native(args).unwrap().mode,
        Mode::Freeze {
            tick: 0,
            capture: Some(raw.into())
        }
    );
}
