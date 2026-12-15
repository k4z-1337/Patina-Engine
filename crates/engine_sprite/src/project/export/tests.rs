use super::*;

#[test]
fn source_count_distinguishes_the_boundary_from_one_file_too_many() {
    check_source_count(4096).unwrap();
    let issue = check_source_count(4097).unwrap_err();
    assert_eq!(issue.code, "export_file_count");
    assert_eq!(issue.path, "assets");
    assert_eq!(issue.got, "4097");
}

#[test]
fn a_source_changed_between_verification_and_copy_is_identified_without_a_race() {
    let dir = tempfile::tempdir().unwrap();
    let root = dir.path().canonicalize().unwrap();
    let path = "art.png";
    fs::write(root.join(path), b"before").unwrap();
    let mut verified = BTreeMap::new();
    let before = read_asset(&root, path, MAX_ASSET_FILE_BYTES).unwrap();
    verify_digest(&mut verified, path, sha256_hex(&before)).unwrap();
    assert_eq!(
        read_verified_source(&root, &verified, path).unwrap(),
        before
    );
    fs::write(root.join(path), b"after").unwrap();
    let copy = read_verified_source(&root, &verified, path).unwrap_err();
    let repeated = verify_digest(&mut verified, path, sha256_hex(b"after")).unwrap_err();
    assert_eq!(copy, repeated);
    assert_eq!(copy.code, "export_asset_changed");
    assert_eq!(copy.asset.as_deref(), Some(path));
    assert_eq!(copy.message, "art.png changed during export; retry");
}
