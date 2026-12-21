//! One short-lived Studio child per real Play run. Never borrow a live GUI world.
use engine_playtest::journey::{Launch, MAX_REPLY_BYTES, MAX_REQUEST_BYTES, issue};
use serde_json::Value;
use std::{
    io::{Read, Write},
    path::{Path, PathBuf},
    process::{Command, Stdio},
    time::{Duration, Instant},
};

const STUDIO_TIMEOUT: Duration = Duration::from_secs(90);

fn temp_dir_hint(is_windows: bool) -> &'static str {
    if is_windows {
        "Set TMP or TEMP to a writable temporary directory outside the project folder."
    } else {
        "Set TMPDIR to a writable temporary directory outside the project folder."
    }
}

pub(super) struct StagedSceneDir {
    dir: PathBuf,
    file: PathBuf,
}

impl StagedSceneDir {
    pub(super) fn create(
        project_root: &Path,
        doc: &engine_scene::SceneDocument,
    ) -> Result<Self, Value> {
        Self::create_in(&std::env::temp_dir(), project_root, doc)
    }

    fn create_in(
        temp_root: &Path,
        project_root: &Path,
        doc: &engine_scene::SceneDocument,
    ) -> Result<Self, Value> {
        let unavailable = |why: String| {
            issue(
                "journey_studio",
                "staged_scene",
                "temporary staging file outside the project",
                why,
                temp_dir_hint(cfg!(windows)),
            )
        };
        let canonical_temp = temp_root
            .canonicalize()
            .map_err(|e| unavailable(e.to_string()))?;
        let canonical_root = project_root
            .canonicalize()
            .map_err(|e| unavailable(e.to_string()))?;
        if canonical_temp.starts_with(&canonical_root) {
            return Err(unavailable(
                "temporary directory is inside the project folder".to_owned(),
            ));
        }
        let text = doc
            .to_json_pretty()
            .map_err(|e| unavailable(e.to_string()))?;
        let len = u64::try_from(text.len()).unwrap_or(u64::MAX);
        engine_scene::document::check_map_save_size(&text, crate::session::MAX_SCENE_BYTES)
            .map_err(|e| {
                issue(
                    "journey_too_large",
                    "scene",
                    crate::session::MAX_SCENE_BYTES.to_string(),
                    len.to_string(),
                    &e.to_string(),
                )
            })?;
        let mut nonce = [0u8; 16];
        getrandom::getrandom(&mut nonce).map_err(|e| unavailable(e.to_string()))?;
        let hex: String = nonce.iter().map(|b| format!("{b:02x}")).collect();
        let dir = canonical_temp.join(format!("patina-journey-scene-{hex}"));
        #[cfg(unix)]
        {
            use std::os::unix::fs::DirBuilderExt;
            let mut builder = std::fs::DirBuilder::new();
            builder.mode(0o700);
            builder
                .create(&dir)
                .map_err(|e| unavailable(e.to_string()))?;
        }
        #[cfg(not(unix))]
        {
            std::fs::create_dir(&dir).map_err(|e| unavailable(e.to_string()))?;
        }
        let file = dir.join("staged.scene.json");
        let guard = Self {
            dir,
            file: file.clone(),
        };
        let mut opts = std::fs::OpenOptions::new();
        opts.write(true).create_new(true);
        #[cfg(unix)]
        {
            use std::os::unix::fs::OpenOptionsExt;
            opts.mode(0o600);
        }
        let mut handle = opts.open(&file).map_err(|e| unavailable(e.to_string()))?;
        handle
            .write_all(text.as_bytes())
            .and_then(|()| handle.sync_all())
            .map_err(|e| unavailable(e.to_string()))?;
        Ok(guard)
    }

    pub(super) fn path(&self) -> &Path {
        &self.file
    }
}

impl Drop for StagedSceneDir {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.dir);
    }
}

pub(super) fn execute(root: &Path, request: &Launch) -> Result<Value, Value> {
    let unavailable = |why: String| {
        issue(
            "journey_studio",
            "patina-studio",
            "a matching Studio executable",
            why,
            "Install Studio beside patina-mcp or set PATINA_STUDIO_BIN to its executable.",
        )
    };
    let input = serde_json::to_vec(request).map_err(|e| unavailable(e.to_string()))?;
    let bytes = u64::try_from(input.len()).map_err(|e| unavailable(e.to_string()))?;
    if bytes > MAX_REQUEST_BYTES {
        return Err(issue(
            "journey_too_large",
            "journey",
            MAX_REQUEST_BYTES.to_string(),
            bytes.to_string(),
            "Shorten the authored journey to fit a 64 KiB request.",
        ));
    }
    let exe =
        crate::debugger::resolve_studio_binary().ok_or_else(|| unavailable("missing".into()))?;
    let mut child = Command::new(exe)
        .arg("--project")
        .arg(root)
        .arg("--journey")
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::null())
        .spawn()
        .map_err(|e| unavailable(e.to_string()))?;
    let mut stdin = child
        .stdin
        .take()
        .ok_or_else(|| unavailable("no input pipe".into()))?;
    let stdout = child
        .stdout
        .take()
        .ok_or_else(|| unavailable("no output pipe".into()))?;
    // The reply can be much larger than an OS pipe. Drain it while polling, and bound
    // both directions even when the installed sibling is a different version.
    let writer = std::thread::spawn(move || stdin.write_all(&input));
    let reader = std::thread::spawn(move || {
        let mut data = Vec::new();
        stdout.take(MAX_REPLY_BYTES + 1).read_to_end(&mut data)?;
        Ok::<_, std::io::Error>(data)
    });
    let start = Instant::now();
    let status = loop {
        match child.try_wait() {
            Ok(Some(status)) => break status,
            Ok(None) if start.elapsed() < STUDIO_TIMEOUT => {
                std::thread::sleep(Duration::from_millis(10))
            }
            result => {
                let _ = child.kill();
                let _ = child.wait();
                let detail = result
                    .err()
                    .map_or_else(|| "Studio timed out".into(), |e| e.to_string());
                return Err(unavailable(detail));
            }
        }
    };
    writer
        .join()
        .map_err(|_| unavailable("input failed".into()))?
        .map_err(|e| unavailable(e.to_string()))?;
    let data = reader
        .join()
        .map_err(|_| unavailable("output failed".into()))?
        .map_err(|e| unavailable(e.to_string()))?;
    if u64::try_from(data.len()).unwrap_or(u64::MAX) > MAX_REPLY_BYTES {
        return Err(unavailable("reply exceeded 2 MiB".into()));
    }
    let reply: Value =
        serde_json::from_slice(&data).map_err(|e| unavailable(format!("{status}, {e}")))?;
    if reply.get("trace").is_none() && reply["code"].is_string() {
        return Err(reply);
    }
    if !status.success() || !reply.is_object() {
        return Err(unavailable(status.to_string()));
    }
    Ok(reply)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn staging_refuses_temp_dir_inside_project_root_without_writing_files() {
        let project = tempfile::tempdir().unwrap();
        let in_project_tmp = project.path().join(".tmp");
        std::fs::create_dir(&in_project_tmp).unwrap();
        let doc = engine_scene::SceneDocument::new_template("StageGuard", 32);

        let same_root = StagedSceneDir::create_in(project.path(), project.path(), &doc).err();
        let err = same_root.expect("staging inside project_root must fail");
        assert_eq!(err["code"], "journey_studio");
        assert_eq!(err["path"], "staged_scene");
        assert_eq!(err["hint"], temp_dir_hint(cfg!(windows)));
        assert!(temp_dir_hint(true).contains("TMP or TEMP"));
        assert!(temp_dir_hint(false).contains("TMPDIR"));

        let sub_dir = StagedSceneDir::create_in(&in_project_tmp, project.path(), &doc).err();
        let sub_err = sub_dir.expect("staging inside project_root/.tmp must fail");
        assert_eq!(sub_err["code"], "journey_studio");
        assert_eq!(sub_err["path"], "staged_scene");
        assert_eq!(std::fs::read_dir(&in_project_tmp).unwrap().count(), 0);

        #[cfg(unix)]
        {
            let outside = tempfile::tempdir().unwrap();
            let link = outside.path().join("project-tmp-link");
            std::os::unix::fs::symlink(&in_project_tmp, &link).unwrap();
            let via_link = StagedSceneDir::create_in(&link, project.path(), &doc).err();
            assert!(via_link.is_some(), "symlink into project_root must fail");
            assert_eq!(std::fs::read_dir(&in_project_tmp).unwrap().count(), 0);
        }

        let external_tmp = tempfile::tempdir().unwrap();
        let staged = StagedSceneDir::create_in(external_tmp.path(), project.path(), &doc).unwrap();
        let staged_path = staged.path().to_path_buf();
        assert!(staged_path.is_file());
        drop(staged);
        assert!(!staged_path.exists());
    }
}
