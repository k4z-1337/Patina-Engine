//! The project's `follower_*.png` companion sprites, which a FollowerSpawn without a species
//! falls back to. Finding them walks the project, and the viewport asks on every frame, so the
//! answer is kept until the disk shows a change.
//!
//! The kept answer is never trusted on time. Every folder the walk read and every
//! `follower_*` file it looked at is stamped before it is used. The answer is made only from
//! those stamps and folder listings. Each frame re-stamps them, and any difference walks
//! again. A stamp too recent to show the next change ([`SETTLE`]) is not kept at all.

use crate::import_checks::SETTLE;
use std::path::{Path, PathBuf};
#[cfg(any(unix, test))]
use std::time::Duration;
use std::time::SystemTime;

/// Folders the walk lists below the project folder.
const DEPTH: u32 = 6;

/// Folders never searched: build output, source art and rejected work.
const SKIPPED: &[&str] = &[
    "target",
    "art",
    "art-tests",
    "source",
    "mannequin",
    "masks",
    "candidates",
    "rejected",
    "hd",
];

/// What a path looked like, followed through links: enough to see an entry added, removed or
/// renamed in a folder, a file rewritten, a link retargeted, or a folder's permissions changed.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
struct Stamp {
    is_dir: bool,
    is_file: bool,
    len: u64,
    modified: Option<SystemTime>,
    /// The inode change time (`ctime`): it moves on a permission change, which `mtime` does not.
    changed: Option<SystemTime>,
    /// Device and inode: a folder swapped for another with the same name and times.
    identity: Option<(u64, u64)>,
}

fn stamp(path: &Path) -> Option<Stamp> {
    let m = std::fs::metadata(path).ok()?;
    #[cfg(unix)]
    let (changed, identity) = {
        use std::os::unix::fs::MetadataExt;
        let changed = u64::try_from(m.ctime()).ok().and_then(|secs| {
            let nanos = u32::try_from(m.ctime_nsec()).ok()?;
            SystemTime::UNIX_EPOCH.checked_add(Duration::new(secs, nanos))
        });
        (changed, Some((m.dev(), m.ino())))
    };
    #[cfg(not(unix))]
    let (changed, identity) = (None, None);
    Some(Stamp {
        is_dir: m.is_dir(),
        is_file: m.is_file(),
        len: m.len(),
        modified: m.modified().ok(),
        changed,
        identity,
    })
}

impl Stamp {
    /// Whether, at `at`, this stamp is old enough that the next change will alter it. A time
    /// the file system does not give cannot prove that, so it never settles.
    fn settled(&self, at: SystemTime) -> bool {
        let old = |t: Option<SystemTime>| {
            t.is_some_and(|t| at.duration_since(t).is_ok_and(|age| age >= SETTLE))
        };
        old(self.modified) && (cfg!(not(unix)) || old(self.changed))
    }
}

/// One walk: the stems found, and every path whose stamp the answer depends on.
struct Walk {
    stems: Vec<String>,
    watched: Vec<(PathBuf, Option<Stamp>)>,
    /// Every folder was listed in full. A listing that failed (no file handles left, a network
    /// share timing out, a folder this process may not read yet) leaves nothing on disk to
    /// show when it would succeed, so such a walk is never kept.
    complete: bool,
}

/// Lists `dir`; a test can make one folder's listing fail.
fn list(dir: &Path) -> std::io::Result<std::fs::ReadDir> {
    #[cfg(test)]
    if tests::FAIL_LISTING.with(|fail| fail.borrow().as_deref() == Some(dir)) {
        return Err(std::io::Error::other("listing refused by the test"));
    }
    std::fs::read_dir(dir)
}

fn is_follower_png(name: &str) -> bool {
    let lower = name.to_ascii_lowercase();
    lower.starts_with("follower_") && lower.ends_with(".png")
}

fn searched(name: &str) -> bool {
    let lower = name.to_ascii_lowercase();
    !lower.starts_with('.') && !SKIPPED.contains(&lower.as_str())
}

/// Lists `root` for `follower_*.png` stems, preferring animated sheets (a `.json` beside the
/// PNG), then larger files. A folder link is never walked: it may lead out of the project, or
/// to `/`. A file link is listed; the PNG lookup checks where each one leads.
fn walk(root: &Path) -> Walk {
    struct Found {
        path: PathBuf,
        has_json: bool,
        len: u64,
    }
    fn visit(
        dir: &Path,
        depth: u32,
        found: &mut Vec<Found>,
        watched: &mut Vec<(PathBuf, Option<Stamp>)>,
        complete: &mut bool,
    ) {
        if depth == 0 {
            return;
        }
        // Stamped before it is listed: a change while listing then shows at the next check.
        watched.push((dir.to_path_buf(), stamp(dir)));
        let Ok(entries) = list(dir) else {
            *complete = false;
            return;
        };
        for entry in entries {
            let Ok(entry) = entry else {
                *complete = false;
                continue;
            };
            let path = entry.path();
            let Some(name) = path.file_name().and_then(|s| s.to_str()) else {
                continue;
            };
            let kind = entry.file_type().ok();
            let is_link = kind.is_some_and(|k| k.is_symlink());
            if is_follower_png(name) {
                let png = stamp(&path);
                let json_path = path.with_extension("json");
                let json = stamp(&json_path);
                watched.push((path.clone(), png));
                watched.push((json_path, json));
                match png {
                    Some(s) if s.is_file => found.push(Found {
                        path,
                        has_json: json.is_some_and(|j| j.is_file),
                        len: s.len,
                    }),
                    Some(s) if s.is_dir && !is_link && searched(name) => {
                        visit(&path, depth - 1, found, watched, complete);
                    }
                    _ => {}
                }
                continue;
            }
            // Anything else matters only as a real folder to search. An entry's own type
            // cannot change without its folder changing; a link's target can, so links are
            // left out here, as a folder link always is.
            if is_link {
                continue;
            }
            let is_dir = match kind {
                Some(k) => k.is_dir(),
                None => stamp(&path).is_some_and(|s| s.is_dir),
            };
            if is_dir && searched(name) {
                visit(&path, depth - 1, found, watched, complete);
            }
        }
    }
    let mut found = Vec::new();
    let mut watched = Vec::new();
    let mut complete = true;
    visit(root, DEPTH, &mut found, &mut watched, &mut complete);
    found.sort_by(|a, b| {
        (b.has_json, b.len)
            .cmp(&(a.has_json, a.len))
            .then_with(|| a.path.cmp(&b.path))
    });
    let stems = found
        .into_iter()
        .filter_map(|f| {
            f.path
                .file_stem()
                .and_then(|s| s.to_str())
                .map(str::to_owned)
        })
        .collect();
    Walk {
        stems,
        watched,
        complete,
    }
}

/// The last walk, for the project folder it walked.
struct Kept {
    root: PathBuf,
    walk: Walk,
    /// Every stamp was old enough to show the next change. If not, the answer serves the frame
    /// it was walked in only.
    trusted: bool,
}

/// The follower stems in a project, walked once and kept while nothing they depend on changes.
#[derive(Default)]
pub(super) struct FollowerStems {
    kept: Option<Kept>,
    /// Checked against the disk already this frame: every follower drawn in it agrees.
    checked_this_frame: bool,
    /// Walks made, for tests.
    #[cfg(test)]
    pub(super) walks: u64,
    /// How far ahead of the clock a test runs, so files it just wrote count as settled.
    #[cfg(test)]
    pub(super) ahead: Duration,
}

impl FollowerStems {
    /// Starts a frame: the next request checks the disk again.
    pub fn begin_frame(&mut self) {
        self.checked_this_frame = false;
    }

    /// The `follower_*` stems in `root`, as a fresh walk would find them now.
    pub fn get(&mut self, root: &Path) -> &[String] {
        // Taken before any walk: a file written during it is then too recent to trust.
        let now = SystemTime::now();
        #[cfg(test)]
        let now = now + self.ahead;
        let checked = self.checked_this_frame;
        let reuse = self.kept.as_ref().is_some_and(|kept| {
            kept.root == root
                && (checked
                    || (kept.trusted
                        && kept
                            .walk
                            .watched
                            .iter()
                            .all(|(path, was)| stamp(path) == *was)))
        });
        if !reuse {
            let walk = walk(root);
            // A stamp missing its times, or too recent, may not show the next change, and a
            // folder that failed to list shows nothing at all: such a walk serves this frame.
            let trusted = walk.complete
                && walk
                    .watched
                    .iter()
                    .all(|(_, s)| s.is_none_or(|s| s.settled(now)));
            self.kept = Some(Kept {
                root: root.to_path_buf(),
                walk,
                trusted,
            });
            #[cfg(test)]
            {
                self.walks += 1;
            }
        }
        self.checked_this_frame = true;
        self.kept.as_ref().map_or(&[], |kept| &kept.walk.stems)
    }
}

/// Every stem a fresh walk of `root` finds now, kept nowhere.
#[cfg(test)]
pub(super) fn discover_project_follower_stems(root: &Path) -> Vec<String> {
    walk(root).stems
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::cell::RefCell;
    use std::fs;

    thread_local! {
        /// A folder whose listing fails, as when no file handle is left.
        pub(super) static FAIL_LISTING: RefCell<Option<PathBuf>> = const { RefCell::new(None) };
    }

    /// A cache that treats every file as written long ago.
    fn settled_cache() -> FollowerStems {
        FollowerStems {
            ahead: Duration::from_secs(60),
            ..FollowerStems::default()
        }
    }

    /// The next frame's answer, which must be what a fresh walk finds now.
    fn next_frame(cache: &mut FollowerStems, root: &Path) -> Vec<String> {
        cache.begin_frame();
        let got = cache.get(root).to_vec();
        assert_eq!(got, discover_project_follower_stems(root), "a stale answer");
        // `ahead` stands in for the settle window, but a file system's clock may still tick
        // coarsely (a few milliseconds): the next change must land on a later tick, as it
        // always does once a stamp is old enough to be trusted.
        std::thread::sleep(Duration::from_millis(20));
        got
    }

    fn png(path: &Path, len: usize) {
        fs::create_dir_all(path.parent().unwrap()).unwrap();
        fs::write(path, vec![0_u8; len]).unwrap();
    }

    /// The follower search, run while drawing each FollowerSpawn, lists only the project: a
    /// folder link is not walked, so no folder outside is read. A link to `/` made each walk
    /// take about 10 s here.
    #[cfg(unix)]
    #[test]
    fn the_follower_search_never_walks_a_folder_link() {
        let outside = tempfile::tempdir().unwrap();
        fs::write(outside.path().join("follower_ghost.png"), b"png").unwrap();
        let dir = tempfile::tempdir().unwrap();
        fs::create_dir_all(dir.path().join("creatures")).unwrap();
        fs::write(dir.path().join("creatures/follower_fox.png"), b"png").unwrap();
        std::os::unix::fs::symlink(outside.path(), dir.path().join("creatures/linked")).unwrap();
        std::os::unix::fs::symlink("/", dir.path().join("everything")).unwrap();
        assert_eq!(
            discover_project_follower_stems(dir.path()),
            ["follower_fox"]
        );
        let mut cache = settled_cache();
        assert_eq!(next_frame(&mut cache, dir.path()), ["follower_fox"]);
        assert_eq!(next_frame(&mut cache, dir.path()), ["follower_fox"]);
    }

    /// The order a fresh walk gives: a sheet beside the PNG first, then the larger file, then
    /// by path. Skipped folders, hidden folders and other names are not followers.
    #[test]
    fn the_search_prefers_sheets_then_larger_files() {
        let dir = tempfile::tempdir().unwrap();
        let root = dir.path();
        png(&root.join("a/follower_small.png"), 10);
        png(&root.join("b/follower_big.png"), 99);
        png(&root.join("c/follower_sheet.png"), 1);
        fs::write(root.join("c/follower_sheet.json"), "{}").unwrap();
        png(&root.join("art/follower_source.png"), 500);
        png(&root.join(".cache/follower_hidden.png"), 500);
        png(&root.join("d/npc_follower.png"), 500);
        assert_eq!(
            discover_project_follower_stems(root),
            ["follower_sheet", "follower_big", "follower_small"]
        );
    }

    /// An unchanged project is walked once, however many frames ask.
    #[test]
    fn frames_of_an_unchanged_project_walk_it_once() {
        let dir = tempfile::tempdir().unwrap();
        png(&dir.path().join("pets/follower_fox.png"), 4);
        let mut cache = settled_cache();
        for _ in 0..20 {
            assert_eq!(next_frame(&mut cache, dir.path()), ["follower_fox"]);
        }
        assert_eq!(cache.walks, 1);
        // Asked again within one frame, by a second FollowerSpawn: not even checked again.
        cache.get(dir.path());
        assert_eq!(cache.walks, 1);
    }

    /// Every change a fresh walk would see is seen at the next frame: a follower added deep
    /// down, removed, renamed, moved into a skipped folder, grown past another, given a sheet,
    /// its folder swapped or locked, the file behind a follower link or a sheet link removed
    /// outside the project, and another project opened. A folder link added stays unwalked.
    #[test]
    fn every_change_to_the_followers_is_seen_at_the_next_frame() {
        let dir = tempfile::tempdir().unwrap();
        let root = dir.path();
        png(&root.join("pets/follower_fox.png"), 20);
        png(&root.join("pets/follower_owl.png"), 10);
        let mut cache = settled_cache();
        let mut walks = 0;
        let mut expect = |cache: &mut FollowerStems, want: &[&str]| {
            assert_eq!(next_frame(cache, root), want);
            assert!(cache.walks > walks, "the change was not walked");
            walks = cache.walks;
        };
        expect(&mut cache, &["follower_fox", "follower_owl"]);

        png(&root.join("pets/a/b/c/d/follower_mole.png"), 5);
        expect(
            &mut cache,
            &["follower_fox", "follower_owl", "follower_mole"],
        );
        fs::remove_file(root.join("pets/a/b/c/d/follower_mole.png")).unwrap();
        expect(&mut cache, &["follower_fox", "follower_owl"]);
        fs::rename(
            root.join("pets/follower_owl.png"),
            root.join("pets/follower_bat.png"),
        )
        .unwrap();
        expect(&mut cache, &["follower_fox", "follower_bat"]);
        fs::create_dir_all(root.join("pets/art")).unwrap();
        fs::rename(
            root.join("pets/follower_bat.png"),
            root.join("pets/art/follower_bat.png"),
        )
        .unwrap();
        expect(&mut cache, &["follower_fox"]);

        // A rewrite in place changes no folder.
        png(&root.join("pets/follower_cat.png"), 10);
        expect(&mut cache, &["follower_fox", "follower_cat"]);
        png(&root.join("pets/follower_cat.png"), 30);
        expect(&mut cache, &["follower_cat", "follower_fox"]);
        fs::write(root.join("pets/follower_fox.json"), "{}").unwrap();
        expect(&mut cache, &["follower_fox", "follower_cat"]);

        // The folder swapped for another of the same name.
        fs::rename(root.join("pets"), root.join("old")).unwrap();
        png(&root.join("pets/follower_elk.png"), 1);
        expect(
            &mut cache,
            &["follower_fox", "follower_cat", "follower_elk"],
        );
        fs::remove_dir_all(root.join("old")).unwrap();
        expect(&mut cache, &["follower_elk"]);

        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt;
            // A file link is listed while its target is a file, and not once it is gone,
            // though no folder the walk lists changes: the target is outside the project.
            let store = tempfile::tempdir().unwrap();
            png(&store.path().join("doe.png"), 1);
            std::os::unix::fs::symlink(
                store.path().join("doe.png"),
                root.join("pets/follower_doe.png"),
            )
            .unwrap();
            expect(&mut cache, &["follower_doe", "follower_elk"]);
            fs::remove_file(store.path().join("doe.png")).unwrap();
            expect(&mut cache, &["follower_elk"]);
            fs::remove_file(root.join("pets/follower_doe.png")).unwrap();
            expect(&mut cache, &["follower_elk"]);

            // A sheet beside a follower counts while the file it links to is there.
            png(&root.join("pets/follower_ant.png"), 0);
            expect(&mut cache, &["follower_elk", "follower_ant"]);
            fs::write(store.path().join("ant.json"), "{}").unwrap();
            std::os::unix::fs::symlink(
                store.path().join("ant.json"),
                root.join("pets/follower_ant.json"),
            )
            .unwrap();
            expect(&mut cache, &["follower_ant", "follower_elk"]);
            fs::remove_file(store.path().join("ant.json")).unwrap();
            expect(&mut cache, &["follower_elk", "follower_ant"]);
            fs::remove_file(root.join("pets/follower_ant.json")).unwrap();
            fs::remove_file(root.join("pets/follower_ant.png")).unwrap();
            expect(&mut cache, &["follower_elk"]);

            let outside = tempfile::tempdir().unwrap();
            png(&outside.path().join("follower_ghost.png"), 1);
            std::os::unix::fs::symlink(outside.path(), root.join("pets/linked")).unwrap();
            expect(&mut cache, &["follower_elk"]);

            // A folder that cannot be listed hides its followers, and they return with it.
            let pets = root.join("pets");
            fs::set_permissions(&pets, fs::Permissions::from_mode(0o000)).unwrap();
            let locked = fs::read_dir(&pets).is_err();
            if locked {
                expect(&mut cache, &[]);
            }
            fs::set_permissions(&pets, fs::Permissions::from_mode(0o755)).unwrap();
            if locked {
                expect(&mut cache, &["follower_elk"]);
            }
        }

        let other = tempfile::tempdir().unwrap();
        png(&other.path().join("follower_yak.png"), 1);
        cache.begin_frame();
        assert_eq!(cache.get(other.path()), ["follower_yak"]);
        assert_eq!(next_frame(&mut cache, root), ["follower_elk"]);
    }

    /// A folder whose listing failed once is listed again at the next frame, though nothing
    /// on disk changed: the failure is never kept as an empty folder. A walk that listed
    /// everything is kept, through a later failure too.
    #[test]
    fn a_folder_that_failed_to_list_is_listed_again() {
        let dir = tempfile::tempdir().unwrap();
        png(&dir.path().join("pets/follower_fox.png"), 4);
        for failing in [dir.path().to_path_buf(), dir.path().join("pets")] {
            let mut cache = settled_cache();
            FAIL_LISTING.with(|fail| *fail.borrow_mut() = Some(failing.clone()));
            assert!(next_frame(&mut cache, dir.path()).is_empty());
            FAIL_LISTING.with(|fail| *fail.borrow_mut() = None);
            assert_eq!(next_frame(&mut cache, dir.path()), ["follower_fox"]);
            assert_eq!(cache.walks, 2);
            FAIL_LISTING.with(|fail| *fail.borrow_mut() = Some(failing));
            cache.begin_frame();
            assert_eq!(cache.get(dir.path()), ["follower_fox"]);
            assert_eq!(cache.walks, 2, "a complete walk is kept");
            FAIL_LISTING.with(|fail| *fail.borrow_mut() = None);
        }
    }

    /// A project changed within the settle window is walked again each frame, since its
    /// stamps could miss a second change made within their resolution.
    #[test]
    fn a_project_changed_just_now_is_walked_every_frame() {
        let dir = tempfile::tempdir().unwrap();
        png(&dir.path().join("pets/follower_fox.png"), 4);
        let mut cache = FollowerStems::default();
        next_frame(&mut cache, dir.path());
        next_frame(&mut cache, dir.path());
        assert_eq!(cache.walks, 2);
        cache.ahead = Duration::from_secs(60);
        next_frame(&mut cache, dir.path());
        next_frame(&mut cache, dir.path());
        assert_eq!(cache.walks, 3);
    }
}
