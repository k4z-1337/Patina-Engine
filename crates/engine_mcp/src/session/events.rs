//! One host-wide polling window. The first snapshot starts the cursor. The
//! active history is authoritative until a document switch, including Studio
//! edits made between lends. No per-client state or document copies.
use super::{Session, ToolResult, arguments, decimal, failure};
use engine_scene::UndoStack;
use serde::Deserialize;
use serde_json::{Value, json};
use std::collections::VecDeque;

const WINDOW: usize = 16;

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Poll {
    epoch: String,
    since: String,
}

impl Poll {
    fn parse(args: Value) -> Result<Option<(String, u64)>, Value> {
        if args.as_object().is_some_and(serde_json::Map::is_empty) {
            return Ok(None);
        }
        if !args.is_object() || args.get("epoch").is_some() != args.get("since").is_some() {
            let mut error = failure(
                "invalid_arguments",
                "An event poll needs both epoch and since",
                "arguments",
                "Call session_info with {} first, then pass events.epoch and events.cursor together.",
            );
            error["expected"] = json!("an empty object or both epoch and since");
            error["actual"] = json!("incomplete event poll");
            return Err(error);
        }
        let Self { epoch, since } = arguments(args)?;
        if epoch.len() != 32
            || !epoch
                .bytes()
                .all(|b| b.is_ascii_digit() || (b'a'..=b'f').contains(&b))
        {
            return Err(failure(
                "invalid_arguments",
                "Expected a 32-character lowercase hex epoch",
                "epoch",
                "Pass events.epoch and events.cursor from the same session_info response.",
            ));
        }
        Ok(Some((epoch, decimal(&since, "since")?)))
    }
}

pub(super) struct Feed {
    epoch: String,
    cursor: u64,
    observed: u64,
    rows: VecDeque<Value>,
}

impl Feed {
    /// Both an MCP poll and Studio's view read the same ring. Between lends
    /// Studio supplies the actual hosted history, not the session placeholder.
    fn refresh<'a>(slot: &'a mut Option<Self>, history: &UndoStack) -> Result<&'a Self, Value> {
        let current = slot.take().and_then(|mut feed| {
            feed.collect(history)?;
            Some(feed)
        });
        Ok(slot.insert(match current {
            Some(feed) => feed,
            None => Self::start(history.revision())?,
        }))
    }

    fn start(revision: u64) -> Result<Self, Value> {
        let mut bytes = [0; 16];
        getrandom::getrandom(&mut bytes).map_err(|_| {
            failure(
                "event_epoch_unavailable",
                "Could not allocate the session event epoch",
                "events.epoch",
                "Check the operating system random source and retry.",
            )
        })?;
        Ok(Self {
            epoch: format!("{:032x}", u128::from_le_bytes(bytes)),
            cursor: 0,
            observed: revision,
            rows: VecDeque::with_capacity(WINDOW),
        })
    }

    fn push(&mut self, revision: u64, mut row: Value) -> Option<()> {
        self.cursor = self.cursor.checked_add(1)?;
        row["cursor"] = json!(self.cursor.to_string());
        row["revision"] = json!(revision.to_string());
        if self.rows.len() == WINDOW {
            self.rows.pop_front();
        }
        self.rows.push_back(row);
        self.observed = revision;
        Some(())
    }

    // Within a binding each successful edit/undo/redo increments the revision
    // once. Merged gesture frames share an entry but each has its own revision.
    // Only expand the retained suffix, even after a very long gesture.
    pub(super) fn collect(&mut self, history: &UndoStack) -> Option<()> {
        let latest = history.revision();
        if self.observed == latest {
            return Some(());
        }
        let window = u64::try_from(WINDOW).expect("fixed event window");
        let skip = latest.checked_sub(self.observed)?.saturating_sub(window);
        if skip > 0 {
            self.cursor = self.cursor.checked_add(skip)?;
            self.observed = latest - window;
            self.rows.clear();
        }
        for change in history.log().rev().take(WINDOW).rev() {
            if change.revision <= self.observed {
                continue;
            }
            let first = self.observed.checked_add(1)?;
            if first < change.first_revision || change.revision > latest {
                return None; // An unaccounted discontinuity needs a new epoch.
            }
            for revision in first..=change.revision {
                self.push(
                    revision,
                    json!({
                        "kind":change.kind.as_str(), "actor":change.actor.as_deref(),
                        "entry":change.entry.to_string()
                    }),
                )?;
            }
        }
        (self.observed == latest).then_some(())
    }

    pub(super) fn switched(&mut self, actor: &str, scene: &str, revision: u64) -> Option<()> {
        // The incoming tab may have an existing log and a rebound revision.
        // Jump over its past without manufacturing edits or cursor gaps.
        self.push(
            revision,
            json!({"kind":"document.open","actor":actor,"scene":scene}),
        )
    }

    fn page(&self, poll: Option<(String, u64)>) -> Value {
        let (count, gap) = match poll {
            None => (0, None),
            Some((epoch, _)) if epoch != self.epoch => (0, Some("epoch_changed")),
            Some((_, since)) if since > self.cursor => (0, Some("ahead")),
            Some((_, since)) => match usize::try_from(self.cursor - since) {
                Ok(n) if n <= self.rows.len() => (n, None),
                _ => (self.rows.len(), Some("truncated")),
            },
        };
        let entries: Vec<_> = self.rows.iter().skip(self.rows.len() - count).collect();
        json!({"epoch":self.epoch,"cursor":self.cursor.to_string(),"gap":gap,"entries":entries})
    }
}

impl Session {
    pub(super) fn poll_events(&mut self, args: Value) -> ToolResult {
        let poll = Poll::parse(args)?;
        Ok(Feed::refresh(&mut self.events, &self.history)?.page(poll))
    }

    pub(crate) fn event_window(
        &mut self,
        history: &UndoStack,
    ) -> Result<crate::embed::EventWindow<'_>, Value> {
        let feed = Feed::refresh(&mut self.events, history)?;
        Ok(crate::embed::EventWindow {
            epoch: &feed.epoch,
            entries: &feed.rows,
            truncated: feed.cursor > u64::try_from(feed.rows.len()).expect("bounded event window"),
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn event_cursor_bounds_retention_output_and_handles_exhaustion() {
        let mut feed = Feed::start(0).unwrap();
        let epoch = feed.epoch.clone();
        // Long valid paths containing quotes and escaped actor characters exercise
        // JSON expansion. The feed stores neither the project root nor map data.
        let actor = engine_scene::actor::stdio(&"\u{0001}".repeat(100));
        let scene = format!("{}.scene.json", "\"".repeat(1013));
        engine_scene::project_path::validate_rel(&scene).unwrap();
        for revision in 1..=65 {
            feed.switched(&actor, &scene, revision).unwrap();
            assert!(feed.rows.len() <= WINDOW);
        }
        let full = feed.page(Some((epoch.clone(), 49)));
        assert_eq!(full["gap"], Value::Null);
        assert_eq!(full["entries"].as_array().unwrap().len(), WINDOW);
        assert_eq!(full["entries"][0]["cursor"], "50");
        assert!(serde_json::to_vec(&full).unwrap().len() < 48 * 1024);
        assert_eq!(feed.page(Some((epoch, 48)))["gap"], "truncated");
        feed.cursor = u64::MAX;
        assert!(feed.switched("studio", "map.scene.json", 66).is_none());
        assert_eq!(feed.cursor, u64::MAX);
    }
}
