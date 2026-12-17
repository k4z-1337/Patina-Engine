//! Bounded, read-only route query over the same authored grid used by games.
use crate::session::ToolResult;
use engine_nav::{Cell, NavGrid, NavQuery, Search, SearchStatus, Traversal};
use engine_scene::{SceneDocument, navigation::SceneNav};
use serde::Deserialize;
use serde_json::{Value, json};

pub(crate) const MAX_EXPANSIONS: u16 = 8192;
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
pub(crate) struct Request {
    pub(crate) from: Cell,
    pub(crate) to: Cell,
    pub(crate) max_expansions: Option<u16>,
}

/// A validation request can check several routes against one immutable
/// scene. Bake it once and share the synchronous work budget across queries.
pub(crate) struct Routes {
    grid: NavGrid,
    traversal: Traversal,
}

impl Routes {
    pub(crate) fn new(doc: &SceneDocument) -> Result<Self, String> {
        let source = SceneNav::from_document(doc)?;
        Ok(Self {
            grid: source.build()?,
            traversal: source.traversal().clone(),
        })
    }

    pub(crate) fn limit(&self) -> u32 {
        // A clearance chunk can sample (16 + 2r)^2 cells. With u8 radius,
        // 16 <= halo <= 526, so its square and this quotient fit in u32.
        const MAX_SAMPLES: u32 = 16 * 1024 * 1024;
        let halo = 16 + 2 * u32::from(self.traversal.radius);
        u32::from(MAX_EXPANSIONS).min(MAX_SAMPLES / (halo * halo))
    }

    pub(crate) fn search(&self, query: &Request, max: u32) -> (SearchStatus, u32) {
        let mut search = Search::new(
            &self.grid,
            NavQuery {
                start: query.from,
                goal: query.to,
                traversal: self.traversal.clone(),
            },
        );
        (search.advance(&self.grid, max), search.last_expansions())
    }
}

pub(crate) fn path(doc: &SceneDocument, args: Value) -> ToolResult {
    let err = |code: &str, message: String, path: &str, hint: &str| json!({"code":code,"message":message,"path":path,"hint":hint});
    let query: Request = serde_json::from_value(args).map_err(|e| {
        err(
            "invalid_arguments",
            e.to_string(),
            "arguments",
            "Supply signed [x,y] cells for from and to.",
        )
    })?;
    let max = query.max_expansions.unwrap_or(1024);
    if !(1..=MAX_EXPANSIONS).contains(&max) {
        return Err(err(
            "invalid_budget",
            format!("max_expansions must be in 1..={MAX_EXPANSIONS}"),
            "max_expansions",
            "Use a smaller bounded request.",
        ));
    }
    let bad_source = |message| {
        err(
            "invalid_navigation",
            message,
            "scene.properties.navigation",
            "Inspect scene_properties and its layer names, bounds and links.",
        )
    };
    let routes = Routes::new(doc).map_err(bad_source)?;
    if u32::from(max) > routes.limit() {
        return Err(err(
            "invalid_budget",
            "clearance radius and work budget exceed the synchronous query limit".into(),
            "max_expansions",
            "Retry with fewer expansions or a smaller authored agent radius.",
        ));
    }
    let (status, expansions) = routes.search(&query, u32::from(max));
    let mut response = match status {
        SearchStatus::Found(path) => {
            json!({"status":"found","cost":path.cost.to_string(),"steps":path.steps})
        }
        SearchStatus::NoPath => json!({"status":"no_path"}),
        SearchStatus::Pending => json!({"status":"budget_exhausted"}),
    };
    response["expansions"] = json!(expansions);
    Ok(response)
}
