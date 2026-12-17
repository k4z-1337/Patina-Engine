//! Route preconditions use the very same authored grid and search as nav_path.
use super::{
    navigation::{self, Request, Routes},
    problem,
};
use crate::session::{ToolResult, failure};
use engine_nav::SearchStatus;
use engine_scene::SceneDocument;
use serde_json::{Value, json};

const MAX_ROUTES: u32 = 8;

pub(super) fn schema() -> Value {
    json!({"type":"array","minItems":1,"maxItems":MAX_ROUTES,"items":crate::schema::nav_request()})
}

pub(super) fn inspect(
    doc: &SceneDocument,
    list: &[Request],
    issues: &mut Vec<Value>,
) -> ToolResult {
    if list.is_empty() || super::count(list.len()) > u64::from(MAX_ROUTES) {
        return Err(failure(
            "invalid_arguments",
            "Supply one to eight routes.",
            "routes",
            "Split longer journeys into separate checks.",
        ));
    }
    for (i, query) in (0u32..).zip(list) {
        if query
            .max_expansions
            .is_some_and(|m| !(1..=navigation::MAX_EXPANSIONS).contains(&m))
        {
            return Err(failure(
                "invalid_arguments",
                "Invalid route budget.",
                &format!("routes/{i}/max_expansions"),
                "Supply 1 to 8192 expansions or omit max_expansions.",
            ));
        }
    }
    let routes = match Routes::new(doc) {
        Ok(routes) => routes,
        Err(reason) => {
            let code = if doc.properties.contains_key("navigation") {
                "journey.invalid_navigation"
            } else {
                "journey.navigation_missing"
            };
            issues.push(problem(
                code,
                "scene/properties/navigation",
                "The navigation grid could not be built.",
                json!("a valid navigation property"),
                json!(reason),
                "Check the layer names, bounds and links. Set navigation with scene.property.set.",
                json!({"tool":"scene_properties","arguments":{}}),
            ));
            return Ok(json!(
                list.iter()
                    .map(|q| json!({"from":q.from,"to":q.to,"status":"unavailable","expansions":0}))
                    .collect::<Vec<_>>()
            ));
        }
    };
    let mut rows = Vec::with_capacity(list.len());
    let mut remaining = routes.limit();
    for (i, query) in (0u32..).zip(list) {
        let requested = u32::from(query.max_expansions.unwrap_or(1024));
        let granted = requested.min(remaining);
        let (status, expansions) = if granted == 0 {
            (SearchStatus::Pending, 0)
        } else {
            routes.search(query, granted)
        };
        remaining = remaining.checked_sub(expansions).ok_or_else(|| {
            failure(
                "invalid_budget",
                "Route search exceeded its expansion quota.",
                "routes",
                "Retry with a single route.",
            )
        })?;
        let mut row = json!({"from":query.from,"to":query.to,"requested":requested,"granted":granted,"expansions":expansions});
        match status {
            SearchStatus::Found(path) => {
                row["status"] = json!("found");
                row["cost"] = json!(path.cost.to_string());
            }
            SearchStatus::NoPath => {
                row["status"] = json!("no_path");
                issues.push(problem(
                    "journey.unreachable_goal",
                    &format!("routes/{i}/to"),
                    "No path connects these cells on the authored grid.",
                    json!("found"),
                    row.clone(),
                    "Inspect blocked cells, one-way links and traversal clearance. Repair the route or choose a reachable goal.",
                    json!({"tool":"scene_properties","arguments":{}}),
                ));
            }
            SearchStatus::Pending => {
                row["status"] = json!("budget_exhausted");
                issues.push(problem(
                    "journey.reachability_inconclusive",
                    &format!("routes/{i}/max_expansions"),
                    "The bounded search did not decide this route.",
                    json!("completed search"),
                    row.clone(),
                    "Check this route separately with the maximum allowed expansions. If needed, split it at a known waypoint.",
                    json!({"tool":"nav_path","arguments":{"from":query.from,"to":query.to,"max_expansions":routes.limit()}}),
                ));
            }
        }
        rows.push(row);
    }
    Ok(Value::Array(rows))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn all_routes_share_the_synchronous_work_limit() {
        let mut doc = SceneDocument::new_template("Long corridor", 8);
        doc.properties
            .insert("navigation".into(), json!({"min":[0,0],"max":[9000,0]}));
        let list: Vec<Request> = serde_json::from_value(json!([
            {"from":[0,0],"to":[9000,0],"max_expansions":8192},
            {"from":[0,0],"to":[1,0]}
        ]))
        .unwrap();
        let mut issues = Vec::new();
        let rows = inspect(&doc, &list, &mut issues).unwrap();
        assert_eq!(rows[0]["expansions"], 8192);
        assert_eq!(rows[1]["granted"], 0);
        assert_eq!(rows[1]["expansions"], 0);
        assert_eq!(rows[1]["status"], "budget_exhausted");
        assert_eq!(issues.len(), 2);
        assert_eq!(
            inspect(&doc, &list[1..], &mut Vec::new()).unwrap()[0]["status"],
            "found"
        );
    }
}
