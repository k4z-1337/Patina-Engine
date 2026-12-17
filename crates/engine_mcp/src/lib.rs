//! Local stdio host for project-defined scene components. Register game descriptors in the same
//! `ComponentRegistry` as Studio, then pass that registry to `serve_scene`.
#![forbid(unsafe_code)]
#![cfg(not(target_family = "wasm"))]

mod accessibility;
mod ai;
mod animator;
mod debugger;
mod destruction;
mod discovery;
pub mod embed;
mod material;
mod navigation;
mod net;
mod playtest;
mod prefab;
mod progress;
mod project;
mod protocol;
mod schema;
mod script;
mod session;
mod shared;
mod sound_loop;
mod sprite;
mod timeline;
mod upgrade;
mod validate;

pub use playtest::{content_digest, journey_build_id};
pub use shared::{attach as attach_shared, bridge, host_session};

use engine_scene::ComponentRegistry;
use std::{
    error::Error,
    io::{BufRead, Write},
    path::Path,
};

/// Serve one owner-selected scene until the client closes its input. Each call owns its
/// history, permission grant and revision counter. A write session holds the project's writer lock.
pub fn serve_scene(
    project: &Path,
    scene: &Path,
    writable: bool,
    registry: ComponentRegistry,
    input: impl BufRead,
    output: impl Write,
) -> Result<(), Box<dyn Error>> {
    serve_with_permissions(
        project,
        scene,
        Permissions {
            write: writable,
            execute: false,
        },
        registry,
        input,
        output,
    )
}

/// Separate owner grants for persistent document edits and isolated registered test runs.
#[derive(Default, Clone, Copy)]
pub struct Permissions {
    pub write: bool,
    pub execute: bool,
}

pub fn serve_with_permissions(
    project: &Path,
    scene: &Path,
    permissions: Permissions,
    registry: ComponentRegistry,
    input: impl BufRead,
    output: impl Write,
) -> Result<(), Box<dyn Error>> {
    serve_documents(project, scene, None, permissions, registry, input, output)
}

/// Optionally open an exported progress archive beside the scene. Each document has its own
/// revision and uses the same UndoStack implementation as the Studio brush and Inspector.
pub fn serve_documents(
    project: &Path,
    scene: &Path,
    archive: Option<&Path>,
    permissions: Permissions,
    registry: ComponentRegistry,
    input: impl BufRead,
    output: impl Write,
) -> Result<(), Box<dyn Error>> {
    serve_project(
        project,
        Some(scene),
        archive,
        permissions,
        registry,
        input,
        output,
    )
}

/// Serve an existing scene or start a project creation session in the selected directory.
pub fn serve_project(
    project: &Path,
    scene: Option<&Path>,
    archive: Option<&Path>,
    permissions: Permissions,
    registry: ComponentRegistry,
    input: impl BufRead,
    output: impl Write,
) -> Result<(), Box<dyn Error>> {
    let session = project::Host::open(project, scene, archive, permissions, registry)?;
    protocol::serve(session, input, output)?;
    Ok(())
}

/// Run a JSON array of the same named MCP tool calls from a shell or build script.
/// Each operation has its normal history and persistence semantics in one session.
pub fn run_batch(
    project: &Path,
    scene: &Path,
    permissions: Permissions,
    input: impl std::io::Read,
    out: impl Write,
) -> Result<(), Box<dyn Error>> {
    run_project_batch(project, Some(scene), permissions, input, out)
}

/// Run the same cold-start and scene tools available over standard MCP.
pub fn run_project_batch(
    project: &Path,
    scene: Option<&Path>,
    permissions: Permissions,
    input: impl std::io::Read,
    mut out: impl Write,
) -> Result<(), Box<dyn Error>> {
    #[derive(serde::Deserialize)]
    #[serde(deny_unknown_fields)]
    struct Call {
        name: String,
        arguments: serde_json::Value,
    }
    let mut bytes = Vec::new();
    std::io::Read::read_to_end(&mut input.take((1 << 20) + 1), &mut bytes)?;
    if bytes.len() > 1 << 20 {
        return Err("command file exceeds 1 MiB".into());
    }
    let calls: Vec<Call> = serde_json::from_slice(&bytes)?;
    if calls.is_empty() || calls.len() > 256 {
        return Err("provide 1..256 tool calls".into());
    }
    let mut session = project::Host::open(
        project,
        scene,
        None,
        permissions,
        ComponentRegistry::with_engine_defaults(),
    )?;
    let mut results = Vec::new();
    for (i, call) in calls.into_iter().enumerate() {
        let tools = session.tools();
        let (name, access) = tools
            .iter()
            .find(|t| t.name == call.name)
            .map(|t| (t.name, t.access))
            .ok_or_else(|| format!("unknown tool {}", call.name))?;
        results.push(
            session
                .call(name, access, call.arguments)
                .map_err(|e| format!("command {} ({}): {e}", i + 1, name))?,
        );
    }
    serde_json::to_writer(&mut out, &results)?;
    writeln!(&mut out)?;
    Ok(())
}
