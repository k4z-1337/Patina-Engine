//! Export a saved authoring scene and its verified source dependencies for Web, Linux,
//! Windows, or macOS. Native desktop targets build on their matching host OS; Web builds
//! from any OS.
mod issue;
mod projection;
pub use projection::{check_projection, check_space};
pub(crate) mod tile_filters;
use super::{SpriteDocument, files};
pub use issue::{ExportFieldRefusal, ExportIssue};
use tile_filters::TileFilters;
type ExportResult<T> = Result<T, Box<ExportIssue>>;
use engine_core::digest::sha256_hex;
use engine_scene::{
    ComponentRegistry, PrefabRegistry, SceneDocument,
    sprite_source::{COMPONENT, SpriteSource, TILE_COMPONENT, TileSource, native},
};
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};
use std::{
    collections::{BTreeMap, BTreeSet},
    fs,
    path::{Path, PathBuf},
};

/// The web player's shell, besides its script and module (`<player>.js`, `<player>_bg.wasm`).
const WEB_SHELL: &[&str] = &[
    "index.html",
    "icon-192.png",
    "icon-512.png",
    "manifest.webmanifest",
];
/// The player for scenes without destructibles, rigid bodies or hinge joints: it carries
/// neither the physics solver nor destruction.
const PLAYER: &str = "authored_scene";
/// The player built with the 2D dynamics solver, used only for scenes with authored rigid
/// bodies or hinge joints and no destructibles, so no other export carries the solver.
const DYNAMICS_PLAYER: &str = "authored_scene_dynamics";
/// The player built with 2D destruction (and the solver it stands in), used only for scenes
/// with `engine.destructible`, so every other export carries no destruction code.
const DESTRUCTION_PLAYER: &str = "authored_scene_destruction";
const DESTRUCTIBLE: &str = "engine.destructible";
/// The authored rigid body and hinge joint components, which the solver steps.
const DYNAMICS: [&str; 2] = ["engine.rigid_body_2d", "engine.joint_2d"];
/// The features each player is built with.
const PLAYER_FEATURES: &str = "scene aseprite-native sprite-import input tilemap animator script text materials accessibility";

/// Which player a scene needs, from what it carries.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
struct Needs {
    /// Entities with `engine.destructible`.
    destructibles: u32,
    /// Entities with an authored rigid body or hinge joint.
    dynamics: u32,
}

/// The players: plain, built with dynamics, and built with destruction (which steps authored
/// bodies too, in the same solver).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Player {
    Plain,
    Dynamics,
    Destruction,
}

impl Player {
    /// The player a scene with these `needs` exports with.
    const fn for_needs(needs: Needs) -> Self {
        if needs.destructibles > 0 {
            Self::Destruction
        } else if needs.dynamics > 0 {
            Self::Dynamics
        } else {
            Self::Plain
        }
    }

    const fn name(self) -> &'static str {
        match self {
            Self::Plain => PLAYER,
            Self::Dynamics => DYNAMICS_PLAYER,
            Self::Destruction => DESTRUCTION_PLAYER,
        }
    }

    /// The environment variables that point export at this player's web and native builds.
    const fn env(self) -> (&'static str, &'static str) {
        match self {
            Self::Plain => ("PATINA_WEB_PLAYER", "PATINA_NATIVE_PLAYER"),
            Self::Dynamics => (
                "PATINA_WEB_PLAYER_DYNAMICS",
                "PATINA_NATIVE_PLAYER_DYNAMICS",
            ),
            Self::Destruction => (
                "PATINA_WEB_PLAYER_DESTRUCTION",
                "PATINA_NATIVE_PLAYER_DESTRUCTION",
            ),
        }
    }

    /// Where the SDK installs this player's web build and native binary.
    const fn installed(self) -> (&'static str, &'static str) {
        match self {
            Self::Plain => ("player", "patina-player"),
            Self::Dynamics => ("player-dynamics", "patina-player-dynamics"),
            Self::Destruction => ("player-destruction", "patina-player-destruction"),
        }
    }

    /// The engine feature this player adds to [`PLAYER_FEATURES`].
    const fn feature(self) -> &'static str {
        match self {
            Self::Plain => "",
            Self::Dynamics => " dynamic-physics",
            Self::Destruction => " destruction-2d",
        }
    }
}

/// The player a scene with `needs` exports with.
const fn player_name(needs: Needs) -> &'static str {
    Player::for_needs(needs).name()
}

/// The web player's files for `player`.
fn web_shell(player: &str) -> Vec<String> {
    let mut names: Vec<String> = WEB_SHELL.iter().map(|&n| n.to_owned()).collect();
    names.insert(1, format!("{player}.js"));
    names.insert(2, format!("{player}_bg.wasm"));
    names
}
const MAX_EXPORT_BYTES: u64 = 768 << 20;
const MAX_NATIVE_PLAYER_BYTES: u64 = 512 << 20;
const MAX_ASSET_FILE_BYTES: u64 = 64 << 20;
const MAX_SCENE_JSON_BYTES: u64 = 8 << 20;
/// Largest `.material.json` definition export reads.
const MAX_MATERIAL_BYTES: u64 = 64 << 10;

/// Target platform selectable in Studio's unified Export menu and MCP `scene_export`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ExportTarget {
    Web,
    Linux,
    Windows,
    #[serde(rename = "macos")]
    MacOs,
}

impl ExportTarget {
    pub const ALL: [Self; 4] = [Self::Web, Self::Windows, Self::MacOs, Self::Linux];

    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Web => "web",
            Self::Linux => "linux",
            Self::Windows => "windows",
            Self::MacOs => "macos",
        }
    }

    pub const fn label(self) -> &'static str {
        match self {
            Self::Web => "Web (WebGPU / WebGL2)",
            Self::Linux => "Linux (desktop build)",
            Self::Windows => "Windows (desktop build)",
            Self::MacOs => "macOS (app bundle)",
        }
    }

    /// True when the current host OS can produce a verified build for this target.
    pub const fn host_supported(self) -> bool {
        match self {
            Self::Web => true,
            Self::Linux => cfg!(target_os = "linux"),
            Self::Windows => cfg!(target_os = "windows"),
            Self::MacOs => cfg!(target_os = "macos"),
        }
    }

    /// Honest host-OS explanation when a desktop target cannot be built on this OS.
    pub const fn unavailable_reason(self) -> Option<&'static str> {
        if self.host_supported() {
            return None;
        }
        match self {
            Self::Web => None,
            Self::Linux => Some("Build this target on Linux."),
            Self::Windows => Some("Build this target on Windows."),
            Self::MacOs => Some("Build this target on macOS."),
        }
    }

    /// Native target matching the current host OS, if desktop.
    pub const fn host_desktop() -> Option<Self> {
        if cfg!(target_os = "linux") {
            Some(Self::Linux)
        } else if cfg!(target_os = "windows") {
            Some(Self::Windows)
        } else if cfg!(target_os = "macos") {
            Some(Self::MacOs)
        } else {
            None
        }
    }
}

/// Host capability record for one export target, shared by Studio and MCP `scene_export_targets`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
pub struct ExportTargetInfo {
    pub target: ExportTarget,
    pub label: &'static str,
    pub available: bool,
    pub reason: Option<&'static str>,
}

/// Report all four export targets and whether each can be built on this host OS.
pub fn available_targets() -> [ExportTargetInfo; 4] {
    ExportTarget::ALL.map(|target| ExportTargetInfo {
        target,
        label: target.label(),
        available: target.host_supported(),
        reason: target.unavailable_reason(),
    })
}

/// Locate the bundled Web player template directory (`authored_scene_bg.wasm` and shell).
pub fn player_template() -> Result<PathBuf, String> {
    web_player(Player::Plain)
}

/// Locate `player`'s Web build. `PATINA_WEB_PLAYER` (`_DYNAMICS`, `_DESTRUCTION`) overrides
/// the search.
fn web_player(player: Player) -> Result<PathBuf, String> {
    let (name, (env, _), (installed, _)) = (player.name(), player.env(), player.installed());
    if let Some(p) = std::env::var_os(env) {
        return Ok(PathBuf::from(p));
    }
    let exe = std::env::current_exe().map_err(|e| e.to_string())?;
    let built = format!("web-dist/{name}");
    for dir in exe.ancestors().skip(1).take(5) {
        for sub in [installed, built.as_str()] {
            let candidate = dir.join(sub);
            if candidate.join(format!("{name}_bg.wasm")).is_file() {
                return Ok(candidate);
            }
        }
    }
    Err(format!(
        "Install the Patina SDK web player or build it with patina-build web-build --example {name}."
    ))
}

/// Locate the bundled native player executable for the current host OS.
pub fn native_player_template() -> Result<PathBuf, String> {
    native_player(Player::Plain)
}

/// Locate `player`'s native build. `PATINA_NATIVE_PLAYER` (`_DYNAMICS`, `_DESTRUCTION`)
/// overrides the search.
fn native_player(player: Player) -> Result<PathBuf, String> {
    let (name, (_, env), (_, installed)) = (player.name(), player.env(), player.installed());
    let features = format!("{PLAYER_FEATURES}{}", player.feature());
    if let Some(p) = std::env::var_os(env) {
        let path = PathBuf::from(p);
        if path.is_file() {
            return Ok(path);
        }
        return Err(format!(
            "{env} does not point to an executable: {}",
            path.display()
        ));
    }
    let suffix = if cfg!(target_os = "windows") {
        ".exe"
    } else {
        ""
    };
    let installed = format!("player/{installed}{suffix}");
    let example = format!("examples/{name}{suffix}");
    let release_example = format!("release/examples/{name}{suffix}");
    let debug_example = format!("debug/examples/{name}{suffix}");
    let exe = std::env::current_exe().map_err(|e| e.to_string())?;
    for dir in exe.ancestors().skip(1).take(5) {
        for sub in [
            installed.as_str(),
            release_example.as_str(),
            example.as_str(),
            debug_example.as_str(),
        ] {
            let candidate = dir.join(sub);
            if candidate.is_file() {
                return Ok(candidate);
            }
        }
    }
    Err(format!(
        "Install the Patina SDK native player or build it with: cargo build -p engine --example {name} --features \"{features}\" --release"
    ))
}

/// Resolve the player template path for `target` after verifying host-OS support.
pub fn template_for(target: ExportTarget) -> Result<PathBuf, String> {
    player_for(target, Player::Plain)
}

fn player_for(target: ExportTarget, player: Player) -> Result<PathBuf, String> {
    if let Some(reason) = target.unavailable_reason() {
        return Err(reason.into());
    }
    match target {
        ExportTarget::Web => web_player(player),
        ExportTarget::Linux | ExportTarget::Windows | ExportTarget::MacOs => native_player(player),
    }
}

/// Resolve the player for exporting `doc` to `target` ([`player_for_scene`]).
pub fn template_for_scene(
    target: ExportTarget,
    doc: &SceneDocument,
    registry: &ComponentRegistry,
    prefabs: &PrefabRegistry,
) -> Result<PathBuf, String> {
    player_for(target, Player::for_needs(needs(doc, registry, prefabs)))
}

/// The player [`template_for_scene`] picks for `doc`, prefabs resolved:
/// `authored_scene_destruction` when any entity is destructible, `authored_scene_dynamics` when
/// any other has an authored rigid body or hinge joint, `authored_scene` otherwise.
#[must_use]
pub fn player_for_scene(
    doc: &SceneDocument,
    registry: &ComponentRegistry,
    prefabs: &PrefabRegistry,
) -> &'static str {
    player_name(needs(doc, registry, prefabs))
}

/// What `doc`'s entities, prefabs resolved, need of the player.
fn needs(doc: &SceneDocument, registry: &ComponentRegistry, prefabs: &PrefabRegistry) -> Needs {
    let mut needs = Needs::default();
    for components in doc
        .entities
        .values()
        .filter_map(|r| r.resolve_components(registry, prefabs).ok())
    {
        if components.contains_key(DESTRUCTIBLE) {
            needs.destructibles = needs.destructibles.saturating_add(1);
        }
        if DYNAMICS.iter().any(|c| components.contains_key(*c)) {
            needs.dynamics = needs.dynamics.saturating_add(1);
        }
    }
    needs
}

/// Refuse a destructible the exported game could not stand, with the first error Studio's
/// inspector, Play and MCP's `debug_session` report for it (`engine_scene::destruction`'s
/// `cooked`, which the game runs too), so a scene never exports with a destructible that
/// stays unrun. A destructible standing from a cooked structure file returns that file's
/// path and bytes, which the game carries: read with export's own project-confined reader
/// (no symlinks) and checked again exactly as the game will read them. Judged in the world
/// the game stands it in, after the destructibles before it (`standing`, which one that
/// stands adds to); export checks destructibles in scene ID order, as the game stands them.
#[cfg(feature = "destruction")]
fn check_destructible(
    root: &Path,
    id: u64,
    value: &serde_json::Value,
    components: &BTreeMap<String, serde_json::Value>,
    standing: &mut Standing,
) -> ExportResult<Option<(String, Vec<u8>)>> {
    use engine_scene::destruction::{
        Destructible, Finding, MAX_STRUCTURE_BYTES, StructureFiles, cooked, cooked_from,
    };
    if !destructible_has_place(components) {
        let f = engine_scene::destruction::no_place(id);
        return Err(ExportIssue::new(f.code, f.path, format!(
            "Scene entity {id} is destructible but has no engine.transform, so it has nowhere to stand. Give it a position."
        ), f.hint).with_owner(id, DESTRUCTIBLE).values(f.expected, f.got));
    }
    let d: Destructible = serde_json::from_value(value.clone()).map_err(|e| {
        ExportIssue::component(
            id,
            DESTRUCTIBLE,
            format!("Scene entity {id} has an engine.destructible that does not read: {e}"),
        )
    })?;
    let refuse = |findings: Vec<Finding>| {
        let Some(f) = findings.first() else {
            return ExportIssue::component(
                id,
                DESTRUCTIBLE,
                format!("Scene entity {id} is destructible but does not stand."),
            );
        };
        let message = format!(
            "Scene entity {id} is destructible but would not stand in the game: {} at {} (expected {}, got {}). {}",
            f.code, f.path, f.expected, f.got, f.hint
        );
        let mut issue = ExportIssue::new(f.code, &f.path, message, &f.hint)
            .with_owner(id, DESTRUCTIBLE)
            .values(&f.expected, &f.got);
        if !d.structure.is_empty() {
            issue.asset = Some(d.structure.clone());
        }
        issue
    };
    // Where the game stands it: its transform, in the game's world, after every destructible
    // before it.
    let place = standing.place(components);
    let def = cooked(Some(root), id, &d, place).map_err(refuse)?;
    if d.structure.is_empty() {
        standing.stood(def.side_view_bodies_2d());
        return Ok(None);
    }
    let bytes = read_asset(root, &d.structure, MAX_STRUCTURE_BYTES).map_err(|mut issue| {
        issue.message = format!(
            "Scene entity {id} structure {}: {}",
            d.structure, issue.message
        );
        issue.at(id, DESTRUCTIBLE)
    })?;
    let carried = BTreeMap::from([(d.structure.clone(), bytes)]);
    let def = cooked_from(StructureFiles::Carried(&carried), id, &d, place).map_err(refuse)?;
    standing.stood(def.side_view_bodies_2d());
    Ok(carried.into_iter().next())
}

/// The world the game stands destructibles in, one after another in scene ID order.
#[cfg(feature = "destruction")]
type Standing = engine_scene::destruction::SideViewStanding;
/// Without destruction built in, export stands none: a body count that stays 0.
#[cfg(not(feature = "destruction"))]
type Standing = u32;

/// Where a destructible stands, and whether it has somewhere to: export refuses one without a
/// place before it reads its settings, judged by the code every host shares.
pub use engine_scene::preview::{DESTRUCTIBLE_PLACE, destructible_has_place};

/// Without destruction built in, export cannot check a destructible, so it refuses it.
#[cfg(not(feature = "destruction"))]
fn check_destructible(
    _: &Path,
    id: u64,
    _: &serde_json::Value,
    _: &BTreeMap<String, serde_json::Value>,
    _: &mut Standing,
) -> ExportResult<Option<(String, Vec<u8>)>> {
    Err(feature_missing(id, DESTRUCTIBLE))
}

#[cfg(any(not(feature = "destruction"), not(feature = "dynamics")))]
fn feature_missing(id: u64, name: &str) -> Box<ExportIssue> {
    ExportIssue::new("export_component_unavailable", "scene", format!(
        "Scene entity {id} uses {name}, which this build of export cannot check. Export from Patina Studio or patina-mcp."
    ), "Export from Patina Studio or patina-mcp.").at(id, name)
        .values(format!("a build with support for {name}"), "feature disabled")
}

/// Which player `template` is: on the web, the one whose module it holds; natively, by its
/// file name.
fn player_of(target: ExportTarget, template: &Path) -> Player {
    let built = [Player::Destruction, Player::Dynamics];
    if target == ExportTarget::Web {
        built
            .into_iter()
            .find(|p| template.join(format!("{}_bg.wasm", p.name())).is_file())
            .unwrap_or(Player::Plain)
    } else {
        let stem = template.file_stem().and_then(|n| n.to_str()).unwrap_or("");
        if stem.ends_with("destruction") {
            Player::Destruction
        } else if stem.ends_with("dynamics") {
            Player::Dynamics
        } else {
            Player::Plain
        }
    }
}

/// Check that `template` is the player a scene with `needs` exports with: the destruction
/// player for a scene with destructibles, and the dynamics player for one with rigid bodies or
/// hinge joints and no destructibles (so neither is ever exported unrun); the plain one
/// otherwise (so no other export carries the solver or destruction code).
fn check_player(target: ExportTarget, template: &Path, needs: Needs) -> ExportResult<()> {
    let (wanted, given) = (Player::for_needs(needs), player_of(target, template));
    let (destructibles, dynamics) = (needs.destructibles, needs.dynamics);
    let message = match (wanted, given) {
        _ if wanted == given => return Ok(()),
        (Player::Destruction, _) => format!(
            "This scene has {destructibles} destructible(s), which only the player built with destruction runs; export it with {DESTRUCTION_PLAYER}."
        ),
        (Player::Dynamics, Player::Plain) => format!(
            "This scene has {dynamics} rigid bod(ies) or hinge joint(s), which only the player built with dynamics runs; export it with {DYNAMICS_PLAYER}."
        ),
        (Player::Dynamics, _) => format!(
            "This scene has no destructibles; export it with the {DYNAMICS_PLAYER} player, which carries no destruction code."
        ),
        (Player::Plain, Player::Dynamics) => format!(
            "This scene has no rigid bodies or hinge joints; export it with the {PLAYER} player, which carries no physics solver."
        ),
        (Player::Plain, _) => format!(
            "This scene has no destructibles; export it with the {PLAYER} player, which carries no destruction code."
        ),
    };
    Err(ExportIssue::new(
        "export_player_mismatch",
        "player",
        message,
        "Build or install the matching player for this scene.",
    )
    .values(wanted.name(), given.name()))
}

/// Publish an immutable web export. Delegates to [`export_scene`] with [`ExportTarget::Web`].
pub fn export_web(
    root: &Path,
    scene_folder: Option<&str>,
    doc: &SceneDocument,
    registry: &ComponentRegistry,
    prefabs: &PrefabRegistry,
    template: &Path,
) -> ExportResult<Value> {
    export_scene(
        root,
        scene_folder,
        doc,
        registry,
        prefabs,
        ExportTarget::Web,
        template,
    )
}

fn project_title(root: &Path, fallback: &str) -> String {
    if let Ok(raw) = files::read(root, "patina.project.json", 64 << 10)
        && let Ok(v) = serde_json::from_slice::<Value>(&raw)
        && let Some(name) = v.get("name").and_then(Value::as_str)
        && !name.trim().is_empty()
    {
        return name.trim().to_owned();
    }
    fallback.to_owned()
}

fn game_slug(name: &str) -> String {
    let mut slug = String::new();
    let mut dash = false;
    for ch in name.chars() {
        if ch.is_ascii_alphanumeric() {
            slug.push(ch.to_ascii_lowercase());
            dash = false;
        } else if !slug.is_empty() && !dash {
            slug.push('-');
            dash = true;
        }
        if slug.len() >= 48 {
            break;
        }
    }
    let slug = slug.trim_matches('-').to_owned();
    if slug.is_empty() {
        "patina-game".into()
    } else {
        slug
    }
}

fn macos_bundle_name(name: &str) -> String {
    let clean: String = name
        .chars()
        .filter(|c| c.is_ascii_alphanumeric() || matches!(c, ' ' | '-' | '_'))
        .take(48)
        .collect();
    let clean = clean.trim();
    if clean.is_empty() {
        "Patina Game".into()
    } else {
        clean.to_owned()
    }
}

fn verify_native_binary(target: ExportTarget, raw: &[u8]) -> Result<(), String> {
    let ok = match target {
        ExportTarget::Linux => raw.starts_with(b"\x7fELF"),
        ExportTarget::Windows => raw.starts_with(b"MZ"),
        ExportTarget::MacOs => {
            raw.len() >= 4
                && matches!(
                    &raw[..4],
                    [0xFE, 0xED, 0xFA, 0xCE]
                        | [0xCE, 0xFA, 0xED, 0xFE]
                        | [0xFE, 0xED, 0xFA, 0xCF]
                        | [0xCF, 0xFA, 0xED, 0xFE]
                        | [0xCA, 0xFE, 0xBA, 0xBE]
                        | [0xBE, 0xBA, 0xFE, 0xCA]
                )
        }
        ExportTarget::Web => raw.starts_with(b"\0asm\x01\0\0\0"),
    };
    if !ok {
        return Err(format!("invalid Patina {} player binary", target.as_str()));
    }
    Ok(())
}

fn set_executable(path: &Path) -> Result<(), String> {
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        let mut perms = fs::metadata(path).map_err(|e| e.to_string())?.permissions();
        perms.set_mode(0o755);
        fs::set_permissions(path, perms).map_err(|e| e.to_string())?;
    }
    #[cfg(not(unix))]
    {
        let _ = path;
    }
    Ok(())
}

fn macos_info_plist(bundle_name: &str, executable: &str) -> String {
    let escape = |s: &str| {
        s.replace('&', "&amp;")
            .replace('<', "&lt;")
            .replace('>', "&gt;")
    };
    let title = escape(bundle_name);
    let exec = escape(executable);
    format!(
        "<?xml version=\"1.0\" encoding=\"UTF-8\"?>\n\
         <!DOCTYPE plist PUBLIC \"-//Apple//DTD PLIST 1.0//EN\" \"http://www.apple.com/DTDs/PropertyList-1.0.dtd\">\n\
         <plist version=\"1.0\">\n\
         <dict>\n\
           <key>CFBundleExecutable</key><string>{exec}</string>\n\
           <key>CFBundleIdentifier</key><string>io.github.mclol0.patina.{exec}</string>\n\
           <key>CFBundleName</key><string>{title}</string>\n\
           <key>CFBundlePackageType</key><string>APPL</string>\n\
           <key>CFBundleShortVersionString</key><string>0.1.0</string>\n\
           <key>CFBundleVersion</key><string>0.1.0</string>\n\
           <key>NSHighResolutionCapable</key><true/>\n\
         </dict>\n\
         </plist>\n"
    )
}

/// A painted layer's own tileset image, as export reads and carries it.
pub struct OwnTileset {
    /// The layer's name.
    pub layer: String,
    /// The image's project path.
    pub path: String,
    /// The SHA-256 of the bytes read, in hex.
    pub digest: String,
    /// Complete image cells at this scene's grid size.
    pub cells: u64,
}

/// Check only whether an entity-targeted filter has its own Aseprite tilemap.
/// Use full scene validation to also check painted layers and image bounds.
#[must_use]
#[deprecated(note = "Use project_checks::tile_filter_problems_with_tilesets for both targets")]
pub fn unbound_tile_filter(
    id: u64,
    components: &BTreeMap<String, serde_json::Value>,
) -> Option<String> {
    let filter: engine_material::TileSurfaceFilter =
        serde::Deserialize::deserialize(components.get(engine_scene::material::TILE_FILTER)?)
            .ok()?;
    (filter.target == engine_material::TileFilterTarget::Entity
        && !components.contains_key(TILE_COMPONENT))
    .then(|| tile_filters::unbound_message(id))
}

fn image_cells(image: glam::UVec2, grid: std::num::NonZeroU32) -> u64 {
    // Two u32 quotients multiply exactly in u64. Ignore partial edge cells, as
    // own_tileset_project does when selecting the image rectangle.
    u64::from(image.x / grid) * u64::from(image.y / grid)
}

#[test]
fn image_cells_count_complete_tiles_beyond_u32() {
    use std::num::NonZeroU32;
    let grid = NonZeroU32::new(16).unwrap();
    assert_eq!(image_cells(glam::UVec2::new(47, 33), grid), 4);
    assert_eq!(image_cells(glam::UVec2::splat(1 << 20), grid), 1_u64 << 32);
    let max = u64::from(u32::MAX);
    assert_eq!(
        image_cells(glam::UVec2::splat(u32::MAX), NonZeroU32::MIN),
        max * max
    );
}

/// The tileset images of `doc`'s layers drawn from their own tileset
/// (`engine_tilemap::starter::draws_with_own_tileset`), in layer order, as export reads them:
/// each path resolved from `scene_folder` (the map's project-relative folder; `None` when the
/// map is not in the project) inside `root`, read under the asset cap and checked as a PNG.
/// `root` may be any path to the project (a host's own spelling, a link, on Windows a short or
/// unprefixed path): it is judged by its canonical path, as export's own reads are.
/// Every painted tile must be a cell of its image, or the game would draw what Studio skips.
/// Validation reports the same refusal ([`engine_scene::preview::TILESET_UNUSABLE`]).
///
/// # Errors
/// The first layer whose image cannot be read, or which paints outside it, named.
pub fn own_tilesets(
    root: &Path,
    scene_folder: Option<&str>,
    doc: &SceneDocument,
) -> Result<Vec<OwnTileset>, String> {
    checked_tilesets(root, scene_folder, doc).map_err(|e| e.message)
}

fn checked_tilesets(
    root: &Path,
    scene_folder: Option<&str>,
    doc: &SceneDocument,
) -> ExportResult<Vec<OwnTileset>> {
    let mut out = Vec::new();
    let mut image_px = BTreeMap::new();
    let layers: Vec<_> = doc
        .tile_layers
        .iter()
        .filter(|l| engine_tilemap::starter::draws_with_own_tileset(l))
        .collect();
    let canonical;
    let root = match layers.first() {
        None => root,
        Some(layer) => {
            canonical = root.canonicalize().map_err(|e| {
                let mut issue = ExportIssue::project(e);
                issue.message = format!(
                    "Layer {}: the project folder cannot be read: {}",
                    layer.name, issue.message
                );
                issue
            })?;
            canonical.as_path()
        }
    };
    let projection = projection::read_projection(doc)?;
    for layer in layers {
        let rel = layer.tileset_rel_path.as_deref().unwrap_or_default();
        let layer_path = format!("scene/tile_layers/{}", layer.name);
        let folder = scene_folder.ok_or_else(|| {
            ExportIssue::new("export_tileset_invalid", &layer_path, format!(
                "Layer {}: tileset {rel} is relative to the map's folder, which is not in the project. Save the map inside the project folder.",
                layer.name
            ), "Save the map inside the project folder.").asset(rel).values("a map inside the project", "no project-relative map folder")
        })?;
        let path = engine_scene::project_path::resolve_rel(folder, rel).map_err(|e| {
            ExportIssue::new(
                "export_asset_bad_path",
                &layer_path,
                format!("Layer {}: tileset {rel}: {e}", layer.name),
                "Point the layer at a tileset inside the project.",
            )
            .asset(rel)
            .values("a project-relative tileset", rel)
        })?;
        let bytes = read_asset(root, &path, MAX_ASSET_FILE_BYTES).map_err(|mut issue| {
            issue.message = format!("Layer {}: tileset {path}: {}", layer.name, issue.message);
            issue.path.clone_from(&layer_path);
            issue
        })?;
        let png = engine_assets::validate_png_chunk_framing(&bytes).map_err(|e| {
            ExportIssue::new(
                "export_tileset_invalid",
                &layer_path,
                format!(
                    "Layer {}: tileset {path} is not a PNG image: {e}",
                    layer.name
                ),
                "Choose a valid PNG tileset.",
            )
            .asset(&path)
            .values("a PNG image", e.to_string())
        })?;
        let image = glam::UVec2::new(png.width, png.height);
        image_px.insert(layer.name.clone(), image);
        let size = engine_scene::starter::layer_cell_size(projection, layer, doc.tile_size);
        let grid = std::num::NonZeroU32::new(size).ok_or_else(|| {
            ExportIssue::new(
                "export_tileset_invalid",
                &layer_path,
                "Tile size is zero.",
                "Set a positive grid size.",
            )
            .values("a positive tile size", "0")
        })?;
        out.push(OwnTileset {
            cells: image_cells(image, grid),
            layer: layer.name.clone(),
            path,
            digest: sha256_hex(&bytes),
        });
    }
    engine_tilemap::starter::own_tileset_project(doc, &image_px).map_err(|message| {
        let mut issue = ExportIssue::new(
            "export_tileset_invalid",
            "scene/tile_layers",
            message,
            "Check the grid size, painted bounds and tile indices against the tileset.",
        );
        issue.expected = "painted tiles inside the layer's tileset and grid limits".into();
        if let [own] = out.as_slice() {
            issue.path = format!("scene/tile_layers/{}", own.layer);
            issue.asset = Some(own.path.clone());
        }
        issue
    })?;
    Ok(out)
}

fn read_asset(root: &Path, asset: &str, max: u64) -> ExportResult<Vec<u8>> {
    let limit = usize::try_from(max)
        .map_err(|_| ExportIssue::internal(format!("{asset} limit exceeds address space")))?;
    files::read_checked(root, asset, limit).map_err(ExportIssue::file)
}

/// Read a project-relative particle image with export's file and PNG limits.
pub fn particle_image(root: &Path, file: &str) -> Result<engine_assets::ImageAsset, String> {
    let root = root.canonicalize().map_err(|e| e.to_string())?;
    let bytes = read_asset(&root, file, file_cap(IMAGE_ASSET)).map_err(|e| e.message)?;
    decode_particle_image(&bytes)
}

fn decode_particle_image(bytes: &[u8]) -> Result<engine_assets::ImageAsset, String> {
    engine_assets::ImageAsset::from_png_bytes(bytes).map_err(|e| e.to_string())
}

pub(crate) fn particle_image_issue(id: u64, file: &str, reason: String) -> Box<ExportIssue> {
    use engine_scene::particles::COMPONENT;
    ExportIssue::new(
        "scene.isometric_particle_image",
        format!("scene/entities/{id}/components/{COMPONENT}/image"),
        format!("Cannot draw particle image `{file}` on entity {id}. {reason}"),
        "Choose a readable project PNG or clear the image field to use a white quad.",
    )
    .with_owner(id, COMPONENT)
    .asset(file)
    .values("decodable project PNG", reason)
}

// A material's shader and textures are opened only at measurement or copy.
// Carry the first referring entity through that deferred check.
type Sources = BTreeMap<String, Option<(u64, String)>>;

fn source_issue(sources: &Sources, path: &str, issue: Box<ExportIssue>) -> Box<ExportIssue> {
    match sources.get(path) {
        Some(Some((id, name))) => issue.at(*id, name),
        _ => issue,
    }
}

fn verify_digest(
    verified: &mut BTreeMap<String, String>,
    path: &str,
    digest: String,
) -> ExportResult<()> {
    if verified.get(path).is_some_and(|old| old != &digest) {
        return Err(ExportIssue::changed(
            path,
            format!("{path} changed during export; retry"),
        ));
    }
    verified.insert(path.to_owned(), digest);
    Ok(())
}

/// What an export carries, checked without writing anything.
struct Prepared {
    source_paths: Sources,
    verified: BTreeMap<String, String>,
    scripts: Vec<String>,
    starter_art: bool,
    artwork: u64,
    payload: Vec<u8>,
    /// What the scene needs of the player.
    needs: Needs,
}

fn check_source_count(count: usize) -> ExportResult<()> {
    let count = u64::try_from(count).map_err(ExportIssue::internal)?;
    if count > 4096 {
        return Err(ExportIssue::new(
            "export_file_count",
            "assets",
            "export exceeds 4096 source files",
            "Reduce the number of distinct source files.",
        )
        .values("at most 4096 source files", count.to_string()));
    }
    Ok(())
}

fn attachment_issue(
    e: engine_script::scene_play::AttachmentError,
    starting: bool,
) -> Box<ExportIssue> {
    let message = if starting {
        format!(
            "Script {}. Fix it in the Script Workspace, then export again.",
            e.message
        )
    } else {
        e.message
    };
    let mut issue = ExportIssue::component(e.entity, "patina.behavior", message);
    issue.asset = e.asset;
    issue
}

/// Menu sounds are scene assets, even without an emitter. Check each distinct recording
/// once and pin its bytes and any loop sidecar for the same verified copy as other assets.
fn checked_menu_sounds(root: &Path, doc: &SceneDocument) -> ExportResult<BTreeMap<String, String>> {
    use engine_scene::menu_cue_sounds::{FIELD, sounds};
    let invalid = |reason: String| {
        ExportIssue::new(
            "export_menu_sound_invalid",
            format!("scene/properties/{FIELD}"),
            &reason,
            "Map the cue to a playable .wav or .ogg file in the project.",
        )
        .values("menu cues mapped to playable project sounds", reason)
    };
    let mut digests = BTreeMap::new();
    for (cue, path) in sounds(doc).map_err(invalid)? {
        if digests.contains_key(&path) {
            continue;
        }
        let at = |mut issue: Box<ExportIssue>| {
            issue.path = format!("scene/properties/{FIELD}/{cue}");
            issue.message = format!("Game menu cue {cue:?}: {}", issue.message);
            issue
        };
        let bytes = read_asset(root, &path, MAX_ASSET_FILE_BYTES).map_err(at)?;
        #[cfg(feature = "sound-loop")]
        crate::project_checks::check_menu_sound(&path, &bytes)
            .map_err(|why| at(invalid(format!("{path}: {why}")).asset(&path)))?;
        if let Some(sidecar) = read_sound_sidecar(root, &path).map_err(at)? {
            digests.insert(sidecar.path, sha256_hex(&sidecar.bytes));
        }
        digests.insert(path, sha256_hex(&bytes));
        check_source_count(digests.len())?;
    }
    Ok(digests)
}

/// Validate `doc` for export and collect its files: every check [`export_scene`] makes before
/// it writes, shared with [`preflight_export`]. `scene_folder` is the project-relative folder of
/// the scene's file (`""` at the project root), which its layers' tileset paths are relative to,
/// or `None` when the file is not in the project.
fn prepare(
    root: &Path,
    scene_folder: Option<&str>,
    doc: &SceneDocument,
    registry: &ComponentRegistry,
    prefabs: &PrefabRegistry,
) -> ExportResult<Prepared> {
    check_projection(doc, registry, prefabs)?;
    let root = root.to_owned();
    let mut artwork: u64 = 0;
    let mut verified = checked_menu_sounds(&root, doc)?;
    let mut source_paths: Sources = verified.keys().map(|path| (path.clone(), None)).collect();
    // A layer with its own tileset is drawn from that image, as Studio draws it: the export
    // carries the image under its project path, and the game's scene names it so.
    let mut tilesets = BTreeMap::new();
    let own_tilesets = checked_tilesets(&root, scene_folder, doc)?;
    let mut filters = TileFilters::new(doc, &own_tilesets);
    for own in &own_tilesets {
        verify_digest(&mut verified, &own.path, own.digest.clone())?;
        if source_paths.insert(own.path.clone(), None).is_none() {
            artwork += 1;
        }
        tilesets.insert(&own.layer, &own.path);
    }
    // Painted tile layers without their own tileset draw with Studio's starter art, which the
    // export carries.
    let starter_tiles = engine_tilemap::starter::starter_project(doc).map_err(|message| {
        let mut issue = ExportIssue::new(
            "export_starter_tiles",
            "scene/tile_layers",
            message,
            "Use an 8, 16 or 32 pixel grid and reduce the painted map bounds.",
        );
        issue.expected = format!(
            "a supported grid spanning at most {} cells",
            engine_tilemap::starter::MAX_STARTER_CELLS
        );
        issue
    })?;
    let mut uses_starter_art = starter_tiles.is_some();
    if starter_tiles.is_some() {
        artwork += 1;
    }
    let mut flattened = doc.clone();
    // A game reads only what this Patina knows: keys it does not know (`SceneDocument::extra`)
    // stay in the project's map and are not exported.
    flattened.extra.clear();
    for layer in &mut flattened.tile_layers {
        layer.extra.clear();
        // A tileset the game does not draw is not carried, so the game's scene does not name it.
        layer.tileset_rel_path = tilesets.get(&layer.name).copied().cloned();
    }
    let mut checked = BTreeSet::new();
    let diamond = projection::read_projection(doc)? == engine_core::GridProjection::Isometric2to1;
    let mut particle_images = BTreeSet::new();
    let mut scripts: BTreeMap<String, String> = BTreeMap::new();
    let mut materials = BTreeSet::new();
    let mut needs = Needs::default();
    let mut standing = Standing::default();
    let mut spawns = engine_scene::starter::platformer::PlayerSpawns::default();
    for record in flattened.entities.values_mut() {
        let id = record.id.0;
        record.components = record
            .resolve_components(registry, prefabs)
            .map_err(|e| projection::prefab_issue(&e, id, record.prefab.as_deref()))?;
        record.prefab = None;
        record.extra.clear();
        if let Some(reason) = spawns.check(&record.components, diamond) {
            return Err(ExportIssue::component(
                id,
                engine_scene::starter::platformer::COMPONENT,
                reason,
            ));
        }
        for (name, value) in &record.components {
            let invalid = |why: String| ExportIssue::component(id, name, why);
            let at = |issue: Box<ExportIssue>| issue.at(id, name);
            let mut carry = |path: String| {
                source_paths
                    .entry(path)
                    .or_insert_with(|| Some((id, name.clone())));
            };
            // Before the list below, which would send its author off to build an entry point.
            if let Some(Err(e)) = registry
                .get(name)
                .map(|component| component.check_space(engine_scene::document::Space::TwoD))
            {
                return Err(ExportIssue::new(
                    "export_component_unsupported",
                    "scene",
                    format!("Scene entity {id}: {e}"),
                    "Remove this component from the scene or its prefab.",
                )
                .at(id, name)
                .values("a component that 2D scenes use", name)
                .refused_by(&e));
            }
            if !matches!(
                name.as_str(),
                COMPONENT
                    | TILE_COMPONENT
                    | "engine.transform"
                    | "engine.visibility"
                    | "engine.name"
                    | "engine.animator"
                    | "engine.render_layer"
                    | "engine.ysort"
                    | "engine.sorting_group"
                    | "engine.sprite_mask"
                    | "engine.sprite_mask_interaction"
                    | "engine.particle_emitter_2d"
                    | "engine.audio_emitter_2d"
                    | "engine.rig_2d"
                    | "engine.spline_terrain_2d"
                    | "sample.npc"
                    | "sample.player_spawn"
                    | engine_scene::starter::platformer::COMPONENT
                    | "sample.prop"
                    | "patina.behavior"
                    | "engine.collider2d"
                    | "engine.point_light2d"
                    | "engine.spot_light2d"
                    | "engine.material2d"
                    | "engine.tile_surface_filter"
                    | "engine.tweens"
                    | DESTRUCTIBLE
                    | "engine.rigid_body_2d"
                    | "engine.joint_2d"
            ) {
                return Err(ExportIssue::new("export_component_unsupported", "scene", format!(
                    "Scene entity {id} uses {name}, which needs a game-specific engine entry point."
                ), "Remove this component or build a game-specific entry point.")
                    .at(id, name).values("a component supported by the standalone player", name));
            }
            // Bodies and hinges are judged together after this loop, by the check validation
            // shares; a build of export without it cannot judge them, so it refuses them.
            #[cfg(not(feature = "dynamics"))]
            if DYNAMICS.contains(&name.as_str()) {
                return Err(feature_missing(id, name));
            }
            if name == engine_scene::material::TILE_FILTER {
                filters
                    .check(id, &record.components)
                    .map_err(|issue| issue.export)?;
            }
            if name == DESTRUCTIBLE {
                // Recipes cook in the game itself; a cooked structure file travels with the
                // game as an asset, verified like every other.
                if let Some((rel, bytes)) = check_destructible(
                    &root,
                    record.id.0,
                    value,
                    &record.components,
                    &mut standing,
                )? {
                    verify_digest(&mut verified, &rel, sha256_hex(&bytes)).map_err(at)?;
                    carry(rel);
                }
                needs.destructibles = needs
                    .destructibles
                    .checked_add(1)
                    .ok_or_else(|| ExportIssue::count("destructibles"))?;
            }
            if name == DESTRUCTIBLE_PLACE
                && let Some(transform) = registry.get(name)
            {
                // The game places the entity as Studio's Play does, through the registry's
                // judgement of the resolved transform, so a transform Play refuses is refused
                // here in the registry's words rather than shipped to a game that cannot load.
                transform.validate_object(value).map_err(|e| {
                    invalid(format!(
                        "Scene entity {id} has an engine.transform the game cannot place: {e}"
                    ))
                    .refused_by(&e)
                })?;
            }
            if name == "engine.tweens" {
                // Clips play in the game through the same tween host as Studio's Play; a
                // clip's targets are checked when it plays, and a failure is reported there.
                registry
                    .validate_property("engine.tweens", "clips", &value["clips"])
                    .map_err(|e| {
                        invalid(format!(
                            "Scene entity {id} has tween clips the game cannot play: {e}"
                        ))
                        .refused_by(&e)
                    })?;
            }
            if name == "engine.material2d" {
                for (_, material) in component_files(name, value).map_err(invalid)? {
                    if !materials.insert(material.clone()) {
                        continue;
                    }
                    let bytes =
                        read_asset(&root, &material, MAX_MATERIAL_BYTES).map_err(|mut issue| {
                            issue.message =
                                format!("Scene entity {id} material {material}: {}", issue.message);
                            at(issue)
                        })?;
                    let def = material_definition(&bytes).map_err(|e| {
                        ExportIssue::new(
                            "export_material_invalid",
                            "scene",
                            format!("{material}: {e}"),
                            "Correct the material definition and check its stage and bindings.",
                        )
                        .at(id, name)
                        .asset(&material)
                        .values("a valid material definition", e)
                    })?;
                    verified.insert(material.clone(), sha256_hex(&bytes));
                    carry(material);
                    for (_, file) in material_files(&def) {
                        carry(file);
                    }
                }
                continue;
            }
            if name == "patina.behavior" {
                let asset = value
                    .get("asset")
                    .and_then(Value::as_str)
                    .unwrap_or_default();
                if !scripts.contains_key(asset) {
                    let source =
                        read_asset(&root, asset, engine_script::scene_play::MAX_SCRIPT_BYTES)
                            .map_err(|mut issue| {
                                issue.message =
                                    format!("Scene entity {id} script {asset}: {}", issue.message);
                                at(issue)
                            })?;
                    let source = String::from_utf8(source).map_err(|e| {
                        ExportIssue::new(
                            "export_script_encoding",
                            "scene",
                            format!("{asset} is not UTF-8 text"),
                            "Save the script as UTF-8 text.",
                        )
                        .at(id, name)
                        .asset(asset)
                        .values("UTF-8 text", e.utf8_error().to_string())
                    })?;
                    scripts.insert(asset.to_owned(), source);
                }
                continue;
            }
            if name.starts_with("sample.") {
                // Drawn from the starter art, which the export carries.
                uses_starter_art = true;
                artwork += 1;
                continue;
            }
            if matches!(
                name.as_str(),
                "engine.particle_emitter_2d"
                    | "engine.audio_emitter_2d"
                    | "engine.rig_2d"
                    | "engine.spline_terrain_2d"
            ) {
                for (kind, path) in settings_files(registry, id, name, value)? {
                    let bytes = read_asset(&root, &path, MAX_ASSET_FILE_BYTES).map_err(at)?;
                    verify_digest(&mut verified, &path, sha256_hex(&bytes)).map_err(at)?;
                    if diamond
                        && name == engine_scene::particles::COMPONENT
                        && kind == IMAGE_ASSET
                        && particle_images.insert(path.clone())
                    {
                        decode_particle_image(&bytes)
                            .map_err(|why| particle_image_issue(id, &path, why))?;
                    }
                    if kind == AUDIO_ASSET
                        && let Some(sidecar) = read_sound_sidecar(&root, &path).map_err(at)?
                    {
                        verify_digest(&mut verified, &sidecar.path, sha256_hex(&sidecar.bytes))
                            .map_err(at)?;
                        carry(sidecar.path);
                    }
                    carry(path);
                }
                continue;
            }
            if name != COMPONENT && name != TILE_COMPONENT {
                continue;
            }
            let unique = serde_json::to_string(&(name, value)).map_err(ExportIssue::internal)?;
            if !checked.insert(unique) {
                artwork += 1;
                continue;
            }
            let (uri, sources) = if name == COMPONENT {
                let r: SpriteSource =
                    serde_json::from_value(value.clone()).map_err(|e| invalid(e.to_string()))?;
                r.validate().map_err(|e| {
                    if !r.source.is_empty() && !engine_scene::sprite_source::asset_path(&r.source) {
                        at(ExportIssue::file(files::ReadError::new(
                            files::ReadKind::BadPath,
                            &r.source,
                            e,
                        )))
                    } else {
                        invalid(e).asset(&r.source)
                    }
                })?;
                let sprite = |e| at(ExportIssue::invalid_sprite(&r.source, e));
                let document = SpriteDocument::open_checked(&root, &r.source).map_err(sprite)?;
                let mut preview = document.preview_checked().map_err(sprite)?;
                if let Some(bytes) = &document.baseline {
                    preview
                        .sources
                        .insert(document.metadata.clone(), sha256_hex(bytes));
                }
                if !preview
                    .clips
                    .iter()
                    .any(|c| c["sheet"] == r.sheet && c["id"] == r.clip)
                {
                    return Err(ExportIssue::new(
                        "export_clip_missing",
                        "scene",
                        format!("missing clip {} in {}", r.clip, r.source),
                        "Select a clip from this sprite sheet or restore the missing clip.",
                    )
                    .at(id, name)
                    .asset(&r.source)
                    .values(
                        "an existing sheet and clip",
                        format!("{}/{}", r.sheet, r.clip),
                    ));
                }
                (r.source, preview.sources)
            } else {
                let tile: TileSource =
                    serde_json::from_value(value.clone()).map_err(|e| invalid(e.to_string()))?;
                let sprite = |e| at(ExportIssue::invalid_sprite(&tile.source, e));
                let document = SpriteDocument::open_checked(&root, &tile.source).map_err(sprite)?;
                let (_, sources) = document
                    .cooked_tilemap_checked(tile.frame, tile.include_hidden, 8192)
                    .map_err(sprite)?;
                (tile.source, sources)
            };
            for (path, digest) in sources {
                verify_digest(&mut verified, &path, digest).map_err(at)?;
                carry(path);
            }
            if native(&uri) {
                let sidecar = engine_aseprite::import::ImportSettings::sidecar_path(&uri);
                if files::json_checked(&root, &sidecar)
                    .map_err(ExportIssue::file)
                    .map_err(at)?
                    .is_some()
                {
                    carry(sidecar);
                }
            }
            carry(uri);
            artwork += 1;
        }
    }
    if artwork == 0 {
        let message = "Place a sprite or native tilemap in this scene before exporting.";
        return Err(
            ExportIssue::new("export_nothing_to_draw", "scene", message, message)
                .values("at least one drawable source", "none"),
        );
    }
    check_source_count(source_paths.len())?;
    if let Some(path) = source_paths
        .keys()
        .find(|s| s.eq_ignore_ascii_case("scene.json"))
    {
        return Err(source_issue(
            &source_paths,
            path,
            ExportIssue::reserved(path, "scene.json is reserved by the player"),
        ));
    }
    let mut manifest: BTreeMap<&str, &str> = source_paths
        .keys()
        .map(|p| (p.as_str(), p.as_str()))
        .collect();
    if uses_starter_art {
        let atlas = engine_scene::starter::STARTER_ATLAS_ASSET;
        if source_paths.contains_key(atlas) {
            return Err(source_issue(
                &source_paths,
                atlas,
                ExportIssue::reserved(atlas, format!("{atlas} is reserved for the starter art")),
            ));
        }
        manifest.insert(atlas, atlas);
    }
    // Scripts ship as source and compile when the game loads; check now that they will.
    if !scripts.is_empty() {
        use engine_script::scene_play::{ScenePlay, StartError, attachments_checked};
        let attached = attachments_checked(&flattened, registry, prefabs)
            .map_err(|e| attachment_issue(e, false))?;
        ScenePlay::start_checked(&scripts, &attached, 0).map_err(|e| match e {
            StartError::Attachment(e) => attachment_issue(e, true),
            StartError::Compile(e) => {
                let mut issue = ExportIssue::new(
                    "export_script_compile",
                    "scene",
                    format!("Script {e}. Fix it in the Script Workspace, then export again."),
                    "Correct the compiler diagnostic in the Script Workspace.",
                )
                .values("a script package that compiles and links", e.to_string());
                if let Some(asset) = e.path {
                    if let Some(a) = attached.iter().find(|a| a.asset == asset) {
                        issue = issue.at(a.entity, "patina.behavior");
                    }
                    issue.asset = Some(asset);
                }
                issue
            }
        })?;
    }
    let payload = serde_json::to_vec(
        &json!({"scene":flattened,"manifest":{"files":manifest,"bundles":{}},"scripts":scripts}),
    )
    .map_err(ExportIssue::internal)?;
    let payload_len = u64::try_from(payload.len()).map_err(ExportIssue::internal)?;
    if payload_len > MAX_SCENE_JSON_BYTES {
        return Err(ExportIssue::new(
            "export_scene_too_large",
            "scene",
            "exported scene exceeds the player's 8 MiB scene limit",
            "Reduce the scene data or attached scripts.",
        )
        .values(
            format!("at most {MAX_SCENE_JSON_BYTES} bytes"),
            format!("{payload_len} bytes"),
        ));
    }
    // The game loads each entity as Studio's Play does, validating and attaching each resolved
    // component (`ComponentDescriptor::attach`, from `SceneDocument::instantiate`), so a
    // component Play refuses is refused here in Play's words rather than shipped to a game that
    // cannot load. Attached to a scratch world, dropped here. Last, so every refusal export
    // makes in its entity loop comes first, as before (settings it judges there are worded as
    // here, through `settings_files`).
    let mut scratch = engine_core::World::new();
    for record in flattened.entities.values() {
        let entity = scratch.spawn(());
        for (name, value) in &record.components {
            if let Some(descriptor) = registry.get(name) {
                descriptor
                    .attach(&mut scratch, entity, value)
                    .map_err(|e| {
                        ExportIssue::component(
                            record.id.0,
                            name,
                            component_refusal(record.id.0, name, &e),
                        )
                        .refused_by(&e)
                    })?;
            }
        }
        if record
            .components
            .keys()
            .any(|c| DYNAMICS.contains(&c.as_str()))
        {
            needs.dynamics = needs
                .dynamics
                .checked_add(1)
                .ok_or_else(|| ExportIssue::count("rigid bodies and joints"))?;
        }
    }
    // Then bodies and hinges together, as the solver stands them: a body or hinge the game would
    // drop is refused in the words validation reports it with.
    #[cfg(feature = "dynamics")]
    if let Some(f) = engine_scene::dynamics::findings(&flattened, registry, prefabs).first() {
        let mut issue = ExportIssue::new(
            f.code,
            &f.path,
            format!(
                "Scene entity {} component {}: {}",
                f.entity.0,
                f.component,
                f.detail()
            ),
            &f.hint,
        )
        .values(&f.expected, &f.got);
        issue.entity = Some(f.entity.0.to_string());
        issue.component = Some(f.component.to_owned());
        return Err(issue);
    }
    Ok(Prepared {
        scripts: scripts.into_keys().collect(),
        source_paths,
        verified,
        starter_art: uses_starter_art,
        artwork,
        payload,
        needs,
    })
}

/// What an export of the current scene would produce, from [`preflight_export`]. Studio's
/// Export window and MCP `scene_export` with `dry_run` show the same plan.
#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
pub struct ExportPlan {
    pub target: ExportTarget,
    pub title: String,
    /// File name stem of the game executable.
    pub slug: String,
    /// Scene entities exported.
    pub entities: u32,
    /// Tile layers with painted tiles.
    pub tile_layers: u32,
    /// Script assets the game compiles when it loads. They travel inside `scene.json`.
    pub scripts: Vec<String>,
    /// Project files copied, plus the starter atlas when the scene uses starter art.
    pub asset_count: u32,
    /// Bytes the export writes: scene, assets and the player when it is found.
    pub estimated_bytes: u64,
    /// Whether [`export_scene`] can run now; when false, `warnings` says what is missing.
    pub ready: bool,
    pub warnings: Vec<String>,
}

fn file_len(path: &Path) -> Result<u64, String> {
    fs::metadata(path)
        .map(|m| m.len())
        .map_err(|e| format!("{}: {e}", path.display()))
}

/// Kinds of project file a scene component names, besides scripts and sprite sources: the
/// `kind` of [`component_files`] and of a [`engine_scene::preview::ASSET_MISSING`] problem.
pub const MATERIAL_ASSET: &str = "material";
pub const AUDIO_ASSET: &str = "audio";
/// A sound's optional loop sidecar, `<sound>.meta.json` ([`sound_sidecar`]).
pub const SOUND_SIDECAR: &str = "sound_sidecar";

/// The optional loop sidecar export carries with sound `sound`: `<sound>.meta.json`.
pub fn sound_sidecar(sound: &str) -> String {
    format!("{sound}.meta.json")
}

pub(crate) struct SoundSidecar {
    path: String,
    pub(crate) bytes: Vec<u8>,
    pub(crate) meta: engine_assets::AudioLoopMeta,
}

/// Read the optional sidecar under the canonical project root with the import
/// metadata limit. Check it as the player does and keep the original bytes for
/// export so unknown fields and formatting survive.
fn read_sound_sidecar(root: &Path, sound: &str) -> ExportResult<Option<SoundSidecar>> {
    let path = sound_sidecar(sound);
    let Some(bytes) = files::json_checked(root, &path).map_err(ExportIssue::file)? else {
        return Ok(None);
    };
    let meta = engine_assets::parse_audio_loop_meta(&path, &bytes).map_err(|reason| {
        ExportIssue::new(
            "export_asset_invalid",
            format!("assets/{path}"),
            &reason,
            "Fix or remove the optional loop sidecar.",
        )
        .asset(&path)
        .values("valid audio loop metadata", reason)
    })?;
    Ok(Some(SoundSidecar { path, bytes, meta }))
}

pub(crate) fn sound_sidecar_data(root: &Path, sound: &str) -> Result<Option<SoundSidecar>, String> {
    let root = root.canonicalize().map_err(|e| e.to_string())?;
    read_sound_sidecar(&root, sound).map_err(|issue| issue.message)
}

/// Sound `sound`'s bytes as export reads them from the project at `root` (canonical): a regular
/// file inside it, reached without symlinks, of at most [`MAX_ASSET_FILE_BYTES`], or why export
/// refuses it, in export's words. It reads at most that limit plus one byte.
fn read_sound(root: &Path, sound: &str) -> Result<Vec<u8>, String> {
    let max = usize::try_from(MAX_ASSET_FILE_BYTES)
        .map_err(|_| "asset size cap exceeds platform address space".to_owned())?;
    files::read(root, sound, max)
}

/// Sound `sound`'s bytes as export reads them from the project at `root`, with export's own
/// reader, or why export refuses the file, in export's words. Studio's loop tab reads the track it edits
/// with this, so the two agree on what is usable.
pub fn sound_bytes(root: &Path, sound: &str) -> Result<Vec<u8>, String> {
    let root = root.canonicalize().map_err(|e| e.to_string())?;
    read_sound(&root, sound)
}

/// Sound `sound`'s optional sidecar's bytes as export reads them from the project at `root`,
/// with export's own reader: `None` when absent, or why export refuses it, in export's words.
/// Studio's loop tab reads the sidecar it edits with this, so the two agree on what is usable.
pub fn sound_sidecar_bytes(root: &Path, sound: &str) -> Result<Option<Vec<u8>>, String> {
    Ok(sound_sidecar_data(root, sound)?.map(|sidecar| sidecar.bytes))
}

/// Why export refuses sound `sound`'s optional sidecar in the project at `root`, in export's
/// words (export's own judgement), or `None` when export accepts it or it is absent. Reads at most the import-metadata limit plus one byte.
pub fn sound_sidecar_refusal(root: &Path, sound: &str) -> Option<String> {
    let root = root.canonicalize().ok()?;
    read_sound_sidecar(&root, sound)
        .err()
        .map(|issue| issue.message)
}
pub const IMAGE_ASSET: &str = "image";

/// The project files export reads for one of an entity's components, as `(kind, path)`: a
/// `engine.material2d`'s material, an `engine.audio_emitter_2d`'s sound, an
/// `engine.particle_emitter_2d`'s image, and the images of an `engine.rig_2d` (each once, in
/// path order) and an `engine.spline_terrain_2d` (fill, then cap). Empty paths name nothing;
/// other components name none here. An error is why export refuses the component itself
/// (its settings do not read or validate), before it reads any file; export words that
/// refusal as Play does.
pub fn component_files(
    component: &str,
    value: &Value,
) -> Result<Vec<(&'static str, String)>, String> {
    let settings = |what: &str| {
        value
            .get("settings")
            .ok_or_else(|| format!("{what} missing settings field"))
    };
    let named = |kind: &'static str, paths: Vec<String>| {
        paths
            .into_iter()
            .filter(|p| !p.is_empty())
            .map(|p| (kind, p))
            .collect()
    };
    Ok(match component {
        "engine.material2d" => {
            let material = value.get("material").and_then(Value::as_str);
            named(
                MATERIAL_ASSET,
                vec![material.unwrap_or_default().to_owned()],
            )
        }
        "engine.audio_emitter_2d" => {
            let cfg: engine_core::AudioEmitterConfig2d =
                serde_json::from_value(value.clone()).map_err(|e| e.to_string())?;
            cfg.validate()?;
            named(AUDIO_ASSET, vec![cfg.sound])
        }
        "engine.particle_emitter_2d" => {
            let cfg: engine_core::ParticleEmitterConfig2d =
                serde_json::from_value(value.clone()).map_err(|e| e.to_string())?;
            cfg.validate()?;
            named(IMAGE_ASSET, vec![cfg.image])
        }
        "engine.rig_2d" => {
            let cfg: engine_core::Rig2dConfig =
                serde_json::from_value(settings("engine.rig_2d")?.clone())
                    .map_err(|e| e.to_string())?;
            cfg.validate()?;
            let mut images = BTreeSet::new();
            for slot in &cfg.slots {
                images.extend(slot.variants.values().map(|a| a.image.clone()));
            }
            images.extend(cfg.meshes.iter().map(|m| m.image.clone()));
            named(IMAGE_ASSET, images.into_iter().collect())
        }
        "engine.spline_terrain_2d" => {
            let cfg: engine_core::SplineTerrain2dConfig =
                serde_json::from_value(settings("engine.spline_terrain_2d")?.clone())
                    .map_err(|e| e.to_string())?;
            cfg.validate()?;
            named(IMAGE_ASSET, vec![cfg.fill_image, cfg.cap_image])
        }
        _ => Vec::new(),
    })
}

/// Export's refusal of entity `id`'s component `name` as Play refuses it: the entity and
/// component, then the registry's words (`ComponentDescriptor::attach`).
fn component_refusal(id: u64, name: &str, err: &engine_scene::SceneSdkError) -> String {
    format!("Scene entity {id} component {name}: {err}")
}

/// The files entity `id`'s component `name` names ([`component_files`]), or, when its settings
/// do not read or validate, the refusal Play and validation give for them, in their words
/// ([`component_refusal`]), with its typed field refusal when it has one: judged by the
/// registry's `ComponentDescriptor::attach` on a scratch world dropped here. The registry
/// refuses every setting `component_files` refuses (and more, such as unknown properties, which
/// export's final attach pass reports); should it ever accept what `component_files` refuses,
/// export keeps its own words rather than shipping settings the game would not read.
fn settings_files(
    registry: &ComponentRegistry,
    id: u64,
    name: &str,
    value: &Value,
) -> ExportResult<Vec<(&'static str, String)>> {
    component_files(name, value).map_err(|own| {
        let mut scratch = engine_core::World::new();
        let entity = scratch.spawn(());
        match registry
            .get(name)
            .map(|d| d.attach(&mut scratch, entity, value))
        {
            Some(Err(err)) => {
                ExportIssue::component(id, name, component_refusal(id, name, &err)).refused_by(&err)
            }
            _ => ExportIssue::component(id, name, own),
        }
    })
}

/// Whether `asset` is a file export can read in the project at `root`: a regular file inside
/// it, reached without symlinks, as export resolves every file it reads. Only checks; reads
/// nothing.
pub fn asset_is_file(root: &Path, asset: &str) -> bool {
    root.canonicalize()
        .is_ok_and(|root| files::resolve(&root, asset, false).is_ok())
}

/// Why export cannot open `asset`, a file in the project at `root` export would find
/// ([`asset_is_file`]), in export's words: every read of a project file opens it first, before it
/// reads or measures it. `None` when it opens. Opens the file; reads nothing.
pub fn unreadable(root: &Path, asset: &str) -> Option<String> {
    let root = root.canonicalize().ok()?;
    files::open(&root, asset).err()
}

/// A material file's bytes as export reads them: inside the project at `root` (canonical), at
/// most 64 KiB.
fn read_material(root: &Path, material: &str) -> Result<Vec<u8>, String> {
    let max = usize::try_from(MAX_MATERIAL_BYTES)
        .map_err(|_| "material size cap exceeds platform address space".to_owned())?;
    files::read(root, material, max)
}

/// A material file's definition as export judges it: parsed, then validated, or why not.
/// Validation judges materials with this, so it agrees with export.
pub fn material_definition(bytes: &[u8]) -> Result<engine_scene::material::MaterialDef, String> {
    let def = engine_scene::material::MaterialDef::from_file_json(bytes)?;
    def.validate()?;
    Ok(def)
}

/// The material file `material` as export reads it from the project at `root` and judges it
/// ([`material_definition`]): its definition, `Err(Some(reason))` when export refuses the
/// definition, or `Err(None)` when export cannot read the file at all (missing, outside the
/// project, or over the size cap), which is reported elsewhere.
pub fn read_material_definition(
    root: &Path,
    material: &str,
) -> Result<engine_scene::material::MaterialDef, Option<String>> {
    let root = root.canonicalize().map_err(|_| None)?;
    let bytes = read_material(&root, material).map_err(|_| None)?;
    material_definition(&bytes).map_err(Some)
}

/// The most export reads of a project file of `kind` (a [`component_files`] or
/// [`material_files`] kind): the material-definition limit for a material definition, else
/// the asset-file limit, the limit export's reads and its final copy apply.
pub fn file_cap(kind: &str) -> u64 {
    if kind == MATERIAL_ASSET {
        MAX_MATERIAL_BYTES
    } else {
        MAX_ASSET_FILE_BYTES
    }
}

/// The size of `asset` in the project at `root` when it is larger than export reads for a
/// file of `kind` ([`file_cap`]), with that limit; `None` when it is not, or when export
/// would not find it. Reads only the file's metadata: export refuses a regular file whose
/// length is over the limit, and resolution admits only regular files.
pub fn over_cap(root: &Path, asset: &str, kind: &str) -> Option<(u64, u64)> {
    let root = root.canonicalize().ok()?;
    let len = fs::metadata(files::resolve(&root, asset, false).ok()?)
        .ok()?
        .len();
    let cap = file_cap(kind);
    (len > cap).then_some((len, cap))
}

/// A material's shader file.
pub const SHADER_FILE: &str = "shader";
/// One of a material's texture files.
pub const TEXTURE_FILE: &str = "texture";

/// The files a material definition names that export carries, and each one's kind
/// ([`SHADER_FILE`] or [`TEXTURE_FILE`]): its shader, then its textures in order.
pub fn material_files(def: &engine_scene::material::MaterialDef) -> Vec<(&'static str, String)> {
    std::iter::once((SHADER_FILE, def.shader.clone()))
        .chain(def.textures.iter().map(|t| (TEXTURE_FILE, t.path.clone())))
        .collect()
}

/// A behavior script's bytes as export reads them: inside the project, at most
/// [`engine_script::scene_play::MAX_SCRIPT_BYTES`].
fn read_script_bytes(root: &Path, asset: &str) -> Result<Vec<u8>, String> {
    let max = usize::try_from(engine_script::scene_play::MAX_SCRIPT_BYTES)
        .map_err(|_| "script size cap exceeds platform address space".to_owned())?;
    files::read(root, asset, max)
}

/// A behavior script's source as export reads it, or why it cannot be: unreadable, over the
/// size cap, or not UTF-8 text. Validation reads scripts with this, so it agrees with export.
pub fn read_script(root: &Path, asset: &str) -> Result<String, String> {
    let bytes = read_script_bytes(root, asset)?;
    String::from_utf8(bytes).map_err(|_| format!("{asset} is not UTF-8 text"))
}

// Hold one reviewed generation through the last source read. A stopped upgrade
// cannot become the input to a playable archive or a playtest identity.
fn read_generation(root: &Path) -> ExportResult<engine_upgrade::fs::ProjectRead> {
    engine_upgrade::fs::project_read(root).map_err(|e| {
        ExportIssue::new(
            e.code,
            e.path.unwrap_or_else(|| "project".into()),
            e.message,
            e.hint,
        )
        .values("a complete project generation", e.code)
    })
}

/// Native authoring tools use the same resolved scene, attached scripts and source files
/// as export. No installed player, write or renderer is needed to identify a playtest.
pub fn play_content_digest(
    root: &Path,
    scene_folder: Option<&str>,
    doc: &SceneDocument,
    registry: &ComponentRegistry,
    prefabs: &PrefabRegistry,
) -> ExportResult<String> {
    let root = root.canonicalize().map_err(ExportIssue::project)?;
    let _generation = read_generation(&root)?;
    let prepared = prepare(&root, scene_folder, doc, registry, prefabs)?;
    let mut size = u64::try_from(prepared.payload.len()).map_err(ExportIssue::internal)?;
    let mut assets = BTreeMap::new();
    for source in prepared.source_paths.keys() {
        let bytes = read_verified_source(&root, &prepared.verified, source)
            .map_err(|issue| source_issue(&prepared.source_paths, source, issue))?;
        size = size
            .checked_add(u64::try_from(bytes.len()).map_err(ExportIssue::internal)?)
            .filter(|&total| total <= MAX_EXPORT_BYTES)
            .ok_or_else(ExportIssue::too_big)?;
        assets.insert(source, sha256_hex(&bytes));
    }
    engine_core::digest::canonical_digest(json!({
        "scene":sha256_hex(&prepared.payload), "assets":assets
    }))
    .map_err(ExportIssue::internal)
}

/// Check that `doc` exports for `target` and report what the export would hold, without
/// writing anything. Runs every check [`export_scene`] runs on the scene and its files.
/// `template` is the player [`template_for`] found, or why it found none; a missing player
/// is reported in the plan instead of failing it. `scene_folder` is the project-relative folder of
/// the scene's file (`""` at the project root), which its layers' tileset paths are relative to,
/// or `None` when the file is not in the project; a scene drawing a layer from its own tileset
/// then does not export.
pub fn preflight_export(
    root: &Path,
    scene_folder: Option<&str>,
    doc: &SceneDocument,
    registry: &ComponentRegistry,
    prefabs: &PrefabRegistry,
    target: ExportTarget,
    template: Result<&Path, &str>,
) -> ExportResult<ExportPlan> {
    if let Some(reason) = target.unavailable_reason() {
        return Err(ExportIssue::unsupported_target(reason));
    }
    let root = root.canonicalize().map_err(ExportIssue::project)?;
    let _generation = read_generation(&root)?;
    let prepared = prepare(&root, scene_folder, doc, registry, prefabs)?;
    let too_big = ExportIssue::too_big;
    let mut bytes = u64::try_from(prepared.payload.len()).map_err(|_| too_big())?;
    // Judged as the export's copy reads each one (`files::read` at `MAX_ASSET_FILE_BYTES`), so
    // preflight refuses what the copy refuses, in its words: a material's shader and textures
    // are read nowhere else. Measured, not read.
    let copy_limit = usize::try_from(MAX_ASSET_FILE_BYTES).map_err(ExportIssue::internal)?;
    for source in prepared.source_paths.keys() {
        let len = files::measure_checked(&root, source, copy_limit)
            .map_err(|e| source_issue(&prepared.source_paths, source, ExportIssue::file(e)))?;
        bytes = bytes.checked_add(len).ok_or_else(too_big)?;
    }
    let mut assets = prepared.source_paths.len();
    if prepared.starter_art {
        let png = engine_scene::starter_art::atlas_png().map_err(ExportIssue::internal)?;
        let len = u64::try_from(png.len()).map_err(|_| too_big())?;
        bytes = bytes.checked_add(len).ok_or_else(too_big)?;
        assets += 1;
    }
    let mut warnings = Vec::new();
    match template {
        Ok(template) => {
            if let Err(e) = check_player(target, template, prepared.needs) {
                warnings.push(e.message);
            } else {
                let player = if target == ExportTarget::Web {
                    web_shell(player_name(prepared.needs))
                        .iter()
                        .map(|name| file_len(&template.join(name)))
                        .try_fold(0u64, |sum, len| {
                            sum.checked_add(len?).ok_or_else(|| too_big().message)
                        })
                } else {
                    file_len(template)
                };
                match player {
                    Ok(len) => bytes = bytes.checked_add(len).ok_or_else(too_big)?,
                    Err(e) => warnings.push(format!("The game player is incomplete: {e}")),
                }
            }
        }
        Err(reason) => warnings.push(reason.to_owned()),
    }
    if bytes > MAX_EXPORT_BYTES {
        return Err(too_big());
    }
    let count = |n: usize, what: &str| u32::try_from(n).map_err(|_| ExportIssue::count(what));
    let title = project_title(&root, &doc.name);
    Ok(ExportPlan {
        target,
        slug: game_slug(&title),
        title,
        entities: count(doc.entities.len(), "entities")?,
        tile_layers: count(
            doc.tile_layers
                .iter()
                .filter(|l| l.chunks.values().flatten().any(|v| *v != 0))
                .count(),
            "tile layers",
        )?,
        scripts: prepared.scripts,
        asset_count: count(assets, "files")?,
        estimated_bytes: bytes,
        ready: warnings.is_empty(),
        warnings,
    })
}

/// Publish an immutable standalone game export for `target`.
/// A repeat with the same player and scene reuses the verified directory, while changed
/// or user-added files in previous exports are never overwritten. `scene_folder` is as for
/// [`preflight_export`].
pub fn export_scene(
    root: &Path,
    scene_folder: Option<&str>,
    doc: &SceneDocument,
    registry: &ComponentRegistry,
    prefabs: &PrefabRegistry,
    target: ExportTarget,
    template: &Path,
) -> ExportResult<Value> {
    if let Some(reason) = target.unavailable_reason() {
        return Err(ExportIssue::unsupported_target(reason));
    }
    let root = root.canonicalize().map_err(ExportIssue::project)?;
    let _generation = read_generation(&root)?;
    let template = template.canonicalize().map_err(ExportIssue::player)?;
    let _lock = files::lock(&root).map_err(ExportIssue::destination)?;
    let Prepared {
        source_paths,
        verified,
        starter_art,
        artwork,
        payload,
        needs,
        ..
    } = prepare(&root, scene_folder, doc, registry, prefabs)?;
    check_player(target, &template, needs)?;
    let path = root.join("exports");
    if path.try_exists().map_err(ExportIssue::destination)? {
        if !fs::symlink_metadata(&path).is_ok_and(|m| m.is_dir()) {
            return Err(ExportIssue::destination(
                "exports must be a project directory",
            ));
        }
    } else {
        fs::create_dir(&path).map_err(|e| ExportIssue::write("", e))?;
    }
    let stage = tempfile::Builder::new()
        .prefix(&format!(".{}-", target.as_str()))
        .tempdir_in(&path)
        .map_err(|e| ExportIssue::write("", e))?;
    let mut receipt = BTreeMap::new();
    let mut left: u64 = MAX_EXPORT_BYTES;
    let mut write = |relative: &str, data: &[u8], exec: bool| -> ExportResult<()> {
        let len = u64::try_from(data.len()).map_err(|_| ExportIssue::too_big())?;
        left = left.checked_sub(len).ok_or_else(ExportIssue::too_big)?;
        let file = stage.path().join(relative);
        fs::create_dir_all(file.parent().unwrap())
            .and_then(|_| fs::write(&file, data))
            .map_err(|e| ExportIssue::write(relative, e))?;
        if exec {
            set_executable(&file).map_err(|e| ExportIssue::write(relative, e))?;
        }
        receipt.insert(relative.to_owned(), sha256_hex(data));
        Ok(())
    };

    let read_player = |dir: &Path, name: &str, max: u64| -> ExportResult<Vec<u8>> {
        let raw =
            read_asset(dir, name, max).map_err(|e| ExportIssue::player(e.message).asset(name))?;
        if target != ExportTarget::Web || name.ends_with(".wasm") {
            verify_native_binary(target, &raw).map_err(|message| {
                ExportIssue::new(
                    "export_player_invalid",
                    "player",
                    message,
                    "Rebuild the player for this target or reinstall the SDK.",
                )
                .asset(name)
                .values(
                    format!("a {} player binary", target.as_str()),
                    "invalid binary signature",
                )
            })?;
        }
        Ok(raw)
    };
    let native_player = || -> ExportResult<Vec<u8>> {
        let parent = template
            .parent()
            .ok_or_else(|| ExportIssue::player("invalid native player path"))?;
        let fname = template
            .file_name()
            .and_then(|n| n.to_str())
            .ok_or_else(|| ExportIssue::player("invalid native player filename"))?;
        read_player(parent, fname, MAX_NATIVE_PLAYER_BYTES)
    };
    let title = project_title(&root, &doc.name);
    let slug = game_slug(&title);
    let (entry_rel, assets_prefix) = match target {
        ExportTarget::Web => {
            for name in web_shell(player_name(needs)) {
                let raw = read_player(&template, &name, MAX_ASSET_FILE_BYTES)?;
                write(&name, &raw, false)?;
            }
            ("index.html".to_owned(), "assets".to_owned())
        }
        ExportTarget::Linux => {
            let raw = native_player()?;
            write(&slug, &raw, true)?;
            (slug.clone(), "assets".to_owned())
        }
        ExportTarget::Windows => {
            let raw = native_player()?;
            let exe_name = format!("{slug}.exe");
            write(&exe_name, &raw, false)?;
            (exe_name, "assets".to_owned())
        }
        ExportTarget::MacOs => {
            let raw = native_player()?;
            let bundle = macos_bundle_name(&title);
            let app = format!("{bundle}.app");
            let bin_rel = format!("{app}/Contents/MacOS/{slug}");
            let plist_rel = format!("{app}/Contents/Info.plist");
            write(&bin_rel, &raw, true)?;
            write(
                &plist_rel,
                macos_info_plist(&bundle, &slug).as_bytes(),
                false,
            )?;
            (app.clone(), format!("{app}/Contents/Resources/assets"))
        }
    };

    if starter_art {
        let png = engine_scene::starter_art::atlas_png().map_err(ExportIssue::internal)?;
        let atlas = engine_scene::starter::STARTER_ATLAS_ASSET;
        write(&format!("{assets_prefix}/{atlas}"), &png, false)?;
    }
    write(&format!("{assets_prefix}/scene.json"), &payload, false)?;
    for source in source_paths.keys() {
        let raw = read_verified_source(&root, &verified, source)
            .map_err(|issue| source_issue(&source_paths, source, issue))?;
        write(&format!("{assets_prefix}/{source}"), &raw, false)?;
    }

    let digest = sha256_hex(&serde_json::to_vec(&receipt).map_err(ExportIssue::internal)?);
    let directory = format!("{}-{digest}", target.as_str());
    let dest = path.join(&directory);
    if dest.try_exists().map_err(ExportIssue::destination)? {
        if !fs::symlink_metadata(&dest).is_ok_and(|m| m.is_dir()) {
            return Err(ExportIssue::destination(
                "export destination is not a project directory",
            ));
        }
        for (file, hash) in &receipt {
            let previous = |message: String| {
                ExportIssue::new("export_previous_modified", format!("exports/{directory}/{file}"), message,
                    "Preserve your changes elsewhere and restore the previous export before retrying.")
                    .values("the unmodified previous export", "changed, missing or unreadable file")
            };
            let bytes = read_asset(&dest, file, MAX_NATIVE_PLAYER_BYTES)
                .map_err(|e| previous(e.message))?;
            if sha256_hex(&bytes) != *hash {
                return Err(previous(format!("previous export was modified: {file}")));
            }
        }
    } else {
        fs::rename(stage.path(), &dest).map_err(|e| ExportIssue::write(&directory, e))?;
    }
    Ok(json!({
        "target": target.as_str(),
        "directory": format!("exports/{directory}"),
        "entry": format!("exports/{directory}/{entry_rel}"),
        "sha256": digest,
        "artwork": artwork,
        "files": receipt,
    }))
}

fn read_verified_source(
    root: &Path,
    verified: &BTreeMap<String, String>,
    path: &str,
) -> ExportResult<Vec<u8>> {
    let raw = read_asset(root, path, MAX_ASSET_FILE_BYTES)?;
    if verified.get(path).is_some_and(|d| *d != sha256_hex(&raw)) {
        return Err(ExportIssue::changed(
            path,
            format!("{path} changed during export; retry"),
        ));
    }
    Ok(raw)
}

#[cfg(test)]
mod tests;

#[cfg(test)]
mod journey_tests {
    use super::*;

    #[test]
    fn journey_digest_checks_the_resolved_assets_without_exporting() {
        let dir = tempfile::tempdir().unwrap();
        let root = dir.path();
        let registry = ComponentRegistry::with_engine_defaults();
        let prefabs = PrefabRegistry::new();
        let digest =
            |doc: &SceneDocument| play_content_digest(root, Some(""), doc, &registry, &prefabs);
        let mut doc = SceneDocument::new_template("Brook", 16);
        assert_eq!(digest(&doc).unwrap_err().code, "export_nothing_to_draw");
        let ground = &mut doc.tile_layers[0];
        ground.tileset_rel_path = Some("grass.png".into());
        ground.set_tile(glam::IVec2::ZERO, 1).unwrap();
        let path = root.join("grass.png");
        fs::write(
            &path,
            include_bytes!("../../../../testdata/aseprite/basic-16x16.png"),
        )
        .unwrap();
        let first = digest(&doc).unwrap();
        assert_eq!(first, digest(&doc).unwrap());
        fs::write(
            path,
            include_bytes!("../../../../testdata/aseprite/layers_and_tags_01.png"),
        )
        .unwrap();
        assert_ne!(first, digest(&doc).unwrap());
        assert!(!root.join("exports").exists());
    }
}
