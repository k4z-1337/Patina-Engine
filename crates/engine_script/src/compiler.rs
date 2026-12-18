//! Static type-checker, single-inheritance linker, source-mapped IR lowerer, and transitive
//! artifact hash calculator (`SCRIPTING_DESIGN.md` §Authoring contract & §Language v1).

use serde::{Deserialize, Serialize};
use std::collections::{BTreeMap, BTreeSet};

use crate::ast::{
    BinOp, Expr, ExprKind, HandlerDecl, MemberDecl, NamedArg, ProcDecl, ScriptFile, SignalDecl,
    Stmt, StmtKind, UnaryOp, VerbDecl,
};
use crate::parser::parse_pscript;
use crate::types::{
    AccessFootprint, BehaviorRegistry, DiagnosticSeverity, ParamSpec, QuickFix, ScriptDiagnostic,
    ScriptType, ScriptValue, Span, closest_match,
};

/// Which procedures each procedure calls and which touch the shared world themselves, for
/// computing [`CompiledHandler::uses_shared_world`] transitively.
struct ProcGraph<'a> {
    active_procs: &'a BTreeMap<String, String>,
    /// Per procedure key: whether its own body touches the shared world, and the keys it calls.
    nodes: BTreeMap<String, (bool, BTreeSet<String>)>,
}

impl<'a> ProcGraph<'a> {
    fn new(
        procs: &BTreeMap<String, CompiledProc>,
        active_procs: &'a BTreeMap<String, String>,
    ) -> Self {
        let mut graph = Self {
            active_procs,
            nodes: BTreeMap::new(),
        };
        for (key, p) in procs {
            let mut direct = false;
            let mut calls = BTreeSet::new();
            graph.walk_block(&p.body, &mut direct, &mut calls);
            graph.nodes.insert(key.clone(), (direct, calls));
        }
        graph
    }

    /// The procedure a call names, as the runtime resolves it: a qualified key as written, a
    /// bare name through this object's active procedures.
    fn resolve(&self, key: &str) -> String {
        if key.contains("::") {
            key.to_owned()
        } else {
            self.active_procs
                .get(key)
                .cloned()
                .unwrap_or_else(|| key.to_owned())
        }
    }

    fn walk_block(&self, body: &[IrStmt], direct: &mut bool, calls: &mut BTreeSet<String>) {
        for stmt in body {
            match stmt {
                IrStmt::Let { value, .. } | IrStmt::SetState { value, .. } => {
                    self.walk_expr(value, direct, calls);
                }
                IrStmt::Action { args, access, .. } => {
                    *direct |= *access == AccessFootprint::SharedWorld;
                    self.walk_args(args, direct, calls);
                }
                IrStmt::CallProc { proc_key, args, .. } => {
                    calls.insert(self.resolve(proc_key));
                    self.walk_args(args, direct, calls);
                }
                IrStmt::Return { value, .. } => {
                    if let Some(value) = value {
                        self.walk_expr(value, direct, calls);
                    }
                }
                IrStmt::ScheduleTimer { delay, args, .. } => {
                    self.walk_expr(delay, direct, calls);
                    self.walk_args(args, direct, calls);
                }
                IrStmt::Repeat { count, body, .. } => {
                    self.walk_expr(count, direct, calls);
                    self.walk_block(body, direct, calls);
                }
                IrStmt::If {
                    cond,
                    then_branch,
                    else_branch,
                    ..
                } => {
                    self.walk_expr(cond, direct, calls);
                    self.walk_block(then_branch, direct, calls);
                    self.walk_block(else_branch, direct, calls);
                }
            }
        }
    }

    fn walk_args(
        &self,
        args: &[(String, IrExpr)],
        direct: &mut bool,
        calls: &mut BTreeSet<String>,
    ) {
        for (_, arg) in args {
            self.walk_expr(arg, direct, calls);
        }
    }

    fn walk_expr(&self, expr: &IrExpr, direct: &mut bool, calls: &mut BTreeSet<String>) {
        match &expr.kind {
            IrExprKind::Const(_)
            | IrExprKind::SelfEntity
            | IrExprKind::ReadLocal(_)
            | IrExprKind::ReadParam(_)
            | IrExprKind::ReadState(_) => {}
            IrExprKind::Unary { expr, .. } => self.walk_expr(expr, direct, calls),
            IrExprKind::Binary { lhs, rhs, .. } => {
                self.walk_expr(lhs, direct, calls);
                self.walk_expr(rhs, direct, calls);
            }
            IrExprKind::Query { args, access, .. } => {
                *direct |= *access == AccessFootprint::SharedWorld;
                self.walk_args(args, direct, calls);
            }
            IrExprKind::PureProc { proc_key, args } => {
                calls.insert(self.resolve(proc_key));
                self.walk_args(args, direct, calls);
            }
        }
    }

    /// Whether any procedure reachable from `start` touches the shared world. Iterative, with a
    /// visited set, so recursive procedures terminate.
    fn reaches_from(&self, mut stack: Vec<String>) -> bool {
        let mut seen = BTreeSet::new();
        while let Some(key) = stack.pop() {
            if !seen.insert(key.clone()) {
                continue;
            }
            if let Some((direct, calls)) = self.nodes.get(&key) {
                if *direct {
                    return true;
                }
                stack.extend(calls.iter().cloned());
            }
        }
        false
    }

    fn reaches_shared_from_proc(&self, key: &str) -> bool {
        self.reaches_from(vec![key.to_owned()])
    }

    fn reaches_shared(&self, body: &[IrStmt]) -> bool {
        let mut direct = false;
        let mut calls = BTreeSet::new();
        self.walk_block(body, &mut direct, &mut calls);
        direct || self.reaches_from(calls.into_iter().collect())
    }
}

/// An `asset("...")` literal has no kind of its own (`Asset<Any>`); where the context expects
/// `Asset<Kind>` (a state, an argument, a return value, the other side of `==`), it takes that
/// kind, in its type and in its constant, so runtime equality compares like with like. Anything
/// else, including two different concrete kinds, is left for the caller's type check.
fn adopt_asset_kind(mut ir: IrExpr, expected: &ScriptType) -> IrExpr {
    let ScriptType::Asset(want) = expected else {
        return ir;
    };
    if want == ASSET_ANY || ir.ty != ScriptType::Asset(ASSET_ANY.to_owned()) {
        return ir;
    }
    if let IrExprKind::Const(ScriptValue::Asset { kind, .. }) = &mut ir.kind {
        kind.clone_from(want);
        ir.ty = expected.clone();
    }
    ir
}

/// The kind of an `asset("...")` literal before its context gives it one.
const ASSET_ANY: &str = "Any";

/// Supported Patina Script language major version (`v1`).
pub const SUPPORTED_LANGUAGE_MAJOR: u32 = 1;

type ProcSig = (Vec<(String, ScriptType)>, Option<ScriptType>);
type ResolvedProcSig = (String, Vec<(String, ScriptType)>, Option<ScriptType>);

/// Lowered, type-checked instruction statement (`say` is lowered to `patina.show_dialogue`).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub enum IrStmt {
    Let {
        name: String,
        value: IrExpr,
        span: Span,
    },
    SetState {
        stable_id: String,
        value: IrExpr,
        span: Span,
    },
    Action {
        action_id: String,
        args: Vec<(String, IrExpr)>,
        access: AccessFootprint,
        span: Span,
    },
    CallProc {
        proc_key: String,
        args: Vec<(String, IrExpr)>,
        span: Span,
    },
    Return {
        value: Option<IrExpr>,
        span: Span,
    },
    ScheduleTimer {
        delay: IrExpr,
        trigger_id: String,
        args: Vec<(String, IrExpr)>,
        span: Span,
    },
    Repeat {
        count: IrExpr,
        body: Vec<IrStmt>,
        span: Span,
    },
    If {
        cond: IrExpr,
        then_branch: Vec<IrStmt>,
        else_branch: Vec<IrStmt>,
        span: Span,
    },
}

/// Type-checked IR expression.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct IrExpr {
    pub kind: IrExprKind,
    pub ty: ScriptType,
    pub span: Span,
}

/// Type-checked IR expression variants.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub enum IrExprKind {
    Const(ScriptValue),
    SelfEntity,
    ReadLocal(String),
    ReadParam(String),
    ReadState(String),
    Unary {
        op: UnaryOp,
        expr: Box<IrExpr>,
    },
    Binary {
        op: BinOp,
        lhs: Box<IrExpr>,
        rhs: Box<IrExpr>,
    },
    Query {
        query_id: String,
        args: Vec<(String, IrExpr)>,
        access: AccessFootprint,
    },
    PureProc {
        proc_key: String,
        args: Vec<(String, IrExpr)>,
    },
}

/// Compiled field metadata (`state` or `param`) with stable persistence ID and default value.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct CompiledField {
    pub authored_name: String,
    pub stable_id: String,
    pub ty: ScriptType,
    pub default_value: ScriptValue,
    pub span: Span,
}

/// Compiled procedure (`proc_key` is `"TypeName::proc_name"` so `super.proc` resolves unambiguously).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct CompiledProc {
    pub proc_key: String,
    pub name: String,
    pub params: Vec<(String, ScriptType)>,
    pub return_type: Option<ScriptType>,
    pub body: Vec<IrStmt>,
    /// Whether running this procedure can reach a `SharedWorld` action or query, directly or
    /// through the procedures it calls. Older artifacts without the field read as `false` and
    /// are recomputed on the next compile.
    #[serde(default)]
    pub uses_shared_world: bool,
    pub span: Span,
}

/// Compiled event handler (`patina.interact` or local `signal`).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct CompiledHandler {
    pub trigger_id: String,
    pub param_names: Vec<(String, ScriptType)>,
    pub body: Vec<IrStmt>,
    pub uses_shared_world: bool,
    pub span: Span,
}

/// Compiled player-invokable verb.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct CompiledVerb {
    pub name: String,
    pub label: String,
    pub params: Vec<(String, ScriptType)>,
    pub require_expr: IrExpr,
    pub body: Vec<IrStmt>,
    pub span: Span,
}

/// Linked, ready-to-run `CompiledBehavior` artifact with source map and transitive cache hash.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct CompiledBehavior {
    /// Asset path or module identifier (`"behaviors/guide.pscript"`).
    pub asset_id: String,
    /// Object type name (`"Guide"`).
    pub object_name: String,
    /// Monotonic revision or transitive artifact hash (`source + parent chain + registry schema`).
    pub artifact_hash: u64,
    /// Persistent `state` fields keyed by authored name.
    pub states: BTreeMap<String, CompiledField>,
    /// Read-only `param` fields keyed by authored name.
    pub params: BTreeMap<String, CompiledField>,
    /// Local `signal` signatures keyed by signal name.
    pub signals: BTreeMap<String, Vec<(String, ScriptType)>>,
    /// Event handlers keyed by canonical `trigger_id` (`"patina.interact"`, or local signal name).
    pub handlers: BTreeMap<String, CompiledHandler>,
    /// All flattened procedures (including `"Parent::welcome"` for `super.welcome` dispatch).
    pub procs: BTreeMap<String, CompiledProc>,
    /// Dispatch map from unqualified `proc_name` -> active `proc_key` on this derived type.
    pub active_procs: BTreeMap<String, String>,
    /// Flattened player verbs keyed by verb name.
    pub verbs: BTreeMap<String, CompiledVerb>,
}

/// Output of compiling a single `.pscript` asset or multi-file package.
#[derive(Debug, Clone)]
pub struct CompileResult {
    /// Parsed AST (available even when type-checking reports errors so Outline/Cards stay live).
    pub ast: Option<ScriptFile>,
    /// Compiled artifact (`Some` only when `diagnostics` contains zero `Error`s).
    pub artifact: Option<CompiledBehavior>,
    /// Syntax, type, inheritance, and registry diagnostics.
    pub diagnostics: Vec<ScriptDiagnostic>,
}

impl CompileResult {
    /// True when compilation succeeded with zero errors.
    pub fn is_ok(&self) -> bool {
        self.artifact.is_some()
            && !self
                .diagnostics
                .iter()
                .any(|d| d.severity == DiagnosticSeverity::Error)
    }
}

/// Compiles a single standalone `.pscript` asset against `registry` under Language v1.
pub fn compile_pscript(asset_id: &str, source: &str, registry: &BehaviorRegistry) -> CompileResult {
    compile_pscript_with_version(SUPPORTED_LANGUAGE_MAJOR, asset_id, source, registry)
}

/// Compiles a single `.pscript` asset while checking `language_major`.
pub fn compile_pscript_with_version(
    language_major: u32,
    asset_id: &str,
    source: &str,
    registry: &BehaviorRegistry,
) -> CompileResult {
    let mut files = BTreeMap::new();
    files.insert(asset_id.to_owned(), source.to_owned());
    let mut out = compile_package_with_version(language_major, &files, registry);
    let ast = out.asts.remove(asset_id);
    let artifact = out.artifacts.remove(asset_id);
    CompileResult {
        ast,
        artifact,
        diagnostics: out.diagnostics,
    }
}

/// Most `extends` levels an object may sit below its root object. Every level copies its
/// ancestors' members into the compiled object, so an unbounded chain costs time and memory
/// quadratic in its length (a 2,000-file chain with one `state` each took 764 MB) and the compile
/// order recurses once per level. A policy limit: raise it by decision, not to make a project fit.
pub const MAX_INHERITANCE_DEPTH: u32 = 32;

/// How many `extends` levels each object sits below its root (`0` for a root), or `None` for an
/// object in an inheritance cycle or extending into one. One pass: each object's chain is walked
/// once, up to an object already measured.
fn inheritance_depths<'a>(
    ids: impl Iterator<Item = &'a String>,
    parent_of: &BTreeMap<String, String>,
) -> BTreeMap<String, Option<u32>> {
    let mut depths: BTreeMap<String, Option<u32>> = BTreeMap::new();
    for id in ids {
        let mut path: Vec<&str> = Vec::new();
        let mut on_path = BTreeSet::new();
        let mut cur = id.as_str();
        // The depth of the object above the path's last entry: `Some(None)` for a cycle,
        // `None` when the last entry is a root.
        let above = loop {
            if let Some(known) = depths.get(cur) {
                break Some(*known);
            }
            if !on_path.insert(cur) {
                break Some(None);
            }
            path.push(cur);
            match parent_of.get(cur) {
                Some(parent) => cur = parent,
                None => break None,
            }
        };
        let mut depth = match above {
            None => None,
            Some(None) => {
                for entry in path {
                    depths.insert(entry.to_owned(), None);
                }
                continue;
            }
            Some(Some(d)) => Some(d),
        };
        for entry in path.into_iter().rev() {
            let here = depth.map_or(0, |d: u32| d.saturating_add(1));
            depths.insert(entry.to_owned(), Some(here));
            depth = Some(here);
        }
    }
    depths
}

/// Output of compiling a multi-file `.pscript` package with inheritance (`extends`).
#[derive(Debug, Clone, Default)]
pub struct PackageCompileResult {
    /// Parsed AST per `asset_id`.
    pub asts: BTreeMap<String, ScriptFile>,
    /// Linked `CompiledBehavior` per `asset_id` (populated when package is error-free).
    pub artifacts: BTreeMap<String, CompiledBehavior>,
    /// Combined package diagnostics.
    pub diagnostics: Vec<ScriptDiagnostic>,
}

/// Compiles a multi-file `.pscript` package, linking `extends` hierarchies and computing transitive hashes.
pub fn compile_package(
    sources: &BTreeMap<String, String>,
    registry: &BehaviorRegistry,
) -> PackageCompileResult {
    compile_package_with_version(SUPPORTED_LANGUAGE_MAJOR, sources, registry)
}

/// Compiles a multi-file `.pscript` package under explicit `language_major`. Diagnostics are
/// capped at [`MAX_REPORTED_DIAGNOSTICS`](crate::types::MAX_REPORTED_DIAGNOSTICS) per file in the
/// package, with a `PS0003` count of the rest.
pub fn compile_package_with_version(
    language_major: u32,
    sources: &BTreeMap<String, String>,
    registry: &BehaviorRegistry,
) -> PackageCompileResult {
    let mut res = compile_package_uncapped(language_major, sources, registry);
    // Keep blocking errors first in the editor and under the reporting cap.
    res.diagnostics
        .sort_by_key(|d| d.severity == DiagnosticSeverity::Warning);
    crate::types::cap_diagnostics(
        &mut res.diagnostics,
        crate::parser::reported_limit(sources.len()),
    );
    res
}

// Report each annotation at its declaration, never again on inherited members.
fn ignored_event_id(member: &MemberDecl) -> Option<ScriptDiagnostic> {
    let (kind, name, span) = match member {
        MemberDecl::Signal(s) if s.stable_id_attr.is_some() => ("signal", &s.name, s.name_span),
        MemberDecl::Handler(h) if h.stable_id_attr.is_some() => {
            ("handler", &h.trigger, h.trigger_span)
        }
        _ => return None,
    };
    Some(ScriptDiagnostic {
        code: "PS0108".to_owned(),
        severity: DiagnosticSeverity::Warning,
        title: format!("`@id` has no effect on {kind} `{name}`"),
        message: "Patina currently uses the declared signal or trigger name. You can remove this annotation.".to_owned(),
        span,
        quick_fix: None,
    })
}

fn compile_package_uncapped(
    language_major: u32,
    sources: &BTreeMap<String, String>,
    registry: &BehaviorRegistry,
) -> PackageCompileResult {
    let mut res = PackageCompileResult::default();
    res.diagnostics
        .extend(registry.registration_diagnostics().iter().cloned());

    if language_major != SUPPORTED_LANGUAGE_MAJOR {
        res.diagnostics.push(ScriptDiagnostic {
            code: "PS0002".to_owned(),
            severity: DiagnosticSeverity::Error,
            title: format!("Unsupported Patina Script major version {language_major}"),
            message: format!(
                "This build of Patina supports Patina Script v{SUPPORTED_LANGUAGE_MAJOR}; migrate project `language_major` from {language_major} to {SUPPORTED_LANGUAGE_MAJOR}."
            ),
            span: Span::default(),
            quick_fix: None,
        });
        return res;
    }

    // 1. Parse all files and index object types by short & qualified names.
    // Every file declaring each name: two files may declare the same object, which is only an
    // error where an `extends` names it ambiguously.
    let mut type_to_asset: BTreeMap<String, Vec<String>> = BTreeMap::new();
    let mut fq_to_asset: BTreeMap<String, Vec<String>> = BTreeMap::new();

    for (asset_id, src) in sources {
        let (ast_opt, parse_diags) = parse_pscript(src);
        if parse_diags.is_empty()
            && let Some(ast) = &ast_opt
        {
            res.diagnostics
                .extend(ast.object.members.iter().filter_map(ignored_event_id));
        }
        res.diagnostics.extend(parse_diags);
        if let Some(ast) = ast_opt {
            let obj_name = ast.object.name.clone();
            if let Some((ref m, _)) = ast.module_name {
                fq_to_asset
                    .entry(format!("{m}.{obj_name}"))
                    .or_default()
                    .push(asset_id.clone());
            }
            type_to_asset
                .entry(obj_name)
                .or_default()
                .push(asset_id.clone());
            res.asts.insert(asset_id.clone(), ast);
        }
    }

    if res
        .diagnostics
        .iter()
        .any(|d| d.severity == DiagnosticSeverity::Error)
    {
        return res;
    }

    // 2. Resolve inheritance parent links and detect cycles.
    let mut parent_of: BTreeMap<String, String> = BTreeMap::new();
    for (asset_id, ast) in &res.asts {
        if let Some((ref ext_name, ext_span)) = ast.object.extends {
            // A qualified name, then an explicit import, then the bare name. Each must name one
            // file: a name two files declare is refused, never settled by file order.
            let resolved = fq_to_asset
                .get(ext_name)
                .or_else(|| {
                    ast.imports
                        .iter()
                        .find(|(imp, _)| imp.ends_with(&format!(".{ext_name}")))
                        .and_then(|(imp, _)| fq_to_asset.get(imp))
                })
                .or_else(|| type_to_asset.get(ext_name));
            match resolved.map(Vec::as_slice) {
                Some([p_asset]) => {
                    parent_of.insert(asset_id.clone(), p_asset.clone());
                }
                Some(candidates) if candidates.len() > 1 => {
                    res.diagnostics.push(ScriptDiagnostic {
                        code: "PS0107".to_owned(),
                        severity: DiagnosticSeverity::Error,
                        title: format!("Ambiguous parent object `{ext_name}`"),
                        message: format!(
                            "`{}` extends `{ext_name}`, which is declared in {}. Give those \
                             files distinct object names or `module` names, then extend or \
                             `import` the parent by its module name.",
                            ast.object.name,
                            candidates.join(" and ")
                        ),
                        span: ext_span,
                        quick_fix: None,
                    });
                }
                _ => {
                    res.diagnostics.push(ScriptDiagnostic {
                        code: "PS0107".to_owned(),
                        severity: DiagnosticSeverity::Error,
                        title: format!("Unknown parent object `{ext_name}`"),
                        message: format!(
                            "`{}` extends `{ext_name}`, which was not found in the project.",
                            ast.object.name
                        ),
                        span: ext_span,
                        quick_fix: None,
                    });
                }
            }
        }
    }

    // Check inheritance cycles and depth in one pass over the parent links.
    let depths = inheritance_depths(res.asts.keys(), &parent_of);
    for (asset_id, depth) in &depths {
        let object = &res.asts[asset_id].object;
        match depth {
            None => res.diagnostics.push(ScriptDiagnostic {
                code: "PS0107".to_owned(),
                severity: DiagnosticSeverity::Error,
                title: "Inheritance cycle detected".to_owned(),
                message: format!(
                    "`{}` participates in an `extends` cycle; object inheritance must be acyclic.",
                    object.name
                ),
                span: object.name_span,
                quick_fix: None,
            }),
            // Reported once, on the first object past the cap; everything that extends it is
            // deeper still and named by the message.
            Some(d) if *d == MAX_INHERITANCE_DEPTH + 1 => res.diagnostics.push(ScriptDiagnostic {
                code: "PS0107".to_owned(),
                severity: DiagnosticSeverity::Error,
                title: "Inheritance chain too deep".to_owned(),
                message: format!(
                    "`{}` is {d} `extends` levels below its root object; at most {MAX_INHERITANCE_DEPTH} are allowed, so it and every object that extends it are refused. Flatten the hierarchy.",
                    object.name
                ),
                span: object.extends.as_ref().map_or(object.name_span, |(_, span)| *span),
                quick_fix: None,
            }),
            Some(_) => {}
        }
    }

    if res
        .diagnostics
        .iter()
        .any(|d| d.severity == DiagnosticSeverity::Error)
    {
        return res;
    }

    // 3. Topological compile order (parents before derived children!).
    let mut order = Vec::new();
    let mut visited = BTreeSet::new();
    fn visit(
        id: &str,
        parent_of: &BTreeMap<String, String>,
        visited: &mut BTreeSet<String>,
        order: &mut Vec<String>,
    ) {
        if !visited.insert(id.to_owned()) {
            return;
        }
        if let Some(p) = parent_of.get(id) {
            visit(p, parent_of, visited, order);
        }
        order.push(id.to_owned());
    }
    for id in res.asts.keys() {
        visit(id, &parent_of, &mut visited, &mut order);
    }

    for asset_id in order {
        let ast = &res.asts[&asset_id];
        let src = &sources[&asset_id];
        let parent_art = parent_of
            .get(&asset_id)
            .and_then(|pid| res.artifacts.get(pid));
        let (art_opt, file_diags) = compile_one_object(&asset_id, src, ast, parent_art, registry);
        res.diagnostics.extend(file_diags);
        if let Some(art) = art_opt {
            res.artifacts.insert(asset_id, art);
        }
    }

    if res
        .diagnostics
        .iter()
        .any(|d| d.severity == DiagnosticSeverity::Error)
    {
        res.artifacts.clear();
    }

    res
}

fn hash_bytes(mut h: u64, bytes: &[u8]) -> u64 {
    for &b in bytes {
        h ^= u64::from(b);
        h = h.wrapping_mul(0x100000001b3);
    }
    h
}

fn compile_one_object(
    asset_id: &str,
    source: &str,
    ast: &ScriptFile,
    parent: Option<&CompiledBehavior>,
    registry: &BehaviorRegistry,
) -> (Option<CompiledBehavior>, Vec<ScriptDiagnostic>) {
    let mut diags = Vec::new();

    // Start from inherited members when `extends` is present.
    let mut states = parent.map(|p| p.states.clone()).unwrap_or_default();
    let mut params = parent.map(|p| p.params.clone()).unwrap_or_default();
    let mut signals = parent.map(|p| p.signals.clone()).unwrap_or_default();
    let mut handlers = parent.map(|p| p.handlers.clone()).unwrap_or_default();
    let mut procs = parent.map(|p| p.procs.clone()).unwrap_or_default();
    let mut active_procs = parent.map(|p| p.active_procs.clone()).unwrap_or_default();
    let mut verbs = parent.map(|p| p.verbs.clone()).unwrap_or_default();

    let mut seen_state_ids: BTreeSet<String> =
        states.values().map(|f| f.stable_id.clone()).collect();
    let mut seen_param_ids: BTreeSet<String> =
        params.values().map(|f| f.stable_id.clone()).collect();

    let mut raw_handlers: Vec<&HandlerDecl> = Vec::new();
    let mut raw_procs: Vec<&ProcDecl> = Vec::new();
    let mut raw_verbs: Vec<&VerbDecl> = Vec::new();

    // Pass 1: Collect declarations (`state`, `param`, `signal`, proc/verb signatures).
    for m in &ast.object.members {
        match m {
            MemberDecl::State(f) => {
                if !f.ty.is_durable() {
                    diags.push(ScriptDiagnostic {
                        code: "PS0104".to_owned(),
                        severity: DiagnosticSeverity::Error,
                        title: format!("Invalid state type `{}`", f.ty.display_name()),
                        message: "`state` fields only support `Bool`, `Int`, `Text`, `Tile`, and `Asset<Kind>`.".to_owned(),
                        span: f.span,
                        quick_fix: None,
                    });
                    continue;
                }
                let sid = f.stable_id().to_owned();
                if !seen_state_ids.insert(sid.clone()) || states.contains_key(&f.name) {
                    diags.push(ScriptDiagnostic {
                        code: "PS0101".to_owned(),
                        severity: DiagnosticSeverity::Error,
                        title: format!("Duplicate state `{}`", f.name),
                        message: format!("Persistent state ID `{sid}` is declared more than once."),
                        span: f.name_span,
                        quick_fix: None,
                    });
                    continue;
                }
                if let Some(val) = eval_constant(&f.default_expr, &f.ty, &mut diags) {
                    states.insert(
                        f.name.clone(),
                        CompiledField {
                            authored_name: f.name.clone(),
                            stable_id: sid,
                            ty: f.ty.clone(),
                            default_value: val,
                            span: f.span,
                        },
                    );
                }
            }
            MemberDecl::Param(f) => {
                if !f.ty.is_durable() {
                    diags.push(ScriptDiagnostic {
                        code: "PS0104".to_owned(),
                        severity: DiagnosticSeverity::Error,
                        title: format!("Invalid param type `{}`", f.ty.display_name()),
                        message: "`param` fields only support `Bool`, `Int`, `Text`, `Tile`, and `Asset<Kind>`.".to_owned(),
                        span: f.span,
                        quick_fix: None,
                    });
                    continue;
                }
                if f.is_override {
                    let Some(inherited) = params.get(&f.name).cloned() else {
                        diags.push(ScriptDiagnostic {
                            code: "PS0107".to_owned(),
                            severity: DiagnosticSeverity::Error,
                            title: format!("`override param {}` has no parent param", f.name),
                            message: format!("Parent type does not declare `param {}`.", f.name),
                            span: f.name_span,
                            quick_fix: None,
                        });
                        continue;
                    };
                    if inherited.ty != f.ty {
                        diags.push(ScriptDiagnostic {
                            code: "PS0107".to_owned(),
                            severity: DiagnosticSeverity::Error,
                            title: format!("Override type mismatch on `{}`", f.name),
                            message: format!(
                                "Expected `{}`, found `{}`.",
                                inherited.ty.display_name(),
                                f.ty.display_name()
                            ),
                            span: f.span,
                            quick_fix: None,
                        });
                        continue;
                    }
                    if let Some(val) = eval_constant(&f.default_expr, &f.ty, &mut diags) {
                        params.insert(
                            f.name.clone(),
                            CompiledField {
                                authored_name: f.name.clone(),
                                stable_id: inherited.stable_id,
                                ty: f.ty.clone(),
                                default_value: val,
                                span: f.span,
                            },
                        );
                    }
                } else {
                    let sid = f.stable_id().to_owned();
                    if !seen_param_ids.insert(sid.clone()) || params.contains_key(&f.name) {
                        diags.push(ScriptDiagnostic {
                            code: "PS0101".to_owned(),
                            severity: DiagnosticSeverity::Error,
                            title: format!("Duplicate param `{}`", f.name),
                            message: format!(
                                "Parameter `{}` is already declared (use `override param` to change an inherited default).",
                                f.name
                            ),
                            span: f.name_span,
                            quick_fix: None,
                        });
                        continue;
                    }
                    if let Some(val) = eval_constant(&f.default_expr, &f.ty, &mut diags) {
                        params.insert(
                            f.name.clone(),
                            CompiledField {
                                authored_name: f.name.clone(),
                                stable_id: sid,
                                ty: f.ty.clone(),
                                default_value: val,
                                span: f.span,
                            },
                        );
                    }
                }
            }
            MemberDecl::Signal(SignalDecl {
                name,
                name_span,
                params: sig_params,
                ..
            }) => {
                let mut keys = BTreeSet::new();
                if let Some(key) = sig_params.iter().find(|p| !keys.insert(&p.name)) {
                    diags.push(ScriptDiagnostic {
                        code: "PS0101".to_owned(),
                        severity: DiagnosticSeverity::Error,
                        title: format!("Duplicate parameter `{}` on signal `{name}`", key.name),
                        message: "Give each signal argument a distinct name so a timer can store every value.".to_owned(),
                        span: key.name_span,
                        quick_fix: None,
                    });
                } else if let Some(trigger) = registry.resolve_trigger(name) {
                    diags.push(ScriptDiagnostic {
                        code: "PS0101".to_owned(),
                        severity: DiagnosticSeverity::Error,
                        title: format!("Signal `{name}` conflicts with trigger `{}`", trigger.id),
                        message:
                            "Choose a distinct signal name and update its handler and emit calls."
                                .to_owned(),
                        span: *name_span,
                        quick_fix: None,
                    });
                } else if signals.contains_key(name) {
                    diags.push(ScriptDiagnostic {
                        code: "PS0101".to_owned(),
                        severity: DiagnosticSeverity::Error,
                        title: format!("Duplicate signal `{name}`"),
                        message: format!("Signal `{name}` is already declared on this object."),
                        span: *name_span,
                        quick_fix: None,
                    });
                } else {
                    signals.insert(
                        name.clone(),
                        sig_params
                            .iter()
                            .map(|p| (p.name.clone(), p.ty.clone()))
                            .collect(),
                    );
                }
            }
            MemberDecl::Handler(h) => raw_handlers.push(h),
            MemberDecl::Proc(p) => {
                // The second `proc` with a name would silently replace the first.
                if raw_procs.iter().any(|seen| seen.name == p.name) {
                    diags.push(ScriptDiagnostic {
                        code: "PS0101".to_owned(),
                        severity: DiagnosticSeverity::Error,
                        title: format!("Duplicate proc `{}`", p.name),
                        message: "An object can declare each procedure once. Rename one, or \
                                  merge their bodies."
                            .to_owned(),
                        span: p.name_span,
                        quick_fix: None,
                    });
                } else {
                    raw_procs.push(p);
                }
            }
            MemberDecl::Verb(v) => {
                // The second `verb` with a name would silently replace the first.
                if raw_verbs.iter().any(|seen| seen.name == v.name) {
                    diags.push(ScriptDiagnostic {
                        code: "PS0101".to_owned(),
                        severity: DiagnosticSeverity::Error,
                        title: format!("Duplicate verb `{}`", v.name),
                        message: "An object can declare each verb once. Rename one, or merge \
                                  their bodies."
                            .to_owned(),
                        span: v.name_span,
                        quick_fix: None,
                    });
                } else {
                    raw_verbs.push(v);
                }
            }
        }
    }

    // Register procedure headers first so procedures and handlers can call each other regardless of order!
    let mut proc_headers: BTreeMap<String, ProcSig> = BTreeMap::new();
    for (pname, pkey) in &active_procs {
        if let Some(cp) = procs.get(pkey) {
            proc_headers.insert(pname.clone(), (cp.params.clone(), cp.return_type.clone()));
        }
    }
    for p in &raw_procs {
        let sig_params: Vec<(String, ScriptType)> = p
            .params
            .iter()
            .map(|tp| (tp.name.clone(), tp.ty.clone()))
            .collect();
        let inherited_key = parent.and_then(|par| par.active_procs.get(&p.name));
        if p.is_override && inherited_key.is_none() {
            diags.push(ScriptDiagnostic {
                code: "PS0107".to_owned(),
                severity: DiagnosticSeverity::Error,
                title: format!("`override proc {}` has no parent implementation", p.name),
                message: format!(
                    "No inherited procedure named `{}` exists to override.",
                    p.name
                ),
                span: p.name_span,
                quick_fix: None,
            });
        } else if !p.is_override && inherited_key.is_some() {
            diags.push(ScriptDiagnostic {
                code: "PS0107".to_owned(),
                severity: DiagnosticSeverity::Error,
                title: format!("Missing `override` on `{}`", p.name),
                message: format!(
                    "`{}` is inherited from `{}`; mark it `override proc {}`.",
                    p.name,
                    parent.map(|pa| pa.object_name.as_str()).unwrap_or("Parent"),
                    p.name
                ),
                span: p.name_span,
                quick_fix: None,
            });
        } else if let Some(ikey) = inherited_key
            && let Some(iproc) = parent.and_then(|par| par.procs.get(ikey))
            && (iproc.params != sig_params || iproc.return_type != p.return_type)
        {
            diags.push(ScriptDiagnostic {
                code: "PS0107".to_owned(),
                severity: DiagnosticSeverity::Error,
                title: format!("Incompatible override signature on `{}`", p.name),
                message: "Overridden procedures must match their parent parameter names, types, and return type.".to_owned(),
                span: p.name_span,
                quick_fix: None,
            });
        }
        let pkey = format!("{}::{}", ast.object.name, p.name);
        active_procs.insert(p.name.clone(), pkey);
        proc_headers.insert(p.name.clone(), (sig_params, p.return_type.clone()));
    }

    let checker = BodyChecker {
        used_queries: Default::default(),
        object_name: &ast.object.name,
        parent,
        registry,
        states: &states,
        params: &params,
        signals: &signals,
        proc_headers: &proc_headers,
        active_procs: &active_procs,
    };

    // Pass 2: Compile procedures
    for p in raw_procs {
        let mut locals = BTreeMap::new();
        for tp in &p.params {
            check_no_shadow(
                &tp.name,
                tp.name_span,
                &states,
                &params,
                &locals,
                &mut diags,
            );
            locals.insert(tp.name.clone(), tp.ty.clone());
        }
        let is_pure = p.return_type.is_some();
        let mut shared = false;
        let ir_body = checker.check_block(
            &format!("proc `{}`", p.name),
            &p.body,
            &mut locals,
            p.return_type.as_ref(),
            is_pure,
            &mut shared,
            &mut diags,
        );
        if let Some(ref ret_ty) = p.return_type
            && !block_guarantees_return(&ir_body)
        {
            diags.push(ScriptDiagnostic {
                code: "PS0106".to_owned(),
                severity: DiagnosticSeverity::Error,
                title: format!(
                    "`proc {}` may finish without returning `{}`",
                    p.name,
                    ret_ty.display_name()
                ),
                message:
                    "Value-returning procedures must `return` a value on every control-flow path."
                        .to_owned(),
                span: p.name_span,
                quick_fix: None,
            });
        }
        let pkey = format!("{}::{}", ast.object.name, p.name);
        procs.insert(
            pkey.clone(),
            CompiledProc {
                proc_key: pkey,
                name: p.name.clone(),
                params: p
                    .params
                    .iter()
                    .map(|tp| (tp.name.clone(), tp.ty.clone()))
                    .collect(),
                return_type: p.return_type.clone(),
                body: ir_body,
                uses_shared_world: shared,
                span: p.span,
            },
        );
    }

    // Pass 3: Compile event handlers (`on interact(player)` / `on signal(...)`)
    let mut seen_local_handlers = BTreeSet::new();
    for h in raw_handlers {
        let resolved: Option<(String, Vec<(String, ScriptType)>)> =
            if let Some(trig) = registry.resolve_trigger(&h.trigger) {
                Some((
                    trig.id.clone(),
                    trig.params
                        .iter()
                        .map(|ps| (ps.name.clone(), ps.ty.clone()))
                        .collect(),
                ))
            } else {
                signals
                    .get(&h.trigger)
                    .map(|sig| (h.trigger.clone(), sig.clone()))
            };

        let Some((canonical_id, expected_sig)) = resolved else {
            let mut cands: Vec<&str> = registry.triggers().map(|t| t.id.as_str()).collect();
            cands.push("interact");
            for s in signals.keys() {
                cands.push(s.as_str());
            }
            let fix = closest_match(&h.trigger, cands, 3).map(|sug| QuickFix {
                title: format!("Change to {sug}"),
                replacement: sug,
                replace_span: h.trigger_span,
            });
            diags.push(ScriptDiagnostic {
                code: "PS0103".to_owned(),
                severity: DiagnosticSeverity::Error,
                title: format!("Unknown trigger `{}`", h.trigger),
                message: format!(
                    "Trigger `{}` is not registered in BehaviorRegistry or declared as a `signal`.",
                    h.trigger
                ),
                span: h.trigger_span,
                quick_fix: fix,
            });
            continue;
        };

        if !seen_local_handlers.insert(canonical_id.clone()) {
            diags.push(ScriptDiagnostic {
                code: "PS0101".to_owned(),
                severity: DiagnosticSeverity::Error,
                title: format!("Duplicate handler for `{canonical_id}`"),
                message: "Combine both `on` blocks into a single handler.".to_owned(),
                span: h.trigger_span,
                quick_fix: None,
            });
            continue;
        }

        if h.params.len() != expected_sig.len() {
            diags.push(ScriptDiagnostic {
                code: "PS0104".to_owned(),
                severity: DiagnosticSeverity::Error,
                title: format!("Wrong parameter count on `on {}`", h.trigger),
                message: format!(
                    "`{}` provides {} parameter(s), but `{}` bound {}.",
                    h.trigger,
                    expected_sig.len(),
                    ast.object.name,
                    h.params.len()
                ),
                span: h.trigger_span,
                quick_fix: None,
            });
            continue;
        }

        let mut locals = BTreeMap::new();
        let mut bound_params = Vec::new();
        for (i, ((pname, pspan), (_, pty))) in h.params.iter().zip(expected_sig.iter()).enumerate()
        {
            // The trigger fixes each parameter's type; a written type must agree with it.
            if let Some(Some((written, wspan))) = h.param_types.get(i)
                && written != pty
            {
                diags.push(ScriptDiagnostic {
                    code: "PS0104".to_owned(),
                    severity: DiagnosticSeverity::Error,
                    title: format!(
                        "Handler parameter `{pname}` is `{}`, not `{}`",
                        pty.display_name(),
                        written.display_name()
                    ),
                    message: format!(
                        "`on {}` passes `{pname}` as `{}`. Write that type, or leave it out.",
                        h.trigger,
                        pty.display_name()
                    ),
                    span: *wspan,
                    quick_fix: Some(QuickFix {
                        title: format!("Change to {}", pty.display_name()),
                        replacement: pty.display_name(),
                        replace_span: *wspan,
                    }),
                });
            }
            check_no_shadow(pname, *pspan, &states, &params, &locals, &mut diags);
            locals.insert(pname.clone(), pty.clone());
            bound_params.push((pname.clone(), pty.clone()));
        }

        let mut shared = false;
        let ir_body = checker.check_block(
            &format!("on {}", h.trigger),
            &h.body,
            &mut locals,
            None,
            false,
            &mut shared,
            &mut diags,
        );
        handlers.insert(
            canonical_id.clone(),
            CompiledHandler {
                trigger_id: canonical_id,
                param_names: bound_params,
                body: ir_body,
                uses_shared_world: shared,
                span: h.span,
            },
        );
    }

    // Pass 4: Compile verbs
    for v in raw_verbs {
        if v.params.first().map(|p| &p.ty) != Some(&ScriptType::Entity) {
            diags.push(ScriptDiagnostic {
                code: "PS0104".to_owned(),
                severity: DiagnosticSeverity::Error,
                title: format!("`verb {}` must take initiating `Entity` first", v.name),
                message: "Declare the initiating player `Entity` as the first parameter of every public `verb`.".to_owned(),
                span: v.name_span,
                quick_fix: None,
            });
        }
        let mut locals = BTreeMap::new();
        for tp in &v.params {
            check_no_shadow(
                &tp.name,
                tp.name_span,
                &states,
                &params,
                &locals,
                &mut diags,
            );
            locals.insert(tp.name.clone(), tp.ty.clone());
        }
        let mut req_shared = false;
        let req_ir = checker.check_expr(
            &format!("verb `{}`", v.name),
            &v.require_expr,
            &locals,
            true,
            &mut req_shared,
            &mut diags,
        );
        if let Some(ref rq) = req_ir
            && rq.ty != ScriptType::Bool
        {
            diags.push(ScriptDiagnostic {
                code: "PS0104".to_owned(),
                severity: DiagnosticSeverity::Error,
                title: "`require` condition must be `Bool`".to_owned(),
                message: format!("Found `{}` instead of `Bool`.", rq.ty.display_name()),
                span: v.require_expr.span,
                quick_fix: None,
            });
        }
        let mut shared = false;
        let body_ir = checker.check_block(
            &format!("verb `{}`", v.name),
            &v.body,
            &mut locals,
            None,
            false,
            &mut shared,
            &mut diags,
        );
        if let Some(require_expr) = req_ir {
            verbs.insert(
                v.name.clone(),
                CompiledVerb {
                    name: v.name.clone(),
                    label: v.label.clone(),
                    params: v
                        .params
                        .iter()
                        .map(|tp| (tp.name.clone(), tp.ty.clone()))
                        .collect(),
                    require_expr,
                    body: body_ir,
                    span: v.span,
                },
            );
        }
    }

    if diags
        .iter()
        .any(|d| d.severity == DiagnosticSeverity::Error)
    {
        return (None, diags);
    }

    // A handler that calls a procedure that touches the shared world touches it too. Computed
    // on the linked maps, since bare procedure names dispatch through this object's overrides.
    let graph = ProcGraph::new(&procs, &active_procs);
    for (key, proc_) in &mut procs {
        proc_.uses_shared_world = graph.reaches_shared_from_proc(key);
    }
    for handler in handlers.values_mut() {
        handler.uses_shared_world = graph.reaches_shared(&handler.body);
    }

    // The parent hash already covers inherited queries. A new built-in used
    // by a procedure therefore invalidates all its dependents as well.
    let mut h = 0xcbf29ce484222325u64;
    h = hash_bytes(h, &SUPPORTED_LANGUAGE_MAJOR.to_le_bytes());
    let signatures = registry.artifact_schema_hash(&checker.used_queries.into_inner());
    h = hash_bytes(h, &signatures.to_le_bytes());
    if let Some(p) = parent {
        h = hash_bytes(h, &p.artifact_hash.to_le_bytes());
    }
    h = hash_bytes(h, source.as_bytes());

    (
        Some(CompiledBehavior {
            asset_id: asset_id.to_owned(),
            object_name: ast.object.name.clone(),
            artifact_hash: h,
            states,
            params,
            signals,
            handlers,
            procs,
            active_procs,
            verbs,
        }),
        diags,
    )
}

fn check_no_shadow(
    name: &str,
    span: Span,
    states: &BTreeMap<String, CompiledField>,
    params: &BTreeMap<String, CompiledField>,
    locals: &BTreeMap<String, ScriptType>,
    diags: &mut Vec<ScriptDiagnostic>,
) {
    if name == "self"
        || states.contains_key(name)
        || params.contains_key(name)
        || locals.contains_key(name)
    {
        diags.push(ScriptDiagnostic {
            code: "PS0101".to_owned(),
            severity: DiagnosticSeverity::Error,
            title: format!("Shadowed name `{name}`"),
            message: format!("`{name}` is already in scope; choose a distinct variable name."),
            span,
            quick_fix: None,
        });
    }
}

fn eval_constant(
    expr: &Expr,
    expected: &ScriptType,
    diags: &mut Vec<ScriptDiagnostic>,
) -> Option<ScriptValue> {
    let val = match (&expr.kind, expected) {
        (ExprKind::Bool(b), ScriptType::Bool) => Some(ScriptValue::Bool(*b)),
        (ExprKind::Int(n), ScriptType::Int) => Some(ScriptValue::Int(*n)),
        (
            ExprKind::Unary {
                op: UnaryOp::Neg,
                expr: inner,
            },
            ScriptType::Int,
        ) => match inner.kind {
            ExprKind::Int(n) => Some(ScriptValue::Int(-n)),
            _ => None,
        },
        (ExprKind::Text(s), ScriptType::Text) => Some(ScriptValue::Text(s.clone())),
        (ExprKind::TileLiteral { x, y }, ScriptType::Tile) => Some(ScriptValue::Tile([*x, *y])),
        (ExprKind::AssetLiteral(path), ScriptType::Asset(kind)) => Some(ScriptValue::Asset {
            kind: kind.clone(),
            path: path.clone(),
        }),
        _ => None,
    };
    if val.is_none() {
        diags.push(ScriptDiagnostic {
            code: "PS0104".to_owned(),
            severity: DiagnosticSeverity::Error,
            title: format!(
                "Expected compile-time `{}` constant",
                expected.display_name()
            ),
            message: format!(
                "Default values must be constant `{}` literals.",
                expected.display_name()
            ),
            span: expr.span,
            quick_fix: None,
        });
    }
    val
}

fn block_guarantees_return(stmts: &[IrStmt]) -> bool {
    for s in stmts {
        match s {
            IrStmt::Return { .. } => return true,
            IrStmt::If {
                then_branch,
                else_branch,
                ..
            } if !else_branch.is_empty()
                && block_guarantees_return(then_branch)
                && block_guarantees_return(else_branch) =>
            {
                return true;
            }
            _ => {}
        }
    }
    false
}

struct BodyChecker<'a> {
    used_queries: std::cell::RefCell<BTreeSet<&'a str>>,
    object_name: &'a str,
    parent: Option<&'a CompiledBehavior>,
    registry: &'a BehaviorRegistry,
    states: &'a BTreeMap<String, CompiledField>,
    params: &'a BTreeMap<String, CompiledField>,
    signals: &'a BTreeMap<String, Vec<(String, ScriptType)>>,
    proc_headers: &'a BTreeMap<String, ProcSig>,
    active_procs: &'a BTreeMap<String, String>,
}

impl<'a> BodyChecker<'a> {
    #[expect(clippy::too_many_arguments)]
    fn check_block(
        &self,
        scope_label: &str,
        stmts: &[Stmt],
        locals: &mut BTreeMap<String, ScriptType>,
        expected_return: Option<&ScriptType>,
        must_be_pure: bool,
        uses_shared: &mut bool,
        diags: &mut Vec<ScriptDiagnostic>,
    ) -> Vec<IrStmt> {
        let mut out = Vec::new();
        let saved_locals = locals.clone();

        for s in stmts {
            match &s.kind {
                StmtKind::Let {
                    name,
                    name_span,
                    value,
                } => {
                    check_no_shadow(name, *name_span, self.states, self.params, locals, diags);
                    if let Some(ir_v) = self.check_expr(
                        scope_label,
                        value,
                        locals,
                        must_be_pure,
                        uses_shared,
                        diags,
                    ) {
                        locals.insert(name.clone(), ir_v.ty.clone());
                        out.push(IrStmt::Let {
                            name: name.clone(),
                            value: ir_v,
                            span: s.span,
                        });
                    }
                }
                StmtKind::Set {
                    name,
                    name_span,
                    value,
                } => {
                    if must_be_pure {
                        diags.push(ScriptDiagnostic {
                            code: "PS0106".to_owned(),
                            severity: DiagnosticSeverity::Error,
                            title: "Pure procedure cannot mutate `state`".to_owned(),
                            message: "Value-returning procedures must be side-effect-free."
                                .to_owned(),
                            span: s.span,
                            quick_fix: None,
                        });
                    }
                    if self.params.contains_key(name) {
                        diags.push(ScriptDiagnostic {
                            code: "PS0104".to_owned(),
                            severity: DiagnosticSeverity::Error,
                            title: format!("Parameter `{name}` is read-only"),
                            message: "Declare `state` instead of `param` if this value changes at runtime.".to_owned(),
                            span: *name_span,
                            quick_fix: None,
                        });
                        continue;
                    }
                    let Some(st_field) = self.states.get(name) else {
                        let fix = closest_match(name, self.states.keys().map(String::as_str), 2)
                            .map(|sug| QuickFix {
                                title: format!("Change to {sug}"),
                                replacement: sug,
                                replace_span: *name_span,
                            });
                        diags.push(ScriptDiagnostic {
                            code: "PS0102".to_owned(),
                            severity: DiagnosticSeverity::Error,
                            title: format!("Unknown state `{name}`"),
                            message: format!(
                                "No `state {name}` is declared on `{}`.",
                                self.object_name
                            ),
                            span: *name_span,
                            quick_fix: fix,
                        });
                        continue;
                    };
                    if let Some(ir_v) = self.check_expr(
                        scope_label,
                        value,
                        locals,
                        must_be_pure,
                        uses_shared,
                        diags,
                    ) {
                        let ir_v = adopt_asset_kind(ir_v, &st_field.ty);
                        if ir_v.ty != st_field.ty {
                            diags.push(ScriptDiagnostic {
                                code: "PS0104".to_owned(),
                                severity: DiagnosticSeverity::Error,
                                title: format!("Type mismatch assigning to `{name}`"),
                                message: format!(
                                    "`{name}` has type `{}`, but expression has type `{}`.",
                                    st_field.ty.display_name(),
                                    ir_v.ty.display_name()
                                ),
                                span: value.span,
                                quick_fix: None,
                            });
                        } else {
                            out.push(IrStmt::SetState {
                                stable_id: st_field.stable_id.clone(),
                                value: ir_v,
                                span: s.span,
                            });
                        }
                    }
                }
                StmtKind::Say { text, recipient } => {
                    if must_be_pure {
                        diags.push(ScriptDiagnostic {
                            code: "PS0106".to_owned(),
                            severity: DiagnosticSeverity::Error,
                            title: "Pure procedure cannot execute `say`".to_owned(),
                            message: "Remove `-> ReturnType` or move `say` into an action proc."
                                .to_owned(),
                            span: s.span,
                            quick_fix: None,
                        });
                    }
                    let t_ir = self.check_expr(
                        scope_label,
                        text,
                        locals,
                        must_be_pure,
                        uses_shared,
                        diags,
                    );
                    let r_ir = self.check_expr(
                        scope_label,
                        recipient,
                        locals,
                        must_be_pure,
                        uses_shared,
                        diags,
                    );
                    if let (Some(ti), Some(ri)) = (t_ir, r_ir) {
                        if ti.ty != ScriptType::Text {
                            diags.push(ScriptDiagnostic {
                                code: "PS0104".to_owned(),
                                severity: DiagnosticSeverity::Error,
                                title: "`say` message must be `Text`".to_owned(),
                                message: format!(
                                    "Found `{}` instead of `Text`.",
                                    ti.ty.display_name()
                                ),
                                span: text.span,
                                quick_fix: None,
                            });
                        } else if ri.ty != ScriptType::Entity {
                            diags.push(ScriptDiagnostic {
                                code: "PS0104".to_owned(),
                                severity: DiagnosticSeverity::Error,
                                title: "`say ... to <recipient>` requires an `Entity`".to_owned(),
                                message: format!(
                                    "Found `{}` instead of `Entity`.",
                                    ri.ty.display_name()
                                ),
                                span: recipient.span,
                                quick_fix: None,
                            });
                        } else {
                            // `say text to player` lowers to `do patina.show_dialogue(text: text, to: player)`!
                            out.push(IrStmt::Action {
                                action_id: "patina.show_dialogue".to_owned(),
                                args: vec![("text".to_owned(), ti), ("to".to_owned(), ri)],
                                access: AccessFootprint::InstanceOnly,
                                span: s.span,
                            });
                        }
                    }
                }
                StmtKind::Do {
                    target,
                    target_span,
                    args,
                } => {
                    if must_be_pure {
                        diags.push(ScriptDiagnostic {
                            code: "PS0106".to_owned(),
                            severity: DiagnosticSeverity::Error,
                            title: "Pure procedure cannot stage `do` actions".to_owned(),
                            message: "Value-returning procedures cannot perform host actions."
                                .to_owned(),
                            span: s.span,
                            quick_fix: None,
                        });
                    }
                    let Some(act) = self.registry.action(target) else {
                        let fix = closest_match(
                            target,
                            self.registry.actions().map(|a| a.id.as_str()),
                            4,
                        )
                        .map(|sug| QuickFix {
                            title: format!("Change to {sug}"),
                            replacement: sug.clone(),
                            replace_span: *target_span,
                        });
                        let did_you_mean = fix
                            .as_ref()
                            .map(|f| format!(" Did you mean `{}`?", f.replacement))
                            .unwrap_or_default();
                        diags.push(ScriptDiagnostic {
                            code: "PS0103".to_owned(),
                            severity: DiagnosticSeverity::Error,
                            title: format!("Unknown action `{target}`"),
                            message: format!(
                                "Action `{target}` is not registered in BehaviorRegistry.{did_you_mean}"
                            ),
                            span: *target_span,
                            quick_fix: fix,
                        });
                        continue;
                    };
                    if act.access == AccessFootprint::SharedWorld {
                        *uses_shared = true;
                    }
                    if let Some(bound) = self.bind_named_args(
                        scope_label,
                        target,
                        *target_span,
                        args,
                        &act.params,
                        locals,
                        must_be_pure,
                        uses_shared,
                        diags,
                    ) {
                        out.push(IrStmt::Action {
                            action_id: act.id.clone(),
                            args: bound,
                            access: act.access,
                            span: s.span,
                        });
                    }
                }
                StmtKind::Call {
                    target,
                    target_span,
                    args,
                } => {
                    let resolved_proc: Option<ResolvedProcSig> =
                        if let Some(rest) = target.strip_prefix("super.") {
                            self.parent.and_then(|par| {
                                let pkey = par.active_procs.get(rest)?;
                                let cp = par.procs.get(pkey)?;
                                Some((pkey.clone(), cp.params.clone(), cp.return_type.clone()))
                            })
                        } else {
                            self.proc_headers.get(target).and_then(|(ps, rt)| {
                                let _ = self.active_procs.get(target)?;
                                // Bare name enables virtual dispatch on `override proc` in derived objects!
                                Some((target.clone(), ps.clone(), rt.clone()))
                            })
                        };

                    let Some((pkey, pparams, ret_ty)) = resolved_proc else {
                        let fix =
                            closest_match(target, self.proc_headers.keys().map(String::as_str), 3)
                                .map(|sug| QuickFix {
                                    title: format!("Change to {sug}"),
                                    replacement: sug,
                                    replace_span: *target_span,
                                });
                        diags.push(ScriptDiagnostic {
                            code: "PS0102".to_owned(),
                            severity: DiagnosticSeverity::Error,
                            title: format!("Unknown procedure `{target}`"),
                            message: format!(
                                "No `proc {target}` is defined on `{}`.",
                                self.object_name
                            ),
                            span: *target_span,
                            quick_fix: fix,
                        });
                        continue;
                    };

                    if must_be_pure && ret_ty.is_none() {
                        diags.push(ScriptDiagnostic {
                            code: "PS0106".to_owned(),
                            severity: DiagnosticSeverity::Error,
                            title: format!("Pure procedure cannot `call {target}`"),
                            message: "Action procedures may have side effects.".to_owned(),
                            span: *target_span,
                            quick_fix: None,
                        });
                    }

                    let specs: Vec<ParamSpec> = pparams
                        .into_iter()
                        .map(|(n, ty)| ParamSpec {
                            name: n,
                            ty,
                            default_value: None,
                            help: String::new(),
                        })
                        .collect();
                    if let Some(bound) = self.bind_named_args(
                        scope_label,
                        target,
                        *target_span,
                        args,
                        &specs,
                        locals,
                        must_be_pure,
                        uses_shared,
                        diags,
                    ) {
                        out.push(IrStmt::CallProc {
                            proc_key: pkey,
                            args: bound,
                            span: s.span,
                        });
                    }
                }
                StmtKind::Return { value } => match (expected_return, value) {
                    (None, None) => out.push(IrStmt::Return {
                        value: None,
                        span: s.span,
                    }),
                    (None, Some(v)) => {
                        diags.push(ScriptDiagnostic {
                            code: "PS0106".to_owned(),
                            severity: DiagnosticSeverity::Error,
                            title: "Unexpected return value".to_owned(),
                            message: format!("{scope_label} does not declare a `-> ReturnType`."),
                            span: v.span,
                            quick_fix: None,
                        });
                    }
                    (Some(exp), None) => {
                        diags.push(ScriptDiagnostic {
                            code: "PS0106".to_owned(),
                            severity: DiagnosticSeverity::Error,
                            title: format!(
                                "Expected `return` value of type `{}`",
                                exp.display_name()
                            ),
                            message: "Provide an expression after `return`.".to_owned(),
                            span: s.span,
                            quick_fix: None,
                        });
                    }
                    (Some(exp), Some(v)) => {
                        if let Some(ir_v) = self.check_expr(
                            scope_label,
                            v,
                            locals,
                            must_be_pure,
                            uses_shared,
                            diags,
                        ) {
                            let ir_v = adopt_asset_kind(ir_v, exp);
                            if &ir_v.ty != exp {
                                diags.push(ScriptDiagnostic {
                                    code: "PS0104".to_owned(),
                                    severity: DiagnosticSeverity::Error,
                                    title: "Return type mismatch".to_owned(),
                                    message: format!(
                                        "Expected `{}`, found `{}`.",
                                        exp.display_name(),
                                        ir_v.ty.display_name()
                                    ),
                                    span: v.span,
                                    quick_fix: None,
                                });
                            } else {
                                out.push(IrStmt::Return {
                                    value: Some(ir_v),
                                    span: s.span,
                                });
                            }
                        }
                    }
                },
                StmtKind::AfterTicksEmit {
                    delay,
                    trigger,
                    trigger_span,
                    args,
                } => {
                    if must_be_pure {
                        diags.push(ScriptDiagnostic {
                            code: "PS0106".to_owned(),
                            severity: DiagnosticSeverity::Error,
                            title: "Pure procedure cannot schedule timers".to_owned(),
                            message: "Timers mutate instance scheduling state.".to_owned(),
                            span: s.span,
                            quick_fix: None,
                        });
                    }
                    let delay_ir = self.check_expr(
                        scope_label,
                        delay,
                        locals,
                        must_be_pure,
                        uses_shared,
                        diags,
                    );
                    if let Some(ref d) = delay_ir
                        && d.ty != ScriptType::Int
                    {
                        diags.push(ScriptDiagnostic {
                            code: "PS0104".to_owned(),
                            severity: DiagnosticSeverity::Error,
                            title: "Timer delay must be `Int` ticks".to_owned(),
                            message: format!("Found `{}` instead of `Int`.", d.ty.display_name()),
                            span: delay.span,
                            quick_fix: None,
                        });
                    }

                    let Some(sig_params) = self.signals.get(trigger) else {
                        diags.push(ScriptDiagnostic {
                            code: "PS0103".to_owned(),
                            severity: DiagnosticSeverity::Error,
                            title: format!("Unknown local signal `{trigger}`"),
                            message: format!(
                                "Declare `signal {trigger}()` on `{}` before scheduling it with `after ... ticks emit`.",
                                self.object_name
                            ),
                            span: *trigger_span,
                            quick_fix: None,
                        });
                        continue;
                    };

                    // Reject transient `Entity` values in timer payloads at compile time (`SCRIPTING_DESIGN.md` line 122)!
                    let mut has_transient_entity = false;
                    for (pname, pty) in sig_params {
                        if !pty.is_durable() {
                            has_transient_entity = true;
                            diags.push(ScriptDiagnostic {
                                code: "PS0105".to_owned(),
                                severity: DiagnosticSeverity::Error,
                                title: format!("Transient `{}` not allowed in timer payload", pty.display_name()),
                                message: format!(
                                    "Timer argument `{pname}` has transient type `{}`; timers only store durable `Bool`, `Int`, `Text`, `Tile`, or `Asset` values.",
                                    pty.display_name()
                                ),
                                span: *trigger_span,
                                quick_fix: None,
                            });
                        }
                    }

                    let specs: Vec<ParamSpec> = sig_params
                        .iter()
                        .map(|(n, ty)| ParamSpec {
                            name: n.clone(),
                            ty: ty.clone(),
                            default_value: None,
                            help: String::new(),
                        })
                        .collect();
                    if let (Some(d_ir), Some(bound)) = (
                        delay_ir,
                        self.bind_named_args(
                            scope_label,
                            trigger,
                            *trigger_span,
                            args,
                            &specs,
                            locals,
                            must_be_pure,
                            uses_shared,
                            diags,
                        ),
                    ) && !has_transient_entity
                    {
                        out.push(IrStmt::ScheduleTimer {
                            delay: d_ir,
                            trigger_id: trigger.clone(),
                            args: bound,
                            span: s.span,
                        });
                    }
                }
                StmtKind::Repeat { count, body } => {
                    let c_ir = self.check_expr(
                        scope_label,
                        count,
                        locals,
                        must_be_pure,
                        uses_shared,
                        diags,
                    );
                    if let Some(ref ci) = c_ir
                        && ci.ty != ScriptType::Int
                    {
                        diags.push(ScriptDiagnostic {
                            code: "PS0104".to_owned(),
                            severity: DiagnosticSeverity::Error,
                            title: "`repeat` count must be `Int`".to_owned(),
                            message: format!("Found `{}` instead of `Int`.", ci.ty.display_name()),
                            span: count.span,
                            quick_fix: None,
                        });
                    }
                    let mut inner_locals = locals.clone();
                    let body_ir = self.check_block(
                        scope_label,
                        body,
                        &mut inner_locals,
                        expected_return,
                        must_be_pure,
                        uses_shared,
                        diags,
                    );
                    if let Some(ci) = c_ir {
                        out.push(IrStmt::Repeat {
                            count: ci,
                            body: body_ir,
                            span: s.span,
                        });
                    }
                }
                StmtKind::If {
                    cond,
                    then_branch,
                    else_branch,
                } => {
                    let c_ir = self.check_expr(
                        scope_label,
                        cond,
                        locals,
                        must_be_pure,
                        uses_shared,
                        diags,
                    );
                    if let Some(ref ci) = c_ir
                        && ci.ty != ScriptType::Bool
                    {
                        diags.push(ScriptDiagnostic {
                            code: "PS0104".to_owned(),
                            severity: DiagnosticSeverity::Error,
                            title: "`if` condition must be `Bool`".to_owned(),
                            message: format!("Found `{}` instead of `Bool`.", ci.ty.display_name()),
                            span: cond.span,
                            quick_fix: None,
                        });
                    }
                    let mut then_locals = locals.clone();
                    let then_ir = self.check_block(
                        scope_label,
                        then_branch,
                        &mut then_locals,
                        expected_return,
                        must_be_pure,
                        uses_shared,
                        diags,
                    );
                    let mut else_locals = locals.clone();
                    let else_ir = self.check_block(
                        scope_label,
                        else_branch,
                        &mut else_locals,
                        expected_return,
                        must_be_pure,
                        uses_shared,
                        diags,
                    );
                    if let Some(ci) = c_ir {
                        out.push(IrStmt::If {
                            cond: ci,
                            then_branch: then_ir,
                            else_branch: else_ir,
                            span: s.span,
                        });
                    }
                }
            }
        }

        *locals = saved_locals;
        out
    }

    #[expect(clippy::too_many_arguments)]
    fn bind_named_args(
        &self,
        scope_label: &str,
        callee: &str,
        callee_span: Span,
        args: &[NamedArg],
        specs: &[ParamSpec],
        locals: &BTreeMap<String, ScriptType>,
        must_be_pure: bool,
        uses_shared: &mut bool,
        diags: &mut Vec<ScriptDiagnostic>,
    ) -> Option<Vec<(String, IrExpr)>> {
        // Evaluate arguments in source order (`SCRIPTING_DESIGN.md` line 126), while checking uniqueness & types!
        let mut seen = BTreeSet::new();
        let mut evaluated = Vec::with_capacity(args.len());
        let mut ok = true;

        for arg in args {
            if !seen.insert(arg.name.clone()) {
                diags.push(ScriptDiagnostic {
                    code: "PS0104".to_owned(),
                    severity: DiagnosticSeverity::Error,
                    title: format!("Duplicate argument `{}`", arg.name),
                    message: format!(
                        "Argument `{}` was supplied twice in call to `{callee}`.",
                        arg.name
                    ),
                    span: arg.name_span,
                    quick_fix: None,
                });
                ok = false;
                continue;
            }
            let Some(spec) = specs.iter().find(|p| p.name == arg.name) else {
                let fix =
                    closest_match(&arg.name, specs.iter().map(|s| s.name.as_str()), 2).map(|sug| {
                        QuickFix {
                            title: format!("Change to {sug}"),
                            replacement: sug,
                            replace_span: arg.name_span,
                        }
                    });
                diags.push(ScriptDiagnostic {
                    code: "PS0104".to_owned(),
                    severity: DiagnosticSeverity::Error,
                    title: format!("Unknown argument `{}` on `{callee}`", arg.name),
                    message: format!(
                        "`{callee}` does not accept an argument named `{}`.",
                        arg.name
                    ),
                    span: arg.name_span,
                    quick_fix: fix,
                });
                ok = false;
                continue;
            };
            if let Some(ir_v) = self.check_expr(
                scope_label,
                &arg.value,
                locals,
                must_be_pure,
                uses_shared,
                diags,
            ) {
                let ir_v = adopt_asset_kind(ir_v, &spec.ty);
                if ir_v.ty != spec.ty {
                    diags.push(ScriptDiagnostic {
                        code: "PS0104".to_owned(),
                        severity: DiagnosticSeverity::Error,
                        title: format!("Argument `{}` type mismatch", arg.name),
                        message: format!(
                            "`{callee}({}: ...)` expects `{}`, found `{}`.",
                            arg.name,
                            spec.ty.display_name(),
                            ir_v.ty.display_name()
                        ),
                        span: arg.value.span,
                        quick_fix: None,
                    });
                    ok = false;
                } else {
                    evaluated.push((arg.name.clone(), ir_v));
                }
            } else {
                ok = false;
            }
        }

        // Fill any omitted defaulted parameters at the end
        for spec in specs {
            if !seen.contains(&spec.name) {
                if let Some(ref def) = spec.default_value {
                    evaluated.push((
                        spec.name.clone(),
                        IrExpr {
                            kind: IrExprKind::Const(def.clone()),
                            ty: spec.ty.clone(),
                            span: callee_span,
                        },
                    ));
                } else {
                    diags.push(ScriptDiagnostic {
                        code: "PS0104".to_owned(),
                        severity: DiagnosticSeverity::Error,
                        title: format!("Missing required argument `{}`", spec.name),
                        message: format!(
                            "Call to `{callee}` requires `{}: {}`.",
                            spec.name,
                            spec.ty.display_name()
                        ),
                        span: callee_span,
                        quick_fix: None,
                    });
                    ok = false;
                }
            }
        }

        ok.then_some(evaluated)
    }

    fn check_expr(
        &self,
        scope_label: &str,
        expr: &Expr,
        locals: &BTreeMap<String, ScriptType>,
        must_be_pure: bool,
        uses_shared: &mut bool,
        diags: &mut Vec<ScriptDiagnostic>,
    ) -> Option<IrExpr> {
        match &expr.kind {
            ExprKind::Bool(b) => Some(IrExpr {
                kind: IrExprKind::Const(ScriptValue::Bool(*b)),
                ty: ScriptType::Bool,
                span: expr.span,
            }),
            ExprKind::Int(n) => Some(IrExpr {
                kind: IrExprKind::Const(ScriptValue::Int(*n)),
                ty: ScriptType::Int,
                span: expr.span,
            }),
            ExprKind::Text(s) => Some(IrExpr {
                kind: IrExprKind::Const(ScriptValue::Text(s.clone())),
                ty: ScriptType::Text,
                span: expr.span,
            }),
            ExprKind::SelfEntity => Some(IrExpr {
                kind: IrExprKind::SelfEntity,
                ty: ScriptType::Entity,
                span: expr.span,
            }),
            ExprKind::TileLiteral { x, y } => Some(IrExpr {
                kind: IrExprKind::Const(ScriptValue::Tile([*x, *y])),
                ty: ScriptType::Tile,
                span: expr.span,
            }),
            ExprKind::AssetLiteral(path) => Some(IrExpr {
                kind: IrExprKind::Const(ScriptValue::Asset {
                    kind: ASSET_ANY.to_owned(),
                    path: path.clone(),
                }),
                ty: ScriptType::Asset(ASSET_ANY.to_owned()),
                span: expr.span,
            }),
            ExprKind::Ident(name) => {
                if let Some(ty) = locals.get(name) {
                    return Some(IrExpr {
                        kind: IrExprKind::ReadLocal(name.clone()),
                        ty: ty.clone(),
                        span: expr.span,
                    });
                }
                if let Some(pf) = self.params.get(name) {
                    return Some(IrExpr {
                        kind: IrExprKind::ReadParam(pf.stable_id.clone()),
                        ty: pf.ty.clone(),
                        span: expr.span,
                    });
                }
                if let Some(sf) = self.states.get(name) {
                    return Some(IrExpr {
                        kind: IrExprKind::ReadState(sf.stable_id.clone()),
                        ty: sf.ty.clone(),
                        span: expr.span,
                    });
                }

                // Suggest closest in-scope variable, parameter, or state (`#215` / `script-editor-broken-play-dark.png`)!
                let mut scope_names: Vec<&str> = locals.keys().map(String::as_str).collect();
                scope_names.extend(self.params.keys().map(String::as_str));
                scope_names.extend(self.states.keys().map(String::as_str));
                scope_names.push("self");

                let fix = closest_match(name, scope_names.iter().copied(), 2).map(|sug| QuickFix {
                    title: format!("Change to {sug}"),
                    replacement: sug,
                    replace_span: expr.span,
                });
                let hint = if locals.len() == 1 {
                    let only = locals.keys().next().map(String::as_str).unwrap_or("player");
                    format!(
                        "Nothing called `{name}` exists in {scope_label}. Its input is `{only}`."
                    )
                } else {
                    format!("Nothing called `{name}` exists in {scope_label}.")
                };

                diags.push(ScriptDiagnostic {
                    code: "PS0102".to_owned(),
                    severity: DiagnosticSeverity::Error,
                    title: format!("Unknown name `{name}`"),
                    message: hint,
                    span: expr.span,
                    quick_fix: fix,
                });
                None
            }
            ExprKind::Unary { op, expr: inner } => {
                let ir_in =
                    self.check_expr(scope_label, inner, locals, must_be_pure, uses_shared, diags)?;
                match op {
                    UnaryOp::Not => {
                        if ir_in.ty != ScriptType::Bool {
                            diags.push(ScriptDiagnostic {
                                code: "PS0104".to_owned(),
                                severity: DiagnosticSeverity::Error,
                                title: "`not` requires a `Bool` operand".to_owned(),
                                message: format!("Found `{}`.", ir_in.ty.display_name()),
                                span: inner.span,
                                quick_fix: None,
                            });
                            return None;
                        }
                        Some(IrExpr {
                            kind: IrExprKind::Unary {
                                op: *op,
                                expr: Box::new(ir_in),
                            },
                            ty: ScriptType::Bool,
                            span: expr.span,
                        })
                    }
                    UnaryOp::Neg => {
                        if ir_in.ty != ScriptType::Int {
                            diags.push(ScriptDiagnostic {
                                code: "PS0104".to_owned(),
                                severity: DiagnosticSeverity::Error,
                                title: "Unary `-` requires an `Int` operand".to_owned(),
                                message: format!("Found `{}`.", ir_in.ty.display_name()),
                                span: inner.span,
                                quick_fix: None,
                            });
                            return None;
                        }
                        Some(IrExpr {
                            kind: IrExprKind::Unary {
                                op: *op,
                                expr: Box::new(ir_in),
                            },
                            ty: ScriptType::Int,
                            span: expr.span,
                        })
                    }
                }
            }
            ExprKind::Binary { op, lhs, rhs } => {
                let l =
                    self.check_expr(scope_label, lhs, locals, must_be_pure, uses_shared, diags)?;
                let r =
                    self.check_expr(scope_label, rhs, locals, must_be_pure, uses_shared, diags)?;
                // `key == asset("keys/b.key")`: the literal takes the other side's asset kind.
                let (l, r) = if matches!(op, BinOp::Eq | BinOp::Ne) {
                    let l = adopt_asset_kind(l, &r.ty);
                    let r = adopt_asset_kind(r, &l.ty);
                    (l, r)
                } else {
                    (l, r)
                };
                let out_ty = match op {
                    BinOp::Or | BinOp::And => {
                        if l.ty != ScriptType::Bool || r.ty != ScriptType::Bool {
                            diags.push(ScriptDiagnostic {
                                code: "PS0104".to_owned(),
                                severity: DiagnosticSeverity::Error,
                                title: "Boolean operator requires `Bool` operands".to_owned(),
                                message: format!(
                                    "Found `{}` and `{}`.",
                                    l.ty.display_name(),
                                    r.ty.display_name()
                                ),
                                span: expr.span,
                                quick_fix: None,
                            });
                            return None;
                        }
                        ScriptType::Bool
                    }
                    BinOp::Eq | BinOp::Ne => {
                        if l.ty != r.ty {
                            diags.push(ScriptDiagnostic {
                                code: "PS0104".to_owned(),
                                severity: DiagnosticSeverity::Error,
                                title: "Cannot compare values of different types".to_owned(),
                                message: format!(
                                    "Left side is `{}`, right side is `{}` (no implicit conversions).",
                                    l.ty.display_name(),
                                    r.ty.display_name()
                                ),
                                span: expr.span,
                                quick_fix: None,
                            });
                            return None;
                        }
                        ScriptType::Bool
                    }
                    BinOp::Lt | BinOp::Le | BinOp::Gt | BinOp::Ge => {
                        if l.ty != ScriptType::Int || r.ty != ScriptType::Int {
                            diags.push(ScriptDiagnostic {
                                code: "PS0104".to_owned(),
                                severity: DiagnosticSeverity::Error,
                                title: "Ordered comparison requires `Int` operands".to_owned(),
                                message: format!(
                                    "Found `{}` and `{}`.",
                                    l.ty.display_name(),
                                    r.ty.display_name()
                                ),
                                span: expr.span,
                                quick_fix: None,
                            });
                            return None;
                        }
                        ScriptType::Bool
                    }
                    BinOp::Add | BinOp::Sub | BinOp::Mul | BinOp::Div | BinOp::Rem => {
                        if l.ty != ScriptType::Int || r.ty != ScriptType::Int {
                            diags.push(ScriptDiagnostic {
                                code: "PS0104".to_owned(),
                                severity: DiagnosticSeverity::Error,
                                title: "Arithmetic requires `Int` operands".to_owned(),
                                message: format!(
                                    "Found `{}` and `{}` (implicit numeric/text conversions are disallowed).",
                                    l.ty.display_name(),
                                    r.ty.display_name()
                                ),
                                span: expr.span,
                                quick_fix: None,
                            });
                            return None;
                        }
                        ScriptType::Int
                    }
                };
                Some(IrExpr {
                    kind: IrExprKind::Binary {
                        op: *op,
                        lhs: Box::new(l),
                        rhs: Box::new(r),
                    },
                    ty: out_ty,
                    span: expr.span,
                })
            }
            ExprKind::Call {
                target,
                target_span,
                args,
            } => {
                // Namespace dot => registry query (`inventory.count(...)`); bare name => pure proc on `self`!
                if target.contains('.') && !target.starts_with("super.") {
                    let Some(q) = self.registry.query(target) else {
                        let fix = closest_match(
                            target,
                            self.registry.queries().map(|qd| qd.id.as_str()),
                            4,
                        )
                        .map(|sug| QuickFix {
                            title: format!("Change to {sug}"),
                            replacement: sug,
                            replace_span: *target_span,
                        });
                        diags.push(ScriptDiagnostic {
                            code: "PS0103".to_owned(),
                            severity: DiagnosticSeverity::Error,
                            title: format!("Unknown query `{target}`"),
                            message: format!(
                                "Query `{target}` is not registered in BehaviorRegistry."
                            ),
                            span: *target_span,
                            quick_fix: fix,
                        });
                        return None;
                    };
                    self.used_queries.borrow_mut().insert(&q.id);
                    if q.access == AccessFootprint::SharedWorld {
                        *uses_shared = true;
                    }
                    let bound = self.bind_named_args(
                        scope_label,
                        target,
                        *target_span,
                        args,
                        &q.params,
                        locals,
                        must_be_pure,
                        uses_shared,
                        diags,
                    )?;
                    Some(IrExpr {
                        kind: IrExprKind::Query {
                            query_id: q.id.clone(),
                            args: bound,
                            access: q.access,
                        },
                        ty: q.return_type.clone(),
                        span: expr.span,
                    })
                } else {
                    let resolved: Option<ResolvedProcSig> =
                        if let Some(rest) = target.strip_prefix("super.") {
                            self.parent.and_then(|par| {
                                let pk = par.active_procs.get(rest)?;
                                let cp = par.procs.get(pk)?;
                                Some((pk.clone(), cp.params.clone(), cp.return_type.clone()))
                            })
                        } else {
                            self.proc_headers.get(target).and_then(|(ps, rt)| {
                                let _ = self.active_procs.get(target)?;
                                Some((target.clone(), ps.clone(), rt.clone()))
                            })
                        };
                    let Some((pkey, pparams, Some(ret_ty))) = resolved else {
                        diags.push(ScriptDiagnostic {
                            code: "PS0106".to_owned(),
                            severity: DiagnosticSeverity::Error,
                            title: format!("`{target}` is not a value-returning procedure"),
                            message: "Only pure procedures declaring `-> Type` or namespaced registry queries can appear in expressions.".to_owned(),
                            span: *target_span,
                            quick_fix: None,
                        });
                        return None;
                    };
                    let specs: Vec<ParamSpec> = pparams
                        .into_iter()
                        .map(|(n, ty)| ParamSpec {
                            name: n,
                            ty,
                            default_value: None,
                            help: String::new(),
                        })
                        .collect();
                    let bound = self.bind_named_args(
                        scope_label,
                        target,
                        *target_span,
                        args,
                        &specs,
                        locals,
                        must_be_pure,
                        uses_shared,
                        diags,
                    )?;
                    Some(IrExpr {
                        kind: IrExprKind::PureProc {
                            proc_key: pkey,
                            args: bound,
                        },
                        ty: ret_ty,
                        span: expr.span,
                    })
                }
            }
        }
    }
}
