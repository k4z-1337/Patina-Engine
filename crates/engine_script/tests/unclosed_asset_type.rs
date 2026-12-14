//! An asset type left without its `>` (`Asset<Key`), in any type position (a state or param, a
//! signal's, procedure's, verb's or handler's parameter, a procedure's result), is refused:
//! PS0001 "Expected `>`" / "Close asset type with `>`." where the `>` was expected, as a list's
//! `)` is (items 176 and 177), and read on as if it were there. An asset type with a kind is
//! written `Asset<Kind>` (the compiler's own messages and type text; `Asset` alone, read as
//! `Asset<Any>`, still compiles, filed). It used to compile as if closed (item 180). One
//! diagnostic per type left open; a missing kind is told as before, and every closed type compiles
//! as before; a `>` written against its `=`, once refused, now compiles as its spaced twin does
//! (item 184, in `glued_asset_type.rs`).
#![forbid(unsafe_code)]

use engine_script::ast::MemberDecl;
use engine_script::types::ScriptType;
use engine_script::{BehaviorRegistry, CompileResult, compile_pscript, parse_pscript};

fn compile(source: &str) -> CompileResult {
    compile_pscript(
        "behaviors/guide.pscript",
        source,
        &BehaviorRegistry::with_patina_defaults(),
    )
}

/// (code, title, message, line, column, the text its bytes cover, end line, end column).
type Told = (String, String, String, u32, u32, String, u32, u32);

fn told(source: &str) -> Vec<Told> {
    compile(source)
        .diagnostics
        .iter()
        .map(|d| {
            let s = d.span;
            let text = &source[usize::try_from(s.start).unwrap()..usize::try_from(s.end).unwrap()];
            (
                d.code.clone(),
                d.title.clone(),
                d.message.clone(),
                s.line,
                s.col,
                text.to_owned(),
                s.end_line,
                s.end_col,
            )
        })
        .collect()
}

/// The line and column of byte `at`, counted from the text itself (one column per character,
/// none for `\r`).
fn place_of(source: &str, at: usize) -> (u32, u32) {
    let before = &source[..at];
    let line = before.matches('\n').count() + 1;
    let start = before.rfind('\n').map_or(0, |i| i + 1);
    let col = before[start..].chars().filter(|c| *c != '\r').count() + 1;
    (u32::try_from(line).unwrap(), u32::try_from(col).unwrap())
}

fn syntax(title: &str, message: &str, line: u32, col: u32, at: &str) -> Told {
    let width = u32::try_from(at.chars().count()).unwrap();
    (
        "PS0001".to_owned(),
        title.to_owned(),
        message.to_owned(),
        line,
        col,
        at.to_owned(),
        line,
        col + width,
    )
}

fn unclosed_object(line: u32, col: u32) -> Told {
    syntax(
        "Unclosed `object A`",
        "Add `end` at the bottom of the object definition.",
        line,
        col,
        "",
    )
}

fn object(body: &str) -> String {
    format!("object A\n{body}\nend\n")
}

fn unclosed(line: u32, col: u32, at: &str) -> Told {
    syntax("Expected `>`", "Close asset type with `>`.", line, col, at)
}

fn no_equals(line: u32, col: u32, at: &str) -> Told {
    syntax("Expected `=`", "Add `= <value>` here.", line, col, at)
}

const KEY: &str = "asset(\"keys/a.key\")";

/// Each source's one diagnostic, where the `>` was expected, its place counted from the text too.
#[test]
fn an_asset_type_left_open_is_refused_where_its_closing_angle_was_expected() {
    let state = object(&format!("  state k: Asset<Key = {KEY}"));
    for (source, line, col, at) in [
        (state.clone(), 2, 22, "="),
        (state.replace('\n', "\r\n"), 2, 22, "="),
        (format!("\u{feff}{state}"), 2, 22, "="),
        (object(&format!("  param k: Asset<Key = {KEY}")), 2, 22, "="),
        (
            object(&format!(
                "  @id(\"old\")\n  override param k: Asset<Key = {KEY}"
            )),
            3,
            31,
            "=",
        ),
        (
            object(&format!("  param k: Asset<Item = {KEY}")),
            2,
            23,
            "=",
        ),
        (
            object(&format!("  param k: Asset<Key\t= {KEY} # c")),
            2,
            22,
            "=",
        ),
        (object("  signal got(k: Asset<Key)"), 2, 26, ")"),
        (object("  signal got(k: Asset<Key, n: Int)"), 2, 26, ","),
        (
            object("  proc f(k: Asset<Key) -> Bool\n    return true\n  end"),
            2,
            22,
            ")",
        ),
        (
            object(&format!("  proc f() -> Asset<Key\n    return {KEY}\n  end")),
            2,
            24,
            "\n",
        ),
        (
            object(&format!(
                "  proc f() -> Asset<Key # c\n    return {KEY}\n  end"
            )),
            2,
            28,
            "\n",
        ),
        (
            object(
                "  verb use(player: Entity, k: Asset<Key) label \"Use\"\n    require true\n  end",
            ),
            2,
            40,
            ")",
        ),
        (
            object(
                "  signal got(k: Asset<Key>)\n  on got(k: Asset<Key)\n    say \"x\" to self\n  end",
            ),
            3,
            22,
            ")",
        ),
    ] {
        let result = compile(&source);
        assert!(result.artifact.is_none(), "{source:?}");
        assert_eq!(told(&source), [unclosed(line, col, at)], "{source:?}");
        let start = usize::try_from(result.diagnostics[0].span.start).unwrap();
        assert_eq!(place_of(&source, start), (line, col), "{source:?}");
    }
}

/// Each `>` left out is told once, and the other errors are told as before.
#[test]
fn an_asset_type_left_open_beside_other_errors() {
    for (source, expected) in [
        // Its `=` missing too: both told at the line break (after the comment, at the break).
        (
            object("  param k: Asset<Key # c"),
            vec![unclosed(2, 25, "\n"), no_equals(2, 25, "\n")],
        ),
        (
            object("  param k: Asset<Key"),
            vec![unclosed(2, 21, "\n"), no_equals(2, 21, "\n")],
        ),
        (
            "object A\n  param k: Asset<Key".to_owned(),
            vec![
                unclosed(2, 21, ""),
                no_equals(2, 21, ""),
                unclosed_object(2, 21),
            ],
        ),
        (
            object(&format!("  param k: Asset<Key Item> = {KEY}")),
            vec![unclosed(2, 22, "Item"), no_equals(2, 22, "Item")],
        ),
        (
            object(&format!("  param k: Asset<Key< = {KEY}")),
            vec![unclosed(2, 21, "<"), no_equals(2, 21, "<")],
        ),
        // A default of another type is a type error, told once the file parses (as before).
        (
            object("  param k: Asset<Key = 3"),
            vec![unclosed(2, 22, "=")],
        ),
        (
            object("  signal got(k: Asset<Key, n: Asset<Item)"),
            vec![unclosed(2, 26, ","), unclosed(2, 41, ")")],
        ),
        // Text after the object is told only where its body had no error (item 168).
        (
            format!(
                "{}XYZ (\n",
                object(&format!("  param k: Asset<Key = {KEY}"))
            ),
            vec![unclosed(2, 22, "=")],
        ),
    ] {
        assert_eq!(told(&source), expected, "{source:?}");
    }
}

/// A missing kind, an extra `>` and another type's `>` are told as `307c9bb` told them; `Asset`
/// with no kind compiles as before (filed, not decided). A `>` against its `=`, told there as a
/// missing `=`, compiles as its spaced twin does (item 184).
#[test]
fn other_type_errors_are_as_before() {
    let no_kind = |col, at: &str| {
        syntax(
            "Expected asset kind inside `Asset<...>`",
            "Provide a valid asset kind inside `Asset<...>` identifier here.",
            2,
            col,
            at,
        )
    };
    for (source, expected) in [
        (
            object(&format!("  param k: Asset< = {KEY}")),
            vec![no_kind(19, "=")],
        ),
        (
            object(&format!("  param k: Asset<> = {KEY}")),
            vec![no_kind(18, ">")],
        ),
        (object(&format!("  param k: Asset<Key>= {KEY}")), vec![]),
        (
            object(&format!("  param k: Asset<Key>> = {KEY}")),
            vec![no_equals(2, 22, ">")],
        ),
        (object("  param k: Int> = 3"), vec![no_equals(2, 15, ">")]),
        (
            object("  param k: Asset<Key> = true"),
            vec![(
                "PS0104".to_owned(),
                "Expected compile-time `Asset<Key>` constant".to_owned(),
                "Default values must be constant `Asset<Key>` literals.".to_owned(),
                2,
                25,
                "true".to_owned(),
                2,
                29,
            )],
        ),
        (object(&format!("  param k: Asset = {KEY}")), vec![]),
    ] {
        assert_eq!(told(&source), expected, "{source:?}");
    }
}

/// With its `>` left out, the type is read on as if it were there: its kind is the param's type in
/// the AST Studio holds for a script with errors.
#[test]
fn an_asset_type_left_open_keeps_its_kind() {
    for (ty, told) in [("Asset<Item", 1), ("Asset<Item>", 0)] {
        let (ast, diagnostics) = parse_pscript(&object(&format!("  param k: {ty} = {KEY}")));
        assert_eq!(diagnostics.len(), told, "{ty:?}: {diagnostics:?}");
        let ast = ast.expect("parsed");
        let Some(MemberDecl::Param(field)) = ast.object.members.first() else {
            panic!("{ty:?}: {:?}", ast.object.members);
        };
        assert_eq!(field.ty, ScriptType::Asset("Item".to_owned()), "{ty:?}");
    }
}

/// Every closed asset type, in every position, compiles with no diagnostic to its kind, as
/// before.
#[test]
fn closed_asset_types_compile_as_before() {
    let source = format!(
        "object A\n  state s: Asset<Key> = {KEY}\n  param p: Asset<Item> = asset(\"items/a.item\")\n  signal got(k: Asset<Key>, n: Int)\n  on got(k: Asset<Key>, n)\n    set s = k\n  end\n  proc f(k: Asset<Key>) -> Asset<Key>\n    return k\n  end\n  verb use(player: Entity, k: Asset < Key >) label \"Use\"\n    require f(k: k) == s\n    after 1 ticks emit got(k: k, n: 1)\n  end\nend\n"
    );
    for source in [source.clone(), source.replace('\n', "\r\n")] {
        let result = compile(&source);
        assert!(
            result.diagnostics.is_empty(),
            "{source:?}: {:?}",
            result.diagnostics
        );
        let artifact = serde_json::to_value(result.artifact.expect("compiled")).unwrap();
        assert_eq!(artifact["states"]["s"]["ty"]["Asset"], "Key", "{source:?}");
        assert_eq!(artifact["params"]["p"]["ty"]["Asset"], "Item", "{source:?}");
    }
}
