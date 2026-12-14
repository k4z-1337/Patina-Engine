//! An `@id("…")` annotation, a handler's names (`on interact(player)`) or an asset constant
//! (`asset("…")`) whose `)` is missing is refused: PS0001 "Expected `)`" where the `)` was
//! expected (the token there, the line break or the file's end), as an argument list's or a
//! parameter list's is, and parsing goes on after it. Each used to compile as if closed
//! (item 177; item 176 refused a group left open). A missing string, path or name is told on its
//! own, as before, and every closed form compiles as before. (An annotation with no `(`, item
//! 178, is covered in `annotation_without_open_parenthesis.rs`.)
#![forbid(unsafe_code)]

use engine_script::{BehaviorRegistry, CompileResult, compile_pscript};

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

const ANNOTATION: &str = "Close annotation with `)`.";
const NAMES: &str = "Close parameter list with `)`.";
const ASSET: &str = "Close asset constant with `)`.";

fn unclosed(message: &str, line: u32, col: u32, at: &str) -> Told {
    syntax("Expected `)`", message, line, col, at)
}

fn end_of_line(line: u32, col: u32, at: &str) -> Told {
    syntax(
        "Expected end of line",
        "Start the next statement on a new line.",
        line,
        col,
        at,
    )
}

/// An annotation with no member after it, told where the member was expected (item 182; it was
/// told as an unexpected declaration, and at an `end` with a false "Unclosed `object A`").
fn dangling(line: u32, col: u32, at: &str) -> Told {
    syntax(
        "Expected declaration after annotation",
        "Write the declaration this annotation is for on the line below it, or remove the \
         annotation.",
        line,
        col,
        at,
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

fn annotated(annotation: &str) -> String {
    format!("object A\n{annotation}\n  state s: Int = 0\nend\n")
}

fn handler(head: &str) -> String {
    format!("object A\n  {head}\n    say \"x\" to player\n  end\nend\n")
}

/// An object with an asset-taking procedure and a handler, with `line` among its members.
fn with_asset(line: &str) -> String {
    format!(
        "object A\n  {line}\n  proc take(a: Asset<Key>, n: Int)\n  end\n  on interact(player)\n    \
         say \"x\" to player\n  end\nend\n"
    )
}

/// Each source's one diagnostic, where the `)` was expected, its place counted from the text too.
#[test]
fn each_left_open_is_refused_where_its_closing_parenthesis_was_expected() {
    let in_handler = |line: &str| {
        format!(
            "object A\n  proc take(a: Asset<Key>, n: Int)\n  end\n  on interact(player)\n    \
             {line}\n  end\nend\n"
        )
    };
    for (source, message, line, col, at) in [
        (annotated("  @id(\"x\""), ANNOTATION, 2, 10, "\n"),
        (annotated("  @id(\"x\" # c"), ANNOTATION, 2, 14, "\n"),
        (
            annotated("  @id(\"x\"").replace('\n', "\r\n"),
            ANNOTATION,
            2,
            10,
            "\n",
        ),
        (
            "object A\n  @id(\"h\"\n  on interact(player)\n    say \"x\" to player\n  end\nend\n"
                .to_owned(),
            ANNOTATION,
            2,
            10,
            "\n",
        ),
        (
            "object A\n  @id(\"g\"\n  signal ping(n: Int)\nend\n".to_owned(),
            ANNOTATION,
            2,
            10,
            "\n",
        ),
        (handler("on interact(player"), NAMES, 2, 21, "\n"),
        (handler("on interact(player # c"), NAMES, 2, 25, "\n"),
        (handler("on interact(player: Entity"), NAMES, 2, 29, "\n"),
        (handler("on interact(player,"), NAMES, 2, 22, "\n"),
        (handler("on interact("), NAMES, 2, 15, "\n"),
        (
            handler("on interact(player").replace('\n', "\r\n"),
            NAMES,
            2,
            21,
            "\n",
        ),
        (
            with_asset("param p: Asset<Key> = asset(\"keys/a.key\""),
            ASSET,
            2,
            43,
            "\n",
        ),
        (
            with_asset("state p: Asset<Key> = asset(\"keys/a.key\" # c"),
            ASSET,
            2,
            47,
            "\n",
        ),
        (
            with_asset("param p: Asset<Key> = asset(\"keys/a.key\"").replace('\n', "\r\n"),
            ASSET,
            2,
            43,
            "\n",
        ),
        (
            in_handler("let a = asset(\"keys/a.key\""),
            ASSET,
            5,
            31,
            "\n",
        ),
        (
            in_handler("call take(a: asset(\"keys/a.key\", n: 1)"),
            ASSET,
            5,
            36,
            ",",
        ),
    ] {
        let result = compile(&source);
        assert!(result.artifact.is_none(), "{source:?}");
        assert_eq!(
            told(&source),
            [unclosed(message, line, col, at)],
            "{source:?}"
        );
        let start = usize::try_from(result.diagnostics[0].span.start).unwrap();
        assert_eq!(place_of(&source, start), (line, col), "{source:?}");
    }
}

/// Each `)` left out is told once, and the other errors at the same place are told as before (an
/// annotation with no member after it as item 182 tells it).
#[test]
fn each_left_open_beside_other_errors() {
    for (source, expected) in [
        (
            annotated("  @id(\"x\" \"y\""),
            vec![
                unclosed(ANNOTATION, 2, 11, "\"y\""),
                end_of_line(2, 11, "\"y\""),
            ],
        ),
        (
            annotated("  @foo(\"x\""),
            vec![
                syntax(
                    "Unknown annotation",
                    "Only `@id(\"stable_id\")` is supported in v1.",
                    2,
                    4,
                    "foo",
                ),
                unclosed(ANNOTATION, 2, 11, "\n"),
            ],
        ),
        (
            "object A\n  @id(\"x\"".to_owned(),
            vec![
                unclosed(ANNOTATION, 2, 10, ""),
                dangling(2, 10, ""),
                unclosed_object(2, 10),
            ],
        ),
        (
            handler("on interact(player x"),
            vec![unclosed(NAMES, 2, 22, "x"), end_of_line(2, 22, "x")],
        ),
        (
            "object A\n  on interact(player".to_owned(),
            vec![unclosed(NAMES, 2, 21, ""), unclosed_object(2, 21)],
        ),
        (
            with_asset("param p: Asset<Key> = asset(\"keys/a.key\" \"b\""),
            vec![unclosed(ASSET, 2, 44, "\"b\""), end_of_line(2, 44, "\"b\"")],
        ),
        (
            "object A\n  param p: Asset<Key> = asset(\"keys/a.key\"".to_owned(),
            vec![unclosed(ASSET, 2, 43, ""), unclosed_object(2, 43)],
        ),
        // Inside a group left open: each `)` left out is told, the inner one first.
        (
            with_asset("param p: Asset<Key> = (asset(\"keys/a.key\""),
            vec![
                unclosed(ASSET, 2, 44, "\n"),
                unclosed("Close parenthesized expression with `)`.", 2, 44, "\n"),
            ],
        ),
        // Text after the object is told only where its body had no error (item 168), so it is
        // not told here.
        (
            format!("{}XYZ (\n", handler("on interact(player")),
            vec![unclosed(NAMES, 2, 21, "\n")],
        ),
    ] {
        assert_eq!(told(&source), expected, "{source:?}");
    }
}

/// A missing string, path or name, and a bad name or type, are told as `b8b1a50` told them. (An
/// annotation with no `(` is item 178's, covered in `annotation_without_open_parenthesis.rs`.)
#[test]
fn other_errors_are_as_before() {
    let no_string = |col, at: &str| {
        syntax(
            "Expected string in `@id(...)`",
            "Write `@id(\"old_field_name\")`.",
            2,
            col,
            at,
        )
    };
    let no_path = |col, at: &str| {
        syntax(
            "Expected asset path string",
            "Write `asset(\"items/berry.item\")`.",
            2,
            col,
            at,
        )
    };
    let unexpected = |line, col, at: &str| {
        syntax(
            "Unexpected declaration inside `object`",
            "Expected `state`, `param`, `signal`, `on`, `proc`, `verb`, or `end`.",
            line,
            col,
            at,
        )
    };
    let wrong_count = (
        "PS0104".to_owned(),
        "Wrong parameter count on `on interact`".to_owned(),
        "`interact` provides 1 parameter(s), but `A` bound 0.".to_owned(),
        2,
        6,
        "interact".to_owned(),
        2,
        14,
    );
    for (source, expected) in [
        (annotated("  @id("), vec![no_string(7, "\n")]),
        (annotated("  @id()"), vec![no_string(7, ")")]),
        (
            annotated("  @id(x"),
            vec![no_string(7, "x"), end_of_line(2, 7, "x")],
        ),
        (
            with_asset("param p: Asset<Key> = asset("),
            vec![no_path(31, "\n")],
        ),
        (
            with_asset("param p: Asset<Key> = asset()"),
            vec![no_path(31, ")")],
        ),
        (handler("on interact()"), vec![wrong_count]),
        (
            handler("on interact(1"),
            vec![
                syntax(
                    "Expected event parameter",
                    "Provide a valid event parameter identifier here.",
                    2,
                    15,
                    "1",
                ),
                unexpected(3, 5, "say"),
            ],
        ),
        (
            handler("on interact(player: Nope"),
            vec![
                syntax(
                    "Unknown type `Nope`",
                    "Supported types are `Bool`, `Int`, `Text`, `Entity`, `Tile`, and `Asset<Kind>`.",
                    2,
                    23,
                    "Nope",
                ),
                unexpected(3, 5, "say"),
            ],
        ),
    ] {
        assert_eq!(told(&source), expected, "{source:?}");
    }
}

fn artifact_json(source: &str) -> serde_json::Value {
    let result = compile(source);
    assert!(
        result.diagnostics.is_empty(),
        "{source:?}: {:?}",
        result.diagnostics
    );
    serde_json::to_value(result.artifact.expect("compiled")).unwrap()
}

/// The closed forms compile with no diagnostic to what they say.
#[test]
fn closed_forms_compile_as_before() {
    let a = artifact_json(&annotated("  @id(\"x\")"));
    assert_eq!(a["states"]["s"]["stable_id"], "x", "{a}");
    let a = artifact_json(&annotated("  @id(\"x\") # c").replace('\n', "\r\n"));
    assert_eq!(a["states"]["s"]["stable_id"], "x", "{a}");

    for head in [
        "on interact(player)",
        "on interact( player ) # c",
        "on interact(player: Entity)",
    ] {
        let a = artifact_json(&handler(head));
        assert_eq!(
            a["handlers"]["patina.interact"]["param_names"],
            serde_json::json!([["player", "Entity"]]),
            "{head:?}: {a}"
        );
    }

    let a = artifact_json(&with_asset(
        "param p: Asset<Key> = asset(\"keys/a.key\") # c",
    ));
    assert!(a["params"]["p"].to_string().contains("keys/a.key"), "{a}");
    let a = artifact_json(
        "object A\n  proc take(a: Asset<Key>, n: Int)\n  end\n  on interact(player)\n    \
         call take(a: asset(\"keys/a.key\"), n: 1)\n  end\nend\n",
    );
    assert!(a["handlers"].to_string().contains("keys/a.key"), "{a}");
}
