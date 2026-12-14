//! An `@id` annotation whose string is written with no `(` before it (`@id "x"`, `@id "x")`) is
//! refused: PS0001 "Expected `(`" / "Open annotation with `(`." at its string, where the `(` was
//! expected, as a parameter list's is, and read on as if the `(` were there. The grammar is
//! `id_annotation = "@id" "(" string ")"`. It used to compile as if written `@id("x")` (item 178).
//! One diagnostic per `(` left out: with none, no `)` is expected either. A missing string is
//! told on its own, as before, and every closed annotation compiles as before. (An empty ID,
//! `@id ""` or `@id("")`, is item 179's, covered in `empty_stable_id.rs`.)
#![forbid(unsafe_code)]

use engine_script::ast::MemberDecl;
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

fn unopened(line: u32, col: u32, at: &str) -> Told {
    syntax("Expected `(`", "Open annotation with `(`.", line, col, at)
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

fn unexpected(line: u32, col: u32, at: &str) -> Told {
    syntax(
        "Unexpected declaration inside `object`",
        "Expected `state`, `param`, `signal`, `on`, `proc`, `verb`, or `end`.",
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

/// Each source's one diagnostic, at the annotation's string, its place counted from the text too.
#[test]
fn an_annotation_with_no_open_parenthesis_is_refused_at_its_string() {
    for (source, line, col, at) in [
        (annotated("  @id \"x\""), 2, 7, "\"x\""),
        (annotated("  @id \"x\")"), 2, 7, "\"x\""),
        (annotated("  @id \"x\" # c"), 2, 7, "\"x\""),
        (annotated("  @id \"x\") # c"), 2, 7, "\"x\""),
        (
            annotated("  @id \"x\"").replace('\n', "\r\n"),
            2,
            7,
            "\"x\"",
        ),
        (annotated("\t@id   \"\u{e9}\""), 2, 8, "\"\u{e9}\""),
        (
            "object A\n  @id \"x\"\n  param p: Int = 0\nend\n".to_owned(),
            2,
            7,
            "\"x\"",
        ),
        (
            "object A\n  @id \"g\"\n  signal ping(n: Int)\nend\n".to_owned(),
            2,
            7,
            "\"g\"",
        ),
        (
            "object A\n  @id \"h\"\n  on interact(player)\n    say \"x\" to player\n  end\nend\n"
                .to_owned(),
            2,
            7,
            "\"h\"",
        ),
        (
            "object A\n  @id \"p\"\n  proc one() -> Int\n    return 1\n  end\nend\n".to_owned(),
            2,
            7,
            "\"p\"",
        ),
        (
            "object A\n  @id \"v\"\n  verb talk(player: Entity) label \"Talk\"\n    require true\n  end\nend\n"
                .to_owned(),
            2,
            7,
            "\"v\"",
        ),
        // After a leading byte order mark (item 173), which takes no column.
        (format!("\u{feff}{}", annotated("  @id \"x\"")), 2, 7, "\"x\""),
    ] {
        let result = compile(&source);
        assert!(result.artifact.is_none(), "{source:?}");
        assert_eq!(told(&source), [unopened(line, col, at)], "{source:?}");
        let start = usize::try_from(result.diagnostics[0].span.start).unwrap();
        assert_eq!(place_of(&source, start), (line, col), "{source:?}");
    }
}

/// Each `(` left out is told once, and the other errors are told as before (an annotation with no
/// member after it as item 182 tells it).
#[test]
fn an_annotation_with_no_open_parenthesis_beside_other_errors() {
    for (source, expected) in [
        (
            annotated("  @id \"x\" \"y\""),
            vec![unopened(2, 7, "\"x\""), end_of_line(2, 11, "\"y\"")],
        ),
        (
            "object A\n  @id \"x\" state s: Int = 0\nend\n".to_owned(),
            vec![
                unopened(2, 7, "\"x\""),
                end_of_line(2, 11, "state"),
                dangling(3, 1, "end"),
            ],
        ),
        (
            annotated("  @foo \"x\""),
            vec![
                syntax(
                    "Unknown annotation",
                    "Only `@id(\"stable_id\")` is supported in v1.",
                    2,
                    4,
                    "foo",
                ),
                unopened(2, 8, "\"x\""),
            ],
        ),
        (
            "object A\n  @id \"x\"".to_owned(),
            vec![
                unopened(2, 7, "\"x\""),
                dangling(2, 10, ""),
                unclosed_object(2, 10),
            ],
        ),
        (
            "object A\n  @id \"x\")".to_owned(),
            vec![
                unopened(2, 7, "\"x\""),
                dangling(2, 11, ""),
                unclosed_object(2, 11),
            ],
        ),
        // An unterminated string with no `(`: the string's own error, then the `(`'s, at its
        // bytes (with the `(` written, item 177 tells the `)` at the line break instead).
        (
            annotated("  @id \"x"),
            vec![
                syntax(
                    "Unterminated string literal",
                    "Add a closing `\"` at the end of this text.",
                    2,
                    7,
                    "\"x",
                ),
                unopened(2, 7, "\"x"),
            ],
        ),
        // Text after the object is told only where its body had no error (item 168), so it is
        // not told here.
        (
            format!("{}XYZ (\n", annotated("  @id \"x\"")),
            vec![unopened(2, 7, "\"x\"")],
        ),
        // Two annotations, each with its `(` left out: each told. (`558fb4f` told the duplicate
        // ID instead; type checking does not run on a file with a syntax error.)
        (
            "object A\n  @id \"x\"\n  state s: Int = 0\n  @id \"x\"\n  state t: Int = 0\nend\n"
                .to_owned(),
            vec![unopened(2, 7, "\"x\""), unopened(4, 7, "\"x\"")],
        ),
    ] {
        assert_eq!(told(&source), expected, "{source:?}");
    }
}

/// A missing or invalid string, a missing annotation name, and an annotation whose `(` was
/// written, are told as `558fb4f` told them.
#[test]
fn a_missing_string_and_a_written_parenthesis_are_as_before() {
    let no_string = |col, at: &str| {
        syntax(
            "Expected string in `@id(...)`",
            "Write `@id(\"old_field_name\")`.",
            2,
            col,
            at,
        )
    };
    for (source, expected) in [
        (annotated("  @id"), vec![no_string(6, "\n")]),
        (
            annotated("  @id x"),
            vec![no_string(7, "x"), end_of_line(2, 7, "x")],
        ),
        (
            annotated("  @id 1"),
            vec![no_string(7, "1"), end_of_line(2, 7, "1")],
        ),
        (
            annotated("  @id((\"x\")"),
            vec![no_string(7, "("), end_of_line(2, 7, "(")],
        ),
        (
            annotated("  @ \"x\""),
            vec![
                syntax(
                    "Expected annotation name",
                    "Provide a valid annotation name identifier here.",
                    2,
                    5,
                    "\"x\"",
                ),
                unexpected(2, 5, "\"x\""),
            ],
        ),
        (
            annotated("  @id(\"x\""),
            vec![syntax(
                "Expected `)`",
                "Close annotation with `)`.",
                2,
                10,
                "\n",
            )],
        ),
    ] {
        assert_eq!(told(&source), expected, "{source:?}");
    }
}

/// With its `(` left out, the annotation is read on as if it were there: its string is the
/// member's stable ID in the AST Studio holds for a script with errors.
#[test]
fn an_annotation_with_no_open_parenthesis_keeps_its_string() {
    for annotation in ["  @id \"x\"", "  @id \"x\")", "  @id(\"x\")"] {
        let (ast, diagnostics) = parse_pscript(&annotated(annotation));
        let expected = usize::from(!annotation.contains('('));
        assert_eq!(
            diagnostics.len(),
            expected,
            "{annotation:?}: {diagnostics:?}"
        );
        let ast = ast.expect("parsed");
        let Some(MemberDecl::State(field)) = ast.object.members.first() else {
            panic!("{annotation:?}: {:?}", ast.object.members);
        };
        assert_eq!(field.stable_id_attr.as_deref(), Some("x"), "{annotation:?}");
    }
}

/// Each closed annotation compiles with no diagnostic, its string the field's stable ID, as
/// before.
#[test]
fn closed_annotations_compile_as_before() {
    for (annotation, id) in [
        ("  @id(\"x\")", "x"),
        ("  @id(\"x\") # c", "x"),
        ("  @id (\"x\")", "x"),
        ("  @id(\"has space\")", "has space"),
    ] {
        for source in [
            annotated(annotation),
            annotated(annotation).replace('\n', "\r\n"),
        ] {
            let result = compile(&source);
            assert!(
                result.diagnostics.is_empty(),
                "{source:?}: {:?}",
                result.diagnostics
            );
            let artifact = serde_json::to_value(result.artifact.expect("compiled")).unwrap();
            assert_eq!(artifact["states"]["s"]["stable_id"], id, "{source:?}");
        }
    }
}
