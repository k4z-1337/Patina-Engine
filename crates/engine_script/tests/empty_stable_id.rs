//! An `@id("")` annotation, an empty stable ID, is refused: PS0001 "Empty string in `@id(...)`" /
//! "Write `@id("old_field_name")`." at its `""`, and read on. A stable ID is a member's authored
//! name by default and, written `@id("old_name")`, the name it had before a rename
//! (`SCRIPTING_DESIGN.md`); a name is never empty. It used to compile, its state or param saved
//! and overridden under the key `""` (item 179). One diagnostic per empty ID; the other errors on
//! that annotation (a missing `(` or `)`, an unterminated string, an unknown annotation) are told
//! as before, and every annotation with a stable ID that is not empty compiles as before.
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

fn empty(line: u32, col: u32) -> Told {
    syntax(
        "Empty string in `@id(...)`",
        "Write `@id(\"old_field_name\")`.",
        line,
        col,
        "\"\"",
    )
}

fn unclosed(line: u32, col: u32, at: &str) -> Told {
    syntax("Expected `)`", "Close annotation with `)`.", line, col, at)
}

fn unterminated(line: u32, col: u32, at: &str) -> Told {
    syntax(
        "Unterminated string literal",
        "Add a closing `\"` at the end of this text.",
        line,
        col,
        at,
    )
}

/// Each source's one diagnostic, at the empty ID's `""`, its place counted from the text too.
#[test]
fn an_empty_stable_id_is_refused_at_its_string() {
    for (source, line, col) in [
        (annotated("  @id(\"\")"), 2, 7),
        (annotated("  @id(\"\") # c"), 2, 7),
        (annotated("  @id(\"\")").replace('\n', "\r\n"), 2, 7),
        (annotated("\t@id (  \"\" )"), 2, 9),
        (format!("\u{feff}{}", annotated("  @id(\"\")")), 2, 7),
        (
            "object A\n  @id(\"\")\n  param p: Int = 0\nend\n".to_owned(),
            2,
            7,
        ),
        (
            "object A\n  @id(\"\")\n  signal ping(n: Int)\nend\n".to_owned(),
            2,
            7,
        ),
        (
            "object A\n  @id(\"\")\n  on interact(player)\n    say \"x\" to player\n  end\nend\n"
                .to_owned(),
            2,
            7,
        ),
        (
            "object A\n  @id(\"\")\n  proc one() -> Int\n    return 1\n  end\nend\n".to_owned(),
            2,
            7,
        ),
        (
            "object A\n  @id(\"\")\n  verb talk(player: Entity) label \"Talk\"\n    require true\n  end\nend\n"
                .to_owned(),
            2,
            7,
        ),
        (
            "object A\n  state t: Int = 0\n  @id(\"\")\n  state s: Int = 0\n  on interact(player)\n    set s = s + 1\n  end\nend\n"
                .to_owned(),
            3,
            7,
        ),
    ] {
        let result = compile(&source);
        assert!(result.artifact.is_none(), "{source:?}");
        assert_eq!(told(&source), [empty(line, col)], "{source:?}");
        let start = usize::try_from(result.diagnostics[0].span.start).unwrap();
        assert_eq!(place_of(&source, start), (line, col), "{source:?}");
    }
}

/// Each empty ID is told once, and the other errors on its annotation are told as before. A
/// second empty ID is told as the first is, not as a duplicate.
#[test]
fn an_empty_stable_id_beside_other_errors() {
    for (source, expected) in [
        (
            annotated("  @id \"\""),
            vec![unopened(2, 7, "\"\""), empty(2, 7)],
        ),
        (
            annotated("  @id(\"\""),
            vec![empty(2, 7), unclosed(2, 9, "\n")],
        ),
        (
            annotated("  @id(\"\" \"y\")"),
            vec![
                empty(2, 7),
                unclosed(2, 10, "\"y\""),
                end_of_line(2, 10, "\"y\""),
            ],
        ),
        (
            annotated("  @id(\"\"))"),
            vec![empty(2, 7), end_of_line(2, 10, ")")],
        ),
        (
            "object A\n  @id(\"\")\n  state s: Int = 0\n  @id(\"\")\n  state t: Int = 0\nend\n"
                .to_owned(),
            vec![empty(2, 7), empty(4, 7)],
        ),
        (
            "object A\n  @id(\"\")\n  state s: Int = 0\n  @id(\"\")\n  param p: Int = 0\nend\n"
                .to_owned(),
            vec![empty(2, 7), empty(4, 7)],
        ),
        (
            "object A\n  @id(\"\")\n  state s: Int = 0 0\nend\n".to_owned(),
            vec![empty(2, 7), end_of_line(3, 20, "0")],
        ),
        (
            "object A\n  @id(\"\")".to_owned(),
            vec![empty(2, 7), dangling(2, 10, ""), unclosed_object(2, 10)],
        ),
        // Text after the object is told only where its body had no error (item 168).
        (
            format!("{}XYZ (\n", annotated("  @id(\"\")")),
            vec![empty(2, 7)],
        ),
    ] {
        assert_eq!(told(&source), expected, "{source:?}");
    }
}

/// An unterminated string (its own error, told by the lexer; `"\` at the file's end has an empty
/// value too), an unknown annotation and a stable ID that is not empty are told as `6a29643` told
/// them, but for an annotation with no member after it, told as item 182 tells it.
#[test]
fn other_strings_and_annotations_are_as_before() {
    for (source, expected) in [
        (
            annotated("  @id(\""),
            vec![unterminated(2, 7, "\""), unclosed(2, 8, "\n")],
        ),
        (
            annotated("  @id(\"\\\""),
            vec![unterminated(2, 7, "\"\\\""), unclosed(2, 10, "\n")],
        ),
        (
            "object A\n  @id(\"\\".to_owned(),
            vec![
                unterminated(2, 7, "\"\\"),
                unclosed(2, 9, ""),
                dangling(2, 9, ""),
                unclosed_object(2, 9),
            ],
        ),
        (
            "object A\n  @id \"\\".to_owned(),
            vec![
                unterminated(2, 7, "\"\\"),
                unopened(2, 7, "\"\\"),
                dangling(2, 9, ""),
                unclosed_object(2, 9),
            ],
        ),
        (
            annotated("  @foo(\"\")"),
            vec![syntax(
                "Unknown annotation",
                "Only `@id(\"stable_id\")` is supported in v1.",
                2,
                4,
                "foo",
            )],
        ),
        (
            annotated("  @id(\"x\"\"\")"),
            vec![unclosed(2, 10, "\"\""), end_of_line(2, 10, "\"\"")],
        ),
    ] {
        assert_eq!(told(&source), expected, "{source:?}");
    }
}

/// The empty ID is read on, as written: the AST Studio holds for a script with errors keeps it.
#[test]
fn an_empty_stable_id_is_kept_in_the_ast_as_written() {
    for (annotation, id, told) in [("  @id(\"\")", "", 1), ("  @id(\"x\")", "x", 0)] {
        let (ast, diagnostics) = parse_pscript(&annotated(annotation));
        assert_eq!(diagnostics.len(), told, "{annotation:?}: {diagnostics:?}");
        let ast = ast.expect("parsed");
        let Some(MemberDecl::State(field)) = ast.object.members.first() else {
            panic!("{annotation:?}: {:?}", ast.object.members);
        };
        assert_eq!(field.stable_id_attr.as_deref(), Some(id), "{annotation:?}");
    }
}

/// Each stable ID that is not empty compiles with no diagnostic, as before, and is the state's
/// and param's stable ID in the artifact. (Whether one that is only space, or is not a name, may
/// be a stable ID is filed, not decided: these pin what is so.)
#[test]
fn stable_ids_that_are_not_empty_compile_as_before() {
    for (annotation, id) in [
        ("@id(\"x\")", "x"),
        ("@id(\"old_name\") # c", "old_name"),
        ("@id (\"x\")", "x"),
        ("@id(\"has space\")", "has space"),
        ("@id(\"\\\"\")", "\""),
        ("@id(\" \")", " "),
        ("@id(\"\\t\")", "\t"),
    ] {
        let source = format!(
            "object A\n  {annotation}\n  state s: Int = 0\n  {annotation}\n  param p: Int = 0\nend\n"
        );
        for source in [source.clone(), source.replace('\n', "\r\n")] {
            let result = compile(&source);
            assert!(
                result.diagnostics.is_empty(),
                "{source:?}: {:?}",
                result.diagnostics
            );
            let artifact = serde_json::to_value(result.artifact.expect("compiled")).unwrap();
            assert_eq!(artifact["states"]["s"]["stable_id"], id, "{source:?}");
            assert_eq!(artifact["params"]["p"]["stable_id"], id, "{source:?}");
        }
    }
}
