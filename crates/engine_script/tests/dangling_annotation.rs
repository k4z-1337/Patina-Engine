//! An annotation with no member after it (`@id("x")` on the line above the object's `end`) is
//! told once, where its member was expected: "Expected declaration after annotation" at that
//! `end`, which still closes the object (item 182). It was told as "Unexpected declaration inside
//! `object`", whose message names `end` as expected, and the recovery then took the `end`, so the
//! file's end was told "Unclosed `object A`" as well. Where the file ends after the annotation,
//! the object is truly unclosed and is told so, as before. Which members an annotation may
//! precede, and the other annotation rules, are unchanged; an annotation followed by something
//! other than a member, the object's `end` or the file's end is told as before.
#![forbid(unsafe_code)]

use engine_script::{BehaviorRegistry, CompileResult, compile_pscript, parse_pscript};

fn compile(source: &str) -> CompileResult {
    compile_pscript(
        "behaviors/guide.pscript",
        source,
        &BehaviorRegistry::with_patina_defaults(),
    )
}

/// The line and column of byte `at`, counted from the text itself (one column per character,
/// none for `\r` or a leading byte order mark).
fn place_of(source: &str, at: usize) -> (u32, u32) {
    let before = &source[..at];
    let line = before.matches('\n').count() + 1;
    let start = before.rfind('\n').map_or(0, |i| i + 1);
    let mut line_text = &before[start..];
    if start == 0 {
        line_text = line_text.strip_prefix('\u{feff}').unwrap_or(line_text);
    }
    let col = line_text.chars().filter(|c| *c != '\r').count() + 1;
    (u32::try_from(line).unwrap(), u32::try_from(col).unwrap())
}

/// (title, the text its bytes cover, line, column), each place checked against the text.
fn told(source: &str) -> Vec<(String, String, u32, u32)> {
    compile(source)
        .diagnostics
        .iter()
        .map(|d| {
            assert_eq!(d.code, "PS0001", "{source:?}: {d:?}");
            let (start, end) = (
                usize::try_from(d.span.start).unwrap(),
                usize::try_from(d.span.end).unwrap(),
            );
            assert_eq!(
                (d.span.line, d.span.col),
                place_of(source, start),
                "{source:?}"
            );
            // A line break's token ends on its own line, a column past it.
            let end_place = if &source[start..end] == "\n" {
                let (line, col) = place_of(source, end - 1);
                (line, col + 1)
            } else {
                place_of(source, end)
            };
            assert_eq!((d.span.end_line, d.span.end_col), end_place, "{source:?}");
            if d.title == DANGLING {
                assert_eq!(d.message, DANGLING_MESSAGE);
            }
            (
                d.title.clone(),
                source[start..end].to_owned(),
                d.span.line,
                d.span.col,
            )
        })
        .collect()
}

const DANGLING: &str = "Expected declaration after annotation";
const DANGLING_MESSAGE: &str =
    "Write the declaration this annotation is for on the line below it, or remove the annotation.";

fn one(title: &str, at: &str, line: u32, col: u32) -> (String, String, u32, u32) {
    (title.to_owned(), at.to_owned(), line, col)
}

const STATE: &str = "  state s: Int = 0\n";

/// Each annotation form the parser reads, on the line above the object's `end`: its own error (if
/// any), then one diagnostic at the `end`, and no "Unclosed".
#[test]
fn a_dangling_annotation_is_told_once_at_the_end_it_met() {
    let dangling = |line, col| one(DANGLING, "end", line, col);
    for (source, expected) in [
        (
            format!("object A\n{STATE}  @id(\"x\")\nend\n"),
            vec![dangling(4, 1)],
        ),
        // The only member, no line break at the file's end, CRLF, and comments and blank lines
        // between it and the `end`.
        (
            "object A\n  @id(\"x\")\nend\n".to_owned(),
            vec![dangling(3, 1)],
        ),
        (
            format!("object A\n{STATE}  @id(\"x\")\nend"),
            vec![dangling(4, 1)],
        ),
        (
            format!("object A\n{STATE}  @id(\"x\")\nend\n").replace('\n', "\r\n"),
            vec![dangling(4, 1)],
        ),
        (
            format!("object A\n{STATE}  @id(\"x\")\n  # note\n\n  # more\nend\n"),
            vec![dangling(7, 1)],
        ),
        (
            format!("object A\n{STATE}  @id(\"x\")\n\tend\n"),
            vec![dangling(4, 2)],
        ),
        // With the annotation's own error, told as before.
        (
            format!("object A\n{STATE}  @foo(\"x\")\nend\n"),
            vec![one("Unknown annotation", "foo", 3, 4), dangling(4, 1)],
        ),
        (
            format!("object A\n{STATE}  @id \"x\"\nend\n"),
            vec![one("Expected `(`", "\"x\"", 3, 7), dangling(4, 1)],
        ),
        (
            format!("object A\n{STATE}  @id(\"x\"\nend\n"),
            vec![one("Expected `)`", "\n", 3, 10), dangling(4, 1)],
        ),
        (
            format!("object A\n{STATE}  @id()\nend\n"),
            vec![
                one("Expected string in `@id(...)`", ")", 3, 7),
                dangling(4, 1),
            ],
        ),
        (
            format!("object A\n{STATE}  @id(\"\")\nend\n"),
            vec![
                one("Empty string in `@id(...)`", "\"\"", 3, 7),
                dangling(4, 1),
            ],
        ),
        (
            format!("object A\n{STATE}  @id\nend\n"),
            vec![
                one("Expected string in `@id(...)`", "\n", 3, 6),
                dangling(4, 1),
            ],
        ),
        // Beside an error above it.
        (
            "object A\n  state s: Intt = 0\n  @id(\"x\")\nend\n".to_owned(),
            vec![one("Unknown type `Intt`", "Intt", 2, 12), dangling(4, 1)],
        ),
        // Text after the object's `end` is not told where its body had an error (item 168).
        // `660d007` told it as a second unexpected declaration inside the object, left open.
        (
            format!("object A\n{STATE}  @id(\"x\")\nend\nXYZ\n"),
            vec![dangling(4, 1)],
        ),
    ] {
        assert_eq!(told(&source), expected, "{source:?}");
    }
}

/// Where the file ends after the annotation, the member is told missing there, and the object is
/// truly unclosed, told so as before.
#[test]
fn at_the_file_end_the_object_is_still_told_unclosed() {
    for (source, at) in [
        (format!("object A\n{STATE}  @id(\"x\")\n"), (4, 1)),
        (format!("object A\n{STATE}  @id(\"x\")"), (3, 11)),
        (
            format!("object A\n{STATE}  @id(\"x\")\n  # note\n\n"),
            (6, 1),
        ),
        ("object A\n  @id(\"x\")\n".to_owned(), (3, 1)),
    ] {
        assert_eq!(
            told(&source),
            [
                one(DANGLING, "", at.0, at.1),
                one("Unclosed `object A`", "", at.0, at.1)
            ],
            "{source:?}"
        );
    }
}

/// The `end` the annotation met closes the object, and the members before it are kept: none is
/// made up or lost.
#[test]
fn the_end_it_met_closes_the_object_with_its_members() {
    let source = "object A\n  @id(\"old\")\n  state s: Int = 0\n  param p: Int = 1\n  @id(\"x\")\nend\nXYZ\n";
    let (ast, diagnostics) = parse_pscript(source);
    assert_eq!(diagnostics.len(), 1, "{diagnostics:?}");
    let object = ast.expect("parsed").object;
    let end = source.find("end\n").unwrap();
    assert_eq!(usize::try_from(object.span.end).unwrap(), end + 3);
    let members = serde_json::to_value(&object.members).unwrap();
    let members = members.as_array().unwrap();
    assert_eq!(members.len(), 2, "{members:?}");
    assert_eq!(members[0]["State"]["name"], "s");
    assert_eq!(members[0]["State"]["stable_id_attr"], "old");
    assert_eq!(members[1]["Param"]["name"], "p");
}

/// An annotation followed by something other than a member, the object's `end` or the file's end,
/// and a member's `override` alone, are told as `660d007` told them (a bare `@` once, as item 183
/// tells it). An `end` on the annotation's own line is too, but for the title where the member
/// was expected (filed: the annotation's line end takes that `end`).
#[test]
fn other_forms_are_told_as_before() {
    let unexpected = "Unexpected declaration inside `object`";
    for (source, expected) in [
        (
            "object A\n  @id(\"a\")\n  @id(\"b\")\n  state s: Int = 0\nend\n".to_owned(),
            vec![one(unexpected, "@", 3, 3)],
        ),
        (
            format!("object A\n{STATE}  @id(\"x\")\n  xyz\nend\n"),
            vec![one(unexpected, "xyz", 4, 3)],
        ),
        (
            format!("object A\n{STATE}  @id(\"x\")\n  override\nend\n"),
            vec![one(unexpected, "\n", 4, 11)],
        ),
        (
            format!("object A\n{STATE}  override\nend\n"),
            vec![one(unexpected, "\n", 3, 11)],
        ),
        // `override` with an `end` on its line, annotated or not: that `end` is taken with its
        // line, and the object closes at the `end` below (checked below).
        (
            format!("object A\n{STATE}  override end\nend\n"),
            vec![one(unexpected, "end", 3, 12)],
        ),
        (
            format!("object A\n{STATE}  @id(\"x\")\n  override end\nend\n"),
            vec![one(unexpected, "end", 4, 12)],
        ),
        // A bare `@`: its missing name, told once (item 183).
        (
            format!("object A\n{STATE}  @\nend\n"),
            vec![one("Expected annotation name", "\n", 3, 4)],
        ),
        // The annotation's line end takes the `end` written on its line: the file's end is then
        // where the member was expected, and the object is told unclosed (filed).
        (
            format!("object A\n{STATE}  @id(\"x\") end\n"),
            vec![
                one("Expected end of line", "end", 3, 12),
                one(DANGLING, "", 4, 1),
                one("Unclosed `object A`", "", 4, 1),
            ],
        ),
        // Inside a handler, an annotation is not a statement.
        (
            "object A\n  on interact(player)\n    @id(\"x\")\n  end\nend\n".to_owned(),
            vec![one("Unexpected statement", "@", 3, 5)],
        ),
    ] {
        assert_eq!(told(&source), expected, "{source:?}");
        // The object closes at its own `end`, the last one, where it has one.
        let object = parse_pscript(&source).0.expect("parsed").object;
        if let Some(end) = source.rfind("\nend\n") {
            assert_eq!(
                usize::try_from(object.span.end).unwrap(),
                end + 4,
                "{source:?}"
            );
        }
    }
}

/// An annotation with its member compiles as before, its stable ID the member's below it.
#[test]
fn an_annotation_with_its_member_compiles() {
    for (source, kind) in [
        (
            "object A\n  @id(\"x\")\n  state s: Int = 0\nend\n",
            "states",
        ),
        (
            "object A\n  @id(\"x\")\n\n  # note\n  state s: Int = 0\nend\n",
            "states",
        ),
        (
            "object A\n  state t: Int = 0\n  @id(\"x\")\n  param s: Int = 0\nend\n",
            "params",
        ),
    ] {
        let result = compile(source);
        assert!(
            result.diagnostics.is_empty(),
            "{source:?}: {:?}",
            result.diagnostics
        );
        let artifact = serde_json::to_value(result.artifact.expect("compiled")).unwrap();
        assert_eq!(artifact[kind]["s"]["stable_id"], "x", "{source:?}");
        if kind == "params" {
            assert_eq!(artifact["states"]["t"]["stable_id"], "t", "{source:?}");
        }
    }
}

/// Where the file is broken otherwise too (a member's header that did not parse, or a stray
/// `end`), the `end` a dangling annotation meets closes the object, as any `end` where a member
/// was expected does: the object and its members are what they are with a statement in the
/// annotation's place, which `660d007` read so too. (`660d007` took the `end` after an annotation
/// and read on, keeping a member below it. Filed: which `end` closes the object after a member's
/// header did not parse, where later members are dropped and, with no `end` left, the object is
/// not told unclosed.)
#[test]
fn where_the_file_is_broken_otherwise_too_the_end_met_is_read_as_any_end() {
    for with_annotation in [
        "object A\n  on 5\n    @id(\"x\")\n  end\n  state t: Int = 1\nend\n",
        "object A\n  @id(\"x\")\n  end\n  state t: Int = 1\nend\n",
        "object A\n  proc p(x Int)\n    @id(\"x\")\n  end\n",
    ] {
        let twin = with_annotation.replace("@id(\"x\")", "say \"hi\"");
        let shape = |source: &str| {
            let object = parse_pscript(source).0.expect("parsed").object;
            let members = serde_json::to_value(&object.members).unwrap();
            let unclosed = compile(source)
                .diagnostics
                .iter()
                .any(|d| d.title == "Unclosed `object A`");
            (members, object.span.end, unclosed)
        };
        let (members, end, unclosed) = shape(with_annotation);
        assert_eq!(
            (members.clone(), end, unclosed),
            shape(&twin),
            "{with_annotation:?}"
        );
        assert_eq!(members, serde_json::json!([]), "{with_annotation:?}");
        assert_eq!(
            usize::try_from(end).unwrap(),
            with_annotation.find("  end\n").unwrap() + 5,
            "{with_annotation:?}"
        );
        assert!(!unclosed, "{with_annotation:?}");
    }
}
