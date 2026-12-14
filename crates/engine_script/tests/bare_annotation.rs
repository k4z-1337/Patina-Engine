//! An annotation with no name, a bare `@`, is told once: PS0001 "Expected annotation name" where
//! its name was expected (item 183). The rest of its line is left, and the declarations below it
//! are read as before. It used to be told a second time at the same place, as "Unexpected
//! declaration inside `object`", whose message names `end` as expected, and, at the file's end,
//! as "Expected declaration after annotation" there too. An object left open is still told
//! unclosed. A name that is a keyword (`@end`, `@ state …`) is read as the name, as before
//! (filed), and so is everything else about annotations.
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

const NO_NAME: &str = "Expected annotation name";
const NO_NAME_MESSAGE: &str = "Provide a valid annotation name identifier here.";
const UNCLOSED: &str = "Unclosed `object A`";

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
                let (line, col) = place_of(source, start);
                (line, col + 1)
            } else {
                place_of(source, end)
            };
            assert_eq!((d.span.end_line, d.span.end_col), end_place, "{source:?}");
            if d.title == NO_NAME {
                assert_eq!(d.message, NO_NAME_MESSAGE, "{source:?}");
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

fn one(title: &str, at: &str, line: u32, col: u32) -> (String, String, u32, u32) {
    (title.to_owned(), at.to_owned(), line, col)
}

const STATE: &str = "  state s: Int = 0\n";

/// A bare `@`, above the object's `end` or a member, is told once where its name was expected,
/// and the object's `end` closes the object.
#[test]
fn a_bare_at_is_told_once() {
    let no_name = |at, line, col| one(NO_NAME, at, line, col);
    for (source, expected) in [
        (
            format!("object A\n{STATE}  @\nend\n"),
            vec![no_name("\n", 3, 4)],
        ),
        // The only member, no line break at the file's end, CRLF, a byte order mark, a space or a
        // tab after it, a comment on its line, comments and blank lines below it.
        ("object A\n  @\nend\n".to_owned(), vec![no_name("\n", 2, 4)]),
        (
            format!("object A\n{STATE}  @\nend"),
            vec![no_name("\n", 3, 4)],
        ),
        (
            format!("object A\n{STATE}  @\nend\n").replace('\n', "\r\n"),
            vec![no_name("\n", 3, 4)],
        ),
        (
            format!("\u{feff}object A\n{STATE}  @\nend\n"),
            vec![no_name("\n", 3, 4)],
        ),
        (
            format!("object A\n{STATE}  @ \nend\n"),
            vec![no_name("\n", 3, 5)],
        ),
        (
            format!("object A\n{STATE}\t@\t\nend\n"),
            vec![no_name("\n", 3, 4)],
        ),
        (
            format!("object A\n{STATE}  @ # note\nend\n"),
            vec![no_name("\n", 3, 11)],
        ),
        (
            format!("object A\n{STATE}  @\n  # note\n\nend\n"),
            vec![no_name("\n", 3, 4)],
        ),
        // Something other than a name after it: told there, once, and the rest of its line left.
        (
            format!("object A\n{STATE}  @ \"x\"\nend\n"),
            vec![no_name("\"x\"", 3, 5)],
        ),
        (
            format!("object A\n{STATE}  @(\"x\")\nend\n"),
            vec![no_name("(", 3, 4)],
        ),
        (
            format!("object A\n{STATE}  @ 5\nend\n"),
            vec![no_name("5", 3, 5)],
        ),
        (
            format!("object A\n  @@id(\"x\")\n{STATE}end\n"),
            vec![no_name("@", 2, 4)],
        ),
        // Above a member, and twice.
        (
            format!("object A\n  @\n{STATE}end\n"),
            vec![no_name("\n", 2, 4)],
        ),
        (
            format!("object A\n  @\n{STATE}  @\nend\n"),
            vec![no_name("\n", 2, 4), no_name("\n", 4, 4)],
        ),
        // Beside an error above it.
        (
            "object A\n  state s: Intt = 0\n  @\nend\n".to_owned(),
            vec![
                one("Unknown type `Intt`", "Intt", 2, 12),
                no_name("\n", 3, 4),
            ],
        ),
        // Text after the object's `end` is not told where its body had an error (item 168).
        (
            format!("object A\n{STATE}  @\nend\nXYZ\n"),
            vec![no_name("\n", 3, 4)],
        ),
    ] {
        assert_eq!(told(&source), expected, "{source:?}");
        // The object closes at its `end`, the first one written at a line's start.
        let object = parse_pscript(&source).0.expect("parsed").object;
        let end = source.find("\nend").unwrap() + 4;
        assert_eq!(usize::try_from(object.span.end).unwrap(), end, "{source:?}");
    }
}

/// Where the file ends after it, the object is truly unclosed and told so, as before.
#[test]
fn at_the_file_end_the_object_is_still_told_unclosed() {
    for (source, expected) in [
        (
            format!("object A\n{STATE}  @\n"),
            vec![one(NO_NAME, "\n", 3, 4), one(UNCLOSED, "", 4, 1)],
        ),
        (
            format!("object A\n{STATE}  @"),
            vec![one(NO_NAME, "", 3, 4), one(UNCLOSED, "", 3, 4)],
        ),
        (
            format!("object A\n{STATE}  @\n  # note\n\n"),
            vec![one(NO_NAME, "\n", 3, 4), one(UNCLOSED, "", 6, 1)],
        ),
    ] {
        assert_eq!(told(&source), expected, "{source:?}");
    }
}

/// The declarations below a bare `@` are read as they are with a comment in its place: none is
/// made up or lost, and a stable ID below it goes to its own member.
#[test]
fn the_members_below_it_are_read_as_before() {
    for source in [
        format!("object A\n  @\n{STATE}  param p: Int = 1\nend\n"),
        format!("object A\n  @ \"old\"\n{STATE}end\n"),
        format!("object A\n  @\n  @id(\"x\")\n{STATE}end\n"),
        format!(
            "object A\n{STATE}  @\n  on interact(player)\n    say \"hi\" to player\n  end\nend\n"
        ),
    ] {
        let twin = source
            .lines()
            .map(|l| {
                if l.trim_start().starts_with("@ ") || l.trim() == "@" {
                    "  # c"
                } else {
                    l
                }
            })
            .collect::<Vec<_>>()
            .join("\n")
            + "\n";
        let names = |source: &str| {
            let members =
                serde_json::to_value(parse_pscript(source).0.expect("parsed").object.members)
                    .unwrap();
            members
                .as_array()
                .unwrap()
                .iter()
                .map(|m| {
                    let (kind, decl) = m.as_object().unwrap().iter().next().unwrap();
                    (
                        kind.clone(),
                        decl.get("name").or(decl.get("trigger")).cloned(),
                        decl.get("stable_id_attr").cloned(),
                    )
                })
                .collect::<Vec<_>>()
        };
        assert_eq!(names(&source), names(&twin), "{source:?}");
        assert!(!names(&source).is_empty());
        assert!(compile(&twin).diagnostics.is_empty(), "{twin:?}");
    }
}

/// A name that is a keyword, an annotation after another one, and an `@` in a handler's body are
/// told as `2e4478f` told them.
#[test]
fn other_forms_are_told_as_before() {
    let unexpected = "Unexpected declaration inside `object`";
    for (source, expected) in [
        (
            format!("object A\n{STATE}  @id(\"x\")\n  @\nend\n"),
            vec![one(unexpected, "@", 4, 3)],
        ),
        (
            "object A\n  on interact(player)\n    @\n  end\nend\n".to_owned(),
            vec![one("Unexpected statement", "@", 3, 5)],
        ),
        (
            "object A\n  @ state s: Int = 0\nend\n".to_owned(),
            vec![
                one("Unknown annotation", "state", 2, 5),
                one("Expected string in `@id(...)`", "s", 2, 11),
                one("Expected end of line", "s", 2, 11),
                one("Expected declaration after annotation", "end", 3, 1),
            ],
        ),
        (
            format!("object A\n{STATE}  @end\nend\n"),
            vec![
                one("Unknown annotation", "end", 3, 4),
                one("Expected string in `@id(...)`", "\n", 3, 7),
                one("Expected declaration after annotation", "end", 4, 1),
            ],
        ),
    ] {
        assert_eq!(told(&source), expected, "{source:?}");
    }
}

/// An annotation with its name and member compiles as before.
#[test]
fn a_named_annotation_with_its_member_compiles() {
    let result = compile("object A\n  @id(\"x\")\n  state s: Int = 0\nend\n");
    assert!(result.diagnostics.is_empty(), "{:?}", result.diagnostics);
    let artifact = serde_json::to_value(result.artifact.expect("compiled")).unwrap();
    assert_eq!(artifact["states"]["s"]["stable_id"], "x");
}
