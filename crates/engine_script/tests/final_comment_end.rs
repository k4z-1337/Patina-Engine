//! The end of a `.pscript` file that ends inside a comment (no line break after it) is placed
//! where the file ends: after the comment, its columns counted as other text's are (one per
//! character, so a tab or `é` is one, and none for `\r`). It used to be placed at the comment's
//! `#` (item 174). Byte spans, wording, codes and every other diagnostic are as before, including
//! one at a line break after a comment, which keeps the comment's column.
#![forbid(unsafe_code)]

use engine_script::{BehaviorRegistry, CompileResult, compile_pscript};

const GUIDE: &str = include_str!("../../../testdata/patina-script/guide.pscript");

fn compile(source: &str) -> CompileResult {
    compile_pscript(
        "behaviors/guide.pscript",
        source,
        &BehaviorRegistry::with_patina_defaults(),
    )
}

/// (title, line, column, start byte, end byte, end line, end column) of each diagnostic.
type Placed = (String, u32, u32, u32, u32, u32, u32);

fn placed(result: &CompileResult) -> Vec<Placed> {
    result
        .diagnostics
        .iter()
        .map(|d| {
            assert_eq!(d.code, "PS0001", "{d:?}");
            let s = d.span;
            (
                d.title.clone(),
                s.line,
                s.col,
                s.start,
                s.end,
                s.end_line,
                s.end_col,
            )
        })
        .collect()
}

/// One diagnostic, an empty span at the end of the file.
fn at_end(title: &str, source: &str, line: u32, col: u32) -> Vec<Placed> {
    let end = u32::try_from(source.len()).unwrap();
    vec![(title.to_owned(), line, col, end, end, line, col)]
}

const NO_OBJECT: &str = "Expected `object` declaration";

#[test]
fn a_file_of_comments_ends_after_its_last_comment() {
    for (source, line, col) in [
        ("# nothing", 1, 10),
        ("    # nothing", 1, 14),
        ("\t# nothing", 1, 11),
        ("\n\n# x", 3, 4),
        ("# a\n# b", 2, 4),
        ("# a\n\n  # b", 3, 6),
        ("#\téé🌿", 1, 6),
        ("# a\r\n# b\r", 2, 4),
        ("#", 1, 2),
        ("\u{feff}# x", 1, 4),
        ("\u{feff}\n  # x", 2, 6),
    ] {
        let result = compile(source);
        assert_eq!(
            placed(&result),
            at_end(NO_OBJECT, source, line, col),
            "{source:?}"
        );
        assert_eq!(
            result.diagnostics[0].message,
            "Every `.pscript` file begins with `object Name ... end`.",
            "{source:?}"
        );
    }
}

/// With a line break after the last comment, the end is on the next line, at column 1, as before.
#[test]
fn a_line_break_after_the_last_comment_ends_on_the_next_line_as_before() {
    for (source, line) in [
        ("# nothing\n", 2),
        ("    # nothing\n", 2),
        ("# a\r\n# b\r\n", 3),
        ("#\téé🌿\n", 2),
        ("\u{feff}# x\n", 2),
    ] {
        assert_eq!(
            placed(&compile(source)),
            at_end(NO_OBJECT, source, line, 1),
            "{source:?}"
        );
    }
}

/// An object left open by the end of the file, which ends in a comment, is told at that end.
#[test]
fn an_unclosed_object_ending_in_a_comment_is_told_where_the_file_ends() {
    for (source, line, col) in [
        ("object A\n  state s: Int = 0\n# tail", 3, 7),
        (
            "object A\n  on interact(player)\n    say \"x\" to player\n  # tail",
            4,
            9,
        ),
        ("object A # open", 1, 16),
    ] {
        assert_eq!(
            placed(&compile(source)),
            at_end("Unclosed `object A`", source, line, col),
            "{source:?}"
        );
    }
    // A handler left open takes the object's `end`, so the object is left open, and is told
    // where the file ends, after the comment.
    let source = "object Broken\n  on oops(\nend\n# tail";
    assert_eq!(
        placed(&compile(source)),
        at_end("Unclosed `object Broken`", source, 4, 7)
    );
}

/// Other diagnostics at the end of a file that ends in a comment are told there too.
#[test]
fn other_diagnostics_at_the_end_are_told_after_the_final_comment() {
    let p = |t: &str, source: &str, l, c| at_end(t, source, l, c).remove(0);
    for (source, expected) in [
        (
            "object # c",
            vec![p("Expected object name", "object # c", 1, 11)],
        ),
        (
            "object A extends # c",
            vec![p(
                "Expected parent object type",
                "object A extends # c",
                1,
                21,
            )],
        ),
        (
            "object A\n  state s: # c",
            vec![
                p("Expected type name", "object A\n  state s: # c", 2, 15),
                p("Unclosed `object A`", "object A\n  state s: # c", 2, 15),
            ],
        ),
    ] {
        assert_eq!(placed(&compile(source)), expected, "{source:?}");
    }
}

/// A diagnostic at a line break after a comment keeps the comment's column, and errors on lines
/// after a comment are where they were. Each is as `126136e` placed it.
#[test]
fn diagnostics_at_or_after_a_commented_line_are_as_before() {
    let p = |t: &str, l, c, s, e, el, ec| (t.to_owned(), l, c, s, e, el, ec);
    for (source, expected) in [
        (
            "object A\n  on interact(player)\n    say ( # c\n  end\nend\n".to_owned(),
            vec![p("Expected expression", 3, 11, 44, 45, 3, 12)],
        ),
        (
            "object A\n  state s: Int = 0\n  on interact(player)\n    set s = # c\n  end\nend\n"
                .to_owned(),
            vec![p("Expected expression", 4, 13, 65, 66, 4, 14)],
        ),
        (
            "object A\n  state s: # c\nend\n".to_owned(),
            vec![p("Expected type name", 2, 12, 23, 24, 2, 13)],
        ),
        (
            "object # c\nend\n".to_owned(),
            vec![p("Expected object name", 1, 8, 10, 11, 1, 9)],
        ),
        (
            format!("{GUIDE}# c\nXYZ ("),
            vec![p(
                "Unexpected text after `object Guide`",
                14,
                1,
                236,
                239,
                14,
                4,
            )],
        ),
    ] {
        assert_eq!(placed(&compile(&source)), expected, "{source:?}");
    }
}

/// Scripts with comments, a final one with no line break included, compile as before.
#[test]
fn scripts_ending_in_a_comment_compile_as_before() {
    let own = compile(GUIDE);
    assert!(own.diagnostics.is_empty());
    for source in [
        format!("{GUIDE}# done"),
        format!("{GUIDE}  # done\t\u{e9}\r"),
        format!("{}   # the end", GUIDE.trim_end()),
    ] {
        let result = compile(&source);
        assert!(
            result.diagnostics.is_empty(),
            "{source:?}: {:?}",
            result.diagnostics
        );
        assert!(result.artifact.is_some(), "{source:?}");
        assert_eq!(result.ast, own.ast, "{source:?}");
    }
}
