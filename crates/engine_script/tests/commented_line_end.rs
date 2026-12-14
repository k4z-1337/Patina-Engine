//! A diagnostic at the end of a line that ends in a comment is placed at that line's break, where
//! its bytes are, with the comment's columns counted as other text's are (one per character, so a
//! tab or `é` is one; none for `\r`, nor for a leading byte order mark). It used to be placed at
//! the comment's `#` (Peter's decision, item 175). The same line at the end of the file is told at
//! the same place (item 174). Byte spans, wording, codes, the next line's columns and every other
//! diagnostic are as before.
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

/// The column of byte `at` in `source`, counted from the text itself: one per character since the
/// line's start, none for `\r` or for a byte order mark at the very start of the file.
fn column_of(source: &str, at: u32) -> u32 {
    let at = usize::try_from(at).unwrap();
    let line_start = source[..at]
        .rfind('\n')
        .map_or(0, |i| i + 1)
        .max(if source.starts_with('\u{feff}') { 3 } else { 0 });
    let count = source[line_start..at]
        .chars()
        .filter(|c| *c != '\r')
        .count();
    u32::try_from(count).unwrap() + 1
}

fn handler(line: &str) -> String {
    format!("object A\n  state s: Int = 0\n  on interact(player)\n{line}\n  end\nend\n")
}

/// Each source's one diagnostic: at the commented line's break (its bytes, one wide), at the
/// pinned line and column, which the text itself gives too.
fn cases() -> Vec<(String, &'static str, u32, u32)> {
    vec![
        (handler("    say ( # c"), "Expected expression", 4, 14),
        (handler("    say (# c"), "Expected expression", 4, 13),
        (handler("    set s = # c"), "Expected expression", 4, 16),
        (
            handler("    say \"x\" to # c"),
            "Expected expression",
            4,
            19,
        ),
        (handler("    if # c\n    end"), "Expected expression", 4, 11),
        (
            handler("\tsay ( #\t\u{e9}\u{e9}\u{1f33f}"),
            "Expected expression",
            4,
            13,
        ),
        (
            handler("    say ( # c").replace('\n', "\r\n"),
            "Expected expression",
            4,
            14,
        ),
        (handler("    say ( # c\r\r"), "Expected expression", 4, 14),
        (
            "object A\n  state s: # c\nend\n".into(),
            "Expected type name",
            2,
            15,
        ),
        ("object # c\nend\n".into(), "Expected object name", 1, 11),
        (
            "\u{feff}object # c\nend\n".into(),
            "Expected object name",
            1,
            11,
        ),
        (
            "object A extends # c\nend\n".into(),
            "Expected parent object type",
            1,
            21,
        ),
        (
            "import # c\nobject A\nend\n".into(),
            "Expected import path",
            1,
            11,
        ),
        (
            "module # c\nobject A\nend\n".into(),
            "Expected module name",
            1,
            11,
        ),
    ]
}

#[test]
fn a_diagnostic_at_the_end_of_a_commented_line_is_at_its_line_break() {
    for (source, title, line, col) in cases() {
        let got = placed(&compile(&source));
        assert_eq!(got.len(), 1, "{source:?}: {got:?}");
        let (t, l, c, start, end, el, ec) = got[0].clone();
        assert_eq!((t.as_str(), l, c), (title, line, col), "{source:?}");
        let at = usize::try_from(start).unwrap();
        assert_eq!(
            &source[at..usize::try_from(end).unwrap()],
            "\n",
            "{source:?}"
        );
        assert_eq!(column_of(&source, start), col, "{source:?}");
        assert_eq!((el, ec), (line, col + 1), "{source:?}");
    }
}

/// The same line, the file ending there (no line break after it), is told at the same line and
/// column, now at the file's end.
#[test]
fn the_same_line_at_the_end_of_the_file_is_told_alike() {
    for (source, title, line, col) in cases() {
        let cut = source
            .match_indices('\n')
            .nth(usize::try_from(line - 1).unwrap())
            .map(|(i, _)| i)
            .unwrap();
        let at_end = &source[..cut];
        let got = placed(&compile(at_end));
        let first = got.first().unwrap_or_else(|| panic!("{at_end:?}"));
        let end = u32::try_from(at_end.len()).unwrap();
        assert_eq!(
            first,
            &(title.to_owned(), line, col, end, end, line, col),
            "{at_end:?}"
        );
    }
}

/// The line after a commented line starts at column 1, and errors there are where they were, as
/// `ef51da7` placed them (item 174's `final_comment_end.rs` pins text after the object there).
#[test]
fn the_next_line_starts_at_column_1_as_before() {
    let p = |t: &str, l, c, s, e, el, ec| (t.to_owned(), l, c, s, e, el, ec);
    for (source, expected) in [
        (
            handler("    # note\n    say ("),
            vec![p("Expected expression", 5, 10, 70, 71, 5, 11)],
        ),
        (
            handler("    # note \u{e9}\t\u{1f33f}\r\n    say ("),
            vec![p("Expected expression", 5, 10, 79, 80, 5, 11)],
        ),
        (
            handler("    say \"x\" to player # note\n    say ("),
            vec![p("Expected expression", 5, 10, 88, 89, 5, 11)],
        ),
    ] {
        assert_eq!(placed(&compile(&source)), expected, "{source:?}");
    }
}

/// The AST or artifact as JSON, without byte offsets (which a comment moves) or the artifact's hash
/// (taken over them): kinds, names, values, lines and columns.
fn meaning<T: serde::Serialize>(value: &T) -> serde_json::Value {
    fn strip(v: &mut serde_json::Value) {
        match v {
            serde_json::Value::Object(map) => {
                for key in ["start", "end", "artifact_hash"] {
                    map.remove(key);
                }
                map.values_mut().for_each(strip);
            }
            serde_json::Value::Array(items) => items.iter_mut().for_each(strip),
            _ => {}
        }
    }
    let mut v = serde_json::to_value(value).unwrap();
    strip(&mut v);
    v
}

/// A diagnostic whose span ends at a commented line's break starts where it did and ends there.
#[test]
fn a_span_ending_at_a_commented_line_break_ends_at_it() {
    let source = handler("    say tile(x: 1 # c");
    let at_break = |t: &str| (t.to_owned(), 4, 22, 71, 72, 4, 23);
    assert_eq!(&source[71..72], "\n");
    assert_eq!(column_of(&source, 71), 22);
    assert_eq!(
        placed(&compile(&source)),
        [
            at_break("Expected `)`"),
            ("Missing tile argument".to_owned(), 4, 9, 58, 72, 4, 23),
            at_break("Expected `to` in `say` statement"),
        ]
    );
}

/// Scripts with a comment at the end of every line, with comment lines between them, with LF or
/// CRLF line breaks, or after a leading byte order mark, compile to the same meaning as without
/// them: the same AST and artifact at the same lines and columns.
#[test]
fn scripts_with_commented_lines_compile_as_before() {
    let own = compile(GUIDE);
    assert!(own.diagnostics.is_empty());
    let commented: String = GUIDE
        .lines()
        .map(|l| {
            if l.trim().is_empty() {
                format!("{l}\n")
            } else {
                format!("{l}  # note \u{e9}\t\u{1f33f}\n")
            }
        })
        .collect();
    let between: String = GUIDE
        .lines()
        .flat_map(|l| [format!("{l}  # after\n"), "  # between \u{e9}\n".to_owned()])
        .collect();
    let own_between = compile(
        &GUIDE
            .lines()
            .flat_map(|l| [format!("{l}\n"), "\n".to_owned()])
            .collect::<String>(),
    );
    assert!(own_between.diagnostics.is_empty());
    for (source, own) in [
        (commented.clone(), &own),
        (commented.replace('\n', "\r\n"), &own),
        (format!("\u{feff}{commented}"), &own),
        (between.clone(), &own_between),
        (between.replace('\n', "\r\n"), &own_between),
    ] {
        let result = compile(&source);
        assert!(
            result.diagnostics.is_empty(),
            "{source:?}: {:?}",
            result.diagnostics
        );
        assert!(result.artifact.is_some(), "{source:?}");
        assert_eq!(
            meaning(&result.artifact),
            meaning(&own.artifact),
            "{source:?}"
        );
        assert_eq!(meaning(&result.ast), meaning(&own.ast), "{source:?}");
    }
}
