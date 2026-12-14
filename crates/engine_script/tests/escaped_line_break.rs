//! A line break taken by a backslash in a text (`"a\` at a line's end, the text going on below)
//! is still a line break: every token, span and diagnostic after it names the line and column its
//! bytes are on (item 181). It used to be counted on the line above, one line too low for each,
//! and its columns went on from that line. Its meaning is unchanged: the text goes on, holding a
//! line break, as before (`SCRIPTING_DESIGN.md` gives strings JSON's escapes, which have no
//! backslash before a line break; whether it is refused is filed with the other unknown escapes).
//! With CRLF the backslash takes the `\r`, and the text ends unterminated at the `\n`, as before.
#![forbid(unsafe_code)]

use engine_script::{
    BehaviorRegistry, CompileResult, ScriptCardKind, build_cards_from_ast, compile_pscript,
    parse_pscript,
};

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

/// `value` without its places (spans and their fields) or the artifact's hash.
fn meaning(mut value: serde_json::Value) -> serde_json::Value {
    fn strip(v: &mut serde_json::Value) {
        match v {
            serde_json::Value::Object(map) => {
                for key in [
                    "span",
                    "start",
                    "end",
                    "line",
                    "col",
                    "end_line",
                    "end_col",
                    "artifact_hash",
                ] {
                    map.remove(key);
                }
                map.values_mut().for_each(strip);
            }
            serde_json::Value::Array(items) => items.iter_mut().for_each(strip),
            _ => {}
        }
    }
    strip(&mut value);
    value
}

fn handler(body: &str) -> String {
    format!("object A\n  on interact(player)\n{body}\n  end\nend\n")
}

/// (title, the text its bytes cover, line, column).
fn told(source: &str) -> Vec<(String, String, u32, u32)> {
    let result = compile(source);
    result
        .diagnostics
        .iter()
        .map(|d| {
            let (start, end) = (
                usize::try_from(d.span.start).unwrap(),
                usize::try_from(d.span.end).unwrap(),
            );
            // Each diagnostic's start and end are where its bytes are.
            assert_eq!(
                (d.span.line, d.span.col),
                place_of(source, start),
                "{source:?}: {d:?}"
            );
            assert_eq!(
                (d.span.end_line, d.span.end_col),
                place_of(source, end),
                "{source:?}: {d:?}"
            );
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

/// Each diagnostic after one, two or more escaped line breaks, on the continued line or below it,
/// is where its bytes are.
#[test]
fn each_diagnostic_after_an_escaped_line_break_is_where_its_bytes_are() {
    let oops = "Unknown name `oops`";
    for (source, expected) in [
        (
            handler("    say \"a\\\nb\" to player\n    say oops to player"),
            vec![one(oops, "oops", 5, 9)],
        ),
        (
            handler("    say \"a\\\nb\" to playr"),
            vec![one("Unknown name `playr`", "playr", 4, 7)],
        ),
        (
            handler("    say \"a\\\nb\\\nc\" to player\n    say oops to player"),
            vec![one(oops, "oops", 6, 9)],
        ),
        (
            handler(
                "    say \"a\\\nb\" to player\n    say \"c\\\n\u{e9}\" to player\n    say oops to player",
            ),
            vec![one(oops, "oops", 7, 9)],
        ),
        (
            "object A\n  param t: Text = \"a\\\nb\"\n  state s: Intt = 0\nend\n".to_owned(),
            vec![one("Unknown type `Intt`", "Intt", 4, 12)],
        ),
        (
            "object A\n  @id(\"a\\\nb\")\n  state s: Int = 0\n  state t: Intt = 0\nend\n"
                .to_owned(),
            vec![one("Unknown type `Intt`", "Intt", 5, 12)],
        ),
        // Unterminated after it: the text ends on the line below, and so does what follows.
        (
            "object A\n  param t: Text = \"a\\\n".to_owned(),
            vec![
                one("Unterminated string literal", "\"a\\\n", 2, 19),
                one("Unclosed `object A`", "", 3, 1),
            ],
        ),
        (
            "object A\n  param t: Text = \"a\\\nb\nend\n".to_owned(),
            vec![one("Unterminated string literal", "\"a\\\nb", 2, 19)],
        ),
    ] {
        assert_eq!(told(&source), expected, "{source:?}");
    }
}

/// The text after the object is told on its line, and so is the `end` its message names.
#[test]
fn text_after_the_object_names_the_lines_its_bytes_are_on() {
    let source = "object A\n  param t: Text = \"a\\\nb\"\nend\nXYZ\n";
    assert_eq!(
        told(source),
        [one("Unexpected text after `object A`", "XYZ", 5, 1)]
    );
    let message = &compile(source).diagnostics[0].message;
    assert!(message.contains("the `end` on line 4"), "{message}");
}

/// The text keeps its meaning: it goes on below, holding a line break, and compiles as the same
/// text written with `\n` does.
#[test]
fn an_escaped_line_break_keeps_its_meaning() {
    let continued = handler("    say \"a\\\nb\" to player");
    let escaped = handler("    say \"a\\nb\" to player");
    let (c, e) = (compile(&continued), compile(&escaped));
    assert!(
        c.diagnostics.is_empty() && e.diagnostics.is_empty(),
        "{:?} {:?}",
        c.diagnostics,
        e.diagnostics
    );
    let (c, e) = (
        serde_json::to_value(c.artifact.expect("compiled")).unwrap(),
        serde_json::to_value(e.artifact.expect("compiled")).unwrap(),
    );
    // The same behavior, but for where things are (the continued text is a byte longer and
    // ends a line lower) and the hash over those places.
    assert_eq!(meaning(c), meaning(e));
    let text = |source: &str| {
        let (ast, _) = parse_pscript(source);
        let ast = serde_json::to_string(&ast.expect("parsed")).unwrap();
        ast.contains("\"Text\":\"a\\nb\"")
    };
    assert!(text(&continued) && text(&escaped));
}

/// With CRLF the backslash takes the `\r` and the text ends at the `\n`, unterminated, as
/// `090ef03` told it.
#[test]
fn with_crlf_it_is_told_as_before() {
    let source = handler("    say \"a\\\nb\" to player").replace('\n', "\r\n");
    let told: Vec<(String, u32, u32, u32, u32)> = compile(&source)
        .diagnostics
        .iter()
        .map(|d| {
            (
                d.title.clone(),
                d.span.line,
                d.span.col,
                d.span.end_line,
                d.span.end_col,
            )
        })
        .collect();
    assert_eq!(
        told,
        [
            ("Unterminated string literal".to_owned(), 3, 9, 3, 13),
            ("Unterminated string literal".to_owned(), 4, 2, 4, 14),
            ("Expected `to` in `say` statement".to_owned(), 3, 13, 3, 14),
            ("Unexpected statement".to_owned(), 4, 1, 4, 2),
        ]
    );
}

/// Studio's say card places a continued text, grouped or not, where its bytes are.
#[test]
fn a_say_card_places_a_continued_text_where_its_bytes_are() {
    for say in [
        "    say \"a\\\nb\" to player",
        "    say (\"a\\\nb\") to player",
        "    say ( \"a\\\nb\\\ncd\" ) to player",
        "    say (\"ab\") to player",
    ] {
        let source = handler(say);
        let (ast, diagnostics) = parse_pscript(&source);
        assert!(diagnostics.is_empty(), "{say:?}: {diagnostics:?}");
        let groups = build_cards_from_ast(&ast.expect("parsed"), &source);
        let ScriptCardKind::Say { literal_span, .. } = &groups[0].cards[0].kind else {
            panic!("{say:?}: {groups:?}");
        };
        let span = literal_span.expect("a literal");
        let (start, end) = (
            usize::try_from(span.start).unwrap(),
            usize::try_from(span.end).unwrap(),
        );
        assert!(source[start..end].starts_with('"') && source[start..end].ends_with('"'));
        assert_eq!((span.line, span.col), place_of(&source, start), "{say:?}");
        assert_eq!(
            (span.end_line, span.end_col),
            place_of(&source, end),
            "{say:?}"
        );
    }
}
