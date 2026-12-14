//! A group, `( expression )`, left without its `)` is refused: PS0001 "Expected `)`" where the `)`
//! was expected (the token there, the line break or the file's end), as an argument list left open
//! is told, and parsing goes on after it. It used to compile as if closed (item 176). Closed and
//! nested groups, and every other diagnostic, are as before.
#![forbid(unsafe_code)]

use engine_script::{BehaviorRegistry, CompileResult, compile_pscript};

fn compile(source: &str) -> CompileResult {
    compile_pscript(
        "behaviors/guide.pscript",
        source,
        &BehaviorRegistry::with_patina_defaults(),
    )
}

/// An object whose handler body is `line`, with a state, a signal and a procedure to name.
fn handler(line: &str) -> String {
    format!(
        "object A\n  state s: Int = 0\n  signal ping(n: Int)\n  proc twice(n: Int) -> Int\n    \
         return n * 2\n  end\n  on interact(player)\n{line}\n  end\nend\n"
    )
}

/// (title, message, line, column, the text its bytes cover, end line, end column).
type Told = (String, String, u32, u32, String, u32, u32);

fn told(source: &str) -> Vec<Told> {
    compile(source)
        .diagnostics
        .iter()
        .map(|d| {
            assert_eq!(d.code, "PS0001", "{d:?}");
            let s = d.span;
            let text = &source[usize::try_from(s.start).unwrap()..usize::try_from(s.end).unwrap()];
            (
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

fn unclosed(line: u32, col: u32, at: &str) -> Told {
    let width = u32::try_from(at.chars().count()).unwrap();
    (
        "Expected `)`".to_owned(),
        "Close parenthesized expression with `)`.".to_owned(),
        line,
        col,
        at.to_owned(),
        line,
        col + width,
    )
}

#[test]
fn an_unclosed_group_is_refused_where_its_closing_parenthesis_was_expected() {
    for (body, line, col, at) in [
        ("    say (\"x\" to player", 8, 14, "to"),
        ("    say \"x\" to (player", 8, 23, "\n"),
        ("    set s = (1 + 2", 8, 19, "\n"),
        ("    set s = ((1 + 2)", 8, 21, "\n"),
        ("    set s = (1 + (2)", 8, 21, "\n"),
        ("    set s = (1 + 2) * (3", 8, 25, "\n"),
        ("    set s = (1 + 2 * 3", 8, 23, "\n"),
        ("    set s = -(1", 8, 16, "\n"),
        ("    let b = not (s == 1", 8, 24, "\n"),
        ("    set s = (1 # c", 8, 19, "\n"),
        ("    if (s == 1\n      set s = 2\n    end", 8, 15, "\n"),
        (
            "    if (s == 1) and (s < 3\n      set s = 2\n    end",
            8,
            27,
            "\n",
        ),
        ("    repeat (2\n      set s = 2\n    end", 8, 14, "\n"),
        ("    after (3 ticks emit ping(n: 1)", 8, 14, "ticks"),
        ("    say \"x\" to tile(x: (1, y: 2)", 8, 26, ","),
    ] {
        let source = handler(body);
        let result = compile(&source);
        assert!(result.artifact.is_none(), "{body:?}");
        let got = told(&source);
        assert_eq!(got, [unclosed(line, col, at)], "{body:?}");
        let start = usize::try_from(result.diagnostics[0].span.start).unwrap();
        assert_eq!(place_of(&source, start), (line, col), "{body:?}");
    }
    for (source, line, col) in [
        (
            "object A\n  proc one() -> Int\n    return (1\n  end\nend\n",
            3,
            14,
        ),
        ("object A\n  state s: Int = (1\nend\n", 2, 20),
        ("object A\n  param p: Text = (\"hi\"\nend\n", 2, 24),
        (
            "object A\n  verb talk(player: Entity) label \"Talk\"\n    require (true\n  end\nend\n",
            3,
            18,
        ),
        ("object A\r\n  state s: Int = (1\r\nend\r\n", 2, 20),
    ] {
        assert_eq!(told(source), [unclosed(line, col, "\n")], "{source:?}");
        let start = compile(source).diagnostics[0].span.start;
        let start = usize::try_from(start).unwrap();
        assert_eq!(place_of(source, start), (line, col), "{source:?}");
    }
}

/// Each group left open is told, and the other errors at the same place are told as before.
#[test]
fn an_unclosed_group_beside_other_errors() {
    let unclosed_object = (
        "Unclosed `object A`".to_owned(),
        "Add `end` at the bottom of the object definition.".to_owned(),
    );
    // Two groups left open: two `)` expected.
    assert_eq!(
        told(&handler("    set s = ((1 + 2")),
        [unclosed(8, 20, "\n"), unclosed(8, 20, "\n")]
    );
    // A group left open before more text: the line's end is expected there too, as for an
    // argument list.
    assert_eq!(
        told(&handler("    set s = (1 2)")),
        [
            unclosed(8, 16, "2"),
            (
                "Expected end of line".to_owned(),
                "Start the next statement on a new line.".to_owned(),
                8,
                16,
                "2".to_owned(),
                8,
                17
            ),
        ]
    );
    // A `say` with no `to`: the group first, then the `to`.
    assert_eq!(
        told(&handler("    say (\"x\"")),
        [
            unclosed(8, 13, "\n"),
            (
                "Expected `to` in `say` statement".to_owned(),
                "Write `say \"Hello!\" to player`.".to_owned(),
                8,
                13,
                "\n".to_owned(),
                8,
                14
            ),
        ]
    );
    // At the end of the file, after the expression, before the open object.
    let source = "object A\n  state s: Int = 0\n  on interact(player)\n    set s = (1";
    let end = u32::try_from(source.len()).unwrap();
    let got = told(source);
    assert_eq!(got.len(), 2, "{got:?}");
    assert_eq!(got[0], unclosed(4, 15, ""));
    assert_eq!((got[1].0.clone(), got[1].1.clone()), unclosed_object);
    assert_eq!((got[1].2, got[1].3, got[1].4.as_str()), (4, 15, ""));
    assert_eq!(
        compile(source).diagnostics[0].span.start,
        end,
        "at the file's end"
    );
}

/// The span of a `set`'s value, found in the AST as JSON.
fn set_value_span(result: &CompileResult) -> (u64, u64) {
    fn find(v: &serde_json::Value) -> Option<&serde_json::Value> {
        match v {
            serde_json::Value::Object(map) => map
                .get("Set")
                .and_then(|set| set.get("value"))
                .and_then(|value| value.get("span"))
                .or_else(|| map.values().find_map(find)),
            serde_json::Value::Array(items) => items.iter().find_map(find),
            _ => None,
        }
    }
    let ast = serde_json::to_value(&result.ast).unwrap();
    let span = find(&ast).unwrap_or_else(|| panic!("no `set` in {ast}"));
    (
        span["start"].as_u64().unwrap(),
        span["end"].as_u64().unwrap(),
    )
}

/// A group left open is kept in the AST Studio holds for a script with errors, from its `(` to
/// the end of its expression (the `)` it lacks is not there to cover).
#[test]
fn an_unclosed_group_spans_from_its_parenthesis_to_its_expression() {
    for (body, covered) in [
        ("    set s = (1 + 2", "(1 + 2"),
        ("    set s = (1 + 2) * (3", "(1 + 2) * (3"),
        ("    set s = (1 + 2)", "(1 + 2)"),
    ] {
        let source = handler(body);
        let (start, end) = set_value_span(&compile(&source));
        let text = &source[usize::try_from(start).unwrap()..usize::try_from(end).unwrap()];
        assert_eq!(text, covered, "{body:?}");
    }
}

/// Errors involving parentheses that were already told are as `e34e88b` told them.
#[test]
fn other_errors_with_parentheses_are_as_before() {
    let close_args = |line, col, at: &str| {
        let mut t = unclosed(line, col, at);
        t.1 = "Close argument list with `)`.".to_owned();
        t
    };
    for (body, expected) in [
        (
            "    set s = (",
            vec![(
                "Expected expression".to_owned(),
                "Provide a value, variable, string `\"...\"`, or number here.".to_owned(),
                8,
                14,
                "\n".to_owned(),
                8,
                15,
            )],
        ),
        (
            "    after 3 ticks emit ping(n: (1)",
            vec![close_args(8, 35, "\n")],
        ),
        (
            "    set s = twice(n: (1 + 2)",
            vec![close_args(8, 29, "\n")],
        ),
        ("    call twice(n: 1", vec![close_args(8, 20, "\n")]),
    ] {
        assert_eq!(told(&handler(body)), expected, "{body:?}");
    }
}

/// The AST or artifact as JSON without its places (byte offsets, lines and columns, which a
/// group's parentheses move) or the artifact's hash (taken over its source): what it means.
fn meaning<T: serde::Serialize>(value: &T) -> serde_json::Value {
    fn strip(v: &mut serde_json::Value) {
        match v {
            serde_json::Value::Object(map) => {
                for key in [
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
    let mut v = serde_json::to_value(value).unwrap();
    strip(&mut v);
    v
}

/// Closed and nested groups compile, with no diagnostic, to what the same expression means
/// without the parentheses that do not change its order.
#[test]
fn closed_and_nested_groups_compile_as_before() {
    for (grouped, plain) in [
        ("    say (\"x\") to player", "    say \"x\" to player"),
        ("    say \"x\" to (player)", "    say \"x\" to player"),
        ("    set s = ((1 + 2))", "    set s = 1 + 2"),
        ("    set s = (1 + (2))", "    set s = 1 + 2"),
        ("    set s = (1 + 2) * (3)", "    set s = (1 + 2) * 3"),
        ("    set s = 1 + (2 * 3)", "    set s = 1 + 2 * 3"),
        ("    set s = -(1)", "    set s = -1"),
        ("    let b = (not ((s == 1)))", "    let b = not (s == 1)"),
        ("    set s = (1) # c", "    set s = 1 # c"),
        (
            "    if ((s == 1)) and (s < 3)\n      set s = 2\n    end",
            "    if s == 1 and s < 3\n      set s = 2\n    end",
        ),
        (
            "    repeat (2)\n      set s = 2\n    end",
            "    repeat 2\n      set s = 2\n    end",
        ),
        (
            "    after (3) ticks emit ping(n: (1))",
            "    after 3 ticks emit ping(n: 1)",
        ),
        (
            "    set s = twice(n: ((1 + 2)))",
            "    set s = twice(n: 1 + 2)",
        ),
    ] {
        let (g, p) = (compile(&handler(grouped)), compile(&handler(plain)));
        assert!(g.diagnostics.is_empty(), "{grouped:?}: {:?}", g.diagnostics);
        assert!(p.diagnostics.is_empty(), "{plain:?}: {:?}", p.diagnostics);
        assert!(g.artifact.is_some(), "{grouped:?}");
        assert_eq!(meaning(&g.artifact), meaning(&p.artifact), "{grouped:?}");
        assert_eq!(meaning(&g.ast), meaning(&p.ast), "{grouped:?}");
    }
    // A group that changes the order means something else, as before.
    let (g, p) = (
        compile(&handler("    set s = (1 + 2) * 3")),
        compile(&handler("    set s = 1 + 2 * 3")),
    );
    assert!(g.diagnostics.is_empty() && p.diagnostics.is_empty());
    assert_ne!(meaning(&g.artifact), meaning(&p.artifact));
}
