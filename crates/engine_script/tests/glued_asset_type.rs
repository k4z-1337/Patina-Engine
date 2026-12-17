//! An asset type written against its `=` (`param k: Asset<Key>= asset(…)`, or `Asset<Key >= …`)
//! compiles as its spaced twin (`Asset<Key> = …`) does (item 184). The lexer reads `>=` as one
//! token, a comparison's, so the type was left without its `>` and the declaration was refused
//! with "Expected `=`" at the `>=`. Where an asset type's `>` is expected, that token is now read
//! as the `>` and an `=`, as if written apart (more `=` against it are paired again from the
//! first, as the lexer pairs them): nothing else changes. A malformed form is told as its spaced
//! twin is, where its own text is. A `>=` anywhere else, a comparison's, is read as before.
//! `SCRIPTING_DESIGN.md`'s grammar (`… type "=" constant`) does not require a space before a
//! declaration's `=`.
#![forbid(unsafe_code)]

use engine_script::{BehaviorRegistry, CompileResult, compile_pscript, parse_pscript};
use serde_json::Value;

fn compile(source: &str) -> CompileResult {
    compile_pscript(
        "behaviors/guide.pscript",
        source,
        &BehaviorRegistry::with_patina_defaults(),
    )
}

/// `value` without its places (each span, an object of exactly a span's six fields, is made
/// null) or the artifact's hash, which covers the source's bytes.
fn meaning(mut value: Value) -> Value {
    const SPAN: [&str; 6] = ["start", "end", "line", "col", "end_line", "end_col"];
    fn strip(v: &mut Value) {
        match v {
            Value::Object(map)
                if map.len() == SPAN.len() && SPAN.iter().all(|k| map.contains_key(*k)) =>
            {
                *v = Value::Null;
            }
            Value::Object(map) => {
                map.remove("artifact_hash");
                map.values_mut().for_each(strip);
            }
            Value::Array(items) => items.iter_mut().for_each(strip),
            _ => {}
        }
    }
    strip(&mut value);
    value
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

/// (code, title, message, the text its bytes cover, line, column), each start checked against the
/// text.
fn told(source: &str) -> Vec<(String, String, String, String, u32, u32)> {
    compile(source)
        .diagnostics
        .iter()
        .map(|d| {
            let (start, end) = (
                usize::try_from(d.span.start).unwrap(),
                usize::try_from(d.span.end).unwrap(),
            );
            assert_eq!(
                (d.span.line, d.span.col),
                place_of(source, start),
                "{source:?}"
            );
            (
                d.code.clone(),
                d.title.clone(),
                d.message.clone(),
                source[start..end].to_owned(),
                d.span.line,
                d.span.col,
            )
        })
        .collect()
}

fn object(body: &str) -> String {
    format!("object A\n{body}\nend\n")
}

const KEY: &str = "asset(\"keys/a.key\")";

/// Each glued form and its spaced twin: the same artifact and AST, places aside, with no
/// diagnostic.
#[test]
fn a_glued_asset_type_compiles_as_its_spaced_twin() {
    for (glued, spaced) in [
        (
            object(&format!("  param k: Asset<Key>= {KEY}")),
            object(&format!("  param k: Asset<Key> = {KEY}")),
        ),
        (
            object(&format!("  param k: Asset<Key>={KEY}")),
            object(&format!("  param k: Asset<Key> ={KEY}")),
        ),
        (
            object(&format!("  param k: Asset<Key >= {KEY}")),
            object(&format!("  param k: Asset<Key > = {KEY}")),
        ),
        (
            object(&format!("  param k: Asset<Key>=\t{KEY}")),
            object(&format!("  param k: Asset<Key> =\t{KEY}")),
        ),
        (
            object("  state s: Asset<Item>= asset(\"items/berry.item\")"),
            object("  state s: Asset<Item> = asset(\"items/berry.item\")"),
        ),
        (
            object(&format!("  param k: Asset<Any>= {KEY}")),
            object(&format!("  param k: Asset<Any> = {KEY}")),
        ),
        (
            object(&format!("  @id(\"old\")\n  param k: Asset<Key>= {KEY}")),
            object(&format!("  @id(\"old\")\n  param k: Asset<Key> = {KEY}")),
        ),
        (
            object(&format!("  param k: Asset<Key>= {KEY}")).replace('\n', "\r\n"),
            object(&format!("  param k: Asset<Key> = {KEY}")).replace('\n', "\r\n"),
        ),
        // Beside the other declarations that use the type, and a comparison.
        (
            object(&format!(
                "  param k: Asset<Key>= {KEY}\n  state n: Int = 0\n  signal got(key: Asset<Key>)\n  on got(key)\n    if n>=1\n      set n = 0\n    end\n  end"
            )),
            object(&format!(
                "  param k: Asset<Key> = {KEY}\n  state n: Int = 0\n  signal got(key: Asset<Key>)\n  on got(key)\n    if n>=1\n      set n = 0\n    end\n  end"
            )),
        ),
    ] {
        let (g, s) = (compile(&glued), compile(&spaced));
        assert!(g.diagnostics.is_empty(), "{glued:?}: {:?}", g.diagnostics);
        assert!(s.diagnostics.is_empty(), "{spaced:?}: {:?}", s.diagnostics);
        let artifact = serde_json::to_value(g.artifact.expect("compiled")).unwrap();
        assert_eq!(
            meaning(artifact),
            meaning(serde_json::to_value(s.artifact.expect("compiled")).unwrap()),
            "{glued:?}"
        );
        assert_eq!(
            meaning(serde_json::to_value(&g.ast).unwrap()),
            meaning(serde_json::to_value(&s.ast).unwrap()),
            "{glued:?}"
        );
    }
    // What it compiles to: the param's type and default.
    let artifact = serde_json::to_value(
        compile(&object(&format!("  param k: Asset<Key>= {KEY}")))
            .artifact
            .expect("compiled"),
    )
    .unwrap();
    let k = artifact["params"]["k"].to_string();
    assert!(k.contains("Key") && k.contains("keys/a.key"), "{k}");
}

/// A malformed glued form is told as its spaced twin is: the same diagnostics, one column before
/// the twin's where they come after the twin's space (the glued form has none), and at that place
/// in its own text.
#[test]
fn a_malformed_glued_form_is_told_as_its_spaced_twin() {
    for (glued, spaced, at, shift) in [
        // No default; `==` for `=`; a default of the wrong kind.
        (
            object("  param k: Asset<Key>="),
            object("  param k: Asset<Key> ="),
            "\n",
            1,
        ),
        (
            object(&format!("  param k: Asset<Key>== {KEY}")),
            object(&format!("  param k: Asset<Key> == {KEY}")),
            "==",
            1,
        ),
        // More `=` against it are paired from its first, as the lexer pairs them.
        (
            object(&format!("  param k: Asset<Key>=== {KEY}")),
            object(&format!("  param k: Asset<Key> === {KEY}")),
            "==",
            1,
        ),
        (
            object(&format!("  param k: Asset<Key>==== {KEY}")),
            object(&format!("  param k: Asset<Key> ==== {KEY}")),
            "==",
            1,
        ),
        // An `=` apart from the glued one is not joined to it.
        (
            object(&format!("  param k: Asset<Key>= = {KEY}")),
            object(&format!("  param k: Asset<Key> = = {KEY}")),
            "=",
            1,
        ),
        (
            object("  param k: Asset<Key>= 5"),
            object("  param k: Asset<Key> = 5"),
            "5",
            1,
        ),
        (
            object("  param k: Asset<Key>= \"x\""),
            object("  param k: Asset<Key> = \"x\""),
            "\"x\"",
            1,
        ),
        // No kind: told at the `>`, before the twin's space.
        (
            object(&format!("  param k: Asset<>= {KEY}")),
            object(&format!("  param k: Asset<> = {KEY}")),
            ">",
            0,
        ),
        // In a list, a procedure's result and a handler's names, where no `=` goes.
        (
            object("  signal got(k: Asset<Key>=)"),
            object("  signal got(k: Asset<Key> =)"),
            "=",
            1,
        ),
        (
            object("  signal got(k: Asset<Key>= , j: Int)"),
            object("  signal got(k: Asset<Key> = , j: Int)"),
            "=",
            1,
        ),
        (
            object("  proc p(k: Asset<Key>=)\n  end"),
            object("  proc p(k: Asset<Key> =)\n  end"),
            "=",
            1,
        ),
        (
            object("  proc p() -> Asset<Key>=\n  end"),
            object("  proc p() -> Asset<Key> =\n  end"),
            "=",
            1,
        ),
        (
            object("  on got(k: Asset<Key>=)\n  end"),
            object("  on got(k: Asset<Key> =)\n  end"),
            "=",
            1,
        ),
    ] {
        let (g, s) = (told(&glued), told(&spaced));
        assert!(!g.is_empty(), "{glued:?}");
        let shifted: Vec<_> = s
            .into_iter()
            .map(|(code, title, message, text, line, col)| {
                (code, title, message, text, line, col - shift)
            })
            .collect();
        assert_eq!(g, shifted, "{glued:?}");
        assert_eq!(g[0].3, at, "{glued:?}");
        assert!(
            g.iter().all(|d| !d.1.starts_with("Unclosed")),
            "{glued:?}: {g:?}"
        );
    }
}

#[test]
fn a_stray_equals_in_a_typed_parameter_list_is_reported_once() {
    for member in [
        "  signal got(k: Asset<Key> =)",
        "  signal got(k: Asset<Key>=)",
        "  signal got(k: Asset<Key>=, n: Int)",
        "  proc take(k: Asset<Key> =)\n  end",
        "  on got(k: Asset<Key>=)\n  end",
        "  verb use(k: Asset<Key>=) label \"Use\"\n    require true\n  end",
    ] {
        let source = object(member);
        let result = compile(&source);
        assert!(result.artifact.is_none(), "{member}");
        let [d] = result.diagnostics.as_slice() else {
            panic!("{member}: {:?}", result.diagnostics);
        };
        assert_eq!(d.code, "PS0001");
        assert_eq!(d.title, "Expected `)`");
        assert_eq!(d.message, "Close parameter list with `)`.");
        assert_eq!(d.span.text(&source), Some("="));
        assert_eq!(
            (d.span.line, d.span.col),
            place_of(&source, source.find('=').unwrap())
        );
    }
    let valid = compile(&object("  signal got(k: Asset<Key>, n: Int)"));
    assert!(valid.diagnostics.is_empty(), "{:?}", valid.diagnostics);
    assert!(valid.artifact.is_some());
}

/// Pinned: a glued declaration with no default, told at its line's end.
#[test]
fn a_glued_declaration_with_no_default_is_told_at_its_line_end() {
    assert_eq!(
        told(&object("  param k: Asset<Key>=")),
        [(
            "PS0001".to_owned(),
            "Expected expression".to_owned(),
            "Provide a value, variable, string `\"...\"`, or number here.".to_owned(),
            "\n".to_owned(),
            2,
            23
        )]
    );
}

/// A `>=` that is a comparison is read as before, in places a Bool expression goes (a condition,
/// `let`, `set`, `and`, `not`, an equality, a signal's argument after a timer, a `return` and a
/// verb's `require`), and so is an expression written like a glued asset type: pinned as `5af06c9` told
/// them. A `>=` after a closed type, or after a type with no `<`, is told as before too.
#[test]
fn a_comparison_and_other_greater_equals_are_read_as_before() {
    let source = |body: &str| {
        format!(
            "object A\n  state n: Int = 0\n  state b: Bool = false\n  signal got(ok: Bool)\n  on got(ok)\n    set b = ok\n  end\n  on interact(player)\n{body}\n  end\n  proc big(x: Int) -> Bool\n    return x>=10\n  end\n  verb go(player: Entity) label \"Go\"\n    require n>=0\n  end\nend\n"
        )
    };
    let comparisons = |source: &str| {
        serde_json::to_string(&parse_pscript(source).0)
            .unwrap()
            .matches("\"Ge\"")
            .count()
    };
    // Each compiles, with its comparisons and the two in the procedure and the verb.
    for (body, ge) in [
        ("    if n>=1\n      say \"a\" to player\n    end", 1),
        ("    let c = n>=1\n    set b = (n>=2) and c", 2),
        ("    set b = not (n>=1)", 1),
        ("    set b = (n>=1) == b", 1),
        ("    after 1 ticks emit got(ok: n>=1)", 1),
        ("    set b = big(x: n)", 0),
    ] {
        let s = source(body);
        let result = compile(&s);
        assert!(
            result.diagnostics.is_empty(),
            "{body:?}: {:?}",
            result.diagnostics
        );
        assert!(result.artifact.is_some(), "{body:?}");
        assert_eq!(comparisons(&s), ge + 2, "{body:?}");
    }
    let one = |title: &str, message: &str, at: &str, line, col| {
        (
            "PS0001".to_owned(),
            title.to_owned(),
            message.to_owned(),
            at.to_owned(),
            line,
            col,
        )
    };
    let chained = |col| {
        one(
            "Chained comparisons are not allowed",
            "Write `a < b and b < c` instead of chaining `<`.",
            "<",
            11,
            col,
        )
    };
    let end_of_line = |col| {
        one(
            "Expected end of line",
            "Start the next statement on a new line.",
            ">=",
            11,
            col,
        )
    };
    let no_expression = |at: &str, line, col| {
        one(
            "Expected expression",
            "Provide a value, variable, string `\"...\"`, or number here.",
            at,
            line,
            col,
        )
    };
    for (body, expected) in [
        (
            "    let Asset = 1\n    let Key = 2\n    set b = Asset<Key>=1",
            vec![chained(18), end_of_line(22)],
        ),
        (
            "    let Asset = 1\n    let Key = 2\n    set b = Asset<Key >= 1",
            vec![chained(18), end_of_line(23)],
        ),
        (
            "    let Asset = 1\n    set b = Asset<>=1",
            vec![no_expression(">=", 10, 19)],
        ),
        (
            "    let x = 1\n    let Key = 2\n    set b = x<Key>==1",
            vec![chained(14), end_of_line(18)],
        ),
        (
            "    if n>=\n      say \"a\" to player\n    end",
            vec![no_expression("\n", 9, 11)],
        ),
    ] {
        assert_eq!(told(&source(body)), expected, "{body:?}");
    }
    let no_equals = |at: &str, col| {
        (
            "PS0001".to_owned(),
            "Expected `=`".to_owned(),
            "Add `= <value>` here.".to_owned(),
            at.to_owned(),
            2,
            col,
        )
    };
    for (source, expected) in [
        // A `>` too many, then `>=`; a type with no `<`.
        (
            object(&format!("  param k: Asset<Key>>= {KEY}")),
            vec![no_equals(">=", 22)],
        ),
        (object("  param k: Int>= 3"), vec![no_equals(">=", 15)]),
        (object("  param k: Asset>= 3"), vec![no_equals(">=", 17)]),
    ] {
        assert_eq!(told(&source), expected, "{source:?}");
    }
}

/// Many glued types are each read. (The split rewrites tokens in place, so that this parses in
/// time linear in the file; this test does not time it.)
#[test]
fn many_glued_types_are_each_read() {
    let lines = 20_000;
    let source: String = std::iter::once("object A\n".to_owned())
        .chain((0..lines).map(|i| format!("  param k{i}:Asset<Key>={KEY}\n")))
        .chain(std::iter::once("end\n".to_owned()))
        .collect();
    let (ast, diagnostics) = parse_pscript(&source);
    assert!(diagnostics.is_empty(), "{:?}", diagnostics.first());
    assert_eq!(ast.expect("parsed").object.members.len(), lines);
}
