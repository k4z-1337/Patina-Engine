//! A `.pscript` file holds one `object Name ... end`: only comments and blank lines may follow
//! its `end`. Text after it (`XYZ (`, a second object, a stray `end`) is refused with a syntax
//! diagnostic at the first thing after the object (item 168); it used to compile with no word,
//! the text ignored. What was already reported, and scripts with nothing after the object, are as
//! before: an error inside the object is reported alone, as the `end` its body stops at may be a
//! member's, and text the lexer already refused where it starts is not reported twice.
#![forbid(unsafe_code)]

use engine_script::{
    BehaviorRegistry, CompileResult, DiagnosticSeverity, compile_pscript, parse_pscript,
};

const GUIDE: &str = include_str!("../../../testdata/patina-script/guide.pscript");
const TITLE: &str = "Unexpected text after `object Guide`";
/// The message, for an object that ends on `line`.
fn message(line: u32) -> String {
    format!(
        "A `.pscript` file holds one `object Name ... end`, and this one ends at the `end` on line \
         {line}. Remove this text, or an extra `end` above it."
    )
}

fn compile(source: &str) -> CompileResult {
    compile_pscript(
        "behaviors/guide.pscript",
        source,
        &BehaviorRegistry::with_patina_defaults(),
    )
}

/// (code, title, line, column) of each diagnostic, all errors.
fn diagnostics(result: &CompileResult) -> Vec<(String, String, u32, u32)> {
    result
        .diagnostics
        .iter()
        .map(|d| {
            assert_eq!(d.severity, DiagnosticSeverity::Error, "{d:?}");
            (d.code.clone(), d.title.clone(), d.span.line, d.span.col)
        })
        .collect()
}

#[test]
fn text_after_the_object_is_refused_where_it_starts() {
    let own = compile(GUIDE);
    assert!(own.diagnostics.is_empty(), "{:?}", own.diagnostics);
    assert!(own.artifact.is_some());
    let last_line = u32::try_from(GUIDE.lines().count()).unwrap();
    let before_end = GUIDE.trim_end().strip_suffix("end").unwrap();
    // (the source, where the text after the object starts)
    let cases = [
        (format!("{GUIDE}XYZ ("), (last_line + 1, 1)),
        (format!("{GUIDE}XYZ (\n"), (last_line + 1, 1)),
        (format!("{GUIDE}XYZ\n"), (last_line + 1, 1)),
        (format!("{GUIDE}(\n"), (last_line + 1, 1)),
        (format!("{GUIDE})\n"), (last_line + 1, 1)),
        (format!("{GUIDE}42\n"), (last_line + 1, 1)),
        (format!("{GUIDE}end\n"), (last_line + 1, 1)),
        (format!("{GUIDE}object Second\nend\n"), (last_line + 1, 1)),
        (
            format!("{GUIDE}\n\n  # a note\n  XYZ (\n"),
            (last_line + 4, 3),
        ),
        (format!("{before_end}end XYZ\n"), (last_line, 5)),
        (format!("{before_end}end end\n"), (last_line, 5)),
    ];
    for (source, (line, column)) in cases {
        let result = compile(&source);
        assert_eq!(
            diagnostics(&result),
            [("PS0001".to_owned(), TITLE.to_owned(), line, column)],
            "{source:?}"
        );
        assert_eq!(result.diagnostics[0].message, message(last_line));
        assert!(result.artifact.is_none(), "{source:?}");
        // The object itself still parses as it does alone, so Outline and Cards stay live.
        assert_eq!(result.ast, own.ast, "{source:?}");
    }
}

/// A stray `end` inside the object ends it early: what follows (here a state, and the object's
/// own `end`) used to be dropped without a word. It is told where it starts, naming the line the
/// object ended on, so the extra `end` above can be found.
#[test]
fn a_stray_end_inside_the_object_is_told_at_what_it_cuts_off() {
    let source = "object A\n  on interact(player)\n    say \"hi\" to player\n    end\n  end\n  state s: Int = 0\nend\n";
    let result = compile(source);
    assert_eq!(
        diagnostics(&result),
        [(
            "PS0001".to_owned(),
            "Unexpected text after `object A`".to_owned(),
            6,
            3
        )]
    );
    assert_eq!(result.diagnostics[0].message, message(5));
}

#[test]
fn comments_and_blank_lines_after_the_object_are_as_before() {
    let own = compile(GUIDE);
    let before_end = GUIDE.trim_end().strip_suffix("end").unwrap();
    for source in [
        format!("{GUIDE}# done\n"),
        format!("{GUIDE}# done"),
        format!("{GUIDE}\n\n   \n\t\n"),
        format!("{GUIDE}\r\n# done\r\n"),
        format!("{before_end}end"),
        format!("{before_end}end   # done\n"),
        format!("# about the guide\n\n{GUIDE}"),
    ] {
        let result = compile(&source);
        assert!(
            result.diagnostics.is_empty(),
            "{source:?}: {:?}",
            result.diagnostics
        );
        assert!(result.artifact.is_some(), "{source:?}");
        if source.starts_with("# about") {
            assert_eq!(
                result.artifact.as_ref().map(|a| &a.object_name),
                own.artifact.as_ref().map(|a| &a.object_name)
            );
        } else {
            // Nothing before the object's `end` moved: the same tree. (The compiled artifact's
            // hash covers the source's bytes, so it differs with the text, as before.)
            assert_eq!(result.ast, own.ast, "{source:?}");
        }
    }
}

#[test]
fn what_was_already_reported_is_as_before() {
    // An unclosed object, a member that does not parse, an empty file and a file of comments.
    for (source, expected) in [
        (
            "object Broken\n  on oops(\nend\n",
            // Its handler's `(` left open is told first, where its `)` was expected (item 177).
            vec![
                ("PS0001", "Expected `)`", 2, 11),
                ("PS0001", "Unclosed `object Broken`", 4, 1),
            ],
        ),
        ("", vec![("PS0001", "Expected `object` declaration", 1, 1)]),
        (
            "# nothing\n",
            vec![("PS0001", "Expected `object` declaration", 2, 1)],
        ),
        // Where the file ends after its comment (item 174; it was at column 1).
        (
            "# nothing",
            vec![("PS0001", "Expected `object` declaration", 1, 10)],
        ),
    ] {
        let result = compile(source);
        let expected: Vec<_> = expected
            .into_iter()
            .map(|(code, title, line, column)| (code.to_owned(), title.to_owned(), line, column))
            .collect();
        assert_eq!(diagnostics(&result), expected, "{source:?}");
    }
    // An error inside the object is reported as before, with nothing about text after it: the
    // `end` the body stops at may be a member's (the object's own `end` is then left over), so
    // text after the object is told once the body parses. Each list is what `bfb9689` gave.
    let if_paren = GUIDE.replace("if not greeted", "if (");
    let in_body = [
        (
            "object Inner\n  on interact(player)\n    say (\n  end\nend\n".to_owned(),
            vec![("Expected expression", 3, 10)],
        ),
        (
            "object Inner\n  on interact(player)\n    say (\n  end\nend\nXYZ (\n".to_owned(),
            vec![("Expected expression", 3, 10)],
        ),
        (
            if_paren.clone(),
            vec![("Expected expression", 5, 9), ("Unexpected statement", 8, 5)],
        ),
        (
            format!("{if_paren}XYZ (\n"),
            vec![("Expected expression", 5, 9), ("Unexpected statement", 8, 5)],
        ),
        (
            "object A\n  on interact(player: Bogus)\n    say \"hi\" to player\n  end\nend\n"
                .to_owned(),
            vec![
                ("Unknown type `Bogus`", 2, 23),
                ("Unexpected declaration inside `object`", 3, 5),
            ],
        ),
        (
            "object X\n  on interact(player)\n    repeat\n      say \"a\" to player\n    end\n  end\nend\n"
                .to_owned(),
            vec![("Expected expression", 3, 11)],
        ),
        (
            "object X\n  on interact\n    say \"a\" to player\n  end\nend\n".to_owned(),
            vec![
                ("Expected `(`", 2, 14),
                ("Unexpected declaration inside `object`", 3, 5),
            ],
        ),
    ];
    let in_body = in_body.into_iter().chain([
        // An error at the end of the object's own line skips what follows on it (here a
        // handler's opening), so the `end` the body stops at is the handler's.
        (
            "object A on interact(player)\n  end\nend\n".to_owned(),
            vec![("Expected end of line", 1, 10)],
        ),
        (
            "object A proc p()\n    # todo\n  end\nend\n".to_owned(),
            vec![("Expected end of line", 1, 10)],
        ),
    ]);
    for (source, expected) in in_body {
        let expected: Vec<_> = expected
            .into_iter()
            .map(|(title, line, column)| ("PS0001".to_owned(), title.to_owned(), line, column))
            .collect();
        assert_eq!(diagnostics(&compile(&source)), expected, "{source:?}");
    }
    // A lexer error inside an object whose body parses (a stray character) does not hide text
    // after the object.
    let stray = GUIDE.replace("set greeted = true", "set greeted = true $");
    let (_, diags) = parse_pscript(&format!("{stray}XYZ (\n"));
    let next = u32::try_from(GUIDE.lines().count()).unwrap() + 1;
    assert_eq!(
        diags
            .iter()
            .map(|d| (d.title.as_str(), d.span.line, d.span.col))
            .collect::<Vec<_>>(),
        [
            ("Unexpected character `$`", 7, 26),
            ("Unexpected text after `object Guide`", next, 1)
        ]
    );
    // Text the lexer already refuses where it starts after the object is reported once, in
    // the lexer's words; a lexer error later in the text does not hide it.
    let after = ("Unexpected text after `object Guide`", next, 1);
    for (tail, expected) in [
        (
            "\"unterminated\n".to_owned(),
            vec![("Unterminated string literal", next, 1)],
        ),
        (
            "$ XYZ\n".to_owned(),
            vec![("Unexpected character `$`", next, 1)],
        ),
        (
            "XYZ $\n".to_owned(),
            vec![("Unexpected character `$`", next, 5), after],
        ),
        (
            "$\nXYZ (\n".to_owned(),
            vec![("Unexpected character `$`", next, 1)],
        ),
        (
            "object Second\n  on interact(player)\n    say \"hi to player\n  end\nend\n".to_owned(),
            vec![("Unterminated string literal", next + 2, 9), after],
        ),
    ] {
        let (_, diags) = parse_pscript(&format!("{GUIDE}{tail}"));
        assert!(
            diags.iter().all(|d| d.span.line >= next),
            "{tail:?}: {diags:?}"
        );
        assert_eq!(
            diags
                .iter()
                .map(|d| (d.title.as_str(), d.span.line, d.span.col))
                .collect::<Vec<_>>(),
            expected,
            "{tail:?}"
        );
    }
}
