//! A `.pscript` file saved with a UTF-8 byte order mark at its start, as some editors write one,
//! compiles as the same script without it (item 173). It used to be refused as an unexpected
//! character. Spans stay byte offsets into the text as given, so they index the text that holds
//! the mark (Studio's card edits and reveal cut it at those offsets); the mark takes no column,
//! as an editor that hides it shows the line. A mark anywhere else, or a second one, is refused
//! as before.
#![forbid(unsafe_code)]

use engine_script::{
    BehaviorRegistry, CompileResult, EventCardGroup, ScriptCard, ScriptCardKind,
    append_say_card_to_handler, apply_card_bool_toggle, apply_card_say_edit, build_cards_from_ast,
    compile_pscript,
};
use serde_json::Value;

const GUIDE: &str = include_str!("../../../testdata/patina-script/guide.pscript");
const BOM: &str = "\u{feff}";
/// The mark's length in bytes, which every span after it is offset by.
const BOM_BYTES: u64 = 3;

fn compile(source: &str) -> CompileResult {
    compile_pscript(
        "behaviors/guide.pscript",
        source,
        &BehaviorRegistry::with_patina_defaults(),
    )
}

/// (title, line, column, start byte) of each diagnostic.
fn diagnostics(result: &CompileResult) -> Vec<(String, u32, u32, u32)> {
    result
        .diagnostics
        .iter()
        .map(|d| (d.title.clone(), d.span.line, d.span.col, d.span.start))
        .collect()
}

/// `value` with every span's byte offsets moved back by `by`, leaving its lines and columns.
fn shifted(value: Value, by: u64) -> Value {
    match value {
        Value::Object(map) => {
            let is_span = map.len() == 6
                && ["start", "end", "line", "col", "end_line", "end_col"]
                    .iter()
                    .all(|k| map.contains_key(*k));
            Value::Object(
                map.into_iter()
                    .map(|(k, v)| {
                        let v = if is_span && (k == "start" || k == "end") {
                            Value::from(v.as_u64().unwrap() - by)
                        } else {
                            shifted(v, by)
                        };
                        (k, v)
                    })
                    .collect(),
            )
        }
        Value::Array(items) => Value::Array(items.into_iter().map(|v| shifted(v, by)).collect()),
        other => other,
    }
}

/// Every card of the first handler, nested ones included, in order.
fn all_cards(groups: &[EventCardGroup]) -> Vec<&ScriptCard> {
    fn walk<'a>(cards: &'a [ScriptCard], out: &mut Vec<&'a ScriptCard>) {
        for card in cards {
            out.push(card);
            if let ScriptCardKind::If {
                then_cards,
                else_cards,
                ..
            } = &card.kind
            {
                walk(then_cards, out);
                walk(else_cards, out);
            }
        }
    }
    let mut out = Vec::new();
    walk(&groups[0].cards, &mut out);
    out
}

/// The compiled artifact as JSON, without its hash, which covers the source's bytes.
fn artifact_without_hash(result: &CompileResult) -> (Value, u64) {
    let artifact = result.artifact.as_ref().expect("compiles");
    let mut value = serde_json::to_value(artifact).unwrap();
    value.as_object_mut().unwrap().remove("artifact_hash");
    (value, artifact.artifact_hash)
}

#[test]
fn a_leading_bom_compiles_as_the_script_without_it() {
    for plain in [
        GUIDE.to_owned(),
        GUIDE.replace('\n', "\r\n"),
        format!("# about the guide\n\n{GUIDE}"),
        format!("\n  \n{GUIDE}# done\n"),
        GUIDE.trim_end().to_owned(),
    ] {
        let own = compile(&plain);
        assert!(
            own.diagnostics.is_empty(),
            "{plain:?}: {:?}",
            own.diagnostics
        );
        let marked = compile(&format!("{BOM}{plain}"));
        assert!(
            marked.diagnostics.is_empty(),
            "{plain:?}: {:?}",
            marked.diagnostics
        );
        // The same tree, every span at the same line and column, its bytes after the mark.
        let ast = |r: &CompileResult| serde_json::to_value(r.ast.as_ref().unwrap()).unwrap();
        assert_eq!(shifted(ast(&marked), BOM_BYTES), ast(&own), "{plain:?}");
        // The same compiled behaviour. Its hash covers the file's bytes, as it does for a comment
        // or a line ending, so it differs with the mark.
        let ((with_mark, marked_hash), (without, own_hash)) =
            (artifact_without_hash(&marked), artifact_without_hash(&own));
        assert_eq!(shifted(with_mark, BOM_BYTES), without, "{plain:?}");
        assert_ne!(marked_hash, own_hash, "{plain:?}");
    }
    // The object starts at line 1, column 1, three bytes in.
    let object = compile(&format!("{BOM}{GUIDE}")).ast.unwrap().object.span;
    assert_eq!((object.line, object.col, object.start), (1, 1, 3));
}

/// A file holding only the mark, or the mark and comments, is reported as the same file without
/// it is: no object, at the same line and column, and nothing about the mark.
#[test]
fn a_bom_with_no_object_after_it_is_told_as_the_file_without_it() {
    for plain in ["", "# nothing\n", "# nothing", "\n\n"] {
        let own = compile(plain);
        let marked = compile(&format!("{BOM}{plain}"));
        let at = |r: &CompileResult| -> Vec<(String, u32, u32)> {
            diagnostics(r)
                .into_iter()
                .map(|(t, l, c, _)| (t, l, c))
                .collect()
        };
        assert_eq!(at(&marked), at(&own), "{plain:?}");
        assert_eq!(
            at(&own)[0].0,
            "Expected `object` declaration",
            "{plain:?}: as before"
        );
        assert_eq!(marked.diagnostics.len(), 1, "{plain:?}");
        assert!(marked.artifact.is_none() && marked.ast.is_none());
    }
}

/// A mark anywhere but the very start, or a second one, is refused as any unexpected character,
/// in the same words, at its own place.
#[test]
fn a_bom_anywhere_else_is_refused_as_before() {
    let title = "Unexpected character `\u{feff}`".to_owned();
    let body = GUIDE.replacen("  on", "  \u{feff}on", 1);
    for (source, expected) in [
        // A second mark: the first is not part of the script, so the second is at column 1.
        (format!("{BOM}{BOM}{GUIDE}"), vec![(title.clone(), 1, 1, 3)]),
        (
            format!("{BOM}{BOM}"),
            vec![
                (title.clone(), 1, 1, 3),
                ("Expected `object` declaration".to_owned(), 1, 2, 6),
            ],
        ),
        // Inside the object, with and without a mark at the start.
        (body.clone(), vec![(title.clone(), 4, 3, 46)]),
        (format!("{BOM}{body}"), vec![(title.clone(), 4, 3, 49)]),
        // At the start of a later line, and after the object, where the lexer's report is the
        // one report for the text there (item 168).
        (
            GUIDE.replacen('\n', "\n\u{feff}", 1),
            vec![(title.clone(), 2, 1, 13)],
        ),
        (format!("{GUIDE}{BOM}"), vec![(title.clone(), 13, 1, 232)]),
        (
            format!("{BOM}{GUIDE}{BOM}"),
            vec![(title.clone(), 13, 1, 235)],
        ),
        // After whitespace or a comment on the first line, it is not at the very start.
        (format!(" {BOM}{GUIDE}"), vec![(title.clone(), 1, 2, 1)]),
    ] {
        let result = compile(&source);
        assert_eq!(diagnostics(&result), expected, "{source:?}");
        assert_eq!(result.diagnostics[0].code, "PS0001");
        assert_eq!(
            result.diagnostics[0].message,
            "Patina Script did not expect `\u{feff}` here."
        );
        assert!(result.artifact.is_none(), "{source:?}");
    }
    let comment_then_mark = format!("# x\n{BOM}{GUIDE}");
    assert_eq!(
        diagnostics(&compile(&comment_then_mark)),
        [(title, 2, 1, 4)]
    );
}

/// An error in a script with the mark is reported once, where it is: at the line and column it
/// has without the mark, its bytes after the mark. Text after the object is refused as before.
#[test]
fn errors_in_a_bom_script_are_told_where_they_are() {
    let if_paren = GUIDE.replace("if not greeted", "if (");
    // A check error past parsing, with a quick fix, as well as syntax errors.
    let misspelt = GUIDE.replacen("to player\n      set", "to playr\n      set", 1);
    for plain in [
        misspelt.clone(),
        if_paren.clone(),
        format!("{GUIDE}XYZ (\n"),
        format!("{GUIDE}object Second\nend\n"),
        "object A on interact(player)\n  end\nend\n".to_owned(),
    ] {
        let own = compile(&plain);
        let marked = compile(&format!("{BOM}{plain}"));
        assert!(!own.diagnostics.is_empty(), "{plain:?}");
        let moved: Vec<_> = diagnostics(&own)
            .into_iter()
            .map(|(t, l, c, s)| (t, l, c, s + 3))
            .collect();
        assert_eq!(diagnostics(&marked), moved, "{plain:?}");
        let messages = |r: &CompileResult| -> Vec<String> {
            r.diagnostics.iter().map(|d| d.message.clone()).collect()
        };
        assert_eq!(messages(&marked), messages(&own), "{plain:?}");
        assert!(marked.artifact.is_none());
    }
    // The quick fix (Studio's Ctrl+.) edits the same place and keeps the mark.
    let marked = format!("{BOM}{misspelt}");
    let (own, with_mark) = (compile(&misspelt), compile(&marked));
    assert_eq!(own.diagnostics[0].code, "PS0102");
    let fixed = with_mark.diagnostics[0].apply_quick_fix(&marked).unwrap();
    assert_eq!(
        fixed,
        format!(
            "{BOM}{}",
            own.diagnostics[0].apply_quick_fix(&misspelt).unwrap()
        )
    );
    assert_eq!(compile(&fixed).diagnostics, []);
}

/// Studio's card edits cut the text at span offsets: on a file with the mark they edit the same
/// place and keep the mark.
#[test]
fn card_edits_on_a_bom_script_keep_the_mark_and_edit_the_same_place() {
    let marked = format!("{BOM}{GUIDE}");
    let cards = |source: &str| {
        let compiled = compile(source);
        assert!(
            compiled.diagnostics.is_empty(),
            "{:?}",
            compiled.diagnostics
        );
        build_cards_from_ast(&compiled.ast.unwrap(), source)
    };
    let (own, with_mark) = (cards(GUIDE), cards(&marked));
    assert_eq!(own.len(), with_mark.len());

    let appended = append_say_card_to_handler(&marked, with_mark[0].span, "Hello.");
    assert_eq!(
        appended,
        format!(
            "{BOM}{}",
            append_say_card_to_handler(GUIDE, own[0].span, "Hello.")
        )
    );
    assert_eq!(compile(&appended).diagnostics, []);
    // An empty handler takes its indent from the object's line: with the object indented on
    // line 1, the mark before it is not part of that indent.
    for plain in [
        "  object A\n      on interact(player)\n      end\nend\n",
        "\tobject A\n\t  on interact(player)\n\t  end\nend\n",
        "object A\n  on interact(player)\n  end\nend\n",
    ] {
        let marked = format!("{BOM}{plain}");
        let appended = append_say_card_to_handler(&marked, cards(&marked)[0].span, "Hi.");
        let own = append_say_card_to_handler(plain, cards(plain)[0].span, "Hi.");
        assert_ne!(own, plain, "{plain:?}: appended");
        assert_eq!(appended, format!("{BOM}{own}"), "{plain:?}");
    }

    let say = |groups: &[EventCardGroup]| {
        all_cards(groups)
            .into_iter()
            .find_map(|c| match &c.kind {
                ScriptCardKind::Say {
                    literal_span: Some(span),
                    ..
                } => Some(*span),
                _ => None,
            })
            .unwrap()
    };
    let span = say(&with_mark);
    assert_eq!(&marked[span.range()], "\"Welcome to the valley!\"");
    assert_eq!(
        apply_card_say_edit(&marked, span, "Hi!"),
        format!("{BOM}{}", apply_card_say_edit(GUIDE, say(&own), "Hi!"))
    );

    let toggle = |groups: &[EventCardGroup]| {
        all_cards(groups)
            .into_iter()
            .find_map(|c| match &c.kind {
                ScriptCardKind::SetState {
                    value_span,
                    bool_literal: Some(true),
                    ..
                } => Some(*value_span),
                _ => None,
            })
            .unwrap()
    };
    assert_eq!(
        apply_card_bool_toggle(&marked, toggle(&with_mark), false),
        format!(
            "{BOM}{}",
            apply_card_bool_toggle(GUIDE, toggle(&own), false)
        )
    );
}
