//! Hand-written `.pscript` lexer and recursive-descent parser with exact UTF-8 byte `Span`s
//! (`SCRIPTING_DESIGN.md` §Language v1).

use crate::ast::{
    BinOp, Expr, ExprKind, FieldDecl, HandlerDecl, MemberDecl, NamedArg, ObjectDecl, ProcDecl,
    ScriptFile, SignalDecl, Stmt, StmtKind, TypedParam, UnaryOp, VerbDecl,
};
use crate::types::{DiagnosticSeverity, ScriptDiagnostic, ScriptType, Span, to_offset};

#[derive(Debug, Clone, PartialEq, Eq)]
enum TokKind {
    Ident(String),
    Int(i64),
    Str(String),
    Newline,
    LParen,
    RParen,
    LAngle,
    RAngle,
    Colon,
    Comma,
    Dot,
    At,
    Assign,
    Arrow, // ->
    EqEq,
    BangEq,
    LtEq,
    GtEq,
    Plus,
    Minus,
    Star,
    Slash,
    Percent,
    Eof,
}

#[derive(Debug, Clone)]
struct Token {
    kind: TokKind,
    span: Span,
}

/// Largest `.pscript` source the parser accepts, in bytes. Spans are `u32` byte offsets, so a
/// source must fit them; this is far beyond any hand-written script. A policy limit.
pub const MAX_SOURCE_BYTES: u32 = 16 * 1024 * 1024;

/// The UTF-8 byte order mark some editors write at the start of a text file.
const BYTE_ORDER_MARK: char = '\u{feff}';

/// Parses `source` into a `ScriptFile` AST plus any syntax diagnostics (`PS0001`), at most
/// [`MAX_REPORTED_DIAGNOSTICS`](crate::types::MAX_REPORTED_DIAGNOSTICS) and a `PS0003` count of
/// the rest.
///
/// One byte order mark at the very start of `source`, as some editors save one, is not part of
/// the script: it is skipped as if absent. Spans stay byte offsets into `source` as given (so
/// they still index the text that holds the mark), and the mark takes no column, as an editor
/// that hides it shows the line. A mark anywhere else, or a second one, is refused as any
/// unexpected character is.
pub fn parse_pscript(source: &str) -> (Option<ScriptFile>, Vec<ScriptDiagnostic>) {
    if u32::try_from(source.len()).is_ok_and(|n| n > MAX_SOURCE_BYTES)
        || u32::try_from(source.len()).is_err()
    {
        let diag = ScriptDiagnostic {
            code: "PS0001".to_owned(),
            severity: DiagnosticSeverity::Error,
            title: "Script too large".to_owned(),
            message: format!(
                "This file is {} bytes; a script may be at most {MAX_SOURCE_BYTES}. Split it into \
                 several behaviors.",
                source.len()
            ),
            span: Span::default(),
            quick_fix: None,
        };
        return (None, vec![diag]);
    }
    let mut diags = Vec::new();
    let start = if source.starts_with(BYTE_ORDER_MARK) {
        BYTE_ORDER_MARK.len_utf8()
    } else {
        0
    };
    let tokens = lex(source, start, &mut diags);
    let mut parser = Parser {
        tokens,
        pos: 0,
        diags,
        depth: 0,
        too_deep: false,
    };
    let file = parser.parse_file();
    let mut diags = parser.diags;
    crate::types::cap_diagnostics(&mut diags, reported_limit(1));
    (file, diags)
}

/// [`MAX_REPORTED_DIAGNOSTICS`](crate::types::MAX_REPORTED_DIAGNOSTICS) for each of `files`
/// files, as an in-memory count.
pub(crate) fn reported_limit(files: usize) -> usize {
    usize::try_from(crate::types::MAX_REPORTED_DIAGNOSTICS)
        .unwrap_or(usize::MAX)
        .saturating_mul(files.max(1))
}

/// Locates a text or boolean token within its enclosing, possibly parenthesized expression.
pub(crate) fn literal_token_span(source: &str, expr: &Expr) -> Option<Span> {
    let span = expr.span;
    let expression = span.text(source)?;
    if !expression.starts_with('(') {
        return Some(span);
    }
    // Reuse the lexer so quoted parentheses, escape sequences and Unicode columns keep their
    // original meaning. The token starts on the group's first line (after its `(`); a text can
    // end on a later one, past a line break taken by a backslash, at that line's own column.
    let token = lex(expression, 0, &mut Vec::new())
        .into_iter()
        .find(|t| matches!(&t.kind, TokKind::Str(_) | TokKind::Ident(_)))?
        .span;
    let end_line = span.line + (token.end_line - 1);
    Some(Span {
        start: span.start + token.start,
        end: span.start + token.end,
        col: span.col + token.col - 1,
        end_col: if token.end_line == 1 {
            span.col + token.end_col - 1
        } else {
            token.end_col
        },
        end_line,
        ..span
    })
}

/// Lexes `source` from byte `start`: `0`, or past a leading byte order mark, which takes no
/// column (as a `\r` takes none).
fn lex(source: &str, start: usize, diags: &mut Vec<ScriptDiagnostic>) -> Vec<Token> {
    debug_assert!(start == 0 || source.get(..start) == Some("\u{feff}"));
    let mut out = Vec::new();
    let bytes = source.as_bytes();
    let len = bytes.len();
    let mut i = start;
    let mut line = 1u32;
    let mut col = 1u32;

    while i < len {
        let b = bytes[i];
        match b {
            b' ' | b'\t' | b'\r' => {
                i += 1;
                if b != b'\r' {
                    col += 1;
                }
            }
            b'\n' => {
                let sp = Span {
                    start: to_offset(i),
                    end: to_offset(i + 1),
                    line,
                    col,
                    end_line: line,
                    end_col: col + 1,
                };
                out.push(Token {
                    kind: TokKind::Newline,
                    span: sp,
                });
                i += 1;
                line += 1;
                col = 1;
            }
            b'#' => {
                // A comment runs to the line break, its columns counted as other text's are (one
                // per character, none for `\r`), so the line break after it, or the end of the
                // file inside it, is placed where it is: at the end of the line, as its bytes are.
                while i < len && bytes[i] != b'\n' {
                    let ch = source[i..].chars().next().unwrap_or('\0');
                    i += ch.len_utf8();
                    if ch != '\r' {
                        col += 1;
                    }
                }
            }
            b'"' => {
                let start = i;
                let s_line = line;
                let s_col = col;
                i += 1;
                col += 1;
                let mut val = String::new();
                let mut closed = false;
                while i < len {
                    let ch = source[i..].chars().next().unwrap_or('\0');
                    if ch == '"' {
                        i += 1;
                        col += 1;
                        closed = true;
                        break;
                    }
                    if ch == '\n' {
                        break;
                    }
                    if ch == '\\' {
                        i += 1;
                        col += 1;
                        if i < len {
                            let esc = source[i..].chars().next().unwrap_or('\0');
                            i += esc.len_utf8();
                            if esc == '\n' {
                                // A line break taken by a backslash (its meaning unchanged: the
                                // text goes on) is still a line break: what follows is on the
                                // next line, from its first column, as its bytes are.
                                line += 1;
                                col = 1;
                            } else {
                                col += 1;
                            }
                            match esc {
                                '"' => val.push('"'),
                                '\\' => val.push('\\'),
                                '/' => val.push('/'),
                                'n' => val.push('\n'),
                                'r' => val.push('\r'),
                                't' => val.push('\t'),
                                other => val.push(other),
                            }
                        }
                    } else {
                        val.push(ch);
                        i += ch.len_utf8();
                        col += 1;
                    }
                }
                let sp = Span {
                    start: to_offset(start),
                    end: to_offset(i),
                    line: s_line,
                    col: s_col,
                    end_line: line,
                    end_col: col,
                };
                if !closed {
                    diags.push(ScriptDiagnostic {
                        code: "PS0001".to_owned(),
                        severity: DiagnosticSeverity::Error,
                        title: UNTERMINATED_STRING.to_owned(),
                        message: "Add a closing `\"` at the end of this text.".to_owned(),
                        span: sp,
                        quick_fix: None,
                    });
                }
                out.push(Token {
                    kind: TokKind::Str(val),
                    span: sp,
                });
            }
            b'0'..=b'9' => {
                let start = i;
                let s_col = col;
                while i < len && bytes[i].is_ascii_digit() {
                    i += 1;
                    col += 1;
                }
                let sp = Span {
                    start: to_offset(start),
                    end: to_offset(i),
                    line,
                    col: s_col,
                    end_line: line,
                    end_col: col,
                };
                match source[start..i].parse::<i64>() {
                    Ok(n) => out.push(Token {
                        kind: TokKind::Int(n),
                        span: sp,
                    }),
                    Err(_) => {
                        diags.push(ScriptDiagnostic {
                            code: "PS0001".to_owned(),
                            severity: DiagnosticSeverity::Error,
                            title: "Integer literal out of 64-bit range".to_owned(),
                            message: format!(
                                "`{}` does not fit in a signed 64-bit `Int`.",
                                &source[start..i]
                            ),
                            span: sp,
                            quick_fix: None,
                        });
                        out.push(Token {
                            kind: TokKind::Int(0),
                            span: sp,
                        });
                    }
                }
            }
            b'a'..=b'z' | b'A'..=b'Z' | b'_' => {
                let start = i;
                let s_col = col;
                while i < len && (bytes[i].is_ascii_alphanumeric() || bytes[i] == b'_') {
                    i += 1;
                    col += 1;
                }
                let sp = Span {
                    start: to_offset(start),
                    end: to_offset(i),
                    line,
                    col: s_col,
                    end_line: line,
                    end_col: col,
                };
                out.push(Token {
                    kind: TokKind::Ident(source[start..i].to_owned()),
                    span: sp,
                });
            }
            _ => {
                let start = i;
                let s_col = col;
                let next = bytes.get(i + 1).copied();
                let (kind, adv) = match (b, next) {
                    (b'-', Some(b'>')) => (Some(TokKind::Arrow), 2),
                    (b'=', Some(b'=')) => (Some(TokKind::EqEq), 2),
                    (b'!', Some(b'=')) => (Some(TokKind::BangEq), 2),
                    (b'<', Some(b'=')) => (Some(TokKind::LtEq), 2),
                    (b'>', Some(b'=')) => (Some(TokKind::GtEq), 2),
                    (b'(', _) => (Some(TokKind::LParen), 1),
                    (b')', _) => (Some(TokKind::RParen), 1),
                    (b'<', _) => (Some(TokKind::LAngle), 1),
                    (b'>', _) => (Some(TokKind::RAngle), 1),
                    (b':', _) => (Some(TokKind::Colon), 1),
                    (b',', _) => (Some(TokKind::Comma), 1),
                    (b'.', _) => (Some(TokKind::Dot), 1),
                    (b'@', _) => (Some(TokKind::At), 1),
                    (b'=', _) => (Some(TokKind::Assign), 1),
                    (b'+', _) => (Some(TokKind::Plus), 1),
                    (b'-', _) => (Some(TokKind::Minus), 1),
                    (b'*', _) => (Some(TokKind::Star), 1),
                    (b'/', _) => (Some(TokKind::Slash), 1),
                    (b'%', _) => (Some(TokKind::Percent), 1),
                    _ => (None, 1),
                };
                if let Some(k) = kind {
                    i += adv;
                    col += adv as u32;
                    out.push(Token {
                        kind: k,
                        span: Span {
                            start: to_offset(start),
                            end: to_offset(i),
                            line,
                            col: s_col,
                            end_line: line,
                            end_col: col,
                        },
                    });
                } else {
                    let ch = source[i..].chars().next().unwrap_or('?');
                    i += ch.len_utf8();
                    col += 1;
                    diags.push(ScriptDiagnostic {
                        code: "PS0001".to_owned(),
                        severity: DiagnosticSeverity::Error,
                        title: format!("Unexpected character `{ch}`"),
                        message: format!("Patina Script did not expect `{ch}` here."),
                        span: Span {
                            start: to_offset(start),
                            end: to_offset(i),
                            line,
                            col: s_col,
                            end_line: line,
                            end_col: col,
                        },
                        quick_fix: None,
                    });
                }
            }
        }
    }

    out.push(Token {
        kind: TokKind::Eof,
        span: Span {
            start: to_offset(len),
            end: to_offset(len),
            line,
            col,
            end_line: line,
            end_col: col,
        },
    });
    out
}

/// Deepest a script may nest blocks, parentheses, operator chains and `not`/`-` together.
/// Parsing, checking, running and dropping a script all recurse once per level, so the cap
/// keeps a hostile or generated file from overflowing the stack (1 MiB on the web) in Studio,
/// export or a game. A policy limit: raise it by decision, not to make a file fit.
pub const MAX_NESTING_DEPTH: u32 = 128;

/// The lexer's one error on a string token, at the token's span.
const UNTERMINATED_STRING: &str = "Unterminated string literal";

/// Told where an annotation's member was expected and the object's `end` or the file's end came.
const DANGLING_ANNOTATION: &str = "Expected declaration after annotation";

struct Parser {
    tokens: Vec<Token>,
    pos: usize,
    diags: Vec<ScriptDiagnostic>,
    /// Nesting levels open at the current token; see [`MAX_NESTING_DEPTH`].
    depth: u32,
    /// Set once the cap is hit; parsing stops there.
    too_deep: bool,
}

impl Parser {
    /// Open one nesting level, or report the file as too deeply nested and stop parsing.
    fn enter(&mut self) -> Option<()> {
        if self.too_deep {
            return None;
        }
        if self.depth >= MAX_NESTING_DEPTH {
            let span = self.peek().span;
            self.error(
                span,
                "Script nested too deeply",
                format!(
                    "Blocks, parentheses, operator chains and `not`/`-` nest at most \
                     {MAX_NESTING_DEPTH} levels here. Split this into procs or local variables."
                ),
            );
            // Stop: nothing after this point is parsed, and it raises no further errors.
            self.too_deep = true;
            self.pos = self.tokens.len().saturating_sub(1);
            return None;
        }
        self.depth += 1;
        Some(())
    }

    /// Run `f` and close every level it opened, however it returns.
    fn nested<T>(&mut self, f: impl FnOnce(&mut Self) -> T) -> T {
        let base = self.depth;
        let out = f(self);
        self.depth = base;
        out
    }

    fn peek(&self) -> &Token {
        &self.tokens[self.pos.min(self.tokens.len() - 1)]
    }

    fn bump(&mut self) -> Token {
        let t = self.peek().clone();
        if self.pos + 1 < self.tokens.len() {
            self.pos += 1;
        }
        t
    }

    fn is_kw(&self, kw: &str) -> bool {
        matches!(&self.peek().kind, TokKind::Ident(s) if s == kw)
    }

    fn eat_kw(&mut self, kw: &str) -> Option<Span> {
        if self.is_kw(kw) {
            Some(self.bump().span)
        } else {
            None
        }
    }

    fn skip_newlines(&mut self) {
        while matches!(self.peek().kind, TokKind::Newline) {
            self.bump();
        }
    }

    fn expect_line_end(&mut self) {
        if matches!(self.peek().kind, TokKind::Newline | TokKind::Eof) {
            self.skip_newlines();
        } else {
            let sp = self.peek().span;
            self.error(
                sp,
                "Expected end of line",
                "Start the next statement on a new line.",
            );
            while !matches!(self.peek().kind, TokKind::Newline | TokKind::Eof) {
                self.bump();
            }
            self.skip_newlines();
        }
    }

    fn error(&mut self, span: Span, title: impl Into<String>, message: impl Into<String>) {
        if self.too_deep {
            return;
        }
        self.diags.push(ScriptDiagnostic {
            code: "PS0001".to_owned(),
            severity: DiagnosticSeverity::Error,
            title: title.into(),
            message: message.into(),
            span,
            quick_fix: None,
        });
    }

    fn expect_ident(&mut self, what: &str) -> Option<(String, Span)> {
        match &self.peek().kind {
            TokKind::Ident(_) => {
                let tok = self.bump();
                if let TokKind::Ident(s) = tok.kind {
                    Some((s, tok.span))
                } else {
                    None
                }
            }
            _ => {
                let sp = self.peek().span;
                self.error(
                    sp,
                    format!("Expected {what}"),
                    format!("Provide a valid {what} identifier here."),
                );
                None
            }
        }
    }

    fn parse_qualified_name(&mut self, what: &str) -> Option<(String, Span)> {
        let (mut name, mut span) = self.expect_ident(what)?;
        while matches!(self.peek().kind, TokKind::Dot) {
            self.bump();
            let (seg, seg_sp) = self.expect_ident("identifier after `.`")?;
            name.push('.');
            name.push_str(&seg);
            span = span.cover(seg_sp);
        }
        Some((name, span))
    }

    fn parse_file(&mut self) -> Option<ScriptFile> {
        self.skip_newlines();

        let module_name = if self.eat_kw("module").is_some() {
            let q = self.parse_qualified_name("module name")?;
            self.expect_line_end();
            Some(q)
        } else {
            None
        };

        let mut imports = Vec::new();
        while self.eat_kw("import").is_some() {
            if let Some(imp) = self.parse_qualified_name("import path") {
                imports.push(imp);
            }
            self.expect_line_end();
        }

        let Some(obj_start) = self.eat_kw("object") else {
            let sp = self.peek().span;
            self.error(
                sp,
                "Expected `object` declaration",
                "Every `.pscript` file begins with `object Name ... end`.",
            );
            return None;
        };

        let (obj_name, name_span) = self.expect_ident("object name")?;
        let extends = if self.eat_kw("extends").is_some() {
            Some(self.parse_qualified_name("parent object type")?)
        } else {
            None
        };
        // Diagnostics before the body, the lexer's for the whole file; the header line's end
        // counts as the body's, as an error there skips what follows on its line.
        let before_body = self.diags.len();
        self.expect_line_end();

        let mut members = Vec::new();
        while !self.is_kw("end") && !matches!(self.peek().kind, TokKind::Eof) {
            if let Some(m) = self.parse_member() {
                members.push(m);
            } else if self.is_kw("end")
                && self
                    .diags
                    .last()
                    .is_some_and(|d| d.title == DANGLING_ANNOTATION && d.span == self.peek().span)
            {
                // An annotation with no member after it, told at the `end` below it: that `end`
                // is left to close the object, which is not unclosed.
            } else {
                // Recover to next line so remaining handlers/declarations still parse cleanly!
                while !matches!(self.peek().kind, TokKind::Newline | TokKind::Eof) {
                    self.bump();
                }
                self.skip_newlines();
            }
        }

        let end_sp = if let Some(sp) = self.eat_kw("end") {
            sp
        } else {
            let sp = self.peek().span;
            self.error(
                sp,
                format!("Unclosed `object {obj_name}`"),
                "Add `end` at the bottom of the object definition.",
            );
            sp
        };
        self.skip_newlines();
        // A file holds one object: only comments and blank lines (which the lexer drops) may
        // follow its `end`. Anything else would be ignored without a word. Not told where the
        // body did not parse, as its `end` may then be a member's, nor where the lexer already
        // reported the text (an unterminated text, a stray character).
        let sp = self.peek().span;
        let body_parsed = self.diags.len() == before_body;
        let lexed = self.diags[..before_body]
            .iter()
            .any(|d| (end_sp.end..=sp.start).contains(&d.span.start));
        if !matches!(self.peek().kind, TokKind::Eof) && body_parsed && !lexed {
            self.error(
                sp,
                format!("Unexpected text after `object {obj_name}`"),
                format!(
                    "A `.pscript` file holds one `object Name ... end`, and this one ends at the \
                     `end` on line {}. Remove this text, or an extra `end` above it.",
                    end_sp.line
                ),
            );
        }

        Some(ScriptFile {
            module_name,
            imports,
            object: ObjectDecl {
                name: obj_name,
                name_span,
                extends,
                members,
                span: obj_start.cover(end_sp),
            },
        })
    }

    /// Reads an annotation, if one is written: its stable ID, if it has one. `Err` where its name
    /// is missing (a bare `@`), told as that alone: the annotation's line is then left to the
    /// object's recovery, with no member expected after it.
    fn parse_optional_id_annotation(&mut self) -> Result<Option<String>, ()> {
        if !matches!(self.peek().kind, TokKind::At) {
            return Ok(None);
        }
        self.bump();
        let Some((attr, sp)) = self.expect_ident("annotation name") else {
            return Err(());
        };
        if attr != "id" {
            self.error(
                sp,
                "Unknown annotation",
                "Only `@id(\"stable_id\")` is supported in v1.",
            );
        }
        let opened = matches!(self.peek().kind, TokKind::LParen);
        if opened {
            self.bump();
        } else if matches!(self.peek().kind, TokKind::Str(_)) {
            // Its string was written, its `(` not: told where the `(` was expected, as a
            // parameter list's is, and read on as if it were there. (A missing string is told on
            // its own, as before; with no `(`, no `)` is expected either.)
            let sp = self.peek().span;
            self.error(sp, "Expected `(`", "Open annotation with `(`.");
        }
        let stable = match &self.peek().kind {
            TokKind::Str(_) => {
                let tok = self.bump();
                // An `@id` names a member's stable ID, its old name (a name is never empty): an
                // empty one, written `""`, is told at its bytes and read on. A string the lexer
                // told unterminated, such as `"` or `"\` at the file's end, is told only as that,
                // as before.
                if attr == "id"
                    && matches!(&tok.kind, TokKind::Str(s) if s.is_empty())
                    && !self
                        .diags
                        .iter()
                        .any(|d| d.span == tok.span && d.title == UNTERMINATED_STRING)
                {
                    self.error(
                        tok.span,
                        "Empty string in `@id(...)`",
                        "Write `@id(\"old_field_name\")`.",
                    );
                }
                if let TokKind::Str(s) = tok.kind {
                    Some(s)
                } else {
                    None
                }
            }
            _ => {
                let s = self.peek().span;
                self.error(
                    s,
                    "Expected string in `@id(...)`",
                    "Write `@id(\"old_field_name\")`.",
                );
                None
            }
        };
        if matches!(self.peek().kind, TokKind::RParen) {
            self.bump();
        } else if opened && stable.is_some() {
            // Its `(` and string were written, its `)` not: told where the `)` was expected, as an
            // argument list's is. (A missing string is told on its own, as before.)
            let sp = self.peek().span;
            self.error(sp, "Expected `)`", "Close annotation with `)`.");
        }
        self.expect_line_end();
        Ok(stable)
    }

    fn parse_member(&mut self) -> Option<MemberDecl> {
        self.skip_newlines();
        let annotated = matches!(self.peek().kind, TokKind::At);
        // An annotation with no name is told once, as that; no member is read on its line.
        let stable_id_attr = self.parse_optional_id_annotation().ok()?;
        let start_sp = self.peek().span;
        let is_override = self.eat_kw("override").is_some();

        if self.eat_kw("state").is_some() {
            let (name, name_span) = self.expect_ident("state field name")?;
            self.expect_colon()?;
            let ty = self.parse_type()?;
            self.expect_assign()?;
            let default_expr = self.parse_expr()?;
            let span = start_sp.cover(default_expr.span);
            self.expect_line_end();
            Some(MemberDecl::State(FieldDecl {
                stable_id_attr,
                is_override,
                name,
                name_span,
                ty,
                default_expr,
                span,
            }))
        } else if self.eat_kw("param").is_some() {
            let (name, name_span) = self.expect_ident("parameter name")?;
            self.expect_colon()?;
            let ty = self.parse_type()?;
            self.expect_assign()?;
            let default_expr = self.parse_expr()?;
            let span = start_sp.cover(default_expr.span);
            self.expect_line_end();
            Some(MemberDecl::Param(FieldDecl {
                stable_id_attr,
                is_override,
                name,
                name_span,
                ty,
                default_expr,
                span,
            }))
        } else if self.eat_kw("signal").is_some() {
            let (name, name_span) = self.expect_ident("signal name")?;
            let params = self.parse_typed_params()?;
            let end_sp = self.tokens[self.pos.saturating_sub(1)].span;
            self.expect_line_end();
            Some(MemberDecl::Signal(SignalDecl {
                stable_id_attr,
                name,
                name_span,
                params,
                span: start_sp.cover(end_sp),
            }))
        } else if self.eat_kw("on").is_some() {
            let (trigger, trigger_span) = self.parse_qualified_name("trigger name")?;
            let (params, param_types) = self.parse_untyped_names()?;
            self.expect_line_end();
            let body = self.parse_block_until(&["end"]);
            let end_sp = self.eat_kw("end").unwrap_or(trigger_span);
            self.expect_line_end();
            Some(MemberDecl::Handler(HandlerDecl {
                stable_id_attr,
                trigger,
                trigger_span,
                params,
                param_types,
                body,
                span: start_sp.cover(end_sp),
            }))
        } else if self.eat_kw("proc").is_some() {
            let (name, name_span) = self.expect_ident("procedure name")?;
            let params = self.parse_typed_params()?;
            let return_type = if matches!(self.peek().kind, TokKind::Arrow) {
                self.bump();
                Some(self.parse_type()?)
            } else {
                None
            };
            self.expect_line_end();
            let body = self.parse_block_until(&["end"]);
            let end_sp = self.eat_kw("end").unwrap_or(name_span);
            self.expect_line_end();
            Some(MemberDecl::Proc(ProcDecl {
                is_override,
                name,
                name_span,
                params,
                return_type,
                body,
                span: start_sp.cover(end_sp),
            }))
        } else if self.eat_kw("verb").is_some() {
            let (name, name_span) = self.expect_ident("verb name")?;
            let params = self.parse_typed_params()?;
            if self.eat_kw("label").is_none() {
                let s = self.peek().span;
                self.error(
                    s,
                    "Expected `label` on verb",
                    "Write `verb talk(player: Entity) label \"Talk\"`.",
                );
            }
            let label = match &self.peek().kind {
                TokKind::Str(_) => {
                    if let TokKind::Str(s) = self.bump().kind {
                        s
                    } else {
                        name.clone()
                    }
                }
                _ => name.clone(),
            };
            self.expect_line_end();
            if self.eat_kw("require").is_none() {
                let s = self.peek().span;
                self.error(
                    s,
                    "Expected `require` predicate in verb",
                    "Every verb begins with `require <condition>` to validate authority.",
                );
            }
            let require_expr = self.parse_expr()?;
            self.expect_line_end();
            let body = self.parse_block_until(&["end"]);
            let end_sp = self.eat_kw("end").unwrap_or(name_span);
            self.expect_line_end();
            Some(MemberDecl::Verb(VerbDecl {
                is_override,
                name,
                name_span,
                params,
                label,
                require_expr,
                body,
                span: start_sp.cover(end_sp),
            }))
        } else if annotated
            && !is_override
            && (self.is_kw("end") || matches!(self.peek().kind, TokKind::Eof))
        {
            // An annotation is written on the line above its member: here the object's `end`, or
            // the file's end, came instead. Told there, once; the `end` is not taken.
            let sp = self.peek().span;
            self.error(
                sp,
                DANGLING_ANNOTATION,
                "Write the declaration this annotation is for on the line below it, or remove \
                 the annotation.",
            );
            None
        } else {
            let sp = self.peek().span;
            self.error(
                sp,
                "Unexpected declaration inside `object`",
                "Expected `state`, `param`, `signal`, `on`, `proc`, `verb`, or `end`.",
            );
            None
        }
    }

    fn expect_colon(&mut self) -> Option<()> {
        if matches!(self.peek().kind, TokKind::Colon) {
            self.bump();
            Some(())
        } else {
            let sp = self.peek().span;
            self.error(sp, "Expected `:`", "Add `:` before the type name.");
            None
        }
    }

    fn expect_assign(&mut self) -> Option<()> {
        if matches!(self.peek().kind, TokKind::Assign) {
            self.bump();
            Some(())
        } else {
            let sp = self.peek().span;
            self.error(sp, "Expected `=`", "Add `= <value>` here.");
            None
        }
    }

    /// Where an asset type's `>` is expected and the lexer read it with an `=` as one `>=`
    /// (`Asset<Key>= …`, or `Asset<Key >= …`), reads that `>` apart, as if written with a space
    /// after it: the run of `=` written against it is paired again from its first `=`, as the
    /// lexer pairs them (`>=` is `>` `=`, `>==` is `>` `==`, `>===` is `>` `==` `=`). A `>=`
    /// anywhere else (a comparison) is left as it is.
    ///
    /// The tokens are rewritten in place: their number grows by at most one, which takes the slot
    /// of the token just read (the `<` or the kind), so no tokens are shifted and many glued
    /// types parse in time linear in the file.
    fn split_closing_angle(&mut self) {
        let Some(gt) = self.tokens.get(self.pos) else {
            return;
        };
        if !matches!(gt.kind, TokKind::GtEq) {
            return;
        }
        let sp = gt.span;
        // The `=` bytes written on from the `>=`'s, each one column on the `>`'s line, and the
        // last token they were lexed into.
        let mut equals: u32 = 1;
        let mut last = self.pos;
        while let Some(next) = self.tokens.get(last + 1) {
            let width = match next.kind {
                TokKind::Assign => 1,
                TokKind::EqEq => 2,
                _ => break,
            };
            if next.span.start != self.tokens[last].span.end {
                break;
            }
            equals += width;
            last += 1;
        }
        let byte = |at: u32, width: u32, kind: TokKind| Token {
            kind,
            span: Span {
                start: sp.start + at,
                end: sp.start + at + width,
                line: sp.line,
                col: sp.col + at,
                end_line: sp.line,
                end_col: sp.col + at + width,
            },
        };
        let mut read = vec![byte(0, 1, TokKind::RAngle)];
        let mut at = 1;
        while at <= equals {
            if equals - at >= 1 {
                read.push(byte(at, 2, TokKind::EqEq));
                at += 2;
            } else {
                read.push(byte(at, 1, TokKind::Assign));
                at += 1;
            }
        }
        let lexed = last - self.pos + 1;
        // One more token than were lexed: it takes the slot before, already read. (There is
        // always one, the `<`; were there none, the `>=` would be left as it was told.)
        let first = if read.len() > lexed {
            let Some(before) = self.pos.checked_sub(1) else {
                return;
            };
            before
        } else {
            self.pos
        };
        self.pos = first;
        for (offset, token) in read.into_iter().enumerate() {
            self.tokens[first + offset] = token;
        }
    }

    fn parse_type(&mut self) -> Option<ScriptType> {
        let (tname, sp) = self.expect_ident("type name")?;
        match tname.as_str() {
            "Bool" => Some(ScriptType::Bool),
            "Int" => Some(ScriptType::Int),
            "Text" => Some(ScriptType::Text),
            "Entity" => Some(ScriptType::Entity),
            "Tile" => Some(ScriptType::Tile),
            "Asset" => {
                if matches!(self.peek().kind, TokKind::LAngle) {
                    self.bump();
                    self.split_closing_angle();
                    let (kind, _) = self.expect_ident("asset kind inside `Asset<...>`")?;
                    self.split_closing_angle();
                    if matches!(self.peek().kind, TokKind::RAngle) {
                        self.bump();
                    } else {
                        // Its kind was written, its `>` not: told where the `>` was expected, as a
                        // list's `)` is, and read on. (A missing kind is told on its own, as before.)
                        let sp = self.peek().span;
                        self.error(sp, "Expected `>`", "Close asset type with `>`.");
                    }
                    Some(ScriptType::Asset(kind))
                } else {
                    Some(ScriptType::Asset("Any".to_owned()))
                }
            }
            other => {
                self.error(
                    sp,
                    format!("Unknown type `{other}`"),
                    "Supported types are `Bool`, `Int`, `Text`, `Entity`, `Tile`, and `Asset<Kind>`.",
                );
                None
            }
        }
    }

    /// A lone `=` after a parameter type is already an error here. Leave the
    /// delimiter for the list so the caller won't report the same `=` at line end.
    fn recover_stray_parameter_equals(&mut self) {
        if matches!(self.peek().kind, TokKind::Assign)
            && matches!(
                self.tokens.get(self.pos + 1).map(|t| &t.kind),
                Some(TokKind::Comma | TokKind::RParen)
            )
        {
            let sp = self.bump().span;
            self.error(sp, "Expected `)`", "Close parameter list with `)`.");
        }
    }

    fn parse_typed_params(&mut self) -> Option<Vec<TypedParam>> {
        if !matches!(self.peek().kind, TokKind::LParen) {
            let sp = self.peek().span;
            self.error(sp, "Expected `(`", "Open parameter list with `(`.");
            return None;
        }
        self.bump();
        let mut out = Vec::new();
        while !matches!(
            self.peek().kind,
            TokKind::RParen | TokKind::Eof | TokKind::Newline
        ) {
            let (name, name_span) = self.expect_ident("parameter name")?;
            self.expect_colon()?;
            let ty = self.parse_type()?;
            out.push(TypedParam {
                name,
                name_span,
                ty,
            });
            self.recover_stray_parameter_equals();
            if matches!(self.peek().kind, TokKind::Comma) {
                self.bump();
            } else {
                break;
            }
        }
        if matches!(self.peek().kind, TokKind::RParen) {
            self.bump();
        } else {
            let sp = self.peek().span;
            self.error(sp, "Expected `)`", "Close parameter list with `)`.");
        }
        Some(out)
    }

    #[allow(
        clippy::type_complexity,
        reason = "names and their optional written types, as HandlerDecl stores them"
    )]
    fn parse_untyped_names(
        &mut self,
    ) -> Option<(Vec<(String, Span)>, Vec<Option<(ScriptType, Span)>>)> {
        if !matches!(self.peek().kind, TokKind::LParen) {
            let sp = self.peek().span;
            self.error(sp, "Expected `(`", "Write `on interact(player)`.");
            return None;
        }
        self.bump();
        let mut out = Vec::new();
        let mut types = Vec::new();
        while !matches!(
            self.peek().kind,
            TokKind::RParen | TokKind::Eof | TokKind::Newline
        ) {
            let item = self.expect_ident("event parameter")?;
            if matches!(self.peek().kind, TokKind::Colon) {
                self.bump();
                let first = self.peek().span;
                let ty = self.parse_type()?;
                let last = self
                    .tokens
                    .get(self.pos.saturating_sub(1))
                    .map_or(first, |t| t.span);
                types.push(Some((ty, first.cover(last))));
                self.recover_stray_parameter_equals();
            } else {
                types.push(None);
            }
            out.push(item);
            if matches!(self.peek().kind, TokKind::Comma) {
                self.bump();
            } else {
                break;
            }
        }
        if matches!(self.peek().kind, TokKind::RParen) {
            self.bump();
        } else {
            let sp = self.peek().span;
            self.error(sp, "Expected `)`", "Close parameter list with `)`.");
        }
        Some((out, types))
    }

    fn parse_block_until(&mut self, terminators: &[&str]) -> Vec<Stmt> {
        self.nested(|s| {
            if s.enter().is_none() {
                return Vec::new();
            }
            s.parse_block_until_inner(terminators)
        })
    }

    fn parse_block_until_inner(&mut self, terminators: &[&str]) -> Vec<Stmt> {
        let mut stmts = Vec::new();
        self.skip_newlines();
        while !matches!(self.peek().kind, TokKind::Eof) {
            if terminators.iter().any(|kw| self.is_kw(kw)) {
                break;
            }
            if let Some(st) = self.parse_stmt() {
                stmts.push(st);
            } else {
                while !matches!(self.peek().kind, TokKind::Newline | TokKind::Eof) {
                    self.bump();
                }
                self.skip_newlines();
            }
        }
        stmts
    }

    fn parse_stmt(&mut self) -> Option<Stmt> {
        let start_sp = self.peek().span;

        if self.eat_kw("let").is_some() {
            let (name, name_span) = self.expect_ident("local variable name")?;
            self.expect_assign()?;
            let value = self.parse_expr()?;
            let span = start_sp.cover(value.span);
            self.expect_line_end();
            Some(Stmt {
                kind: StmtKind::Let {
                    name,
                    name_span,
                    value,
                },
                span,
            })
        } else if self.eat_kw("set").is_some() {
            let (name, name_span) = self.expect_ident("state variable name")?;
            self.expect_assign()?;
            let value = self.parse_expr()?;
            let span = start_sp.cover(value.span);
            self.expect_line_end();
            Some(Stmt {
                kind: StmtKind::Set {
                    name,
                    name_span,
                    value,
                },
                span,
            })
        } else if self.eat_kw("say").is_some() {
            let text = self.parse_expr()?;
            if self.eat_kw("to").is_none() {
                let sp = self.peek().span;
                self.error(
                    sp,
                    "Expected `to` in `say` statement",
                    "Write `say \"Hello!\" to player`.",
                );
                return None;
            }
            let recipient = self.parse_expr()?;
            let span = start_sp.cover(recipient.span);
            self.expect_line_end();
            Some(Stmt {
                kind: StmtKind::Say { text, recipient },
                span,
            })
        } else if self.eat_kw("do").is_some() {
            let (target, target_span) = self.parse_qualified_name("action name")?;
            let (args, close_sp) = self.parse_named_args()?;
            self.expect_line_end();
            Some(Stmt {
                kind: StmtKind::Do {
                    target,
                    target_span,
                    args,
                },
                span: start_sp.cover(close_sp),
            })
        } else if self.eat_kw("call").is_some() {
            let (target, target_span) = self.parse_qualified_name("procedure name")?;
            let (args, close_sp) = self.parse_named_args()?;
            self.expect_line_end();
            Some(Stmt {
                kind: StmtKind::Call {
                    target,
                    target_span,
                    args,
                },
                span: start_sp.cover(close_sp),
            })
        } else if self.eat_kw("return").is_some() {
            if matches!(self.peek().kind, TokKind::Newline | TokKind::Eof) {
                self.expect_line_end();
                Some(Stmt {
                    kind: StmtKind::Return { value: None },
                    span: start_sp,
                })
            } else {
                let v = self.parse_expr()?;
                let sp = start_sp.cover(v.span);
                self.expect_line_end();
                Some(Stmt {
                    kind: StmtKind::Return { value: Some(v) },
                    span: sp,
                })
            }
        } else if self.eat_kw("after").is_some() {
            let delay = self.parse_expr()?;
            if self.eat_kw("ticks").is_none() {
                let sp = self.peek().span;
                self.error(
                    sp,
                    "Expected `ticks`",
                    "Write `after 30 ticks emit signal_name()`.",
                );
            }
            if self.eat_kw("emit").is_none() {
                let sp = self.peek().span;
                self.error(
                    sp,
                    "Expected `emit`",
                    "Write `after 30 ticks emit signal_name()`.",
                );
            }
            let (trigger, trigger_span) = self.parse_qualified_name("signal or trigger")?;
            let (args, close_sp) = self.parse_named_args()?;
            self.expect_line_end();
            Some(Stmt {
                kind: StmtKind::AfterTicksEmit {
                    delay,
                    trigger,
                    trigger_span,
                    args,
                },
                span: start_sp.cover(close_sp),
            })
        } else if self.eat_kw("repeat").is_some() {
            let count = self.parse_expr()?;
            self.expect_line_end();
            let body = self.parse_block_until(&["end"]);
            let end_sp = self.eat_kw("end").unwrap_or(count.span);
            self.expect_line_end();
            Some(Stmt {
                kind: StmtKind::Repeat { count, body },
                span: start_sp.cover(end_sp),
            })
        } else if self.eat_kw("if").is_some() {
            let cond = self.parse_expr()?;
            self.expect_line_end();
            let then_branch = self.parse_block_until(&["else", "end"]);
            let else_branch = if self.eat_kw("else").is_some() {
                self.expect_line_end();
                self.parse_block_until(&["end"])
            } else {
                Vec::new()
            };
            let end_sp = self.eat_kw("end").unwrap_or(cond.span);
            self.expect_line_end();
            Some(Stmt {
                kind: StmtKind::If {
                    cond,
                    then_branch,
                    else_branch,
                },
                span: start_sp.cover(end_sp),
            })
        } else {
            let sp = self.peek().span;
            self.error(
                sp,
                "Unexpected statement",
                "Expected `say`, `if`, `set`, `let`, `do`, `call`, `after`, `repeat`, or `return`.",
            );
            None
        }
    }

    fn parse_named_args(&mut self) -> Option<(Vec<NamedArg>, Span)> {
        if !matches!(self.peek().kind, TokKind::LParen) {
            let sp = self.peek().span;
            self.error(
                sp,
                "Expected `(`",
                "Call arguments must use `(name: value)`.",
            );
            return None;
        }
        self.bump();
        let mut args = Vec::new();
        while !matches!(
            self.peek().kind,
            TokKind::RParen | TokKind::Eof | TokKind::Newline
        ) {
            let (name, name_span) = self.expect_ident("argument name")?;
            self.expect_colon()?;
            let value = self.parse_expr()?;
            args.push(NamedArg {
                name,
                name_span,
                value,
            });
            if matches!(self.peek().kind, TokKind::Comma) {
                self.bump();
            } else {
                break;
            }
        }
        let close_sp = if matches!(self.peek().kind, TokKind::RParen) {
            self.bump().span
        } else {
            let sp = self.peek().span;
            self.error(sp, "Expected `)`", "Close argument list with `)`.");
            sp
        };
        Some((args, close_sp))
    }

    // Precedence: or < and < ==/!= < </<=/ >/>= < +/- < *///% < unary not/- < primary
    fn parse_expr(&mut self) -> Option<Expr> {
        self.nested(|s| {
            s.enter()?;
            s.parse_or()
        })
    }

    fn parse_or(&mut self) -> Option<Expr> {
        self.nested(|s| s.parse_or_inner())
    }

    fn parse_or_inner(&mut self) -> Option<Expr> {
        let mut lhs = self.parse_and()?;
        while self.eat_kw("or").is_some() {
            self.enter()?;
            let rhs = self.parse_and()?;
            let sp = lhs.span.cover(rhs.span);
            lhs = Expr {
                kind: ExprKind::Binary {
                    op: BinOp::Or,
                    lhs: Box::new(lhs),
                    rhs: Box::new(rhs),
                },
                span: sp,
            };
        }
        Some(lhs)
    }

    fn parse_and(&mut self) -> Option<Expr> {
        self.nested(|s| s.parse_and_inner())
    }

    fn parse_and_inner(&mut self) -> Option<Expr> {
        let mut lhs = self.parse_equality()?;
        while self.eat_kw("and").is_some() {
            self.enter()?;
            let rhs = self.parse_equality()?;
            let sp = lhs.span.cover(rhs.span);
            lhs = Expr {
                kind: ExprKind::Binary {
                    op: BinOp::And,
                    lhs: Box::new(lhs),
                    rhs: Box::new(rhs),
                },
                span: sp,
            };
        }
        Some(lhs)
    }

    fn parse_equality(&mut self) -> Option<Expr> {
        let lhs = self.parse_ordered_cmp()?;
        let op = match self.peek().kind {
            TokKind::EqEq => Some(BinOp::Eq),
            TokKind::BangEq => Some(BinOp::Ne),
            _ => None,
        };
        if let Some(op) = op {
            let op_sp = self.bump().span;
            let rhs = self.parse_ordered_cmp()?;
            if matches!(self.peek().kind, TokKind::EqEq | TokKind::BangEq) {
                self.error(
                    op_sp,
                    "Chained comparisons are not allowed",
                    "Combine comparisons explicitly with `and`.",
                );
            }
            let sp = lhs.span.cover(rhs.span);
            Ok::<Expr, ()>(Expr {
                kind: ExprKind::Binary {
                    op,
                    lhs: Box::new(lhs),
                    rhs: Box::new(rhs),
                },
                span: sp,
            })
            .ok()
        } else {
            Some(lhs)
        }
    }

    fn parse_ordered_cmp(&mut self) -> Option<Expr> {
        let lhs = self.parse_additive()?;
        let op = match self.peek().kind {
            TokKind::LAngle => Some(BinOp::Lt),
            TokKind::LtEq => Some(BinOp::Le),
            TokKind::RAngle => Some(BinOp::Gt),
            TokKind::GtEq => Some(BinOp::Ge),
            _ => None,
        };
        if let Some(op) = op {
            let op_sp = self.bump().span;
            let rhs = self.parse_additive()?;
            if matches!(
                self.peek().kind,
                TokKind::LAngle | TokKind::LtEq | TokKind::RAngle | TokKind::GtEq
            ) {
                self.error(
                    op_sp,
                    "Chained comparisons are not allowed",
                    "Write `a < b and b < c` instead of chaining `<`.",
                );
            }
            let sp = lhs.span.cover(rhs.span);
            Some(Expr {
                kind: ExprKind::Binary {
                    op,
                    lhs: Box::new(lhs),
                    rhs: Box::new(rhs),
                },
                span: sp,
            })
        } else {
            Some(lhs)
        }
    }

    fn parse_additive(&mut self) -> Option<Expr> {
        self.nested(|s| s.parse_additive_inner())
    }

    fn parse_additive_inner(&mut self) -> Option<Expr> {
        let mut lhs = self.parse_multiplicative()?;
        loop {
            let op = match self.peek().kind {
                TokKind::Plus => Some(BinOp::Add),
                TokKind::Minus => Some(BinOp::Sub),
                _ => None,
            };
            let Some(op) = op else { break };
            self.bump();
            self.enter()?;
            let rhs = self.parse_multiplicative()?;
            let sp = lhs.span.cover(rhs.span);
            lhs = Expr {
                kind: ExprKind::Binary {
                    op,
                    lhs: Box::new(lhs),
                    rhs: Box::new(rhs),
                },
                span: sp,
            };
        }
        Some(lhs)
    }

    fn parse_multiplicative(&mut self) -> Option<Expr> {
        self.nested(|s| s.parse_multiplicative_inner())
    }

    fn parse_multiplicative_inner(&mut self) -> Option<Expr> {
        let mut lhs = self.parse_unary()?;
        loop {
            let op = match self.peek().kind {
                TokKind::Star => Some(BinOp::Mul),
                TokKind::Slash => Some(BinOp::Div),
                TokKind::Percent => Some(BinOp::Rem),
                _ => None,
            };
            let Some(op) = op else { break };
            self.bump();
            self.enter()?;
            let rhs = self.parse_unary()?;
            let sp = lhs.span.cover(rhs.span);
            lhs = Expr {
                kind: ExprKind::Binary {
                    op,
                    lhs: Box::new(lhs),
                    rhs: Box::new(rhs),
                },
                span: sp,
            };
        }
        Some(lhs)
    }

    fn parse_unary(&mut self) -> Option<Expr> {
        self.nested(|s| s.parse_unary_inner())
    }

    fn parse_unary_inner(&mut self) -> Option<Expr> {
        if let Some(sp) = self.eat_kw("not") {
            self.enter()?;
            let inner = self.parse_unary()?;
            let full = sp.cover(inner.span);
            return Some(Expr {
                kind: ExprKind::Unary {
                    op: UnaryOp::Not,
                    expr: Box::new(inner),
                },
                span: full,
            });
        }
        if matches!(self.peek().kind, TokKind::Minus) {
            let sp = self.bump().span;
            self.enter()?;
            let inner = self.parse_unary()?;
            let full = sp.cover(inner.span);
            return Some(Expr {
                kind: ExprKind::Unary {
                    op: UnaryOp::Neg,
                    expr: Box::new(inner),
                },
                span: full,
            });
        }
        self.parse_primary()
    }

    fn parse_primary(&mut self) -> Option<Expr> {
        let tok = self.peek().clone();
        match tok.kind {
            TokKind::Int(n) => {
                self.bump();
                Some(Expr {
                    kind: ExprKind::Int(n),
                    span: tok.span,
                })
            }
            TokKind::Str(s) => {
                self.bump();
                Some(Expr {
                    kind: ExprKind::Text(s),
                    span: tok.span,
                })
            }
            TokKind::LParen => {
                let open = self.bump().span;
                let inner = self.parse_expr()?;
                // A group is closed by `)`; anything else, the line's end included, is told where
                // the `)` was expected, as an argument list's is, and parsing goes on after it.
                let close = if matches!(self.peek().kind, TokKind::RParen) {
                    self.bump().span
                } else {
                    let sp = self.peek().span;
                    self.error(
                        sp,
                        "Expected `)`",
                        "Close parenthesized expression with `)`.",
                    );
                    inner.span
                };
                Some(Expr {
                    kind: inner.kind,
                    span: open.cover(close),
                })
            }
            TokKind::Ident(ref s) if s == "true" => {
                self.bump();
                Some(Expr {
                    kind: ExprKind::Bool(true),
                    span: tok.span,
                })
            }
            TokKind::Ident(ref s) if s == "false" => {
                self.bump();
                Some(Expr {
                    kind: ExprKind::Bool(false),
                    span: tok.span,
                })
            }
            TokKind::Ident(ref s) if s == "self" => {
                self.bump();
                Some(Expr {
                    kind: ExprKind::SelfEntity,
                    span: tok.span,
                })
            }
            TokKind::Ident(ref s)
                if s == "asset"
                    && matches!(
                        self.tokens.get(self.pos + 1).map(|t| &t.kind),
                        Some(TokKind::LParen)
                    ) =>
            {
                let start = self.bump().span;
                self.bump(); // (
                let mut has_path = true;
                let path = match &self.peek().kind {
                    TokKind::Str(_) => {
                        if let TokKind::Str(p) = self.bump().kind {
                            p
                        } else {
                            String::new()
                        }
                    }
                    _ => {
                        let sp = self.peek().span;
                        self.error(
                            sp,
                            "Expected asset path string",
                            "Write `asset(\"items/berry.item\")`.",
                        );
                        has_path = false;
                        String::new()
                    }
                };
                let end = if matches!(self.peek().kind, TokKind::RParen) {
                    self.bump().span
                } else {
                    // Its path was written, its `)` not: told where the `)` was expected, as an
                    // argument list's is. (A missing path is told on its own, as before.)
                    if has_path {
                        let sp = self.peek().span;
                        self.error(sp, "Expected `)`", "Close asset constant with `)`.");
                    }
                    start
                };
                Some(Expr {
                    kind: ExprKind::AssetLiteral(path),
                    span: start.cover(end),
                })
            }
            TokKind::Ident(ref s)
                if s == "tile"
                    && matches!(
                        self.tokens.get(self.pos + 1).map(|t| &t.kind),
                        Some(TokKind::LParen)
                    ) =>
            {
                let start = self.bump().span;
                let (args, end) = self.parse_named_args()?;
                let span = start.cover(end);
                // Each of `x` and `y` exactly once, each a whole-number constant in `i32`.
                let mut x = None;
                let mut y = None;
                for a in &args {
                    let slot = match a.name.as_str() {
                        "x" => &mut x,
                        "y" => &mut y,
                        other => {
                            self.error(
                                a.name_span,
                                "Unknown tile argument",
                                format!("`tile` takes `x` and `y`, not `{other}`."),
                            );
                            continue;
                        }
                    };
                    if slot.is_some() {
                        self.error(
                            a.name_span,
                            "Duplicate tile argument",
                            format!("Give `{}` once.", a.name),
                        );
                        continue;
                    }
                    match eval_const_i32(&a.value) {
                        Ok(v) => *slot = Some(v),
                        Err(reason) => {
                            self.error(a.value.span, "Invalid tile coordinate", reason);
                            // Recover with a value so later errors still show.
                            *slot = Some(0);
                        }
                    }
                }
                for (name, value) in [("x", x), ("y", y)] {
                    if value.is_none() {
                        self.error(
                            span,
                            "Missing tile argument",
                            format!("Write `tile(x: 0, y: 0)`; `{name}` is missing."),
                        );
                    }
                }
                Some(Expr {
                    kind: ExprKind::TileLiteral {
                        x: x.unwrap_or(0),
                        y: y.unwrap_or(0),
                    },
                    span,
                })
            }
            TokKind::Ident(_) => {
                let (qname, qspan) = self.parse_qualified_name("expression")?;
                if matches!(self.peek().kind, TokKind::LParen) {
                    let (args, end) = self.parse_named_args()?;
                    Some(Expr {
                        kind: ExprKind::Call {
                            target: qname,
                            target_span: qspan,
                            args,
                        },
                        span: qspan.cover(end),
                    })
                } else {
                    Some(Expr {
                        kind: ExprKind::Ident(qname),
                        span: qspan,
                    })
                }
            }
            _ => {
                self.error(
                    tok.span,
                    "Expected expression",
                    "Provide a value, variable, string `\"...\"`, or number here.",
                );
                None
            }
        }
    }
}

/// A tile coordinate: a whole-number constant, possibly negated, that fits `i32`. Evaluated in
/// `i64` so `-2147483648` is accepted and nothing overflows.
fn eval_const_i32(expr: &Expr) -> Result<i32, String> {
    fn eval(expr: &Expr) -> Result<i64, String> {
        match &expr.kind {
            ExprKind::Int(n) => Ok(*n),
            ExprKind::Unary {
                op: UnaryOp::Neg,
                expr: inner,
            } => eval(inner)?
                .checked_neg()
                .ok_or_else(|| "This number is too large.".to_owned()),
            _ => Err("A tile coordinate must be a whole number written in place.".to_owned()),
        }
    }
    let v = eval(expr)?;
    i32::try_from(v).map_err(|_| {
        format!(
            "{v} is outside the tile range {} to {}.",
            i32::MIN,
            i32::MAX
        )
    })
}
