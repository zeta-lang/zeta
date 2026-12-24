use ir::ast::{AttrArg, Attribute, AttributedStmt, ReturnBinder, Stmt, Visibility};
use ir::diagnostics_context::{DiagnosticWarning, ParserDiagnosticsContext};
use ir::errors::error::{DiagnosticError, ParseErrorKind};
use ir::span::SourceSpan;
use std::sync::Arc;
use zetaruntime::arena::GrowableAtomicBump;
use zetaruntime::string_pool::StringPool;

use crate::tokenizer::lexer::Lexer;
use crate::when_eval::{self, CompileConfig};
use ir::tokens::{Cursor, TokenKind, Tokens};

pub(crate) struct BinderCtx<'a, 'bump> {
    pub(crate) path: Vec<usize>, // current generic-arg index path
    pub(crate) found: Vec<ReturnBinder<'a, 'bump>>,
}

pub struct DescentParser<'a, 'bump> {
    pub(crate) cursor: Cursor<'a>,
    pub(crate) bump: &'bump GrowableAtomicBump<'bump>,
    pub(crate) string_pool: Arc<StringPool>,
    pub(crate) diag: ParserDiagnosticsContext<'a, 'bump>,
    pub(crate) pending_attrs: &'bump [Attribute<'a, 'bump>],
    pub(crate) pending_close_angle: u8, // To prevent mismatches when closing generics between `>`, `>>`, `>>>`, etc. So that they don't get confused with bitwise/comparison operators or fail entirely.
    pub(crate) binder_ctx: Option<BinderCtx<'a, 'bump>>,
    pub(crate) config: Arc<CompileConfig>,
}

pub(crate) fn token_to_visibility(token_kind: TokenKind) -> Option<Visibility> {
    match token_kind {
        TokenKind::Public => Some(Visibility::Public),
        TokenKind::Private => Some(Visibility::Private),
        TokenKind::Module => Some(Visibility::Module),
        TokenKind::Internal => Some(Visibility::Internal),
        _ => None,
    }
}

thread_local! {
    static DECL_SEP: std::cell::Cell<Option<usize>> = const { std::cell::Cell::new(None) };
}

pub(crate) fn set_decl_sep(pos: Option<usize>) {
    DECL_SEP.with(|d| d.set(pos));
}

pub(crate) fn at_decl_sep(pos: usize) -> bool {
    DECL_SEP.with(|d| d.get() == Some(pos))
}

pub type TopLevelParseResult<'a, 'bump> = (
    Vec<Stmt<'a, 'bump>>,
    Vec<DiagnosticError<'a>>,
    Vec<DiagnosticWarning<'a>>,
);

impl<'a, 'bump> DescentParser<'a, 'bump>
where
    'bump: 'a,
{
    pub fn parse(
        string_pool: Arc<StringPool>,
        bump: &'bump GrowableAtomicBump<'bump>,
        tokens: Tokens<'a>,
        config: Arc<CompileConfig>,
    ) -> TopLevelParseResult<'a, 'bump> {
        let parser = DescentParser {
            cursor: Cursor::new(tokens, 0),
            string_pool,
            bump,
            diag: ParserDiagnosticsContext::new(true),
            pending_close_angle: 0,
            pending_attrs: &[],
            binder_ctx: None,
            config,
        };

        parser.parse_toplevel()
    }

    fn parse_toplevel(mut self) -> TopLevelParseResult<'a, 'bump> {
        let mut stmts = Vec::new();

        while self.cursor.peek() != TokenKind::EOF {
            match self.parse_stmt_into(Visibility::Private, &mut stmts) {
                Ok(()) => {}
                Err(e) => {
                    self.diag.record(e);
                    let stop = self.diag.synchronize(&mut self.cursor);
                    if stop == TokenKind::EOF {
                        break;
                    }
                }
            }
        }

        let (errors, warnings) = self.diag.into_diagnostics();
        (stmts, errors, warnings)
    }

    pub(crate) fn parse_stmt_into(
        &mut self,
        visibility: Visibility,
        out: &mut Vec<Stmt<'a, 'bump>>,
    ) -> Result<(), DiagnosticError<'a>> {
        match self.parse_stmt(visibility)? {
            Stmt::When(when) => match when_eval::select_when(&self.config, when) {
                Ok(Some(live)) => out.extend_from_slice(live.block),
                Ok(None) => {}
                Err(e) => self.diag.record(e),
            },
            Stmt::Attributed(a) if matches!(a.inner, Stmt::When(_)) => {
                let span = self.cur_span();
                self.diag.record(
                    DiagnosticError::new(
                        ParseErrorKind::InvalidExpression {
                            found: TokenKind::When,
                        },
                        span,
                    )
                    .with_note("attributes can't be applied to `when`"),
                );
            }
            stmt => out.push(stmt),
        }
        Ok(())
    }

    pub(crate) fn parse_stmt(
        &mut self,
        visibility: Visibility,
    ) -> Result<Stmt<'a, 'bump>, DiagnosticError<'a>> {
        let kind = self.cursor.peek();
        match kind {
            TokenKind::Let => self.parse_let_stmt(visibility),
            TokenKind::Import => self.parse_import(),
            TokenKind::Package => self.parse_package(),
            TokenKind::Match => self.parse_match_stmt(),
            TokenKind::Defer => self.parse_defer_stmt(),
            TokenKind::Static => {
                self.cursor.advance(); // consume 'static'
                self.parse_static_let_stmt(visibility)
            }
            TokenKind::If => self.parse_if_stmt(),
            TokenKind::When => self.parse_when_stmt(),
            TokenKind::While => self.parse_while_stmt(),
            TokenKind::For => self.parse_for_stmt(),
            TokenKind::Return => self.parse_return_stmt(),
            TokenKind::Break => self.parse_break_stmt(),
            TokenKind::Continue => self.parse_continue_stmt(),

            TokenKind::Hashtag => {
                let attrs = self.parse_attributes()?;
                // FuncDecl takes pending_attrs itself; everything else gets wrapped.
                self.pending_attrs = attrs;
                let inner = self.parse_stmt(visibility)?;
                if self.pending_attrs.is_empty() {
                    Ok(inner) // consumed by a FuncDecl
                } else {
                    let attrs = std::mem::take(&mut self.pending_attrs);
                    Ok(Stmt::Attributed(
                        self.bump
                            .alloc_value_immutable(AttributedStmt { attrs, inner }),
                    ))
                }
            }

            TokenKind::Public => {
                self.cursor.advance();
                self.parse_stmt(Visibility::Public)
            }

            TokenKind::Private => {
                self.cursor.advance();
                self.parse_stmt(Visibility::Private)
            }

            TokenKind::Module => {
                self.cursor.advance();
                // `module Name { ... }` is a module *declaration*.
                // `module NAME :: struct {}` / `module NAME :: func() {}` is a visibility modifier.
                if self.cursor.peek() == TokenKind::Ident
                    && self.cursor.peek_n_kind(1) == TokenKind::LBrace
                {
                    self.parse_module_decl(visibility)
                } else {
                    self.parse_stmt(Visibility::Module)
                }
            }

            TokenKind::Internal => {
                self.cursor.advance();
                self.parse_stmt(Visibility::Internal)
            }

            TokenKind::Unsafe => {
                if self.cursor.peek_n_kind(1) == TokenKind::Impl {
                    self.parse_impl_decl(visibility)
                } else {
                    self.parse_unsafe_block_stmt()
                }
            }

            TokenKind::LBrace => {
                let block = self.parse_block()?;
                Ok(Stmt::Block(self.bump.alloc_value_immutable(block)))
            }

            TokenKind::Impl => self.parse_impl_decl(visibility),

            TokenKind::Ident => {
                if self.at_decl() {
                    // `NAME :: ..`, `NAME: T :: ..`, `NAME<T> :: ..`: const, struct, enum,
                    // interface, type alias or function.
                    self.parse_decl_stmt(visibility)
                } else if self.cursor.peek_n_kind(1) == TokenKind::ColonAssign {
                    // Shorthand let (ident := expr)
                    self.parse_shorthand_let_stmt(visibility)
                } else {
                    self.parse_expr_stmt()
                }
            }

            TokenKind::Mut => {
                // Check for shorthand let (ident := expr)
                if self.cursor.peek_n_kind(1) == TokenKind::Ident
                    && self.cursor.peek_n_kind(2) == TokenKind::ColonAssign
                {
                    self.parse_shorthand_let_stmt(visibility)
                } else {
                    self.parse_expr_stmt()
                }
            }

            _ => self.parse_expr_stmt(),
        }
    }

    fn at(&self, k: TokenKind) -> bool {
        self.cursor.peek() == k
    }

    fn eat(&mut self, k: TokenKind) -> bool {
        if self.at(k) {
            self.cursor.advance();
            true
        } else {
            false
        }
    }

    fn expect_tok(&mut self, k: TokenKind, what: &str) -> Result<(), DiagnosticError<'a>> {
        if self.eat(k) {
            Ok(())
        } else {
            let err = DiagnosticError::new_full(
                ParseErrorKind::UnexpectedToken {
                    expected: k,
                    found: self.cursor.peek(),
                },
                self.cur_span(),
                Vec::new(),
                vec![what.to_string()],
            );
            self.diag.record(err.clone());
            Err(err)
        }
    }

    fn cur_span(&self) -> SourceSpan<'a> {
        self.cursor.peek_token().span
    }

    /// Zero or more `#[a, b(1, "x"), c = ident]` groups. Returns an empty
    /// slice if there is no `#`, so it is safe to call before any item.
    pub(crate) fn parse_attributes(
        &mut self,
    ) -> Result<&'bump [Attribute<'a, 'bump>], DiagnosticError<'a>> {
        let mut out = Vec::new();
        while self.at(TokenKind::Hashtag) {
            self.cursor.advance();
            self.expect_tok(TokenKind::LBracket, "`[` after `#`")?;
            loop {
                let span = self.cur_span();
                let name = self.cursor.expect_ident()?.0;
                let args: &'bump [AttrArg<'bump>] = if self.eat(TokenKind::LParen) {
                    let a = self.parse_attr_args()?;
                    self.expect_tok(TokenKind::RParen, "`)` to close attribute arguments")?;
                    a
                } else {
                    &[]
                };
                out.push(Attribute { name, args, span });
                if !self.eat(TokenKind::Comma) {
                    break;
                }
                if self.at(TokenKind::RBracket) {
                    break;
                } // trailing comma
            }
            self.expect_tok(TokenKind::RBracket, "`]` to close attribute")?;
        }
        Ok(self.bump.alloc_slice(&out))
    }

    /// `arg (',' arg)* [',']`, stops before `)`.
    pub(crate) fn parse_attr_args(
        &mut self,
    ) -> Result<&'bump [AttrArg<'bump>], DiagnosticError<'a>> {
        let mut out = Vec::new();
        while !self.at(TokenKind::RParen) {
            out.push(self.parse_attr_arg()?);
            if !self.eat(TokenKind::Comma) {
                break;
            }
        }
        Ok(self.bump.alloc_slice(&out))
    }

    /// ident | "str" | number | true | false | key = arg | name(args)
    fn parse_attr_arg(&mut self) -> Result<AttrArg<'bump>, DiagnosticError<'a>> {
        match self.cursor.peek() {
            TokenKind::String => Ok(AttrArg::Str(self.cursor.expect_string()?.0)),
            TokenKind::Number => {
                let tok = self.cursor.peek_token();
                let text = tok.text.unwrap_or_default();
                let value = text.as_str().parse::<i64>().unwrap_or(0);
                self.cursor.advance();
                Ok(AttrArg::Number(value))
            }
            TokenKind::Ident => {
                let name = self.cursor.expect_ident()?.0;
                if self.eat(TokenKind::Assign) {
                    let value = self.parse_attr_arg()?;
                    Ok(AttrArg::KeyValue {
                        key: name,
                        value: self.bump.alloc_value_immutable(value),
                    })
                } else if self.eat(TokenKind::LParen) {
                    let args = self.parse_attr_args()?;
                    self.expect_tok(TokenKind::RParen, "`)`")?;
                    Ok(AttrArg::Call { name, args })
                } else if name == "true" {
                    Ok(AttrArg::Bool(true))
                } else if name == "false" {
                    Ok(AttrArg::Bool(false))
                } else {
                    Ok(AttrArg::Ident(name))
                }
            }

            _ => {
                let tok = self.cursor.peek_token();
                let text = tok.text.unwrap_or_default();
                let err = DiagnosticError::new_full(
                    ParseErrorKind::UnexpectedTokenOneOf {
                        expected: vec![TokenKind::Ident, TokenKind::Number, TokenKind::String],
                        found: self.cursor.peek(),
                    },
                    self.cur_span(),
                    Vec::new(),
                    vec![format!("expected an attribute argument, found `{text}`")],
                );
                self.diag.record(err.clone());
                Err(err)
            }
        }
    }
}

#[derive(Debug, Clone)]
pub struct ParseResult<'a, 'bump> {
    pub statements: Vec<Stmt<'a, 'bump>>,
    pub diagnostics: ParserDiagnostics<'a>,
}

pub fn parse_program<'a, 'bump>(
    src: &str,
    file_name: &'static str,
    context: Arc<StringPool>,
    bump: &'bump GrowableAtomicBump<'bump>,
) -> ParseResult<'a, 'bump> {
    let lexer: Lexer = Lexer::new(context.clone());
    let tokens: Tokens<'a> = lexer.tokenize(src, file_name);

    let parser = DescentParser {
        cursor: Cursor::new(tokens, 0),
        string_pool: context,
        bump,
        diag: ParserDiagnosticsContext::new(false),
        pending_close_angle: 0,
        pending_attrs: &[],
        binder_ctx: None,
        config: Arc::default(),
    };

    let (stmts, errors, warnings) = parser.parse_toplevel();

    ParseResult {
        statements: stmts,
        diagnostics: ParserDiagnostics { errors, warnings },
    }
}

/// Collects parser diagnostics (errors, warnings, notes) instead of panicking
#[derive(Debug, Clone, Default)]
pub struct ParserDiagnostics<'a> {
    pub errors: Vec<DiagnosticError<'a>>,
    pub warnings: Vec<DiagnosticWarning<'a>>,
}

impl<'a> ParserDiagnostics<'a> {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn add_error(&mut self, error: DiagnosticError<'a>) {
        self.errors.push(error);
    }

    pub fn add_warning(&mut self, warning: DiagnosticWarning<'a>) {
        self.warnings.push(warning);
    }

    pub fn has_errors(&self) -> bool {
        !self.errors.is_empty()
    }

    pub fn error_count(&self) -> usize {
        self.errors.len()
    }

    pub fn warning_count(&self) -> usize {
        self.warnings.len()
    }
}
