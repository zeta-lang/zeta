use crate::hir::StrId;
use crate::span::SourceSpan;
use crate::tokens::TokenKind;
use std::fmt;
use std::fmt::Debug;
use std::ops::{Deref, DerefMut};

#[derive(Debug, Clone, PartialEq)]
pub enum ParseErrorKind {
    /// A match arm was written without the leading `case` keyword.
    MatchArmMissingCase {
        found: TokenKind,
    },
    /// A match arm used `=>` where Zeta requires `->`.
    MatchArmWrongArrow,

    /// A specific token was expected but something else appeared.
    UnexpectedToken {
        expected: TokenKind,
        found: TokenKind,
    },

    /// A specific token was expected but something else appeared.
    UnexpectedTokens {
        expected: Vec<TokenKind>,
        found: TokenKind,
    },

    /// A set of tokens was expected (for better "expected one of …" messages).
    UnexpectedTokenOneOf {
        expected: Vec<TokenKind>,
        found: TokenKind,
    },

    /// Input ended before the grammar rule could complete.
    UnexpectedEOF {
        expected: Option<TokenKind>,
    },

    /// An expression could not be started from the current token.
    InvalidExpression {
        found: TokenKind,
    },

    /// A type position contained a token that cannot begin a type.
    InvalidType {
        found: TokenKind,
    },

    /// A pattern arm contained an unrecognisable token.
    InvalidPattern {
        found: TokenKind,
    },

    /// Function name was missing or was not an identifier.
    InvalidFunctionName {
        found: TokenKind,
    },

    /// An identifier token had empty text (lexer bug).
    EmptyIdent,

    /// A package statement that does something like `foo::bar.Baz` which means importing some sort of type or function.
    PackageStmtCannotImport,

    RecoveryFailure,

    Internal {
        message: &'static str,
    },

    ExpectedTypeAnnotation,

    ExpectedBlock,
    ExpectedTypeAfterThrows,
    EmptyString,
    UnsupportedDisjointBorrow,
    GenericWithoutDefaultAfterDefault,
    DuplicateProvenanceBound,

    DuplicateReturnBinder {
        name: StrId,
    },
}

impl fmt::Display for ParseErrorKind {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            ParseErrorKind::UnexpectedToken { expected, found } => {
                write!(f, "expected `{expected}`, found `{found}`")
            }
            ParseErrorKind::UnexpectedTokenOneOf { expected, found } => {
                write!(f, "expected one of [")?;
                for (i, t) in expected.iter().enumerate() {
                    if i > 0 {
                        write!(f, ", ")?;
                    }
                    write!(f, "`{t}`")?;
                }
                write!(f, "], found `{found:?}`")
            }
            ParseErrorKind::UnexpectedEOF { expected: Some(e) } => {
                write!(f, "unexpected end of file, expected `{e:?}`")
            }
            ParseErrorKind::UnexpectedEOF { expected: None } => write!(f, "unexpected end of file"),
            ParseErrorKind::InvalidExpression { found } => {
                write!(f, "expected an expression, found `{found:?}`")
            }
            ParseErrorKind::InvalidType { found } => {
                write!(f, "expected a type, found `{found:?}`")
            }
            ParseErrorKind::InvalidPattern { found } => {
                write!(f, "expected a pattern, found `{found:?}`")
            }
            ParseErrorKind::InvalidFunctionName { found } => write!(
                f,
                "expected a function name (identifier), found `{found:?}`"
            ),
            ParseErrorKind::EmptyIdent => write!(f, "identifier token has no text (lexer bug)"),
            ParseErrorKind::RecoveryFailure => {
                write!(f, "parser could not recover from previous errors")
            }
            ParseErrorKind::Internal { message } => write!(f, "internal parser error: {message}"),
            ParseErrorKind::UnexpectedTokens { expected, found } => {
                write!(f, "expected one of [")?;
                for (i, t) in expected.iter().enumerate() {
                    if i > 0 {
                        write!(f, ", ")?;
                    }
                    write!(f, "`{t}`")?;
                }
                write!(f, "], found `{found:?}`")
            }
            ParseErrorKind::ExpectedTypeAnnotation => write!(f, "expected a type annotation"),
            ParseErrorKind::ExpectedBlock => write!(f, "expected a block"),
            ParseErrorKind::ExpectedTypeAfterThrows => {
                write!(
                    f,
                    "Expected a type after keyword `throws` in function signature"
                )
            }
            ParseErrorKind::PackageStmtCannotImport => {
                write!(f, "package path cannot contain a trailing `.Ident`")
            }
            ParseErrorKind::MatchArmMissingCase { found } => {
                write!(f, "missing `case` keyword in match arm, found {found}")
            }
            ParseErrorKind::MatchArmWrongArrow => write!(
                f,
                "Wrong arrow detected: should use the thin arrow `case EnumVariant -> {{}}` instead of the fat arrow `case EnumVariant => {{}}`."
            ),
            ParseErrorKind::EmptyString => write!(f, "Expected a non-empty string"),
            ParseErrorKind::UnsupportedDisjointBorrow => write!(
                f,
                "This type does not support parameters or fields with disjoint borrows."
            ),
            ParseErrorKind::GenericWithoutDefaultAfterDefault => write!(
                f,
                "generic parameter without a default cannot follow a parameter with a default"
            ),
            ParseErrorKind::DuplicateProvenanceBound => todo!(),
            ParseErrorKind::DuplicateReturnBinder { name } => {
                write!(f, "duplicate return binder found: {name}")
            }
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ParseContext {
    ParsingTopLevel,
    ParsingModule,
    ParsingStruct,
    ParsingEnum,
    ParsingImplBlock,
    ParsingInterface,
    ParsingMethod,
    ParsingFunction,
    ParsingFunctionParams,
    ParsingReturnType,
    ParsingType,
    ParsingExpression,
    ParsingPattern,
    ParsingMatchArm,
    ParsingBlock,
    ParsingLetStatement,
    ParsingIfStatement,
    ParsingWhileStatement,
    ParsingForStatement,
    ParsingImport,
}

impl fmt::Display for ParseContext {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let s = match self {
            ParseContext::ParsingTopLevel => "top-level declaration",
            ParseContext::ParsingModule => "module declaration",
            ParseContext::ParsingStruct => "struct declaration",
            ParseContext::ParsingEnum => "enum declaration",
            ParseContext::ParsingImplBlock => "impl block",
            ParseContext::ParsingInterface => "interface declaration",
            ParseContext::ParsingMethod => "method declaration",
            ParseContext::ParsingFunction => "function declaration",
            ParseContext::ParsingFunctionParams => "function parameters",
            ParseContext::ParsingReturnType => "return type",
            ParseContext::ParsingType => "type",
            ParseContext::ParsingExpression => "expression",
            ParseContext::ParsingPattern => "pattern",
            ParseContext::ParsingMatchArm => "match arm",
            ParseContext::ParsingBlock => "block",
            ParseContext::ParsingLetStatement => "let statement",
            ParseContext::ParsingIfStatement => "if statement",
            ParseContext::ParsingWhileStatement => "while statement",
            ParseContext::ParsingForStatement => "for statement",
            ParseContext::ParsingImport => "import statement",
        };
        f.write_str(s)
    }
}

#[derive(Debug, Clone)]
pub struct DiagnosticErrorInner<'a> {
    pub span: SourceSpan<'a>,
    pub context: Vec<ParseContext>,
    pub notes: Vec<String>,
}

#[derive(Debug, Clone)]
pub struct DiagnosticError<'a> {
    pub kind: ParseErrorKind,
    pub inner: Box<DiagnosticErrorInner<'a>>,
}

impl<'a> DerefMut for DiagnosticError<'a> {
    fn deref_mut(&mut self) -> &mut Self::Target {
        &mut self.inner
    }
}

impl<'a> Deref for DiagnosticError<'a> {
    type Target = DiagnosticErrorInner<'a>;

    fn deref(&self) -> &Self::Target {
        &self.inner
    }
}

impl<'a> DiagnosticError<'a> {
    pub fn new(kind: ParseErrorKind, span: SourceSpan<'a>) -> Self {
        DiagnosticError {
            kind,
            inner: Box::new(DiagnosticErrorInner {
                span,
                context: Vec::new(),
                notes: Vec::new(),
            }),
        }
    }

    pub fn new_full(
        kind: ParseErrorKind,
        span: SourceSpan<'a>,
        context: Vec<ParseContext>,
        notes: Vec<String>,
    ) -> Self {
        DiagnosticError {
            kind,
            inner: Box::new(DiagnosticErrorInner {
                span,
                context,
                notes,
            }),
        }
    }

    pub fn with_note(mut self, note: impl Into<String>) -> Self {
        self.notes.push(note.into());
        self
    }

    pub fn unexpected_token(expected: TokenKind, found: TokenKind, span: SourceSpan<'a>) -> Self {
        Self::new(ParseErrorKind::UnexpectedToken { expected, found }, span)
    }

    pub fn expected_type_after_throws(span: SourceSpan<'a>) -> Self {
        Self::new(ParseErrorKind::ExpectedTypeAfterThrows, span)
    }

    pub fn unexpected_eof(expected: Option<TokenKind>, span: SourceSpan<'a>) -> Self {
        Self::new(ParseErrorKind::UnexpectedEOF { expected }, span)
    }

    pub fn invalid_expr(found: TokenKind, span: SourceSpan<'a>) -> Self {
        Self::new(ParseErrorKind::InvalidExpression { found }, span)
    }

    pub fn unsupported_disjoint_borrow(span: SourceSpan<'a>) -> Self {
        Self::new(ParseErrorKind::UnsupportedDisjointBorrow, span)
    }

    pub fn empty_ident(span: SourceSpan<'a>) -> Self {
        Self::new(ParseErrorKind::EmptyIdent, span)
    }

    pub fn invalid_function_name(found: TokenKind, span: SourceSpan<'a>) -> Self {
        Self::new(ParseErrorKind::InvalidFunctionName { found }, span)
    }

    pub fn message(&self) -> String {
        self.kind.to_string()
    }

    pub fn pretty(&self) -> String {
        let mut out = String::new();

        out.push_str(&format!(
            "error: {}\n --> {}:{}:{}\n",
            self.kind, self.span.file_name, self.span.line, self.span.column,
        ));

        if !self.context.is_empty() {
            out.push_str("\nwhile parsing:\n");
            for ctx in &self.context {
                out.push_str(&format!("  {ctx}\n"));
            }
        }

        for note in &self.notes {
            out.push_str(&format!("\nnote: {note}\n"));
        }

        out
    }
}

impl fmt::Display for DiagnosticError<'_> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(&self.pretty())
    }
}

impl std::error::Error for DiagnosticError<'_> {}
