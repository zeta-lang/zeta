use std::sync::Arc;

use crate::parser::descent_parser::{BinderCtx, DescentParser, at_decl_sep, token_to_visibility};
use ir::ast::{
    Block, EffectAccess, EffectSegment, EnumVariant, Expr, Field, Generic, MatchArm,
    MutabilityState, NormalParam, Param, ParamPassingKind, ProvenanceAnnotation,
    ProvenancePathSegment, ProvenanceRoot, RefKind, ReturnBinder, ThisParam, Type, TypeKind,
    Visibility,
};
use ir::diagnostics_context::ParserDiagnosticsContext;
use ir::errors::error::{DiagnosticError, ParseErrorKind};

use ir::tokens::TokenKind::LBracket;
use ir::tokens::{Cursor, TokenKind};
use zetaruntime::arena::GrowableAtomicBump;
use zetaruntime::string_pool::StringPool;

impl<'a, 'bump> DescentParser<'a, 'bump>
where
    'bump: 'a,
{
    pub fn parse_multi_place(
        &mut self,
    ) -> Result<Option<&'bump [EffectAccess<'a, 'bump>]>, DiagnosticError<'a>> {
        if self.cursor.peek() != TokenKind::Dot {
            return Ok(None);
        }
        let checkpoint = self.cursor.pos();
        self.cursor.advance(); // '.'
        if self.cursor.peek() != TokenKind::LBrace {
            self.cursor.reset(checkpoint);
            return Ok(None);
        }
        self.cursor.advance(); // '{'

        let mut accesses = Vec::new();
        while self.cursor.peek() != TokenKind::RBrace && self.cursor.peek() != TokenKind::EOF {
            let amp_span = self.cursor.peek_token().span;
            self.cursor.expect(TokenKind::BitAnd)?;
            let ref_kind = if self.cursor.consume(TokenKind::Mut) {
                RefKind::Unique
            } else if self.cursor.consume(TokenKind::Alias) {
                RefKind::Alias
            } else {
                RefKind::Shared
            };

            let mut path = Vec::new();
            let (first, _) = self.cursor.expect_ident()?;
            path.push(EffectSegment::Field(first));
            loop {
                if self.cursor.consume(TokenKind::Dot) {
                    let (f, _) = self.cursor.expect_ident()?;
                    path.push(EffectSegment::Field(f));
                } else if self.cursor.consume(TokenKind::LBracket) {
                    let idx_expr = self.parse_expr_inner(0, true)?;
                    self.cursor.expect(TokenKind::RBracket)?;
                    path.push(EffectSegment::Index(
                        self.bump.alloc_value_immutable(idx_expr),
                    ));
                } else {
                    break;
                }
            }
            accesses.push(EffectAccess {
                ref_kind,
                path: self.bump.alloc_slice(&path),
                span: amp_span,
            });
            if !self.cursor.consume(TokenKind::Comma) {
                break;
            }
        }
        self.cursor.expect(TokenKind::RBrace)?;

        Ok(Some(self.bump.alloc_slice(&accesses)))
    }

    pub fn parse_generics(
        &mut self,
    ) -> Result<Option<&'bump [Generic<'a, 'bump>]>, DiagnosticError<'a>> {
        if self.cursor.peek() != TokenKind::Lt {
            return Ok(None);
        }

        self.cursor.bump(); // consume '<'

        // Never inherit a half-consumed `>>` from an earlier failed/finished parse.
        self.pending_close_angle = 0;

        let mut generics = Vec::new();
        let mut has_seen_default = false;

        loop {
            let is_const = self.cursor.consume(TokenKind::Const);
            let is_static = if !is_const {
                self.cursor.consume(TokenKind::Static)
            } else {
                false
            };

            let (name, span) = self.cursor.expect_ident()?;

            let mut min_provenance: Option<ProvenanceAnnotation<'bump>> = None;
            let constraints = if self.cursor.consume(TokenKind::Colon) {
                let mut types = Vec::new();
                loop {
                    // `T: Send + &static`: a bare provenance is a bound, not a type.
                    let bound_span = self.cursor.peek_token().span;
                    if let Some(bound) =
                        Self::parse_min_provenance_bound_impl(self.bump, &mut self.cursor)?
                    {
                        if min_provenance.is_some() {
                            return Err(DiagnosticError::new(
                                ParseErrorKind::DuplicateProvenanceBound,
                                bound_span,
                            ));
                        }
                        min_provenance = Some(bound);
                    } else {
                        types.push(self.parse_type()?);
                    }
                    if self.pending_close_angle > 0 || !self.cursor.consume(TokenKind::Add) {
                        break;
                    }
                }
                self.bump.alloc_slice(&types)
            } else {
                &[]
            };

            let default_type =
                if self.pending_close_angle == 0 && self.cursor.consume(TokenKind::Assign) {
                    has_seen_default = true;
                    Some(self.parse_type()?)
                } else {
                    if has_seen_default {
                        return Err(DiagnosticError::new(
                            ParseErrorKind::GenericWithoutDefaultAfterDefault,
                            span,
                        ));
                    }
                    None
                };

            generics.push(Generic {
                type_name: name,
                span,
                is_const,
                is_static,
                constraints,
                default_type,
                min_provenance,
            });

            if self.pending_close_angle > 0 || !self.cursor.consume(TokenKind::Comma) {
                break;
            }
        }

        if !Self::try_consume_close_angle(&mut self.cursor, &mut self.pending_close_angle) {
            let token = self.cursor.peek_token();
            return Err(DiagnosticError::new(
                ParseErrorKind::UnexpectedToken {
                    expected: TokenKind::Gt,
                    found: token.kind,
                },
                token.span,
            ));
        }

        Ok(Some(self.bump.alloc_slice(&generics)))
    }

    pub fn parse_params(
        &mut self,
    ) -> Result<Option<&'bump [Param<'a, 'bump>]>, DiagnosticError<'a>> {
        let current_kind = self.cursor.peek_token();
        if current_kind.kind != TokenKind::LParen {
            let span = current_kind.span;

            self.diag.record(
                DiagnosticError::unexpected_token(
                    TokenKind::LParen,
                    current_kind.kind,
                    current_kind.span,
                )
                .with_note("Fix: Add a ( to fix it."),
            );
            let stop = self.diag.synchronize(&mut self.cursor);
            if stop == TokenKind::EOF {
                return Err(DiagnosticError::unexpected_eof(
                    Some(TokenKind::LParen),
                    span,
                ));
            }
            return Ok(None);
        }

        self.cursor.advance(); // consume '('

        let mut params: Vec<Param<'a, 'bump>> = Vec::new();

        if self.cursor.peek() == TokenKind::RParen {
            self.cursor.advance();
            return Ok(Some(self.bump.alloc_slice(&params)));
        }

        while self.cursor.peek() != TokenKind::RParen && self.cursor.peek() != TokenKind::EOF {
            let param = if matches!(
                self.cursor.peek(),
                TokenKind::BitAnd | TokenKind::Mul | TokenKind::LBracket
            ) {
                let sigil_token = self.cursor.peek_token();
                let passing_kind = self.parse_param_passing_kind()?;

                // Reject pointer receivers (*mut this, *const this, [*]mut this, etc.)
                if matches!(
                    passing_kind,
                    ParamPassingKind::MutSafePtr
                        | ParamPassingKind::ConstSafePtr
                        | ParamPassingKind::ConstUnsafePtr
                        | ParamPassingKind::MutUnsafePtr
                ) {
                    self.diag.record(DiagnosticError::new(
                        ParseErrorKind::UnexpectedToken {
                            expected: TokenKind::BitAnd,
                            found: sigil_token.kind,
                        },
                        sigil_token.span,
                    ));
                    self.diag.synchronize(&mut self.cursor);
                    continue;
                }

                let this_token = self.cursor.expect(TokenKind::This)?;
                Param::This(self.bump.alloc_value_immutable(ThisParam {
                    passing_kind,
                    multi_place: None,
                    span: this_token.span,
                }))
            } else if self.cursor.peek() == TokenKind::This {
                let token = self.cursor.expect(TokenKind::This)?;
                let multi_place = self.parse_multi_place()?;
                let passing_kind = if multi_place.is_some() {
                    ParamPassingKind::MultiPlace
                } else {
                    ParamPassingKind::Move
                };
                Param::This(self.bump.alloc_value_immutable(ThisParam {
                    passing_kind,
                    multi_place,
                    span: token.span,
                }))
            } else if self.cursor.peek() == TokenKind::Mut
                && self.cursor.peek_n_kind(1) == TokenKind::This
            {
                self.cursor.advance(); // consume 'mut'
                let token = self.cursor.expect(TokenKind::This)?;
                Param::This(self.bump.alloc_value_immutable(ThisParam {
                    passing_kind: ParamPassingKind::MoveMut,
                    multi_place: None,
                    span: token.span,
                }))
            } else {
                let is_mut = self.cursor.consume(TokenKind::Mut);
                let (name, span) = self.cursor.expect_ident()?;

                let param_type: Type<'a, 'bump> = if self.cursor.consume(TokenKind::Colon) {
                    self.parse_type()?
                } else {
                    return Err(DiagnosticError::new(
                        ParseErrorKind::ExpectedTypeAnnotation,
                        self.cursor.peek_token().span,
                    ));
                };

                let multi_place = self.parse_multi_place()?;

                let default_value = if self.cursor.consume(TokenKind::Eq) {
                    Some(self.parse_expr_inner(0, true)?)
                } else {
                    None
                };

                Param::Normal(self.bump.alloc_value_immutable(NormalParam {
                    is_mut,
                    name,
                    type_annotation: param_type,
                    visibility: Visibility::Public,
                    default_value,
                    multi_place,
                    span,
                    manual: false,
                }))
            };

            params.push(param);

            match self.cursor.peek() {
                TokenKind::Comma => {
                    self.cursor.advance();

                    // Allow trailing comma before ')'
                    if self.cursor.peek() == TokenKind::RParen {
                        self.cursor.advance();
                        break;
                    }
                }

                TokenKind::RParen => {
                    self.cursor.advance();
                    break;
                }

                _ => {
                    let token = self.cursor.peek_token();
                    self.diag.record(DiagnosticError::new(
                        ParseErrorKind::UnexpectedTokens {
                            expected: vec![TokenKind::Comma, TokenKind::RParen],
                            found: token.kind,
                        },
                        token.span,
                    ));

                    let kind = self.diag.synchronize(&mut self.cursor);
                    if matches!(
                        kind,
                        TokenKind::LBrace | TokenKind::RBrace | TokenKind::RParen | TokenKind::EOF
                    ) {
                        return Err(DiagnosticError::new(
                            ParseErrorKind::UnexpectedTokens {
                                expected: vec![TokenKind::Comma, TokenKind::RParen],
                                found: kind,
                            },
                            self.cursor.peek_token().span,
                        ));
                    }
                }
            }
        }

        Ok(Some(self.bump.alloc_slice(&params)))
    }

    pub fn try_consume_close_angle(cursor: &mut Cursor<'a>, pending: &mut u8) -> bool {
        if *pending > 0 {
            *pending -= 1;
            return true;
        }
        match cursor.peek() {
            TokenKind::Gt => {
                cursor.advance();
                true
            }
            TokenKind::Shr => {
                cursor.advance();
                *pending += 1;
                true
            }
            TokenKind::UnsignedShr => {
                cursor.advance();
                *pending += 2;
                true
            }
            _ => false,
        }
    }

    fn parse_param_passing_kind(&mut self) -> Result<ParamPassingKind, DiagnosticError<'a>> {
        match self.cursor.peek() {
            TokenKind::BitAnd => {
                self.cursor.advance();

                if self.cursor.consume(TokenKind::Mut) {
                    Ok(ParamPassingKind::RefMut)
                } else if self.cursor.consume(TokenKind::Alias) {
                    Ok(ParamPassingKind::RefAlias)
                } else {
                    Ok(ParamPassingKind::RefConst)
                }
            }

            TokenKind::Mul => {
                self.cursor.advance();
                match self.cursor.expect_or(TokenKind::Mut, TokenKind::Const) {
                    Ok(token) if token.kind == TokenKind::Mut => Ok(ParamPassingKind::MutSafePtr),
                    Ok(token) if token.kind == TokenKind::Const => {
                        Ok(ParamPassingKind::ConstSafePtr)
                    }
                    Ok(_) => unreachable!(),
                    Err(_) => todo!(),
                }
            }

            TokenKind::LBracket => {
                self.cursor.advance();

                self.cursor.expect(TokenKind::Mul)?;
                self.cursor.expect(TokenKind::RBracket)?;

                match self.cursor.expect_or(TokenKind::Mut, TokenKind::Const) {
                    Ok(token) if token.kind == TokenKind::Mut => Ok(ParamPassingKind::MutSafePtr),
                    Ok(token) if token.kind == TokenKind::Const => {
                        Ok(ParamPassingKind::ConstSafePtr)
                    }
                    Ok(_) => unreachable!(),
                    Err(_) => todo!(),
                }
            }

            _ => {
                if self.cursor.consume(TokenKind::Mut) {
                    Ok(ParamPassingKind::MoveMut)
                } else {
                    Ok(ParamPassingKind::Move)
                }
            }
        }
    }

    pub fn parse_type_impl(
        bump: &'bump GrowableAtomicBump<'bump>,
        string_pool: &Arc<StringPool>,
        cursor: &mut Cursor<'a>,
        pending: &mut u8,
    ) -> Result<Type<'a, 'bump>, DiagnosticError<'a>> {
        Self::parse_type_in(bump, string_pool, cursor, pending, &mut None)
    }

    pub(crate) fn parse_type(&mut self) -> Result<Type<'a, 'bump>, DiagnosticError<'a>> {
        Self::parse_type_in(
            self.bump,
            &self.string_pool,
            &mut self.cursor,
            &mut self.pending_close_angle,
            &mut self.binder_ctx,
        )
    }

    pub(crate) fn try_binder_in(
        bump: &'bump GrowableAtomicBump<'bump>,
        cursor: &mut Cursor<'a>,
        binders: &mut Option<BinderCtx<'a, 'bump>>,
    ) -> Result<(), DiagnosticError<'a>> {
        let Some(ctx) = binders.as_mut() else {
            return Ok(());
        };
        if cursor.peek() != TokenKind::Ident {
            return Ok(());
        }
        let lt = cursor.peek_n(1);
        let minus = cursor.peek_n(2);
        let touching = lt.kind == TokenKind::Lt
            && minus.kind == TokenKind::Sub
            && lt.span.line == minus.span.line
            && minus.span.column == lt.span.column + 1;
        if !touching {
            return Ok(());
        }

        let name_tok = cursor.bump();
        cursor.advance(); // `<`
        cursor.advance(); // `-`
        let Some(name) = name_tok.text else {
            return Err(DiagnosticError::new(
                ParseErrorKind::EmptyIdent,
                name_tok.span,
            ));
        };
        if ctx.found.iter().any(|b| b.name == name) {
            return Err(DiagnosticError::new(
                ParseErrorKind::DuplicateReturnBinder { name },
                name_tok.span,
            ));
        }
        ctx.found.push(ReturnBinder {
            name,
            arg_path: bump.alloc_slice(&ctx.path),
            span: name_tok.span,
        });
        Ok(())
    }

    pub(crate) fn parse_type_in(
        bump: &'bump GrowableAtomicBump<'bump>,
        string_pool: &Arc<StringPool>,
        cursor: &mut Cursor<'a>,
        pending: &mut u8,
        binders: &mut Option<BinderCtx<'a, 'bump>>,
    ) -> Result<Type<'a, 'bump>, DiagnosticError<'a>> {
        let nullable = cursor.consume(TokenKind::Question);
        let start = cursor.peek_token().span;

        match cursor.peek() {
            TokenKind::LBracket => {
                let kind = Self::parse_bracket_type_kind_impl(
                    bump,
                    string_pool,
                    cursor,
                    pending,
                    binders,
                )?;
                let nullable = cursor.consume(TokenKind::Question);
                return Ok(Type {
                    kind,
                    nullable,
                    span: start,
                });
            }
            TokenKind::BitAnd => {
                cursor.advance();

                let provenance = Self::parse_optional_provenance_impl(bump, cursor)?;

                if cursor.peek() == LBracket {
                    let bracket_span = cursor.peek_token().span;
                    let kind = Self::parse_bracket_type_kind_impl(
                        bump,
                        string_pool,
                        cursor,
                        pending,
                        binders,
                    )?;
                    let nullable = cursor.consume(TokenKind::Question);

                    return Ok(match kind {
                        TypeKind::UnsafePointer { .. } => {
                            todo!("Handle error when & and [*] are mixed together.")
                        }
                        // `&[]T` is already a borrowed view, so keep it as the slice type.
                        TypeKind::Slice { .. } => Type {
                            kind,
                            nullable,
                            span: start,
                        },
                        // `&[N]T` is a shared reference to an array.
                        other => Type {
                            kind: TypeKind::Ref {
                                inner: bump.alloc_value_immutable(Type {
                                    kind: other,
                                    nullable: false,
                                    span: bracket_span,
                                }),
                                ref_kind: RefKind::Shared,
                                provenance,
                            },
                            nullable,
                            span: start,
                        },
                    });
                } else {
                    let ref_kind = if cursor.consume(TokenKind::Mut) {
                        RefKind::Unique
                    } else if cursor.consume(TokenKind::Alias) {
                        RefKind::Alias
                    } else {
                        RefKind::Shared
                    };

                    let dyn_span = cursor.peek_token().span;
                    let is_dyn = cursor.consume(TokenKind::Dyn);

                    if is_dyn {
                        let mut bounds = Vec::new();
                        bounds.push(Self::parse_core_type_impl(
                            bump,
                            string_pool,
                            cursor,
                            pending,
                            binders,
                        )?);
                        while cursor.consume(TokenKind::Add) {
                            bounds.push(Self::parse_core_type_impl(
                                bump,
                                string_pool,
                                cursor,
                                pending,
                                binders,
                            )?);
                        }
                        return Ok(Type {
                            kind: TypeKind::Ref {
                                inner: bump.alloc_value(Type {
                                    kind: TypeKind::Dyn {
                                        bounds: bump.alloc_slice(&bounds),
                                    },
                                    nullable: false,
                                    span: dyn_span,
                                }),
                                ref_kind: RefKind::Shared,
                                provenance,
                            },
                            nullable: false,
                            span: start,
                        });
                    }

                    let inner =
                        Self::parse_core_type_impl(bump, string_pool, cursor, pending, binders)?;

                    return Ok(Type {
                        kind: TypeKind::Ref {
                            inner: bump.alloc_value_immutable(inner),
                            ref_kind,
                            provenance,
                        },
                        nullable,
                        span: start,
                    });
                }
            }
            TokenKind::BitXor => {
                cursor.advance();

                let allocator = Self::parse_optional_provenance_impl(bump, cursor)?;

                if cursor.peek() == TokenKind::LBracket {
                    let bracket_span = cursor.peek_token().span;
                    let bracket = Self::parse_bracket_type_kind_impl(
                        bump,
                        string_pool,
                        cursor,
                        pending,
                        binders,
                    )?;

                    let kind = match bracket {
                        TypeKind::Slice { inner } => TypeKind::OwnedPointer {
                            inner: bump.alloc_value_immutable(Type {
                                kind: TypeKind::Slice { inner },
                                nullable: false,
                                span: bracket_span,
                            }),
                            allocator,
                        },

                        TypeKind::UnsafePointer { .. } => {
                            todo!("Handle error when ^ and [*] are mixed together.")
                        }

                        other => other,
                    };

                    return Ok(Type {
                        kind,
                        nullable,
                        span: start,
                    });
                }

                let inner =
                    Self::parse_core_type_impl(bump, string_pool, cursor, pending, binders)?;

                return Ok(Type {
                    kind: TypeKind::OwnedPointer {
                        inner: bump.alloc_value_immutable(inner),
                        allocator,
                    },
                    nullable,
                    span: start,
                });
            }
            _ => {}
        }

        let is_dyn = cursor.consume(TokenKind::Dyn);

        if is_dyn {
            let mut bounds = Vec::new();

            bounds.push(Self::parse_core_type_impl(
                bump,
                string_pool,
                cursor,
                pending,
                binders,
            )?);

            while cursor.consume(TokenKind::Add) {
                bounds.push(Self::parse_core_type_impl(
                    bump,
                    string_pool,
                    cursor,
                    pending,
                    binders,
                )?);
            }

            return Ok(Type {
                kind: TypeKind::Dyn {
                    bounds: bump.alloc_slice(&bounds),
                },
                nullable: false,
                span: start,
            });
        }

        let mut ty = Self::parse_core_type_impl(bump, string_pool, cursor, pending, binders)?;

        ty.nullable = nullable;

        Ok(ty)
    }

    /// Assumes `[` has already been consumed. Parses `]inner`, `N]inner`, or `*]mut/const inner`.
    fn parse_bracket_type_kind_inner_impl(
        bump: &'bump GrowableAtomicBump<'bump>,
        string_pool: &Arc<StringPool>,
        cursor: &mut Cursor<'a>,
        pending: &mut u8,
        binders: &mut Option<BinderCtx<'a, 'bump>>,
    ) -> Result<TypeKind<'a, 'bump>, DiagnosticError<'a>> {
        let token = cursor.peek_token();

        if token.kind == TokenKind::RBracket {
            cursor.advance();
            let inner = Self::parse_type_impl(bump, string_pool, cursor, pending)?;
            let inner_ref = bump.alloc_value(inner);
            Ok(TypeKind::Slice { inner: inner_ref })
        } else if token.kind != TokenKind::Mul {
            let length = Self::parse_array_length_impl(bump, string_pool, cursor)?;
            cursor.expect(TokenKind::RBracket)?;

            let inner = Self::parse_core_type_impl(bump, string_pool, cursor, pending, binders)?;
            let inner_ref = bump.alloc_value(inner);
            Ok(TypeKind::Array {
                inner: inner_ref,
                length,
            })
        } else {
            cursor.advance(); // consume *
            cursor.expect(TokenKind::RBracket)?;

            let mutability_token = cursor.expect_or(TokenKind::Mut, TokenKind::Const)?;
            let mutability_state = match mutability_token.kind {
                TokenKind::Mut => MutabilityState::Mut,
                _ => MutabilityState::Const,
            };

            let inner = Self::parse_core_type_impl(bump, string_pool, cursor, pending, binders)?;
            let inner_ref = bump.alloc_value(inner);
            Ok(TypeKind::UnsafePointer {
                inner: inner_ref,
                mutability_state,
            })
        }
    }

    fn parse_min_provenance_bound_impl(
        bump: &'bump GrowableAtomicBump<'bump>,
        cursor: &mut Cursor<'a>,
    ) -> Result<Option<ProvenanceAnnotation<'bump>>, DiagnosticError<'a>> {
        if cursor.peek() != TokenKind::BitAnd {
            return Ok(None);
        }
        let save = cursor.pos();
        cursor.advance();

        let ends_bound = |c: &Cursor<'a>| {
            matches!(
                c.peek(),
                TokenKind::Add
                    | TokenKind::Comma
                    | TokenKind::Gt
                    | TokenKind::Shr
                    | TokenKind::UnsignedShr
                    | TokenKind::Assign
            )
        };

        let parsed = match cursor.peek() {
            TokenKind::Static => {
                cursor.advance();
                Some(ProvenanceAnnotation {
                    root: ProvenanceRoot::Static,
                    path: &[],
                })
            }
            TokenKind::This => {
                cursor.advance();
                if cursor.consume(TokenKind::Dot) {
                    let (field, _) = cursor.expect_ident()?;
                    Some(ProvenanceAnnotation {
                        root: ProvenanceRoot::ThisRoot,
                        path: bump.alloc_slice(&[ProvenancePathSegment::Field(field)]),
                    })
                } else {
                    Some(ProvenanceAnnotation {
                        root: ProvenanceRoot::ThisRoot,
                        path: &[],
                    })
                }
            }
            TokenKind::Ident => {
                let (name, _) = cursor.expect_ident()?;
                Some(ProvenanceAnnotation {
                    root: ProvenanceRoot::Var(name),
                    path: &[],
                })
            }
            _ => None,
        };

        match parsed {
            Some(p) if ends_bound(cursor) => Ok(Some(p)),
            _ => {
                cursor.reset(save);
                Ok(None)
            }
        }
    }

    fn parse_optional_provenance_impl(
        bump: &'bump GrowableAtomicBump<'bump>,
        cursor: &mut Cursor<'a>,
    ) -> Result<Option<ProvenanceAnnotation<'bump>>, DiagnosticError<'a>> {
        // &static Player: the referent lives forever.
        if cursor.peek() == TokenKind::Static {
            let save = cursor.pos();
            cursor.advance();
            if Self::starts_type_impl(cursor)
                || matches!(
                    cursor.peek(),
                    TokenKind::Mut | TokenKind::Alias | TokenKind::Dyn
                )
            {
                return Ok(Some(ProvenanceAnnotation {
                    root: ProvenanceRoot::Static,
                    path: &[],
                }));
            }
            cursor.reset(save);
            return Ok(None);
        }

        // &this Player / &this.world Player
        if cursor.peek() == TokenKind::Ident {
            let save = cursor.pos();
            let (name, _) = cursor.expect_ident()?;
            if name.as_str() != "This" && Self::starts_type_impl(cursor) {
                return Ok(Some(ProvenanceAnnotation {
                    root: ProvenanceRoot::Var(name),
                    path: &[],
                }));
            }
            cursor.reset(save);
        }

        if cursor.peek() == TokenKind::This {
            let save = cursor.pos();
            cursor.advance();

            if cursor.consume(TokenKind::Dot) {
                let (field, _) = cursor.expect_ident()?;
                if Self::starts_type_impl(cursor) {
                    let path = bump.alloc_slice(&[ProvenancePathSegment::Field(field)]);
                    return Ok(Some(ProvenanceAnnotation {
                        root: ProvenanceRoot::ThisRoot,
                        path,
                    }));
                }
            } else if Self::starts_type_impl(cursor) {
                return Ok(Some(ProvenanceAnnotation {
                    root: ProvenanceRoot::ThisRoot,
                    path: &[],
                }));
            }

            cursor.reset(save); // wasn't provenance, e.g. bare `&this` as a type
            return Ok(None);
        }

        // &world Player
        if cursor.peek() == TokenKind::Ident {
            let save = cursor.pos();
            let (name, _) = cursor.expect_ident()?;
            if Self::starts_type_impl(cursor) {
                return Ok(Some(ProvenanceAnnotation {
                    root: ProvenanceRoot::Var(name),
                    path: &[],
                }));
            }
            cursor.reset(save);
        }

        Ok(None)
    }

    fn starts_type_impl(cursor: &Cursor<'a>) -> bool {
        matches!(
            cursor.peek(),
            TokenKind::Ident | TokenKind::This | TokenKind::LBracket
        ) || cursor.peek().is_primitive_type()
    }

    /// Consumes `[` itself, then delegates. Use this when `[` hasn't been consumed yet.
    fn parse_bracket_type_kind_impl(
        bump: &'bump GrowableAtomicBump<'bump>,
        string_pool: &Arc<StringPool>,
        cursor: &mut Cursor<'a>,
        pending: &mut u8,
        binders: &mut Option<BinderCtx<'a, 'bump>>,
    ) -> Result<TypeKind<'a, 'bump>, DiagnosticError<'a>> {
        cursor.expect(TokenKind::LBracket)?;
        Self::parse_bracket_type_kind_inner_impl(bump, string_pool, cursor, pending, binders)
    }

    fn parse_array_length_impl(
        bump: &'bump GrowableAtomicBump<'bump>,
        string_pool: &Arc<StringPool>,
        cursor: &mut Cursor<'a>,
    ) -> Result<&'bump Expr<'a, 'bump>, DiagnosticError<'a>> {
        let mut sub = DescentParser {
            cursor: cursor.clone(),
            bump,
            string_pool: string_pool.clone(),
            diag: ParserDiagnosticsContext::new(false),
            pending_attrs: &[],
            pending_close_angle: 0,
            binder_ctx: None,
            config: Arc::default(),
        };
        let length = sub.parse_expr_inner(0, false)?;
        cursor.reset(sub.cursor.pos());
        Ok(bump.alloc_value_immutable(length))
    }

    fn parse_anon_enum_type_impl(
        bump: &'bump GrowableAtomicBump<'bump>,
        string_pool: &Arc<StringPool>,
        cursor: &mut Cursor<'a>,
    ) -> Result<TypeKind<'a, 'bump>, DiagnosticError<'a>> {
        cursor.expect(TokenKind::LBrace)?;

        let mut variants = Vec::new();
        while cursor.peek() != TokenKind::RBrace && cursor.peek() != TokenKind::EOF {
            let (name, span) = cursor.expect_ident()?;

            let fields: &'bump [Field<'a, 'bump>] = match cursor.peek() {
                TokenKind::LParen => {
                    return Err(DiagnosticError::new(
                        ParseErrorKind::UnexpectedToken {
                            expected: TokenKind::LBrace,
                            found: TokenKind::LParen,
                        },
                        cursor.peek_token().span,
                    )
                    .with_note(
                        "Zeta enum variants don't support tuple syntax `Name(Type)`. \
                         Use named fields instead: `Name { field: Type }`.",
                    ));
                }
                TokenKind::LBrace => {
                    cursor.advance();
                    let mut fields = Vec::new();
                    while cursor.peek() != TokenKind::RBrace && cursor.peek() != TokenKind::EOF {
                        let visibility = match token_to_visibility(cursor.peek()) {
                            Some(vis) => {
                                cursor.advance();
                                vis
                            }
                            None => Visibility::Public,
                        };
                        let manual = cursor.consume(TokenKind::Manual);
                        let (field_name, field_span) = cursor.expect_ident()?;
                        cursor.expect(TokenKind::Colon)?;
                        let mut inner_pending = 0u8;
                        let field_type =
                            Self::parse_type_impl(bump, string_pool, cursor, &mut inner_pending)?;
                        fields.push(Field {
                            name: field_name,
                            field_type,
                            visibility,
                            span: field_span,
                            manual,
                        });
                        if !cursor.consume(TokenKind::Comma) {
                            break;
                        }
                    }
                    cursor.expect(TokenKind::RBrace)?;
                    bump.alloc_slice(&fields)
                }
                _ => &[],
            };

            variants.push(EnumVariant { name, fields, span });

            if !cursor.consume(TokenKind::Comma) {
                break;
            }
        }
        cursor.expect(TokenKind::RBrace)?;

        Ok(TypeKind::AnonEnum {
            variants: bump.alloc_slice(&variants),
        })
    }

    fn parse_variant_union_impl(
        bump: &'bump GrowableAtomicBump<'bump>,
        string_pool: &Arc<StringPool>,
        cursor: &mut Cursor<'a>,
        pending: &mut u8,
        first: Type<'a, 'bump>,
    ) -> Result<TypeKind<'a, 'bump>, DiagnosticError<'a>> {
        let mut members = vec![first];
        while cursor.consume(TokenKind::OrOr) {
            members.push(Self::parse_type_impl(bump, string_pool, cursor, pending)?);
        }
        cursor.expect(TokenKind::RParen)?;

        let mut variants = Vec::with_capacity(members.len());
        for member in members {
            match member.kind {
                TypeKind::Struct {
                    name,
                    path,
                    generics,
                } if path.is_empty() && generics.is_empty() && !member.nullable => {
                    variants.push(EnumVariant {
                        name,
                        fields: &[],
                        span: member.span,
                    });
                }
                _ => {
                    return Err(DiagnosticError::new(
                        ParseErrorKind::UnexpectedToken {
                            expected: TokenKind::Ident,
                            found: TokenKind::OrOr,
                        },
                        member.span,
                    )
                    .with_note(
                        "`(A || B)` is shorthand for `enum { A, B }`, so each member must be a \
                         plain variant name.",
                    ));
                }
            }
        }

        Ok(TypeKind::AnonEnum {
            variants: bump.alloc_slice(&variants),
        })
    }

    fn parse_anon_struct_type_impl(
        bump: &'bump GrowableAtomicBump<'bump>,
        string_pool: &Arc<StringPool>,
        cursor: &mut Cursor<'a>,
    ) -> Result<TypeKind<'a, 'bump>, DiagnosticError<'a>> {
        cursor.expect(TokenKind::LBrace)?;

        let mut fields = Vec::new();
        while cursor.peek() != TokenKind::RBrace && cursor.peek() != TokenKind::EOF {
            let visibility = match token_to_visibility(cursor.peek()) {
                Some(vis) => {
                    cursor.advance();
                    vis
                }
                None => Visibility::Private,
            };
            let manual = cursor.consume(TokenKind::Manual);
            let (name, span) = cursor.expect_ident()?;
            cursor.expect(TokenKind::Colon)?;

            // Field types get their own `>>` bookkeeping, the struct body is a fresh scope.
            let mut inner_pending = 0u8;
            let field_type = Self::parse_type_impl(bump, string_pool, cursor, &mut inner_pending)?;

            if cursor.peek() == TokenKind::Dot {
                return Err(DiagnosticError::unsupported_disjoint_borrow(
                    cursor.peek_token().span,
                ));
            }

            fields.push(Field {
                name,
                field_type,
                visibility,
                span,
                manual,
            });

            if !cursor.consume(TokenKind::Comma) {
                break;
            }
        }
        cursor.expect(TokenKind::RBrace)?;

        Ok(TypeKind::AnonStruct {
            fields: bump.alloc_slice(&fields),
        })
    }

    fn parse_core_type_impl(
        bump: &'bump GrowableAtomicBump<'bump>,
        string_pool: &Arc<StringPool>,
        cursor: &mut Cursor<'a>,
        pending: &mut u8,
        binders: &mut Option<BinderCtx<'a, 'bump>>,
    ) -> Result<Type<'a, 'bump>, DiagnosticError<'a>> {
        let tok = cursor.bump();
        // Span of the first token of this type (identifier, keyword, `func`, `[`, ...).
        let sp = tok.span;

        let kind = match tok.kind {
            TokenKind::U8 => return Ok(Type::u8(sp)),
            TokenKind::U16 => return Ok(Type::u16(sp)),
            TokenKind::U32 => return Ok(Type::u32(sp)),
            TokenKind::U64 => return Ok(Type::u64(sp)),
            TokenKind::U128 => return Ok(Type::u128(sp)),
            TokenKind::I8 => return Ok(Type::i8(sp)),
            TokenKind::I16 => return Ok(Type::i16(sp)),
            TokenKind::I32 => return Ok(Type::i32(sp)),
            TokenKind::I64 => return Ok(Type::i64(sp)),
            TokenKind::I128 => return Ok(Type::i128(sp)),
            TokenKind::Usize => return Ok(Type::usize(sp)),
            TokenKind::Isize => return Ok(Type::isize(sp)),
            TokenKind::F32 => return Ok(Type::f32(sp)),
            TokenKind::F64 => return Ok(Type::f64(sp)),
            TokenKind::Boolean => return Ok(Type::boolean(sp)),
            TokenKind::CharLiteral => return Ok(Type::char(sp)),
            TokenKind::Str => return Ok(Type::string(sp)),
            TokenKind::Void => return Ok(Type::void(sp)),
            TokenKind::Never => return Ok(Type::never(sp)),

            TokenKind::Underscore => return Ok(Type::infer(sp)),

            TokenKind::Type => TypeKind::Type,

            TokenKind::Struct => Self::parse_anon_struct_type_impl(bump, string_pool, cursor)?,

            TokenKind::Enum => Self::parse_anon_enum_type_impl(bump, string_pool, cursor)?,

            TokenKind::LBracket => Self::parse_bracket_type_kind_inner_impl(
                bump,
                string_pool,
                cursor,
                pending,
                binders,
            )?,

            TokenKind::Mul => {
                let mutability_token = cursor.expect_or(TokenKind::Mut, TokenKind::Const)?;
                let mutability_state = match mutability_token.kind {
                    TokenKind::Mut => MutabilityState::Mut,
                    // I wish rust knew that only Mut and Const is possible here :(
                    _ => MutabilityState::Const,
                };
                let inner = Self::parse_type_impl(bump, string_pool, cursor, pending)?;
                let inner_ref = bump.alloc_value(inner);
                TypeKind::SafePointer {
                    inner: inner_ref,
                    mutability_state,
                }
            }

            TokenKind::BitXor => {
                let allocator = Self::parse_optional_provenance_impl(bump, cursor)?;
                let inner = Self::parse_type_impl(bump, string_pool, cursor, pending)?;
                let inner_ref = bump.alloc_value(inner);
                TypeKind::OwnedPointer {
                    inner: inner_ref,
                    allocator,
                }
            }

            // Lambda type: spanned at the `func` keyword (`sp`).
            TokenKind::Func => {
                cursor.expect(TokenKind::LParen)?;
                let mut params: Vec<Type<'a, 'bump>> = Vec::new();
                while cursor.peek() != TokenKind::RParen {
                    // Named parameters are allowed for readability/documentation,
                    // e.g. `func(arg: [*]mut void): void`, they serve no other purpose.
                    if cursor.peek() == TokenKind::Ident
                        && cursor.peek_n_kind(1) == TokenKind::Colon
                    {
                        cursor.advance(); // consume the parameter name
                        cursor.advance(); // consume ':'
                    }
                    params.push(Self::parse_type_impl(bump, string_pool, cursor, pending)?);
                    if cursor.peek() == TokenKind::Comma {
                        cursor.advance();
                    }
                }
                cursor.expect(TokenKind::RParen)?;

                let return_type = if cursor.peek() == TokenKind::Colon {
                    cursor.advance();
                    Self::parse_type_impl(bump, string_pool, cursor, pending)?
                } else {
                    Type::void(sp)
                };

                let params_bump = bump.alloc_slice(&params);
                let ret_ref = bump.alloc_value(return_type);
                TypeKind::Lambda {
                    params: params_bump,
                    return_type: ret_ref,
                }
            }

            TokenKind::LParen => {
                let mut types = Vec::new();
                let mut trailing_comma = false;
                if cursor.peek() != TokenKind::RParen {
                    loop {
                        types.push(Self::parse_type_impl(bump, string_pool, cursor, pending)?);
                        if types.len() == 1 && cursor.peek() == TokenKind::OrOr {
                            let first = types.pop().unwrap();
                            let kind = Self::parse_variant_union_impl(
                                bump,
                                string_pool,
                                cursor,
                                pending,
                                first,
                            )?;
                            return Ok(Type {
                                kind,
                                nullable: false,
                                span: sp,
                            });
                        }
                        #[allow(unused_assignments)]
                        if cursor.peek() == TokenKind::Comma {
                            cursor.advance();
                            trailing_comma = true;
                        } else {
                            trailing_comma = false;
                            break;
                        }
                    }
                }
                cursor.expect(TokenKind::RParen)?;
                if types.len() == 1 && !trailing_comma {
                    // `(T)` is plain grouping: keep T's own span.
                    return Ok(types.pop().unwrap());
                }
                TypeKind::Tuple {
                    values: bump.alloc_slice(&types),
                }
            }

            TokenKind::Ident => {
                let mut name = tok
                    .text
                    .ok_or_else(|| DiagnosticError::new(ParseErrorKind::EmptyIdent, tok.span))?;

                let mut path = Vec::new();

                while cursor.peek() == TokenKind::ColonColon && !at_decl_sep(cursor.pos()) {
                    cursor.advance(); // ::

                    path.push(name);

                    let tok = cursor.expect(TokenKind::Ident)?;
                    name = tok.text.ok_or_else(|| {
                        DiagnosticError::new(ParseErrorKind::EmptyIdent, tok.span)
                    })?;
                }

                if cursor.peek() == TokenKind::Dot {
                    cursor.advance();

                    let tok = cursor.expect(TokenKind::Ident)?;
                    name = tok.text.ok_or_else(|| {
                        DiagnosticError::new(ParseErrorKind::EmptyIdent, tok.span)
                    })?;
                }

                let path = bump.alloc_slice(&path);

                if path.is_empty() && name.as_str() == "This" {
                    return Ok(Type::this(sp));
                }

                match name.as_str() {
                    "void" => return Ok(Type::void(sp)),
                    "bool" => return Ok(Type::boolean(sp)),
                    "str" => return Ok(Type::string(sp)),
                    "char" => return Ok(Type::char(sp)),
                    "u8" => return Ok(Type::u8(sp)),
                    "u16" => return Ok(Type::u16(sp)),
                    "u32" => return Ok(Type::u32(sp)),
                    "u64" => return Ok(Type::u64(sp)),
                    "u128" => return Ok(Type::u128(sp)),
                    "i8" => return Ok(Type::i8(sp)),
                    "i16" => return Ok(Type::i16(sp)),
                    "i32" => return Ok(Type::i32(sp)),
                    "i64" => return Ok(Type::i64(sp)),
                    "i128" => return Ok(Type::i128(sp)),
                    "f32" => return Ok(Type::f32(sp)),
                    "f64" => return Ok(Type::f64(sp)),
                    "never" => return Ok(Type::never(sp)),
                    "This" => return Ok(Type::this(sp)),
                    _ => {}
                }

                let generics = if cursor.peek() == TokenKind::Lt {
                    cursor.advance();
                    let mut args: Vec<Type<'a, 'bump>> = Vec::new();
                    let mut idx = 0usize;
                    loop {
                        if let Some(c) = binders.as_mut() {
                            c.path.push(idx);
                        }
                        let bound = Self::try_binder_in(bump, cursor, binders);
                        let arg = match bound {
                            Ok(()) => {
                                Self::parse_type_in(bump, string_pool, cursor, pending, binders)
                            }
                            Err(e) => Err(e),
                        };
                        if let Some(c) = binders.as_mut() {
                            c.path.pop();
                        }
                        args.push(arg?);
                        idx += 1;

                        if *pending > 0 {
                            *pending -= 1;
                            break;
                        }
                        if cursor.peek() == TokenKind::Comma {
                            cursor.advance();
                            continue;
                        }
                        if Self::try_consume_close_angle(cursor, pending) {
                            break;
                        }
                        let t = cursor.peek_token();
                        return Err(DiagnosticError::new(
                            ParseErrorKind::UnexpectedToken {
                                expected: TokenKind::Gt,
                                found: t.kind,
                            },
                            t.span,
                        ));
                    }
                    bump.alloc_slice(&args)
                } else {
                    bump.alloc_slice(&[])
                };

                TypeKind::Struct {
                    name,
                    path,
                    generics,
                }
            }

            _ => {
                return Err(DiagnosticError::new(
                    ParseErrorKind::UnexpectedToken {
                        expected: TokenKind::Ident,
                        found: tok.kind,
                    },
                    tok.span,
                ));
            }
        };

        Ok(Type {
            kind,
            nullable: false,
            span: sp,
        })
    }

    pub fn parse_match_arms(
        &mut self,
    ) -> Result<&'bump [MatchArm<'a, 'bump>], DiagnosticError<'a>> {
        let mut arms = Vec::new();

        while self.cursor.peek() != TokenKind::RBrace && self.cursor.peek() != TokenKind::EOF {
            match self.parse_match_arm() {
                Ok(arm) => arms.push(arm),
                Err(e) => {
                    self.diag.record(e);
                    let stop = self.recover_to_arm_boundary();
                    if stop == TokenKind::RBrace || stop == TokenKind::EOF {
                        break;
                    }
                }
            }
        }

        self.cursor.expect(TokenKind::RBrace)?;
        Ok(self.bump.alloc_slice(&arms))
    }

    pub fn parse_impl_target(&mut self) -> Result<Type<'a, 'bump>, DiagnosticError<'a>> {
        if self.cursor.peek() == TokenKind::LBracket {
            let checkpoint = self.cursor.pos();
            let bracket_span = self.cursor.peek_token().span;
            self.cursor.advance(); // consume `[`
            if self.cursor.peek() == TokenKind::RBracket {
                self.cursor.advance(); // consume `]`
                match self.cursor.peek() {
                    TokenKind::By | TokenKind::LBrace => {
                        return Ok(Type {
                            kind: TypeKind::AnySlice,
                            nullable: false,
                            span: bracket_span,
                        });
                    }
                    _ => {}
                }
            }
            self.cursor.reset(checkpoint);
        }
        self.parse_type()
    }

    /// Parses one `case pattern [if guard] -> body` arm, with targeted
    /// diagnostics for the two mistakes in your example: a bare pattern
    /// with no `case`, and `=>` instead of `->`.
    fn parse_match_arm(&mut self) -> Result<MatchArm<'a, 'bump>, DiagnosticError<'a>> {
        if self.cursor.peek() != TokenKind::Case {
            let span = self.cursor.peek_token().span;
            if self.looks_like_headless_arm() {
                return Err(DiagnosticError::new(
                    ParseErrorKind::MatchArmMissingCase {
                        found: self.cursor.peek(),
                    },
                    span,
                ));
            }
            return Err(DiagnosticError::new(
                ParseErrorKind::UnexpectedToken {
                    expected: TokenKind::Case,
                    found: self.cursor.peek(),
                },
                span,
            ));
        }

        let case_token = self.cursor.expect(TokenKind::Case)?;
        let pattern = self.parse_pattern()?;

        let guard = if self.cursor.consume(TokenKind::If) {
            let guard_expr = self.parse_expr(0)?;
            Some(self.bump.alloc_value_immutable(guard_expr))
        } else {
            None
        };

        if self.cursor.peek() == TokenKind::FatArrow {
            let span = self.cursor.peek_token().span;
            return Err(DiagnosticError::new(
                ParseErrorKind::MatchArmWrongArrow,
                span,
            ));
        }
        self.cursor.expect(TokenKind::Arrow)?;

        let block = if self.cursor.peek() == TokenKind::LBrace {
            self.parse_block()?
        } else {
            let span = self.cursor.peek_token().span;
            let stmt = match self.cursor.peek() {
                TokenKind::Return => self.parse_return_stmt()?,
                TokenKind::Break => self.parse_break_stmt()?,
                TokenKind::Continue => self.parse_continue_stmt()?,
                _ => self.parse_expr_stmt()?,
            };
            let stmt_ref = self.bump.alloc_value_immutable(stmt);
            Block {
                block: self.bump.alloc_slice(&[*stmt_ref]),
                span,
            }
        };

        self.cursor.consume(TokenKind::Comma);

        Ok(MatchArm {
            pattern,
            guard,
            block: self.bump.alloc_value_immutable(block),
            span: case_token.span,
        })
    }

    /// Skips tokens, tracking paren/bracket nesting, until a top-level
    /// comma (consumed) or the match's closing `}` (not consumed).
    fn recover_to_arm_boundary(&mut self) -> TokenKind {
        let mut depth = 0i32;
        loop {
            match self.cursor.peek() {
                TokenKind::EOF => return TokenKind::EOF,
                TokenKind::RBrace if depth == 0 => return TokenKind::RBrace,
                TokenKind::Comma if depth == 0 => {
                    self.cursor.advance();
                    return TokenKind::Comma;
                }
                TokenKind::LParen | TokenKind::LBracket => {
                    depth += 1;
                    self.cursor.advance();
                }
                TokenKind::RParen | TokenKind::RBracket => {
                    depth -= 1;
                    self.cursor.advance();
                }
                _ => {
                    self.cursor.advance();
                }
            }
        }
    }

    fn looks_like_headless_arm(&mut self) -> bool {
        if !matches!(
            self.cursor.peek(),
            TokenKind::Ident
                | TokenKind::Underscore
                | TokenKind::Number
                | TokenKind::String
                | TokenKind::BooleanTrue
                | TokenKind::BooleanFalse
                | TokenKind::LParen
                | TokenKind::LBracket
        ) {
            return false;
        }

        let mut cursor = self.cursor.clone();
        let mut depth = 0i32;
        loop {
            match cursor.peek() {
                TokenKind::EOF => return false,
                TokenKind::LParen | TokenKind::LBracket => {
                    depth += 1;
                    cursor.advance();
                }
                TokenKind::RParen | TokenKind::RBracket => {
                    depth -= 1;
                    cursor.advance();
                }
                TokenKind::Comma if depth == 0 => return false,
                TokenKind::RBrace if depth == 0 => return false,
                TokenKind::Arrow | TokenKind::FatArrow if depth == 0 => return true,
                _ => {
                    cursor.advance();
                }
            }
        }
    }
}
