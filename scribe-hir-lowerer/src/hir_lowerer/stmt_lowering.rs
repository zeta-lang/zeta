use super::context::HirLowerer;
use ir::ast::{self, Block, ElseIfBranch, ErrorHandlerPattern, LetStmt, MatchArm, Stmt, Type};
use ir::hir::{
    HirErrorHandlerBranch, HirErrorHandlerPattern, HirExpr, HirMatchArm, HirStmt, HirTypeKind,
    StrId,
};

impl<'a, 'bump> HirLowerer<'a, 'bump> {
    pub(super) fn lower_stmt(&self, stmt: Stmt<'a, 'bump>) -> HirStmt<'a, 'bump> {
        match stmt {
            Stmt::Let(l) => self.lower_let_stmt(l),
            Stmt::Return(r) => HirStmt::Return(
                r.value
                    .map(|v| self.ctx.bump.alloc_value_immutable(self.lower_expr(v))),
                r.span,
            ),
            Stmt::ExprStmt(e) => {
                HirStmt::Expr(self.ctx.bump.alloc_value_immutable(self.lower_expr(e.expr)))
            }
            Stmt::If(i) => self.lower_if_stmt(*i),

            Stmt::While(while_stmt) => {
                let body_vec: Vec<HirStmt<'a, 'bump>> = while_stmt
                    .block
                    .into_iter()
                    .map(|s| self.lower_stmt(*s))
                    .collect();
                let body = self.ctx.bump.alloc_value_immutable(HirStmt::Block {
                    body: self.ctx.bump.alloc_slice(&body_vec),
                    span: while_stmt.block.span,
                });
                HirStmt::While {
                    cond: self
                        .ctx
                        .bump
                        .alloc_value_immutable(self.lower_expr(&while_stmt.condition)),
                    body,
                }
            }

            Stmt::For(for_stmt) => {
                let body_vec: Vec<HirStmt<'a, 'bump>> = for_stmt
                    .block
                    .into_iter()
                    .map(|s| self.lower_stmt(*s))
                    .collect();
                let body = self.ctx.bump.alloc_value_immutable(HirStmt::Block {
                    body: self.ctx.bump.alloc_slice(&body_vec),
                    span: for_stmt.block.span,
                });

                match &for_stmt.kind {
                    ir::ast::ForKind::CStyle {
                        let_stmt,
                        condition,
                        increment,
                    } => HirStmt::For {
                        init: let_stmt.map(|s| {
                            let stmt = self.lower_stmt(Stmt::Let(s));
                            self.ctx.bump.alloc_value_immutable(stmt)
                        }),
                        condition: condition
                            .map(|e| self.ctx.bump.alloc_value_immutable(self.lower_expr(&e))),
                        increment: increment
                            .map(|e| self.ctx.bump.alloc_value_immutable(self.lower_expr(&e))),
                        body,
                    },
                    ast::ForKind::RangeBased {
                        variable: _,
                        iterable: _,
                    } => {
                        // `iterable` MUST implement Iterable
                        // Convert for...in to `iter := elements.iter(); while (element := iter.next()) {}`
                        // For now, just create a simple for loop
                        // TODO: implement properly
                        HirStmt::For {
                            init: None,
                            condition: None,
                            increment: None,
                            body,
                        }
                    }
                }
            }

            Stmt::Match(match_stmt) => {
                let arms_vec: Vec<HirMatchArm<'a, 'bump>> =
                    <&[MatchArm]>::into_iter(match_stmt.arms)
                        .map(|a| {
                            let body_vec: Vec<HirStmt<'a, 'bump>> =
                                a.block.into_iter().map(|s| self.lower_stmt(*s)).collect();
                            let body = self.ctx.bump.alloc_value_immutable(HirStmt::Block {
                                body: self.ctx.bump.alloc_slice(&body_vec),
                                span: a.block.span,
                            });
                            HirMatchArm {
                                pattern: self.lower_pattern(&a.pattern),
                                guard: a.guard.map(|guard| {
                                    self.ctx.bump.alloc_value_immutable(self.lower_expr(guard))
                                }),
                                body,
                            }
                        })
                        .collect();
                let arms = self.ctx.bump.alloc_slice(&arms_vec);

                HirStmt::Match {
                    expr: self
                        .ctx
                        .bump
                        .alloc_value_immutable(self.lower_expr(&match_stmt.expr)),
                    arms,
                    span: match_stmt.span,
                }
            }

            Stmt::Break(expr, span) => HirStmt::Break(
                expr.map(|expr| self.ctx.bump.alloc_value_immutable(self.lower_expr(expr))),
                span,
            ),
            Stmt::Continue(span) => HirStmt::Continue(span),
            Stmt::Block(block) => {
                let body_vec: Vec<HirStmt<'a, 'bump>> =
                    block.into_iter().map(|s| self.lower_stmt(*s)).collect();
                let body = self.ctx.bump.alloc_slice(&body_vec);
                HirStmt::Block {
                    body,
                    span: block.span,
                }
            }

            Stmt::FuncDecl(a) => {
                panic!(
                    "Declaration statements should not appear in function bodies at {}",
                    a.span
                );
            }

            Stmt::StructDecl(a) => {
                panic!(
                    "Declaration statements should not appear in function bodies at {}",
                    a.span
                );
            }

            Stmt::InterfaceDecl(a) => {
                panic!(
                    "Declaration statements should not appear in function bodies at {}",
                    a.span
                );
            }

            Stmt::ImplDecl(a) => {
                panic!(
                    "Declaration statements should not appear in function bodies at {}",
                    a.span
                );
            }

            Stmt::EnumDecl(a) => {
                panic!(
                    "Declaration statements should not appear in function bodies at {}",
                    a.span
                );
            }

            Stmt::TypeAliasDecl(a) => {
                panic!(
                    "Declaration statements should not appear in function bodies at {}",
                    a.span
                );
            }

            Stmt::Import(import_stmt) => {
                // Import statements are handled at module level for dependency tracking
                // Return a no-op statement here
                HirStmt::Block {
                    body: &[],
                    span: import_stmt.span,
                }
            }

            Stmt::Package(package_stmt) => {
                // Package statements are handled at module level for dependency tracking
                // Return a no-op statement here
                HirStmt::Block {
                    body: &[],
                    span: package_stmt.span,
                }
            }

            Stmt::Const(const_stmt) => HirStmt::Const(
                self.ctx
                    .bump
                    .alloc_value_immutable(self.lower_const_stmt(*const_stmt)),
            ),

            Stmt::UnsafeBlock(unsafe_block) => {
                let body_vec: Vec<HirStmt<'a, 'bump>> = unsafe_block
                    .block
                    .into_iter()
                    .map(|s| self.lower_stmt(*s))
                    .collect();
                let body = self.ctx.bump.alloc_slice(&body_vec);
                HirStmt::UnsafeBlock {
                    body: self.ctx.bump.alloc_value_immutable(HirStmt::Block {
                        body,
                        span: unsafe_block.span,
                    }),
                }
            }

            Stmt::Defer(defer_stmt) => {
                use ir::ast::DeferAction;
                let hir_body = match &defer_stmt.action {
                    DeferAction::Block(block) => {
                        let body_vec: Vec<HirStmt<'a, 'bump>> =
                            block.into_iter().map(|s| self.lower_stmt(*s)).collect();
                        let body = self.ctx.bump.alloc_slice(&body_vec);
                        HirStmt::Block {
                            body,
                            span: block.span,
                        }
                    }
                    DeferAction::Stmt(stmt) => self.lower_stmt(**stmt),
                };
                HirStmt::Defer(self.ctx.bump.alloc_value_immutable(hir_body))
            }

            Stmt::Module(module_decl) => {
                let body_vec: Vec<HirStmt<'a, 'bump>> = module_decl
                    .body
                    .iter()
                    .map(|s| self.lower_stmt(*s))
                    .collect();
                let body = self.ctx.bump.alloc_slice(&body_vec);
                HirStmt::Block {
                    body,
                    span: module_decl.span,
                }
            }
            Stmt::Attributed(attributed_stmt) => self.lower_stmt(attributed_stmt.inner),
            Stmt::When(..) => unreachable!(),
        }
    }

    pub(super) fn lower_if_stmt(&self, i: ast::IfStmt<'a, 'bump>) -> HirStmt<'a, 'bump> {
        let cond = self.lower_expr(&i.condition);
        let then_vec: Vec<HirStmt<'a, 'bump>> = i
            .then_branch
            .into_iter()
            .map(|s| self.lower_stmt(*s))
            .collect();
        let then_block: &[HirStmt] = self.ctx.bump.alloc_slice(&then_vec);

        let else_block = i.else_branch.map(|b| {
            let stmt = self.lower_else_branch(*b);
            self.ctx.bump.alloc_value_immutable(stmt)
        });

        HirStmt::If {
            cond,
            then_block,
            else_block,
            span: i.span,
        }
    }

    fn lower_else_branch(&self, branch: ElseIfBranch<'a, '_>) -> HirStmt<'a, 'bump> {
        match branch {
            ElseIfBranch::Else(else_block) => {
                let body_vec: Vec<HirStmt<'a, 'bump>> = else_block
                    .into_iter()
                    .map(|s| self.lower_stmt(*s))
                    .collect();
                let body = self.ctx.bump.alloc_slice(&body_vec);
                HirStmt::Block {
                    body,
                    span: else_block.span,
                }
            }

            ElseIfBranch::If(else_if) => self.lower_stmt(Stmt::If(else_if)),
        }
    }

    fn lower_let_stmt(&self, l: &LetStmt<'a, 'bump>) -> HirStmt<'a, 'bump> {
        let is_infer = l.type_annotation.kind == ast::TypeKind::Infer;
        let annotated = !is_infer;
        let declared = annotated.then(|| self.lower_type(&l.type_annotation, l.span));

        // A top-level static's initializer has its own inferred entry; locals use the body's.
        let static_top = l.is_static && !self.in_body();
        if static_top {
            self.enter_addr(l.value as *const _ as usize);
        }
        let mut value = self.lower_expr(l.value);

        let from_inference = if annotated {
            None
        } else if static_top {
            self.current_entry().map(|e| e.types.ret)
        } else {
            self.inferred_local_ty(l.ident, l.span)
        }
        .and_then(|g| self.hir_type_checked(g, l.span));

        if static_top {
            self.leave_body();
        }

        let final_type = match (declared, from_inference) {
            (Some(d), _) => d,
            (None, Some(t)) => t,
            (None, None) => {
                self.ctx
                    .type_fallbacks
                    .set(self.ctx.type_fallbacks.get() + 1);
                self.infer_type(&value)
            }
        };
        if let Some(d) = declared {
            value = match value {
                HirExpr::Undefined { span, ty: t } if matches!(t.kind, HirTypeKind::Unknown) => {
                    HirExpr::Undefined { span, ty: d }
                }
                HirExpr::Uninit { span, ty: t } if matches!(t.kind, HirTypeKind::Unknown) => {
                    HirExpr::Uninit { span, ty: d }
                }
                other => other,
            }
        }

        let catch_pattern = l.catch_pattern.as_ref().map(|pat| {
            let lower_branch = |error_type: &Type<'a, 'bump>,
                                binding: Option<StrId>,
                                body: &'bump Block<'a, 'bump>| {
                let hir_error_type = self.lower_type(error_type, l.span);
                if let Some(b) = binding {
                    self.ctx
                        .variable_types
                        .borrow_mut()
                        .insert(b, hir_error_type);
                }
                let body_stmts = self.lower_block(body);
                (hir_error_type, body_stmts)
            };

            match pat {
                ErrorHandlerPattern::Single {
                    error_type,
                    binding,
                    body,
                } => {
                    let (hir_error_type, body_stmts) = lower_branch(error_type, *binding, body);
                    let HirStmt::Block { body, span: _ } = body_stmts else {
                        unreachable!()
                    };
                    HirErrorHandlerPattern::Single {
                        error_type: hir_error_type,
                        binding: *binding,
                        body,
                    }
                }
                ErrorHandlerPattern::Multiple { branches } => {
                    let lowered: Vec<_> = branches
                        .iter()
                        .map(|b| {
                            let (hir_error_type, body_stmts) =
                                lower_branch(&b.error_type, b.binding, b.body);
                            let HirStmt::Block { body, span: _ } = body_stmts else {
                                unreachable!()
                            };
                            HirErrorHandlerBranch {
                                error_type: hir_error_type,
                                binding: b.binding,
                                body,
                            }
                        })
                        .collect();
                    HirErrorHandlerPattern::Multiple {
                        branches: self.ctx.bump.alloc_slice(&lowered),
                    }
                }
            }
        });

        self.ctx
            .variable_types
            .borrow_mut()
            .insert(l.ident, final_type);

        HirStmt::Let {
            name: l.ident,
            ty: final_type,
            value,
            mutable: l.mutable,
            is_static: l.is_static,
            catch_pattern,
            span: l.span,
            manual: l.manual,
            visibility: l.visibility,
            inferred_ty: is_infer,
        }
    }
}
