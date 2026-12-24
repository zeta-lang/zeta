use ir::ast::{
    self, DeferAction, ElseIfBranch, ElseWhenBranch, ErrorHandlerPattern, ForKind, Stmt,
};

use crate::graph_type::GraphPrimitive;
use crate::infer::{GraphTypeId, Head, View};

use super::{
    BodyInfer, Expect, GraphBlock, GraphExpr, GraphStmt, Position,
    diag::DiagKind,
    env::{LangItem, ProgramBodyQueries},
    result::LocalKind,
};

impl<'e, 'a, 'bump, E: ProgramBodyQueries<'a, 'bump>> BodyInfer<'e, 'a, 'bump, E> {
    pub(super) fn check_block(
        &mut self,
        block: &'a GraphBlock<'a>,
        pos: Position,
        expect: Expect,
    ) -> GraphTypeId {
        self.push_scope();
        let mut ty = self.void();
        let last = block.block.len().saturating_sub(1);
        for (i, stmt) in block.block.iter().enumerate() {
            let stmt_pos = if i == last { pos } else { Position::Statement };
            let stmt_expect = if i == last { expect } else { None };
            ty = self.check_stmt(stmt, stmt_pos, stmt_expect);
        }
        self.pop_scope();
        if pos == Position::Statement {
            if self.infer_context.head(ty) == Head::Prim(GraphPrimitive::Never) {
                return self.never();
            }
            return self.void();
        }
        ty
    }

    fn check_stmt(
        &mut self,
        stmt: &'a GraphStmt<'a>,
        pos: Position,
        expect: Expect,
    ) -> GraphTypeId {
        match stmt {
            Stmt::Let(l) => {
                self.check_let(l);
                self.void()
            }
            Stmt::Const(c) => {
                let origin = self.origin_of(c.value);
                let declared = self.lower_type_annotation(&c.type_annotation, origin);
                let ty = self.check_binding_value(c.value, declared);
                self.declare(c.ident, c.span, ty, false, LocalKind::Let);
                self.void()
            }
            Stmt::Return(r) => {
                self.check_return(r);
                self.never()
            }
            Stmt::If(s) => {
                self.check_if(s, Position::Statement, None);
                self.void()
            }
            Stmt::When(s) => {
                self.check_when(s, Position::Statement, None);
                self.void()
            }
            Stmt::While(w) => {
                let bool_ty = self.bool_ty();
                self.check_expr_coerce(w.condition, bool_ty);
                self.check_block(w.block, Position::Statement, None);
                self.void()
            }
            Stmt::For(f) => {
                self.check_for(f);
                self.void()
            }
            Stmt::Match(m) => {
                self.check_match(m, Position::Statement, None);
                self.void()
            }
            Stmt::UnsafeBlock(b) => self.check_block(b.block, pos, expect),
            Stmt::Block(b) => self.check_block(b, pos, expect),
            Stmt::Defer(d) => {
                match &d.action {
                    DeferAction::Block(b) => {
                        self.check_block(b, Position::Statement, None);
                    }
                    DeferAction::Stmt(s) => {
                        self.check_stmt(s, Position::Statement, None);
                    }
                }
                self.void()
            }
            Stmt::ExprStmt(s) => match pos {
                Position::Value => match expect {
                    Some(t) => self.check_expr_coerce(s.expr, t),
                    None => self.check_expr(s.expr, None),
                },
                Position::Statement => {
                    let ty = self.check_expr_at(s.expr, None, Position::Statement);
                    if self.infer_context.head(ty) == Head::Prim(GraphPrimitive::Never) {
                        self.never()
                    } else {
                        self.void()
                    }
                }
            },
            Stmt::Break(value, _) => {
                if let Some(v) = value {
                    self.check_expr(v, None);
                }
                self.never()
            }
            Stmt::Continue(_) => self.never(),
            Stmt::Attributed(a) => self.check_stmt(&a.inner, pos, expect),

            Stmt::Import(_)
            | Stmt::Package(_)
            | Stmt::FuncDecl(_)
            | Stmt::StructDecl(_)
            | Stmt::InterfaceDecl(_)
            | Stmt::ImplDecl(_)
            | Stmt::EnumDecl(_)
            | Stmt::Module(_)
            | Stmt::TypeAliasDecl(_) => self.void(),
        }
    }

    fn check_binding_value(
        &mut self,
        value: &'a GraphExpr<'a>,
        declared: Option<GraphTypeId>,
    ) -> GraphTypeId {
        match declared {
            Some(ty) => self.check_expr_coerce(value, ty),
            None => self.check_expr(value, None),
        }
    }

    fn check_let(&mut self, l: &'a ast::LetStmt<'a, 'a>) {
        let origin = self.origin_of(l.value);
        let declared = self.lower_type_annotation(&l.type_annotation, origin);
        let ty = self.check_binding_value(l.value, declared);
        if let Some(handler) = &l.catch_pattern {
            self.check_catch(handler);
        }
        self.clear_non_null(l.ident, &[]);
        self.declare(l.ident, l.span, ty, l.mutable, LocalKind::Let);
    }

    fn check_catch(&mut self, handler: &'a ErrorHandlerPattern<'a, 'a>) {
        match handler {
            ErrorHandlerPattern::Single {
                error_type,
                binding,
                body,
            } => self.check_catch_branch(error_type, *binding, body),
            ErrorHandlerPattern::Multiple { branches } => {
                for b in *branches {
                    self.check_catch_branch(&b.error_type, b.binding, b.body);
                }
            }
        }
    }

    fn check_catch_branch(
        &mut self,
        error_type: &super::AstType<'a>,
        binding: Option<ir::hir::StrId>,
        body: &'a GraphBlock<'a>,
    ) {
        self.push_scope();
        let origin = self.cursor;
        let ty = self.lower_type(error_type, origin);
        if let Some(name) = binding {
            self.declare(name, error_type.span, ty, false, LocalKind::Pattern);
        }
        self.check_block(body, Position::Statement, None);
        self.pop_scope();
    }

    fn check_return(&mut self, r: &'a ast::ReturnStmt<'a, 'a>) {
        let Some(ctx) = self.returns.last_mut() else {
            return;
        };
        ctx.explicit = true;
        let expected = ctx.ty;
        match r.value {
            Some(v) => {
                self.check_expr_coerce(v, expected);
            }
            None => {
                let void = self.void();
                self.unify_at(r.span, expected, void);
            }
        }
    }

    pub(super) fn check_if(
        &mut self,
        s: &'a ast::IfStmt<'a, 'a>,
        pos: Position,
        expect: Expect,
    ) -> GraphTypeId {
        let bool_ty = self.bool_ty();
        self.check_expr_coerce(s.condition, bool_ty);

        let before = std::rc::Rc::clone(&self.non_null_state);
        let fact = self.condition_to_non_null_fact(s.condition);

        let Some(else_branch) = s.else_branch else {
            if let Some((root, path, true)) = &fact {
                self.mark_non_null(*root, path);
            }
            let then_ty = self.check_block(s.then_branch, Position::Statement, None);
            let then_diverges =
                self.infer_context.head(then_ty) == Head::Prim(GraphPrimitive::Never);
            self.non_null_state = before;
            if then_diverges {
                if let Some((root, path, false)) = &fact {
                    self.mark_non_null(*root, path);
                }
            }
            return self.void();
        };

        let result = self.branch_result(pos, expect);

        // Then branch
        if let Some((root, path, true)) = &fact {
            self.mark_non_null(*root, path);
        }

        let then_ty = self.check_block(s.then_branch, pos, result);
        let then_completes = self.merge_branch(s.then_branch.span, pos, result, then_ty);
        let then_state = std::mem::replace(&mut self.non_null_state, std::rc::Rc::clone(&before));

        // Else branch
        if let Some((root, path, false)) = &fact {
            self.mark_non_null(*root, path);
        }

        let (else_ty, else_span) = match else_branch {
            ElseIfBranch::Else(b) => (self.check_block(b, pos, result), b.span),
            ElseIfBranch::If(nested) => (self.check_if(nested, pos, result), nested.span),
        };
        let else_completes = self.merge_branch(else_span, pos, result, else_ty);
        let else_state = std::mem::replace(&mut self.non_null_state, before);

        self.non_null_state = match (then_completes, else_completes) {
            (false, false) => self.non_null_state.clone(),
            (false, true) => else_state,
            (true, false) => then_state,
            (true, true) => std::rc::Rc::new(Self::join_non_null_states(&then_state, &else_state)),
        };

        self.finish_branches(pos, result, then_completes | else_completes)
    }

    pub(super) fn check_when(
        &mut self,
        s: &'a ast::WhenStmt<'a, 'a>,
        pos: Position,
        expect: Expect,
    ) -> GraphTypeId {
        let bool_ty = self.bool_ty();
        self.check_expr_coerce(s.condition, bool_ty);

        let before = std::rc::Rc::clone(&self.non_null_state);
        let fact = self.condition_to_non_null_fact(s.condition);

        let Some(else_branch) = s.else_branch else {
            if let Some((root, path, true)) = &fact {
                self.mark_non_null(*root, path);
            }
            let then_ty = self.check_block(s.then_branch, Position::Statement, None);
            let then_diverges =
                self.infer_context.head(then_ty) == Head::Prim(GraphPrimitive::Never);
            self.non_null_state = before;
            if then_diverges {
                if let Some((root, path, false)) = &fact {
                    self.mark_non_null(*root, path);
                }
            }
            return self.void();
        };

        let result = self.branch_result(pos, expect);

        // Then branch
        if let Some((root, path, true)) = &fact {
            self.mark_non_null(*root, path);
        }

        let then_ty = self.check_block(s.then_branch, pos, result);
        let then_completes = self.merge_branch(s.then_branch.span, pos, result, then_ty);
        let then_state = std::mem::replace(&mut self.non_null_state, std::rc::Rc::clone(&before));

        // Else branch
        if let Some((root, path, false)) = &fact {
            self.mark_non_null(*root, path);
        }

        let (else_ty, else_span) = match else_branch {
            ElseWhenBranch::Else(b) => (self.check_block(b, pos, result), b.span),
            ElseWhenBranch::When(nested) => (self.check_when(nested, pos, result), nested.span),
        };
        let else_completes = self.merge_branch(else_span, pos, result, else_ty);
        let else_state = std::mem::replace(&mut self.non_null_state, before);

        self.non_null_state = match (then_completes, else_completes) {
            (false, false) => self.non_null_state.clone(),
            (false, true) => else_state,
            (true, false) => then_state,
            (true, true) => std::rc::Rc::new(Self::join_non_null_states(&then_state, &else_state)),
        };

        self.finish_branches(pos, result, then_completes | else_completes)
    }

    pub(super) fn check_match(
        &mut self,
        m: &'a ast::MatchStmt<'a, 'a>,
        pos: Position,
        expect: Expect,
    ) -> GraphTypeId {
        let scrutinee = self.check_expr(m.expr, None);
        let result = self.branch_result(pos, expect);
        let scrutinee_path = self.static_field_path(m.expr);
        let is_nullable_scrutinee =
            matches!(self.infer_context.view(scrutinee), Some(View::Nullable(_)));

        let before = std::rc::Rc::clone(&self.non_null_state);
        let mut completed = false;
        let mut surviving_states = Vec::new();

        for arm in m.arms {
            self.non_null_state = std::rc::Rc::clone(&before);
            if is_nullable_scrutinee && !matches!(arm.pattern.kind, ast::PatternKind::Null) {
                if let Some((ref root, ref path)) = scrutinee_path {
                    self.mark_non_null(*root, path);
                }
            }

            self.push_scope();
            self.check_pattern(&arm.pattern, scrutinee);
            if let Some(guard) = arm.guard {
                let bool_ty = self.bool_ty();
                self.check_expr_coerce(guard, bool_ty);
            }
            let arm_completes = self.check_branch_block(arm.block, pos, result);
            self.pop_scope();

            completed |= arm_completes;
            if arm_completes {
                surviving_states.push(std::mem::replace(
                    &mut self.non_null_state,
                    std::rc::Rc::clone(&before),
                ));
            }
        }

        self.non_null_state = match surviving_states.as_slice() {
            [] => before,
            [only] => std::rc::Rc::new((**only).clone()),
            [first, rest @ ..] => {
                let mut acc = (**first).clone();
                for s in rest {
                    acc = Self::join_non_null_states(&acc, s);
                }
                std::rc::Rc::new(acc)
            }
        };

        self.finish_branches(pos, result, completed)
    }

    fn branch_result(&mut self, pos: Position, expect: Expect) -> Option<GraphTypeId> {
        match pos {
            Position::Statement => None,
            Position::Value => Some(expect.unwrap_or_else(|| {
                let origin = self.cursor;
                self.infer_context
                    .fresh_var(crate::infer::VarKind::General, origin)
            })),
        }
    }

    fn check_branch_block(
        &mut self,
        block: &'a GraphBlock<'a>,
        pos: Position,
        result: Option<GraphTypeId>,
    ) -> bool {
        let ty = self.check_block(block, pos, result);
        self.merge_branch(block.span, pos, result, ty)
    }

    fn merge_branch(
        &mut self,
        span: ir::span::SourceSpan<'a>,
        pos: Position,
        result: Option<GraphTypeId>,
        branch: GraphTypeId,
    ) -> bool {
        if self.infer_context.head(branch) == Head::Prim(GraphPrimitive::Never) {
            return false;
        }
        if let (Position::Value, Some(result)) = (pos, result) {
            self.unify_at(span, result, branch);
        }
        true
    }

    fn finish_branches(
        &mut self,
        pos: Position,
        result: Option<GraphTypeId>,
        completed: bool,
    ) -> GraphTypeId {
        match (pos, result) {
            (Position::Value, Some(result)) if completed => result,
            (Position::Value, Some(_)) => self.never(),
            _ => self.void(),
        }
    }

    fn check_for(&mut self, f: &'a ast::ForStmt<'a, 'a>) {
        self.push_scope();
        match &f.kind {
            ForKind::CStyle {
                let_stmt,
                condition,
                increment,
            } => {
                if let Some(l) = let_stmt {
                    self.check_let(l);
                }
                if let Some(c) = condition {
                    let bool_ty = self.bool_ty();
                    self.check_expr_coerce(c, bool_ty);
                }
                if let Some(i) = increment {
                    self.check_expr_at(i, None, Position::Statement);
                }
            }
            ForKind::RangeBased { variable, iterable } => {
                let iter_ty = self.check_expr(iterable, None);
                let item = self.element_type(iterable, iter_ty);
                self.declare(
                    *variable,
                    iterable.get_span(),
                    item,
                    false,
                    LocalKind::Pattern,
                );
            }
        }
        self.check_block(f.block, Position::Statement, None);
        self.pop_scope();
    }

    fn element_type(&mut self, iterable: &'a GraphExpr<'a>, ty: GraphTypeId) -> GraphTypeId {
        let ty = self.peel_refs(ty);
        let range_items = [LangItem::Range, LangItem::RangeInclusive]
            .map(|item| self.body_queries.get_lang_item(item));
        match self.infer_context.view(ty) {
            Some(View::Adt { def, args }) if range_items.contains(&Some(def)) => {
                args.first().copied().unwrap_or_else(|| self.error_ty())
            }
            Some(View::Array { inner, .. } | View::Slice(inner)) => inner,
            Some(View::Owned(inner)) => match self.infer_context.view(inner) {
                Some(View::Slice(elem)) => elem,
                _ => self.not_iterable(iterable, ty),
            },
            None if self.infer_context.as_var(ty).is_some() => {
                self.report(iterable.get_span(), DiagKind::TypeMustBeKnown);
                self.error_ty()
            }
            _ => self.not_iterable(iterable, ty),
        }
    }

    fn not_iterable(&mut self, iterable: &'a GraphExpr<'a>, _ty: GraphTypeId) -> GraphTypeId {
        self.report(
            iterable.get_span(),
            DiagKind::Unsupported {
                what: "`for` over this type",
            },
        );
        self.error_ty()
    }

    pub(super) fn peel_refs(&mut self, mut ty: GraphTypeId) -> GraphTypeId {
        while let Some(View::Ref { inner, .. }) = self.infer_context.view(ty) {
            ty = inner;
        }
        ty
    }
}

impl<'e, 'a, 'bump, E: ProgramBodyQueries<'a, 'bump>> BodyInfer<'e, 'a, 'bump, E> {
    pub(super) fn check_ensures(&mut self, decl: &'a super::GraphFuncDecl<'a>, ret: GraphTypeId) {
        self.push_scope();
        for binder in decl.return_binders {
            let ty = self.binder_type(ret, binder.arg_path);
            self.declare(binder.name, binder.span, ty, false, LocalKind::Pattern);
        }
        self.check_ensures_clauses(decl.ensures, ret);
        self.pop_scope();
    }

    pub(super) fn check_ensures_clauses(
        &mut self,
        clauses: &'a [ast::EnsuresClause<'a, 'a>],
        ret: GraphTypeId,
    ) {
        for clause in clauses {
            self.push_scope();
            if let Some(pattern) = clause.pattern {
                self.check_pattern(pattern, ret);
            }
            let bool_ty = self.bool_ty();
            self.check_expr_coerce(clause.condition, bool_ty);
            self.pop_scope();
        }
    }

    fn binder_type(&mut self, ret: GraphTypeId, path: &[usize]) -> GraphTypeId {
        let mut ty = ret;
        for &i in path {
            ty = match self.infer_context.view(ty) {
                Some(View::Adt { args, .. }) => match args.get(i) {
                    Some(&t) => t,
                    None => return self.error_ty(),
                },
                _ => return self.error_ty(),
            };
        }
        ty
    }
}
