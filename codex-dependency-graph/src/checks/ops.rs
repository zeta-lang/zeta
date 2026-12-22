use ir::{
    ast::{Expr, Op, RefKind},
    span::SourceSpan,
};

use crate::{
    checks::coerce::can_widen_int,
    graph_type::{GraphPrimitive, GraphType, GraphTypeKind},
    infer::{GraphTypeId, Head, View},
};

use super::{
    BodyInfer, Expect, GraphExpr,
    diag::DiagKind,
    env::{LangItem, ProgramBodyQueries, is_float_prim, is_integer_prim},
    finish::Deferred,
};

#[derive(Clone, Copy, PartialEq, Eq)]
enum OpClass {
    /// `+ - * / %`
    Arith,
    /// `| ^ &`
    Bitwise,
    /// `<< >>`
    Shift,
    /// `&& ||`
    Logical,
    /// `== != < <= > >=`
    Compare,
    /// `..=` and `..<`
    Range,
}

fn classify(op: Op) -> Option<OpClass> {
    Some(match op {
        Op::Add | Op::Sub | Op::Mul | Op::Div | Op::Mod => OpClass::Arith,
        Op::BitOr | Op::BitXor | Op::BitAnd => OpClass::Bitwise,
        Op::Shl | Op::Shr => OpClass::Shift,
        Op::LogicalAnd | Op::LogicalOr => OpClass::Logical,
        Op::Eq | Op::Neq | Op::Lt | Op::Lte | Op::Gt | Op::Gte => OpClass::Compare,
        Op::Range | Op::RangeExcl => OpClass::Range,
        _ => return None,
    })
}

fn compound_base(op: Op) -> Option<Op> {
    Some(match op {
        Op::AddAssign => Op::Add,
        Op::SubAssign => Op::Sub,
        Op::MulAssign => Op::Mul,
        Op::DivAssign => Op::Div,
        Op::ModAssign => Op::Mod,
        Op::ShlAssign => Op::Shl,
        Op::ShrAssign => Op::Shr,
        Op::BitOrAssign => Op::BitOr,
        Op::BitXorAssign => Op::BitXor,
        Op::BitAndAssign => Op::BitAnd,
        _ => return None,
    })
}

impl<'e, 'a, 'bump, E: ProgramBodyQueries<'a, 'bump>> BodyInfer<'e, 'a, 'bump, E> {
    pub(super) fn check_operator(&mut self, e: &'a GraphExpr<'a>, expect: Expect) -> GraphTypeId {
        match e {
            Expr::Binary {
                left,
                op,
                right,
                span,
            } => self.check_binary(*op, left, right, *span, expect),
            Expr::Comparison { lhs, op, rhs, span } => {
                self.check_binary(*op, lhs, rhs, *span, None)
            }
            Expr::Unary { op, operand, span } => self.check_unary(*op, operand, *span, expect),
            _ => unreachable!("check_operator on a non-operator"),
        }
    }

    fn check_binary(
        &mut self,
        op: Op,
        left: &'a GraphExpr<'a>,
        right: &'a GraphExpr<'a>,
        span: SourceSpan<'a>,
        expect: Expect,
    ) -> GraphTypeId {
        if op == Op::Assign || compound_base(op).is_some() {
            return self.check_assign_parts(left, op, right, span);
        }
        let Some(class) = classify(op) else {
            self.report(
                span,
                DiagKind::Unsupported {
                    what: "this operator",
                },
            );
            self.check_expr(left, None);
            self.check_expr(right, None);
            return self.error_ty();
        };
        match class {
            OpClass::Logical => {
                let bool_ty = self.bool_ty();
                self.check_expr_coerce(left, bool_ty);
                self.check_expr_coerce(right, bool_ty);
                bool_ty
            }
            OpClass::Shift => {
                let l = self.check_expr(left, expect);
                let r = self.check_expr(right, None);
                self.deferred.push(Deferred::Binary {
                    op,
                    left: l,
                    right: r,
                    span,
                });
                l
            }
            OpClass::Arith | OpClass::Bitwise => {
                let l = self.check_expr(left, expect);
                let r = self.check_expr(right, Some(l));
                if self.is_pointer_offset(op, l, r) {
                    return l;
                }
                self.unify_operands(op, span, l, r);
                if let (Head::Prim(lp), Head::Prim(rp)) =
                    (self.infer_context.head(l), self.infer_context.head(r))
                {
                    if lp != rp && can_widen_int(lp, rp) {
                        self.deferred.push(Deferred::Binary {
                            op,
                            left: l,
                            right: r,
                            span,
                        });
                        return r;
                    }
                }
                self.deferred.push(Deferred::Binary {
                    op,
                    left: l,
                    right: r,
                    span,
                });
                l
            }
            OpClass::Compare => {
                let l = self.check_expr(left, None);
                let r = self.check_expr(right, Some(l));
                self.unify_comparison(op, span, l, r);
                self.deferred.push(Deferred::Binary {
                    op,
                    left: l,
                    right: r,
                    span,
                });
                self.bool_ty()
            }
            OpClass::Range => self.check_range(op, left, right, span),
        }
    }

    fn unify_operands(
        &mut self,
        op: Op,
        span: SourceSpan<'a>,
        l: GraphTypeId,
        r: GraphTypeId,
    ) -> bool {
        if self.infer_context.unify(l, r).is_ok()
            || self.infer_context.promote_int_literal(l, r)
            || self.infer_context.promote_int_literal(r, l)
        {
            return true;
        }
        if let (Head::Prim(lp), Head::Prim(rp)) =
            (self.infer_context.head(l), self.infer_context.head(r))
        {
            if can_widen_int(rp, lp) || can_widen_int(lp, rp) {
                return true;
            }
        }
        self.report(
            span,
            DiagKind::InvalidBinaryOp {
                op,
                left: l,
                right: r,
            },
        );
        false
    }

    /// As [`Self::unify_operands`], and `T?` may be compared with `T` or `null`.
    fn unify_comparison(&mut self, op: Op, span: SourceSpan<'a>, l: GraphTypeId, r: GraphTypeId) {
        if self.infer_context.can_unify(l, r) {
            let _ = self.infer_context.unify(l, r);
            return;
        }
        if let Some(View::Nullable(inner)) = self.infer_context.view(l)
            && self.infer_context.unify(inner, r).is_ok()
        {
            return;
        }

        if let Some(View::Nullable(inner)) = self.infer_context.view(r)
            && self.infer_context.unify(l, inner).is_ok()
        {
            return;
        }
        self.unify_operands(op, span, l, r);
    }

    /// `ptr + n` and `ptr - n`.
    fn is_pointer_offset(&mut self, op: Op, l: GraphTypeId, r: GraphTypeId) -> bool {
        matches!(op, Op::Add | Op::Sub)
            && matches!(self.infer_context.view(l), Some(View::Ptr { .. }))
            && self.infer_context.is_integer(r)
    }

    fn check_range(
        &mut self,
        op: Op,
        left: &'a GraphExpr<'a>,
        right: &'a GraphExpr<'a>,
        span: SourceSpan<'a>,
    ) -> GraphTypeId {
        let l = self.check_expr(left, None);
        let r = self.check_expr(right, Some(l));
        self.unify_operands(op, span, l, r);
        let item = if op == Op::Range {
            LangItem::RangeInclusive
        } else {
            LangItem::Range
        };
        match self.body_queries.get_lang_item(item) {
            Some(def) => self.infer_context.make_adt(def, &[l]),
            None => {
                let what = if op == Op::Range {
                    "RangeInclusive"
                } else {
                    "Range"
                };
                self.report(span, DiagKind::MissingLangItem { what });
                self.error_ty()
            }
        }
    }

    fn check_unary(
        &mut self,
        op: Op,
        operand: &'a GraphExpr<'a>,
        span: SourceSpan<'a>,
        expect: Expect,
    ) -> GraphTypeId {
        match op {
            Op::LogicalNot => {
                let bool_ty = self.bool_ty();
                self.check_expr_coerce(operand, bool_ty)
            }
            Op::Sub | Op::BitNot => {
                let ty = self.check_expr(operand, expect);
                self.deferred.push(Deferred::Unary {
                    op,
                    operand: ty,
                    span,
                });
                ty
            }
            Op::Ref | Op::RefMut => {
                let inner = self.check_expr(operand, None);
                let kind = if op == Op::Ref {
                    RefKind::Shared
                } else {
                    RefKind::Unique
                };
                self.infer_context.make_reference(inner, kind)
            }
            Op::Deref => {
                let raw = self.check_expr(operand, None);
                let ty = self.maybe_narrow_operand(operand, raw);
                match self.infer_context.view(ty) {
                    Some(
                        View::Ref { inner, .. } | View::Owned(inner) | View::Ptr { inner, .. },
                    ) => inner,
                    _ => {
                        self.require_known(ty, span);
                        self.report(span, DiagKind::CannotDeref { ty });
                        self.error_ty()
                    }
                }
            }
            _ => {
                self.report(
                    span,
                    DiagKind::Unsupported {
                        what: "this unary operator",
                    },
                );
                self.check_expr(operand, None);
                self.error_ty()
            }
        }
    }

    pub(super) fn check_assignment(&mut self, e: &'a GraphExpr<'a>) -> GraphTypeId {
        let Expr::Assignment { lhs, op, rhs, span } = e else {
            unreachable!("check_assignment on a non-Assignment");
        };

        self.check_assign_parts(lhs, *op, rhs, *span)
    }

    fn check_assign_parts(
        &mut self,
        lhs: &'a GraphExpr<'a>,
        op: Op,
        rhs: &'a GraphExpr<'a>,
        span: SourceSpan<'a>,
    ) -> GraphTypeId {
        let target = self.check_expr(lhs, None);

        match (op, compound_base(op)) {
            (Op::Assign, _) => {
                self.check_expr_coerce(rhs, target);
                if let Some((root, path)) = self.static_field_path(lhs) {
                    self.clear_non_null(root, &path);
                    if self.is_non_null_expr(rhs) {
                        self.mark_non_null(root, &path);
                    }
                }
            }
            (_, Some(base)) if classify(base) == Some(OpClass::Shift) => {
                let r = self.check_expr(rhs, None);
                self.deferred.push(Deferred::Binary {
                    op: base,
                    left: target,
                    right: r,
                    span,
                });
            }
            (_, Some(base)) => {
                let r = self.check_expr(rhs, Some(target));
                if !self.is_pointer_offset(base, target, r) {
                    self.unify_operands(base, span, target, r);
                    self.deferred.push(Deferred::Binary {
                        op: base,
                        left: target,
                        right: r,
                        span,
                    });
                }
            }
            (_, None) => {
                self.report(
                    span,
                    DiagKind::Unsupported {
                        what: "this assignment operator",
                    },
                );
                self.check_expr(rhs, None);
            }
        }

        if op != Op::Assign
            && let Some((root, path)) = self.static_field_path(lhs)
        {
            self.clear_non_null(root, &path);
        }

        self.void()
    }

    pub(super) fn check_deferred_operator(&mut self, d: &Deferred<'a>) {
        match *d {
            Deferred::Binary {
                op,
                left,
                right,
                span,
            } => {
                let (l, r) = (
                    self.infer_context.resolve_to_graph_type(left),
                    self.infer_context.resolve_to_graph_type(right),
                );
                if l.has_error() || r.has_error() {
                    return;
                }
                if !binary_allowed(op, l, r) {
                    self.report(span, DiagKind::InvalidBinaryOp { op, left, right });
                }
            }
            Deferred::Unary { op, operand, span } => {
                let t = self.infer_context.resolve_to_graph_type(operand);
                if t.has_error() {
                    return;
                }
                if !unary_allowed(op, t) {
                    self.report(span, DiagKind::InvalidUnaryOp { op, operand });
                }
            }
            Deferred::Cast { .. } => unreachable!("casts are checked in cast.rs"),
        }
    }
}

fn prim_of(t: GraphType<'_>) -> Option<GraphPrimitive> {
    match t.get_kind() {
        GraphTypeKind::Prim(p) => Some(*p),
        _ => None,
    }
}

fn is_never_numeric(t: GraphType<'_>) -> bool {
    matches!(
        prim_of(t),
        Some(
            GraphPrimitive::Bool
                | GraphPrimitive::Str
                | GraphPrimitive::Void
                | GraphPrimitive::Never
                | GraphPrimitive::Type
        )
    ) || matches!(
        t.get_kind(),
        GraphTypeKind::Slice(_)
            | GraphTypeKind::Array { .. }
            | GraphTypeKind::Tuple(_)
            | GraphTypeKind::FuncPtr { .. }
    )
}

fn binary_allowed(op: Op, l: GraphType<'_>, r: GraphType<'_>) -> bool {
    let Some(class) = classify(op) else {
        return true;
    };
    match class {
        OpClass::Shift => {
            let int_or_open =
                |t: GraphType<'_>| prim_of(t).is_none_or(is_integer_prim) && !is_never_numeric(t);
            int_or_open(l) && int_or_open(r)
        }
        OpClass::Arith => {
            if is_never_numeric(l) || is_never_numeric(r) {
                return false;
            }
            if prim_of(l) == Some(GraphPrimitive::Char) || prim_of(r) == Some(GraphPrimitive::Char)
            {
                return false;
            }
            match (prim_of(l), prim_of(r)) {
                (Some(lp), Some(rp)) if is_integer_prim(lp) && is_integer_prim(rp) && lp != rp => {
                    can_widen_int(rp, lp) || can_widen_int(lp, rp)
                }
                _ => true,
            }
        }
        OpClass::Bitwise => {
            let ok = |t: GraphType<'_>| {
                prim_of(t).is_none_or(|p| is_integer_prim(p) || p == GraphPrimitive::Bool)
                    && !matches!(
                        t.get_kind(),
                        GraphTypeKind::Slice(_)
                            | GraphTypeKind::Array { .. }
                            | GraphTypeKind::Tuple(_)
                            | GraphTypeKind::FuncPtr { .. }
                    )
            };
            ok(l)
        }
        OpClass::Compare => match op {
            Op::Eq | Op::Neq => true,
            _ => {
                !matches!(
                    prim_of(l),
                    Some(GraphPrimitive::Void | GraphPrimitive::Never | GraphPrimitive::Type)
                ) && !matches!(
                    l.get_kind(),
                    GraphTypeKind::Tuple(_) | GraphTypeKind::FuncPtr { .. }
                )
            }
        },
        OpClass::Logical | OpClass::Range => true,
    }
}

fn unary_allowed(op: Op, t: GraphType<'_>) -> bool {
    match op {
        Op::Sub => {
            prim_of(t).is_none_or(|p| is_integer_prim(p) || is_float_prim(p))
                && !is_never_numeric(t)
        }
        Op::BitNot => {
            prim_of(t).is_none_or(|p| is_integer_prim(p) || p == GraphPrimitive::Bool)
                && !is_never_numeric(t)
        }
        _ => true,
    }
}
