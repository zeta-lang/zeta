use ir::{ast::Expr, span::SourceSpan};

use crate::{
    graph_type::{GraphType, GraphTypeKind},
    infer::GraphTypeId,
};

use super::{
    BodyInfer, GraphExpr,
    diag::DiagKind,
    env::ProgramBodyQueries,
    env::{is_float_prim, is_integer_prim},
    finish::Deferred,
};
use crate::graph_type::GraphPrimitive;

#[derive(Clone, Copy, PartialEq, Eq)]
enum CastClass {
    Int,
    Float,
    Bool,
    Char,
    Address,
    Adt,
    /// A parameters, `dyn`, errors.
    Opaque,
    /// Everything else: slices, tuples, `str`, `void`.
    Other,
}

fn class_of(t: GraphType<'_>) -> CastClass {
    match t.get_kind() {
        GraphTypeKind::Prim(p) if is_integer_prim(*p) => CastClass::Int,
        GraphTypeKind::Prim(p) if is_float_prim(*p) => CastClass::Float,
        GraphTypeKind::Prim(GraphPrimitive::Bool) => CastClass::Bool,
        GraphTypeKind::Prim(GraphPrimitive::Char) => CastClass::Char,
        GraphTypeKind::Prim(_) => CastClass::Other,
        GraphTypeKind::Ptr { .. }
        | GraphTypeKind::Ref { .. }
        | GraphTypeKind::Owned(_)
        | GraphTypeKind::Slice(_)
        | GraphTypeKind::FuncPtr { .. } => CastClass::Address,
        GraphTypeKind::Adt { .. } => CastClass::Adt,
        GraphTypeKind::GenericParam { .. }
        | GraphTypeKind::ReceiverTy { .. }
        | GraphTypeKind::Dyn(_)
        | GraphTypeKind::Error => CastClass::Opaque,
        _ => CastClass::Other,
    }
}

fn cast_allowed(from: GraphType<'_>, to: GraphType<'_>) -> bool {
    use CastClass::*;
    if from == to {
        return true;
    }
    match (class_of(from), class_of(to)) {
        (Opaque, _) | (_, Opaque) => true,
        (Int, Int | Float | Char | Address) => true,
        (Float, Int | Float) => true,
        (Bool | Char | Adt, Int) => true,
        (Address, Address | Int) => true,
        _ => false,
    }
}

impl<'e, 'a, 'bump, E: ProgramBodyQueries<'a, 'bump>> BodyInfer<'e, 'a, 'bump, E> {
    pub(super) fn check_cast(&mut self, e: &'a GraphExpr<'a>) -> GraphTypeId {
        let Expr::Cast {
            expr,
            target_type,
            span,
        } = e
        else {
            unreachable!("check_cast on a non-Cast");
        };
        let origin = self.origin_of(e);
        let to = self.lower_type(target_type, origin);
        let from = self.check_expr(expr, None);
        self.deferred.push(Deferred::Cast {
            from,
            to,
            span: *span,
        });
        to
    }

    pub(super) fn check_deferred_cast(
        &mut self,
        from: GraphTypeId,
        to: GraphTypeId,
        span: SourceSpan<'a>,
    ) {
        let (f, t) = (
            self.infer_context.resolve_to_graph_type(from),
            self.infer_context.resolve_to_graph_type(to),
        );
        if f.has_error() || t.has_error() {
            return;
        }
        if !cast_allowed(f, t) {
            self.report(span, DiagKind::InvalidCast { from, to });
        }
    }
}
