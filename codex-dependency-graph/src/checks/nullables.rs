use std::rc::Rc;

use ir::{
    ast::{self, Expr},
    hir::StrId,
    ir_hasher::{FxHashMap, HashSet},
};

use crate::{
    checks::{BodyInfer, GraphExpr, NonNullMap, NonNullState, ProgramBodyQueries},
    graph_type::GraphTypeKind,
    infer::{GraphTypeId, View},
};

impl<'e, 'a, 'bump, E: ProgramBodyQueries<'a, 'bump>> BodyInfer<'e, 'a, 'bump, E> {
    pub fn mark_non_null(&mut self, root: StrId, path: &[StrId]) {
        Rc::make_mut(&mut self.non_null_state)
            .entry(root)
            .or_default()
            .insert(path.to_vec());
    }

    pub fn clear_non_null(&mut self, root: StrId, path: &[StrId]) {
        if let Some(set) = Rc::make_mut(&mut self.non_null_state).get_mut(&root) {
            set.retain(|p| !(p.len() >= path.len() && p[..path.len()] == *path));
        }
    }

    pub(super) fn is_non_null_expr(&mut self, e: &'a GraphExpr<'a>) -> bool {
        if matches!(e, Expr::Null { .. }) {
            return false;
        }

        if let Some((root, path)) = self.static_field_path(e)
            && self.is_non_null(root, &path)
        {
            return true;
        }

        match e {
            Expr::Number { .. }
            | Expr::Decimal { .. }
            | Expr::Boolean { .. }
            | Expr::Char { .. }
            | Expr::String { .. }
            | Expr::Ref { .. }
            | Expr::StructInit { .. }
            | Expr::Tuple { .. }
            | Expr::ArrayLiteral { .. }
            | Expr::Lambda { .. } => return true,
            Expr::Attributed { expr, .. } => return self.is_non_null_expr(expr),
            Expr::Binary { op, .. } | Expr::Comparison { op, .. } => {
                if matches!(
                    op,
                    ast::Op::Eq
                        | ast::Op::Neq
                        | ast::Op::Lt
                        | ast::Op::Lte
                        | ast::Op::Gt
                        | ast::Op::Gte
                        | ast::Op::LogicalAnd
                        | ast::Op::LogicalOr
                        | ast::Op::Range
                        | ast::Op::RangeExcl
                ) {
                    return true;
                }
            }
            Expr::Unary { op, .. } => {
                if matches!(op, ast::Op::LogicalNot | ast::Op::Ref | ast::Op::RefMut) {
                    return true;
                }
            }
            _ => {}
        }

        let id = self.id(e);
        if let Some(Some(ty)) = self.expr_tys.get(id.index()) {
            return self.is_non_null_ty(*ty);
        }

        false
    }

    pub(super) fn is_non_null_ty(&mut self, ty: GraphTypeId) -> bool {
        if self.infer_context.as_var(ty).is_some() || self.infer_context.contains_error(ty) {
            return false;
        }
        match self.infer_context.view(ty) {
            Some(View::Nullable(_)) => false,
            Some(_) => true,
            None => {
                let gty = self.infer_context.resolve_to_graph_type(ty);
                !matches!(
                    gty.get_kind(),
                    GraphTypeKind::Nullable(_) | GraphTypeKind::Error
                )
            }
        }
    }

    pub fn is_non_null(&self, root: StrId, path: &[StrId]) -> bool {
        self.non_null_state
            .get(&root)
            .is_some_and(|set| set.contains(path))
    }

    pub fn join_non_null_states(a: &NonNullMap, b: &NonNullMap) -> NonNullMap {
        let mut result = FxHashMap::default();
        for (root, a_paths) in a {
            if let Some(b_paths) = b.get(root) {
                let intersected: HashSet<Vec<StrId>> =
                    a_paths.intersection(b_paths).cloned().collect();
                if !intersected.is_empty() {
                    result.insert(*root, intersected);
                }
            }
        }
        result
    }

    pub fn narrow_nullable_ty(
        &mut self,
        ty: GraphTypeId,
        root_and_path: Option<(StrId, &[StrId])>,
    ) -> GraphTypeId {
        let Some(View::Nullable(inner)) = self.infer_context.view(ty) else {
            return ty;
        };
        if let Some((root, path)) = root_and_path
            && self.is_non_null(root, path)
        {
            return inner;
        }
        ty
    }

    pub fn join_branch_non_null(
        &mut self,
        before: &NonNullState,
        branches: &[(GraphTypeId, NonNullState)],
        never_ty: GraphTypeId,
    ) {
        let mut active: Vec<&NonNullMap> = Vec::new();
        for (ty, state) in branches {
            if self.infer_context.head(*ty)
                != crate::infer::Head::Prim(crate::graph_type::GraphPrimitive::Never)
                && *ty != never_ty
            {
                active.push(state.as_ref());
            }
        }
        match active.as_slice() {
            [] => {
                self.non_null_state = Rc::clone(before);
            }
            [only] => {
                self.non_null_state = Rc::new((*only).clone());
            }
            [first, rest @ ..] => {
                let mut acc = (*first).clone();
                for next in rest {
                    acc = Self::join_non_null_states(&acc, next);
                }
                self.non_null_state = Rc::new(acc);
            }
        }
    }

    fn is_null_expr(expr: &GraphExpr<'a>) -> bool {
        matches!(expr, Expr::Null { .. })
    }

    pub(super) fn condition_to_non_null_fact(
        &self,
        cond: &'a GraphExpr<'a>,
    ) -> Option<(StrId, Vec<StrId>, bool)> {
        let (left, op, right) = match cond {
            Expr::Binary {
                left, op, right, ..
            } => (left, *op, right),
            Expr::Comparison { lhs, op, rhs, .. } => (lhs, *op, rhs),
            _ => return None,
        };
        match op {
            ast::Op::Neq if Self::is_null_expr(right) || Self::is_null_expr(left) => {
                let target = if Self::is_null_expr(right) {
                    left
                } else {
                    right
                };
                let (root, path) = self.static_field_path(target)?;
                Some((root, path, true))
            }
            ast::Op::Eq if Self::is_null_expr(right) || Self::is_null_expr(left) => {
                let target = if Self::is_null_expr(right) {
                    left
                } else {
                    right
                };
                let (root, path) = self.static_field_path(target)?;
                Some((root, path, false))
            }
            ast::Op::Eq => {
                let target = if self.static_field_path(left).is_some() {
                    left
                } else if self.static_field_path(right).is_some() {
                    right
                } else {
                    return None;
                };
                let (root, path) = self.static_field_path(target)?;
                Some((root, path, true))
            }
            _ => None,
        }
    }
}
