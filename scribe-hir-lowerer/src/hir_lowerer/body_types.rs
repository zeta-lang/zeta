use std::sync::Arc;

use codex_dependency_graph::{
    ItemKey,
    checks::{Callee, ExprId, GenericArg, env},
    graph_env::BodyEntry,
    graph_type::{ArrayLength, GraphPrimitive, GraphType, GraphTypeKind},
};
use ir::{
    ast::{Expr, F64Bits, FuncDecl},
    hir::{HirExpr, HirType, HirTypeKind, StrId},
    span::SourceSpan,
};

use super::context::HirLowerer;

impl<'a, 'bump> HirLowerer<'a, 'bump> {
    pub fn register_body_entry(&self, decl_addr: usize, entry: Arc<BodyEntry<'a, 'bump>>) {
        self.ctx.body_entries.borrow_mut().insert(decl_addr, entry);
    }

    /// Call with the `&FuncDecl` as it sits in the arena, before copying it.
    pub(super) fn enter_body(&self, decl: &FuncDecl<'a, 'bump>) {
        let entry = self
            .ctx
            .body_entries
            .borrow()
            .get(&(decl as *const _ as usize))
            .cloned();
        self.ctx.body_stack.borrow_mut().push(entry);
    }

    pub(super) fn leave_body(&self) {
        self.ctx.body_stack.borrow_mut().pop();
    }

    /// Runs `f` with lookups suspended: array lengths and other type-level
    /// expressions are not part of the body's numbering.
    pub(super) fn without_body<R>(&self, f: impl FnOnce() -> R) -> R {
        self.ctx.body_stack.borrow_mut().push(None);
        let r = f();
        self.ctx.body_stack.borrow_mut().pop();
        r
    }

    pub fn current_entry(&self) -> Option<Arc<BodyEntry<'a, 'bump>>> {
        self.ctx.body_stack.borrow().last()?.clone()
    }

    pub(super) fn expr_id(
        &self,
        e: &Expr<'a, 'bump>,
    ) -> Option<(Arc<BodyEntry<'a, 'bump>>, ExprId)> {
        let entry = self.current_entry()?;
        match entry.index.try_expr_addr(e as *const _ as usize) {
            Some(id) => Some((entry, id)),
            None => {
                self.ctx.index_misses.set(self.ctx.index_misses.get() + 1);
                debug_assert!(false, "expression not in the body index (a copy?): {e}");
                None
            }
        }
    }

    pub(super) fn inferred_ty(&self, e: &Expr<'a, 'bump>) -> Option<GraphType<'bump>> {
        let (entry, id) = self.expr_id(e)?;
        Some(entry.types.get_ty(id))
    }

    pub(super) fn inferred_local_ty(
        &self,
        name: StrId,
        span: SourceSpan<'a>,
    ) -> Option<GraphType<'bump>> {
        let entry = self.current_entry()?;
        let id = entry.types.find_local_at_span(name, span)?;
        Some(entry.types.get_local(id).ty)
    }

    /// For top-level consts: the initializer's address is the key.
    pub(super) fn enter_addr(&self, addr: usize) {
        let e = self.ctx.body_entries.borrow().get(&addr).cloned();
        self.ctx.body_stack.borrow_mut().push(e);
    }

    pub(super) fn in_body(&self) -> bool {
        self.ctx
            .body_stack
            .borrow()
            .last()
            .is_some_and(|e| e.is_some())
    }

    /// The callee inference recorded for this expression (or its callee child).
    pub(super) fn callee_at(&self, e: &Expr<'a, 'bump>) -> Option<Callee<'bump>> {
        let entry = self.current_entry()?;
        let id = entry.index.try_expr_addr(e as *const _ as usize)?;
        entry.types.callees.get(&id).cloned()
    }

    /// Generic arguments as HIR types. `None` if empty or unusable (errors, open lengths).
    pub(super) fn hir_generic_args(
        &self,
        args: &[GenericArg<'bump>],
        span: SourceSpan<'a>,
    ) -> Option<&'bump [HirType<'a, 'bump>]> {
        let bump = self.ctx.bump;
        let mut out = Vec::with_capacity(args.len());
        for a in args {
            match *a {
                GenericArg::Type(t) if !t.has_error() => out.push(self.hir_type_of(t, span)),
                // A const argument travels as `[n]void`, as in GraphType's own ADT args.
                GenericArg::Len(ArrayLength::Known(n)) => out.push(HirType {
                    kind: HirTypeKind::Array(
                        bump.alloc_value_immutable(HirType::void(span)),
                        bump.alloc_value_immutable(HirExpr::Number(n as i64, span)),
                    ),
                    span,
                }),
                _ => return None,
            }
        }
        (!out.is_empty()).then(|| &*bump.alloc_slice(&out))
    }

    pub(super) fn hir_types(
        &self,
        tys: &[GraphType<'bump>],
        span: SourceSpan<'a>,
    ) -> Option<&'bump [HirType<'a, 'bump>]> {
        let args: Vec<_> = tys.iter().map(|&t| GenericArg::Type(t)).collect();
        self.hir_generic_args(&args, span)
    }

    /// Ok(None)       -> no args to carry
    /// Ok(Some(..))   -> every arg converted cleanly
    /// Err(())        -> at least one arg is Unknown/error; caller must fall back
    pub(super) fn hir_types_checked(
        &self,
        args: &[GraphType<'bump>],
        span: SourceSpan<'a>,
    ) -> Result<Option<&'bump [HirType<'a, 'bump>]>, ()> {
        if args.is_empty() {
            return Ok(None);
        }
        let mut out = Vec::with_capacity(args.len());
        for g in args {
            out.push(self.hir_type_checked(*g, span).ok_or(())?);
        }
        Ok(Some(&*self.ctx.bump.alloc_slice(&out)))
    }

    pub(super) fn variant_parts(&self, adt: ItemKey, variant: u32) -> Option<(StrId, StrId)> {
        let names = self.ctx.names.borrow().clone();
        let n = names.adts.get(&adt).filter(|n| n.is_enum)?;
        let name = self
            .ctx
            .enums
            .read()
            .unwrap()
            .get(&n.mangled)?
            .variants
            .get(variant as usize)?
            .name;
        Some((n.mangled, name))
    }

    pub(super) fn inferred_prim(&self, e: &Expr<'a, 'bump>) -> Option<GraphPrimitive> {
        match self.inferred_ty(e)?.get_kind() {
            GraphTypeKind::Prim(p) => Some(*p),
            _ => None,
        }
    }

    /// A literal at the type inference gave it. Plain when that is the old default.
    pub(super) fn number_of(
        &self,
        prim: Option<GraphPrimitive>,
        value: i64,
        span: SourceSpan<'a>,
    ) -> HirExpr<'a, 'bump> {
        let float = matches!(prim, Some(GraphPrimitive::F32 | GraphPrimitive::F64));
        let base = if float {
            HirExpr::Decimal(F64Bits::new(value as f64), span)
        } else {
            HirExpr::Number(value, span)
        };
        match prim {
            None | Some(GraphPrimitive::I32) if !float => base,
            Some(GraphPrimitive::F64) => base,
            Some(p) => HirExpr::Cast {
                expr: self.ctx.bump.alloc_value_immutable(base),
                target_type: crate::graph_to_hir::prim_hir(p, span),
                span,
            },
            None => base,
        }
    }

    pub(super) fn value_at(&self, e: &Expr<'a, 'bump>) -> Option<env::ValueRes> {
        let (entry, id) = self.expr_id(e)?;
        entry.types.values.get(&id).copied()
    }

    pub(super) fn resolved_value(
        &self,
        e: &Expr<'a, 'bump>,
        span: SourceSpan<'a>,
    ) -> Option<HirExpr<'a, 'bump>> {
        if let Some(Callee::Func {
            func,
            container: None,
            ..
        }) = self.callee_at(e)
        {
            return self
                .ctx
                .func_names
                .borrow()
                .get(&func)
                .map(|&n| HirExpr::Ident(n, span));
        }
        match self.value_at(e)? {
            env::ValueRes::Const(k) => {
                let name = *self.ctx.names.borrow().consts.get(&k)?;
                self.ctx
                    .module_consts
                    .read()
                    .unwrap()
                    .get(&(k.module, name))
                    .copied()
            }
            _ => None,
        }
    }
}

fn shape_ok(t: &HirType<'_, '_>) -> bool {
    use HirTypeKind as K;
    match t.kind {
        K::Unknown | K::Type | K::Lambda { .. } => false,
        K::Struct { type_args, .. }
        | K::Enum { type_args, .. }
        | K::DynInterface { type_args, .. } => type_args.iter().all(shape_ok),
        K::Ref { inner, .. }
        | K::SafePointer { inner, .. }
        | K::UnsafePointer { inner, .. }
        | K::OwnedPointer { inner, .. }
        | K::Slice(inner)
        | K::Nullable(inner)
        | K::Array(inner, _) => shape_ok(inner),
        K::Tuple(ts) | K::Dyn { bounds: ts } => ts.iter().all(shape_ok),
        _ => true,
    }
}

pub fn shape_ok_allow_fn(t: &HirType<'_, '_>) -> bool {
    use HirTypeKind as K;
    match t.kind {
        K::Unknown | K::Type => false,
        K::Struct { type_args, .. }
        | K::Enum { type_args, .. }
        | K::DynInterface { type_args, .. } => type_args.iter().all(shape_ok),
        K::Ref { inner, .. }
        | K::SafePointer { inner, .. }
        | K::UnsafePointer { inner, .. }
        | K::OwnedPointer { inner, .. }
        | K::Slice(inner)
        | K::Nullable(inner)
        | K::Array(inner, _) => shape_ok(inner),
        K::Tuple(ts) | K::Dyn { bounds: ts } => ts.iter().all(shape_ok),
        _ => true,
    }
}
