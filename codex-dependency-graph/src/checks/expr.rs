use ir::{
    ast::{self, Expr, Op, RefKind},
    hir::StrId,
    span::SourceSpan,
};

use crate::{
    graph_type::{GraphPrimitive, PtrKind},
    infer::{GraphTypeId, Head, ILen, Substitution, VarKind, View},
};

use super::{
    BodyInfer, Expect, GraphExpr, Position, UnfinishedCallee,
    diag::DiagKind,
    env::{AdtInfo, AdtShape, BuiltinField, FieldInfo, ProgramBodyQueries, ValueRes},
    result::{Adjustment, DerefKind, FieldRef},
};
use crate::graph_type::ArrayLength;

impl<'e, 'a, 'bump, E: ProgramBodyQueries<'a, 'bump>> BodyInfer<'e, 'a, 'bump, E> {
    pub(super) fn check_expr(&mut self, e: &'a GraphExpr<'a>, expect: Expect) -> GraphTypeId {
        self.check_expr_at(e, expect, Position::Value)
    }

    pub(super) fn check_expr_at(
        &mut self,
        e: &'a GraphExpr<'a>,
        expect: Expect,
        pos: Position,
    ) -> GraphTypeId {
        let id = self.id(e);
        let outer = std::mem::replace(&mut self.cursor, id.0);
        let ty = self.expr_kind(e, expect, pos);
        self.cursor = outer;
        self.set_ty(e, ty)
    }

    fn expr_kind(&mut self, e: &'a GraphExpr<'a>, expect: Expect, pos: Position) -> GraphTypeId {
        let origin = self.origin_of(e);
        match e {
            Expr::Number { .. } => self.infer_context.fresh_int(origin),
            Expr::Decimal { .. } => self.infer_context.fresh_float(origin),
            Expr::Boolean { .. } => self.bool_ty(),
            Expr::Char { .. } => self.infer_context.get_graph_primitive(GraphPrimitive::Char),
            Expr::String { .. } => self.infer_context.get_graph_primitive(GraphPrimitive::Str),
            Expr::Null { .. } => {
                let inner = self.infer_context.fresh_var(VarKind::General, origin);
                self.infer_context.make_nullable(inner)
            }
            Expr::Undefined { .. } | Expr::Uninit { .. } => {
                expect.unwrap_or_else(|| self.infer_context.fresh_var(VarKind::General, origin))
            }
            Expr::Ident { .. }
            | Expr::GenericIdent { .. }
            | Expr::ModuleAccess { .. }
            | Expr::ModulePath { .. } => self.check_name(e),
            Expr::This { span } => match self.this_local {
                Some(local) => {
                    self.uses.insert(self.id(e), local);
                    self.local_ty(local)
                }
                None => {
                    self.report(*span, DiagKind::ThisOutsideImpl);
                    self.error_ty()
                }
            },
            Expr::Attributed { expr, .. } => self.check_expr_at(expr, expect, pos),
            Expr::Block(b) | Expr::ComptimeBlock(b) => self.check_block(b, pos, expect),
            Expr::UnsafeBlock(b) => self.check_block(b.block, pos, expect),
            Expr::If { if_stmt, .. } => self.check_if(if_stmt, pos, expect),
            Expr::When { when_stmt, .. } => self.check_when(when_stmt, pos, expect),
            Expr::Match { match_stmt, .. } => self.check_match(match_stmt, pos, expect),
            Expr::ExprList { expressions, .. } => {
                let mut ty = self.void();
                for (i, x) in expressions.iter().enumerate() {
                    let last = i + 1 == expressions.len();
                    ty = self.check_expr(x, if last { expect } else { None });
                }
                ty
            }
            Expr::Tuple { values, .. } => self.check_tuple(values, expect),
            Expr::ArrayLiteral { elements, .. } => self.check_array_literal(e, elements, expect),
            Expr::ArrayIndex { expr, index, span } => self.check_index(expr, index, *span),
            Expr::Deref { expr, span } => self.check_deref(expr, *span),
            Expr::Ref { expr, ref_kind, .. } => self.check_ref(expr, *ref_kind, expect),
            Expr::FieldAccess {
                object,
                field,
                span,
            }
            | Expr::Get {
                object,
                field,
                span,
            } => self.check_field_or_variant(e, object, *field, *span),
            Expr::StructInit { .. } => self.check_struct_init(e, expect),
            Expr::OrElse {
                value,
                else_block,
                span,
            } => self.check_or_else(value, else_block, *span, expect),
            Expr::Call { .. } => self.check_call(e, expect),
            Expr::Intrinsic { .. } => self.check_intrinsic(e, expect),
            Expr::Lambda { .. } => self.check_lambda(e, expect),
            Expr::Cast { .. } => self.check_cast(e),
            Expr::Binary { .. } | Expr::Comparison { .. } | Expr::Unary { .. } => {
                self.check_operator(e, expect)
            }
            Expr::Assignment { .. } => self.check_assignment(e),
        }
    }

    pub(super) fn module_object(
        &mut self,
        object: &'a GraphExpr<'a>,
        member: StrId,
    ) -> Option<StrId> {
        let Expr::Ident { name, .. } = object else {
            return None;
        };
        if self.lookup_local(*name).is_some() {
            return None;
        }
        let span = object.get_span();
        // A constant, static or type of that name wins.
        // A *function* of that name does not. For example: in env.zeta a `fn args()` sits next to the module `args`, and
        // `args.argc()` means the module.
        if matches!(
            self.body_queries.resolve_value(&[], *name, span),
            ValueRes::Const(_) | ValueRes::Static(_) | ValueRes::Adt(_) | ValueRes::Interface(_)
        ) {
            return None;
        }
        let found = self.body_queries.resolve_value(&[*name], member, span);
        (!matches!(found, ValueRes::Missing)).then_some(*name)
    }

    fn check_name(&mut self, e: &'a GraphExpr<'a>) -> GraphTypeId {
        let span = e.get_span();

        if let Expr::Ident { name, .. } = e {
            if let Some(local) = self.lookup_local(*name) {
                self.uses.insert(self.id(e), local);
                let mut ty = self.local_ty(local);
                if let Some(View::Nullable(inner)) = self.infer_context.view(ty) {
                    if self.is_non_null(*name, &[]) {
                        self.adjust(e, [Adjustment::AssumeNonNull]);
                        ty = inner;
                    }
                }
                return ty;
            }
        }
        let Some((path, name, explicit)) = self.path_parts(e) else {
            self.report(
                span,
                DiagKind::Unsupported {
                    what: "a module path as a value",
                },
            );
            return self.error_ty();
        };
        self.value_of_path(e, path, name, explicit, span)
    }

    pub(super) fn path_parts(
        &mut self,
        e: &'a GraphExpr<'a>,
    ) -> Option<(Vec<StrId>, StrId, Vec<GraphTypeId>)> {
        let origin = self.origin_of(e);
        match e {
            Expr::Ident { name, .. } => Some((Vec::new(), *name, Vec::new())),
            Expr::GenericIdent {
                name, generic_args, ..
            } => {
                let args = generic_args
                    .iter()
                    .map(|t| self.lower_type(t, origin))
                    .collect();
                Some((Vec::new(), *name, args))
            }
            Expr::ModuleAccess {
                segments, member, ..
            } => Some((segments.to_vec(), *member, Vec::new())),
            _ => None,
        }
    }

    /// A function named as a value has a function type.
    fn function_value(
        &mut self,
        e: &'a GraphExpr<'a>,
        func: crate::nodes::ItemKey,
        explicit: &[GraphTypeId],
    ) -> GraphTypeId {
        let Some(sig) = self.body_queries.get_func_signature(func) else {
            return self.error_ty();
        };
        let span = e.get_span();
        let origin = self.origin_of(e);
        let args: Vec<crate::infer::Arg> =
            self.find_generic_args(&sig.generics, explicit, span, origin);
        let subst = Substitution::new().with_args(sig.owner, args.clone());
        self.apply_generic_bounds(&sig.generics, &args, &subst, span);
        let params: Vec<GraphTypeId> = sig
            .params
            .iter()
            .map(|p| self.infer_context.instantiate(p.ty, &subst))
            .collect();
        let ret = self.infer_context.instantiate(sig.ret, &subst);
        self.set_callee(
            e,
            UnfinishedCallee::Func {
                func,
                args,
                container: None,
            },
        );
        self.infer_context.make_func(&params, ret)
    }

    pub(super) fn get_adt_type_args(&mut self, args: &[crate::infer::Arg]) -> Vec<GraphTypeId> {
        self.infer_context.find_adt_type_args(args)
    }

    pub(super) fn adt_substitute(
        &mut self,
        info: &AdtInfo<'bump>,
        tys: &[GraphTypeId],
    ) -> Substitution {
        let is_const: Vec<bool> = info.generics.iter().map(|g| g.is_const).collect();
        let args = self.infer_context.find_arg_list(&is_const, tys);
        Substitution::new().with_args(info.def, args)
    }

    fn check_tuple(&mut self, values: &'a [GraphExpr<'a>], expect: Expect) -> GraphTypeId {
        let hints = match expect.and_then(|t| self.infer_context.view(t)) {
            Some(View::Tuple(elems)) if elems.len() == values.len() => Some(elems),
            _ => None,
        };
        let elems: Vec<GraphTypeId> = values
            .iter()
            .enumerate()
            .map(|(i, v)| self.check_expr(v, hints.as_ref().map(|h| h[i])))
            .collect();
        self.infer_context.make_tuple(&elems)
    }

    fn check_array_literal(
        &mut self,
        e: &'a GraphExpr<'a>,
        elements: &'a [GraphExpr<'a>],
        expect: Expect,
    ) -> GraphTypeId {
        let hint = expect.and_then(|t| match self.infer_context.view(t) {
            Some(View::Array { inner, .. } | View::Slice(inner)) => Some(inner),
            _ => None,
        });
        let elem = hint.unwrap_or_else(|| {
            let origin = self.origin_of(e);
            self.infer_context.fresh_var(VarKind::General, origin)
        });
        for x in elements {
            self.check_expr_coerce(x, elem);
        }
        self.infer_context
            .make_array(elem, ILen::Fixed(ArrayLength::Known(elements.len() as u64)))
    }

    fn check_index(
        &mut self,
        base: &'a GraphExpr<'a>,
        index: &'a GraphExpr<'a>,
        span: SourceSpan<'a>,
    ) -> GraphTypeId {
        let base_ty = self.check_expr(base, None);
        let usize_ty = self.usize_ty();

        // x[a..<b] or x[a..b] is a slice of `x`
        if let Expr::Binary {
            left,
            op: Op::Range | Op::RangeExcl,
            right,
            ..
        } = index
        {
            self.check_expr_coerce(left, usize_ty);
            self.check_expr_coerce(right, usize_ty);
            // the index expression still needs a recorded type
            let stand_in = self.infer_context.make_tuple(&[usize_ty, usize_ty]);
            self.set_ty(index, stand_in);
            return self.range_index_result(base_ty, span);
        }

        self.check_expr_coerce(index, usize_ty);
        let peeled = self.peel_pointers(base_ty);
        match self.infer_context.view(peeled) {
            Some(View::Array { inner, .. } | View::Slice(inner)) => inner,
            Some(View::Ptr {
                inner,
                safety: kind,
                ..
            }) if kind == PtrKind::Unsafe => inner,
            _ => {
                self.require_known(base_ty, span);
                self.report(span, DiagKind::CannotIndex { ty: base_ty });
                self.error_ty()
            }
        }
    }

    fn range_index_result(&mut self, base_ty: GraphTypeId, span: SourceSpan<'a>) -> GraphTypeId {
        let base_is_ref = matches!(self.infer_context.view(base_ty), Some(View::Ref { .. }));
        let ref_kind = match self.infer_context.view(base_ty) {
            Some(View::Ref { kind, .. }) => kind,
            _ => RefKind::Unique,
        };
        let peeled = self.peel_pointers(base_ty);
        match self.infer_context.view(peeled) {
            // `[]T` is already a borrowed view, slicing it yields the same kind of view
            Some(View::Slice(_)) if !base_is_ref => peeled,
            Some(View::Array { inner, .. } | View::Slice(inner)) => {
                let s = self.infer_context.make_slice(inner);
                self.infer_context.make_reference(s, ref_kind)
            }
            Some(View::Ptr {
                inner,
                safety: kind,
                ..
            }) if kind == PtrKind::Unsafe => {
                let s = self.infer_context.make_slice(inner);
                self.infer_context.make_reference(s, ref_kind)
            }
            _ if self.infer_context.head(peeled) == Head::Prim(GraphPrimitive::Str) => peeled,
            _ => {
                self.require_known(base_ty, span);
                self.report(span, DiagKind::CannotIndex { ty: base_ty });
                self.error_ty()
            }
        }
    }

    /// References and owned pointers down to the value they point at.
    pub(super) fn peel_pointers(&mut self, mut ty: GraphTypeId) -> GraphTypeId {
        while let Some(View::Ref { inner, .. } | View::Owned(inner)) = self.infer_context.view(ty) {
            ty = inner;
        }
        ty
    }

    pub(super) fn require_known(&mut self, ty: GraphTypeId, span: SourceSpan<'a>) {
        if self.infer_context.as_var(ty).is_some() {
            self.report(span, DiagKind::TypeMustBeKnown);
        }
    }

    /// Extracts `(root, path)` from `x` or `x.a.b` when `x` is a local variable
    /// (or `this`) and all segments are field accesses.
    pub(super) fn static_field_path(&self, e: &'a GraphExpr<'a>) -> Option<(StrId, Vec<StrId>)> {
        let mut fields = Vec::new();
        let mut cur = e;
        loop {
            match cur {
                Expr::FieldAccess { object, field, .. } | Expr::Get { object, field, .. } => {
                    fields.push(*field);
                    cur = object;
                }
                Expr::Ident { name, .. } => {
                    fields.reverse();
                    return Some((*name, fields));
                }
                Expr::This { .. } => {
                    let this_name = self.body_queries.this_name();
                    fields.reverse();
                    return Some((this_name, fields));
                }
                Expr::Attributed { expr, .. } => cur = expr,
                _ => return None,
            }
        }
    }

    /// If `operand` has a static path marked non-null and its type is `Nullable(inner)`,
    /// returns `inner` with an `AssumeNonNull` adjustment recorded on `operand`.
    pub(crate) fn maybe_narrow_operand(
        &mut self,
        operand: &'a GraphExpr<'a>,
        mut ty: GraphTypeId,
    ) -> GraphTypeId {
        if let Some(View::Nullable(inner)) = self.infer_context.view(ty) {
            if let Some((root, path)) = self.static_field_path(operand) {
                if self.is_non_null(root, &path) {
                    self.adjust(operand, [Adjustment::AssumeNonNull]);
                    ty = inner;
                }
            }
        }
        ty
    }

    fn check_deref(&mut self, operand: &'a GraphExpr<'a>, span: SourceSpan<'a>) -> GraphTypeId {
        let raw_ty = self.check_expr(operand, None);
        let ty = self.maybe_narrow_operand(operand, raw_ty);
        match self.infer_context.view(ty) {
            Some(View::Ref { inner, .. } | View::Owned(inner) | View::Ptr { inner, .. }) => inner,
            _ => {
                self.require_known(ty, span);
                self.report(span, DiagKind::CannotDeref { ty });
                self.error_ty()
            }
        }
    }

    fn check_ref(
        &mut self,
        operand: &'a GraphExpr<'a>,
        kind: RefKind,
        expect: Expect,
    ) -> GraphTypeId {
        let hint = expect.and_then(|t| match self.infer_context.view(t) {
            Some(View::Ref { inner, .. }) => Some(inner),
            _ => None,
        });
        let inner = self.check_expr(operand, hint);
        self.infer_context.make_reference(inner, kind)
    }

    fn check_or_else(
        &mut self,
        value: &'a GraphExpr<'a>,
        else_block: &'a super::GraphBlock<'a>,
        span: SourceSpan<'a>,
        expect: Expect,
    ) -> GraphTypeId {
        let hint = expect.map(|t| self.infer_context.make_nullable(t));
        let ty = self.check_expr(value, hint);
        let Some(View::Nullable(inner)) = self.infer_context.view(ty) else {
            self.require_known(ty, span);
            self.report(span, DiagKind::OrElseOnNonNullable { ty });
            self.check_block(else_block, Position::Statement, None);
            return self.error_ty();
        };
        // The else block yields a replacement or diverges.
        let block_ty = self.check_block(else_block, Position::Value, Some(inner));
        if self.infer_context.head(block_ty) != crate::infer::Head::Prim(GraphPrimitive::Never) {
            self.unify_at(else_block.span, inner, block_ty);
        }
        inner
    }

    fn check_field_or_variant(
        &mut self,
        e: &'a GraphExpr<'a>,
        object: &'a GraphExpr<'a>,
        name: StrId,
        span: SourceSpan<'a>,
    ) -> GraphTypeId {
        if let Some((def, explicit)) = self.named_adt(object) {
            return self.variant_value(e, def, &explicit, name, span);
        }
        if let Some(m) = self.module_object(object, name) {
            return self.value_of_path(e, vec![m], name, Vec::new(), span);
        }
        let recv = self.check_expr(object, None);
        self.field_of(e, object, recv, name, span)
    }

    pub(super) fn named_adt(
        &mut self,
        e: &'a GraphExpr<'a>,
    ) -> Option<(crate::nodes::ItemKey, Vec<GraphTypeId>)> {
        if let Expr::Ident { name, .. } = e {
            if self.lookup_local(*name).is_some() {
                return None;
            }
        }
        let (path, name, explicit) = self.path_parts(e)?;
        match self.body_queries.resolve_value(&path, name, e.get_span()) {
            ValueRes::Adt(def) => Some((def, explicit)),
            _ => None,
        }
    }

    fn variant_value(
        &mut self,
        e: &'a GraphExpr<'a>,
        def: crate::nodes::ItemKey,
        explicit: &[GraphTypeId],
        name: StrId,
        span: SourceSpan<'a>,
    ) -> GraphTypeId {
        let Some(info) = self.body_queries.find_adt(def) else {
            return self.error_ty();
        };
        let AdtShape::Enum(variants) = &info.shape else {
            self.report(span, DiagKind::UnknownVariant { adt: def, name });
            return self.error_ty();
        };
        let Some(index) = variants.iter().position(|v| v.name == name) else {
            self.report(span, DiagKind::UnknownVariant { adt: def, name });
            return self.error_ty();
        };
        let origin = self.origin_of(e);
        let args = self.find_generic_args(&info.generics, explicit, span, origin);
        let tys = self.get_adt_type_args(&args);
        self.set_callee(
            e,
            UnfinishedCallee::Variant {
                adt: def,
                variant: index as u32,
                args: tys.clone(),
            },
        );
        self.infer_context.make_adt(def, &tys)
    }

    /// Looks `name` up as a field of `recv`, peeling references.
    pub(super) fn field_of(
        &mut self,
        e: &'a GraphExpr<'a>,
        object: &'a GraphExpr<'a>,
        recv: GraphTypeId,
        name: StrId,
        span: SourceSpan<'a>,
    ) -> GraphTypeId {
        let id = self.id(e);
        let mut adjustments = Vec::new();
        let mut cur = recv;
        let result = loop {
            match self.infer_context.view(cur) {
                Some(View::Ref { inner, .. }) => {
                    adjustments.push(Adjustment::Deref(DerefKind::Ref));
                    cur = inner;
                }
                Some(View::Owned(inner)) => {
                    adjustments.push(Adjustment::Deref(DerefKind::Owned));
                    cur = inner;
                }
                Some(View::Ptr { inner, .. }) => {
                    adjustments.push(Adjustment::Deref(DerefKind::Ptr));
                    cur = inner;
                }
                Some(View::Nullable(inner)) => {
                    adjustments.push(Adjustment::AssumeNonNull);
                    cur = inner;
                }
                _ => break self.field_here(id, cur, name),
            }
        };
        self.adjust(object, adjustments);
        match result {
            Some(ty) => ty,
            None => {
                self.require_known(cur, span);
                self.report(
                    span,
                    DiagKind::NoField {
                        ty: recv,
                        field: name,
                    },
                );
                self.error_ty()
            }
        }
    }

    /// A field of a value that is not itself a pointer.
    fn field_here(
        &mut self,
        id: super::ExprId,
        ty: GraphTypeId,
        name: StrId,
    ) -> Option<GraphTypeId> {
        match self.infer_context.view(ty) {
            Some(View::Adt { def, args }) => {
                let info = self.body_queries.find_adt(def)?;
                let AdtShape::Struct(fields) = &info.shape else {
                    return None;
                };
                let index = fields.iter().position(|f| f.name == name)?;
                let subst = self.adt_substitute(&info, &args);
                let field_ty = self.infer_context.instantiate(fields[index].ty, &subst);
                self.fields.insert(
                    id,
                    FieldRef::Struct {
                        adt: def,
                        index: index as u32,
                    },
                );
                Some(field_ty)
            }
            Some(View::Tuple(elems)) => {
                let BuiltinField::Index(index) = self.body_queries.find_builtin_field(name) else {
                    return None;
                };
                let ty = *elems.get(index)?;
                self.fields.insert(
                    id,
                    FieldRef::Tuple {
                        index: index as u32,
                    },
                );
                Some(ty)
            }
            Some(View::Slice(_) | View::Array { .. })
                if self.body_queries.find_builtin_field(name) == BuiltinField::Len =>
            {
                self.fields.insert(id, FieldRef::Len);
                Some(self.usize_ty())
            }
            Some(View::Slice(_))
                if self.body_queries.find_builtin_field(name) == BuiltinField::Cap =>
            {
                self.fields.insert(id, FieldRef::Cap);
                Some(self.usize_ty())
            }
            _ => None,
        }
    }

    fn check_struct_init(&mut self, e: &'a GraphExpr<'a>, expect: Expect) -> GraphTypeId {
        let Expr::StructInit {
            callee,
            arguments,
            type_args,
            span,
        } = e
        else {
            unreachable!("check_struct_init on a non-StructInit");
        };
        let origin = self.origin_of(e);
        let explicit: Vec<GraphTypeId> = type_args
            .iter()
            .map(|t| self.lower_type(t, origin))
            .collect();
        if let Expr::Get { object, field, .. } | Expr::FieldAccess { object, field, .. } = callee {
            if let Some((def, enum_args)) = self.named_adt(object) {
                let type_args = if explicit.is_empty() {
                    enum_args
                } else {
                    explicit
                };
                return self
                    .check_variant_init(e, def, type_args, *field, arguments, *span, expect);
            }
        }
        let Some((def, explicit)) = self.struct_target(callee, explicit) else {
            // Still check the initializers so their names and types are recorded.
            for init in *arguments {
                self.check_expr(&init.value, None);
            }
            return self.error_ty();
        };
        let Some(info) = self.body_queries.find_adt(def) else {
            return self.error_ty();
        };
        let AdtShape::Struct(fields) = &info.shape else {
            self.report(
                *span,
                DiagKind::NotAStruct {
                    ty: self.error_ty(),
                },
            );
            return self.error_ty();
        };
        let args = self.find_generic_args(&info.generics, &explicit, *span, origin);
        let tys = self.get_adt_type_args(&args);
        let ty = self.infer_context.make_adt(def, &tys);
        if let Some(want) = expect {
            let snap = self.infer_context.get_snapshot();
            if self.infer_context.unify(want, ty).is_ok() {
                self.infer_context.commit(snap);
            } else {
                self.infer_context.rollback_to(snap);
            }
        }
        let subst = Substitution::new().with_args(def, args.clone());
        self.apply_generic_bounds(&info.generics, &args, &subst, *span);
        self.check_field_inits(def, fields, arguments, &subst);
        self.set_callee(
            e,
            UnfinishedCallee::Struct {
                adt: def,
                args: tys,
            },
        );
        ty
    }

    #[allow(clippy::too_many_arguments)]
    fn check_variant_init(
        &mut self,
        e: &'a GraphExpr<'a>,
        def: crate::nodes::ItemKey,
        type_args: Vec<GraphTypeId>,
        name: StrId,
        inits: &'a [ir::ast::FieldInit<'a, 'a>],
        span: SourceSpan<'a>,
        expect: Expect,
    ) -> GraphTypeId {
        let Some(info) = self.body_queries.find_adt(def) else {
            return self.error_ty();
        };
        let AdtShape::Enum(variants) = &info.shape else {
            self.report(
                span,
                DiagKind::NotAStruct {
                    ty: self.error_ty(),
                },
            );
            return self.error_ty();
        };
        let Some(index) = variants.iter().position(|v| v.name == name) else {
            self.report(span, DiagKind::UnknownVariant { adt: def, name });
            for init in inits {
                self.check_expr(&init.value, None);
            }
            return self.error_ty();
        };
        let origin = self.origin_of(e);
        let args = self.find_generic_args(&info.generics, &type_args, span, origin);
        let tys = self.get_adt_type_args(&args);
        let ty = self.infer_context.make_adt(def, &tys);
        // `Result.Ok { value: true }` has no way to learn `E` except from the context.
        if let Some(want) = expect {
            let snap = self.infer_context.get_snapshot();
            if self.infer_context.unify(want, ty).is_ok() {
                self.infer_context.commit(snap);
            } else {
                self.infer_context.rollback_to(snap);
            }
        }
        let subst = Substitution::new().with_args(def, args.clone());
        self.apply_generic_bounds(&info.generics, &args, &subst, span);
        self.check_field_inits(def, &variants[index].fields, inits, &subst);
        self.set_callee(
            e,
            UnfinishedCallee::Variant {
                adt: def,
                variant: index as u32,
                args: tys,
            },
        );
        ty
    }

    /// `m.Name` where `m` is a plain identifier that is not a local.
    fn qualified_parts(&mut self, callee: &'a GraphExpr<'a>) -> Option<(Vec<StrId>, StrId)> {
        let (Expr::Get { object, field, .. } | Expr::FieldAccess { object, field, .. }) = callee
        else {
            return None;
        };
        let Expr::Ident { name: m, .. } = object else {
            return None;
        };
        if self.lookup_local(*m).is_some() {
            return None;
        }
        Some((vec![*m], *field))
    }

    /// What the callee of a struct literal names, and generic arguments written on it.
    fn struct_target(
        &mut self,
        callee: &'a GraphExpr<'a>,
        explicit: Vec<GraphTypeId>,
    ) -> Option<(crate::nodes::ItemKey, Vec<GraphTypeId>)> {
        let span = callee.get_span();
        let (path, name, written) = self
            .path_parts(callee)
            .or_else(|| {
                self.qualified_parts(callee)
                    .map(|(p, n)| (p, n, Vec::new()))
            })
            .or_else(|| {
                self.report(
                    span,
                    DiagKind::Unsupported {
                        what: "this struct literal form",
                    },
                );
                None
            })?;
        match self.body_queries.resolve_value(&path, name, span) {
            ValueRes::Adt(def) => Some((
                def,
                if explicit.is_empty() {
                    written
                } else {
                    explicit
                },
            )),
            ValueRes::Missing => {
                self.report(span, DiagKind::UnresolvedName { name });
                None
            }
            ValueRes::Ambiguous => {
                self.report(span, DiagKind::AmbiguousName { name });
                None
            }
            _ => {
                self.report(
                    span,
                    DiagKind::NotAStruct {
                        ty: self.error_ty(),
                    },
                );
                None
            }
        }
    }

    fn check_field_inits(
        &mut self,
        def: crate::nodes::ItemKey,
        fields: &[FieldInfo<'bump>],
        inits: &'a [ir::ast::FieldInit<'a, 'a>],
        subst: &Substitution,
    ) {
        let mut seen: Vec<StrId> = Vec::new();
        for init in inits {
            if seen.contains(&init.name) {
                self.report(
                    init.name_span,
                    DiagKind::DuplicateStructField { field: init.name },
                );
                self.check_expr(&init.value, None);
                continue;
            }
            seen.push(init.name);
            match fields.iter().find(|f| f.name == init.name) {
                Some(field) => {
                    let want = self.infer_context.instantiate(field.ty, subst);
                    self.check_expr_coerce(&init.value, want);
                }
                None => {
                    self.report(
                        init.name_span,
                        DiagKind::UnknownStructField {
                            adt: def,
                            field: init.name,
                        },
                    );
                    self.check_expr(&init.value, None);
                }
            }
        }
    }

    fn value_of_path(
        &mut self,
        e: &'a ast::Expr<'a, 'a>,
        path: Vec<StrId>,
        name: StrId,
        explicit: Vec<GraphTypeId>,
        span: SourceSpan<'a>,
    ) -> GraphTypeId {
        let res = self.body_queries.resolve_value(&path, name, span);
        self.set_value(e, res);
        match res {
            ValueRes::Func(func) => self.function_value(e, func, &explicit),
            ValueRes::Const(item) | ValueRes::Static(item) => {
                let ty = self.body_queries.value_type(item);
                self.infer_context.lift(ty)
            }
            ValueRes::Missing => {
                self.report(span, DiagKind::UnresolvedName { name });
                self.error_ty()
            }
            ValueRes::Ambiguous => {
                self.report(span, DiagKind::AmbiguousName { name });
                self.error_ty()
            }
            ValueRes::Adt(_) | ValueRes::Interface(_) | ValueRes::Module => {
                self.report(
                    span,
                    DiagKind::Unsupported {
                        what: "a type or module used as a value",
                    },
                );
                self.error_ty()
            }
        }
    }
}
