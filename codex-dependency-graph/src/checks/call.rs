use ir::{ast::Expr, hir::StrId, span::SourceSpan};

use crate::{
    checks::{ContainerKind, env::AdtInfo, intrinsics::SliceMethod},
    graph_type::GraphPrimitive,
    infer::{Arg, GraphTypeId, Head, Substitution, VarKind, View},
    nodes::ItemKey,
};

use super::{
    BodyInfer, Expect, GraphExpr, Position, ReturnCtx, UnfinishedCallee, UnfinishedContainer,
    diag::DiagKind,
    env::{
        AdtShape, Container, GenericInfo, MethodCandidate, ProgramBodyQueries, ThisMode, ValueRes,
    },
    intrinsics::IntrinsicResult,
    result::{Adjustment, DerefKind, LocalKind},
};

/// An obligation to follow a generic bound and apply them with their arguments.
struct BoundObligation<'bump> {
    generics: Vec<GenericInfo<'bump>>,
    args: Vec<Arg>,
}

/// The result of the lookup of a function
struct ChosenMethod<'bump> {
    cand: MethodCandidate<'bump>,
    substitution: Substitution,
    bounded: Vec<BoundObligation<'bump>>,
    container: UnfinishedContainer,
}

impl<'e, 'a, 'bump, E: ProgramBodyQueries<'a, 'bump>> BodyInfer<'e, 'a, 'bump, E> {
    pub(super) fn check_call(&mut self, e: &'a GraphExpr<'a>, _expect: Expect) -> GraphTypeId {
        let Expr::Call {
            callee,
            generic_args,
            arguments,
            span,
        } = e
        else {
            unreachable!("check_call on a non-Call");
        };
        let origin = self.origin_of(e);
        let explicit: Vec<GraphTypeId> = generic_args
            .iter()
            .map(|t| self.lower_type(t, origin))
            .collect();
        match callee {
            Expr::Get { object, field, .. } | Expr::FieldAccess { object, field, .. } => {
                self.check_dotted_call(e, callee, object, *field, &explicit, arguments, *span)
            }
            Expr::Ident { .. } | Expr::GenericIdent { .. } | Expr::ModuleAccess { .. } => {
                self.check_named_call(e, callee, explicit, arguments, *span)
            }
            _ => self.check_value_call(e, callee, arguments, *span),
        }
    }

    // f(args)

    fn check_named_call(
        &mut self,
        e: &'a GraphExpr<'a>,
        callee: &'a GraphExpr<'a>,
        mut explicit: Vec<GraphTypeId>,
        arguments: &'a [GraphExpr<'a>],
        span: SourceSpan<'a>,
    ) -> GraphTypeId {
        if let Expr::Ident { name, .. } = callee
            && self.lookup_local(*name).is_some()
        {
            return self.check_value_call(e, callee, arguments, span);
        }
        let Some((path, name, written)) = self.path_parts(callee) else {
            return self.check_value_call(e, callee, arguments, span);
        };
        if explicit.is_empty() {
            explicit = written;
        }
        match self
            .body_queries
            .resolve_value(&path, name, callee.get_span())
        {
            ValueRes::Func(func) => self.call_function(e, func, &explicit, arguments, span),
            ValueRes::Const(_) | ValueRes::Static(_) => {
                self.check_value_call(e, callee, arguments, span)
            }
            ValueRes::Missing => {
                self.report(callee.get_span(), DiagKind::UnresolvedName { name });
                self.check_args_for_recovery(arguments);
                self.error_ty()
            }
            ValueRes::Ambiguous => {
                self.report(callee.get_span(), DiagKind::AmbiguousName { name });
                self.check_args_for_recovery(arguments);
                self.error_ty()
            }
            ValueRes::Adt(_) | ValueRes::Interface(_) | ValueRes::Module => {
                self.report(
                    span,
                    DiagKind::Unsupported {
                        what: "calling a type or module",
                    },
                );
                self.check_args_for_recovery(arguments);
                self.error_ty()
            }
        }
    }

    fn call_function(
        &mut self,
        e: &'a GraphExpr<'a>,
        func: ItemKey,
        explicit: &[GraphTypeId],
        arguments: &'a [GraphExpr<'a>],
        span: SourceSpan<'a>,
    ) -> GraphTypeId {
        let Some(sig) = self.body_queries.get_func_signature(func) else {
            self.check_args_for_recovery(arguments);
            return self.error_ty();
        };
        let origin = self.origin_of(e);
        let args = self.find_generic_args(&sig.generics, explicit, span, origin);
        let subst = Substitution::new().with_args(sig.owner, args.clone());
        self.apply_generic_bounds(&sig.generics, &args, &subst, span);
        let ret = self.check_against_signature(&sig, &subst, arguments, span);
        self.set_callee(
            e,
            UnfinishedCallee::Func {
                func,
                args,
                container: None,
            },
        );
        ret
    }

    fn check_against_signature(
        &mut self,
        sig: &super::env::FunctionSignature<'bump>,
        subst: &Substitution,
        arguments: &'a [GraphExpr<'a>],
        span: SourceSpan<'a>,
    ) -> GraphTypeId {
        let params: Vec<GraphTypeId> = sig
            .params
            .iter()
            .map(|p| self.infer_context.instantiate(p.ty, subst))
            .collect();
        let required = sig
            .params
            .iter()
            .rposition(|p| !p.has_default)
            .map_or(0, |i| i + 1);
        self.check_args(&params, required, arguments, span);
        self.infer_context.instantiate(sig.ret, subst)
    }

    fn check_args(
        &mut self,
        params: &[GraphTypeId],
        required: usize,
        arguments: &'a [GraphExpr<'a>],
        span: SourceSpan<'a>,
    ) {
        if arguments.len() > params.len() || arguments.len() < required {
            self.report(
                span,
                DiagKind::WrongArgCount {
                    expected: params.len(),
                    found: arguments.len(),
                },
            );
        }
        let is_lambda = |x: &GraphExpr<'a>| matches!(x, Expr::Lambda { .. });
        for pass_lambdas in [false, true] {
            for (i, arg) in arguments.iter().enumerate() {
                if is_lambda(arg) != pass_lambdas {
                    continue;
                }
                match params.get(i) {
                    Some(&want) => {
                        self.check_expr_coerce(arg, want);
                    }
                    None => {
                        self.check_expr(arg, None);
                    }
                }
            }
        }
    }

    fn check_args_for_recovery(&mut self, arguments: &'a [GraphExpr<'a>]) {
        for arg in arguments {
            self.check_expr(arg, None);
        }
    }

    // value(args)

    fn check_value_call(
        &mut self,
        e: &'a GraphExpr<'a>,
        callee: &'a GraphExpr<'a>,
        arguments: &'a [GraphExpr<'a>],
        span: SourceSpan<'a>,
    ) -> GraphTypeId {
        let ty = self.check_expr(callee, None);
        self.call_value(e, ty, arguments, span)
    }

    fn call_value(
        &mut self,
        e: &'a GraphExpr<'a>,
        ty: GraphTypeId,
        arguments: &'a [GraphExpr<'a>],
        span: SourceSpan<'a>,
    ) -> GraphTypeId {
        let (params, ret) = match self.fn_shape(ty) {
            Some(shape) => shape,
            None if self.infer_context.as_var(ty).is_some() => {
                let origin = self.origin_of(e);
                let params: Vec<GraphTypeId> = arguments
                    .iter()
                    .map(|_| self.infer_context.fresh_var(VarKind::General, origin))
                    .collect();
                let ret = self.infer_context.fresh_var(VarKind::General, origin);
                let shape = self.infer_context.make_func(&params, ret);
                self.unify_at(span, shape, ty);
                (params, ret)
            }
            None => {
                self.report(span, DiagKind::NotCallable { ty });
                self.check_args_for_recovery(arguments);
                return self.error_ty();
            }
        };
        self.check_args(&params, params.len(), arguments, span);
        self.set_callee(e, UnfinishedCallee::DynamicFunc);
        ret
    }

    fn fn_shape(&mut self, ty: GraphTypeId) -> Option<(Vec<GraphTypeId>, GraphTypeId)> {
        let mut cur = ty;
        loop {
            match self.infer_context.view(cur) {
                Some(View::Fn { params, ret }) => return Some((params.to_vec(), ret)),
                Some(View::Ref { inner, .. } | View::Owned(inner) | View::Ptr { inner, .. }) => {
                    cur = inner;
                }
                _ => break,
            }
        }
        if let Head::Param { owner, index } = self.infer_context.head(cur) {
            for bound in self.body_queries.find_generic_bounds(owner, index) {
                let lifted = self.infer_context.lift(bound);
                if let Some(View::Fn { params, ret }) = self.infer_context.view(lifted) {
                    return Some((params.to_vec(), ret));
                }
            }
        }
        None
    }

    // object.name(args)

    #[allow(clippy::too_many_arguments)]
    fn check_dotted_call(
        &mut self,
        expr: &'a GraphExpr<'a>,
        callee: &'a GraphExpr<'a>,
        object: &'a GraphExpr<'a>,
        name: StrId,
        explicit: &[GraphTypeId],
        arguments: &'a [GraphExpr<'a>],
        span: SourceSpan<'a>,
    ) -> GraphTypeId {
        if let Some((def, type_args)) = self.named_adt(object) {
            return self
                .check_associated_call(expr, def, &type_args, name, explicit, arguments, span);
        }
        if let Some(prim) = self.primitive_namespace(object) {
            return self.check_primitive_call(expr, prim, name, explicit, arguments, span);
        }
        if let Some(m) = self.module_object(object, name) {
            return self.check_module_call(expr, callee, m, name, explicit, arguments, span);
        }
        let recv = self.check_expr(object, None);
        self.infer_context.fallback_literal(recv);
        let callee_span = callee.get_span();

        if let Some(kind) = SliceMethod::from_name(name.as_str())
            && let Some(elem) = self.slice_receiver_elem(recv)
        {
            return self.check_slice_method(expr, kind, elem, arguments, span);
        }

        // No method of that name, but a field of that name.
        // e.g. `x.f(args)` is `(x.f)(args)`.
        if !self.has_method(recv, name) && self.struct_field_ty(recv, name).is_some() {
            let fty = self.field_of(callee, object, recv, name, callee_span);
            self.set_ty(callee, fty);
            return self.call_value(expr, fty, arguments, span);
        }

        let Some((selected, adjustments)) = self.find_method(object, recv, name, callee_span)
        else {
            self.check_args_for_recovery(arguments);
            return self.error_ty();
        };
        self.adjust(object, adjustments);
        self.call_selected(expr, selected, explicit, arguments, span)
    }

    fn slice_receiver_elem(&mut self, recv: GraphTypeId) -> Option<GraphTypeId> {
        let mut cur = recv;
        loop {
            match self.infer_context.view(cur) {
                Some(View::Ref { inner, .. } | View::Owned(inner)) => cur = inner,
                Some(View::Slice(elem) | View::Array { inner: elem, .. }) => return Some(elem),
                _ => return None,
            }
        }
    }

    fn check_slice_method(
        &mut self,
        e: &'a GraphExpr<'a>,
        kind: SliceMethod,
        elem: GraphTypeId,
        arguments: &'a [GraphExpr<'a>],
        span: SourceSpan<'a>,
    ) -> GraphTypeId {
        let ret = match kind {
            SliceMethod::GetUnchecked => elem,
            _ => self.void(),
        };
        self.set_callee(e, UnfinishedCallee::SliceMethod(kind));

        if arguments.len() != kind.arity() {
            self.report(
                span,
                DiagKind::WrongArgCount {
                    expected: kind.arity(),
                    found: arguments.len(),
                },
            );
            self.check_args_for_recovery(arguments);
            return ret;
        }

        let usize_ty = self.usize_ty();
        match kind {
            SliceMethod::WriteUninit => {
                self.check_expr_coerce(&arguments[0], usize_ty);
                self.check_expr_coerce(&arguments[1], elem);
            }
            SliceMethod::GetUnchecked => {
                self.check_expr_coerce(&arguments[0], usize_ty);
            }
            SliceMethod::WriteUninitAll => {
                let src = self.check_expr(&arguments[0], None);
                match self.slice_receiver_elem(src) {
                    Some(src_elem) => {
                        self.unify_at(arguments[0].get_span(), elem, src_elem);
                    }
                    None => self.report(
                        arguments[0].get_span(),
                        DiagKind::Unsupported {
                            what: "`write_uninit_all` from something that is not a slice or array",
                        },
                    ),
                }
            }
        }
        ret
    }

    fn primitive_namespace(&mut self, object: &'a GraphExpr<'a>) -> Option<GraphPrimitive> {
        let Expr::Ident { name, .. } = object else {
            return None;
        };
        if self.lookup_local(*name).is_some() {
            return None;
        }
        let prim = Self::find_primitive_named(name.as_str())?;
        // a value called `str` would win
        matches!(
            self.body_queries
                .resolve_value(&[], *name, object.get_span()),
            ValueRes::Missing
        )
        .then_some(prim)
    }

    // str.from_utf8(bytes)

    #[allow(clippy::too_many_arguments)]
    fn check_primitive_call(
        &mut self,
        e: &'a GraphExpr<'a>,
        prim: GraphPrimitive,
        name: StrId,
        explicit: &[GraphTypeId],
        arguments: &'a [GraphExpr<'a>],
        span: SourceSpan<'a>,
    ) -> GraphTypeId {
        let origin = self.origin_of(e);
        let self_ty = self.infer_context.get_graph_primitive(prim);
        let cands = self
            .body_queries
            .find_methods_named(&Head::Prim(prim), name);
        let selected = cands
            .into_iter()
            .filter(|c| c.sig.this.is_none())
            .find_map(|c| self.select(c, self_ty, origin));
        match selected {
            Some(selected) => self.call_selected(e, selected, explicit, arguments, span),
            None => {
                self.report(
                    span,
                    DiagKind::NoMethod {
                        receiver: self_ty,
                        name,
                    },
                );
                self.check_args_for_recovery(arguments);
                self.error_ty()
            }
        }
    }

    fn find_primitive_named(s: &str) -> Option<GraphPrimitive> {
        Some(match s {
            "i8" => GraphPrimitive::I8,
            "i16" => GraphPrimitive::I16,
            "i32" => GraphPrimitive::I32,
            "i64" => GraphPrimitive::I64,
            "i128" => GraphPrimitive::I128,
            "isize" => GraphPrimitive::Isize,
            "u8" => GraphPrimitive::U8,
            "u16" => GraphPrimitive::U16,
            "u32" => GraphPrimitive::U32,
            "u64" => GraphPrimitive::U64,
            "u128" => GraphPrimitive::U128,
            "usize" => GraphPrimitive::Usize,
            "f32" => GraphPrimitive::F32,
            "f64" => GraphPrimitive::F64,
            "bool" => GraphPrimitive::Bool,
            "char" => GraphPrimitive::Char,
            "str" => GraphPrimitive::Str,
            _ => return None,
        })
    }

    fn has_method(&mut self, recv: GraphTypeId, name: StrId) -> bool {
        let mut cur = recv;
        loop {
            let head = self.infer_context.head(cur);
            if !self.body_queries.find_methods_named(&head, name).is_empty() {
                return true;
            }
            match self.infer_context.view(cur) {
                Some(View::Ref { inner, .. }) => cur = inner,
                Some(View::Owned(inner) | View::Ptr { inner, .. }) => cur = inner,
                _ => return false,
            }
        }
    }

    fn struct_field_ty(&mut self, recv: GraphTypeId, name: StrId) -> Option<GraphTypeId> {
        let mut cur = recv;
        loop {
            match self.infer_context.view(cur) {
                Some(View::Ref { inner, .. } | View::Owned(inner) | View::Ptr { inner, .. }) => {
                    cur = inner;
                }
                Some(View::Adt { def, args }) => {
                    let info = self.body_queries.find_adt(def)?;
                    let AdtShape::Struct(fields) = &info.shape else {
                        return None;
                    };
                    let f = fields.iter().find(|f| f.name == name)?;
                    let subst = self.adt_substitute(&info, &args);
                    return Some(self.infer_context.instantiate(f.ty, &subst));
                }
                _ => return None,
            }
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn check_module_call(
        &mut self,
        e: &'a GraphExpr<'a>,
        callee: &'a GraphExpr<'a>,
        module: StrId,
        name: StrId,
        explicit: &[GraphTypeId],
        arguments: &'a [GraphExpr<'a>],
        span: SourceSpan<'a>,
    ) -> GraphTypeId {
        match self
            .body_queries
            .resolve_value(&[module], name, callee.get_span())
        {
            ValueRes::Func(func) => self.call_function(e, func, explicit, arguments, span),
            ValueRes::Const(_) | ValueRes::Static(_) => {
                self.check_value_call(e, callee, arguments, span)
            }
            ValueRes::Missing => {
                self.report(callee.get_span(), DiagKind::UnresolvedName { name });
                self.check_args_for_recovery(arguments);
                self.error_ty()
            }
            ValueRes::Ambiguous => {
                self.report(callee.get_span(), DiagKind::AmbiguousName { name });
                self.check_args_for_recovery(arguments);
                self.error_ty()
            }
            _ => {
                self.report(
                    span,
                    DiagKind::Unsupported {
                        what: "calling a type or module",
                    },
                );
                self.check_args_for_recovery(arguments);
                self.error_ty()
            }
        }
    }

    fn own_generic_count(&mut self, info: &AdtInfo<'bump>, def: ItemKey, name: StrId) -> usize {
        if let AdtShape::Enum(variants) = &info.shape
            && variants.iter().any(|v| v.name == name)
        {
            return 0;
        }

        self.body_queries
            .find_methods_named(&Head::Adt(def), name)
            .iter()
            .filter(|c| c.sig.this.is_none())
            .map(|c| c.sig.generics.len())
            .min()
            .unwrap_or(0)
    }

    // Type.function(args) and Enum.Variant(args)
    #[allow(clippy::too_many_arguments)]
    fn check_associated_call(
        &mut self,
        e: &'a GraphExpr<'a>,
        def: ItemKey,
        type_args: &[GraphTypeId],
        name: StrId,
        explicit: &[GraphTypeId],
        arguments: &'a [GraphExpr<'a>],
        span: SourceSpan<'a>,
    ) -> GraphTypeId {
        let Some(info) = self.body_queries.find_adt(def) else {
            self.check_args_for_recovery(arguments);
            return self.error_ty();
        };
        let shift = type_args.is_empty()
            && !explicit.is_empty()
            && explicit.len() <= info.generics.len()
            && self.own_generic_count(&info, def, name) == 0;
        let (type_args, explicit): (&[GraphTypeId], &[GraphTypeId]) = if shift {
            (explicit, &[])
        } else {
            (type_args, explicit)
        };
        let origin = self.origin_of(e);
        if let AdtShape::Enum(variants) = &info.shape
            && let Some(index) = variants.iter().position(|v| v.name == name)
        {
            let args = self.find_generic_args(&info.generics, type_args, span, origin);
            let subst = Substitution::new().with_args(def, args.clone());
            self.apply_generic_bounds(&info.generics, &args, &subst, span);
            let params: Vec<GraphTypeId> = variants[index]
                .fields
                .iter()
                .map(|f| self.infer_context.instantiate(f.ty, &subst))
                .collect();
            self.check_args(&params, params.len(), arguments, span);
            let tys = self.get_adt_type_args(&args);
            self.set_callee(
                e,
                UnfinishedCallee::Variant {
                    adt: def,
                    variant: index as u32,
                    args: tys.clone(),
                },
            );
            return self.infer_context.make_adt(def, &tys);
        }

        let args = self.find_generic_args(&info.generics, type_args, span, origin);
        let tys = self.get_adt_type_args(&args);
        let self_ty = self.infer_context.make_adt(def, &tys);
        let cands = self.body_queries.find_methods_named(&Head::Adt(def), name);
        let selected = cands
            .into_iter()
            .filter(|c| c.sig.this.is_none())
            .find_map(|c| self.select(c, self_ty, origin));
        match selected {
            Some(selected) => self.call_selected(e, selected, explicit, arguments, span),
            None => {
                self.report(
                    span,
                    DiagKind::NoMethod {
                        receiver: self_ty,
                        name,
                    },
                );
                self.check_args_for_recovery(arguments);
                self.error_ty()
            }
        }
    }

    fn find_method(
        &mut self,
        object: &'a GraphExpr<'a>,
        recv: GraphTypeId,
        name: StrId,
        span: SourceSpan<'a>,
    ) -> Option<(ChosenMethod<'bump>, Vec<Adjustment>)> {
        let origin = self.cursor;
        let mut adjustments = Vec::new();
        let mut cur = recv;
        let mut only_static = false;
        loop {
            let head = self.infer_context.head(cur);
            if matches!(head, Head::Var(VarKind::General)) {
                self.report(span, DiagKind::TypeMustBeKnown);
                return None;
            }
            let cands = self.body_queries.find_methods_named(&head, name);
            for cand in cands {
                let Some(this) = cand.sig.this else {
                    only_static = true;
                    continue;
                };
                if let Some(selected) = self.select(cand, cur, origin) {
                    adjustments.extend(this_adjustment(this));
                    return Some((selected, adjustments));
                }
            }
            match self.infer_context.view(cur) {
                Some(View::Nullable(inner)) if self.is_non_null_expr(object) => {
                    adjustments.push(Adjustment::AssumeNonNull);
                    cur = inner;
                }
                Some(View::Ref { inner, .. }) => {
                    adjustments.push(Adjustment::Deref(DerefKind::Ref));
                    cur = inner;
                }
                Some(View::Owned(inner)) => {
                    adjustments.push(Adjustment::Deref(DerefKind::Owned));
                    cur = inner;
                }
                _ => break,
            }
        }
        let kind = if only_static {
            DiagKind::NotAMethod { name }
        } else {
            DiagKind::NoMethod {
                receiver: recv,
                name,
            }
        };
        self.report(span, kind);
        None
    }

    /// Instantiates `cand`'s container for a receiver of type `cur`.
    fn select(
        &mut self,
        cand: MethodCandidate<'bump>,
        cur: GraphTypeId,
        origin: u32,
    ) -> Option<ChosenMethod<'bump>> {
        match &cand.container {
            Container::ImplDecl(info) => {
                let is_const: Vec<bool> = info.generics.iter().map(|g| g.is_const).collect();
                let args = self.infer_context.fresh_args(&is_const, origin);
                let subst = Substitution::new()
                    .with_args(info.item, args.clone())
                    .with_receiver(info.item, cur);
                let target = self.infer_context.instantiate(info.target, &subst);
                let snap = self.infer_context.get_snapshot();
                if self.infer_context.unify(target, cur).is_err() {
                    self.infer_context.rollback_to(snap);
                    return None;
                }
                self.infer_context.commit(snap);
                let container = UnfinishedContainer {
                    owner: info.item,
                    owner_args: args.clone(),
                    container_kind: ContainerKind::Impl,
                    receiver_ty: cur,
                };
                let bounded = vec![BoundObligation {
                    generics: info.generics.clone(),
                    args,
                }];
                Some(ChosenMethod {
                    cand,
                    substitution: subst,
                    bounded,
                    container,
                })
            }
            Container::Default {
                impl_info: imp,
                interface,
                args,
            } => {
                let is_const: Vec<bool> = imp.generics.iter().map(|g| g.is_const).collect();
                let impl_args = self.infer_context.fresh_args(&is_const, origin);
                let impl_subst = Substitution::new()
                    .with_args(imp.item, impl_args.clone())
                    .with_receiver(imp.item, cur);
                let target = self.infer_context.instantiate(imp.target, &impl_subst);
                let snap = self.infer_context.get_snapshot();
                if self.infer_context.unify(target, cur).is_err() {
                    self.infer_context.rollback_to(snap);
                    return None;
                }
                self.infer_context.commit(snap);
                let written: Vec<Arg> = args
                    .iter()
                    .map(|&t| Arg::ArgType(self.infer_context.instantiate(t, &impl_subst)))
                    .collect();
                let subst = Substitution::new()
                    .with_args(*interface, written.clone())
                    .with_receiver(*interface, cur);
                let container = UnfinishedContainer {
                    owner: *interface,
                    owner_args: written,
                    container_kind: ContainerKind::Interface,
                    receiver_ty: cur,
                };
                let bounded = vec![BoundObligation {
                    generics: imp.generics.clone(),
                    args: impl_args,
                }];
                Some(ChosenMethod {
                    cand,
                    substitution: subst,
                    bounded,
                    container,
                })
            }
            Container::InterfaceDecl { interface, args } => {
                let lifted: Vec<GraphTypeId> =
                    args.iter().map(|&t| self.infer_context.lift(t)).collect();
                let subst = Substitution::new()
                    .with_args(
                        *interface,
                        lifted.iter().map(|&t| Arg::ArgType(t)).collect(),
                    )
                    .with_receiver(*interface, cur);
                let container = UnfinishedContainer {
                    owner: *interface,
                    owner_args: lifted.iter().map(|&t| Arg::ArgType(t)).collect(),
                    container_kind: ContainerKind::Interface,
                    receiver_ty: cur,
                };
                Some(ChosenMethod {
                    cand,
                    substitution: subst,
                    bounded: Vec::new(),
                    container,
                })
            }
        }
    }

    fn call_selected(
        &mut self,
        e: &'a GraphExpr<'a>,
        selected: ChosenMethod<'bump>,
        explicit: &[GraphTypeId],
        arguments: &'a [GraphExpr<'a>],
        span: SourceSpan<'a>,
    ) -> GraphTypeId {
        let ChosenMethod {
            cand,
            substitution: subst,
            bounded,
            container,
        } = selected;
        let sig = cand.sig.clone();
        let origin = self.origin_of(e);
        let own = self.find_generic_args(&sig.generics, explicit, span, origin);
        let subst = subst.with_args(sig.owner, own.clone());
        for bounds in &bounded {
            self.apply_generic_bounds(&bounds.generics, &bounds.args, &subst, span);
        }
        self.apply_generic_bounds(&sig.generics, &own, &subst, span);
        let ret = self.check_against_signature(&sig, &subst, arguments, span);
        self.set_callee(
            e,
            UnfinishedCallee::Func {
                func: cand.func,
                args: own,
                container: Some(container),
            },
        );
        ret
    }

    pub(super) fn check_lambda(&mut self, e: &'a GraphExpr<'a>, expect: Expect) -> GraphTypeId {
        let Expr::Lambda {
            params,
            return_type,
            ensures,
            body,
            ..
        } = e
        else {
            unreachable!("check_lambda on a non-Lambda");
        };
        let origin = self.origin_of(e);
        let hint = expect.and_then(|t| match self.infer_context.view(t) {
            Some(View::Fn { params, ret }) => Some((params, ret)),
            _ => None,
        });
        let hint_params = hint
            .as_ref()
            .filter(|(p, _)| p.len() == params.len())
            .map(|(p, _)| p.clone());

        let param_tys: Vec<GraphTypeId> = params
            .iter()
            .enumerate()
            .map(|(i, p)| match &p.type_annotation {
                Some(t) => self.lower_type(t, origin),
                None => hint_params.as_ref().map_or_else(
                    || self.infer_context.fresh_var(VarKind::General, origin),
                    |h| h[i],
                ),
            })
            .collect();
        let ret = match (return_type, &hint) {
            (Some(t), _) => self.lower_type(t, origin),
            (None, Some((_, ret))) => *ret,
            (None, None) => self.infer_context.fresh_var(VarKind::General, origin),
        };

        self.returns.push(ReturnCtx {
            ty: ret,
            explicit: false,
        });
        self.push_scope();
        for (p, &ty) in params.iter().zip(&param_tys) {
            self.declare(p.name, p.span, ty, false, LocalKind::ClosureParam);
        }
        let body_ty = if self.infer_context.head(ret) == Head::Prim(GraphPrimitive::Void) {
            self.check_block(body, Position::Statement, None)
        } else {
            self.check_block(body, Position::Value, Some(ret))
        };
        self.check_ensures_clauses(ensures, ret);
        self.pop_scope();
        let ctx = self.returns.pop().expect("pushed above");
        self.finish_lambda_body(body.span, ctx, ret, body_ty);

        self.infer_context.make_func(&param_tys, ret)
    }

    fn finish_lambda_body(
        &mut self,
        span: SourceSpan<'a>,
        ctx: ReturnCtx,
        ret: GraphTypeId,
        body_ty: GraphTypeId,
    ) {
        let diverges = self.infer_context.head(body_ty) == Head::Prim(GraphPrimitive::Never);
        let is_void = self.infer_context.head(body_ty) == Head::Prim(GraphPrimitive::Void);
        match (diverges, ctx.explicit && is_void) {
            (true, _) if !ctx.explicit => {
                let void = self.void();
                let _ = self.infer_context.unify(ret, void);
            }
            (true, _) | (_, true) => {}
            _ => {
                self.unify_at(span, ret, body_ty);
            }
        }
    }

    pub(super) fn check_intrinsic(&mut self, e: &'a GraphExpr<'a>, expect: Expect) -> GraphTypeId {
        let Expr::Intrinsic {
            name,
            generic_args,
            arguments,
            span,
        } = e
        else {
            unreachable!("check_intrinsic on a non-Intrinsic");
        };
        let origin = self.origin_of(e);
        let Some(kind) = self.body_queries.get_intrinsic(*name) else {
            self.report(*span, DiagKind::UnknownIntrinsic { name: *name });
            self.check_args_for_recovery(arguments);
            return self.error_ty();
        };
        let type_args: Vec<GraphTypeId> = generic_args
            .iter()
            .map(|t| self.lower_type(t, origin))
            .collect();
        if let Some(expected) = kind.arity() {
            if expected != arguments.len() {
                self.report(
                    *span,
                    DiagKind::IntrinsicArity {
                        intrinsic: kind,
                        expected,
                        found: arguments.len(),
                    },
                );
            }
        }
        let linked = kind.matches_first_referent();
        let mut arg_tys: Vec<GraphTypeId> = Vec::with_capacity(arguments.len());
        for (i, a) in arguments.iter().enumerate() {
            let ty = match (linked, arg_tys.first().copied()) {
                (Some(n), Some(first)) if n == i => {
                    let want = self.referent_or_self(first);
                    self.check_expr_coerce(a, want)
                }
                _ => self.check_expr(a, None),
            };
            arg_tys.push(ty);
        }
        let ty = match kind.result() {
            IntrinsicResult::Primitive(p) => self.infer_context.get_graph_primitive(p),
            IntrinsicResult::FirstTypeArg => type_args
                .first()
                .copied()
                .unwrap_or_else(|| self.error_ty()),
            IntrinsicResult::PointeeOfFirstArg => match type_args.first() {
                Some(&t) => t,
                None => self.pointee_of(arg_tys.first().copied()),
            },
            IntrinsicResult::ReferentOfFirstArg => match arg_tys.first().copied() {
                Some(t) => self.referent_or_self(t),
                None => self.error_ty(),
            },
            IntrinsicResult::LeakOfFirstArg => self.leak_type(arg_tys.first().copied()),
            IntrinsicResult::OwnOfFirstArg => {
                self.own_type(arg_tys.first().copied(), arguments.len(), expect)
            }
        };
        self.set_callee(e, UnfinishedCallee::Intrinsic { kind, type_args });
        ty
    }

    fn referent_or_self(&mut self, ty: GraphTypeId) -> GraphTypeId {
        match self.infer_context.view(ty) {
            Some(View::Ref { inner, .. } | View::Ptr { inner, .. }) => inner,
            _ => ty,
        }
    }

    fn own_type(&mut self, ptr: Option<GraphTypeId>, argc: usize, expect: Expect) -> GraphTypeId {
        let Some(View::Ptr { inner, .. }) = ptr.and_then(|t| self.infer_context.view(t)) else {
            return expect.unwrap_or_else(|| self.error_ty());
        };
        let pointee = if argc >= 4 {
            self.infer_context.make_slice(inner)
        } else {
            inner
        };
        self.infer_context.make_owned(pointee)
    }

    fn pointee_of(&mut self, ty: Option<GraphTypeId>) -> GraphTypeId {
        match ty.and_then(|t| self.infer_context.view(t)) {
            Some(View::Ref { inner, .. } | View::Ptr { inner, .. }) => inner,
            _ => self.error_ty(),
        }
    }

    fn leak_type(&mut self, ty: Option<GraphTypeId>) -> GraphTypeId {
        let Some(View::Owned(inner)) = ty.and_then(|t| self.infer_context.view(t)) else {
            return self.error_ty();
        };
        match self.infer_context.view(inner) {
            Some(View::Slice(_)) => inner,
            _ => self.infer_context.make_pointer(
                inner,
                crate::graph_type::PtrKind::Unsafe,
                ir::ast::MutabilityState::Mut,
            ),
        }
    }
}

fn this_adjustment(mode: ThisMode) -> Option<Adjustment> {
    match mode {
        ThisMode::Value => None,
        ThisMode::Ref(kind) => Some(Adjustment::Autoref(kind)),
        ThisMode::Ptr { safety, mutability } => Some(Adjustment::AutoPtr { safety, mutability }),
    }
}
