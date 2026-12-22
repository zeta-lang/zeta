use crate::hir_lowerer::module_lowering::{ImplTargetKind, primitive_hir_type};

use super::context::HirLowerer;
use ir::ast::{
    self, EffectAccess, EffectSegment, EnsuresClause, FuncDecl, Generic, InterfaceDecl, Param,
    ParamPassingKind, ReturnBinder, StructDecl,
};
use ir::hir::{
    ConstStmt, EffectIndexKey, Hir, HirEffectAccess, HirEffectSegment, HirEnsures, HirEnum,
    HirEnumVariant, HirField, HirFunc, HirGeneric, HirImpl, HirInterface, HirParam,
    HirReturnBinder, HirStmt, HirStruct, HirType, HirTypeKind, StrId, ThisPassingKind,
};
use ir::span::SourceSpan;
use zetaruntime::arena::GrowableAtomicBump;
use zetaruntime::intern_fmt;

impl<'a, 'bump> HirLowerer<'a, 'bump> {
    fn lower_ensures(
        &self,
        ensures: &[EnsuresClause<'a, 'bump>],
    ) -> &'bump [HirEnsures<'a, 'bump>] {
        let v: Vec<_> = ensures
            .iter()
            .map(|e| HirEnsures {
                pattern: e.pattern.map(|p| self.lower_pattern(p)),
                condition: self.without_body(|| self.lower_expr(e.condition)),
                span: e.span,
            })
            .collect();
        self.ctx.bump.alloc_slice(&v)
    }

    fn lower_return_binders(
        &self,
        bs: &[ReturnBinder<'a, 'bump>],
    ) -> &'bump [HirReturnBinder<'a, 'bump>] {
        let v: Vec<_> = bs
            .iter()
            .map(|b| HirReturnBinder {
                name: b.name,
                arg_path: b.arg_path,
                span: b.span,
            })
            .collect();
        self.ctx.bump.alloc_slice(&v)
    }

    fn with_params_in_scope<R>(
        &self,
        params: Option<&[HirParam<'a, 'bump>]>,
        f: impl FnOnce() -> R,
    ) -> R {
        let mut saved: Vec<(StrId, Option<HirType<'a, 'bump>>)> = Vec::new();
        for p in params.unwrap_or(&[]) {
            if let HirParam::Normal {
                name, param_type, ..
            } = p
            {
                let prev = self
                    .ctx
                    .variable_types
                    .borrow_mut()
                    .insert(*name, *param_type);
                saved.push((*name, prev));
            }
        }
        let r = f();
        for (name, prev) in saved.into_iter().rev() {
            let mut vt = self.ctx.variable_types.borrow_mut();
            match prev {
                Some(t) => {
                    vt.insert(name, t);
                }
                None => {
                    vt.remove(&name);
                }
            }
        }
        r
    }

    pub(super) fn lower_free_func_item(&mut self, f: &FuncDecl<'a, 'bump>) -> Hir<'a, 'bump> {
        let generics = self.lower_generics_slice(f.generics.unwrap_or_default());
        if let Some(gs) = generics {
            for g in gs {
                self.add_generic_param(g.name);
            }
        }

        let is_extern = matches!(
            f.function_metadata.extern_modifier,
            ir::ast::ExternModifier::Abi(_)
        );
        let is_main = f.name.eq("main");
        let lookup_name = if is_extern || is_main {
            f.name
        } else {
            self.mangle_with_module_path(f.name)
        };
        let params = self
            .ctx
            .functions
            .read()
            .unwrap()
            .get(&lookup_name)
            .and_then(|p| p.params);

        let wanted = self
            .ctx
            .body_filter
            .as_ref()
            .is_none_or(|only| only.contains(&(f as *const FuncDecl<'a, 'bump> as usize)));

        self.enter_body(f);
        let (lowered_body, lowered_ensures) = self.with_params_in_scope(params, || {
            (
                f.body.filter(|_| wanted).map(|b| self.lower_block(b)),
                self.lower_ensures(f.ensures),
            )
        });
        self.leave_body();
        let return_binders = self.lower_return_binders(f.return_binders);

        if let Some(gs) = generics {
            for g in gs {
                self.remove_generic_param(g.name);
            }
        }

        let func = {
            let mut fb = self.ctx.functions.write().unwrap();
            let func = fb.get_mut(&lookup_name).unwrap();
            func.body = lowered_body;
            func.ensures = lowered_ensures;
            func.return_binders = return_binders;
            func.clone()
        };
        Hir::Func(self.ctx.bump.alloc_value(func))
    }

    pub(super) fn lower_func_body_from_proto(
        &mut self,
        func: &FuncDecl<'a, 'bump>,
        struct_name: Option<StrId>,
    ) -> HirFunc<'a, 'bump> {
        let is_extern = matches!(
            func.function_metadata.extern_modifier,
            ir::ast::ExternModifier::Abi(_)
        );
        let unmangled_name = func.name;
        let is_main = unmangled_name == "main";
        let lookup_name = if is_extern || is_main {
            unmangled_name
        } else {
            self.mangle_function_name(self.ctx.module_idx, struct_name, unmangled_name)
        };
        let proto = match self.ctx.functions.read().unwrap().get(&lookup_name) {
            Some(p) => *p,
            None => return self.make_error_function(*func),
        };
        let generics = self.lower_generics_slice(func.generics.unwrap_or_default());

        if let Some(gs) = generics {
            for g in gs {
                self.add_generic_param(g.name);
            }
        }

        self.begin_body_by_name(lookup_name);
        self.enter_body(func);
        let (body, ensures) = self.with_params_in_scope(proto.params, || {
            let body = func.body.map(|b| {
                let stmts: Vec<HirStmt<'a, 'bump>> =
                    b.block.into_iter().map(|s| self.lower_stmt(*s)).collect();
                HirStmt::Block {
                    body: self.ctx.bump.alloc_slice(&stmts),
                    span: b.span,
                }
            });
            (body, self.lower_ensures(func.ensures))
        });
        self.leave_body();

        let return_binders = self.lower_return_binders(func.return_binders);

        if let Some(gs) = generics {
            for g in gs {
                self.remove_generic_param(g.name);
            }
        }

        HirFunc {
            name: lookup_name,
            function_metadata: func.function_metadata,
            params: proto.params,
            return_type: proto.return_type,
            generics,
            body,
            ensures,
            return_binders,
            unmangled_name,
            declaring_module_idx: self.ctx.module_idx,
            impl_target: struct_name,
            span: func.span,
            name_span: func.name_span,
        }
    }

    pub(crate) fn lower_generics_slice(
        &self,
        generics: &[Generic<'a, 'bump>],
    ) -> Option<&'bump [HirGeneric<'a, 'bump>]> {
        if generics.is_empty() {
            return None;
        }

        // Pre-register every name in this list so constraints can reference
        // siblings declared later in the same generic parameter list
        // (e.g. `map<U, F: func(T): U>`, where F's constraint mentions U).
        for g in generics {
            self.add_generic_param(g.type_name);
        }

        let lowered: Vec<_> = generics
            .iter()
            .map(|g| {
                let constraints_vec: Vec<_> = g
                    .constraints
                    .iter()
                    .map(|ty| self.lower_type(ty, g.span))
                    .collect();

                let default_type = g
                    .default_type
                    .as_ref()
                    .map(|ty| self.lower_type(ty, g.span));

                HirGeneric {
                    name: g.type_name,
                    constraints: self.ctx.bump.alloc_slice(&constraints_vec),
                    default_type,
                    min_provenance: self.lower_provenance(&g.min_provenance),
                    span: g.span,
                }
            })
            .collect();

        for g in generics {
            self.remove_generic_param(g.type_name);
        }

        Some(self.ctx.bump.alloc_slice(&lowered))
    }

    pub fn lower_params(&self, params: &[Param<'a, 'bump>]) -> Vec<HirParam<'a, 'bump>> {
        params
            .iter()
            .map(|p| match p {
                Param::Normal(p) => HirParam::Normal {
                    name: p.name,
                    param_type: self.lower_type(&p.type_annotation, p.span),
                    span: p.span,
                    multi_place: self.lower_multi_place(p.multi_place),
                },
                Param::This(tp) => HirParam::This {
                    kind: match tp.passing_kind {
                        ParamPassingKind::RefConst => ThisPassingKind::RefConst,
                        ParamPassingKind::RefMut => ThisPassingKind::RefMut,
                        ParamPassingKind::MutSafePtr => ThisPassingKind::MutSafePtr,
                        ParamPassingKind::MutUnsafePtr => ThisPassingKind::MutUnsafePtr,
                        ParamPassingKind::ConstUnsafePtr => ThisPassingKind::ConstUnsafePtr,
                        ParamPassingKind::ConstSafePtr => ThisPassingKind::ConstSafePtr,
                        ParamPassingKind::Move => ThisPassingKind::Move,
                        ParamPassingKind::MoveMut => ThisPassingKind::MoveMut,
                        ParamPassingKind::MultiPlace => ThisPassingKind::MultiPlace,
                        ParamPassingKind::RefAlias => ThisPassingKind::RefAlias,
                    },
                    multi_place: self.lower_multi_place(tp.multi_place),
                    span: tp.span,
                },
            })
            .collect()
    }

    pub(super) fn lower_struct_decl(&mut self, c: StructDecl<'a, 'bump>) -> HirStruct<'a, 'bump> {
        let generics: Option<&[HirGeneric]> =
            self.lower_generics_slice(c.generics.unwrap_or_default());

        if let Some(gs) = generics {
            for g in gs {
                self.add_generic_param(g.name);
            }
        }

        let mangled = self.ctx.mangle_type_name(c.name);
        let own_args: Vec<HirType<'a, 'bump>> = generics
            .map(|gs| {
                gs.iter()
                    .map(|g| HirType::generic(g.name, g.span))
                    .collect()
            })
            .unwrap_or_default();
        let prev_this = self.ctx.current_this_type.replace(Some(HirType {
            kind: HirTypeKind::Struct {
                name: mangled,
                unmangled_name: c.name,
                field_types: &[], // avoids a recursive type; the registry resolves by name
                type_args: self.ctx.bump.alloc_slice(&own_args),
            },
            span: SourceSpan::default(), // TODO: If horrible source spans show up, investigate this
        }));

        let fields_vec: Vec<HirField<'a, 'bump>> = c
            .params
            .unwrap_or_default()
            .iter()
            .map(|p| self.lower_field(p))
            .collect();
        let fields = self.ctx.bump.alloc_slice(&fields_vec);
        self.ctx.current_this_type.replace(prev_this);

        if let Some(gs) = generics {
            for g in gs {
                self.remove_generic_param(g.name);
            }
        }

        HirStruct {
            name: mangled,
            visibility: c.visibility,
            generics,
            fields,
            unmangled_name: c.name,
            span: c.span,
            name_span: c.name_span,
        }
    }

    fn lower_field(&self, p: &Param<'a, 'bump>) -> HirField<'a, 'bump> {
        match p {
            Param::Normal(p) => HirField {
                name: p.name,
                field_type: self.lower_type(&p.type_annotation, p.span),
                visibility: p.visibility,
                manual: p.manual,
                span: p.span,
            },
            Param::This(_) => panic!("`this` parameter is not allowed in a struct"),
        }
    }

    pub fn lower_interface_decl(&mut self, i: InterfaceDecl<'a, 'bump>) -> HirInterface<'a, 'bump> {
        let is_builtin = self.ctx.known_type(i.name).is_some();

        let interface_name =
            if is_builtin && !self.ctx.interfaces.read().unwrap().contains_key(&i.name) {
                i.name
            } else {
                self.mangle_with_module_path(i.name)
            };

        let methods_vec: Vec<HirFunc<'a, 'bump>> = i
            .methods
            .unwrap_or_default()
            .into_iter()
            .map(|f| {
                let mut func = self.lower_func_body_from_proto(f, Some(i.name));

                func.impl_target = Some(interface_name);
                func
            })
            .collect();
        let methods = self.ctx.bump.alloc_slice(&methods_vec);
        let generics: Option<&[HirGeneric]> =
            self.lower_generics_slice(i.generics.unwrap_or_default());

        HirInterface {
            name: interface_name,
            visibility: i.visibility,
            is_unsafe: i.is_unsafe,
            methods: if methods.is_empty() {
                None
            } else {
                Some(methods)
            },
            generics: if generics.is_none() {
                None
            } else {
                Some(generics.unwrap())
            },
            unmangled_name: i.name,
            span: i.span,
            name_span: i.name_span,
            declaring_module_idx: self.ctx.module_idx,
        }
    }

    pub(super) fn lower_impl_decl(
        &mut self,
        i: ir::ast::ImplDecl<'a, 'bump>,
    ) -> HirImpl<'a, 'bump> {
        let generics: Option<&[HirGeneric]> =
            self.lower_generics_slice(i.generics.unwrap_or_default());

        if let Some(gs) = generics {
            for g in gs {
                self.add_generic_param(g.name);
            }
        }

        let (target_key, target_kind) = match self.resolve_impl_target(&i.target, i.span) {
            Some(found) => found,
            None => {
                self.ctx.record_error(
                    format!(
                        "invalid `impl` target `{:?}`: expected a struct, primitive, or slice/array type",
                        i.target.kind
                    ),
                    i.span,
                );
                (StrId::from_static("<error>"), ImplTargetKind::UserType)
            }
        };
        let target_generics = self.lower_impl_type_args(&i.target, i.span);

        let (interface_key, interface_generics) = match &i.interface {
            Some(iface_ty) => match iface_ty.struct_name_path() {
                Some((iface_name, iface_path)) => {
                    let iface_key = self
                        .ctx
                        .resolve_type_path_name(iface_path, iface_name, i.span);
                    (Some(iface_key), self.lower_impl_type_args(iface_ty, i.span))
                }
                None => {
                    self.ctx.record_error(
                        format!(
                            "`by` clause must name an interface type, found `{:?}`",
                            iface_ty.kind
                        ),
                        i.span,
                    );
                    (None, None)
                }
            },
            None => (None, None),
        };

        let generic_names: Vec<StrId> = generics
            .map(|gs| gs.iter().map(|g| g.name).collect())
            .unwrap_or_default();
        let self_ty =
            self.impl_self_type(&i.target, target_key, target_kind, &generic_names, i.span);

        let methods_vec: Vec<HirFunc<'a, 'bump>> = i
            .methods
            .unwrap_or_default()
            .into_iter()
            .map(|f| {
                let prev_self = self.ctx.current_this_type.replace(Some(self_ty));
                let mut func = self.lower_func_body_from_proto(f, Some(target_key));
                self.ctx.current_this_type.replace(prev_self);
                func.generics = Self::merge_generics(generics, func.generics, self.ctx.bump);
                func
            })
            .collect();
        let methods = self.ctx.bump.alloc_slice(&methods_vec);

        for m in methods.iter() {
            self.ctx.functions.write().unwrap().insert(m.name, *m);
        }

        if let Some(gs) = generics {
            for g in gs {
                self.remove_generic_param(g.name);
            }
        }

        HirImpl {
            generics: generics.filter(|g| !g.is_empty()),
            interface: interface_key,
            interface_generics,
            target: target_key,
            target_generics,
            methods: if methods.is_empty() {
                None
            } else {
                Some(methods)
            },
            is_unsafe: i.is_unsafe,
            span: i.span,
            target_span: i.target.span,
            interface_span: i.interface.map(|t| t.span).unwrap_or_default(),
            declaring_module_idx: self.ctx.module_idx,
        }
    }

    pub fn impl_target_self_type(
        &self,
        target_key: StrId,
        target_kind: ImplTargetKind,
        self_type_args: &[HirType<'a, 'bump>],
        span: SourceSpan<'a>,
    ) -> HirType<'a, 'bump> {
        match target_kind {
            ImplTargetKind::UserType => {
                let field_types: Vec<HirType<'a, 'bump>> = self
                    .ctx
                    .structs
                    .read()
                    .unwrap()
                    .get(&target_key)
                    .map(|c| {
                        let mut subs = ir::ir_hasher::FxHashMap::default();
                        if let Some(generics) = c.generics {
                            for (param, arg) in generics.iter().zip(self_type_args.iter()) {
                                subs.insert(param.name, *arg);
                            }
                        }
                        c.fields
                            .iter()
                            .map(|f| {
                                crate::hir_lowerer::monomorphization::substitute_type(
                                    &f.field_type,
                                    &subs,
                                    self.ctx.bump,
                                )
                            })
                            .collect()
                    })
                    .unwrap_or_default();

                HirType {
                    kind: HirTypeKind::Struct {
                        name: target_key,
                        unmangled_name: self
                            .ctx
                            .structs
                            .read()
                            .unwrap()
                            .get(&target_key)
                            .map(|s_ty| s_ty.unmangled_name)
                            .unwrap_or_default(),
                        field_types: self.ctx.bump.alloc_slice(&field_types),
                        type_args: self.ctx.bump.alloc_slice(self_type_args),
                    },
                    span,
                }
            }
            ImplTargetKind::Primitive => primitive_hir_type(target_key, span)
                .expect("registered primitive impl target must map to a primitive HirType"),
            ImplTargetKind::Slice { element } => {
                let elem_ty = match element {
                    Some(e) => primitive_hir_type(e, span).unwrap_or(HirType::generic(e, span)),

                    None => HirType::void(span),
                };
                HirType::slice(self.ctx.bump.alloc_value(elem_ty), span)
            }
        }
    }

    pub fn lower_impl_type_args(
        &self,
        ty: &ir::ast::Type<'a, 'bump>,
        span: SourceSpan<'a>,
    ) -> Option<&'bump [HirType<'a, 'bump>]> {
        let ir::ast::TypeKind::Struct { generics, .. } = ty.kind else {
            return None;
        };
        if generics.is_empty() {
            return None;
        }
        let lowered: Vec<HirType> = generics.iter().map(|g| self.lower_type(g, span)).collect();
        Some(self.ctx.bump.alloc_slice(&lowered))
    }

    fn merge_generics<'x>(
        impl_generics: Option<&'bump [HirGeneric<'a, 'bump>]>,
        method_generics: Option<&'bump [HirGeneric<'a, 'bump>]>,
        bump: &'bump GrowableAtomicBump<'bump>,
    ) -> Option<&'bump [HirGeneric<'a, 'bump>]> {
        match (impl_generics, method_generics) {
            (None, m) => m,
            (i, None) => i,
            (Some(i), Some(m)) => {
                let mut combined: Vec<HirGeneric> = Vec::with_capacity(i.len() + m.len());
                combined.extend_from_slice(i);
                combined.extend_from_slice(m);
                Some(bump.alloc_slice(&combined))
            }
        }
    }

    pub(super) fn lower_enum_decl(&self, e: ir::ast::EnumDecl<'a, '_>) -> HirEnum<'a, 'bump> {
        let generics: Option<&[HirGeneric]> =
            self.lower_generics_slice(e.generics.unwrap_or_default());

        if let Some(gs) = generics {
            for g in gs {
                self.add_generic_param(g.name);
            }
        }

        let mangled = self.ctx.mangle_type_name(e.name);
        let own_args: Vec<HirType<'a, 'bump>> = generics
            .map(|gs| {
                gs.iter()
                    .map(|g| HirType::generic(g.name, g.span))
                    .collect()
            })
            .unwrap_or_default();
        let prev_this = self.ctx.current_this_type.replace(Some(HirType {
            kind: HirTypeKind::Enum {
                name: mangled,
                unmangled_name: e.name,
                type_args: self.ctx.bump.alloc_slice(&own_args),
                variants: &[],
            },
            span: SourceSpan::default(), // TODO: If horrible source spans show up, investigate this
        }));

        let variants_vec: Vec<HirEnumVariant<'a, 'bump>> = e
            .variants
            .into_iter()
            .map(|v| {
                let fields_vec: Vec<HirField<'a, 'bump>> = v
                    .fields
                    .into_iter()
                    .map(|f| {
                        let field_type = self.lower_type(&f.field_type, f.span);
                        HirField {
                            name: f.name,
                            field_type,
                            visibility: f.visibility,
                            manual: f.manual,
                            span: f.span,
                        }
                    })
                    .collect();
                let fields = self.ctx.bump.alloc_slice(&fields_vec);
                HirEnumVariant {
                    name: v.name,
                    fields,
                    span: v.span,
                }
            })
            .collect();
        let variants: &[HirEnumVariant<'a, 'bump>] = self.ctx.bump.alloc_slice(&variants_vec);
        self.ctx.current_this_type.replace(prev_this);

        if let Some(gs) = generics {
            for g in gs {
                self.remove_generic_param(g.name);
            }
        }

        HirEnum {
            name: mangled,
            visibility: e.visibility,
            generics,
            variants,
            unmangled_name: e.name,
            span: e.span,
            name_span: e.name_span,
        }
    }

    pub(super) fn lower_const_stmt(&self, c: ast::ConstStmt<'a, '_>) -> ConstStmt<'a, 'bump> {
        let in_body = self.in_body();
        if !in_body {
            self.enter_addr(c.value as *const _ as usize);
        }
        let value = self.lower_expr(c.value);
        let annotated = !matches!(c.type_annotation.kind, ir::ast::TypeKind::Infer);

        let from_inference = if annotated {
            None
        } else if in_body {
            self.inferred_local_ty(c.ident, c.span)
        } else {
            self.current_entry().map(|e| e.types.ret)
        }
        .filter(|g| !g.has_error())
        .map(|g| self.hir_type_of(g, c.span));
        if !in_body {
            self.leave_body();
        }

        let ty = if annotated {
            self.lower_type(&c.type_annotation, c.span)
        } else if let Some(t) = from_inference {
            t
        } else {
            self.ctx
                .type_fallbacks
                .set(self.ctx.type_fallbacks.get() + 1);
            self.infer_type(&value)
        };
        self.ctx.variable_types.borrow_mut().insert(c.ident, ty);
        ConstStmt {
            name: c.ident,
            ty,
            value,
            visibility: c.visibility,
        }
    }

    pub(super) fn make_error_function(&self, func: FuncDecl<'a, 'bump>) -> HirFunc<'a, 'bump> {
        let name = StrId(intern_fmt!(self.ctx.context, "{}_error", func.name));
        HirFunc {
            name, // no one cares if an error function's name is semi-unmangled
            function_metadata: func.function_metadata,
            generics: None,
            params: Some(self.ctx.bump.alloc_slice(&[])),
            return_type: None,
            body: None,
            unmangled_name: name,
            declaring_module_idx: self.ctx.module_idx,
            impl_target: None,
            span: func.span,
            name_span: func.name_span,
            ensures: &[],
            return_binders: &[],
        }
    }

    pub(crate) fn lower_multi_place(
        &self,
        multi_place: Option<&[EffectAccess<'a, 'bump>]>,
    ) -> Option<&'bump [HirEffectAccess<'bump>]> {
        multi_place.map(|ast_mps| {
            let mut hir_mps = Vec::with_capacity(ast_mps.len());
            for ast_mp in ast_mps {
                let hir_path: Vec<HirEffectSegment<'bump>> = ast_mp
                    .path
                    .iter()
                    .map(|seg| match seg {
                        EffectSegment::Field(str_id) => HirEffectSegment::Field(*str_id),
                        EffectSegment::Index(expr) => {
                            HirEffectSegment::Index(self.lower_effect_index_key(expr))
                        }
                    })
                    .collect();

                hir_mps.push(HirEffectAccess {
                    ref_kind: Self::lower_ref_kind(ast_mp.ref_kind),
                    path: self.ctx.bump.alloc_slice(&hir_path),
                });
            }
            self.ctx.bump.alloc_slice(&hir_mps)
        })
    }

    fn lower_effect_index_key(&self, expr: &ir::ast::Expr<'a, 'bump>) -> EffectIndexKey<'bump> {
        if let ir::ast::Expr::Number { value, .. } = expr {
            return EffectIndexKey::Const(*value);
        }
        let this_id = StrId::from_static("this");
        match Self::ast_static_field_path(expr, this_id) {
            Some((root, path)) => EffectIndexKey::Place {
                root,
                path: self.ctx.bump.alloc_slice(&path),
            },
            None => EffectIndexKey::Dynamic,
        }
    }

    fn ast_static_field_path(
        expr: &ir::ast::Expr<'a, 'bump>,
        this_id: StrId,
    ) -> Option<(StrId, Vec<StrId>)> {
        match expr {
            ir::ast::Expr::Ident { name, .. } => Some((*name, Vec::new())),
            ir::ast::Expr::This { .. } => Some((this_id, Vec::new())),
            ir::ast::Expr::FieldAccess { object, field, .. }
            | ir::ast::Expr::Get { object, field, .. } => {
                let (root, mut path) = Self::ast_static_field_path(object, this_id)?;
                path.push(*field);
                Some((root, path))
            }
            _ => None,
        }
    }
}
