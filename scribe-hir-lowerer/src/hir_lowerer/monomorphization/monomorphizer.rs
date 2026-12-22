use ir::hir_utils::hir_contains_this;
use ir::span::SourceSpan;
use smallvec::SmallVec;
use std::cell::{Cell, RefCell};
use std::sync::{Arc, RwLock};
use zetaruntime::arena::GrowableAtomicBump;

use crate::hir_lowerer::LoweringCtx;
use crate::hir_lowerer::monomorphization::anon_types::{
    anon_names, emit_new_anon_items, mentions_anon,
};
use crate::hir_lowerer::monomorphization::assertions::peel_to_struct;

#[cfg(debug_assertions)]
use crate::hir_lowerer::monomorphization::assertions::contains_unresolved_generic;

use super::naming::suffix_for_subs;
use super::type_substitution::substitute_type;
use ir::hir::{
    Hir, HirEnumVariant, HirExpr, HirField, HirFunc, HirGeneric, HirModule, HirParam, HirType,
    HirTypeKind, StrId,
};
use ir::ir_hasher::{FxHashMap, HashMap};
use zetaruntime::string_pool::StringPool;

pub(crate) struct FnScope<'a, 'bump> {
    variables: FxHashMap<StrId, HirType<'a, 'bump>>,
    params: FxHashMap<StrId, HirType<'a, 'bump>>,
    ret: Option<HirType<'a, 'bump>>,
}

pub struct Monomorphizer<'a, 'bump, 'ctx> {
    pub(crate) instantiated_functions: Arc<RwLock<FxHashMap<(StrId, StrId), StrId>>>,
    pub(crate) instantiated_structs: Arc<RwLock<FxHashMap<(StrId, StrId), StrId>>>,
    pub(crate) instantiated_struct_origins:
        Arc<RwLock<FxHashMap<StrId, (StrId, Vec<HirType<'a, 'bump>>)>>>,
    pub(crate) instantiated_enums: Arc<RwLock<FxHashMap<(StrId, StrId), StrId>>>,
    pub(crate) instantiated_enum_origins:
        Arc<RwLock<FxHashMap<StrId, (StrId, Vec<HirType<'a, 'bump>>)>>>,
    pub(crate) current_return_type: RefCell<Option<HirType<'a, 'bump>>>,
    pub(crate) functions: Arc<RwLock<FxHashMap<StrId, HirFunc<'a, 'bump>>>>,
    pub(crate) bump: &'bump GrowableAtomicBump<'bump>,
    pub(crate) context: Arc<StringPool>,
    pub(crate) ctx: &'ctx mut LoweringCtx<'a, 'bump>,
    pub(crate) current_this: RefCell<Option<HirType<'a, 'bump>>>,
    pub(crate) current_params: RefCell<FxHashMap<StrId, HirType<'a, 'bump>>>,
    pub(crate) env_structs: FxHashMap<StrId, StrId>,
    pub(crate) unify_fallbacks: std::cell::Cell<usize>,
}

impl<'a, 'bump, 'ctx> Monomorphizer<'a, 'bump, 'ctx> {
    pub fn new(
        context: Arc<StringPool>,
        bump: &'bump GrowableAtomicBump<'bump>,
        functions: Arc<RwLock<FxHashMap<StrId, HirFunc<'a, 'bump>>>>,
        ctx: &'ctx mut LoweringCtx<'a, 'bump>,
        instantiated_functions: Arc<RwLock<FxHashMap<(StrId, StrId), StrId>>>,
        instantiated_structs: Arc<RwLock<FxHashMap<(StrId, StrId), StrId>>>,
        instantiated_struct_origins: Arc<
            RwLock<FxHashMap<StrId, (StrId, Vec<HirType<'a, 'bump>>)>>,
        >,
        instantiated_enums: Arc<RwLock<FxHashMap<(StrId, StrId), StrId>>>,
        instantiated_enum_origins: Arc<RwLock<FxHashMap<StrId, (StrId, Vec<HirType<'a, 'bump>>)>>>,
        env_structs: FxHashMap<StrId, StrId>,
    ) -> Self {
        Self {
            instantiated_functions,
            instantiated_structs,
            instantiated_enums,
            instantiated_enum_origins,
            instantiated_struct_origins,
            functions,
            bump,
            context,
            ctx,
            current_this: RefCell::new(None),
            current_return_type: RefCell::new(None),
            current_params: RefCell::new(FxHashMap::default()),
            env_structs,
            unify_fallbacks: Cell::default(),
        }
    }

    pub fn run(&mut self, module: HirModule<'a, 'bump>) -> HirModule<'a, 'bump> {
        self.ctx.named_imports.borrow_mut().clear();
        self.ctx.imported_modules.borrow_mut().clear();
        for import_path in module.imports {
            let Some(target_idx) = self
                .ctx
                .dep_graph
                .borrow()
                .get_graph()
                .resolve_module_path(import_path.path)
            else {
                continue;
            };
            match import_path.member {
                None => {
                    if let Some(&last) = import_path.path.last() {
                        self.ctx
                            .imported_modules
                            .borrow_mut()
                            .insert(last, target_idx);
                    }
                }
                Some(member) => {
                    self.ctx
                        .named_imports
                        .borrow_mut()
                        .insert(member, target_idx);
                }
            }
        }

        let anon_before = anon_names(self.ctx);

        let empty_subs: FxHashMap<StrId, HirType<'a, 'bump>> = FxHashMap::default();
        let mut new_items: Vec<Hir<'a, 'bump>> = Vec::with_capacity(module.items.len());

        for item in module.items {
            match item {
                Hir::Func(f) => {
                    let mut functions = self.functions.write().unwrap();
                    if !functions.contains_key(&f.name) {
                        functions.insert(f.name, (**f).clone());
                    }
                }
                _ => {}
            }
        }

        for item in module.items {
            match item {
                Hir::Func(f) => {
                    let prev_module_idx =
                        std::mem::replace(&mut self.ctx.module_idx, f.declaring_module_idx);

                    let mut new_func = (*f).clone();
                    if new_func.generics.is_none() {
                        if let Some(params) = new_func.params {
                            let new_params: Vec<HirParam> = params
                                .iter()
                                .map(|p| match p {
                                    HirParam::Normal {
                                        name,
                                        param_type,
                                        multi_place,
                                        span,
                                    } => {
                                        let s =
                                            substitute_type(param_type, &empty_subs, &self.bump);
                                        HirParam::Normal {
                                            name: *name,
                                            param_type: self.instantiate_type_recursively(s, *span),
                                            multi_place: *multi_place,
                                            span: *span,
                                        }
                                    }
                                    HirParam::This {
                                        kind,
                                        span,
                                        multi_place,
                                    } => HirParam::This {
                                        kind: *kind,
                                        span: *span,
                                        multi_place: *multi_place,
                                    },
                                })
                                .collect();
                            new_func.params = Some(self.bump.alloc_slice(&new_params));
                        }
                        new_func.return_type = new_func.return_type.map(|rt| {
                            let s = substitute_type(&rt, &empty_subs, &self.bump);
                            self.instantiate_type_recursively(s, new_func.span)
                        });

                        if let Some(body) = new_func.body {
                            let prev_module_idx = self.ctx.module_idx;
                            self.ctx.module_idx = f.declaring_module_idx;

                            // TODO: this should give field types, and unmangled names. This is a bug that affects `sizeof` and `type_name`
                            let this_ty = f.impl_target.map(|name| HirType {
                                kind: HirTypeKind::Struct {
                                    name,
                                    unmangled_name: name,
                                    field_types: &[],
                                    type_args: &[],
                                },
                                span: new_func
                                    .params
                                    .map(|params| params.first())
                                    .flatten()
                                    .map(|p| p.get_span())
                                    .unwrap_or(SourceSpan::default()),
                            });
                            let prev_this = self.current_this.replace(this_ty);
                            let scope = self.enter_fn_scope(new_func.params, new_func.return_type);

                            let new_body = self.monomorphize_stmt(&body, &empty_subs);

                            self.exit_fn_scope(scope);
                            self.current_this.replace(prev_this);
                            new_func.body = Some(*self.bump.alloc_value_immutable(new_body));
                            self.ctx.module_idx = prev_module_idx;
                        }
                    }
                    new_items.push(Hir::Func(self.bump.alloc_value_immutable(new_func)));
                    self.ctx.module_idx = prev_module_idx;
                }
                Hir::Interface(iface) => {
                    let prev_module_idx =
                        std::mem::replace(&mut self.ctx.module_idx, iface.declaring_module_idx);

                    let mut new_iface = (*iface).clone();
                    if new_iface.generics.is_none() {
                        if let Some(methods) = new_iface.methods {
                            let mut new_methods = Vec::with_capacity(methods.len());
                            for m in methods.iter() {
                                let mut nm = m.clone();
                                if nm.generics.is_none() {
                                    if let Some(params) = nm.params {
                                        let new_params: Vec<HirParam> = params
                                            .iter()
                                            .map(|p| match p {
                                                HirParam::Normal {
                                                    name,
                                                    param_type,
                                                    multi_place,
                                                    span,
                                                } => HirParam::Normal {
                                                    name: *name,
                                                    param_type: self.instantiate_type_recursively(
                                                        *param_type,
                                                        *span,
                                                    ),
                                                    multi_place: *multi_place,
                                                    span: *span,
                                                },
                                                HirParam::This {
                                                    kind,
                                                    span,
                                                    multi_place,
                                                } => HirParam::This {
                                                    kind: *kind,
                                                    multi_place: *multi_place,
                                                    span: *span,
                                                },
                                            })
                                            .collect();
                                        nm.params = Some(self.bump.alloc_slice(&new_params));
                                    }
                                    if let Some(body) = nm.body {
                                        let prev_module_idx = self.ctx.module_idx;
                                        self.ctx.module_idx = m.declaring_module_idx;

                                        let return_type_for_body = nm.return_type.map(|ret_ty| {
                                            substitute_type(&ret_ty, &empty_subs, &self.bump)
                                        });

                                        let this_ty = HirType {
                                            kind: HirTypeKind::Struct {
                                                name: new_iface.name,
                                                unmangled_name: new_iface.unmangled_name,
                                                field_types: &[],
                                                type_args: &[],
                                            },
                                            span: nm
                                                .params
                                                .map(|params| params.first())
                                                .flatten()
                                                .map(|p| p.get_span())
                                                .unwrap_or(SourceSpan::default()),
                                        };
                                        let prev_this = self.current_this.replace(Some(this_ty));
                                        let scope =
                                            self.enter_fn_scope(nm.params, return_type_for_body);
                                        let new_body = self.monomorphize_stmt(&body, &empty_subs);
                                        self.exit_fn_scope(scope);
                                        self.current_this.replace(prev_this);

                                        nm.body = Some(*self.bump.alloc_value_immutable(new_body));
                                        nm.return_type = return_type_for_body.map(|ty| {
                                            self.instantiate_type_recursively(ty, nm.span)
                                        });

                                        self.ctx.module_idx = prev_module_idx;
                                    } else {
                                        nm.return_type = nm.return_type.map(|rt| {
                                            self.instantiate_type_recursively(rt, nm.span)
                                        });
                                    }
                                }
                                new_methods.push(nm);
                            }
                            new_iface.methods = Some(self.bump.alloc_slice(&new_methods));
                        }
                    }
                    new_items.push(Hir::Interface(self.bump.alloc_value_immutable(new_iface)));

                    self.ctx.module_idx = prev_module_idx;
                }

                Hir::Struct(s)
                    if self.env_structs.contains_key(&s.name)
                        || (s.generics.is_none()
                            && s.fields.iter().any(|f| mentions_anon(&f.field_type))) =>
                {
                    let new_fields: Vec<HirField<'a, 'bump>> = s
                        .fields
                        .iter()
                        .map(|f| {
                            let sub = substitute_type(&f.field_type, &empty_subs, &self.bump);
                            HirField {
                                name: f.name,
                                field_type: self
                                    .instantiate_type_recursively(sub, Default::default()),
                                visibility: f.visibility,
                                manual: f.manual,
                                span: f.span,
                            }
                        })
                        .collect();
                    let mut ns = (**s).clone();
                    ns.fields = self.bump.alloc_slice(&new_fields);
                    self.ctx
                        .structs
                        .write()
                        .unwrap()
                        .insert(ns.name, ns.clone());
                    new_items.push(Hir::Struct(self.bump.alloc_value_immutable(ns)));
                }

                Hir::Impl(i) => {
                    let prev_module_idx =
                        std::mem::replace(&mut self.ctx.module_idx, i.declaring_module_idx);

                    let mut new_impl = (*i).clone();
                    if new_impl.generics.is_none() {
                        if let Some(methods) = new_impl.methods {
                            let mut new_methods = Vec::with_capacity(methods.len());
                            for m in methods.iter() {
                                if m.generics.is_some() {
                                    continue;
                                }

                                let mut nm = m.clone();

                                if nm.generics.is_none() {
                                    if let Some(params) = nm.params {
                                        let new_params: Vec<HirParam> = params
                                            .iter()
                                            .map(|p| match p {
                                                HirParam::Normal {
                                                    name,
                                                    param_type,
                                                    multi_place,
                                                    span,
                                                } => {
                                                    let substituted = substitute_type(
                                                        param_type,
                                                        &empty_subs,
                                                        &&self.bump,
                                                    );
                                                    HirParam::Normal {
                                                        name: *name,
                                                        param_type: self
                                                            .instantiate_type_recursively(
                                                                substituted,
                                                                *span,
                                                            ),
                                                        multi_place: *multi_place,
                                                        span: *span,
                                                    }
                                                }
                                                HirParam::This {
                                                    kind,
                                                    span,
                                                    multi_place,
                                                } => HirParam::This {
                                                    kind: *kind,
                                                    span: *span,
                                                    multi_place: *multi_place,
                                                },
                                            })
                                            .collect();
                                        nm.params = Some(self.bump.alloc_slice(&new_params));
                                    }

                                    if let Some(body) = nm.body {
                                        let prev_module_idx = self.ctx.module_idx;
                                        self.ctx.module_idx = m.declaring_module_idx;

                                        let return_type_for_body = nm.return_type.map(|ret_ty| {
                                            substitute_type(&ret_ty, &empty_subs, &self.bump)
                                        });

                                        // TODO: this should give field types, and unmangled names. This is a bug that affects `sizeof` and `type_name`
                                        let this_ty = HirType {
                                            kind: HirTypeKind::Struct {
                                                name: new_impl.target,
                                                unmangled_name: new_impl.target,
                                                field_types: &[],
                                                type_args: &[],
                                            },
                                            span: nm
                                                .params
                                                .map(|params| params.first())
                                                .flatten()
                                                .map(|p| p.get_span())
                                                .unwrap_or(SourceSpan::default()),
                                        };
                                        let prev_this = self.current_this.replace(Some(this_ty));
                                        let scope =
                                            self.enter_fn_scope(nm.params, return_type_for_body);
                                        let new_body = self.monomorphize_stmt(&body, &empty_subs);
                                        self.exit_fn_scope(scope);
                                        self.current_this.replace(prev_this);

                                        nm.body = Some(*self.bump.alloc_value_immutable(new_body));
                                        nm.return_type = return_type_for_body.map(|ty| {
                                            self.instantiate_type_recursively(ty, nm.span)
                                        });

                                        self.ctx.module_idx = prev_module_idx;
                                    }
                                }
                                new_methods.push(nm);
                            }
                            new_impl.methods = Some(self.bump.alloc_slice(&new_methods));
                        }
                    }
                    new_items.push(Hir::Impl(self.bump.alloc_value_immutable(new_impl)));

                    self.ctx.module_idx = prev_module_idx;
                }
                other => new_items.push(*other),
            }
        }

        emit_new_anon_items(self.ctx, &anon_before, self.bump, &mut new_items);

        new_items.retain(|hir| match hir {
            Hir::Func(hir_func) => hir_func.generics.is_none(),
            Hir::Struct(hir_struct) => hir_struct.generics.is_none(),
            Hir::Interface(hir_interface) => hir_interface.generics.is_none(),
            Hir::Impl(hir_impl) => hir_impl.generics.is_none(),
            Hir::Enum(hir_enum) => hir_enum.generics.is_none(),
            _ => true,
        });

        #[cfg(debug_assertions)]
        {
            self.assert_fully_monomorphized(&new_items);
            self.assert_closures_fully_concrete(&new_items);
        }

        HirModule {
            name: module.name,
            imports: module.imports,
            items: self.bump.alloc_slice(&new_items),
        }
    }

    pub fn monomorphize_function<'subs>(
        &mut self,
        func: &HirFunc<'a, 'bump>,
        substitutions: &'subs FxHashMap<StrId, HirType<'a, 'bump>>,
    ) -> Option<StrId> {
        if let Some(type_params) = func.generics {
            if let Some(missing) = type_params
                .iter()
                .find(|p| !substitutions.contains_key(&p.name))
            {
                panic!(
                    "cannot monomorphize `{}`: type parameter `{}` has no substitution (have: {:?})",
                    func.name,
                    missing.name,
                    substitutions.keys().collect::<Vec<_>>()
                );
            }
        }

        #[cfg(debug_assertions)]
        if let Some((bad_param, bad_ty)) = substitutions
            .iter()
            .find(|(_, ty)| contains_unresolved_generic(ty))
        {
            panic!(
                "cannot monomorphize `{}`: substitution for type parameter `{}` is still generic ({:?}). \
                 This means an unresolved generic leaked into `substitutions` from an outer scope \
                 without being resolved via `substitute_type(_, outer_subs, ...)` first at function {}",
                func.name, bad_param, bad_ty, func.span
            );
        }

        let normalized: FxHashMap<StrId, HirType<'a, 'bump>> = substitutions
            .iter()
            .map(|(k, v)| (*k, self.instantiate_type_recursively(*v, func.span)))
            .collect();
        let substitutions = &normalized;

        let is_method = func.impl_target.is_some()
            || func
                .params
                .is_some_and(|ps| matches!(ps.first(), Some(HirParam::This { .. })));
        // Free functions never see a `this`, even when instantiated from inside a method.
        let this_for_key: Option<HirType<'a, 'bump>> = if is_method {
            *self.current_this.borrow()
        } else {
            None
        };

        let orig_name = func.name;
        let self_is_redundant = this_for_key.is_some_and(|t| match peel_to_struct(&t).kind {
            HirTypeKind::Struct {
                name, type_args, ..
            }
            | HirTypeKind::Enum {
                name, type_args, ..
            } => {
                type_args.is_empty()
                    && !self
                        .instantiated_struct_origins
                        .read()
                        .unwrap()
                        .contains_key(&name)
                    && !self
                        .instantiated_enum_origins
                        .read()
                        .unwrap()
                        .contains_key(&name)
            }
            _ => false,
        });

        let suffix = match this_for_key {
            Some(this_ty) if !self_is_redundant => {
                let mut keyed = substitutions.clone();
                keyed.insert(StrId::from_static("Self"), this_ty);
                suffix_for_subs(self.context.clone(), &keyed)
            }
            _ => suffix_for_subs(self.context.clone(), substitutions),
        };
        let key = (orig_name, suffix.clone());

        let prev_module_idx =
            std::mem::replace(&mut self.ctx.module_idx, func.declaring_module_idx);

        let mut new_func = func.clone();
        self.apply_substitutions_to_func(&mut new_func, substitutions, func.span);

        if let Some(self_ty) = this_for_key {
            if let Some(params) = new_func.params {
                let p: Vec<HirParam> = params
                    .iter()
                    .map(|p| match p {
                        HirParam::Normal {
                            name,
                            param_type,
                            multi_place,
                            span,
                        } => HirParam::Normal {
                            name: *name,
                            param_type: replace_this(param_type, &self_ty, self.bump, *span),
                            multi_place: *multi_place,
                            span: *span,
                        },
                        other => *other,
                    })
                    .collect();
                new_func.params = Some(self.bump.alloc_slice(&p));
            }
            new_func.return_type = new_func
                .return_type
                .map(|t| replace_this(&t, &self_ty, self.bump, t.span));
        }

        if new_func.impl_target.is_some() {
            if let Some(ref self_ty) = this_for_key {
                if let HirTypeKind::Struct { name, .. } | HirTypeKind::Enum { name, .. } =
                    peel_to_struct(self_ty).kind
                {
                    new_func.impl_target = Some(name);
                }
            }
        }

        const UNDERSCORE_LEN: usize = 1;
        let mut small_vec: SmallVec<u8, 32> =
            SmallVec::with_capacity(orig_name.len() + UNDERSCORE_LEN + suffix.len());

        small_vec.extend_from_slice(orig_name.as_bytes());
        small_vec.push(b'_');
        small_vec.extend_from_slice(suffix.as_bytes());

        let new_name = StrId(self.context.intern_bytes(small_vec.as_slice()));

        new_func.name = new_name;

        self.instantiated_functions
            .write()
            .unwrap()
            .insert(key, new_name);
        self.functions
            .write()
            .unwrap()
            .insert(new_name, new_func.clone());

        let mut param_map: FxHashMap<StrId, HirType> = FxHashMap::default();
        if let Some(params) = new_func.params {
            for p in params.iter() {
                if let HirParam::Normal {
                    name, param_type, ..
                } = p
                {
                    param_map.insert(*name, *param_type);
                }
            }
        }
        let prev_params = self.current_params.replace(param_map);
        let prev_this = self.current_this.replace(this_for_key);
        let prev_return_type = self.current_return_type.replace(new_func.return_type);
        let prev_variable_types = std::mem::take(&mut *self.ctx.variable_types.borrow_mut());

        if let Some(body) = new_func.body {
            let new_body = self.monomorphize_stmt(&body, substitutions);
            new_func.body = Some(*self.bump.alloc_value_immutable(new_body));
        }

        self.current_params.replace(prev_params);
        self.current_this.replace(prev_this);
        self.current_return_type.replace(prev_return_type);
        *self.ctx.variable_types.borrow_mut() = prev_variable_types;

        self.functions.write().unwrap().insert(new_name, new_func);
        self.ctx.module_idx = prev_module_idx;

        Some(new_name)
    }

    /// A hoisted closure literal is `StructInit { name: __closure_env_N }`. Its
    /// inferred type is a `Fn`, which is not what the generic must become, so this
    /// binding always wins over inference.
    pub(crate) fn bind_closure_envs(
        &self,
        type_params: &[HirGeneric<'a, 'bump>],
        declared: &[HirType<'a, 'bump>],
        args: &[HirExpr<'a, 'bump>],
        inner: &mut FxHashMap<StrId, HirType<'a, 'bump>>,
    ) {
        for (d, arg) in declared.iter().zip(args) {
            let (
                HirTypeKind::Generic(g),
                HirExpr::StructInit {
                    name,
                    type_args: None,
                    ..
                },
            ) = (d.kind, arg)
            else {
                continue;
            };
            let HirExpr::Ident(env_name, _) = &**name else {
                continue;
            };
            let is_closure_param = type_params.iter().find(|p| p.name == g).is_some_and(|p| {
                p.constraints
                    .iter()
                    .any(|c| matches!(c.kind, HirTypeKind::Lambda { .. }))
            });
            if self.env_structs.contains_key(env_name) && is_closure_param {
                inner.insert(g, self.closure_env_type(*env_name));
            }
        }
    }

    pub(crate) fn bind_generics<'subs>(
        &self,
        type_params: &[HirGeneric<'a, 'bump>],
        declared: &[HirType<'a, 'bump>],
        args: &[HirExpr<'a, 'bump>],
        type_args: Option<&[HirType<'a, 'bump>]>,
        outer: &'subs FxHashMap<StrId, HirType<'a, 'bump>>,
        inner: &mut FxHashMap<StrId, HirType<'a, 'bump>>,
    ) {
        self.bind_closure_envs(type_params, declared, args, inner);
        if let Some(targs) = type_args.filter(|t| t.len() == type_params.len()) {
            for (p, a) in type_params.iter().zip(targs) {
                if inner.contains_key(&p.name) {
                    continue;
                }
                let r = substitute_type(a, outer, &self.bump);
                #[cfg(debug_assertions)]
                if !contains_unresolved_generic(&r) {
                    inner.insert(p.name, r);
                }
            }
        }
        if inner.len() != type_params.len() {
            self.unify_fallbacks.set(self.unify_fallbacks.get() + 1);
            self.infer_missing_generics(type_params, declared, args, outer, inner);
        }
        self.infer_generics_from_closure_constraints(type_params, &inner.clone(), inner);
    }

    pub(crate) fn monomorphize_generic_call<'subs>(
        &mut self,
        func: &HirFunc<'a, 'bump>,
        name_span: SourceSpan<'a>,
        args: &[HirExpr<'a, 'bump>],
        type_args: Option<&'bump [HirType<'a, 'bump>]>,
        subs: &'subs HashMap<StrId, HirType<'a, 'bump>>,
        span: SourceSpan<'a>,
    ) -> Option<HirExpr<'a, 'bump>> {
        let (type_params, params) = (func.generics?, func.params?);
        if type_params.is_empty() {
            return None;
        }
        let declared: Vec<HirType> = params
            .iter()
            .filter_map(|p| match p {
                HirParam::Normal { param_type, .. } => Some(*param_type),
                _ => None,
            })
            .collect();
        let mut inner = FxHashMap::default();
        self.bind_generics(type_params, &declared, args, type_args, subs, &mut inner);
        if inner.len() != type_params.len() {
            return None;
        }
        let new_args: Vec<HirExpr> = args
            .iter()
            .map(|a| self.monomorphize_expr(a, subs))
            .collect();
        let new_name = self.monomorphize_function(func, &inner)?;
        Some(HirExpr::Call {
            callee: self
                .bump
                .alloc_value_immutable(HirExpr::Ident(new_name, name_span)),
            args: self.bump.alloc_slice(&new_args),
            type_args: None,
            span,
        })
    }

    fn params_map(params: Option<&[HirParam<'a, 'bump>]>) -> FxHashMap<StrId, HirType<'a, 'bump>> {
        let mut m = FxHashMap::default();
        for p in params.into_iter().flatten() {
            if let HirParam::Normal {
                name, param_type, ..
            } = p
            {
                m.insert(*name, *param_type);
            }
        }
        m
    }

    pub(crate) fn enter_fn_scope(
        &self,
        params: Option<&[HirParam<'a, 'bump>]>,
        ret: Option<HirType<'a, 'bump>>,
    ) -> FnScope<'a, 'bump> {
        FnScope {
            variables: std::mem::take(&mut *self.ctx.variable_types.borrow_mut()),
            params: self.current_params.replace(Self::params_map(params)),
            ret: self.current_return_type.replace(ret),
        }
    }

    pub(crate) fn exit_fn_scope(&self, s: FnScope<'a, 'bump>) {
        *self.ctx.variable_types.borrow_mut() = s.variables;
        self.current_params.replace(s.params);
        self.current_return_type.replace(s.ret);
    }
}

pub fn replace_this<'a, 'bump>(
    ty: &HirType<'a, 'bump>,
    self_ty: &HirType<'a, 'bump>,
    bump: &'bump GrowableAtomicBump<'bump>,
    span: SourceSpan<'a>,
) -> HirType<'a, 'bump> {
    if !hir_contains_this(ty) {
        return *ty;
    }
    let r = |t: &HirType<'a, 'bump>| replace_this(t, self_ty, bump, span);
    match ty.kind {
        HirTypeKind::This => *self_ty,
        HirTypeKind::Nullable(i) => HirType::nullable(bump.alloc_value(r(i)), span),
        HirTypeKind::Slice(i) => HirType::slice(bump.alloc_value(r(i)), span),
        HirTypeKind::Array(i, n) => HirType::array(bump.alloc_value(r(i)), n, span),
        HirTypeKind::Ref {
            inner,
            ref_kind,
            provenance,
        } => HirType {
            kind: HirTypeKind::Ref {
                inner: bump.alloc_value(r(inner)),
                ref_kind,
                provenance,
            },
            span,
        },
        HirTypeKind::SafePointer {
            inner,
            mutability_state,
        } => HirType {
            kind: HirTypeKind::SafePointer {
                inner: bump.alloc_value(r(inner)),
                mutability_state,
            },
            span,
        },
        HirTypeKind::UnsafePointer {
            inner,
            mutability_state,
        } => HirType {
            kind: HirTypeKind::UnsafePointer {
                inner: bump.alloc_value(r(inner)),
                mutability_state,
            },
            span,
        },
        HirTypeKind::OwnedPointer { inner, allocator } => HirType {
            kind: HirTypeKind::OwnedPointer {
                inner: bump.alloc_value(r(inner)),
                allocator,
            },
            span,
        },
        HirTypeKind::AnonStruct { fields } => {
            let new_fields: Vec<_> = fields
                .iter()
                .map(|f| HirField {
                    field_type: r(&f.field_type),
                    ..*f
                })
                .collect();
            HirType::anon_struct(bump.alloc_slice(&new_fields), span)
        }
        HirTypeKind::AnonEnum { variants } => {
            let new_variants: Vec<_> = variants
                .iter()
                .map(|v| {
                    let fs: Vec<_> = v
                        .fields
                        .iter()
                        .map(|f| HirField {
                            field_type: r(&f.field_type),
                            ..*f
                        })
                        .collect();
                    HirEnumVariant {
                        name: v.name,
                        fields: bump.alloc_slice(&fs),
                        span: v.span,
                    }
                })
                .collect();
            HirType::anon_enum(bump.alloc_slice(&new_variants), span)
        }

        HirTypeKind::Tuple(ts) => {
            let v: Vec<_> = ts.iter().map(r).collect();
            HirType {
                kind: HirTypeKind::Tuple(bump.alloc_slice(&v)),
                span,
            }
        }
        HirTypeKind::Struct {
            name,
            field_types,
            unmangled_name,
            type_args,
        } => {
            let a: Vec<_> = type_args.iter().map(r).collect();
            HirType {
                kind: HirTypeKind::Struct {
                    name,
                    unmangled_name,
                    field_types,
                    type_args: bump.alloc_slice(&a),
                },
                span,
            }
        }
        HirTypeKind::Enum {
            name,
            unmangled_name,
            variants,
            type_args,
        } => {
            let a: Vec<_> = type_args.iter().map(r).collect();
            HirType {
                kind: HirTypeKind::Enum {
                    name,
                    unmangled_name,
                    variants,
                    type_args: bump.alloc_slice(&a),
                },
                span,
            }
        }
        HirTypeKind::DynInterface {
            name,
            unmangled_name,
            type_args,
        } => {
            let a: Vec<_> = type_args.iter().map(r).collect();
            HirType {
                kind: HirTypeKind::DynInterface {
                    name,
                    unmangled_name,
                    type_args: bump.alloc_slice(&a),
                },
                span,
            }
        }
        HirTypeKind::Dyn { bounds } => {
            let b: Vec<_> = bounds.iter().map(r).collect();
            HirType {
                kind: HirTypeKind::Dyn {
                    bounds: bump.alloc_slice(&b),
                },
                span,
            }
        }
        HirTypeKind::Lambda {
            params,
            return_type,
        } => {
            let p: Vec<_> = params.iter().map(r).collect();
            HirType::lambda(bump.alloc_slice(&p), bump.alloc_value(r(return_type)), span)
        }
        _ => *ty,
    }
}
