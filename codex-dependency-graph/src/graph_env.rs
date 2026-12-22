use std::{
    collections::HashMap,
    hash::{DefaultHasher, Hash, Hasher},
    sync::{Arc, Mutex, MutexGuard, PoisonError, RwLock},
};

use ir::{
    ast::{Expr, MutabilityState, ParamPassingKind, RefKind, Type as AstType},
    hir::StrId,
    span::SourceSpan,
};

use crate::{
    checks::{
        BodyTypes, ExprIndex, GenericArg, InferDiag,
        env::{
            AdtInfo, AdtShape, AutoInterface, BoundSatisfactionCandidate, BuiltinField, Container,
            FieldInfo, FunctionSignature, GenericInfo, GenericLayout, GenericLayoutFrame, ImplInfo,
            ImplMethod, InterfaceImpl, LangItem, LoweredType, MethodCandidate, PLACEHOLDER_BASE,
            ParamInfo, ProgramBodyQueries, ProgramInstanceQueries, ThisMode, ValueRes, VariantInfo,
        },
        infer_func, infer_initializer,
        intrinsics::IntrinsicKind,
    },
    graph_resolver::{DeclAst, Diagnostics, Found, ItemDeclKind, TypeQueries},
    graph_type::{ArrayLength, GraphType, GraphTypeInterner, GraphTypeKind, PtrKind, StableIds},
    impl_head::ImplSlot,
    infer::{Arg, Head, InferContext, Substitution},
    nodes::{
        CycleChain, CycleKind, CycleLink, EdgeKind, ItemKey, ItemRole, ProbeKey, RefTarget,
        SymbolKind, TypeDeclKind,
    },
    program::{LangItems, Names, ProgramAccess},
    type_query::QueryKey,
};

pub struct BodyEntry<'a, 'bump> {
    pub types: Arc<BodyTypes<'a, 'bump>>,
    pub diags: Vec<InferDiag<'a, GraphType<'bump>>>,
    /// Every name lookup the inference made
    pub probes: Vec<ProbeKey>,
    pub index: Arc<ExprIndex<'a>>,
}

/// The constants being typed right now, innermost last.
type ValueStack<'a> = Vec<(ItemKey, SourceSpan<'a>)>;

type ImplHeader<'ty> = (ImplInfo<'ty>, Option<(ItemKey, Vec<GraphType<'ty>>)>);

const PROBE_SHARDS: usize = 32;

#[derive(Default)]
struct ProbeTable([Mutex<HashMap<ItemKey, Vec<ProbeKey>>>; PROBE_SHARDS]);

impl ProbeTable {
    fn shard(&self, owner: ItemKey) -> MutexGuard<'_, HashMap<ItemKey, Vec<ProbeKey>>> {
        let mut h = DefaultHasher::new();
        owner.hash(&mut h);
        self.0[h.finish() as usize % PROBE_SHARDS]
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
    }
}

pub struct Session<'c, 'a, 'ty, Graph> {
    graph: &'c Graph,
    interner: &'c GraphTypeInterner<'ty>,
    names: Names,
    lang: LangItems,

    queries: Vec<Mutex<TypeQueries<'c, 'a, 'ty, Graph>>>,
    adts: RwLock<HashMap<ItemKey, Option<Arc<AdtInfo<'ty>>>>>,
    sigs: RwLock<HashMap<ItemKey, Option<Arc<FunctionSignature<'ty>>>>>,
    layouts: RwLock<HashMap<ItemKey, Arc<GenericLayout>>>,
    bodies: RwLock<HashMap<ItemKey, Option<Arc<BodyEntry<'a, 'ty>>>>>,
    value_types: RwLock<HashMap<ItemKey, GraphType<'ty>>>,
    cycles: Mutex<Vec<CycleChain<'a>>>,
    probes: ProbeTable,
    impls: RwLock<HashMap<ItemKey, Arc<ImplHeader<'ty>>>>,

    plan_probes: Mutex<Vec<ProbeKey>>,
    consts: RwLock<HashMap<ItemKey, Arc<BodyEntry<'a, 'ty>>>>,
}

impl<'c, 'a, 'ty, G> Session<'c, 'a, 'ty, G>
where
    G: ProgramAccess<'a>,
{
    pub fn new(
        graph: &'c G,
        interner: &'c GraphTypeInterner<'ty>,
        names: Names,
        lang: LangItems,
        this_name: StrId,
    ) -> Self {
        let slots = rayon::current_num_threads() + 1;
        Self {
            graph,
            interner,
            names,
            lang,
            queries: (0..slots)
                .map(|_| Mutex::new(TypeQueries::new(graph, interner, this_name)))
                .collect(),
            adts: RwLock::default(),
            sigs: RwLock::default(),
            layouts: RwLock::default(),
            bodies: RwLock::default(),
            value_types: RwLock::default(),
            cycles: Mutex::default(),
            probes: ProbeTable::default(),
            plan_probes: Mutex::default(),
            consts: RwLock::default(),
            impls: RwLock::default(),
        }
    }

    pub fn take_diagnostics(&self) -> Diagnostics<'a> {
        let mut slots = self.queries.iter();
        let mut found = slots
            .next()
            .expect("a session has at least one query table")
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .take_diagnostics();

        for q in slots {
            let more = q
                .lock()
                .unwrap_or_else(PoisonError::into_inner)
                .take_diagnostics();
            found.types.extend(more.types);
            found.cycles.extend(more.cycles);
        }
        found
            .cycles
            .append(&mut *self.cycles.lock().unwrap_or_else(PoisonError::into_inner));
        found
    }

    pub fn get_scope(&self, owner: ItemKey) -> BodyScope<'_, 'c, 'a, 'ty, G> {
        self.get_scope_with_stack(owner, Vec::new())
    }

    fn get_scope_with_stack(
        &self,
        owner: ItemKey,
        value_stack: ValueStack<'a>,
    ) -> BodyScope<'_, 'c, 'a, 'ty, G> {
        BodyScope {
            session: self,
            owner,
            anchor: self.graph.find_func_body_of(owner).unwrap_or(owner),
            value_stack,
        }
    }

    fn get_type_queries(&self) -> MutexGuard<'_, TypeQueries<'c, 'a, 'ty, G>> {
        let slot = match self.queries.len() {
            1 => 0,
            n => rayon::current_thread_index().map_or(0, |i| i + 1) % n,
        };
        self.queries[slot]
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
    }

    fn normalize(&self, ty: GraphType<'ty>) -> GraphType<'ty> {
        self.get_type_queries().normalize(ty)
    }

    fn find_generic_infos(&self, def: ItemKey) -> Vec<GenericInfo<'ty>> {
        let (params, bounds) = {
            let mut q = self.get_type_queries();
            (q.compute_generics_of(def), q.compute_generic_bounds(def))
        };
        params
            .iter()
            .enumerate()
            .map(|(i, p)| GenericInfo {
                owner: def,
                name: p.name,
                is_const: p.is_const,
                default: p.default,
                bounds: bounds.get(i).cloned().unwrap_or_default(),
            })
            .collect()
    }

    fn find_adt_info(&self, def: ItemKey) -> Option<Arc<AdtInfo<'ty>>> {
        if let Some(hit) = self
            .adts
            .read()
            .unwrap_or_else(PoisonError::into_inner)
            .get(&def)
        {
            return hit.clone();
        }
        let is_adt = matches!(
            self.graph.find_item(def).and_then(|i| match i.decl_kind {
                ItemDeclKind::TypeAlias(kind) => Some(kind),
                ItemDeclKind::Direct => None,
            }),
            Some(TypeDeclKind::Struct | TypeDeclKind::Enum)
        );
        let info = is_adt.then(|| {
            let fields = self.get_type_queries().compute_field_types(def);
            let field = |f: &crate::graph_type::GraphField<'ty>| FieldInfo {
                name: f.name,
                ty: self.normalize(f.ty),
                visibility: f.visibility,
            };
            let shape = match &*fields {
                crate::graph_resolver::Fields::Struct(fs) => {
                    AdtShape::Struct(fs.iter().map(field).collect())
                }
                crate::graph_resolver::Fields::Enum(vs) => AdtShape::Enum(
                    vs.iter()
                        .map(|(name, fs)| VariantInfo {
                            name: *name,
                            fields: fs.iter().map(field).collect(),
                        })
                        .collect(),
                ),
            };
            Arc::new(AdtInfo {
                def,
                generics: self.find_generic_infos(def),
                shape,
            })
        });
        self.adts
            .write()
            .unwrap_or_else(PoisonError::into_inner)
            .entry(def)
            .or_insert(info)
            .clone()
    }

    fn find_sig_info(&self, func: ItemKey) -> Option<Arc<FunctionSignature<'ty>>> {
        if let Some(hit) = self
            .sigs
            .read()
            .unwrap_or_else(PoisonError::into_inner)
            .get(&func)
        {
            return hit.clone();
        }
        let sig = (func.role == ItemRole::FuncSig).then(|| {
            let raw = self.get_type_queries().compute_func_signature(func);
            Arc::new(FunctionSignature {
                owner: func,
                generics: self.find_generic_infos(func),
                this: raw.this.map(this_mode),
                params: raw
                    .params
                    .iter()
                    .zip(&raw.defaults)
                    .map(|(&(name, ty), &has_default)| ParamInfo {
                        name,
                        ty: self.normalize(ty),
                        has_default,
                    })
                    .collect(),
                ret: self.normalize(raw.ret),
            })
        });
        self.sigs
            .write()
            .unwrap_or_else(PoisonError::into_inner)
            .entry(func)
            .or_insert(sig)
            .clone()
    }

    fn find_impl_info(&self, imp: ItemKey) -> ImplHeader<'ty> {
        if let Some(hit) = self
            .impls
            .read()
            .unwrap_or_else(PoisonError::into_inner)
            .get(&imp)
        {
            return (**hit).clone();
        }
        let header = self.get_type_queries().compute_impl_header(imp);
        let info = ImplInfo {
            item: imp,
            generics: self.find_generic_infos(imp),
            target: self.normalize(header.self_ty),
        };
        let interface = header
            .interface
            .and_then(|t| dyn_bounds(t).into_iter().next());
        let entry = Arc::new((info, interface));
        (**self
            .impls
            .write()
            .unwrap_or_else(PoisonError::into_inner)
            .entry(imp)
            .or_insert(entry))
        .clone()
    }

    fn find_methods_named(&self, container: ItemKey, name: StrId) -> Vec<ItemKey> {
        self.graph
            .find_methods(container)
            .into_iter()
            .filter(|&m| m.role == ItemRole::FuncSig)
            .filter(|&m| self.graph.find_item(m).is_some_and(|i| i.name == name))
            .collect()
    }

    fn has_body(&self, func: ItemKey) -> bool {
        matches!(self.graph.find_declaration(func), Some(DeclAst::Func(f)) if f.body.is_some())
    }

    fn find_method_candidate(
        &self,
        func: ItemKey,
        container: Container<'ty>,
    ) -> Option<MethodCandidate<'ty>> {
        Some(MethodCandidate {
            func,
            sig: self.find_sig_info(func)?,
            container,
        })
    }

    fn find_interface_methods(
        &self,
        interface: ItemKey,
        args: &[GraphType<'ty>],
        name: StrId,
    ) -> Vec<MethodCandidate<'ty>> {
        self.find_methods_named(interface, name)
            .into_iter()
            .filter_map(|m| {
                let container = Container::InterfaceDecl {
                    interface,
                    args: args.to_vec(),
                };
                self.find_method_candidate(m, container)
            })
            .collect()
    }

    fn find_interface_generic_params(&self, interface: ItemKey) -> Vec<GraphType<'ty>> {
        let n = self.get_type_queries().compute_generics_of(interface).len() as u32;
        (0..n)
            .map(|i| self.interner.alloc_param(self.graph, interface, i))
            .collect()
    }

    fn find_impls_in(&self, owner: Option<ItemKey>, head: &Head<'ty>) -> Vec<ItemKey> {
        let mut impls = match ImplSlot::of(head) {
            Some(slot) => {
                self.note_probe(owner, ProbeKey::Impls(slot));
                self.graph.find_impls_in(slot)
            }
            None => Vec::new(),
        };
        self.note_probe(owner, ProbeKey::BlanketImpls);
        impls.extend(self.graph.blanket_impls());
        impls
    }

    fn note_probe(&self, owner: Option<ItemKey>, key: ProbeKey) {
        match owner {
            Some(owner) => {
                let mut all = self.probes.shard(owner);
                let seen = all.entry(owner).or_default();
                if !seen.contains(&key) {
                    seen.push(key);
                }
            }
            None => {
                let mut plan = self
                    .plan_probes
                    .lock()
                    .unwrap_or_else(PoisonError::into_inner);
                if !plan.contains(&key) {
                    plan.push(key);
                }
            }
        }
    }

    pub fn take_plan_probes(&self) -> Vec<ProbeKey> {
        std::mem::take(
            &mut *self
                .plan_probes
                .lock()
                .unwrap_or_else(PoisonError::into_inner),
        )
    }

    fn find_impl_methods(
        &self,
        owner: Option<ItemKey>,
        head: &Head<'ty>,
        name: StrId,
    ) -> Vec<MethodCandidate<'ty>> {
        let (mut inherent, mut by_interface) = (Vec::new(), Vec::new());
        for imp in self.find_impls_in(owner, head) {
            let (info, interface) = self.find_impl_info(imp);
            let own: Vec<MethodCandidate<'ty>> = self
                .find_methods_named(imp, name)
                .into_iter()
                .filter_map(|m| self.find_method_candidate(m, Container::ImplDecl(info.clone())))
                .collect();
            match interface {
                None => inherent.extend(own),
                Some((interface, args)) => {
                    if own.is_empty() {
                        let via = |c: MethodCandidate<'ty>| {
                            self.find_method_candidate(
                                c.func,
                                Container::Default {
                                    impl_info: info.clone(),
                                    interface,
                                    args: args.clone(),
                                },
                            )
                        };
                        by_interface.extend(
                            self.find_interface_methods(interface, &args, name)
                                .into_iter()
                                .filter(|c| self.has_body(c.func))
                                .filter_map(via),
                        );
                    }
                    by_interface.extend(own);
                }
            }
        }
        inherent.append(&mut by_interface);
        inherent
    }

    fn param_bounds(&self, owner: ItemKey, index: u32) -> Vec<(ItemKey, Vec<GraphType<'ty>>)> {
        let bounds = self.get_type_queries().compute_generic_bounds(owner);
        bounds
            .get(index as usize)
            .into_iter()
            .flatten()
            .flat_map(|&b| dyn_bounds(b))
            .collect()
    }

    fn value_type_of_with(
        &self,
        item: ItemKey,
        stack: &[(ItemKey, SourceSpan<'a>)],
    ) -> GraphType<'ty> {
        if let Some(&hit) = self
            .value_types
            .read()
            .unwrap_or_else(PoisonError::into_inner)
            .get(&item)
        {
            return hit;
        }
        let at = self
            .graph
            .find_item(item)
            .map(|i| i.span)
            .unwrap_or_default();
        if let Some(pos) = stack.iter().position(|&(k, _)| k == item) {
            self.report_value_cycle(&stack[pos..], item, at);
            return self.interner.error();
        }
        let ty = match self.graph.find_declaration(item) {
            Some(DeclAst::Const(c)) => {
                self.initializer_type_with(item, &c.type_annotation, c.value, at, stack)
            }
            Some(DeclAst::Static(l)) => {
                self.initializer_type_with(item, &l.type_annotation, l.value, at, stack)
            }
            _ => self.interner.error(),
        };
        *self
            .value_types
            .write()
            .unwrap_or_else(PoisonError::into_inner)
            .entry(item)
            .or_insert(ty)
    }

    fn initializer_type_with(
        &self,
        item: ItemKey,
        annotation: &AstType<'a, 'a>,
        value: &'a Expr<'a, 'a>,
        at: SourceSpan<'a>,
        stack: &[(ItemKey, SourceSpan<'a>)],
    ) -> GraphType<'ty> {
        let mut next_stack = stack.to_vec();
        next_stack.push((item, at));
        let scope = self.get_scope_with_stack(item, next_stack);
        let declared = scope.lower_type(annotation);
        if declared.placeholders == 0 && !matches!(annotation.kind, ir::ast::TypeKind::Infer) {
            return declared.ty;
        }
        let index = ExprIndex::of_expr(value);
        let inferred = infer_initializer(&scope, value, Some(annotation), &index);
        let ret = inferred.types.ret;
        self.consts
            .write()
            .unwrap_or_else(PoisonError::into_inner)
            .insert(
                item,
                Arc::new(BodyEntry {
                    types: Arc::new(inferred.types),
                    diags: inferred.diags,
                    probes: Vec::new(),
                    index: Arc::new(index),
                }),
            );
        ret
    }

    pub fn find_const_entry(&self, item: ItemKey) -> Option<Arc<BodyEntry<'a, 'ty>>> {
        self.value_type_of_with(item, &[]);
        self.consts
            .read()
            .unwrap_or_else(PoisonError::into_inner)
            .get(&item)
            .cloned()
    }

    fn report_value_cycle(
        &self,
        frames: &[(ItemKey, SourceSpan<'a>)],
        item: ItemKey,
        at: SourceSpan<'a>,
    ) {
        let mut links: Vec<CycleLink<'a>> = frames
            .windows(2)
            .map(|w| CycleLink {
                from: w[0].0,
                to: w[1].0,
                edge_kind: EdgeKind::ConstEval,
                span: w[1].1,
            })
            .collect();
        links.push(CycleLink {
            from: frames[frames.len() - 1].0,
            to: item,
            edge_kind: EdgeKind::ConstEval,
            span: at,
        });
        self.cycles
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .push(CycleChain {
                kind: CycleKind::ConstEval,
                links,
            });
    }

    pub fn compute_generic_names(&self, def: ItemKey) -> Vec<StrId> {
        self.get_type_queries()
            .compute_generics_of(def)
            .iter()
            .map(|p| p.name)
            .collect()
    }

    pub fn infer_body(&self, func: ItemKey) -> Option<Arc<BodyEntry<'a, 'ty>>> {
        if let Some(hit) = self
            .bodies
            .read()
            .unwrap_or_else(PoisonError::into_inner)
            .get(&func)
        {
            return hit.clone();
        }
        let entry = match self.graph.find_declaration(func) {
            Some(DeclAst::Func(f)) if f.body.is_some() => {
                let scope = self.get_scope(func);
                let index = ExprIndex::of_func(f);
                let inferred = infer_func(&scope, f, &index);
                let mut probes = self.probes.shard(func).remove(&func).unwrap_or_default();
                let typed = self
                    .get_type_queries()
                    .get_probes()
                    .get(&QueryKey::Body(func))
                    .cloned();
                for p in typed.into_iter().flatten() {
                    if !probes.contains(&p) {
                        probes.push(p);
                    }
                }
                Some(Arc::new(BodyEntry {
                    types: Arc::new(inferred.types),
                    diags: inferred.diags,
                    probes,
                    index: Arc::new(index),
                }))
            }
            _ => None,
        };
        self.bodies
            .write()
            .unwrap_or_else(PoisonError::into_inner)
            .entry(func)
            .or_insert(entry)
            .clone()
    }

    fn compute_layout_of(&self, item: ItemKey) -> Arc<GenericLayout> {
        if let Some(hit) = self
            .layouts
            .read()
            .unwrap_or_else(PoisonError::into_inner)
            .get(&item)
        {
            return hit.clone();
        }
        let parent = self
            .graph
            .find_item(item)
            .and_then(|i| i.parent)
            .filter(|p| matches!(p.role, ItemRole::Impl | ItemRole::Interface));
        let count = |k| self.get_type_queries().compute_generics_of(k).len() as u32;

        let mut layout = GenericLayout::default();
        if let Some(p) = parent {
            if p.role == ItemRole::Interface {
                layout.owner = Some(p);
            }
            layout.frames.push(GenericLayoutFrame {
                owner: p,
                param_count: count(p),
            });
        }
        layout.frames.push(GenericLayoutFrame {
            owner: item,
            param_count: count(item),
        });
        layout.frames.retain(|frame| frame.param_count > 0);

        let layout = Arc::new(layout);
        self.layouts
            .write()
            .unwrap_or_else(PoisonError::into_inner)
            .entry(item)
            .or_insert(layout)
            .clone()
    }

    fn pick_impl_method(
        &self,
        interface: ItemKey,
        interface_args: &[GraphType<'ty>],
        self_ty: GraphType<'ty>,
        method: ItemKey,
    ) -> ImplMethod<'ty> {
        let head = {
            let ids: &dyn StableIds = self;
            let mut cx = InferContext::new(self.interner, ids);
            let t = cx.lift(self_ty);
            cx.head(t)
        };
        let Some(name) = self.graph.find_item(method).map(|i| i.name) else {
            return ImplMethod::Missing;
        };
        for imp in self.find_impls_in(None, &head) {
            let (info, Some((implemented, written))) = self.find_impl_info(imp) else {
                continue;
            };
            if implemented != interface || written.len() != interface_args.len() {
                continue;
            }
            let Some(impl_args) = self.find_matching_impl(&info, &written, interface_args, self_ty)
            else {
                continue;
            };
            return match self.find_methods_named(imp, name).first() {
                Some(&func) => ImplMethod::Impl { func, impl_args },
                None if self.has_body(method) => ImplMethod::Default,
                None => ImplMethod::Missing,
            };
        }
        ImplMethod::Missing
    }

    fn find_matching_impl(
        &self,
        imp: &ImplInfo<'ty>,
        written: &[GraphType<'ty>],
        wanted: &[GraphType<'ty>],
        self_ty: GraphType<'ty>,
    ) -> Option<Vec<GenericArg<'ty>>> {
        let ids: &dyn StableIds = self;
        let mut infer_context = InferContext::new(self.interner, ids);
        let is_const: Vec<bool> = imp.generics.iter().map(|g| g.is_const).collect();
        let args = infer_context.fresh_args(&is_const, 0);
        let subst = Substitution::new().with_args(imp.item, args.clone());

        let target = infer_context.instantiate(imp.target, &subst);
        let concrete = infer_context.lift(self_ty);
        infer_context.unify(target, concrete).ok()?;
        for (&mine, &theirs) in written.iter().zip(wanted) {
            let (mine, theirs) = (
                infer_context.instantiate(mine, &subst),
                infer_context.lift(theirs),
            );
            infer_context.unify(mine, theirs).ok()?;
        }
        Some(
            args.into_iter()
                .map(|arg| match arg {
                    Arg::ArgType(t) => GenericArg::Type(infer_context.resolve_to_graph_type(t)),
                    Arg::ArgLength(l) => GenericArg::Len(
                        infer_context
                            .resolve_len(l)
                            .unwrap_or(ArrayLength::Known(0)),
                    ),
                })
                .collect(),
        )
    }
}

impl<'c, 'a, 'ty, G: ProgramAccess<'a>> StableIds for Session<'c, 'a, 'ty, G> {
    fn stable_id(&self, key: ItemKey) -> u128 {
        self.graph.stable_id(key)
    }
}

impl<'c, 'a, 'ty, G: ProgramAccess<'a>> ProgramInstanceQueries<'a, 'ty>
    for Session<'c, 'a, 'ty, G>
{
    fn get_interner(&self) -> &GraphTypeInterner<'ty> {
        self.interner
    }

    fn get_layout(&self, item: ItemKey) -> Arc<GenericLayout> {
        self.compute_layout_of(item)
    }

    fn body_types(&self, item: ItemKey) -> Option<Arc<BodyTypes<'a, 'ty>>> {
        self.infer_body(item).map(|e| e.types.clone())
    }

    fn take_probes(&self) -> Vec<ProbeKey> {
        self.take_plan_probes()
    }

    fn find_vtable_methods(&self, interface: ItemKey) -> Vec<ItemKey> {
        self.graph
            .find_methods(interface)
            .into_iter()
            .filter(|&m| m.role == ItemRole::FuncSig)
            .filter(|&m| {
                self.find_sig_info(m)
                    .is_some_and(|sig| sig.this.is_some() && sig.generics.is_empty())
            })
            .collect()
    }

    fn resolve_interface_method(
        &self,
        interface: ItemKey,
        interface_args: &[GraphType<'ty>],
        self_ty: GraphType<'ty>,
        method: ItemKey,
    ) -> ImplMethod<'ty> {
        self.pick_impl_method(interface, interface_args, self_ty, method)
    }
}

pub struct BodyScope<'s, 'c, 'a, 'ty, G> {
    session: &'s Session<'c, 'a, 'ty, G>,
    owner: ItemKey,
    anchor: ItemKey,
    value_stack: ValueStack<'a>,
}

impl<'s, 'c, 'a, 'ty, G: ProgramAccess<'a>> StableIds for BodyScope<'s, 'c, 'a, 'ty, G> {
    fn stable_id(&self, key: ItemKey) -> u128 {
        self.session.graph.stable_id(key)
    }
}

impl<'s, 'c, 'a, 'ty, G: ProgramAccess<'a>> BodyScope<'s, 'c, 'a, 'ty, G> {
    fn candidate_module_paths(&self, alias: StrId) -> Vec<Vec<StrId>> {
        let mut out: Vec<Vec<StrId>> = Vec::new();
        let mut push_unique = |path: Vec<StrId>| {
            if !path.is_empty() && !out.contains(&path) {
                out.push(path);
            }
        };

        for path in self
            .session
            .graph
            .module_import_paths(self.owner.module, alias)
        {
            push_unique(path);
        }
        for path in self.session.graph.auto_import_paths_for_alias(alias) {
            push_unique(path);
        }
        push_unique(vec![alias]);

        out
    }

    fn lookup(&self, what: &RefTarget) -> Found {
        let mut probes = Vec::new();
        let found: Found = self.session.graph.lookup(self.anchor, what, &mut probes);
        let mut all = self.session.probes.shard(self.owner);
        let seen = all.entry(self.owner).or_default();
        for p in probes {
            if !seen.contains(&p) {
                seen.push(p);
            }
        }
        found
    }

    fn classify(&self, hits: Vec<ItemKey>) -> ValueRes {
        let mut found: Vec<ValueRes> = Vec::new();
        for k in hits {
            let res = match k.role {
                ItemRole::Const => ValueRes::Const(k),
                ItemRole::Static => ValueRes::Static(k),
                ItemRole::FuncSig => ValueRes::Func(k),
                ItemRole::Interface => ValueRes::Interface(k),
                ItemRole::Module => ValueRes::Module,
                ItemRole::Type => {
                    match self
                        .session
                        .graph
                        .find_item(k)
                        .and_then(|i| match i.decl_kind {
                            ItemDeclKind::TypeAlias(kind) => Some(kind),
                            ItemDeclKind::Direct => None,
                        }) {
                        Some(TypeDeclKind::Struct | TypeDeclKind::Enum) => ValueRes::Adt(k),
                        _ => continue,
                    }
                }
                ItemRole::Impl | ItemRole::FuncBody => continue,
            };
            if !found.contains(&res) {
                found.push(res);
            }
        }
        match found.len() {
            0 => ValueRes::Missing,
            1 => found[0],
            _ => ValueRes::Ambiguous,
        }
    }
}

impl<'s, 'c, 'a, 'ty, G: ProgramAccess<'a>> ProgramBodyQueries<'a, 'ty>
    for BodyScope<'s, 'c, 'a, 'ty, G>
{
    fn get_interner(&self) -> &GraphTypeInterner<'ty> {
        self.session.interner
    }

    fn get_owner(&self) -> ItemKey {
        self.owner
    }

    fn find_generic_bounds(&self, owner: ItemKey, index: u32) -> Vec<GraphType<'ty>> {
        let bounds = self
            .session
            .get_type_queries()
            .compute_generic_bounds(owner);
        bounds.get(index as usize).cloned().unwrap_or_default()
    }

    fn get_receiver_type(&self) -> Option<GraphType<'ty>> {
        let parent = self.session.graph.find_item(self.owner)?.parent?;
        match parent.role {
            ItemRole::Impl => Some(self.session.find_impl_info(parent).0.target),
            ItemRole::Interface => Some(self.session.interner.self_ty(self.session.graph, parent)),
            _ => None,
        }
    }

    fn lower_type(&self, ty: &AstType<'a, 'a>) -> LoweredType<'ty> {
        let (ty, placeholders) = self.session.get_type_queries().lower_body_type(
            self.owner,
            self.anchor,
            ty,
            PLACEHOLDER_BASE,
        );
        LoweredType {
            ty: self.session.normalize(ty),
            placeholders,
        }
    }

    fn resolve_value(&self, path: &[StrId], name: StrId, at: SourceSpan<'a>) -> ValueRes {
        let target = if path.is_empty() {
            RefTarget::ValueName(name)
        } else {
            RefTarget::Path(path.iter().copied().chain([name]).collect())
        };
        let res = match self.lookup(&target) {
            Found::Hits(hits) => self.classify(hits),
            Found::Ambiguous => return ValueRes::Ambiguous,
        };
        if !matches!(res, ValueRes::Missing) || path.len() != 1 {
            return res;
        }

        let alias = path[0];
        for base in self.candidate_module_paths(alias) {
            let mut expanded = base;
            expanded.push(name);
            let fallback_target = RefTarget::Path(expanded);
            match self.lookup(&fallback_target) {
                Found::Ambiguous => return ValueRes::Ambiguous,
                Found::Hits(hits) => {
                    let classified = self.classify(hits);
                    if !matches!(classified, ValueRes::Missing) {
                        return classified;
                    }
                }
            }
        }

        let _ = at;
        ValueRes::Missing
    }

    fn value_type(&self, item: ItemKey) -> GraphType<'ty> {
        self.session.value_type_of_with(item, &self.value_stack)
    }

    fn find_adt(&self, def: ItemKey) -> Option<Arc<AdtInfo<'ty>>> {
        self.session.find_adt_info(def)
    }

    fn get_func_signature(&self, func: ItemKey) -> Option<Arc<FunctionSignature<'ty>>> {
        self.session.find_sig_info(func)
    }

    fn find_methods_named(&self, head: &Head<'ty>, name: StrId) -> Vec<MethodCandidate<'ty>> {
        let s = self.session;
        let from_bounds =
            |bounds: Vec<(ItemKey, Vec<GraphType<'ty>>)>| -> Vec<MethodCandidate<'ty>> {
                bounds
                    .into_iter()
                    .flat_map(|(interface, args)| s.find_interface_methods(interface, &args, name))
                    .collect()
            };
        let mut found = match head {
            Head::Param { owner, index } => from_bounds(s.param_bounds(*owner, *index)),
            Head::ReceiverTy(interface) => from_bounds(vec![(
                *interface,
                s.find_interface_generic_params(*interface),
            )]),
            // A `dyn Show<i32>` carries its arguments, so `Show<T>`'s methods are seen at `T = i32`.
            Head::Dyn(bounds) => from_bounds(
                bounds
                    .iter()
                    .map(|b| (b.interface, b.args.to_vec()))
                    .collect(),
            ),
            _ => Vec::new(),
        };
        let impls = s.find_impl_methods(Some(self.owner), head, name);
        if found.is_empty() {
            impls
        } else {
            found.extend(impls);
            found
        }
    }

    fn find_implementations(
        &self,
        interface: ItemKey,
        head: &Head<'ty>,
    ) -> Vec<BoundSatisfactionCandidate<'ty>> {
        let s = self.session;
        let from_impls = s
            .find_impls_in(Some(self.owner), head)
            .into_iter()
            .filter_map(|imp| {
                let (info, Some((implemented, args))) = s.find_impl_info(imp) else {
                    return None;
                };
                (implemented == interface).then(|| {
                    BoundSatisfactionCandidate::Impl(InterfaceImpl {
                        impl_info: info,
                        interface_args: args,
                    })
                })
            });
        let bounds: Vec<Vec<GraphType<'ty>>> = match head {
            Head::Param { owner, index } => {
                let mut out: Vec<Vec<GraphType<'ty>>> = s
                    .param_bounds(*owner, *index)
                    .into_iter()
                    .filter(|(i, _)| *i == interface)
                    .map(|(_, args)| args)
                    .collect();

                if let Some(parent) = s.graph.find_item(*owner).and_then(|i| i.parent) {
                    out.extend(
                        s.param_bounds(parent, *index)
                            .into_iter()
                            .filter(|(i, _)| *i == interface)
                            .map(|(_, args)| args),
                    );
                }
                out
            }
            Head::ReceiverTy(owner) if *owner == interface => {
                vec![s.find_interface_generic_params(interface)]
            }
            Head::Dyn(bounds) => bounds
                .iter()
                .filter(|b| b.interface == interface)
                .map(|b| b.args.to_vec())
                .collect(),
            _ => Vec::new(),
        };
        from_impls
            .chain(
                bounds
                    .into_iter()
                    .map(|args| BoundSatisfactionCandidate::Bound { args }),
            )
            .collect()
    }

    fn find_builtin_field(&self, name: StrId) -> BuiltinField {
        let names = &self.session.names;
        if let Some(i) = names.tuple_index(name) {
            BuiltinField::Index(i)
        } else if name == names.len {
            BuiltinField::Len
        } else if name == names.cap {
            BuiltinField::Cap
        } else {
            BuiltinField::Other
        }
    }

    fn get_lang_item(&self, item: LangItem) -> Option<ItemKey> {
        match item {
            LangItem::Range => self.session.lang.range,
            LangItem::RangeInclusive => self.session.lang.range_inclusive,
        }
    }

    fn get_intrinsic(&self, name: StrId) -> Option<IntrinsicKind> {
        self.session.names.get_intrinsic(name)
    }

    fn is_auto_interface(&self, interface: ItemKey) -> bool {
        self.session
            .graph
            .find_item(interface)
            .is_some_and(|i| matches!(i.name.as_str(), "Send" | "Sync"))
    }

    fn get_auto_interface_kind(&self, interface: ItemKey) -> Option<AutoInterface> {
        match self.session.graph.find_item(interface) {
            Some(item) => match item.name.as_str() {
                "Send" => Some(AutoInterface::Send),
                "Sync" => Some(AutoInterface::Sync),
                _ => None,
            },
            None => None,
        }
    }

    fn get_auto_interface(&self, kind: AutoInterface) -> Option<ItemKey> {
        let name = match kind {
            AutoInterface::Send => StrId::from_static("Send"),
            AutoInterface::Sync => StrId::from_static("Sync"),
        };
        match self.lookup(&RefTarget::Name {
            name,
            kind: SymbolKind::Interface,
        }) {
            Found::Hits(hits) => hits
                .into_iter()
                .find(|k| k.role == ItemRole::Interface)
                .or_else(|| self.session.graph.find_interface_by_name(name)),
            Found::Ambiguous => self.session.graph.find_interface_by_name(name),
        }
    }
}

fn dyn_bounds<'ty>(ty: GraphType<'ty>) -> Vec<(ItemKey, Vec<GraphType<'ty>>)> {
    match ty.get_kind() {
        GraphTypeKind::Dyn(bounds) => bounds
            .iter()
            .map(|b| (b.interface, b.args.to_vec()))
            .collect(),
        _ => Vec::new(),
    }
}

fn this_mode(kind: ParamPassingKind) -> ThisMode {
    let ptr = |safety, mutability| ThisMode::Ptr { safety, mutability };
    match kind {
        ParamPassingKind::Move | ParamPassingKind::MoveMut | ParamPassingKind::MultiPlace => {
            ThisMode::Value
        }
        ParamPassingKind::RefConst => ThisMode::Ref(RefKind::Shared),
        ParamPassingKind::RefMut => ThisMode::Ref(RefKind::Unique),
        ParamPassingKind::RefAlias => ThisMode::Ref(RefKind::Alias),
        ParamPassingKind::ConstSafePtr => ptr(PtrKind::Safe, MutabilityState::Const),
        ParamPassingKind::ConstUnsafePtr => ptr(PtrKind::Unsafe, MutabilityState::Const),
        ParamPassingKind::MutSafePtr => ptr(PtrKind::Safe, MutabilityState::Mut),
        ParamPassingKind::MutUnsafePtr => ptr(PtrKind::Unsafe, MutabilityState::Mut),
    }
}

#[cfg(test)]
mod tests {
    use std::{collections::HashMap, sync::Arc};

    use ir::{
        ast::{ImplDecl, InterfaceDecl, Param, ThisParam, TypeKind},
        hir::Visibility,
    };
    use zetaruntime::{arena::GrowableAtomicBump, string_pool::StringPool};

    use super::*;
    use crate::{
        checks::{Instance, collect::collect, env::GenericLayoutFrame},
        graph_resolver::{
            Found, GraphAccess, ItemInfo,
            tests::{
                World, func_decl, generic, generics, leak, leak_slice, named, s, sp, struct_decl,
                ty,
            },
        },
        graph_type::GraphPrimitive,
    };

    #[derive(Default)]
    struct Prog {
        w: World,
        impls: HashMap<ImplSlot, Vec<ItemKey>>,
        blanket: Vec<ItemKey>,
        members: HashMap<ItemKey, Vec<ItemKey>>,
    }

    impl StableIds for Prog {
        fn stable_id(&self, key: ItemKey) -> u128 {
            self.w.stable_id(key)
        }
    }

    impl GraphAccess<'static> for Prog {
        fn find_item(&self, key: ItemKey) -> Option<ItemInfo<'static>> {
            self.w.find_item(key)
        }
        fn find_declaration(&self, key: ItemKey) -> Option<DeclAst<'static>> {
            self.w.find_declaration(key)
        }
        fn lookup(&self, from: ItemKey, what: &RefTarget, probes: &mut Vec<ProbeKey>) -> Found {
            self.w.lookup(from, what, probes)
        }

        fn module_import_paths(
            &self,
            module: ir::graph_ids::ModuleId,
            alias: StrId,
        ) -> Vec<Vec<StrId>> {
            self.w.module_import_paths(module, alias)
        }

        fn auto_import_paths_for_alias(&self, alias: StrId) -> Vec<Vec<StrId>> {
            self.w.auto_import_paths_for_alias(alias)
        }
    }

    impl ProgramAccess<'static> for Prog {
        fn find_func_body_of(&self, _: ItemKey) -> Option<ItemKey> {
            None
        }
        fn find_methods(&self, container: ItemKey) -> Vec<ItemKey> {
            self.members.get(&container).cloned().unwrap_or_default()
        }
        fn find_impls_in(&self, slot: ImplSlot) -> Vec<ItemKey> {
            self.impls.get(&slot).cloned().unwrap_or_default()
        }
        fn blanket_impls(&self) -> Vec<ItemKey> {
            self.blanket.clone()
        }
    }

    fn this_ref() -> Param<'static, 'static> {
        Param::This(leak(ThisParam {
            passing_kind: ParamPassingKind::RefConst,
            multi_place: None,
            span: sp(0),
        }))
    }

    fn method(name: &str, line: usize) -> &'static ir::ast::FuncDecl<'static, 'static> {
        leak(func_decl(
            name,
            vec![this_ref()],
            Some(ty(TypeKind::I32, line)),
            line,
        ))
    }

    impl Prog {
        fn add_method(
            &mut self,
            container: ItemKey,
            decl: &'static ir::ast::FuncDecl<'static, 'static>,
        ) -> ItemKey {
            let key = self.w.add(
                decl.name.as_str(),
                ItemRole::FuncSig,
                ItemDeclKind::Direct,
                Some(container),
                DeclAst::Func(decl),
            );
            self.members.entry(container).or_default().push(key);
            key
        }

        fn interface(
            &mut self,
            name: &str,
            methods: &[&'static ir::ast::FuncDecl<'static, 'static>],
            line: usize,
        ) -> (ItemKey, Vec<ItemKey>) {
            self.interface_with(name, None, methods, line)
        }

        fn interface_with(
            &mut self,
            name: &str,
            params: Option<&'static [ir::ast::Generic<'static, 'static>]>,
            methods: &[&'static ir::ast::FuncDecl<'static, 'static>],
            line: usize,
        ) -> (ItemKey, Vec<ItemKey>) {
            let decl = leak(InterfaceDecl {
                name: s(name),
                visibility: Visibility::Public,
                sealed: false,
                permits: None,
                methods: Some(leak_slice(methods.iter().map(|m| **m).collect())),
                generics: params,
                name_span: sp(line),
                span: sp(line),
                is_unsafe: false,
            });
            let key = self.w.add(
                name,
                ItemRole::Interface,
                ItemDeclKind::Direct,
                None,
                DeclAst::Interface(decl),
            );
            let ms = methods.iter().map(|m| self.add_method(key, m)).collect();
            (key, ms)
        }

        fn implement_raw(
            &mut self,
            slot: Option<ImplSlot>,
            generics_: Option<&'static [ir::ast::Generic<'static, 'static>]>,
            target: ir::ast::Type<'static, 'static>,
            interface: Option<ir::ast::Type<'static, 'static>>,
            methods: &[&'static ir::ast::FuncDecl<'static, 'static>],
            line: usize,
        ) -> (ItemKey, Vec<ItemKey>) {
            let decl = leak(ImplDecl {
                generics: generics_,
                target,
                interface,
                methods: Some(leak_slice(methods.iter().map(|m| **m).collect())),
                span: sp(line),
                constants: None,
                is_unsafe: false,
            });
            let key = self.w.add(
                "impl",
                ItemRole::Impl,
                ItemDeclKind::Direct,
                None,
                DeclAst::Impl(decl),
            );
            match slot {
                Some(slot) => self.impls.entry(slot).or_default().push(key),
                None => self.blanket.push(key),
            }
            let ms = methods.iter().map(|m| self.add_method(key, m)).collect();
            (key, ms)
        }

        fn implement(
            &mut self,
            def: ItemKey,
            target: &str,
            interface: Option<&str>,
            methods: &[&'static ir::ast::FuncDecl<'static, 'static>],
            line: usize,
        ) -> (ItemKey, Vec<ItemKey>) {
            let decl = leak(ImplDecl {
                generics: generics(vec![generic("T", None)]),
                target: named(target, vec![named("T", vec![], line)], line),
                interface: interface.map(|i| named(i, vec![], line)),
                methods: Some(leak_slice(methods.iter().map(|m| **m).collect())),
                span: sp(line),
                constants: None,
                is_unsafe: false,
            });
            let key = self.w.add(
                target,
                ItemRole::Impl,
                ItemDeclKind::Direct,
                None,
                DeclAst::Impl(decl),
            );
            self.impls
                .entry(ImplSlot::Nominal(def))
                .or_default()
                .push(key);
            let ms = methods.iter().map(|m| self.add_method(key, m)).collect();
            (key, ms)
        }
    }

    macro_rules! session {
        ($p:ident, $bump:ident, $it:ident, $sess:ident) => {
            let $bump = GrowableAtomicBump::with_capacity_and_aligned(4096, 8).unwrap();
            let $it = GraphTypeInterner::new(&$bump, Arc::new(StringPool::new().unwrap()));
            let pool = StringPool::new().unwrap();
            let $sess = Session::new($p, &$it, Names::new(&pool), LangItems::default(), s("This"));
        };
    }

    struct World3 {
        p: Prog,
        vec: ItemKey,
        show: ItemKey,
        show_decl: ItemKey,
        impl_show: ItemKey,
        impl_show_fn: ItemKey,
        inherent_fn: ItemKey,
    }

    fn world() -> World3 {
        let mut p = Prog::default();
        let vec =
            p.w.strukt(struct_decl("Vec", vec![generic("T", None)], vec![], 1));
        let (show, ms) = p.interface("Show", &[method("show", 2)], 2);
        let (impl_show, ims) = p.implement(vec, "Vec", Some("Show"), &[method("show", 3)], 3);
        let (_, inherent) = p.implement(vec, "Vec", None, &[method("size", 4)], 4);
        World3 {
            p,
            vec,
            show,
            show_decl: ms[0],
            impl_show,
            impl_show_fn: ims[0],
            inherent_fn: inherent[0],
        }
    }

    fn names(sess: &Session<'_, '_, '_, Prog>) -> (StrId, StrId) {
        let _ = sess;
        (s("show"), s("size"))
    }

    fn broken(p: &mut Prog) -> ItemKey {
        use ir::ast::{Block, Expr, ReturnStmt, Stmt};
        let value = leak(Expr::Boolean {
            value: true,
            span: sp(12),
        });
        let ret = Stmt::Return(leak(ReturnStmt {
            value: Some(value),
            span: sp(12),
        }));
        let body = leak(Block {
            block: leak_slice(vec![ret]),
            span: sp(12),
        });
        let decl = ir::ast::FuncDecl {
            body: Some(body),
            ..func_decl("broken", vec![], Some(ty(TypeKind::I32, 12)), 12)
        };
        p.w.add(
            "broken",
            ItemRole::FuncSig,
            ItemDeclKind::Direct,
            None,
            DeclAst::Func(leak(decl)),
        )
    }

    #[test]
    fn analysis_infers_every_function_and_collects_from_the_roots() {
        use crate::analysis::{OwnerRecord, analyze, entry_points};

        let mut w = world();
        let (ok, bad) = (answer(&mut w.p), broken(&mut w.p));
        let p = &w.p;
        session!(p, bump, it, sess);

        let functions = [ok, bad, w.show_decl];
        let roots = entry_points(p, &functions, s("answer"));
        assert_eq!(roots, vec![ok]);

        let run = analyze(&sess, &functions, &roots);
        assert_eq!(run.bodies.len(), 2);
        let diags: Vec<_> = run.body_diags().collect();
        assert_eq!(diags.len(), 1, "one type error");
        assert_eq!(diags[0].func, bad);
        assert!(run.has_errors());
        assert_eq!(
            run.plan.instances.len(),
            1,
            "instances come from the roots only"
        );

        let owners = run.owners(&it, &sess);
        assert_eq!(owners.len(), 3, "two bodies and one instance");
        assert!(matches!(owners[2], OwnerRecord::FuncInstance { body, .. } if body == ok));
    }

    #[test]
    fn methods_of_an_adt_come_from_its_impls_inherent_first() {
        let w = world();
        let p = &w.p;
        session!(p, bump, it, sess);
        let scope = sess.get_scope(w.impl_show_fn);
        let (show, size) = names(&sess);

        let got = scope.find_methods_named(&Head::Adt(w.vec), show);
        assert_eq!(got.len(), 1);
        assert_eq!(got[0].func, w.impl_show_fn);
        assert!(matches!(got[0].container, Container::ImplDecl(ref i) if i.generics.len() == 1));
        assert_eq!(got[0].sig.this, Some(ThisMode::Ref(RefKind::Shared)));
        assert_eq!(
            got[0].sig.ret,
            it.alloc_graph_primitive(GraphPrimitive::I32)
        );

        let inherent = scope.find_methods_named(&Head::Adt(w.vec), size);
        assert_eq!(inherent.len(), 1);
        assert_eq!(inherent[0].func, w.inherent_fn);

        assert!(
            scope
                .find_methods_named(&Head::Adt(w.show), show)
                .is_empty()
        );
        assert!(
            scope
                .find_methods_named(&Head::Prim(GraphPrimitive::I32), show)
                .is_empty()
        );
    }

    #[test]
    fn implementations_list_the_interface_impls_of_a_head() {
        let w = world();
        let p = &w.p;
        session!(p, bump, it, sess);
        let scope = sess.get_scope(w.impl_show_fn);

        let found = scope.find_implementations(w.show, &Head::Adt(w.vec));
        let [BoundSatisfactionCandidate::Impl(imp)] = found.as_slice() else {
            panic!("one impl expected, got {found:?}")
        };
        assert_eq!(imp.impl_info.item, w.impl_show);
        assert!(imp.interface_args.is_empty());
        assert!(
            scope
                .find_implementations(w.vec, &Head::Adt(w.vec))
                .is_empty()
        );
    }

    #[test]
    fn interface_calls_resolve_to_the_impl_that_matches_the_receiver() {
        let w = world();
        let p = &w.p;
        session!(p, bump, interner, sess);

        let i32_ = interner.alloc_graph_primitive(GraphPrimitive::I32);
        let vec_i32 = interner.alloc_adt(p, w.vec, &[i32_]);
        let got = sess.resolve_interface_method(w.show, &[], vec_i32, w.show_decl);
        let ImplMethod::Impl { func, impl_args } = got else {
            panic!("{got:?}")
        };
        assert_eq!(func, w.impl_show_fn);
        assert_eq!(impl_args.len(), 1);
        assert_eq!(impl_args[0].as_type(), Some(i32_));

        let got = sess.resolve_interface_method(w.show, &[], i32_, w.show_decl);
        assert!(matches!(got, ImplMethod::Missing));
    }

    #[test]
    fn layouts_follow_the_declaring_container() {
        let w = world();
        let p = &w.p;
        session!(p, bump, it, sess);

        let l = sess.get_layout(w.impl_show_fn);
        assert_eq!(l.owner, None);
        assert_eq!(
            l.frames,
            vec![GenericLayoutFrame {
                owner: w.impl_show,
                param_count: 1
            }]
        );

        let l = sess.get_layout(w.show_decl);
        assert_eq!(l.owner, Some(w.show));
        assert!(l.frames.is_empty());
        assert_eq!(l.len(), 1);
    }

    #[test]
    fn written_types_may_contain_placeholders() {
        let w = world();
        let p = &w.p;
        session!(p, bump, interner, sess);
        let scope = sess.get_scope(w.impl_show_fn);

        let written = named("Vec", vec![ty(TypeKind::Infer, 9)], 9);
        let lowered = scope.lower_type(&written);
        assert_eq!(lowered.placeholders, 1);
        let GraphTypeKind::Adt { args, .. } = lowered.ty.get_kind() else {
            panic!()
        };
        assert!(
            matches!(args[0].get_kind(), GraphTypeKind::GenericParam { index, .. } if *index == PLACEHOLDER_BASE)
        );

        let plain = scope.lower_type(&named("Vec", vec![ty(TypeKind::I32, 9)], 9));
        assert_eq!(plain.placeholders, 0);
    }

    #[test]
    fn this_inside_an_impl_is_its_target() {
        let w = world();
        let p = &w.p;
        session!(p, bump, interner, sess);
        let target = sess
            .get_scope(w.impl_show_fn)
            .get_receiver_type()
            .expect("a method has Self");
        let t = interner.alloc_param(p, w.impl_show, 0);
        assert_eq!(target, interner.alloc_adt(p, w.vec, &[t]));
    }

    #[test]
    fn field_names_are_classified_by_interned_id() {
        let w = world();
        let p = &w.p;
        session!(p, bump, interner, sess);
        let scope = sess.get_scope(w.impl_show_fn);
        assert_eq!(scope.find_builtin_field(s("0")), BuiltinField::Index(0));
        assert_eq!(scope.find_builtin_field(s("3")), BuiltinField::Index(3));
        assert_eq!(scope.find_builtin_field(s("len")), BuiltinField::Len);
        assert_eq!(scope.find_builtin_field(s("cap")), BuiltinField::Cap);
        assert_eq!(scope.find_builtin_field(s("x")), BuiltinField::Other);
        assert_eq!(
            scope.get_intrinsic(s("sizeof")),
            Some(IntrinsicKind::SizeOf)
        );
    }

    #[test]
    fn a_bound_on_a_parameter_supplies_interface_methods() {
        let mut w = world();
        let bound = Generic_with_bound();
        let f = w.p.w.add(
            "f",
            ItemRole::FuncSig,
            ItemDeclKind::Direct,
            None,
            DeclAst::Func(leak(ir::ast::FuncDecl {
                generics: Some(leak_slice(vec![bound])),
                ..func_decl("f", vec![], None, 7)
            })),
        );
        let p = &w.p;
        session!(p, bump, interner, sess);
        let scope = sess.get_scope(f);

        let head = Head::Param { owner: f, index: 0 };
        let got = scope.find_methods_named(&head, s("show"));
        assert_eq!(got.len(), 1);
        assert!(
            matches!(got[0].container, Container::InterfaceDecl { interface, .. } if interface == w.show)
        );
        let cands = scope.find_implementations(w.show, &head);
        assert!(matches!(
            cands.as_slice(),
            [BoundSatisfactionCandidate::Bound { .. }]
        ));
    }

    fn answer(p: &mut Prog) -> ItemKey {
        use ir::ast::{Block, Expr, ReturnStmt, Stmt};
        let value = leak(Expr::Number {
            value: 40,
            span: sp(11),
        });
        let ret = Stmt::Return(leak(ReturnStmt {
            value: Some(value),
            span: sp(11),
        }));
        let body = leak(Block {
            block: leak_slice(vec![ret]),
            span: sp(11),
        });
        let decl = ir::ast::FuncDecl {
            body: Some(body),
            ..func_decl("answer", vec![], Some(ty(TypeKind::I32, 11)), 11)
        };
        p.w.add(
            "answer",
            ItemRole::FuncSig,
            ItemDeclKind::Direct,
            None,
            DeclAst::Func(leak(decl)),
        )
    }

    #[test]
    fn bodies_are_inferred_once_and_feed_the_instance_worklist() {
        let mut w = world();
        let f = answer(&mut w.p);
        let p = &w.p;
        session!(p, bump, interner, session);

        let entry = session.infer_body(f).expect("a function with a body");
        assert!(entry.diags.is_empty(), "{:?}", entry.diags);
        assert_eq!(
            entry.types.ret,
            interner.alloc_graph_primitive(GraphPrimitive::I32)
        );
        assert!(
            Arc::ptr_eq(&entry, &session.infer_body(f).unwrap()),
            "memoized"
        );
        assert!(
            session.infer_body(w.show_decl).is_none(),
            "no body, no entry"
        );

        let plan = collect(&session, &[Instance::new(f, Vec::new())]);
        assert!(plan.diags.is_empty(), "{:?}", plan.diags);
        assert_eq!(plan.instances.len(), 1);
    }

    #[test]
    fn reading_an_impl_set_is_a_probe() {
        use crate::{impl_head::HeadKey, nodes::ProbeKey};
        let w = world();
        let p = &w.p;
        session!(p, bump, it, sess);
        let owner = w.impl_show_fn;
        let i32_slot = ImplSlot::Nominal(w.vec);

        let scope = sess.get_scope(owner);
        scope.find_methods_named(&Head::Adt(w.vec), s("size"));
        let read = sess.probes.shard(owner)[&owner].clone();
        assert!(read.contains(&ProbeKey::Impls(i32_slot)), "{read:?}");
        assert!(read.contains(&ProbeKey::BlanketImpls));
        assert!(
            !read.contains(&ProbeKey::Impls(ImplSlot::Builtin(HeadKey::Slice))),
            "only what it read"
        );

        scope.find_methods_named(&Head::Adt(w.vec), s("size"));
        assert_eq!(sess.probes.shard(owner)[&owner].len(), read.len());

        let vec_ty = it.alloc_adt(
            &sess,
            w.vec,
            &[it.alloc_graph_primitive(GraphPrimitive::I32)],
        );
        sess.resolve_interface_method(w.show, &[], vec_ty, w.show_decl);
        let plan = sess.take_plan_probes();
        assert!(plan.contains(&ProbeKey::Impls(i32_slot)), "{plan:?}");
        assert!(sess.take_plan_probes().is_empty(), "taken once");
    }

    #[test]
    fn diagnostics_are_grouped_located_and_rendered() {
        use crate::{analysis::analyze, report::ProgramDiagKind};

        let mut w = world();
        let (ok, bad) = (answer(&mut w.p), broken(&mut w.p));
        let p = &w.p;
        session!(p, bump, it, sess);
        let run = analyze(&sess, &[ok, bad], &[ok]);

        let grouped = run.diagnostics_by_module(p);
        assert_eq!(grouped.len(), 1, "one module");
        let (_, diags) = &grouped[0];
        assert_eq!(diags.len(), 1);
        assert_eq!(diags[0].owner, bad);
        assert!(matches!(diags[0].kind, ProgramDiagKind::Infer(_)));
        assert_eq!(diags[0].span.line, 12, "points at the offending expression");

        let rendered = run.rendered(p);
        assert_eq!(rendered.len(), 1);
        assert_eq!(rendered[0].message, "expected `i32`, found `bool`");
        assert_eq!((rendered[0].owner, rendered[0].line), (bad, 12));
    }

    #[test]
    fn types_print_with_the_names_the_graph_knows() {
        use crate::report::Printer;
        let w = world();
        let p = &w.p;
        session!(p, bump, it, sess);
        let pr = Printer::new(p);
        let i32t = it.alloc_graph_primitive(GraphPrimitive::I32);
        let vec_i32 = it.alloc_adt(&sess, w.vec, &[i32t]);

        assert_eq!(pr.ty(vec_i32), "Vec<i32>");
        assert_eq!(pr.ty(it.slice(i32t)), "[]i32");
        assert_eq!(pr.ty(it.tuple(&[i32t, vec_i32])), "(i32, Vec<i32>)");
        assert_eq!(pr.ty(it.nullable(vec_i32)), "Vec<i32>?");
        assert_eq!(
            pr.ty(it.func(&[i32t], it.alloc_graph_primitive(GraphPrimitive::Bool))),
            "fn(i32): bool"
        );

        let param = it.alloc_param(&sess, w.vec, 0);
        assert_eq!(pr.ty(param), "T");
    }

    fn method_with_body(name: &str, line: usize) -> &'static ir::ast::FuncDecl<'static, 'static> {
        use ir::ast::{Block, Expr, ReturnStmt, Stmt};
        let value = leak(Expr::Number {
            value: 1,
            span: sp(line),
        });
        let ret = Stmt::Return(leak(ReturnStmt {
            value: Some(value),
            span: sp(line),
        }));
        let body = leak(Block {
            block: leak_slice(vec![ret]),
            span: sp(line),
        });
        leak(ir::ast::FuncDecl {
            body: Some(body),
            ..func_decl(name, vec![this_ref()], Some(ty(TypeKind::I32, line)), line)
        })
    }

    #[test]
    fn impls_on_builtin_types_are_found() {
        use crate::impl_head::HeadKey;
        let mut w = world();
        let (imp, ims) = w.p.implement_raw(
            Some(ImplSlot::Builtin(HeadKey::Prim(GraphPrimitive::I32))),
            None,
            ty(TypeKind::I32, 20),
            Some(named("Show", vec![], 20)),
            &[method("show", 20)],
            20,
        );
        let p = &w.p;
        session!(p, bump, it, sess);
        let scope = sess.get_scope(w.impl_show_fn);

        let found = scope.find_methods_named(&Head::Prim(GraphPrimitive::I32), s("show"));
        assert_eq!(found.len(), 1);
        assert_eq!(found[0].func, ims[0]);
        assert!(
            scope
                .find_methods_named(&Head::Prim(GraphPrimitive::Bool), s("show"))
                .is_empty()
        );

        let i32_ = it.alloc_graph_primitive(GraphPrimitive::I32);
        let got = sess.resolve_interface_method(w.show, &[], i32_, w.show_decl);
        let ImplMethod::Impl { func, impl_args } = got else {
            panic!("{got:?}")
        };
        assert_eq!((func, impl_args.len()), (ims[0], 0));
        let _ = imp;
    }

    #[test]
    fn a_blanket_impl_applies_to_every_type() {
        let mut w = world();
        let (describe, dm) = w.p.interface("Describe", &[method("describe", 30)], 30);
        let (imp, ims) = w.p.implement_raw(
            None,
            generics(vec![generic("T", None)]),
            named("T", vec![], 31),
            Some(named("Describe", vec![], 31)),
            &[method("describe", 31)],
            31,
        );
        let p = &w.p;
        session!(p, bump, it, sess);
        let scope = sess.get_scope(w.impl_show_fn);

        for head in [
            Head::Prim(GraphPrimitive::Bool),
            Head::Adt(w.vec),
            Head::Slice,
        ] {
            let found = scope.find_methods_named(&head, s("describe"));
            assert_eq!(found.len(), 1, "{head:?}");
            assert_eq!(found[0].func, ims[0]);
        }
        let cands = scope.find_implementations(describe, &Head::Adt(w.vec));
        assert!(
            matches!(cands.as_slice(), [BoundSatisfactionCandidate::Impl(i)] if i.impl_info.item == imp)
        );

        let bool_: GraphType<'_> = it.alloc_graph_primitive(GraphPrimitive::Bool);
        let got = sess.resolve_interface_method(describe, &[], bool_, dm[0]);
        let ImplMethod::Impl { func, impl_args } = got else {
            panic!("{got:?}")
        };
        assert_eq!(func, ims[0]);
        assert_eq!(
            impl_args[0].as_type(),
            Some(bool_),
            "T is bound to the receiver"
        );
    }

    #[test]
    fn a_dyn_type_sees_its_interface_at_the_arguments_it_names() {
        use crate::graph_type::DynBound;
        let mut w = world();
        let (pair, _) = w.p.interface_with(
            "Pair",
            generics(vec![generic("X", None)]),
            &[method_with_body("first", 40)],
            40,
        );
        let p = &w.p;
        session!(p, bump, it, sess);
        let scope = sess.get_scope(w.impl_show_fn);
        let i32_ = it.alloc_graph_primitive(GraphPrimitive::I32);
        let args = Box::leak(vec![i32_].into_boxed_slice());
        let head = Head::Dyn(vec![DynBound {
            interface: pair,
            args,
        }]);

        let found = scope.find_methods_named(&head, s("first"));
        let [cand] = found.as_slice() else {
            panic!("{found:?}")
        };
        let Container::InterfaceDecl { interface, args } = &cand.container else {
            panic!("{:?}", cand.container)
        };
        assert_eq!((*interface, args.as_slice()), (pair, &[i32_][..]));

        let got = scope.find_implementations(pair, &head);
        assert_eq!(got.len(), 1);
        assert!(
            matches!(&got[0], BoundSatisfactionCandidate::Bound { args } if args.as_slice() == [i32_])
        );
        assert!(
            scope.find_implementations(w.show, &head).is_empty(),
            "another interface"
        );
    }

    #[test]
    fn default_methods_through_a_generic_impl_keep_the_impls_parameters() {
        let mut w = world();
        let (pair, pm) = w.p.interface_with(
            "Pair",
            generics(vec![generic("X", None)]),
            &[method_with_body("first", 40)],
            40,
        );

        let (imp, _) = w.p.implement_raw(
            Some(ImplSlot::Nominal(w.vec)),
            generics(vec![generic("T", None)]),
            named("Vec", vec![named("T", vec![], 41)], 41),
            Some(named("Pair", vec![named("T", vec![], 41)], 41)),
            &[],
            41,
        );
        let p = &w.p;
        session!(p, bump, it, sess);
        let scope = sess.get_scope(w.impl_show_fn);

        let found = scope.find_methods_named(&Head::Adt(w.vec), s("first"));
        let [cand] = found.as_slice() else {
            panic!("{found:?}")
        };
        let Container::Default {
            impl_info: via,
            interface,
            args,
        } = &cand.container
        else {
            panic!("{:?}", cand.container)
        };
        assert_eq!((via.item, *interface), (imp, pair));
        assert!(
            matches!(args[0].get_kind(), GraphTypeKind::GenericParam { owner, .. } if *owner == imp)
        );

        let i32_ = it.alloc_graph_primitive(GraphPrimitive::I32);
        let vec_i32 = it.alloc_adt(p, w.vec, &[i32_]);
        let got = sess.resolve_interface_method(pair, &[i32_], vec_i32, pm[0]);
        assert!(matches!(got, ImplMethod::Default), "{got:?}");
    }

    #[allow(non_snake_case)]
    fn Generic_with_bound() -> ir::ast::Generic<'static, 'static> {
        ir::ast::Generic {
            constraints: leak_slice(vec![named("Show", vec![], 7)]),
            ..generic("T", None)
        }
    }

    #[test]
    fn send_sync_auto_inference_supports_mutex_and_arc_across_parallel_analysis() {
        use crate::analysis::analyze;
        use crate::graph_resolver::tests::param;
        use ir::ast::{
            Block, Expr, Generic, InternalExprStmt, MutabilityState, ReturnStmt, Stmt, Type,
            TypeKind,
        };

        let mut p = Prog::default();
        let (_send, _) = p.interface("Send", &[], 1);
        let (_sync, _) = p.interface("Sync", &[], 2);

        let raw_ptr = ty(
            TypeKind::UnsafePointer {
                inner: leak(ty(TypeKind::U8, 3)),
                mutability_state: MutabilityState::Mut,
            },
            3,
        );
        let mutex = p.w.strukt(struct_decl(
            "Mutex",
            vec![generic("T", None)],
            vec![("ptr", raw_ptr)],
            3,
        ));
        let mallocator = p.w.strukt(struct_decl("Mallocator", vec![], vec![], 4));
        let arc = p.w.strukt(struct_decl(
            "Arc",
            vec![generic("T", None), generic("A", None)],
            vec![
                ("inner", named("T", vec![], 5)),
                ("alloc", named("A", vec![], 5)),
            ],
            5,
        ));

        let send_bound_t = Generic {
            constraints: leak_slice(vec![named("Send", vec![], 6)]),
            ..generic("T", None)
        };
        p.implement_raw(
            Some(ImplSlot::Nominal(mutex)),
            generics(vec![send_bound_t.clone()]),
            named("Mutex", vec![named("T", vec![], 6)], 6),
            Some(named("Send", vec![], 6)),
            &[],
            6,
        );
        p.implement_raw(
            Some(ImplSlot::Nominal(mutex)),
            generics(vec![send_bound_t]),
            named("Mutex", vec![named("T", vec![], 7)], 7),
            Some(named("Sync", vec![], 7)),
            &[],
            7,
        );

        let generic_send_f = Generic {
            constraints: leak_slice(vec![named("Send", vec![], 8)]),
            ..generic("F", None)
        };
        let generic_sync_f = Generic {
            constraints: leak_slice(vec![named("Sync", vec![], 9)]),
            ..generic("F", None)
        };
        let check_send_decl = ir::ast::FuncDecl {
            generics: generics(vec![generic_send_f]),
            ..func_decl(
                "check_send",
                vec![param("x", named("F", vec![], 8))],
                None,
                8,
            )
        };
        let check_sync_decl = ir::ast::FuncDecl {
            generics: generics(vec![generic_sync_f]),
            ..func_decl(
                "check_sync",
                vec![param("x", named("F", vec![], 9))],
                None,
                9,
            )
        };
        let check_send = p.w.add(
            "check_send",
            ItemRole::FuncSig,
            ItemDeclKind::Direct,
            None,
            DeclAst::Func(leak(check_send_decl)),
        );
        let check_sync = p.w.add(
            "check_sync",
            ItemRole::FuncSig,
            ItemDeclKind::Direct,
            None,
            DeclAst::Func(leak(check_sync_decl)),
        );
        p.w.by_name
            .entry(crate::nodes::SymbolName {
                name: s("check_send"),
                kind: SymbolKind::Const,
            })
            .or_default()
            .push(check_send);
        p.w.by_name
            .entry(crate::nodes::SymbolName {
                name: s("check_sync"),
                kind: SymbolKind::Const,
            })
            .or_default()
            .push(check_sync);

        let mutex_i64 = named("Mutex", vec![ty(TypeKind::I64, 10)], 10);
        let arc_mutex_i64 = named("Arc", vec![mutex_i64, named("Mallocator", vec![], 10)], 10);
        let alias_mutex_i64 = Type {
            kind: TypeKind::Ref {
                inner: leak(mutex_i64),
                ref_kind: RefKind::Alias,
                provenance: None,
            },
            nullable: false,
            span: sp(10),
        };

        let call_stmt = |callee_name: &'static str, arg_name: &'static str, line: usize| {
            let expr = leak(Expr::Call {
                callee: leak(Expr::Ident {
                    name: s(callee_name),
                    span: sp(line),
                }),
                generic_args: &[],
                arguments: leak_slice(vec![Expr::Ident {
                    name: s(arg_name),
                    span: sp(line),
                }]),
                span: sp(line),
            });
            Stmt::ExprStmt(leak(InternalExprStmt {
                expr,
                span: sp(line),
            }))
        };
        let ret_zero = |line: usize| {
            Stmt::Return(leak(ReturnStmt {
                value: Some(leak(Expr::Number {
                    value: 0,
                    span: sp(line),
                })),
                span: sp(line),
            }))
        };

        let ok_body = leak(Block {
            block: leak_slice(vec![
                call_stmt("check_send", "m", 11),
                call_stmt("check_sync", "m", 12),
                call_stmt("check_send", "a", 13),
                call_stmt("check_send", "r", 14),
                ret_zero(15),
            ]),
            span: sp(10),
        });
        let ok_fn = p.w.add(
            "ok_send_sync",
            ItemRole::FuncSig,
            ItemDeclKind::Direct,
            None,
            DeclAst::Func(leak(ir::ast::FuncDecl {
                body: Some(ok_body),
                ..func_decl(
                    "ok_send_sync",
                    vec![
                        param("m", mutex_i64),
                        param("a", arc_mutex_i64),
                        param("r", alias_mutex_i64),
                    ],
                    Some(ty(TypeKind::I32, 10)),
                    10,
                )
            })),
        );

        let mutex_raw = named("Mutex", vec![raw_ptr], 20);
        let bad_body = leak(Block {
            block: leak_slice(vec![call_stmt("check_send", "bad", 21), ret_zero(22)]),
            span: sp(20),
        });
        let bad_fn = p.w.add(
            "bad_mutex_raw",
            ItemRole::FuncSig,
            ItemDeclKind::Direct,
            None,
            DeclAst::Func(leak(ir::ast::FuncDecl {
                body: Some(bad_body),
                ..func_decl(
                    "bad_mutex_raw",
                    vec![param("bad", mutex_raw)],
                    Some(ty(TypeKind::I32, 20)),
                    20,
                )
            })),
        );

        let _ = (mutex, mallocator, arc, check_send, check_sync);
        let prog_ref = &p;
        session!(prog_ref, bump, it, sess);
        let run = analyze(&sess, &[ok_fn, bad_fn], &[]);

        let ok_entry = run
            .bodies
            .iter()
            .find(|(k, _)| *k == ok_fn)
            .map(|(_, e)| e)
            .unwrap();
        assert!(
            ok_entry.diags.is_empty(),
            "Mutex<i64>, Arc<Mutex<i64>, Mallocator>, and &alias Mutex<i64> should satisfy Send/Sync, got {:?}",
            ok_entry.diags
        );

        let bad_entry = run
            .bodies
            .iter()
            .find(|(k, _)| *k == bad_fn)
            .map(|(_, e)| e)
            .unwrap();
        assert_eq!(
            bad_entry.diags.len(),
            1,
            "Mutex<[*]mut u8> must fail Send bound, got {:?}",
            bad_entry.diags
        );
    }
}
