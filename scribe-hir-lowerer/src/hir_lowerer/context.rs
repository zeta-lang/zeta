use codex_dependency_graph::ItemKey;
use codex_dependency_graph::graph_env::BodyEntry;
use codex_dependency_graph::incremental::GraphDb;
use ir::attributes::{AttrTable, AttrTarget, KnownKind};
use ir::auto_imports::AutoImportRegistry;
use ir::errors::reporter::ErrorReporter;
use ir::graph_ids::ModuleId;
use ir::hir::JoinStr;
use ir::hir::{HirEnum, HirExpr, HirFuncProto, RefKind};
use ir::hir::{HirFunc, HirInterface, HirStruct, HirType, StrId};
use ir::ir_hasher::{FxHashBuilder, FxHashMap};
use ir::registry::global_registry::{GlobalRegistry, TypeAliasEntry};
use ir::span::SourceSpan;
use std::cell::{Cell, RefCell};
use std::collections::HashSet;
use std::marker::PhantomData;
use std::rc::Rc;
use std::sync::{Arc, RwLock};
use zetaruntime::arena::GrowableAtomicBump;
use zetaruntime::string_pool::StringPool;

use crate::hir_lowerer::name_table::{NameTable, SharedNames};

pub type FxHashSet<T> = HashSet<T, FxHashBuilder>;

pub struct LoweringCtx<'a, 'bump> {
    pub structs: Arc<RwLock<FxHashMap<StrId, HirStruct<'a, 'bump>>>>,
    pub consts: Arc<RwLock<FxHashMap<StrId, HirExpr<'a, 'bump>>>>,
    pub interfaces: Arc<RwLock<FxHashMap<StrId, HirInterface<'a, 'bump>>>>,
    pub enums: Arc<RwLock<FxHashMap<StrId, HirEnum<'a, 'bump>>>>,
    pub functions: Arc<RwLock<FxHashMap<StrId, HirFunc<'a, 'bump>>>>,
    pub struct_owner_module: Arc<RwLock<FxHashMap<StrId, ModuleId>>>,
    pub enum_owner_module: Arc<RwLock<FxHashMap<StrId, ModuleId>>>,
    pub func_protos: RefCell<FxHashMap<StrId, HirFuncProto<'a, 'bump>>>,
    pub type_bindings: RefCell<FxHashMap<StrId, HirType<'a, 'bump>>>,
    pub variable_types: RefCell<FxHashMap<StrId, HirType<'a, 'bump>>>,
    pub generic_params: RefCell<HashSet<StrId>>,
    pub context: Arc<StringPool>,
    pub dep_graph: &'a RefCell<GraphDb<'a, 'bump>>,
    pub imported_modules: RefCell<FxHashMap<StrId, ModuleId>>,
    pub bump: &'bump GrowableAtomicBump<'bump>,
    pub module_idx: ModuleId,
    pub struct_interfaces: Arc<RwLock<FxHashMap<StrId, Vec<StrId>>>>,
    pub struct_methods: Arc<RwLock<FxHashMap<StrId, FxHashMap<StrId, StrId>>>>,
    pub instantiated_structs: Arc<RwLock<FxHashMap<(StrId, StrId), StrId>>>,
    pub instantiated_struct_origins:
        Arc<RwLock<FxHashMap<StrId, (StrId, Vec<HirType<'a, 'bump>>)>>>,

    pub current_this_type: RefCell<Option<HirType<'a, 'bump>>>,
    pub named_imports: RefCell<FxHashMap<StrId, ModuleId>>,
    pub auto_imports: Rc<RefCell<AutoImportRegistry>>,
    pub lowering_errors: RefCell<Vec<(String, SourceSpan<'a>)>>,
    pub type_aliases: Arc<RwLock<FxHashMap<StrId, TypeAliasEntry<'a, 'bump>>>>,
    pub(super) alias_resolution_stack: RefCell<Vec<StrId>>,
    pub module_consts: Arc<RwLock<FxHashMap<(ModuleId, StrId), HirExpr<'a, 'bump>>>>,
    pub attrs: RefCell<AttrTable<'a, 'bump>>,
    pub registry: GlobalRegistry<'a, 'bump>,
    pub call_sink: RefCell<super::call_report::CallSink<'a>>,
    /// Lookup names (mangled; plain for `main` and externs) of the free
    /// functions whose bodies to lower. `None` lowers every body. A skipped
    /// function has no body and reports no calls or errors.
    pub body_filter: Option<FxHashSet<usize>>,
    /// Inferred bodies by the address of their `FuncDecl` in the arena.
    pub body_entries: RefCell<FxHashMap<usize, Arc<BodyEntry<'a, 'bump>>>>,
    /// The body being lowered; `None` entries suspend lookups (type-level expressions).
    pub body_stack: RefCell<Vec<Option<Arc<BodyEntry<'a, 'bump>>>>>,
    pub index_misses: std::cell::Cell<usize>,
    pub names: RefCell<SharedNames>,
    pub func_names: Rc<RefCell<FxHashMap<ItemKey, StrId>>>, // FuncSig key -> mangled name
    pub decl_sigs: Rc<RefCell<FxHashMap<usize, ItemKey>>>,  // &FuncDecl address -> FuncSig key
    pub type_fallbacks: std::cell::Cell<usize>,
    pub call_fallbacks: std::cell::Cell<usize>,
    pub callee_key_hits: [std::cell::Cell<usize>; 2],
    pub value_fallbacks: Cell<usize>,
}

impl<'a, 'bump> LoweringCtx<'a, 'bump> {
    pub(super) fn resolve_type_path_name(
        &self,
        path: &[StrId],
        name: StrId,
        span: SourceSpan<'a>,
    ) -> StrId {
        if path.is_empty() {
            if let Some(known_id) = self.known_type(name) {
                return known_id;
            }
            if let Some(&target_module_idx) = self.named_imports.borrow().get(&name) {
                return self.mangle_via_module(target_module_idx, name);
            }

            if let Some(&target_module_idx) = self.imported_modules.borrow().get(&name) {
                return self.mangle_via_module(target_module_idx, name);
            }

            let own_candidate = self.mangle_type_name(name);
            if self.structs.read().unwrap().contains_key(&own_candidate)
                || self.enums.read().unwrap().contains_key(&own_candidate)
                || self.interfaces.read().unwrap().contains_key(&own_candidate)
            {
                return own_candidate;
            }

            let mut import_hit: Option<StrId> = None;
            let imported = self
                .dep_graph
                .borrow()
                .get_graph()
                .find_module_imports(self.module_idx);
            for idx in imported {
                if idx == self.module_idx {
                    continue;
                }
                let candidate = self.mangle_via_module(idx, name);
                if !self.type_exists(candidate) {
                    continue;
                }
                match import_hit {
                    None => import_hit = Some(candidate),
                    Some(prev) if prev != candidate => {
                        self.record_error(
                            format!(
                                "`{}` is ambiguous: found as `{}` and `{}` via imports; \
                                 add an explicit `import` to disambiguate",
                                name, prev, candidate
                            ),
                            span,
                        );
                    }
                    _ => {}
                }
            }
            if let Some(c) = import_hit {
                return c;
            }

            let mut found: Option<(ModuleId, StrId)> = None;

            let static_auto_paths: Vec<Vec<StrId>> = self
                .auto_imports
                .borrow()
                .paths()
                .map(|p| {
                    p.iter()
                        .map(|seg| StrId(self.context.intern(seg)))
                        .collect()
                })
                .collect();
            let impl_auto_paths = self
                .dep_graph
                .borrow()
                .get_graph()
                .get_auto_import_packages();

            for segments in static_auto_paths.into_iter().chain(impl_auto_paths) {
                let Some(target_module_idx) = self
                    .dep_graph
                    .borrow()
                    .get_graph()
                    .resolve_module_path(&segments)
                else {
                    continue;
                };
                if target_module_idx == self.module_idx {
                    continue;
                }
                let candidate = self.mangle_via_module(target_module_idx, name);
                let exists = self.structs.read().unwrap().contains_key(&candidate)
                    || self.enums.read().unwrap().contains_key(&candidate)
                    || self.interfaces.read().unwrap().contains_key(&candidate);
                if !exists {
                    continue;
                }
                match found {
                    None => found = Some((target_module_idx, candidate)),
                    Some((existing_idx, _)) if existing_idx != target_module_idx => {
                        let existing_pkg = self
                            .dep_graph
                            .borrow()
                            .get_graph()
                            .get_module_package(existing_idx, &self.context)
                            .unwrap_or_default();
                        let new_pkg = self
                            .dep_graph
                            .borrow()
                            .get_graph()
                            .get_module_package(target_module_idx, &self.context)
                            .unwrap_or_default();
                        self.record_error(
                            format!(
                                "`{}` is ambiguous: auto-imported from multiple packages \
                                 ({}, {}); add an explicit `import` to disambiguate",
                                name, existing_pkg, new_pkg,
                            ),
                            span,
                        );
                    }
                    _ => {}
                }
            }

            return found
                .map(|(_, candidate)| candidate)
                .unwrap_or(own_candidate);
        }

        let alias = *path.last().unwrap();
        if let Some(&target_module_idx) = self.imported_modules.borrow().get(&alias) {
            return self.mangle_via_module(target_module_idx, name);
        }

        if let Some(target_module_idx) = self
            .dep_graph
            .borrow()
            .get_graph()
            .resolve_module_path(path)
        {
            return self.mangle_via_module(target_module_idx, name);
        }

        let path_str = path.join("::");
        self.record_error(
            format!(
                "cannot resolve type path `{}::{}`: no module is registered for path `{}`, \
                 and `{}` is not an imported module alias. Check for a missing `import` or \
                 a module that hasn't been compiled yet.",
                path_str, &name, path_str, &alias,
            ),
            span,
        );
        name
    }

    fn type_exists(&self, key: StrId) -> bool {
        self.structs.read().unwrap().contains_key(&key)
            || self.enums.read().unwrap().contains_key(&key)
            || self.interfaces.read().unwrap().contains_key(&key)
    }

    pub(super) fn mangle_type_name(&self, name: StrId) -> StrId {
        self.dep_graph.borrow().get_graph().mangle_type_name_id(
            self.module_idx,
            name,
            &self.context,
        )
    }

    fn mangle_via_module(&self, target_module_idx: ModuleId, name: StrId) -> StrId {
        let db = self.dep_graph.borrow();
        let dg = db.get_graph();
        let real_idx = dg
            .canonical_member_module(target_module_idx, name)
            .unwrap_or(target_module_idx);
        dg.mangle_type_name_id(real_idx, name, &self.context)
    }

    pub(crate) fn record_error(&self, message: impl Into<String>, span: SourceSpan<'a>) {
        self.lowering_errors
            .borrow_mut()
            .push((message.into(), span));
    }

    /// `#[known]` function -> mangled name. Methods default to "Type.method".
    pub fn known_func(&self, name: &str) -> Option<StrId> {
        let key = StrId(self.context.intern(name));
        match self
            .registry
            .known
            .read()
            .unwrap()
            .get(&(KnownKind::Func, key))?
        {
            AttrTarget::Func(m) => Some(*m),
            _ => None,
        }
    }

    /// `#[known]` struct/enum/interface -> mangled name.
    pub fn known_type(&self, key: StrId) -> Option<StrId> {
        match self
            .registry
            .known
            .read()
            .unwrap()
            .get(&(KnownKind::Type, key))?
        {
            AttrTarget::Struct(m) | AttrTarget::Enum(m) | AttrTarget::Interface(m) => Some(*m),
            _ => None,
        }
    }

    /// Hand this to later phases (type checker, MIR lowerer) once lowering is done.
    pub fn known_snapshot(&self) -> FxHashMap<(KnownKind, StrId), AttrTarget> {
        self.registry.known.read().unwrap().clone()
    }
}

pub struct HirLowerer<'a, 'bump> {
    pub ctx: LoweringCtx<'a, 'bump>,
    pub error_reporter: ErrorReporter<'a>,
    _phantom: PhantomData<&'bump ()>,
}

impl<'a, 'bump> HirLowerer<'a, 'bump> {
    pub fn new(
        context: Arc<StringPool>,
        bump: &'bump GrowableAtomicBump<'bump>,
        dep_graph: &'a RefCell<GraphDb<'a, 'bump>>,
        registry: GlobalRegistry<'a, 'bump>,
        auto_imports: Rc<RefCell<AutoImportRegistry>>,
    ) -> Self {
        Self {
            ctx: LoweringCtx {
                structs: registry.structs.clone(),
                consts: registry.consts.clone(),
                enums: registry.enums.clone(),
                functions: registry.functions.clone(),
                func_protos: RefCell::new(FxHashMap::default()),
                interfaces: registry.interfaces.clone(),
                type_bindings: RefCell::new(FxHashMap::default()),
                variable_types: RefCell::new(FxHashMap::default()),
                generic_params: RefCell::new(HashSet::default()),
                enum_owner_module: registry.enum_owner_module.clone(),
                struct_owner_module: registry.struct_owner_module.clone(),
                context: context.clone(),
                bump,
                imported_modules: RefCell::new(FxHashMap::default()),
                alias_resolution_stack: RefCell::new(Vec::default()),
                dep_graph,
                module_idx: ModuleId(u32::MAX),
                struct_interfaces: registry.struct_interfaces.clone(),
                struct_methods: registry.struct_methods.clone(),
                current_this_type: RefCell::new(None),
                instantiated_structs: registry.instantiated_structs.clone(),
                instantiated_struct_origins: registry.instantiated_struct_origins.clone(),
                named_imports: RefCell::new(FxHashMap::default()),
                type_aliases: registry.type_aliases.clone(),
                module_consts: registry.module_consts.clone(),
                lowering_errors: RefCell::new(Vec::default()),
                auto_imports,
                attrs: RefCell::new(AttrTable::default()),
                registry: registry.clone(),
                call_sink: RefCell::new(Default::default()),
                body_filter: None,
                body_entries: RefCell::new(FxHashMap::default()),
                body_stack: RefCell::new(Vec::new()),
                index_misses: std::cell::Cell::new(0),
                names: RefCell::new(Arc::new(NameTable::default())),
                func_names: Rc::default(),
                decl_sigs: Rc::default(),
                type_fallbacks: Cell::default(),
                call_fallbacks: Cell::default(),
                value_fallbacks: Cell::default(),
                callee_key_hits: [Cell::new(0), Cell::new(0)],
            },

            error_reporter: ErrorReporter::new(),
            _phantom: PhantomData,
        }
    }

    pub fn set_body_filter(&mut self, only: Option<FxHashSet<usize>>) {
        self.ctx.body_filter = only;
    }

    pub fn set_name_table(&self, t: SharedNames) {
        *self.ctx.names.borrow_mut() = t;
    }

    pub fn lowering_errors(&self) -> std::cell::Ref<'_, Vec<(String, SourceSpan<'a>)>> {
        self.ctx.lowering_errors.borrow()
    }

    pub fn has_lowering_errors(&self) -> bool {
        !self.ctx.lowering_errors.borrow().is_empty()
    }

    pub fn is_generic_param(&self, name: StrId) -> bool {
        self.ctx.generic_params.borrow().contains(&name)
    }

    pub fn add_generic_param(&self, name: StrId) {
        self.ctx.generic_params.borrow_mut().insert(name);
    }

    pub fn remove_generic_param(&self, name: StrId) {
        self.ctx.generic_params.borrow_mut().remove(&name);
    }

    pub fn get_generic_params(&self) -> HashSet<StrId> {
        self.ctx.generic_params.borrow().clone()
    }

    pub(crate) fn lower_ref_kind(ref_kind: ir::ast::RefKind) -> RefKind {
        match ref_kind {
            ir::ast::RefKind::Shared => RefKind::Shared,
            ir::ast::RefKind::Alias => RefKind::Alias,
            ir::ast::RefKind::Unique => RefKind::Unique,
        }
    }
}
