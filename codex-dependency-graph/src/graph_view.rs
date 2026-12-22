use std::{
    collections::HashMap,
    sync::{Arc, OnceLock, PoisonError, RwLock},
};

use ir::{
    ast::Stmt,
    hir::StrId,
    ir_hasher::{FpHasher, HashCtx, StableHash},
};
use zetaruntime::string_pool::StringPool;

use crate::{
    graph_resolver::{DeclAst, Found, GraphAccess, ItemInfo, find_decl},
    graph_type::StableIds,
    impl_head::ImplTable,
    impl_index::{self},
    lookup::{Lookup, Recorder, lookup_target},
    nodes::{
        DepGraphCompilation, ItemKey, ItemRole, ModuleEntry, ModuleId, ProbeKey, RefTarget,
        ScanItemKey,
    },
    program::{LangItems, LangProblem, ProgramAccess},
};

pub trait AstProvider<'a> {
    fn find_stmts(&self, module: ModuleId) -> Option<&'a [Stmt<'a, 'a>]>;
}

pub struct LazyAst<'a, F> {
    load: F,
    done: RwLock<HashMap<ModuleId, Option<&'a [Stmt<'a, 'a>]>>>,
}

impl<'a, F> LazyAst<'a, F>
where
    F: Fn(ModuleId) -> Option<&'a [Stmt<'a, 'a>]>,
{
    pub fn new(load: F) -> Self {
        Self {
            load,
            done: RwLock::new(HashMap::new()),
        }
    }
}

impl<'a, F> AstProvider<'a> for LazyAst<'a, F>
where
    F: Fn(ModuleId) -> Option<&'a [Stmt<'a, 'a>]>,
{
    fn find_stmts(&self, module: ModuleId) -> Option<&'a [Stmt<'a, 'a>]> {
        if let Some(&hit) = self
            .done
            .read()
            .unwrap_or_else(PoisonError::into_inner)
            .get(&module)
        {
            return hit;
        }

        let loaded = (self.load)(module);
        *self
            .done
            .write()
            .unwrap_or_else(PoisonError::into_inner)
            .entry(module)
            .or_insert(loaded)
    }
}

pub struct ModuleIndex {
    pub(crate) by_key: HashMap<ItemKey, usize>,
    pub(crate) bodies: HashMap<(StrId, u64), ItemKey>,
    pub(crate) members: HashMap<ItemKey, Vec<ItemKey>>,
}

pub struct GraphView<'g, 'a, 'bump, P> {
    pub(crate) graph: &'g DepGraphCompilation<'a, 'bump>,
    ast: P,
    pool: &'g StringPool,
    index: RwLock<HashMap<ModuleId, Arc<ModuleIndex>>>,
    module_fp: RwLock<HashMap<ModuleId, u128>>,
    ids: RwLock<HashMap<ItemKey, u128>>,
    impls: OnceLock<ImplTable>,
}

impl<'g, 'a, 'bump, P: AstProvider<'a>> GraphView<'g, 'a, 'bump, P> {
    pub fn new(graph: &'g DepGraphCompilation<'a, 'bump>, ast: P, pool: &'g StringPool) -> Self {
        Self {
            graph,
            ast,
            pool,
            index: RwLock::new(HashMap::new()),
            module_fp: RwLock::new(HashMap::new()),
            ids: RwLock::new(HashMap::new()),
            impls: OnceLock::new(),
        }
    }

    /// The #[lang] items declared anywhere in the graph, in module order.
    ///
    /// #[lang] is a Zeta built-in native library type known directly by the compiler that are similar but have more than one representation (unlike #[known]). Such as `Range` and `InclusiveRange` which are both dereferences.
    pub fn native_lang_items(&self) -> Result<LangItems, LangProblem> {
        let mut lang = LangItems::default();
        for entry in self.graph.modules.iter().flatten() {
            for f in &entry.decl.items {
                let Some(name) = f.lang else { continue };
                if let Ok(key) = entry.identities.declaration_key(f.key) {
                    lang.record(name.as_str(), key)?;
                }
            }
        }
        Ok(lang)
    }

    /// Every function signature that has a body, in module then source order.
    pub fn functions(&self) -> Vec<ItemKey> {
        let mut out = Vec::new();
        for entry in self.graph.modules.iter().flatten() {
            for f in &entry.decl.items {
                if f.key.item_key.role != ItemRole::FuncSig {
                    continue;
                }
                if let Ok(key) = entry.identities.declaration_key(f.key) {
                    if self.find_func_body_of(key).is_some() {
                        out.push(key);
                    }
                }
            }
        }
        out
    }

    pub(crate) fn impls(&self) -> &ImplTable {
        self.impls.get_or_init(|| impl_index::build(self.graph))
    }

    pub(crate) fn entry(&self, module: ModuleId) -> Option<&'g ModuleEntry<'a, 'bump>> {
        self.graph.modules.get(module.0 as usize)?.as_deref()
    }

    pub(crate) fn index_of(&self, entry: &ModuleEntry<'a, 'bump>) -> Arc<ModuleIndex> {
        if let Some(i) = self
            .index
            .read()
            .unwrap_or_else(PoisonError::into_inner)
            .get(&entry.id)
        {
            return i.clone();
        }
        let mut by_key = HashMap::new();
        let mut bodies = HashMap::new();
        let mut members: HashMap<ItemKey, Vec<ItemKey>> = HashMap::new();

        for (i, f) in entry.decl.items.iter().enumerate() {
            let Ok(key) = entry.identities.declaration_key(f.key) else {
                continue;
            };
            by_key.insert(key, i);
            match f.key.item_key.role {
                ItemRole::FuncBody => {
                    bodies.insert((f.key.name, f.key.ordinal), key);
                }
                ItemRole::FuncSig => {
                    if let Some(parent) = f.parent.filter(|p| p.role == ItemRole::Interface) {
                        if let Ok(parent) = entry.identities.item_key(parent) {
                            members.entry(parent).or_default().push(key);
                        }
                    }
                }
                _ => {}
            }
        }

        for imp in &entry.decl.impls {
            if let Ok(imp_key) = entry.identities.item_key(imp.item) {
                let methods = imp
                    .methods
                    .iter()
                    .filter_map(|m| entry.identities.item_key(*m).ok())
                    .collect();
                members.insert(imp_key, methods);
            }
        }

        let built = Arc::new(ModuleIndex {
            by_key,
            bodies,
            members,
        });

        self.index
            .write()
            .unwrap_or_else(PoisonError::into_inner)
            .entry(entry.id)
            .or_insert(built)
            .clone()
    }

    fn scan_key(&self, key: ItemKey) -> Option<ScanItemKey> {
        let entry = self.entry(key.module)?;
        let i = *self.index_of(entry).by_key.get(&key)?;
        Some(entry.decl.items[i].key.item_key)
    }

    fn module_fingerprint(&self, entry: &ModuleEntry<'a, 'bump>) -> u128 {
        if let Some(&fp) = self
            .module_fp
            .read()
            .unwrap_or_else(PoisonError::into_inner)
            .get(&entry.id)
        {
            return fp;
        }
        let mut h = FpHasher::new();
        for b in entry.decl.path.to_string_lossy().bytes() {
            h.u8(b);
        }
        let fp = h.finish();
        *self
            .module_fp
            .write()
            .unwrap_or_else(PoisonError::into_inner)
            .entry(entry.id)
            .or_insert(fp)
    }
}

impl<'a, P: AstProvider<'a>> StableIds for GraphView<'_, 'a, '_, P> {
    fn stable_id(&self, key: ItemKey) -> u128 {
        if let Some(&id) = self
            .ids
            .read()
            .unwrap_or_else(PoisonError::into_inner)
            .get(&key)
        {
            return id;
        }
        let described = self
            .entry(key.module)
            .and_then(|e| e.identities.describe(key).map(|d| (e, d)));
        let mut h = FpHasher::new();
        match described {
            Some((entry, (name, ordinal, role))) => {
                h.u8(1);
                h.u128(self.module_fingerprint(entry));
                name.stable_hash(&HashCtx { pool: self.pool }, &mut h);
                h.u8(role as u8);
                h.u64(ordinal);
            }
            None => {
                h.u8(0);
                h.u64(u64::from(key.module.0));
                h.u64(u64::from(key.item.0));
                h.u8(key.role as u8);
            }
        }
        let id = h.finish();
        *self
            .ids
            .write()
            .unwrap_or_else(PoisonError::into_inner)
            .entry(key)
            .or_insert(id)
    }
}

impl<'a, P: AstProvider<'a>> GraphAccess<'a> for GraphView<'_, 'a, '_, P> {
    fn find_item(&self, key: ItemKey) -> Option<ItemInfo<'a>> {
        let entry = self.entry(key.module)?;
        let (name, _, _) = entry.identities.describe(key)?;
        let i = *self.index_of(entry).by_key.get(&key)?;
        let facts = &entry.decl.items[i];
        Some(ItemInfo {
            name,
            parent: facts.parent.and_then(|p| entry.identities.item_key(p).ok()),
            decl_kind: facts.decl_kind,
            span: facts.span,
        })
    }

    fn find_declaration(&self, key: ItemKey) -> Option<DeclAst<'a>> {
        let span = self.find_item(key)?.span;
        find_decl(self.ast.find_stmts(key.module)?, span)
    }

    fn lookup(&self, from: ItemKey, what: &RefTarget, probes: &mut Vec<ProbeKey>) -> Found {
        let Some(entry) = self.entry(from.module) else {
            return Found::Hits(Vec::new());
        };
        let mut rec = Recorder::default();
        let found = lookup_target(self.graph, entry, self.scan_key(from), what, &mut rec);
        probes.extend(rec.finish());
        match found {
            Lookup::Hits(hits) => Found::Hits(hits),
            Lookup::AmbiguousOwner => Found::Ambiguous,
        }
    }

    fn module_import_paths(&self, module: ModuleId, alias: StrId) -> Vec<Vec<StrId>> {
        let mut out: Vec<Vec<StrId>> = Vec::new();
        let Some(entry) = self.entry(module) else {
            return out;
        };

        for imp in &entry.decl.imports {
            let segs: &[StrId] = imp.path.path;
            if segs.is_empty() {
                continue;
            }
            let matches_alias = imp.alias == Some(alias) || segs.last() == Some(&alias);
            if matches_alias {
                let full = segs.to_vec();
                if !out.contains(&full) {
                    out.push(full);
                }
            }
        }

        out
    }

    fn auto_import_paths_for_alias(&self, alias: StrId) -> Vec<Vec<StrId>> {
        let mut out: Vec<Vec<StrId>> = Vec::new();

        for path in self.graph.get_auto_import_packages() {
            if path.last() == Some(&alias) && !out.contains(&path) {
                out.push(path);
            }
        }

        for (_unit, index) in self.graph.indices.units.packages.iter() {
            for path in index.keys() {
                if path.last() == Some(&alias) && !out.contains(path) {
                    out.push(path.clone());
                }
            }
        }

        out
    }
}

#[cfg(test)]
mod tests {
    use std::{path::PathBuf, sync::Arc};

    use ir::{
        ast::{Param, StructDecl, Type, TypeKind},
        hir::{StrId, Visibility},
        span::SourceSpan,
    };

    use super::*;
    use crate::{
        graph_resolver::{ItemDeclKind, TypeQueries},
        graph_type::GraphTypeInterner,
        nodes::{
            ItemFacts, ItemId, ItemIdx, ItemRole, ModuleFacts, ModuleIdentityMap, ResolvedModule,
            ScanKey, SymbolKind, SymbolName, TypeDeclKind,
        },
        type_query::QueryKey,
    };

    fn pool() -> &'static StringPool {
        static POOL: std::sync::OnceLock<StringPool> = std::sync::OnceLock::new();
        POOL.get_or_init(|| StringPool::new().unwrap())
    }

    fn s(x: &str) -> StrId {
        StrId(pool().intern(x))
    }

    fn sp(line: usize) -> SourceSpan<'static> {
        SourceSpan {
            line,
            column: 1,
            end_line: line,
            end_column: 2,
            ..SourceSpan::default()
        }
    }

    fn leak<T>(t: T) -> &'static T {
        Box::leak(Box::new(t))
    }

    fn ty(kind: TypeKind<'static, 'static>, line: usize) -> Type<'static, 'static> {
        Type {
            kind,
            nullable: false,
            span: sp(line),
        }
    }

    pub struct Fixture {
        graph: DepGraphCompilation<'static, 'static>,
        stmts: &'static [Stmt<'static, 'static>],
        wrap: ItemKey,
        holder: ItemKey,
    }

    pub fn fixture() -> Fixture {
        let module = ModuleId(0);
        let field = |name: &str, t: Type<'static, 'static>| {
            Param::Normal(leak(ir::ast::NormalParam {
                is_mut: false,
                name: s(name),
                type_annotation: t,
                visibility: Visibility::Public,
                span: sp(0),
                manual: false,
                default_value: None,
                multi_place: None,
            }))
        };
        let wrap_decl = leak(StructDecl {
            visibility: Visibility::Public,
            name: s("Wrap"),
            generics: Some(leak_slice(vec![ir::ast::Generic {
                type_name: s("T"),
                span: sp(0),
                is_const: false,
                is_static: false,
                constraints: &[],
                default_type: None,
                min_provenance: None,
            }])),
            params: Some(leak_slice(vec![field(
                "value",
                ty(
                    TypeKind::Struct {
                        name: s("T"),
                        path: &[],
                        generics: &[],
                    },
                    1,
                ),
            )])),
            name_span: sp(1),
            span: sp(1),
        });
        let holder_decl = leak(StructDecl {
            visibility: Visibility::Public,
            name: s("Holder"),
            generics: None,
            params: Some(leak_slice(vec![field(
                "w",
                ty(
                    TypeKind::Struct {
                        name: s("Wrap"),
                        path: &[],
                        generics: leak_slice(vec![ty(TypeKind::I32, 2)]),
                    },
                    2,
                ),
            )])),
            name_span: sp(2),
            span: sp(2),
        });
        let stmts = leak_slice(vec![
            Stmt::StructDecl(wrap_decl),
            Stmt::StructDecl(holder_decl),
        ]);

        let scan = |i: usize| ScanItemKey {
            item: ItemIdx(i),
            role: ItemRole::Type,
        };
        let (wrap, holder) = (
            ItemKey {
                module,
                item: ItemId(40),
                role: ItemRole::Type,
            },
            ItemKey {
                module,
                item: ItemId(7),
                role: ItemRole::Type,
            },
        );
        let mut decls = HashMap::default();
        decls.insert(wrap.item, (s("Wrap"), 0, ItemRole::Type));
        decls.insert(holder.item, (s("Holder"), 0, ItemRole::Type));
        let mut items = HashMap::default();
        items.insert(scan(0), wrap.item);
        items.insert(scan(1), holder.item);
        let identities = ModuleIdentityMap {
            module,
            items,
            decls,
        };
        let facts = ModuleFacts {
            path: PathBuf::from("src/a.zeta"),
            items: vec![
                ItemFacts {
                    key: ScanKey {
                        name: s("Wrap"),
                        item_key: scan(0),
                        ordinal: 0,
                    },
                    parent: None,
                    decl_kind: ItemDeclKind::TypeAlias(TypeDeclKind::Struct),
                    span: sp(1),
                    ..Default::default()
                },
                ItemFacts {
                    key: ScanKey {
                        name: s("Holder"),
                        item_key: scan(1),
                        ordinal: 0,
                    },
                    parent: None,
                    decl_kind: ItemDeclKind::TypeAlias(TypeDeclKind::Struct),
                    span: sp(2),
                    ..Default::default()
                },
            ],
            ..Default::default()
        };
        let mut resolved = ResolvedModule::default();
        for (name, key) in [("Wrap", wrap), ("Holder", holder)] {
            resolved.symbols.items.insert(
                SymbolName {
                    name: s(name),
                    kind: SymbolKind::Type,
                },
                vec![key],
            );
        }
        let entry = ModuleEntry {
            id: module,
            decl: Arc::new(facts),
            resolved,
            identities,
            ..Default::default()
        };
        Fixture {
            graph: DepGraphCompilation {
                modules: vec![Some(Arc::new(entry))],
                ..Default::default()
            },
            stmts,
            wrap,
            holder,
        }
    }

    fn leak_slice<T>(v: Vec<T>) -> &'static [T] {
        Box::leak(v.into_boxed_slice())
    }

    #[test]
    fn item_decl_and_ids_through_the_real_identity_map() {
        let f = fixture();
        let loads = std::cell::Cell::new(0);
        let view = GraphView::new(
            &f.graph,
            LazyAst::new(|_| {
                loads.set(loads.get() + 1);
                Some(f.stmts)
            }),
            pool(),
        );

        let info = view.find_item(f.holder).unwrap();
        assert_eq!(info.name, s("Holder"));
        assert!(matches!(
            info.decl_kind,
            ItemDeclKind::TypeAlias(TypeDeclKind::Struct)
        ));
        assert_eq!(info.span.line, 2);
        assert!(info.parent.is_none());

        assert!(
            matches!(view.find_declaration(f.holder), Some(DeclAst::Struct(d)) if d.name == s("Holder"))
        );
        assert!(
            matches!(view.find_declaration(f.wrap), Some(DeclAst::Struct(d)) if d.name == s("Wrap"))
        );
        assert_eq!(loads.get(), 1);

        let ghost = ItemKey {
            module: ModuleId(0),
            item: ItemId(999),
            role: ItemRole::Type,
        };
        assert!(view.find_item(ghost).is_none() && view.find_declaration(ghost).is_none());
        assert!(
            view.find_item(ItemKey {
                module: ModuleId(5),
                ..f.wrap
            })
            .is_none()
        );

        let (a, b) = (view.stable_id(f.wrap), view.stable_id(f.holder));
        assert_ne!(a, b);
        assert_ne!(view.stable_id(ghost), a);
        assert_eq!(view.stable_id(f.wrap), a);
    }

    #[test]
    fn stable_ids_do_not_depend_on_item_id_numbers() {
        let f = fixture();
        let mut g = fixture();
        let renumber = |k: ItemKey| ItemKey {
            item: ItemId(k.item.0 + 100),
            ..k
        };
        let entry = Arc::get_mut(g.graph.modules[0].as_mut().unwrap()).unwrap();
        let old = std::mem::take(&mut entry.identities);
        entry.identities = ModuleIdentityMap {
            module: old.module,
            items: old
                .items
                .iter()
                .map(|(k, v)| (*k, ItemId(v.0 + 100)))
                .collect(),
            decls: old
                .decls
                .iter()
                .map(|(k, v)| (ItemId(k.0 + 100), *v))
                .collect(),
        };
        let (v1, v2) = (
            GraphView::new(&f.graph, LazyAst::new(|_| Some(f.stmts)), pool()),
            GraphView::new(&g.graph, LazyAst::new(|_| Some(g.stmts)), pool()),
        );
        assert_eq!(
            v1.stable_id(f.wrap),
            v2.stable_id(renumber(g.wrap)),
            "the same declaration keeps its fingerprint"
        );
    }

    #[test]
    fn lookup_hands_back_hits_and_probes() {
        let f = fixture();
        let view = GraphView::new(&f.graph, LazyAst::new(|_| Some(f.stmts)), pool());
        let mut probes = Vec::new();
        let what = RefTarget::Name {
            name: s("Wrap"),
            kind: SymbolKind::Type,
        };
        match view.lookup(f.holder, &what, &mut probes) {
            Found::Hits(h) => assert_eq!(h, vec![f.wrap]),
            Found::Ambiguous => panic!("unambiguous"),
        }
        assert_eq!(probes.len(), 1);

        probes.clear();
        let missing = RefTarget::Name {
            name: s("Nope"),
            kind: SymbolKind::Type,
        };
        assert!(matches!(
            view.lookup(f.holder, &missing, &mut probes),
            Found::Hits(h) if h.is_empty()
        ));
        assert_eq!(probes.len(), 1);
    }

    #[test]
    fn inference_runs_end_to_end_over_the_view() {
        let f = fixture();
        let bump =
            zetaruntime::arena::GrowableAtomicBump::with_capacity_and_aligned(4096, 8).unwrap();
        let it = GraphTypeInterner::new(&bump, Arc::new(StringPool::new().unwrap()));
        let view = GraphView::new(&f.graph, LazyAst::new(|_| Some(f.stmts)), pool());

        let mut tq = TypeQueries::new(&view, &it, s("This"));
        let fields = tq.compute_field_types(f.holder);
        let crate::graph_resolver::Fields::Struct(fields) = &*fields else {
            panic!("a struct")
        };
        let i32t = it.alloc_graph_primitive(crate::graph_type::GraphPrimitive::I32);
        assert_eq!(fields[0].ty, it.alloc_adt(&view, f.wrap, &[i32t]));

        let d = tq.take_diagnostics();
        assert!(d.types.is_empty() && d.cycles.is_empty());
        assert!(tq.is_cached(QueryKey::FieldTypes(f.holder)));
        assert!(!tq.get_probes()[&QueryKey::FieldTypes(f.holder)].is_empty());
    }
}
