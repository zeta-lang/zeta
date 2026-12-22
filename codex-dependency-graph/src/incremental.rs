use std::{path::PathBuf, sync::Arc};

use ir::{
    hir::StrId,
    ir_hasher::{HashMap, HashSet},
};

use crate::{
    load_support::{ImportResolver, SOURCE_EXT},
    lookup::{ALL_KINDS, Lookup, Recorder, lookup_target},
    nodes::*,
    primitives::{CommitWork, Slot},
    project_scanner::{build_module_symbols, graph_ref_kind},
    sccs::Adjacency,
    scope::{FunctionScope, closure},
};

pub const MAIN_UNIT: UnitId = UnitId(0);
pub(crate) const MAX_REEXPORT_DEPTH: usize = 16;
const PACKAGE_FILE_NAME: &str = "package.zeta";

pub struct ChangeSet<'a, 'bump> {
    pub upserts: Vec<ModuleFacts<'a, 'bump>>,
    pub removed: Vec<CanonicalPath>,
}

#[derive(Debug)]
pub enum CommitError {
    Identity {
        path: PathBuf,
        source: IdentityError,
    },
}

impl std::fmt::Display for CommitError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Identity { path, source } => write!(f, "{}: {source}", path.display()),
        }
    }
}

impl std::error::Error for CommitError {}

#[derive(Debug, Default)]
pub struct CommitReport {
    pub revision: u64,
    pub added_modules: Vec<ModuleId>,
    pub removed_modules: Vec<ModuleId>,
    pub changed_modules: Vec<ModuleId>,
    pub added_items: Vec<ItemKey>,
    pub removed_items: Vec<ItemKey>,
    pub iface_changed_items: Vec<ItemKey>,
    pub graph_dirty: Vec<Owner>,
    pub rebuild: Vec<Owner>,
    pub item_sccs_changed: Vec<SccId>,
    pub item_sccs_removed: Vec<SccId>,
    pub module_sccs_changed: Vec<SccId>,
}

pub struct GraphDb<'a, 'bump> {
    pub(crate) current: Arc<DepGraphCompilation<'a, 'bump>>,
}

impl<'a, 'bump> GraphDb<'a, 'bump> {
    pub fn new(unit: UnitDecl) -> Self {
        Self::with_units(vec![unit])
    }

    pub fn with_units(units: Vec<UnitDecl>) -> Self {
        assert!(!units.is_empty(), "a graph needs at least one unit");
        let entries: Vec<UnitEntry> = units
            .into_iter()
            .enumerate()
            .map(|(i, decl)| UnitEntry {
                id: UnitId(i as _),
                decl,
            })
            .collect();
        let mut g = DepGraphCompilation {
            revision: Revision(0),
            module_registry: ModuleRegistry::new(),
            module_identities: ModuleIdentityState::new(),
            modules: Vec::new(),
            units: entries,
            indices: Indices {
                paths: Default::default(),
                units: UnitIndices {
                    packages: Default::default(),
                    methods: Default::default(),
                    interface_methods: Default::default(),
                },
                import_watch: Default::default(),
                auto_import: Default::default(),
            },
            dependencies: DependencyGraph {
                owners: Default::default(),
                reverse: Default::default(),
                module_reverse: Default::default(),
                missing: Default::default(),
                probes: Default::default(),
                footprints: Default::default(),
                call_layer: Default::default(),
                call_reverse: Default::default(),
            },
            module_sccs: DynScc::new(),
            item_sccs: DynScc::new(),
            cycles: Default::default(),
            diagnostics: Default::default(),
        };
        let ids: Vec<UnitId> = g.units.iter().map(|u| u.id).collect();
        for id in ids {
            g.indices.units.packages.insert(id, Default::default());
            g.indices.units.methods.insert(id, Default::default());
            g.indices
                .units
                .interface_methods
                .insert(id, Default::default());
        }
        Self {
            current: Arc::new(g),
        }
    }

    pub fn get_snapshot(&self) -> Arc<DepGraphCompilation<'a, 'bump>> {
        self.current.clone()
    }

    pub fn get_graph(&self) -> &DepGraphCompilation<'a, 'bump> {
        &self.current
    }

    pub fn ensure_unit(&mut self, decl: UnitDecl) -> UnitId {
        let mut st: DepGraphCompilation<'a, 'bump> = (*self.current).clone();
        if let Some(existing) = st.units.iter_mut().find(|u| u.decl.name == decl.name) {
            for r in decl.roots {
                if !existing.decl.roots.contains(&r) {
                    existing.decl.roots.push(r);
                }
            }
            for d in decl.deps {
                if !existing.decl.deps.iter().any(|e| e.unit == d.unit) {
                    existing.decl.deps.push(d);
                }
            }
            let id = existing.id;
            self.current = Arc::new(st);
            return id;
        }

        let id = UnitId(st.units.len() as u32);
        st.units.push(UnitEntry { id, decl });
        st.indices.units.packages.insert(id, Default::default());
        st.indices.units.methods.insert(id, Default::default());
        st.indices
            .units
            .interface_methods
            .insert(id, Default::default());
        self.current = Arc::new(st);
        id
    }

    pub fn add_unit_root(&mut self, unit_name: StrId, root: CanonicalPath) {
        let mut st: DepGraphCompilation<'a, 'bump> = (*self.current).clone();
        if let Some(u) = st.units.iter_mut().find(|u| u.decl.name == unit_name) {
            if !u.decl.roots.contains(&root) {
                u.decl.roots.push(root);
            }
            self.current = Arc::new(st);
        }
    }

    pub fn add_unit_dep(&mut self, unit_name: StrId, dep: UnitDep) {
        let mut st: DepGraphCompilation<'a, 'bump> = (*self.current).clone();
        if let Some(u) = st.units.iter_mut().find(|u| u.decl.name == unit_name) {
            if !u.decl.deps.iter().any(|e| e.unit == dep.unit) {
                u.decl.deps.push(dep);
            }
            self.current = Arc::new(st);
        }
    }

    pub fn publish_analysis_results(
        &mut self,
        fresh: Vec<crate::report::RenderedDiag>,
        owners: &[crate::analysis::OwnerRecord<'_>],
    ) {
        let mut st: DepGraphCompilation<'a, 'bump> = (*self.current).clone();
        crate::analysis::publish_analysis(&mut st, fresh);
        crate::analysis::publish_owners(&mut st, owners);
        self.current = Arc::new(st);
    }

    pub fn publish_analysis_for(
        &mut self,
        functions: &HashSet<ItemKey>,
        fresh: Vec<crate::report::RenderedDiag>,
        owners: &[crate::analysis::OwnerRecord<'_>],
    ) {
        let mut st: DepGraphCompilation<'a, 'bump> = (*self.current).clone();
        crate::analysis::publish_analysis(&mut st, fresh);
        st.clear_analysis_for(functions);
        crate::analysis::record_owners(&mut st, owners);
        self.current = Arc::new(st);
    }

    pub fn compute_function_scope(&self, report: &CommitReport) -> Option<FunctionScope> {
        let st: &DepGraphCompilation<'a, 'bump> = &self.current;
        let global = report
            .added_items
            .iter()
            .chain(&report.removed_items)
            .chain(&report.iface_changed_items)
            .any(|k| k.role == ItemRole::Impl || st.is_lang_item(*k));
        if global {
            return None;
        }

        let changed: Vec<ItemKey> = report
            .rebuild
            .iter()
            .filter_map(|o| match o {
                Owner::Item(k) => Some(*k),
                _ => None,
            })
            .collect();

        let mut affected = closure(changed.iter().copied(), |k, out| {
            if is_function(k) {
                ItemAdj(st).rdeps(k, out);
                out.retain(|n| is_function(*n));
            }
            st.push_body(k, out);
        });
        affected.extend(changed);
        affected.extend(report.removed_items.iter().copied());
        Some(self.compute_scope_of(affected))
    }

    pub fn compute_scope_of(&self, report: HashSet<ItemKey>) -> FunctionScope {
        let st: &DepGraphCompilation<'a, 'bump> = &self.current;
        let needed = closure(report.iter().copied(), |k, out| {
            ItemAdj(st).deps(k, out);
            out.retain(|n| is_function(*n));
            st.push_body(k, out);
        });
        FunctionScope { report, needed }
    }

    pub fn functions_in(&self, modules: impl IntoIterator<Item = ModuleId>) -> HashSet<ItemKey> {
        modules
            .into_iter()
            .filter_map(|m| self.current.get_entry(m))
            .flat_map(|e| e.identities.owned_keys())
            .filter(|k| is_function(*k))
            .collect()
    }

    pub fn into_graph(self) -> DepGraphCompilation<'a, 'bump> {
        Arc::try_unwrap(self.current).unwrap_or_else(|a| (*a).clone())
    }

    pub fn commit(
        &mut self,
        resolver: &ImportResolver,
        changes: ChangeSet<'a, 'bump>,
    ) -> Result<CommitReport, CommitError> {
        let mut st: DepGraphCompilation<'a, 'bump> = (*self.current).clone();
        let rev = Revision(st.revision.0 + 1);
        let mut w = CommitWork::default();

        let mut upserts = Vec::with_capacity(changes.upserts.len());
        let mut upsert_ids: HashSet<ModuleId> = HashSet::default();
        for facts in changes.upserts {
            let id = st
                .module_registry
                .get_or_insert(CanonicalPath::new(&facts.path));
            upsert_ids.insert(id);
            upserts.push((id, facts));
        }
        st.grow_per_module();

        for path in &changes.removed {
            let Some(id) = st.module_registry.get(path) else {
                continue;
            };
            if upsert_ids.contains(&id) || st.get_entry(id).is_none() {
                continue;
            }
            st.remove_module(id, &mut w);
        }

        for (id, facts) in upserts {
            st.install_module(id, facts, resolver, &upsert_ids, rev, &mut w)?;
        }

        if !w.changed {
            return Ok(CommitReport {
                revision: self.current.revision.0,
                ..Default::default()
            });
        }

        let mut woken: HashSet<Owner> = HashSet::default();
        st.wake(&w.touched, &mut woken);
        let mut recheck: HashSet<ModuleId> = w.wake_import.clone();
        for o in &woken {
            if let Owner::Module(m) = o {
                recheck.insert(*m);
            }
        }
        for p in &w.path_events {
            let mut keys = vec![p.clone()];
            if let Some(parent) = p.as_path().parent() {
                keys.push(CanonicalPath::new(parent));
            }
            for k in keys {
                if let Some(ws) = st.indices.import_watch.get(&k) {
                    recheck.extend(ws.iter().copied());
                }
            }
        }
        recheck.retain(|m| st.get_entry(*m).is_some());
        let mut recheck: Vec<ModuleId> = recheck.into_iter().collect();
        recheck.sort();
        let none: HashSet<ModuleId> = HashSet::default();
        for m in recheck {
            st.refresh_imports(m, resolver, &none, rev, &mut w);
        }

        let mut item_woken: HashSet<Owner> = HashSet::default();
        st.wake(&w.touched, &mut item_woken);
        for o in item_woken {
            if matches!(o, Owner::Item(_)) {
                w.dirty.insert(o);
            }
        }
        for m in std::mem::take(&mut w.all_dirty) {
            if let Some(entry) = st.get_entry(m) {
                w.dirty
                    .extend(entry.identities.owned_keys().map(Owner::Item));
            }
        }

        let impl_changes = if impls_may_have_changed(&self.current, &st, &w) {
            crate::impl_index::build(&self.current).changed_probes(&crate::impl_index::build(&st))
        } else {
            Vec::new()
        };

        let impls: Vec<ItemKey> = w
            .dirty
            .iter()
            .filter_map(|o| match o {
                Owner::Item(k) if k.role == ItemRole::Impl => Some(*k),
                _ => None,
            })
            .collect();
        let mut method_touched = Vec::new();
        for k in impls {
            st.index_impl_owner(k, &mut method_touched)?;
        }

        st.wake(&method_touched, &mut w.dirty);

        let mut changed_probes = w.touched.clone();
        changed_probes.extend(method_touched.iter().cloned());
        changed_probes.extend(impl_changes);
        let mut stale: HashSet<Owner> = HashSet::default();
        st.wake_analysis(&changed_probes, &mut stale);
        w.rebuild.extend(stale);

        let mut views: HashMap<ModuleId, ModuleView> = HashMap::default();
        let dirty: Vec<Owner> = w.dirty.iter().copied().collect();
        for o in dirty {
            let Owner::Item(k) = o else { continue };
            let Some(entry) = st.get_entry(k.module).cloned() else {
                continue;
            };
            if let std::collections::hash_map::Entry::Vacant(e) = views.entry(k.module) {
                let v = ModuleView::new(&entry).map_err(|source| CommitError::Identity {
                    path: entry.decl.path.clone(),
                    source,
                })?;
                e.insert(v);
            }
            let view = &views[&k.module];
            if !view.owned.contains(&k) {
                continue;
            }
            let (edges, record) =
                st.resolve_owner(&entry, view, k)
                    .map_err(|source| CommitError::Identity {
                        path: entry.decl.path.clone(),
                        source,
                    })?;
            if st.set_edges(o, edges, &mut w) {
                w.rebuild.insert(o);
            }
            st.swap_record(o, Slot::Edges, record);
            w.touched_modules.insert(k.module);
        }

        for m in w.touched_modules.clone() {
            st.recompute_diagnostics(m);
        }

        let mod_delta = std::mem::take(&mut w.mod_delta);
        let mut ms = std::mem::take(&mut st.module_sccs);
        let mrep = ms.repair(&ModuleAdj(&st), &mod_delta);
        st.module_sccs = ms;

        let item_delta = std::mem::take(&mut w.item_delta);
        let mut is = std::mem::take(&mut st.item_sccs);
        let irep = is.repair(&ItemAdj(&st), &item_delta);
        st.item_sccs = is;
        st.recompute_cycles(&irep, &w.cycle_recheck);

        st.close_rebuild_over_transparent(&mut w);

        #[cfg(debug_assertions)]
        st.check_invariants();

        st.revision = rev;
        let mut rep = std::mem::take(&mut w.rep);
        rep.revision = rev.0;
        rep.graph_dirty = w.dirty.iter().copied().collect();
        rep.rebuild = w
            .rebuild
            .iter()
            .copied()
            .filter(|o| match o {
                Owner::Item(k) => st.item_sccs.get_component_id(*k).is_some(),
                _ => true,
            })
            .collect();
        rep.changed_modules = w.installed.iter().copied().collect();
        rep.item_sccs_changed = irep.changed;
        rep.item_sccs_removed = irep.removed;
        rep.module_sccs_changed = mrep.changed;
        self.current = Arc::new(st);
        Ok(rep)
    }
}

fn is_function(key: ItemKey) -> bool {
    matches!(key.role, ItemRole::FuncSig | ItemRole::FuncBody)
}

fn impls_may_have_changed(
    old: &DepGraphCompilation<'_, '_>,
    new: &DepGraphCompilation<'_, '_>,
    w: &CommitWork,
) -> bool {
    let has_impls = |g: &DepGraphCompilation<'_, '_>, m: &ModuleId| {
        g.get_entry(*m).is_some_and(|e| !e.decl.impls.is_empty())
    };
    w.installed
        .iter()
        .chain(&w.rep.removed_modules)
        .any(|m| has_impls(old, m) || has_impls(new, m))
}

impl<'a, 'bump> DepGraphCompilation<'a, 'bump> {
    fn push_body(&self, key: ItemKey, out: &mut Vec<ItemKey>) {
        if let Some(&body) = self
            .get_entry(key.module)
            .and_then(|e| e.resolved.sig_to_body.get(&key))
        {
            out.push(body);
        }
    }

    fn is_lang_item(&self, key: ItemKey) -> bool {
        self.get_entry(key.module).is_some_and(|e| {
            e.decl
                .items
                .iter()
                .any(|i| i.lang.is_some() && e.identities.declaration_key(i.key).ok() == Some(key))
        })
    }

    pub(crate) fn unit_for_path(&self, path: &std::path::Path) -> UnitId {
        unit_for_path_in(&self.units, path)
    }

    pub fn dep_scope(&self, unit: UnitId, dep: UnitId) -> Option<DepScope> {
        let u = self.units.iter().find(|u| u.id == unit)?;
        u.decl
            .deps
            .iter()
            .find(|d| self.unit_by_name(d.unit) == Some(dep))
            .map(|d| d.scope.clone())
    }

    pub fn unit_by_name(&self, name: StrId) -> Option<UnitId> {
        self.units
            .iter()
            .find(|u| u.decl.name == name)
            .map(|u| u.id)
    }

    pub fn dep_units(&self, unit: UnitId) -> Vec<UnitId> {
        let mut out: Vec<UnitId> = Vec::new();
        if let Some(u) = self.units.iter().find(|u| u.id == unit) {
            for d in &u.decl.deps {
                if let Some(id) = self.unit_by_name(d.unit) {
                    if !out.contains(&id) {
                        out.push(id);
                    }
                }
            }
        }
        out
    }

    pub(crate) fn remove_module(&mut self, id: ModuleId, w: &mut CommitWork) {
        let idx = id.0 as usize;
        let Some(entry) = self.get_entry(id).cloned() else {
            return;
        };
        let unit = entry.unit;

        for key in entry.identities.owned_keys() {
            if let Some(rs) = self.dependencies.reverse.get(&Target::Item(key)) {
                w.rebuild.extend(rs.iter().map(|r| r.owner));
            }
            w.rep.removed_items.push(key);
        }

        if let Some(ds) = self.dependencies.module_reverse.get(&id) {
            for d in ds.iter() {
                w.wake_import.insert(d.dependent);
            }
        }

        for sym in entry.resolved.symbols.items.keys() {
            w.touched.push(ProbeKey::Symbol {
                module: id,
                sym: *sym,
            });
        }
        for (_, sym) in entry.resolved.symbols.nested.keys() {
            w.touched.push(ProbeKey::Symbol {
                module: id,
                sym: *sym,
            });
        }
        for name in entry.resolved.reexports.keys() {
            touch_name(w, id, *name);
        }
        let old_pkg = entry
            .decl
            .package_facts
            .as_ref()
            .map(|p| p.path.path.to_vec());
        if let Some(p) = &old_pkg {
            w.touched.push(ProbeKey::Package {
                unit,
                path: p.clone(),
            });
        }
        self.swap_package(unit, id, old_pkg.as_deref(), None);
        w.touched.push(ProbeKey::ModulePackage(id));

        for key in entry.identities.owned_keys() {
            self.forget_reported_calls(key, &mut w.item_delta);
        }

        let owners: Vec<Owner> = entry
            .identities
            .owned_keys()
            .map(Owner::Item)
            .chain(std::iter::once(Owner::Module(id)))
            .collect();
        for o in owners {
            self.retract_owner(o, unit, w);
            w.dirty.remove(&o);
        }

        let targets = import_targets(&entry.resolved);
        self.swap_module_deps(id, &targets, &[], w);
        let watch = watch_keys(&self.units, unit, &entry.decl);
        self.swap_watch(id, &watch, &[]);

        let path = CanonicalPath::new(&entry.decl.path);
        self.indices.paths.remove(&path);
        self.dependencies.module_reverse.remove(&id);
        self.drop_instances_of(id);
        self.modules[idx] = None;
        self.diagnostics.remove(&id);
        w.mod_delta.removed_nodes.push(id);

        w.path_events.push(path);
        w.rep.removed_modules.push(id);
        w.changed = true;
    }

    #[allow(unused)]
    pub(crate) fn known_delta(
        old: Option<&ModuleSymbols>,
        new: Option<&ModuleSymbols>,
    ) -> Vec<ProbeKey> {
        let empty: HashMap<SymbolName, Vec<ItemKey>> = HashMap::default();
        let o = old.map_or(&empty, |s| &s.known);
        let n = new.map_or(&empty, |s| &s.known);
        let mut out: Vec<ProbeKey> = Vec::new();
        for sym in o.keys().chain(n.keys()) {
            if o.get(sym) != n.get(sym) && !out.contains(&ProbeKey::Known(*sym)) {
                out.push(ProbeKey::Known(*sym));
            }
        }
        out
    }

    pub(crate) fn install_module(
        &mut self,
        id: ModuleId,
        facts: ModuleFacts<'a, 'bump>,
        resolver: &ImportResolver,
        upserts: &HashSet<ModuleId>,
        rev: Revision,
        w: &mut CommitWork,
    ) -> Result<(), CommitError> {
        let idx = id.0 as usize;
        let old = self.modules[idx].clone();

        if let Some(o) = &old {
            if o.decl.iface_fp == facts.iface_fp && o.decl.body_fp == facts.body_fp {
                let moved =
                    o.decl.items.len() == facts.items.len()
                        && o.decl.items.iter().zip(&facts.items).any(|(a, b)| {
                            a.span.line != b.span.line || a.span.column != b.span.column
                        });
                if moved {
                    self.modules[idx] = Some(Arc::new(ModuleEntry {
                        id: o.id,
                        unit: o.unit,
                        import_mode: o.import_mode,
                        decl: Arc::new(facts),
                        resolved: ResolvedModule {
                            symbols: o.resolved.symbols.clone(),
                            imports: o.resolved.imports.clone(),
                            reexports: o.resolved.reexports.clone(),
                            sig_to_body: o.resolved.sig_to_body.clone(),
                            local_imports: o.resolved.local_imports.clone(),
                            scopes: o.resolved.scopes.clone(),
                        },
                        source_changed_at: o.source_changed_at,
                        iface_changed_at: o.iface_changed_at,
                        body_changed_at: o.body_changed_at,
                        identities: o.identities.clone(),
                    }));
                    w.changed = true;
                }
                return Ok(());
            }
        }

        let unit = self.unit_for_path(&facts.path);
        let path_buf = facts.path.clone();
        let ierr = move |source: IdentityError| CommitError::Identity {
            path: path_buf.clone(),
            source,
        };

        let identities = self
            .module_identities
            .reconcile(id, &facts)
            .map_err(&ierr)?;
        let (symbols, scopes) = build_module_symbols(&facts, &identities).map_err(&ierr)?;
        let sig_to_body = build_sig_to_body(&facts, &identities).map_err(&ierr)?;
        let res = resolve_module_imports(self, resolver, upserts, &facts, id);

        let new_keys: HashSet<ItemKey> = identities.owned_keys().collect();
        let old_keys: HashSet<ItemKey> = old
            .as_ref()
            .map(|o| o.identities.owned_keys().collect())
            .unwrap_or_default();

        for k in old_keys.difference(&new_keys) {
            let o = Owner::Item(*k);
            if let Some(rs) = self.dependencies.reverse.get(&Target::Item(*k)) {
                w.rebuild.extend(rs.iter().map(|r| r.owner));
            }
            self.retract_owner(o, unit, w);
            w.dirty.remove(&o);
            w.rep.removed_items.push(*k);
            self.forget_reported_calls(*k, &mut w.item_delta);
        }
        for k in new_keys.difference(&old_keys) {
            w.dirty.insert(Owner::Item(*k));
            w.item_delta.added_nodes.push(*k);
            w.rep.added_items.push(*k);
        }

        let empty_syms: HashMap<SymbolName, Vec<ItemKey>> = HashMap::default();
        let old_syms = old
            .as_ref()
            .map_or(&empty_syms, |o| &o.resolved.symbols.items);
        for (sym, keys) in &symbols.items {
            let same = old_syms.get(sym).is_some_and(|ok| same_set(ok, keys));
            if !same {
                w.touched.push(ProbeKey::Symbol {
                    module: id,
                    sym: *sym,
                });
            }
        }
        for sym in old_syms.keys() {
            if !symbols.items.contains_key(sym) {
                w.touched.push(ProbeKey::Symbol {
                    module: id,
                    sym: *sym,
                });
            }
        }

        let empty_nested: HashMap<(ItemKey, SymbolName), Vec<ItemKey>> = HashMap::default();
        let old_nested = old
            .as_ref()
            .map_or(&empty_nested, |o| &o.resolved.symbols.nested);
        for (k, keys) in &symbols.nested {
            if !old_nested.get(k).is_some_and(|ok| same_set(ok, keys)) {
                w.touched.push(ProbeKey::Symbol {
                    module: id,
                    sym: k.1,
                });
            }
        }
        for k in old_nested.keys() {
            if !symbols.nested.contains_key(k) {
                w.touched.push(ProbeKey::Symbol {
                    module: id,
                    sym: k.1,
                });
            }
        }

        let empty_map: HashMap<ItemKey, ItemKey> = HashMap::default();
        let old_sb = old.as_ref().map_or(&empty_map, |o| &o.resolved.sig_to_body);
        for (sig, body) in &sig_to_body {
            if old_sb.get(sig) != Some(body)
                && let Some((name, _, _)) = identities.describe(*sig)
            {
                w.touched.push(function_probe(id, name));
            }
        }
        if let Some(o) = &old {
            for (sig, body) in old_sb {
                if sig_to_body.get(sig) != Some(body)
                    && let Some((name, _, _)) = o.identities.describe(*sig)
                {
                    w.touched.push(function_probe(id, name));
                }
            }
        }

        let empty_re: HashMap<StrId, Vec<ModuleId>> = HashMap::default();
        let old_re = old.as_ref().map_or(&empty_re, |o| &o.resolved.reexports);
        touch_reexport_delta(w, id, old_re, &res.reexports);

        let new_pkg = facts.package_facts.as_ref().map(|p| p.path.path.to_vec());
        let old_pkg = old
            .as_ref()
            .and_then(|o| o.decl.package_facts.as_ref().map(|p| p.path.path.to_vec()));
        if old_pkg != new_pkg {
            for p in old_pkg.iter().chain(new_pkg.iter()) {
                w.touched.push(ProbeKey::Package {
                    unit,
                    path: p.clone(),
                });
            }
            self.swap_package(unit, id, old_pkg.as_deref(), new_pkg.as_deref());
            w.touched.push(ProbeKey::ModulePackage(id));
            w.all_dirty.insert(id);
        }

        let new_sig = import_sig(&res.imports, &res.local_imports, &identities);
        let imports_changed = match &old {
            None => true,
            Some(o) => {
                import_sig(
                    &o.resolved.imports,
                    &o.resolved.local_imports,
                    &o.identities,
                ) != new_sig
            }
        };
        if imports_changed {
            w.all_dirty.insert(id);
        }
        let old_targets = old
            .as_ref()
            .map(|o| import_targets(&o.resolved))
            .unwrap_or_default();
        self.swap_module_deps(id, &old_targets, &res.targets, w);
        let old_watch = old
            .as_ref()
            .map(|o| watch_keys(&self.units, unit, &o.decl))
            .unwrap_or_default();
        let new_watch = watch_keys(&self.units, unit, &facts);
        self.swap_watch(id, &old_watch, &new_watch);
        self.swap_record(Owner::Module(id), Slot::Edges, res.record);
        if old.is_none() {
            w.mod_delta.added_nodes.push(id);
        }

        if let Some(o) = &old {
            let old_fps: HashMap<ItemKey, (Fingerprint, Fingerprint)> = o
                .decl
                .items
                .iter()
                .filter_map(|i| {
                    o.identities
                        .declaration_key(i.key)
                        .ok()
                        .map(|k| (k, (i.iface_fp, i.body_fp)))
                })
                .collect();
            let mut changed: HashSet<ItemKey> = HashSet::default();
            let mut parent_of: HashMap<ItemKey, ItemKey> = HashMap::default();
            for i in &facts.items {
                let k = identities.declaration_key(i.key).map_err(&ierr)?;
                if let Some(p) = i.parent {
                    parent_of.insert(k, identities.item_key(p).map_err(&ierr)?);
                }
                if let Some(&(fi, fb)) = old_fps.get(&k) {
                    if fi != i.iface_fp {
                        w.rep.iface_changed_items.push(k);
                        if let Some(rs) = self.dependencies.reverse.get(&Target::Item(k)) {
                            w.rebuild.extend(rs.iter().map(|r| r.owner));
                        }
                        changed.insert(k);
                    }
                    if fb != i.body_fp {
                        changed.insert(k);
                    }
                }
            }
            for k in &new_keys {
                let mut cur = *k;
                while let Some(&p) = parent_of.get(&cur) {
                    if changed.contains(&p) {
                        changed.insert(*k);
                        break;
                    }
                    cur = p;
                }
            }
            for k in changed {
                w.dirty.insert(Owner::Item(k));
                w.rebuild.insert(Owner::Item(k));
                if k.role == ItemRole::FuncBody {
                    self.drop_reported_calls(k, &mut w.item_delta);
                }
            }
        }
        for k in new_keys.difference(&old_keys) {
            w.rebuild.insert(Owner::Item(*k));
        }

        let iface_changed = old
            .as_ref()
            .is_none_or(|o| o.decl.iface_fp != facts.iface_fp);
        let body_changed = old.as_ref().is_none_or(|o| o.decl.body_fp != facts.body_fp);
        let entry = Arc::new(ModuleEntry {
            id,
            unit,
            import_mode: old
                .as_ref()
                .map_or(ModuleImportMode::Local, |o| o.import_mode),
            resolved: ResolvedModule {
                symbols,
                imports: res.imports,
                reexports: res.reexports,
                sig_to_body,
                local_imports: res.local_imports,
                scopes,
            },
            source_changed_at: rev,
            iface_changed_at: if iface_changed {
                rev
            } else {
                old.as_ref().map_or(rev, |o| o.iface_changed_at)
            },
            body_changed_at: if body_changed {
                rev
            } else {
                old.as_ref().map_or(rev, |o| o.body_changed_at)
            },
            identities,
            decl: Arc::new(facts),
        });

        let path = CanonicalPath::new(&entry.decl.path);
        self.indices.paths.insert(path.clone(), id);
        if old.is_none() {
            w.path_events.push(path);
            w.rep.added_modules.push(id);
        }
        self.modules[idx] = Some(entry);
        w.installed.insert(id);
        w.touched_modules.insert(id);
        w.changed = true;
        Ok(())
    }

    pub(crate) fn refresh_imports(
        &mut self,
        m: ModuleId,
        resolver: &ImportResolver,
        upserts: &HashSet<ModuleId>,
        rev: Revision,
        w: &mut CommitWork,
    ) {
        let Some(entry) = self.get_entry(m).cloned() else {
            return;
        };
        let res = resolve_module_imports(self, resolver, upserts, &entry.decl, m);

        self.swap_record(Owner::Module(m), Slot::Edges, res.record.clone());
        w.touched_modules.insert(m);

        touch_reexport_delta(w, m, &entry.resolved.reexports, &res.reexports);

        let old_sig = import_sig(
            &entry.resolved.imports,
            &entry.resolved.local_imports,
            &entry.identities,
        );
        let new_sig = import_sig(&res.imports, &res.local_imports, &entry.identities);
        if old_sig == new_sig && res.reexports == entry.resolved.reexports {
            return;
        }

        let old_targets = import_targets(&entry.resolved);
        self.swap_module_deps(m, &old_targets, &res.targets, w);

        let new_entry = Arc::new(ModuleEntry {
            id: m,
            unit: entry.unit,
            import_mode: entry.import_mode,
            decl: entry.decl.clone(),
            resolved: ResolvedModule {
                symbols: entry.resolved.symbols.clone(),
                imports: res.imports,
                reexports: res.reexports,
                sig_to_body: entry.resolved.sig_to_body.clone(),
                local_imports: res.local_imports,
                scopes: entry.resolved.scopes.clone(),
            },
            source_changed_at: entry.source_changed_at,
            iface_changed_at: rev,
            body_changed_at: entry.body_changed_at,
            identities: entry.identities.clone(),
        });
        self.modules[m.0 as usize] = Some(new_entry);
        if old_sig != new_sig {
            w.all_dirty.insert(m);
        }
        w.changed = true;
    }

    pub(crate) fn index_impl_owner(
        &mut self,
        key: ItemKey,
        touched: &mut Vec<ProbeKey>,
    ) -> Result<(), CommitError> {
        let Some(entry) = self.get_entry(key.module).cloned() else {
            return Ok(());
        };
        let owner = Owner::Item(key);
        let ierr = |source: IdentityError| CommitError::Identity {
            path: entry.decl.path.clone(),
            source,
        };

        let imp = entry
            .decl
            .impls
            .iter()
            .find(|i| entry.identities.item_key(i.item).ok() == Some(key));

        let mut record = Record::default();
        let mut contributions: Vec<MethodContribution> = Vec::new();
        let mut auto = false;

        if let Some(imp) = imp {
            let Some(self_type) = imp.head.nominal() else {
                return Ok(());
            };
            let target = entry.identities.target(self_type).map_err(&ierr)?;
            let mut rec = Recorder::default();
            match lookup_target(self, &entry, Some(imp.item), &target, &mut rec) {
                Lookup::AmbiguousOwner => {
                    record.diags.push(GraphDiagnosticKind::AmbiguousReference)
                }
                Lookup::Hits(hits) => {
                    let owners: Vec<ItemKey> = hits
                        .into_iter()
                        .filter(|k| k.role == ItemRole::Type)
                        .collect();
                    match owners.as_slice() {
                        [] => {}
                        [one] => {
                            let names = method_names(&entry);
                            let interface = imp.interface_type.is_some();
                            for &method in &imp.methods {
                                let Some(&name) = names.get(&method) else {
                                    continue;
                                };
                                let item = entry.identities.item_key(method).map_err(ierr)?;
                                let c = MethodContribution {
                                    is_interface: interface,
                                    contributed_method: ContributedMethodInfo {
                                        owner_type: TypeIdentity(*one),
                                        method_name: name,
                                    },
                                    method_item: item,
                                };
                                if !contributions.contains(&c) {
                                    contributions.push(c);
                                }
                            }
                        }
                        _ => record.diags.push(GraphDiagnosticKind::AmbiguousReference),
                    }
                }
            }
            auto = self.is_impl_auto_imports(&entry, imp, &mut rec);
            record.probes = rec.finish();
            debug_assert!(
                record
                    .probes
                    .iter()
                    .all(|p| !matches!(p, ProbeKey::Method { .. })),
                "impl indexing must not read the method index (it would need a worklist)"
            );
        }

        let old = self
            .dependencies
            .footprints
            .get(&owner)
            .map(|f| f.method_contributions.clone())
            .unwrap_or_default();
        self.swap_contributions(entry.unit, &old, &contributions, touched);
        self.dependencies
            .footprints
            .get_or_default(owner)
            .method_contributions = contributions;
        let was_auto = self
            .dependencies
            .footprints
            .get(&owner)
            .is_some_and(|f| f.auto_import);
        if was_auto != auto {
            self.adjust_auto_import(key.module, auto);
            self.dependencies
                .footprints
                .get_or_default(owner)
                .auto_import = auto;
        }
        self.swap_record(owner, Slot::Index, record);
        Ok(())
    }

    fn is_impl_auto_imports(
        &self,
        entry: &ModuleEntry<'a, 'bump>,
        imp: &ImplFacts<'a>,
        rec: &mut Recorder,
    ) -> bool {
        let pkg = |m: ModuleId| -> Option<Vec<StrId>> {
            self.get_entry(m)?
                .decl
                .package_facts
                .as_ref()
                .map(|p| p.path.path.to_vec())
        };
        let own = pkg(entry.id);
        let declaring = |target: &ScanRefTarget, role: ItemRole, rec: &mut Recorder| {
            let what = entry.identities.target(target).ok()?;
            let Lookup::Hits(hits) = lookup_target(self, entry, Some(imp.item), &what, rec) else {
                return None;
            };
            let mut mods = hits
                .into_iter()
                .filter(|k| k.role == role)
                .map(|k| k.module);
            let first = mods.next()?;
            mods.next().is_none().then_some(first)
        };
        let same_package = |dm: Option<ModuleId>, rec: &mut Recorder| match dm {
            Some(dm) => {
                rec.module_package(dm);
                pkg(dm) == own
            }
            None => false,
        };
        match &imp.interface_type {
            None => match imp.head.nominal() {
                Some(self_type) => {
                    let dm = declaring(self_type, ItemRole::Type, rec);
                    !same_package(dm, rec)
                }
                None => true,
            },
            Some(iface) => {
                let dm = declaring(iface, ItemRole::Interface, rec);
                same_package(dm, rec)
            }
        }
    }

    fn via_is_by_value(
        &self,
        entry: &ModuleEntry<'a, 'bump>,
        scope: ScanItemKey,
        via: &[ViaArg],
        rec: &mut Recorder,
        active: &mut HashSet<(ItemKey, u32)>,
    ) -> Result<bool, IdentityError> {
        for argument in via {
            if !self.generic_parameter_is_by_value(
                entry,
                scope,
                &argument.generic,
                argument.index,
                rec,
                active,
            )? {
                return Ok(false);
            }
        }

        Ok(true)
    }

    fn generic_parameter_is_by_value(
        &self,
        context: &ModuleEntry<'a, 'bump>,
        scope: ScanItemKey,
        generic_target: &RefTarget,
        parameter: u32,
        rec: &mut Recorder,
        active: &mut HashSet<(ItemKey, u32)>,
    ) -> Result<bool, IdentityError> {
        let hits = match lookup_target(self, context, Some(scope), generic_target, rec) {
            Lookup::Hits(hits) => hits,
            Lookup::AmbiguousOwner => return Ok(true),
        };

        let [generic_key] = hits.as_slice() else {
            return Ok(true);
        };

        let generic_key = *generic_key;

        if generic_key.role != ItemRole::Type {
            return Ok(true);
        }

        let Some(generic_entry) = self.get_entry(generic_key.module) else {
            return Ok(true);
        };

        let mut generic_facts = None;

        for item in &generic_entry.decl.items {
            if generic_entry.identities.declaration_key(item.key)? == generic_key {
                generic_facts = Some(item);
                break;
            }
        }

        let Some(generic_facts) = generic_facts else {
            return Ok(true);
        };

        let identity = (generic_key, parameter);

        if !active.insert(identity) {
            return Ok(true);
        }

        let result = (|| {
            let usages = generic_entry
                .identities
                .param_uses(&generic_facts.param_uses)?;

            let mut embeds = false;

            for usage in usages.iter().filter(|usage| usage.param == parameter) {
                let embeds_by_value = match &usage.how {
                    ParamHow::Direct => true,

                    ParamHow::Through(nested) => self.via_is_by_value(
                        generic_entry,
                        generic_facts.key.item_key,
                        nested,
                        rec,
                        active,
                    )?,
                };

                if embeds_by_value {
                    embeds = true;
                    break;
                }
            }

            Ok(embeds)
        })();

        active.remove(&identity);
        result
    }

    pub(crate) fn resolve_owner(
        &self,
        entry: &ModuleEntry<'a, 'bump>,
        view: &ModuleView,
        key: ItemKey,
    ) -> Result<(Vec<Edge<'a>>, Record), IdentityError> {
        let owner = Owner::Item(key);
        let mut edges: Vec<Edge<'a>> = Vec::new();
        let mut rec = Recorder::default();
        let mut record = Record::default();

        if let Some(&(sig, item_idx)) = view.body_sig.get(&key) {
            edges.push(Edge {
                from: owner,
                to: Target::Item(sig),
                edge_kind: EdgeKind::Structural,
                graph_ref_kind: GraphRefKind::ByPointer,
                span: entry.decl.items[item_idx].span,
                provenance: Provenance::Resolved,
            });
        }

        for &ri in view.refs_by_owner.get(&key).into_iter().flatten() {
            let r = &entry.decl.item_refs[ri];
            let what = entry.identities.target(&r.target)?;

            let hits = match lookup_target(self, entry, Some(r.from.item_key), &what, &mut rec) {
                Lookup::Hits(hits) => hits,
                Lookup::AmbiguousOwner => {
                    record.diags.push(GraphDiagnosticKind::AmbiguousReference);
                    continue;
                }
            };

            let to = match hits.as_slice() {
                [one] => Target::Item(*one),
                [] => {
                    let mk = MissingKey {
                        scope: entry.id,
                        target: what.clone(),
                    };
                    if !record.missing.contains(&mk) {
                        record.missing.push(mk);
                    }
                    record.diags.push(GraphDiagnosticKind::MissingReference);
                    Target::Missing {
                        scope: entry.id,
                        what,
                    }
                }
                _ => {
                    record.diags.push(GraphDiagnosticKind::AmbiguousReference);
                    continue;
                }
            };

            let mut dependency_kind = r.edge_kind;

            if dependency_kind == EdgeKind::TypeByValue && !r.via.is_empty() {
                let via = entry.identities.via(&r.via)?;
                let mut active = HashSet::default();

                let embeds_by_value =
                    self.via_is_by_value(entry, r.from.item_key, &via, &mut rec, &mut active)?;

                if !embeds_by_value {
                    dependency_kind = EdgeKind::TypeIndirect;
                }
            }

            let kind = graph_ref_kind(dependency_kind, r.from.item_key.role);
            let edge_kind = dependency_kind;
            let body = match &to {
                Target::Item(sig) if r.edge_kind.is_call() && sig.role == ItemRole::FuncSig => self
                    .get_entry(sig.module)
                    .and_then(|e| e.resolved.sig_to_body.get(sig))
                    .copied(),
                _ => None,
            };
            edges.push(Edge {
                from: owner,
                to,
                edge_kind,
                graph_ref_kind: kind,
                span: r.span,
                provenance: Provenance::Resolved,
            });
            if let Some(body) = body {
                edges.push(Edge {
                    from: owner,
                    to: Target::Item(body),
                    edge_kind,
                    graph_ref_kind: kind,
                    span: r.span,
                    provenance: Provenance::Resolved,
                });
            }
        }

        record.probes = rec.finish();
        Ok((edges, record))
    }

    pub(crate) fn close_rebuild_over_transparent(&self, w: &mut CommitWork) {
        let mut queue: Vec<ItemKey> = w
            .rebuild
            .iter()
            .filter_map(|o| match o {
                Owner::Item(k) => Some(*k),
                _ => None,
            })
            .collect();
        while let Some(k) = queue.pop() {
            let Some(rs) = self.dependencies.reverse.get(&Target::Item(k)) else {
                continue;
            };
            for r in rs.iter().filter(|r| r.kind.is_transparent()) {
                if w.rebuild.insert(r.owner) {
                    if let Owner::Item(d) = r.owner {
                        queue.push(d);
                    }
                }

                if r.kind == EdgeKind::Alias
                    && let Owner::Item(alias) = r.owner
                    && let Some(users) = self.dependencies.reverse.get(&Target::Item(alias))
                {
                    for u in users.iter() {
                        if w.rebuild.insert(u.owner)
                            && let Owner::Item(d) = u.owner
                        {
                            queue.push(d);
                        }
                    }
                }
            }
        }
    }
}

pub(crate) struct ItemAdj<'g, 'a, 'bump>(pub &'g DepGraphCompilation<'a, 'bump>);

impl Adjacency<ItemKey> for ItemAdj<'_, '_, '_> {
    fn deps(&self, n: ItemKey, out: &mut Vec<ItemKey>) {
        if let Some(edges) = self
            .0
            .dependencies
            .owners
            .get(&Owner::Item(n))
            .and_then(|o| o.resolved.as_ref())
        {
            for e in edges {
                if let Target::Item(t) = e.to
                    && !out.contains(&t)
                {
                    out.push(t);
                }
            }
        }
        if let Some(calls) = self.0.dependencies.call_layer.get(&n) {
            for c in calls {
                if self.0.is_live_body(c.target) && !out.contains(&c.target) {
                    out.push(c.target);
                }
            }
        }
    }

    fn rdeps(&self, n: ItemKey, out: &mut Vec<ItemKey>) {
        if let Some(rs) = self.0.dependencies.reverse.get(&Target::Item(n)) {
            for r in rs.iter() {
                if let Owner::Item(k) = r.owner
                    && !out.contains(&k)
                {
                    out.push(k);
                }
            }
        }
        if let Some(callers) = self.0.dependencies.call_reverse.get(&n) {
            for c in callers.iter() {
                if !out.contains(c) {
                    out.push(*c);
                }
            }
        }
    }
}

pub(crate) struct ModuleAdj<'g, 'a, 'bump>(pub &'g DepGraphCompilation<'a, 'bump>);

impl Adjacency<ModuleId> for ModuleAdj<'_, '_, '_> {
    fn deps(&self, n: ModuleId, out: &mut Vec<ModuleId>) {
        if let Some(e) = self.0.get_entry(n) {
            for t in import_targets(&e.resolved) {
                if self.0.get_entry(t).is_some() && !out.contains(&t) {
                    out.push(t);
                }
            }
        }
    }

    fn rdeps(&self, n: ModuleId, out: &mut Vec<ModuleId>) {
        if let Some(ds) = self.0.dependencies.module_reverse.get(&n) {
            for d in ds.iter() {
                if !out.contains(&d.dependent) {
                    out.push(d.dependent);
                }
            }
        }
    }
}

fn same_set(a: &[ItemKey], b: &[ItemKey]) -> bool {
    let mut x = a.to_vec();
    let mut y = b.to_vec();
    x.sort();
    y.sort();
    x == y
}

pub(crate) fn import_targets(r: &ResolvedModule) -> Vec<ModuleId> {
    let mut out = Vec::new();
    for &m in r.imports.iter().chain(r.local_imports.values().flatten()) {
        if !out.contains(&m) {
            out.push(m);
        }
    }
    out
}

fn import_sig(
    imports: &[ModuleId],
    local: &HashMap<ScanItemKey, Vec<ModuleId>>,
    ids: &ModuleIdentityMap,
) -> (Vec<ModuleId>, Vec<(ItemKey, Vec<ModuleId>)>) {
    let mut a = imports.to_vec();
    a.sort();
    let mut b: Vec<(ItemKey, Vec<ModuleId>)> = local
        .iter()
        .filter_map(|(scope, mods)| {
            let mut m = mods.clone();
            m.sort();
            ids.item_key(*scope).ok().map(|k| (k, m))
        })
        .collect();
    b.sort();
    (a, b)
}

fn function_probe(module: ModuleId, name: StrId) -> ProbeKey {
    ProbeKey::Symbol {
        module,
        sym: SymbolName {
            name,
            kind: SymbolKind::Function,
        },
    }
}

fn touch_name(w: &mut CommitWork, facade: ModuleId, name: StrId) {
    w.touched.push(ProbeKey::Reexport {
        module: facade,
        name,
    });
    for kind in ALL_KINDS {
        w.touched.push(ProbeKey::Symbol {
            module: facade,
            sym: SymbolName { name, kind },
        });
    }
}

fn touch_reexport_delta(
    w: &mut CommitWork,
    facade: ModuleId,
    old: &HashMap<StrId, Vec<ModuleId>>,
    new: &HashMap<StrId, Vec<ModuleId>>,
) {
    let sorted = |v: Option<&Vec<ModuleId>>| {
        let mut v = v.cloned().unwrap_or_default();
        v.sort();
        v
    };
    for name in old.keys().chain(new.keys()) {
        if sorted(old.get(name)) != sorted(new.get(name)) {
            touch_name(w, facade, *name);
        }
    }
}

fn watch_keys(
    units: &[UnitEntry],
    unit: UnitId,
    facts: &ModuleFacts<'_, '_>,
) -> Vec<CanonicalPath> {
    let mut keys: Vec<CanonicalPath> = Vec::new();
    for imp in &facts.imports {
        let (roots, rest) = import_scope(units, unit, imp.path.path);
        let mut rel = PathBuf::new();
        for s in rest {
            rel.push(s.as_str());
        }
        for root in &roots {
            let base = root.join(&rel);
            for k in [
                CanonicalPath::new(base.with_extension(SOURCE_EXT)),
                CanonicalPath::new(&base),
            ] {
                if !keys.contains(&k) {
                    keys.push(k);
                }
            }
        }
    }
    keys
}

pub(crate) fn unit_for_path_in(units: &[UnitEntry], path: &std::path::Path) -> UnitId {
    let canon = CanonicalPath::new(path);
    let path = canon.as_path();
    let mut best: Option<(usize, UnitId)> = None;
    for u in units {
        for root in &u.decl.roots {
            let root = root.as_path();
            if path.starts_with(root) {
                let depth = root.components().count();
                if best.is_none_or(|(d, _)| depth > d) {
                    best = Some((depth, u.id));
                }
            }
        }
    }
    best.unwrap_or((0, units.first().map_or(MAIN_UNIT, |u| u.id)))
        .1
}

fn import_scope<'s>(
    units: &[UnitEntry],
    unit: UnitId,
    segs: &'s [StrId],
) -> (Vec<PathBuf>, &'s [StrId]) {
    let Some(own) = units.iter().find(|u| u.id == unit) else {
        return (Vec::new(), segs);
    };
    if let Some((first, rest)) = segs.split_first() {
        for dep in &own.decl.deps {
            if dep.unit != *first {
                continue;
            }
            if let Some(target) = units.iter().find(|u| u.decl.name == dep.unit) {
                let roots = target
                    .decl
                    .roots
                    .iter()
                    .map(|r| r.as_path().to_path_buf())
                    .collect();
                return (roots, rest);
            }
        }
    }
    let mut roots: Vec<PathBuf> = own
        .decl
        .roots
        .iter()
        .map(|r| r.as_path().to_path_buf())
        .collect();
    for dep in &own.decl.deps {
        if matches!(dep.scope, DepScope::Implicit)
            && let Some(target) = units.iter().find(|u| u.decl.name == dep.unit)
        {
            for r in &target.decl.roots {
                let p = r.as_path().to_path_buf();
                if !roots.contains(&p) {
                    roots.push(p);
                }
            }
        }
    }
    (roots, segs)
}

pub(crate) fn resolve_import(
    units: &[UnitEntry],
    unit: UnitId,
    from: &std::path::Path,
    segs: &[StrId],
) -> Result<Vec<CanonicalPath>, crate::load_support::LoadError> {
    let (roots, rest) = import_scope(units, unit, segs);
    ImportResolver::new(roots).resolve(from, rest)
}

fn method_names(entry: &ModuleEntry<'_, '_>) -> HashMap<ScanItemKey, StrId> {
    entry
        .decl
        .items
        .iter()
        .map(|item| (item.key.item_key, item.key.name))
        .collect()
}

fn is_facade_file(path: &std::path::Path) -> bool {
    path.file_name().and_then(|n| n.to_str()) == Some(PACKAGE_FILE_NAME)
}

fn build_sig_to_body(
    facts: &ModuleFacts<'_, '_>,
    ids: &ModuleIdentityMap,
) -> Result<HashMap<ItemKey, ItemKey>, IdentityError> {
    let mut sigs: HashMap<(StrId, u64), ItemKey> = HashMap::default();
    for i in &facts.items {
        if i.key.item_key.role == ItemRole::FuncSig {
            sigs.insert((i.key.name, i.key.ordinal), ids.declaration_key(i.key)?);
        }
    }
    let mut out = HashMap::default();
    for i in &facts.items {
        if i.key.item_key.role == ItemRole::FuncBody {
            if let Some(&sig) = sigs.get(&(i.key.name, i.key.ordinal)) {
                out.insert(sig, ids.declaration_key(i.key)?);
            }
        }
    }
    Ok(out)
}

struct ImportResolution {
    imports: Vec<ModuleId>,
    local_imports: HashMap<ScanItemKey, Vec<ModuleId>>,
    reexports: HashMap<StrId, Vec<ModuleId>>,
    targets: Vec<ModuleId>,
    record: Record,
}

fn note_missing(record: &mut Record, module: ModuleId, path: &[StrId]) {
    let key = MissingKey {
        scope: module,
        target: RefTarget::Path(path.to_vec()),
    };
    if !record.missing.contains(&key) {
        record.missing.push(key);
    }
    record.diags.push(GraphDiagnosticKind::MissingDependency);
}

fn reexport_chain(
    st: &DepGraphCompilation<'_, '_>,
    start: ModuleId,
    name: StrId,
    record: &mut Record,
) -> Vec<ModuleId> {
    let mut out: Vec<ModuleId> = Vec::new();
    let mut frontier = vec![start];
    for _ in 0..MAX_REEXPORT_DEPTH {
        let mut next = Vec::new();
        for cur in frontier {
            record.probes.push(ProbeKey::Reexport { module: cur, name });
            for kind in ALL_KINDS {
                record.probes.push(ProbeKey::Symbol {
                    module: cur,
                    sym: SymbolName { name, kind },
                });
            }
            let Some(e) = st.get_entry(cur) else { continue };
            if e.resolved.symbols.items.keys().any(|s| s.name == name) {
                continue;
            }
            for &t in e.resolved.reexports.get(&name).into_iter().flatten() {
                if t != cur && !out.contains(&t) {
                    out.push(t);
                    next.push(t);
                }
            }
        }
        if next.is_empty() {
            break;
        }
        frontier = next;
    }
    let mut seen: HashSet<ProbeKey> = HashSet::default();
    record.probes.retain(|p| seen.insert(p.clone()));
    out
}

fn defines_name(
    st: &DepGraphCompilation<'_, '_>,
    module: ModuleId,
    name: StrId,
    upserts: &HashSet<ModuleId>,
) -> bool {
    match st.get_entry(module) {
        Some(e) => e.resolved.symbols.items.keys().any(|s| s.name == name),
        None => upserts.contains(&module),
    }
}

fn resolve_module_imports(
    st: &DepGraphCompilation<'_, '_>,
    _resolver: &ImportResolver,
    upserts: &HashSet<ModuleId>,
    facts: &ModuleFacts<'_, '_>,
    module: ModuleId,
) -> ImportResolution {
    let unit = st.unit_for_path(&facts.path);
    let mut imports = Vec::new();
    let mut local_imports: HashMap<ScanItemKey, Vec<ModuleId>> = HashMap::default();
    let mut reexports: HashMap<StrId, Vec<ModuleId>> = HashMap::default();
    let mut seen_imports: HashSet<(ModuleId, Option<StrId>)> = HashSet::default();
    let mut targets: Vec<ModuleId> = Vec::new();
    let mut record = Record::default();
    let facade = is_facade_file(&facts.path);

    for imp in &facts.imports {
        let Ok(paths) = resolve_import(&st.units, unit, &facts.path, imp.path.path) else {
            note_missing(&mut record, module, imp.path.path);
            continue;
        };
        for p in paths {
            let target = match st.module_registry.get(&p) {
                Some(t) if st.is_loaded(t, upserts) => t,
                _ => {
                    note_missing(&mut record, module, imp.path.path);
                    continue;
                }
            };

            let mut reached = vec![target];
            if let Some(member) = imp.path.member {
                if facade {
                    let v = reexports.entry(member).or_default();
                    if !v.contains(&target) {
                        v.push(target);
                        if v.len() > 1 {
                            record.diags.push(GraphDiagnosticKind::AmbiguousReexport);
                        }
                    }
                }
                reached.extend(reexport_chain(st, target, member, &mut record));
                if facade
                    && !reached
                        .iter()
                        .any(|&m| defines_name(st, m, member, upserts))
                {
                    let mut full = imp.path.path.to_vec();
                    full.push(member);
                    note_missing(&mut record, module, &full);
                }
            }

            for t in reached {
                match imp.scope {
                    None => {
                        if seen_imports.insert((t, imp.path.member)) {
                            imports.push(t);
                        }
                    }
                    Some(scope) => {
                        let v = local_imports.entry(scope).or_default();
                        if !v.contains(&t) {
                            v.push(t);
                        }
                    }
                }
                if !targets.contains(&t) {
                    targets.push(t);
                }
            }
        }
    }

    ImportResolution {
        imports,
        local_imports,
        reexports,
        targets,
        record,
    }
}

pub(crate) struct ModuleView {
    pub owned: HashSet<ItemKey>,
    pub refs_by_owner: HashMap<ItemKey, Vec<usize>>,
    pub body_sig: HashMap<ItemKey, (ItemKey, usize)>,
}

impl ModuleView {
    pub(crate) fn new(entry: &ModuleEntry<'_, '_>) -> Result<Self, IdentityError> {
        let ids = &entry.identities;
        let mut sigs: HashMap<(StrId, u64), ItemKey> = HashMap::default();
        for i in &entry.decl.items {
            if i.key.item_key.role == ItemRole::FuncSig {
                sigs.insert((i.key.name, i.key.ordinal), ids.declaration_key(i.key)?);
            }
        }
        let mut body_sig = HashMap::default();
        for (idx, item) in entry.decl.items.iter().enumerate() {
            if item.key.item_key.role != ItemRole::FuncBody {
                continue;
            }
            if let Some(&sig) = sigs.get(&(item.key.name, item.key.ordinal)) {
                body_sig.insert(ids.declaration_key(item.key)?, (sig, idx));
            }
        }
        let mut refs_by_owner: HashMap<ItemKey, Vec<usize>> = HashMap::default();
        for (idx, r) in entry.decl.item_refs.iter().enumerate() {
            refs_by_owner
                .entry(ids.declaration_key(r.from)?)
                .or_default()
                .push(idx);
        }
        Ok(Self {
            owned: ids.owned_keys().collect(),
            refs_by_owner,
            body_sig,
        })
    }
}
