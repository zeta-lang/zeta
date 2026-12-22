use std::sync::Arc;

use ir::{hir::StrId, ir_hasher::HashSet};

use crate::{incremental::CommitReport, nodes::*, sccs::Delta};

#[derive(Default)]
pub(crate) struct CommitWork {
    /// Probe keys whose underlying shared state changed in this commit.
    pub touched: Vec<ProbeKey>,
    /// Owners whose edges must be recomputed.
    pub dirty: HashSet<Owner>,
    /// Modules whose every owner must be recomputed (imports/package changed).
    pub all_dirty: HashSet<ModuleId>,
    pub touched_modules: HashSet<ModuleId>,
    /// Importers of removed modules.
    pub wake_import: HashSet<ModuleId>,
    /// Modules installed (not skipped) in this commit.
    pub installed: HashSet<ModuleId>,
    /// Files that appeared or disappeared (feed the import watchers).
    pub path_events: Vec<CanonicalPath>,
    pub rebuild: HashSet<Owner>,
    pub changed: bool,
    pub rep: CommitReport,
    /// Node and edge deltas for the two SCC repairs.
    pub item_delta: Delta<ItemKey>,
    pub mod_delta: Delta<ModuleId>,
    /// Items whose outgoing edge kinds changed (illegal-cycle recheck).
    pub cycle_recheck: HashSet<ItemKey>,
}

#[derive(Clone, Copy, PartialEq, Eq)]
pub(crate) enum Slot {
    Edges,
    Index,
    Analysis,
}

pub(crate) fn grow<T: Default>(v: &mut Vec<T>, len: usize) {
    if v.len() < len {
        v.resize_with(len, Default::default);
    }
}

fn item_of(t: &Target) -> Option<ItemKey> {
    match t {
        Target::Item(k) => Some(*k),
        _ => None,
    }
}

impl<'a, 'bump> DepGraphCompilation<'a, 'bump> {
    pub(crate) fn get_entry(&self, m: ModuleId) -> Option<&Arc<ModuleEntry<'a, 'bump>>> {
        self.modules.get(m.0 as usize).and_then(|e| e.as_ref())
    }

    pub(crate) fn is_loaded(&self, id: ModuleId, upserts: &HashSet<ModuleId>) -> bool {
        self.get_entry(id).is_some() || upserts.contains(&id)
    }

    pub(crate) fn grow_per_module(&mut self) {
        let len = self.module_registry.len();
        grow(&mut self.modules, len);
    }

    /// Owners that probed any of `probes`.
    pub(crate) fn wake(&self, probes: &[ProbeKey], out: &mut HashSet<Owner>) {
        for p in probes {
            if let Some(os) = self.dependencies.probes.get(p) {
                out.extend(os.iter().copied());
            }
        }
    }

    /// Owners whose *analysis* read any of `probes`, but an owner that only resolved edges through a probe is not stale as an inference result.
    pub(crate) fn wake_analysis(&self, probes: &[ProbeKey], out: &mut HashSet<Owner>) {
        for p in probes {
            let Some(os) = self.dependencies.probes.get(p) else {
                continue;
            };
            out.extend(os.iter().copied().filter(|o| {
                self.dependencies
                    .footprints
                    .get(o)
                    .is_some_and(|f| f.analysis.probes.contains(p))
            }));
        }
    }

    pub(crate) fn clear_analysis_for(&mut self, functions: &HashSet<ItemKey>) {
        let stale: Vec<(Owner, Vec<ProbeKey>)> = self
            .dependencies
            .footprints
            .iter()
            .filter(|(o, _)| match o {
                Owner::Item(k) => functions.contains(k),
                Owner::Instance { item, .. } => functions.contains(item),
                _ => false,
            })
            .map(|(o, f)| (*o, f.analysis.probes.clone()))
            .collect();
        for (owner, probes) in stale {
            self.unregister_probes(owner, &probes);
            if matches!(owner, Owner::Instance { .. }) {
                self.dependencies.footprints.remove(&owner);
            } else if let Some(fp) = self.dependencies.footprints.get_mut(&owner) {
                fp.analysis = Record::default();
            }
        }
    }

    /// Forgets every analysis result
    pub(crate) fn clear_analysis(&mut self) {
        let stale: Vec<(Owner, Vec<ProbeKey>)> = self
            .dependencies
            .footprints
            .iter()
            .filter(|(o, f)| matches!(o, Owner::Instance { .. }) || !f.analysis.probes.is_empty())
            .map(|(o, f)| (*o, f.analysis.probes.clone()))
            .collect();
        for (owner, probes) in stale {
            self.unregister_probes(owner, &probes);
            if matches!(owner, Owner::Instance { .. }) {
                self.dependencies.footprints.remove(&owner);
            } else if let Some(fp) = self.dependencies.footprints.get_mut(&owner) {
                fp.analysis = Record::default();
            }
        }
    }

    pub(crate) fn drop_instances_of(&mut self, module: ModuleId) {
        let gone: Vec<(Owner, Vec<ProbeKey>)> = self
            .dependencies
            .footprints
            .iter()
            .filter(|(o, _)| matches!(o, Owner::Instance { item, .. } if item.module == module))
            .map(|(o, f)| (*o, f.analysis.probes.clone()))
            .collect();
        for (owner, probes) in gone {
            self.unregister_probes(owner, &probes);
            self.dependencies.footprints.remove(&owner);
        }
    }

    fn register_probes(&mut self, owner: Owner, probes: &[ProbeKey]) {
        for p in probes {
            self.dependencies
                .probes
                .get_or_default(p.clone())
                .push(owner);
        }
    }

    fn unregister_probes(&mut self, owner: Owner, probes: &[ProbeKey]) {
        for p in probes {
            let empty = match self.dependencies.probes.get_mut(p) {
                Some(v) => {
                    if let Some(pos) = v.iter().position(|o| *o == owner) {
                        v.swap_remove(pos);
                    }
                    v.is_empty()
                }
                None => false,
            };
            if empty {
                self.dependencies.probes.remove(p);
            }
        }
    }

    fn register_missing(&mut self, owner: Owner, keys: &[MissingKey]) {
        for k in keys {
            let v = self.dependencies.missing.get_or_default(k.clone());
            if !v.contains(&owner) {
                v.push(owner);
            }
        }
    }

    fn unregister_missing(&mut self, owner: Owner, keys: &[MissingKey]) {
        for k in keys {
            let empty = match self.dependencies.missing.get_mut(k) {
                Some(v) => {
                    v.retain(|o| *o != owner);
                    v.is_empty()
                }
                None => false,
            };
            if empty {
                self.dependencies.missing.remove(k);
            }
        }
    }

    /// Replaces one of an owner's records
    pub(crate) fn swap_record(&mut self, owner: Owner, slot: Slot, new: Record) {
        let fp = self.dependencies.footprints.get_or_default(owner);
        let target = match slot {
            Slot::Edges => &mut fp.edges,
            Slot::Index => &mut fp.index,
            Slot::Analysis => &mut fp.analysis,
        };
        let old = std::mem::replace(target, new.clone());
        self.unregister_probes(owner, &old.probes);
        self.unregister_missing(owner, &old.missing);
        self.register_probes(owner, &new.probes);
        self.register_missing(owner, &new.missing);
    }

    fn remove_reverse(&mut self, to: &Target, owner: Owner, kind: EdgeKind) {
        let empty = match self.dependencies.reverse.get_mut(to) {
            Some(v) => {
                v.retain(|e| !(e.owner == owner && e.kind == kind));
                v.is_empty()
            }
            None => false,
        };
        if empty {
            self.dependencies.reverse.remove(to);
        }
    }

    fn add_reverse(&mut self, to: &Target, owner: Owner, kind: EdgeKind) {
        let v = self.dependencies.reverse.get_or_default(to.clone());
        if !v.iter().any(|e| e.owner == owner && e.kind == kind) {
            v.push(ReverseEdge { owner, kind });
        }
    }

    pub(crate) fn set_edges(
        &mut self,
        owner: Owner,
        new: Vec<Edge<'a>>,
        w: &mut CommitWork,
    ) -> bool {
        let old_keys: HashSet<(Target, EdgeKind)> = self
            .dependencies
            .owners
            .get(&owner)
            .and_then(|o| o.resolved.as_ref())
            .map(|v| v.iter().map(|e| (e.to.clone(), e.edge_kind)).collect())
            .unwrap_or_default();
        let new_keys: HashSet<(Target, EdgeKind)> =
            new.iter().map(|e| (e.to.clone(), e.edge_kind)).collect();

        for (to, kind) in old_keys.difference(&new_keys) {
            self.remove_reverse(to, owner, *kind);
        }
        for (to, kind) in new_keys.difference(&old_keys) {
            self.add_reverse(to, owner, *kind);
        }

        if let Owner::Item(from) = owner {
            let old_to: HashSet<ItemKey> =
                old_keys.iter().filter_map(|(t, _)| item_of(t)).collect();
            let new_to: HashSet<ItemKey> =
                new_keys.iter().filter_map(|(t, _)| item_of(t)).collect();
            for t in old_to.difference(&new_to) {
                w.item_delta.removed_edges.push((from, *t));
            }
            for t in new_to.difference(&old_to) {
                w.item_delta.added_edges.push((from, *t));
            }
            if old_keys != new_keys {
                w.cycle_recheck.insert(from);
            }
        }

        if new.is_empty() {
            let drop_entry = self
                .dependencies
                .owners
                .get(&owner)
                .is_some_and(|o| o.syntactic.is_empty());
            if drop_entry {
                self.dependencies.owners.remove(&owner);
            } else if let Some(o) = self.dependencies.owners.get_mut(&owner) {
                o.resolved = None;
            }
        } else {
            self.dependencies
                .owners
                .get_or_insert_with(owner, || OwnerEdges {
                    resolved: None,
                    syntactic: Vec::new(),
                })
                .resolved = Some(new);
        }
        old_keys != new_keys
    }

    fn method_index_mut(&mut self, unit: UnitId, interface: bool) -> &mut MethodIndex {
        let idx = if interface {
            &mut self.indices.units.interface_methods
        } else {
            &mut self.indices.units.methods
        };
        idx.entry(unit).or_default()
    }

    /// Applies the difference between an impl owner's old and new method
    /// contributions and records the method probes that difference touches.
    pub(crate) fn swap_contributions(
        &mut self,
        unit: UnitId,
        old: &[MethodContribution],
        new: &[MethodContribution],
        touched: &mut Vec<ProbeKey>,
    ) {
        for c in old.iter().filter(|c| !new.contains(c)) {
            let MethodContribution {
                is_interface: interface,
                contributed_method,
                method_item,
            } = *c;
            let ContributedMethodInfo {
                owner_type: key,
                method_name,
            } = contributed_method;
            let index = self.method_index_mut(unit, interface);
            let empty = match index.get_mut(&contributed_method) {
                Some(v) => {
                    v.retain(|k| *k != method_item);
                    v.is_empty()
                }
                None => false,
            };
            if empty {
                index.remove(&contributed_method);
            }
            touched.push(ProbeKey::Method {
                unit,
                owner: key,
                name: method_name,
                interface,
            });
        }
        for c in new.iter().filter(|c| !old.contains(c)) {
            let MethodContribution {
                is_interface: interface,
                contributed_method,
                method_item: item,
            } = *c;
            let v = self
                .method_index_mut(unit, interface)
                .get_or_default(contributed_method);
            if !v.contains(&item) {
                v.push(item);
            }
            touched.push(ProbeKey::Method {
                unit,
                owner: contributed_method.owner_type,
                name: contributed_method.method_name,
                interface,
            });
        }
    }

    pub(crate) fn swap_package(
        &mut self,
        unit: UnitId,
        module: ModuleId,
        old: Option<&[StrId]>,
        new: Option<&[StrId]>,
    ) {
        if old == new {
            return;
        }
        let idx = self.indices.units.packages.entry(unit).or_default();
        if let Some(p) = old {
            let key = p.to_vec();
            let empty = match idx.get_mut(&key) {
                Some(v) => {
                    v.retain(|m| *m != module);
                    v.is_empty()
                }
                None => false,
            };
            if empty {
                idx.remove(&key);
            }
        }
        if let Some(p) = new {
            let v = idx.get_or_default(p.to_vec());
            if !v.contains(&module) {
                v.push(module);
            }
        }
    }

    pub(crate) fn swap_module_deps(
        &mut self,
        module: ModuleId,
        old: &[ModuleId],
        new: &[ModuleId],
        w: &mut CommitWork,
    ) {
        for t in old.iter().filter(|t| !new.contains(t)) {
            let empty = match self.dependencies.module_reverse.get_mut(t) {
                Some(v) => {
                    v.retain(|d| d.dependent != module);
                    v.is_empty()
                }
                None => false,
            };
            if empty {
                self.dependencies.module_reverse.remove(t);
            }
            w.mod_delta.removed_edges.push((module, *t));
        }
        for t in new.iter().filter(|t| !old.contains(t)) {
            self.dependencies
                .module_reverse
                .get_or_default(*t)
                .push(ModuleDep {
                    dependent: module,
                    kind: EdgeKind::Import,
                });
            w.mod_delta.added_edges.push((module, *t));
        }
    }

    pub(crate) fn swap_watch(
        &mut self,
        module: ModuleId,
        old: &[CanonicalPath],
        new: &[CanonicalPath],
    ) {
        for k in old.iter().filter(|k| !new.contains(k)) {
            let empty = match self.indices.import_watch.get_mut(k) {
                Some(v) => {
                    v.retain(|m| *m != module);
                    v.is_empty()
                }
                None => false,
            };
            if empty {
                self.indices.import_watch.remove(k);
            }
        }
        for k in new.iter().filter(|k| !old.contains(k)) {
            let v = self.indices.import_watch.get_or_default(k.clone());
            if !v.contains(&module) {
                v.push(module);
            }
        }
    }

    /// Withdraws everything one owner contributed
    pub(crate) fn retract_owner(&mut self, owner: Owner, unit: UnitId, w: &mut CommitWork) {
        if let Some(oe) = self.dependencies.owners.remove(&owner) {
            if let Some(edges) = oe.resolved {
                let mut seen: HashSet<(Target, EdgeKind)> = HashSet::default();
                for e in &edges {
                    if seen.insert((e.to.clone(), e.edge_kind)) {
                        self.remove_reverse(&e.to, owner, e.edge_kind);
                    }
                }
            }
        }
        if let Some(fp) = self.dependencies.footprints.remove(&owner) {
            self.unregister_probes(owner, &fp.edges.probes);
            self.unregister_probes(owner, &fp.index.probes);
            self.unregister_probes(owner, &fp.analysis.probes);

            self.unregister_missing(owner, &fp.edges.missing);
            self.unregister_missing(owner, &fp.index.missing);

            self.swap_contributions(unit, &fp.method_contributions, &[], &mut w.touched);
            if fp.auto_import {
                self.adjust_auto_import(owner_module(owner), false);
            }
        }
        if let Owner::Item(k) = owner {
            w.item_delta.removed_nodes.push(k);
            w.cycle_recheck.remove(&k);
        }
    }

    pub(crate) fn recompute_diagnostics(&mut self, m: ModuleId) {
        let Some(e) = self.get_entry(m).cloned() else {
            self.diagnostics.remove(&m);
            return;
        };
        let mut out: Vec<GraphDiagnostic> = Vec::new();
        let owners =
            std::iter::once(Owner::Module(m)).chain(e.identities.owned_keys().map(Owner::Item));
        for o in owners {
            if let Some(fp) = self.dependencies.footprints.get(&o) {
                for k in fp.edges.diags.iter().chain(fp.index.diags.iter()) {
                    out.push(GraphDiagnostic {
                        module: m,
                        kind: k.clone(),
                    });
                }
            }
        }
        if out.is_empty() {
            self.diagnostics.remove(&m);
        } else {
            self.diagnostics.insert(m, out);
        }
    }

    /// Cheap internal consistency checks (debug builds).
    #[cfg(debug_assertions)]
    pub fn check_invariants(&self) {
        let mut counted: std::collections::BTreeMap<ModuleId, u32> = Default::default();
        for (o, f) in self.dependencies.footprints.iter() {
            if f.auto_import {
                *counted.entry(owner_module(*o)).or_default() += 1;
            }
        }
        let stored: std::collections::BTreeMap<ModuleId, u32> = self
            .indices
            .auto_import
            .iter()
            .map(|(m, n)| (*m, *n))
            .collect();
        assert_eq!(counted, stored, "auto_import index out of sync");
        for (owner, oe) in self.dependencies.owners.iter() {
            for e in oe.resolved.iter().flatten() {
                let ok =
                    self.dependencies.reverse.get(&e.to).is_some_and(|v| {
                        v.iter().any(|r| r.owner == *owner && r.kind == e.edge_kind)
                    });
                assert!(ok, "edge {owner:?} -> {:?} has no reverse entry", e.to);
            }
        }
        for (to, rs) in self.dependencies.reverse.iter() {
            for r in rs {
                let ok = self
                    .dependencies
                    .owners
                    .get(&r.owner)
                    .and_then(|o| o.resolved.as_ref())
                    .is_some_and(|v| v.iter().any(|e| e.to == *to && e.edge_kind == r.kind));
                assert!(ok, "reverse[{to:?}] lists {:?} without an edge", r.owner);
            }
        }
        for (p, os) in self.dependencies.probes.iter() {
            for o in os {
                let ok = self.dependencies.footprints.get(o).is_some_and(|f| {
                    f.edges.probes.contains(p)
                        || f.index.probes.contains(p)
                        || f.analysis.probes.contains(p)
                });
                assert!(ok, "probe {p:?} registered for {o:?} without a footprint");
            }
        }
        for (o, f) in self.dependencies.footprints.iter() {
            for p in f
                .edges
                .probes
                .iter()
                .chain(&f.index.probes)
                .chain(&f.analysis.probes)
            {
                let ok = self
                    .dependencies
                    .probes
                    .get(p)
                    .is_some_and(|v| v.contains(o));
                assert!(ok, "footprint of {o:?} has unregistered probe {p:?}");
            }
            let m = match o {
                Owner::Module(m) => *m,
                Owner::Item(k) | Owner::Instance { item: k, .. } => k.module,
            };
            assert!(
                self.get_entry(m).is_some(),
                "footprint for removed module {m}"
            );
        }
        for m in self.modules.iter().flatten() {
            for k in m.identities.owned_keys() {
                assert!(
                    self.item_sccs.get_component_id(k).is_some(),
                    "item {k:?} has no SCC"
                );
            }
        }
        for c in self.item_sccs.get_components() {
            for k in &c.members {
                assert!(
                    self.get_entry(k.module).is_some(),
                    "SCC member {k:?} belongs to a removed module"
                );
            }
        }
    }
}

fn owner_module(o: Owner) -> ModuleId {
    match o {
        Owner::Item(k) | Owner::Instance { item: k, .. } => k.module,
        Owner::Module(m) => m,
    }
}

impl<'a, 'bump> DepGraphCompilation<'a, 'bump> {
    pub(crate) fn adjust_auto_import(&mut self, m: ModuleId, on: bool) {
        if on {
            *self.indices.auto_import.get_or_default(m) += 1;
            return;
        }
        let empty = match self.indices.auto_import.get_mut(&m) {
            Some(n) => {
                *n = n.saturating_sub(1);
                *n == 0
            }
            None => false,
        };
        if empty {
            self.indices.auto_import.remove(&m);
        }
    }
}
