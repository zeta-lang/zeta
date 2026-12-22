use std::sync::Arc;

use ir::{
    hir::{StrId, Visibility},
    ir_hasher::HashSet,
    span::SourceSpan,
};

use crate::{
    incremental::{ItemAdj, MAX_REEXPORT_DEPTH, ModuleAdj, import_targets},
    nodes::*,
    sccs::tarjan,
};

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct AmbiguousReexport {
    pub facade: ModuleId,
    pub name: StrId,
    pub candidates: Vec<ModuleId>,
}

/// A mistake in how the units themselves are declared (not in any source file).
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum UnitProblem {
    /// Two units share a name; dependencies on it are ambiguous.
    DuplicateName { name: StrId, units: Vec<UnitId> },
    /// `unit` depends on a unit that is not in the graph.
    UnknownDependency { unit: UnitId, dep: StrId },
    /// Units that depend on each other (or one that depends on itself).
    Cycle { units: Vec<UnitId> },
}

/// One call of a function, with where it happens.
#[derive(Clone, Debug)]
pub struct CallSite<'a> {
    pub caller: ItemKey,
    pub callee: ItemKey,
    pub kind: EdgeKind,
    pub span: SourceSpan<'a>,
}

/// One group of mutually dependent function bodies, in build order.
#[derive(Clone, Debug)]
pub struct BodyGroup {
    pub scc: SccId,
    pub bodies: Vec<ItemKey>,
    /// More than one body, or a body that calls itself.
    pub recursive: bool,
}

/// One group of modules that must be built together (an import cycle) or alone.
#[derive(Clone, Debug)]
pub struct ModuleGroup {
    pub scc: SccId,
    pub modules: Vec<ModuleId>,
    pub cyclic: bool,
}

impl<'a, 'bump> DepGraphCompilation<'a, 'bump> {
    pub fn get_module(&self, m: ModuleId) -> Option<&ModuleEntry<'a, 'bump>> {
        self.get_entry(m).map(|e| e.as_ref())
    }

    pub fn get_module_by_path(&self, path: &CanonicalPath) -> Option<ModuleId> {
        self.indices.paths.get(path).copied()
    }

    /// Modules `m` imports (including imports reached through facades).
    pub fn find_module_imports(&self, m: ModuleId) -> Vec<ModuleId> {
        self.get_entry(m)
            .map(|e| import_targets(&e.resolved))
            .unwrap_or_default()
    }

    /// Modules that import `m` directly.
    pub fn find_module_importers(&self, m: ModuleId) -> Vec<ModuleId> {
        let mut v: Vec<ModuleId> = self
            .dependencies
            .module_reverse
            .get(&m)
            .map(|ds| ds.iter().map(|d| d.dependent).collect())
            .unwrap_or_default();
        v.sort();
        v.dedup();
        v
    }

    /// Everything that depends on `m`, directly or not, plus `m` itself.
    pub fn find_deps_transitive_modules_in_reverse(&self, m: ModuleId) -> Vec<ModuleId> {
        let mut seen: HashSet<ModuleId> = HashSet::default();
        let mut work = vec![m];
        seen.insert(m);
        while let Some(cur) = work.pop() {
            for i in self.find_module_importers(cur) {
                if seen.insert(i) {
                    work.push(i);
                }
            }
        }
        let mut v: Vec<ModuleId> = seen.into_iter().collect();
        v.sort();
        v
    }

    pub fn can_access(&self, from: ModuleId, target: ModuleId) -> bool {
        if from == target {
            return true;
        }
        let (Some(f), Some(t)) = (self.get_entry(from), self.get_entry(target)) else {
            return false;
        };
        if f.resolved.imports.contains(&target)
            || f.resolved
                .local_imports
                .values()
                .any(|v| v.contains(&target))
        {
            return true;
        }
        self.is_same_package(f, t)
    }

    fn is_same_package(&self, a: &ModuleEntry<'a, 'bump>, b: &ModuleEntry<'a, 'bump>) -> bool {
        a.unit == b.unit
            && match (&a.decl.package_facts, &b.decl.package_facts) {
                (Some(x), Some(y)) => x.path.path == y.path.path,
                _ => false,
            }
    }

    pub fn get_item_visibility(&self, item: ItemKey) -> Option<Visibility> {
        let e = self.get_entry(item.module)?;
        let (name, ordinal, role) = e.identities.describe(item)?;
        e.decl
            .items
            .iter()
            .find(|i| i.key.name == name && i.key.ordinal == ordinal && i.key.item_key.role == role)
            .map(|i| i.visibility)
    }

    pub fn can_access_item(&self, from: ModuleId, item: ItemKey) -> bool {
        if from == item.module {
            return true;
        }
        if !self.can_access(from, item.module) {
            return false;
        }
        let (Some(f), Some(t)) = (self.get_entry(from), self.get_entry(item.module)) else {
            return false;
        };
        match self.get_item_visibility(item) {
            Some(Visibility::Public) => true,
            Some(Visibility::Internal) => f.unit == t.unit,
            Some(Visibility::Module) => self.is_same_package(f, t),
            Some(Visibility::Private) | None => false,
        }
    }

    pub fn get_unit_of(&self, m: ModuleId) -> Option<UnitId> {
        self.get_entry(m).map(|e| e.unit)
    }

    pub fn find_unit_decl(&self, u: UnitId) -> Option<&UnitDecl> {
        self.units.iter().find(|e| e.id == u).map(|e| &e.decl)
    }

    pub fn get_mangle_prefix_of(&self, m: ModuleId) -> Option<StrId> {
        self.find_unit_decl(self.get_unit_of(m)?)?.mangle_prefix
    }

    pub fn get_unit_problems(&self) -> Vec<UnitProblem> {
        let mut out = Vec::new();

        let mut by_name: Vec<(StrId, Vec<UnitId>)> = Vec::new();
        for u in &self.units {
            match by_name.iter_mut().find(|(n, _)| *n == u.decl.name) {
                Some((_, v)) => v.push(u.id),
                None => by_name.push((u.decl.name, vec![u.id])),
            }
        }
        for (name, units) in by_name {
            if units.len() > 1 {
                out.push(UnitProblem::DuplicateName { name, units });
            }
        }

        for u in &self.units {
            for d in &u.decl.deps {
                if self.unit_by_name(d.unit).is_none() {
                    out.push(UnitProblem::UnknownDependency {
                        unit: u.id,
                        dep: d.unit,
                    });
                }
            }
        }

        let ids: Vec<UnitId> = self.units.iter().map(|u| u.id).collect();
        let mut cycles: Vec<Vec<UnitId>> = tarjan(&ids, &|v, o| o.extend(self.dep_units(v)))
            .into_iter()
            .filter(|c| c.len() > 1 || self.dep_units(c[0]).contains(&c[0]))
            .collect();
        cycles.sort();
        out.extend(cycles.into_iter().map(|units| UnitProblem::Cycle { units }));
        out
    }

    pub fn find_unit_in_build_order(&self) -> Vec<UnitId> {
        let ids: Vec<UnitId> = self.units.iter().map(|u| u.id).collect();
        tarjan(&ids, &|v, o| o.extend(self.dep_units(v)))
            .into_iter()
            .flatten()
            .collect()
    }

    pub fn get_modules_in_same_scc(&self, m: ModuleId) -> &[ModuleId] {
        self.module_sccs.get_members_of(m)
    }

    pub fn get_circular_imports(&self) -> Vec<&[ModuleId]> {
        let mut v: Vec<&[ModuleId]> = self
            .module_sccs
            .find_cyclic_components()
            .map(|c| c.members.as_slice())
            .collect();
        v.sort_by_key(|m| m[0]);
        v
    }

    pub fn get_function_body(&self, f: ItemKey) -> Option<ItemKey> {
        match f.role {
            ItemRole::FuncBody => Some(f),
            ItemRole::FuncSig => self
                .get_entry(f.module)?
                .resolved
                .sig_to_body
                .get(&f)
                .copied(),
            _ => None,
        }
    }

    pub fn get_function_sig(&self, f: ItemKey) -> Option<ItemKey> {
        match f.role {
            ItemRole::FuncSig => Some(f),
            ItemRole::FuncBody => self
                .get_entry(f.module)?
                .resolved
                .sig_to_body
                .iter()
                .find_map(|(s, b)| (*b == f).then_some(*s)),
            _ => None,
        }
    }

    fn get_span_of(&self, from: Owner, to: ItemKey, kind: EdgeKind) -> Option<SourceSpan<'a>> {
        self.dependencies
            .owners
            .get(&from)?
            .resolved
            .as_ref()?
            .iter()
            .find(|e| e.to == Target::Item(to) && e.edge_kind == kind)
            .map(|e| e.span)
    }

    pub fn find_function_callers(&self, f: ItemKey) -> Vec<CallSite<'a>> {
        let Some(body) = self.get_function_body(f) else {
            return Vec::new();
        };
        let mut out = Vec::new();
        if let Some(rs) = self.dependencies.reverse.get(&Target::Item(body)) {
            for r in rs.iter().filter(|r| r.kind.is_call()) {
                let Owner::Item(caller) = r.owner else {
                    continue;
                };
                if let Some(span) = self.get_span_of(r.owner, body, r.kind) {
                    out.push(CallSite {
                        caller,
                        callee: body,
                        kind: r.kind,
                        span,
                    });
                }
            }
        }

        if let Some(callers) = self.dependencies.call_reverse.get(&body) {
            for &caller in callers.iter() {
                let Some(calls) = self.dependencies.call_layer.get(&caller) else {
                    continue;
                };
                for c in calls.iter().filter(|c| c.target == body) {
                    if !out.iter().any(|o| o.caller == caller && o.span == c.span) {
                        out.push(CallSite {
                            caller,
                            callee: body,
                            kind: c.kind,
                            span: c.span,
                        });
                    }
                }
            }
        }
        out.sort_by_key(|c| c.caller);
        out
    }

    pub fn find_function_callees(&self, f: ItemKey) -> Vec<CallSite<'a>> {
        let Some(body) = self.get_function_body(f) else {
            return Vec::new();
        };
        let mut out = Vec::new();
        if let Some(edges) = self
            .dependencies
            .owners
            .get(&Owner::Item(body))
            .and_then(|o| o.resolved.as_ref())
        {
            for e in edges.iter().filter(|e| e.edge_kind.is_call()) {
                if let Target::Item(callee) = e.to {
                    if callee.role == ItemRole::FuncBody {
                        out.push(CallSite {
                            caller: body,
                            callee,
                            kind: e.edge_kind,
                            span: e.span,
                        });
                    }
                }
            }
        }
        if let Some(calls) = self.dependencies.call_layer.get(&body) {
            for c in calls.iter() {
                if !out.iter().any(|o| o.callee == c.target && o.span == c.span) {
                    out.push(CallSite {
                        caller: body,
                        callee: c.target,
                        kind: c.kind,
                        span: c.span,
                    });
                }
            }
        }
        out.sort_by_key(|c| c.callee);
        out
    }

    pub fn function_bodies_in(&self, m: ModuleId) -> Vec<(StrId, u64, ItemKey)> {
        let Some(e) = self.get_entry(m) else {
            return Vec::new();
        };
        let mut v: Vec<(StrId, u64, ItemKey)> = e
            .identities
            .owned_keys()
            .filter(|k| k.role == ItemRole::FuncBody)
            .filter_map(|k| e.identities.describe(k).map(|(n, o, _)| (n, o, k)))
            .collect();
        v.sort_by_key(|(_, _, k)| *k);
        v
    }

    pub fn resolve_reexport(
        &self,
        module: ModuleId,
        name: StrId,
    ) -> Result<Option<ModuleId>, AmbiguousReexport> {
        let mut current = module;
        for _ in 0..MAX_REEXPORT_DEPTH {
            let Some(e) = self.get_entry(current) else {
                break;
            };
            if e.resolved.symbols.items.keys().any(|s| s.name == name) {
                break;
            }
            let Some(targets) = e.resolved.reexports.get(&name) else {
                break;
            };
            match targets.as_slice() {
                [next] if *next != current => current = *next,
                [] | [_] => break,
                _ => {
                    return Err(AmbiguousReexport {
                        facade: current,
                        name,
                        candidates: targets.clone(),
                    });
                }
            }
        }
        Ok((current != module).then_some(current))
    }

    pub fn canonical_member_module(
        &self,
        module: ModuleId,
        name: StrId,
    ) -> Result<ModuleId, AmbiguousReexport> {
        Ok(self.resolve_reexport(module, name)?.unwrap_or(module))
    }

    pub fn find_function_type_deps(&self, f: ItemKey) -> Vec<(ItemKey, SourceSpan<'a>)> {
        let Some(sig) = self.get_function_sig(f) else {
            return Vec::new();
        };
        let Some(edges) = self
            .dependencies
            .owners
            .get(&Owner::Item(sig))
            .and_then(|o| o.resolved.as_ref())
        else {
            return Vec::new();
        };
        let mut out: Vec<(ItemKey, SourceSpan<'a>)> = edges
            .iter()
            .filter(|e| {
                matches!(
                    e.edge_kind,
                    EdgeKind::Signature | EdgeKind::TypeByValue | EdgeKind::TypeIndirect
                )
            })
            .filter_map(|e| match e.to {
                Target::Item(t) if t.role == ItemRole::Type => Some((t, e.span)),
                _ => None,
            })
            .collect();
        out.sort_by_key(|(t, _)| *t);
        out.dedup_by_key(|(t, _)| *t);
        out
    }

    /// Does this function (transitively) call itself?
    pub fn is_recursive(&self, f: ItemKey) -> bool {
        self.get_function_body(f)
            .is_some_and(|b| self.item_sccs.is_cyclic(b))
    }

    /// Every body in the same recursion group as `f`, including `f`.
    pub fn recursion_group(&self, f: ItemKey) -> Vec<ItemKey> {
        let Some(b) = self.get_function_body(f) else {
            return Vec::new();
        };
        self.item_sccs
            .get_members_of(b)
            .iter()
            .copied()
            .filter(|k| k.role == ItemRole::FuncBody)
            .collect()
    }

    /// Modules grouped for building with dependencies being first.
    pub fn find_module_build_groups(&self) -> Vec<ModuleGroup> {
        let order = self.module_sccs.topo_order(&ModuleAdj(self));
        order
            .iter()
            .filter_map(|id| self.module_sccs.get_component(*id))
            .map(|c| ModuleGroup {
                scc: c.id,
                modules: c.members.clone(),
                cyclic: c.cyclic,
            })
            .collect()
    }

    /// Flat module order, dependencies first.
    pub fn find_module_compilation_order(&self) -> Vec<ModuleId> {
        self.find_module_build_groups()
            .into_iter()
            .flat_map(|g| g.modules)
            .collect()
    }

    /// Function bodies grouped for building with callees before callers, mutually recursive bodies together.
    pub fn find_body_build_groups(&self) -> Vec<BodyGroup> {
        let order = self.item_sccs.topo_order(&ItemAdj(self));
        order
            .iter()
            .filter_map(|id| self.item_sccs.get_component(*id))
            .filter_map(|c| {
                let bodies: Vec<ItemKey> = c
                    .members
                    .iter()
                    .copied()
                    .filter(|k| k.role == ItemRole::FuncBody)
                    .collect();
                (!bodies.is_empty()).then(|| BodyGroup {
                    scc: c.id,
                    recursive: c.cyclic,
                    bodies,
                })
            })
            .collect()
    }

    /// Groups of bodies that call each other (or themselves), including direct or self-recursion (`fn f() { f(); }`).
    pub fn find_recursive_groups(&self) -> Vec<Vec<ItemKey>> {
        let mut v: Vec<Vec<ItemKey>> = self
            .item_sccs
            .find_cyclic_components()
            .filter_map(|c| {
                let bodies: Vec<ItemKey> = c
                    .members
                    .iter()
                    .copied()
                    .filter(|k| k.role == ItemRole::FuncBody)
                    .collect();
                (!bodies.is_empty()).then_some(bodies)
            })
            .collect();
        v.sort_by_key(|b| b[0]);
        v
    }

    pub fn find_illegal_cycles(&self) -> Vec<Arc<CycleChain<'a>>> {
        let mut v: Vec<Arc<CycleChain<'a>>> = self
            .cycles
            .values()
            .flat_map(|chains| chains.iter().cloned().map(Arc::new))
            .collect();
        v.sort_by_key(|c| c.links.first().map(|l| l.from));
        v
    }

    /// Illegal cycles that pass through `m`'s items.
    pub fn find_illegal_cycles_in_module(&self, m: ModuleId) -> Vec<Arc<CycleChain<'a>>> {
        self.find_illegal_cycles()
            .into_iter()
            .filter(|c| c.links.iter().any(|l| l.from.module == m))
            .collect()
    }
}
