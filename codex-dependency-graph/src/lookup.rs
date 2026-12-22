use ir::{
    hir::StrId,
    ir_hasher::{HashMap, HashSet},
};

use crate::nodes::{
    DepGraphCompilation, ItemKey, ItemRole, MethodIndex, ModuleEntry, ModuleId, ModuleSymbols,
    ProbeKey, RefTarget, ScanItemKey, SymbolKind, SymbolName, TypeIdentity, UnitId,
};
use crate::{incremental::MAX_REEXPORT_DEPTH, nodes::ContributedMethodInfo};

pub(crate) const ALL_KINDS: [SymbolKind; 6] = [
    SymbolKind::Module,
    SymbolKind::Static,
    SymbolKind::Const,
    SymbolKind::Type,
    SymbolKind::Interface,
    SymbolKind::Function,
];

pub(crate) enum Lookup {
    Hits(Vec<ItemKey>),
    AmbiguousOwner,
}

/// Collects every shared-state read made while resolving one owner.
#[derive(Default)]
pub(crate) struct Recorder {
    probes: Vec<ProbeKey>,
}

impl Recorder {
    pub(crate) fn symbol(&mut self, module: ModuleId, sym: SymbolName) {
        self.probes.push(ProbeKey::Symbol { module, sym });
    }

    pub(crate) fn known(&mut self, sym: SymbolName) {
        self.probes.push(ProbeKey::Known(sym));
    }

    pub(crate) fn package(&mut self, unit: UnitId, path: &[StrId]) {
        self.probes.push(ProbeKey::Package {
            unit,
            path: path.to_vec(),
        });
    }

    pub(crate) fn method(
        &mut self,
        unit: UnitId,
        owner: TypeIdentity,
        name: StrId,
        interface: bool,
    ) {
        self.probes.push(ProbeKey::Method {
            unit,
            owner,
            name,
            interface,
        });
    }

    pub(crate) fn reexport(&mut self, module: ModuleId, name: StrId) {
        self.probes.push(ProbeKey::Reexport { module, name });
    }

    pub(crate) fn module_package(&mut self, module: ModuleId) {
        self.probes.push(ProbeKey::ModulePackage(module));
    }

    pub(crate) fn finish(mut self) -> Vec<ProbeKey> {
        let mut seen: HashSet<ProbeKey> = HashSet::default();
        self.probes.retain(|p| seen.insert(p.clone()));
        self.probes
    }
}

fn is_symbol_ref(sym: SymbolName, key: &ItemKey) -> bool {
    !(sym.kind == SymbolKind::Function && key.role == ItemRole::FuncBody)
}

pub(crate) fn pick_symbol(symbols: &ModuleSymbols, sym: SymbolName) -> Vec<ItemKey> {
    symbols
        .items
        .get(&sym)
        .map(|keys| {
            keys.iter()
                .copied()
                .filter(|k| is_symbol_ref(sym, k))
                .collect()
        })
        .unwrap_or_default()
}

fn search_modules(
    inner: &DepGraphCompilation<'_, '_>,
    modules: &[ModuleId],
    sym: SymbolName,
    rec: &mut Recorder,
) -> Vec<ItemKey> {
    let mut found: Vec<ItemKey> = Vec::new();
    for &m in modules {
        rec.symbol(m, sym);
        let before = found.len();
        if let Some(Some(module)) = inner.modules.get(m.0 as usize) {
            for key in pick_symbol(&module.resolved.symbols, sym) {
                if !found.contains(&key) {
                    found.push(key);
                }
            }
        }
        if found.len() == before {
            follow_reexports(inner, m, sym, rec, &mut found, 0);
        }
    }
    found
}

fn follow_reexports(
    inner: &DepGraphCompilation<'_, '_>,
    facade: ModuleId,
    sym: SymbolName,
    rec: &mut Recorder,
    found: &mut Vec<ItemKey>,
    depth: usize,
) {
    if depth >= MAX_REEXPORT_DEPTH {
        return;
    }
    rec.reexport(facade, sym.name);
    let Some(Some(f)) = inner.modules.get(facade.0 as usize) else {
        return;
    };
    let Some(targets) = f.resolved.reexports.get(&sym.name) else {
        return;
    };
    for &t in targets {
        if t == facade {
            continue;
        }
        rec.symbol(t, sym);
        let mut hit = false;
        if let Some(Some(m)) = inner.modules.get(t.0 as usize) {
            for key in pick_symbol(&m.resolved.symbols, sym) {
                hit = true;
                if !found.contains(&key) {
                    found.push(key);
                }
            }
        }
        if !hit {
            follow_reexports(inner, t, sym, rec, found, depth + 1);
        }
    }
}

fn visible_imports(entry: &ModuleEntry<'_, '_>, from: Option<ScanItemKey>) -> Vec<ModuleId> {
    let mut all = entry.resolved.imports.clone();
    if let Some(from) = from {
        for body in entry.resolved.scopes.chain_iter(from) {
            for &m in entry
                .resolved
                .local_imports
                .get(&body)
                .into_iter()
                .flatten()
            {
                if !all.contains(&m) {
                    all.push(m);
                }
            }
        }
    }
    all
}

fn search_known(
    inner: &DepGraphCompilation<'_, '_>,
    symbol_name: SymbolName,
    rec: &mut Recorder,
) -> Vec<ItemKey> {
    if !matches!(symbol_name.kind, SymbolKind::Type | SymbolKind::Interface) {
        return Vec::new();
    }

    // Which modules define a known `symbol_name` is shared state.
    rec.known(symbol_name);
    let mut found: Vec<ItemKey> = Vec::new();
    for module in inner.modules.iter().flatten() {
        for &key in module
            .resolved
            .symbols
            .known
            .get(&symbol_name)
            .into_iter()
            .flatten()
        {
            if !found.contains(&key) {
                found.push(key);
            }
        }
    }

    found
}

fn lookup_symbol(
    inner: &DepGraphCompilation<'_, '_>,
    entry: &ModuleEntry<'_, '_>,
    from: Option<ScanItemKey>,
    sym: SymbolName,
    rec: &mut Recorder,
) -> Vec<ItemKey> {
    if let Some(from) = from {
        for body in entry.resolved.scopes.chain_iter(from) {
            if body.role == ItemRole::Module {
                rec.symbol(entry.id, sym);
            }
            let local: Vec<ItemKey> = entry
                .resolved
                .scopes
                .lookup(body, sym)
                .iter()
                .copied()
                .filter(|k| is_symbol_ref(sym, k))
                .collect();
            if !local.is_empty() {
                return local;
            }
            if let Some(mods) = entry.resolved.local_imports.get(&body) {
                let found = search_modules(inner, mods, sym, rec);
                if !found.is_empty() {
                    return found;
                }
            }
        }
    }

    rec.symbol(entry.id, sym);
    let local = pick_symbol(&entry.resolved.symbols, sym);
    if !local.is_empty() {
        return local;
    }

    let imported = search_modules(inner, &entry.resolved.imports, sym, rec);
    if !imported.is_empty() {
        return imported;
    }

    let siblings = package_siblings(inner, entry, rec);
    let found = search_modules(inner, &siblings, sym, rec);
    if !found.is_empty() {
        return found;
    }

    let auto = auto_import_modules(inner, rec, None);
    let found = search_modules(inner, &auto, sym, rec);
    if !found.is_empty() {
        return found;
    }

    search_known(inner, sym, rec)
}

fn package_siblings(
    inner: &DepGraphCompilation<'_, '_>,
    entry: &ModuleEntry<'_, '_>,
    rec: &mut Recorder,
) -> Vec<ModuleId> {
    let Some(pkg) = entry.decl.package_facts.as_ref() else {
        return Vec::new();
    };
    let path = pkg.path.path.to_vec();
    rec.package(entry.unit, &path);
    inner
        .indices
        .units
        .packages
        .get(&entry.unit)
        .and_then(|index| index.get(&path))
        .map(|mods| mods.iter().copied().filter(|m| *m != entry.id).collect())
        .unwrap_or_default()
}

fn lookup_nested_path(
    inner: &DepGraphCompilation<'_, '_>,
    entry: &ModuleEntry<'_, '_>,
    from: Option<ScanItemKey>,
    segments: &[StrId],
    rec: &mut Recorder,
) -> Vec<ItemKey> {
    let Some((&first, rest)) = segments.split_first() else {
        return Vec::new();
    };

    if rest.is_empty() {
        return Vec::new();
    }
    let mut mods = lookup_symbol(
        inner,
        entry,
        from,
        SymbolName {
            name: first,
            kind: SymbolKind::Module,
        },
        rec,
    );
    let only_modules = [SymbolKind::Module];
    for (i, &seg) in rest.iter().enumerate() {
        let kinds: &[SymbolKind] = if i + 1 == rest.len() {
            &ALL_KINDS
        } else {
            &only_modules
        };
        let mut next: Vec<ItemKey> = Vec::new();
        for m in &mods {
            let Some(e) = inner.get_entry(m.module) else {
                continue;
            };
            for &kind in kinds {
                let sym = SymbolName { name: seg, kind };
                rec.symbol(m.module, sym);
                for k in e
                    .resolved
                    .symbols
                    .nested
                    .get(&(*m, sym))
                    .into_iter()
                    .flatten()
                {
                    if is_symbol_ref(sym, k) && !next.contains(k) {
                        next.push(*k);
                    }
                }
            }
        }
        mods = next;
    }
    mods
}

fn import_aliases(
    entry: &ModuleEntry<'_, '_>,
    from: Option<ScanItemKey>,
    first: StrId,
) -> Vec<Vec<StrId>> {
    let in_scope = |scope: Option<ScanItemKey>| match scope {
        None => true,
        Some(s) => from.is_some_and(|f| entry.resolved.scopes.chain_iter(f).any(|b| b == s)),
    };
    let mut out: Vec<Vec<StrId>> = Vec::new();
    for imp in &entry.decl.imports {
        if !in_scope(imp.scope) {
            continue;
        }
        let path: &[StrId] = imp.path.path;

        let without_member = path.split_last().map_or(&[][..], |(_, p)| p);
        for cand in [path, without_member] {
            let name = imp.alias.or_else(|| cand.last().copied());
            if name == Some(first) && !cand.is_empty() && !out.iter().any(|o| o == cand) {
                out.push(cand.to_vec());
            }
        }
    }
    out
}

fn auto_import_modules(
    inner: &DepGraphCompilation<'_, '_>,
    rec: &mut Recorder,
    only_alias: Option<StrId>,
) -> Vec<ModuleId> {
    let mut mods: Vec<ModuleId> = Vec::new();
    for path in inner.get_auto_import_packages() {
        if let Some(alias) = only_alias {
            if path.last() != Some(&alias) {
                continue;
            }
        }
        for (unit, index) in inner.indices.units.packages.iter() {
            rec.package(*unit, &path);
            for &m in index.get(&path).into_iter().flatten() {
                if !mods.contains(&m) {
                    mods.push(m);
                }
            }
        }
    }
    mods
}

fn lookup_path(
    inner: &DepGraphCompilation<'_, '_>,
    entry: &ModuleEntry<'_, '_>,
    from: Option<ScanItemKey>,
    segments: &[StrId],
    rec: &mut Recorder,
) -> Vec<ItemKey> {
    let direct = lookup_path_direct(inner, entry, from, segments, rec);
    if !direct.is_empty() || segments.len() < 2 {
        return direct;
    }

    for module in import_aliases(entry, from, segments[0]) {
        let mut expanded = module;
        expanded.extend_from_slice(&segments[1..]);
        let hits = lookup_path_direct(inner, entry, from, &expanded, rec);
        if !hits.is_empty() {
            return hits;
        }
    }
    if let [alias, name] = *segments {
        let mods = auto_import_modules(inner, rec, Some(alias));
        let mut found: Vec<ItemKey> = Vec::new();
        for kind in ALL_KINDS {
            for k in search_modules(inner, &mods, SymbolName { name, kind }, rec) {
                if !found.contains(&k) {
                    found.push(k);
                }
            }
        }
        return found;
    }
    Vec::new()
}

fn lookup_path_direct(
    inner: &DepGraphCompilation<'_, '_>,
    entry: &ModuleEntry<'_, '_>,
    from: Option<ScanItemKey>,
    segments: &[StrId],
    rec: &mut Recorder,
) -> Vec<ItemKey> {
    let nested = lookup_nested_path(inner, entry, from, segments, rec);
    if !nested.is_empty() {
        return nested;
    }

    let Some((&name, package)) = segments.split_last() else {
        return Vec::new();
    };

    let mut spaces: Vec<(UnitId, Vec<StrId>, bool)> = vec![(entry.unit, package.to_vec(), false)];
    if let Some((&first, rest)) = package.split_first() {
        for d in inner.dep_units(entry.unit) {
            if d != entry.unit
                && inner
                    .units
                    .iter()
                    .any(|u| u.id == d && u.decl.name == first)
            {
                let implicit = matches!(
                    inner.dep_scope(entry.unit, d),
                    Some(crate::nodes::DepScope::Implicit)
                );
                spaces.push((d, rest.to_vec(), implicit));
            }
        }
    }

    for d in inner.dep_units(entry.unit) {
        if d != entry.unit && !spaces.iter().any(|(u, p, _)| *u == d && p == package) {
            let implicit = matches!(
                inner.dep_scope(entry.unit, d),
                Some(crate::nodes::DepScope::Implicit)
            );
            spaces.push((d, package.to_vec(), implicit));
        }
    }

    let visible = visible_imports(entry, from);
    let mut found: Vec<ItemKey> = Vec::new();
    for (unit, pkg, implicit) in &spaces {
        rec.package(*unit, pkg);

        let Some(candidates) = inner
            .indices
            .units
            .packages
            .get(unit)
            .and_then(|index| index.get(pkg))
        else {
            continue;
        };

        let same_package = *unit == entry.unit
            && entry
                .decl
                .package_facts
                .as_ref()
                .is_some_and(|p| p.path.path == pkg.as_slice());

        for &m in candidates {
            if !same_package && !*implicit && m != entry.id && !visible.contains(&m) {
                continue;
            }
            let Some(Some(module)) = inner.modules.get(m.0 as usize) else {
                continue;
            };
            for kind in ALL_KINDS {
                let sym = SymbolName { name, kind };
                rec.symbol(m, sym);
                let before = found.len();
                for key in pick_symbol(&module.resolved.symbols, sym) {
                    if !found.contains(&key) {
                        found.push(key);
                    }
                }
                if found.len() == before {
                    follow_reexports(inner, m, sym, rec, &mut found, 0);
                }
            }
        }
    }
    found
}

pub(crate) fn lookup_target(
    inner: &DepGraphCompilation<'_, '_>,
    entry: &ModuleEntry<'_, '_>,
    from: Option<ScanItemKey>,
    what: &RefTarget,
    rec: &mut Recorder,
) -> Lookup {
    Lookup::Hits(match what {
        RefTarget::Name { name, kind } => lookup_symbol(
            inner,
            entry,
            from,
            SymbolName {
                name: *name,
                kind: *kind,
            },
            rec,
        ),
        RefTarget::ValueName(name) => {
            let mut all = Vec::new();
            for kind in [
                SymbolKind::Const,
                SymbolKind::Static,
                SymbolKind::Function,
                SymbolKind::Type,
            ] {
                all.extend(lookup_symbol(
                    inner,
                    entry,
                    from,
                    SymbolName { name: *name, kind },
                    rec,
                ));
            }
            all
        }
        RefTarget::Path(segments) => {
            let hits = lookup_path(inner, entry, from, segments, rec);
            if !hits.is_empty() {
                hits
            } else {
                match lookup_dotted_fallback(inner, entry, from, segments, rec) {
                    Lookup::Hits(h) => h,
                    Lookup::AmbiguousOwner => return Lookup::AmbiguousOwner,
                }
            }
        }
        RefTarget::Method { owner, name } => lookup_method(inner, entry.unit, *owner, *name, rec),
        RefTarget::TypeMethod { owner, name } => {
            let types: Vec<ItemKey> = match owner.as_slice() {
                [only] => lookup_symbol(
                    inner,
                    entry,
                    from,
                    SymbolName {
                        name: *only,
                        kind: SymbolKind::Type,
                    },
                    rec,
                ),
                path => lookup_path(inner, entry, from, path, rec),
            }
            .into_iter()
            .filter(|k| k.role == ItemRole::Type)
            .collect();

            match types.as_slice() {
                [] => Vec::new(),
                [ty] => lookup_method(inner, entry.unit, TypeIdentity(*ty), *name, rec),
                _ => return Lookup::AmbiguousOwner,
            }
        }
    })
}

fn lookup_dotted_fallback(
    inner: &DepGraphCompilation<'_, '_>,
    entry: &ModuleEntry<'_, '_>,
    from: Option<ScanItemKey>,
    segments: &[StrId],
    rec: &mut Recorder,
) -> Lookup {
    let Some((&name, owner)) = segments.split_last() else {
        return Lookup::Hits(Vec::new());
    };
    if owner.is_empty() {
        return Lookup::Hits(Vec::new());
    }

    let types: Vec<ItemKey> = match owner {
        [only] => lookup_symbol(
            inner,
            entry,
            from,
            SymbolName {
                name: *only,
                kind: SymbolKind::Type,
            },
            rec,
        ),
        path => lookup_path(inner, entry, from, path, rec),
    }
    .into_iter()
    .filter(|k| k.role == ItemRole::Type)
    .collect();
    match types.as_slice() {
        [] => {}
        [ty] => {
            let methods = lookup_method(inner, entry.unit, TypeIdentity(*ty), name, rec);
            if !methods.is_empty() {
                return Lookup::Hits(methods);
            }
        }
        _ => return Lookup::AmbiguousOwner,
    }

    let mut values = Vec::new();
    for kind in [SymbolKind::Const, SymbolKind::Static, SymbolKind::Function] {
        values.extend(lookup_symbol(
            inner,
            entry,
            from,
            SymbolName {
                name: segments[0],
                kind,
            },
            rec,
        ));
    }
    Lookup::Hits(values)
}

fn lookup_method(
    inner: &DepGraphCompilation<'_, '_>,
    unit: UnitId,
    owner: TypeIdentity,
    name: StrId,
    rec: &mut Recorder,
) -> Vec<ItemKey> {
    let mut units = vec![unit];
    if let Some(e) = inner.get_entry(owner.0.module) {
        if !units.contains(&e.unit) {
            units.push(e.unit);
        }
    }
    for d in inner.dep_units(unit) {
        if !units.contains(&d) {
            units.push(d);
        }
    }

    let find = |index: &HashMap<UnitId, MethodIndex>, u: UnitId| -> Vec<ItemKey> {
        index
            .get(&u)
            .and_then(|m| {
                m.get(&ContributedMethodInfo {
                    owner_type: owner,
                    method_name: name,
                })
            })
            .cloned()
            .unwrap_or_default()
    };

    let mut inherent: Vec<ItemKey> = Vec::new();
    for &u in &units {
        rec.method(u, owner, name, false);
        for k in find(&inner.indices.units.methods, u) {
            if !inherent.contains(&k) {
                inherent.push(k);
            }
        }
    }
    if !inherent.is_empty() {
        return inherent;
    }

    let mut interface: Vec<ItemKey> = Vec::new();
    for &u in &units {
        rec.method(u, owner, name, true);
        for k in find(&inner.indices.units.interface_methods, u) {
            if !interface.contains(&k) {
                interface.push(k);
            }
        }
    }
    interface
}

pub(crate) fn resolve_in_module(
    inner: &DepGraphCompilation<'_, '_>,
    module: ModuleId,
    sym: SymbolName,
) -> Vec<ItemKey> {
    let mut found: Vec<ItemKey> = Vec::new();
    if let Some(Some(m)) = inner.modules.get(module.0 as usize) {
        found = pick_symbol(&m.resolved.symbols, sym);
    }
    if found.is_empty() {
        let mut rec = Recorder::default();
        follow_reexports(inner, module, sym, &mut rec, &mut found, 0);
    }
    found
}
