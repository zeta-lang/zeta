use std::collections::BTreeMap;
use std::collections::hash_map::DefaultHasher;
use std::hash::{Hash, Hasher};

use ir::ir_hasher::{HashMap, HashSet};
use ir::span::SourceSpan;

use crate::nodes::{DepGraphCompilation, ItemKey, ItemRole, ModuleId};

use crate::nodes::{Owner, Target};
use crate::sccs::tarjan;

/// Resolved scanner edges between items but unlike `ItemAdj` it ignores the call layer.
struct ScannerAdj<'g, 'a, 'bump>(&'g DepGraphCompilation<'a, 'bump>);

impl ScannerAdj<'_, '_, '_> {
    fn deps(&self, n: ItemKey, out: &mut Vec<ItemKey>) {
        let Some(edges) = self
            .0
            .dependencies
            .owners
            .get(&Owner::Item(n))
            .and_then(|o| o.resolved.as_ref())
        else {
            return;
        };

        out.reserve(edges.len());
        for e in edges {
            if let Target::Item(t) = e.to
                && !out.contains(&t)
            {
                out.push(t);
            }
        }
    }
}

fn component_hashes(
    own: &HashMap<ItemKey, u64>,
    adj: &ScannerAdj<'_, '_, '_>,
) -> HashMap<ItemKey, u64> {
    let mut nodes: Vec<ItemKey> = own.keys().copied().collect();
    nodes.sort();

    let comps = tarjan(&nodes, &|v, out| {
        adj.deps(v, out);
        out.retain(|d| own.contains_key(d));
    });

    let mut comp_of: HashMap<ItemKey, usize> = HashMap::default();

    for (id, members) in comps.iter().enumerate() {
        for &member in members {
            comp_of.insert(member, id);
        }
    }

    let mut hashes = Vec::with_capacity(comps.len());

    for (id, members) in comps.iter().enumerate() {
        let mut own_hashes: Vec<u64> = members.iter().filter_map(|k| own.get(k).copied()).collect();

        own_hashes.sort_unstable();

        let mut below = Vec::new();

        for &member in members {
            let mut deps = Vec::new();
            adj.deps(member, &mut deps);

            for dep in deps {
                if let Some(&component) = comp_of.get(&dep) {
                    if component != id {
                        below.push(hashes[component]);
                    }
                }
            }
        }

        below.sort_unstable();
        below.dedup();

        hashes.push(hash_of((own_hashes, below)));
    }

    comp_of
        .into_iter()
        .map(|(key, component)| (key, hashes[component]))
        .collect()
}

pub struct FunctionStamp<'a> {
    pub module: ModuleId,
    /// The signature first, then the body if there is one.
    pub keys: Vec<ItemKey>,
    /// Names the function across runs, which `ItemKey` does not.
    pub id: String,
    pub hash: u64,
    pub span: SourceSpan<'a>,
    /// A method on something that is not a declared type. The checker may not
    /// find a key for it, so it has to be treated as changed.
    pub always: bool,
}

fn hash_of(value: impl Hash) -> u64 {
    let mut h = DefaultHasher::new();
    value.hash(&mut h);
    h.finish()
}

impl<'a, 'bump> DepGraphCompilation<'a, 'bump> {
    /// Stamps every function of `modules`. The hashes cover the calls reported
    /// so far, so what is stamped before lowering differs from after it.
    pub fn function_stamps(&self, modules: &HashSet<ModuleId>) -> Vec<FunctionStamp<'a>> {
        // Per item, plus what reaches code with no edge to it: impl headers,
        // method signatures, lang items, and the methods of interface impls
        // (`Drop` and friends run without being named).
        let mut own: HashMap<ItemKey, u64> = HashMap::default();
        let mut global: Vec<u64> = Vec::new();
        let mut always: HashSet<ItemKey> = HashSet::default();
        let adj = ScannerAdj(self);

        for entry in self.modules.iter().flatten() {
            let mut fps = HashMap::default();
            for item in &entry.decl.items {
                let Ok(key) = entry.identities.declaration_key(item.key) else {
                    continue;
                };
                let fp = (item.iface_fp.0, item.body_fp.0);
                let name = (
                    &entry.decl.path,
                    item.key.name.as_str(),
                    item.key.item_key.role as u8,
                    item.key.ordinal,
                );
                own.insert(key, hash_of((name, fp)));
                fps.insert(key, hash_of((name, fp)));
                if item.lang.is_some() || item.key.item_key.role == ItemRole::Impl {
                    global.push(hash_of((name, item.iface_fp.0)));
                }
            }
            for imp in &entry.decl.impls {
                let Ok(owner) = entry.identities.item_key(imp.item) else {
                    continue;
                };
                let mut deps = Vec::new();
                adj.deps(owner, &mut deps);
                let nominal = deps.iter().any(|d| d.role == ItemRole::Type);
                for &method in &imp.methods {
                    let Ok(sig) = entry.identities.item_key(method) else {
                        continue;
                    };
                    let body = entry.resolved.sig_to_body.get(&sig).copied();
                    global.extend(fps.get(&sig));
                    if imp.interface_type.is_some() {
                        global.extend(body.and_then(|b| fps.get(&b)));
                    }
                    if !nominal {
                        always.insert(sig);
                        always.extend(body);
                    }
                }
            }
        }
        global.sort_unstable();
        let global = hash_of(global);

        // Components come dependencies first, so one pass covers every chain.
        let by_item = component_hashes(&own, &adj);
        let reach = |key: ItemKey| {
            by_item
                .get(&key)
                .copied()
                .or_else(|| own.get(&key).copied())
        };

        let mut out = Vec::new();
        for entry in self.modules.iter().flatten() {
            if !modules.contains(&entry.id) {
                continue;
            }
            // A signature and its body share a name and ordinal.
            let mut functions: BTreeMap<(&str, u64), Vec<(ItemRole, ItemKey, SourceSpan<'a>)>> =
                BTreeMap::new();
            for item in &entry.decl.items {
                let role = item.key.item_key.role;
                if !matches!(role, ItemRole::FuncSig | ItemRole::FuncBody) {
                    continue;
                }
                let Ok(key) = entry.identities.declaration_key(item.key) else {
                    continue;
                };
                functions
                    .entry((item.key.name.as_str(), item.key.ordinal))
                    .or_default()
                    .push((role, key, item.span));
            }
            for ((name, ordinal), mut parts) in functions {
                parts.sort_by_key(|p| p.0 != ItemRole::FuncSig);
                let keys: Vec<ItemKey> = parts.iter().map(|p| p.1).collect();
                let hashes: Vec<Option<u64>> = keys.iter().map(|&k| reach(k)).collect();
                out.push(FunctionStamp {
                    module: entry.id,
                    id: format!("{} {name} {ordinal}", entry.decl.path.display()),
                    hash: hash_of((global, hashes)),
                    span: parts[0].2,
                    always: keys.iter().any(|k| always.contains(k)),
                    keys,
                });
            }
        }
        out
    }
}
