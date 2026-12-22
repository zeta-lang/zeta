use std::collections::BTreeSet;

use crate::nodes::*;

struct Namer<'g, 'a, 'b> {
    g: &'g DepGraphCompilation<'a, 'b>,
}

impl Namer<'_, '_, '_> {
    fn module(&self, m: ModuleId) -> String {
        match self.g.get_entry(m) {
            Some(e) => e.decl.path.display().to_string(),
            // A tombstoned id must never appear in a live edge
            None => format!("<dead module {}>", m.0),
        }
    }

    fn item(&self, k: ItemKey) -> String {
        let desc = self
            .g
            .get_entry(k.module)
            .and_then(|e| e.identities.describe(k))
            .map(|(name, ord, role)| format!("{}#{ord}:{role:?}", name.as_str()))
            .unwrap_or_else(|| format!("<dead item {:?}>", k.role));
        format!("{}::{desc}", self.module(k.module))
    }

    fn owner(&self, o: Owner) -> String {
        match o {
            Owner::Module(m) => format!("mod {}", self.module(m)),
            Owner::Item(k) => self.item(k),
            Owner::Instance { item, .. } => format!("inst {}", self.item(item)),
        }
    }

    fn target(&self, t: &Target) -> String {
        match t {
            Target::Item(k) => self.item(*k),
            Target::Missing { scope, what } => {
                format!("missing[{}] {what:?}", self.module(*scope))
            }
            other => format!("{other:?}"),
        }
    }

    fn probe(&self, p: &ProbeKey) -> String {
        match p {
            ProbeKey::Symbol { module, sym } => format!("sym {} {sym:?}", self.module(*module)),
            ProbeKey::Package { unit, path } => format!("pkg {unit:?} {path:?}"),
            ProbeKey::ModulePackage(m) => format!("modpkg {}", self.module(*m)),
            ProbeKey::Reexport { module, name } => {
                format!("reexport {} {name:?}", self.module(*module))
            }
            ProbeKey::Method {
                unit,
                owner,
                name,
                interface,
            } => format!(
                "method {unit:?} {} {name:?} iface={interface}",
                self.item(owner.0)
            ),
            ProbeKey::Impls(_impl_slot) => todo!(),
            ProbeKey::BlanketImpls => todo!(),
            ProbeKey::Known(_symbol_name) => todo!(),
        }
    }
}

pub fn canonical_view(g: &DepGraphCompilation<'_, '_>) -> Vec<String> {
    let n = Namer { g };
    let mut out: Vec<String> = Vec::new();

    for (owner, oe) in g.dependencies.owners.iter() {
        for e in oe.resolved.iter().flatten() {
            out.push(format!(
                "edge {} -> {} {:?}",
                n.owner(*owner),
                n.target(&e.to),
                e.edge_kind
            ));
        }
    }
    for (to, rs) in g.dependencies.reverse.iter() {
        for r in rs {
            out.push(format!(
                "reverse {} <- {} {:?}",
                n.target(to),
                n.owner(r.owner),
                r.kind
            ));
        }
    }
    for (p, os) in g.dependencies.probes.iter() {
        for o in os {
            out.push(format!("probe {} @ {}", n.probe(p), n.owner(*o)));
        }
    }
    for (k, os) in g.dependencies.missing.iter() {
        for o in os {
            out.push(format!(
                "missing [{}] {:?} @ {}",
                n.module(k.scope),
                k.target,
                n.owner(*o)
            ));
        }
    }
    for (m, ds) in g.dependencies.module_reverse.iter() {
        let m = *m;
        for d in ds.iter() {
            out.push(format!(
                "module_reverse {} <- {} {:?}",
                n.module(m),
                n.module(d.dependent),
                d.kind
            ));
        }
    }
    for (unit, idx) in &g.indices.units.packages {
        for (path, mods) in idx.iter() {
            for m in mods {
                out.push(format!("package {unit:?} {path:?} {}", n.module(*m)));
            }
        }
    }
    for (label, all) in [
        ("method", &g.indices.units.methods),
        ("imethod", &g.indices.units.interface_methods),
    ] {
        for (unit, idx) in all {
            for (
                ContributedMethodInfo {
                    owner_type: ty,
                    method_name: name,
                },
                items,
            ) in idx.iter()
            {
                for it in items {
                    out.push(format!(
                        "{label} {unit:?} {} {name:?} -> {}",
                        n.item(ty.0),
                        n.item(*it)
                    ));
                }
            }
        }
    }
    for (p, m) in g.indices.paths.iter() {
        out.push(format!("path {} {}", p.as_path().display(), n.module(*m)));
    }
    for (m, n_impls) in g.indices.auto_import.iter() {
        out.push(format!("auto_import {} x{n_impls}", n.module(*m)));
    }
    for (w, ms) in g.indices.import_watch.iter() {
        for m in ms.iter() {
            out.push(format!("watch {} {}", w.as_path().display(), n.module(*m)));
        }
    }

    let module_comps: BTreeSet<Vec<String>> = g
        .module_sccs
        .get_components()
        .map(|c| {
            let mut v: Vec<String> = c.members.iter().map(|m| n.module(*m)).collect();
            v.sort();
            v
        })
        .collect();

    for c in module_comps {
        out.push(format!("module_scc {c:?}"));
    }
    let item_comps: BTreeSet<Vec<String>> = g
        .item_sccs
        .get_components()
        .map(|c| {
            let mut v: Vec<String> = c.members.iter().map(|k| n.item(*k)).collect();
            v.sort();
            v
        })
        .collect();
    for c in item_comps {
        out.push(format!("item_scc {c:?}"));
    }

    for chain in g.find_illegal_cycles() {
        let links: Vec<String> = chain
            .links
            .iter()
            .map(|l| format!("{} -{:?}-> {}", n.item(l.from), l.edge_kind, n.item(l.to)))
            .collect();
        out.push(format!("cycle {:?} {links:?}", chain.kind));
    }

    for (m, ds) in g.diagnostics.iter() {
        for d in ds {
            out.push(format!("diag {} {:?}", n.module(*m), d.kind));
        }
    }

    out.sort();
    out
}

pub fn assert_same_graph(
    incremental: &DepGraphCompilation<'_, '_>,
    fresh: &DepGraphCompilation<'_, '_>,
) {
    let a = canonical_view(incremental);
    let b = canonical_view(fresh);
    if a == b {
        return;
    }
    let sa: BTreeSet<_> = a.iter().collect();
    let sb: BTreeSet<_> = b.iter().collect();
    let only_inc: Vec<_> = sa.difference(&sb).take(10).collect();
    let only_fresh: Vec<_> = sb.difference(&sa).take(10).collect();
    panic!("incremental != fresh\nonly incremental: {only_inc:#?}\nonly fresh: {only_fresh:#?}");
}
