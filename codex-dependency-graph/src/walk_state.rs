use std::collections::{BTreeMap, BTreeSet};
use std::fmt::Write as _;
use std::hash::{Hash, Hasher};
use std::{collections::hash_map::DefaultHasher, fs, io, path::Path};

use ir::ir_hasher::HashMap;
use rayon::prelude::*;

use crate::{
    checks::{Adjustment, GenericArg, Instance, result::Callee},
    graph_env::Session,
    graph_type::{GraphTypeInterner, StableIds},
    incremental::ItemAdj,
    nodes::{DepGraphCompilation, ItemKey, ItemRole},
    program::ProgramAccess,
    sccs::Adjacency,
};

const FILE_NAME: &str = ".zeta-walk";
const HEADER: &str = "zeta-walk 1";

#[derive(Debug, PartialEq, Eq, Clone, Copy)]
pub struct FunctionHash {
    pub calls_hash: u64,
    pub source_hash: u64,
}

#[derive(Debug, PartialEq, Eq)]
pub struct WalkState {
    shape: u64,
    functions: BTreeMap<String, FunctionHash>,
}

fn hash_of(value: impl Hash) -> u64 {
    let mut h = DefaultHasher::new();
    value.hash(&mut h);
    h.finish()
}

impl WalkState {
    pub fn load(dir: &Path, tool: u64) -> Option<Self> {
        let text = fs::read_to_string(dir.join(FILE_NAME)).ok()?;
        let mut lines = text.lines();
        if lines.next()? != HEADER || lines.next()?.strip_prefix("tool ")?.parse() != Ok(tool) {
            return None;
        }
        let shape = lines.next()?.strip_prefix("shape ")?.parse().ok()?;
        let mut functions = BTreeMap::new();
        for line in lines {
            if line == "end" {
                return Some(Self { shape, functions });
            }
            let mut f = line.splitn(3, ' ');
            let source = f.next()?.parse().ok()?;
            let calls = f.next()?.parse().ok()?;
            functions.insert(
                f.next()?.to_owned(),
                FunctionHash {
                    source_hash: source,
                    calls_hash: calls,
                },
            );
        }
        None
    }

    /// Only save the state of a run whose analysis found nothing.
    pub fn save(&self, dir: &Path, tool: u64) -> io::Result<()> {
        fs::create_dir_all(dir)?;
        let mut out = format!("{HEADER}\ntool {tool}\nshape {}\n", self.shape);
        for (
            name,
            FunctionHash {
                source_hash: source,
                calls_hash: calls,
            },
        ) in &self.functions
        {
            let _ = writeln!(out, "{source} {calls} {name}");
        }
        out.push_str("end\n");
        let tmp = dir.join(format!("{FILE_NAME}.tmp{}", std::process::id()));
        fs::write(&tmp, out)?;
        fs::rename(tmp, dir.join(FILE_NAME))
    }

    /// Whether a walk would reach the same instances as for `this`.
    pub fn is_same_walk(&self, previous: &Self) -> bool {
        self.shape == previous.shape
            && self.functions.len() == previous.functions.len()
            && self.functions.iter().all(|(name, this)| {
                previous
                    .functions
                    .get(name)
                    .is_some_and(|then| then.calls_hash == this.calls_hash)
            })
    }

    pub fn of<'c, 'a, 'ty, 'bump, G>(
        graph: &DepGraphCompilation<'a, 'bump>,
        sess: &Session<'c, 'a, 'ty, G>,
        it: &GraphTypeInterner<'ty>,
        previous: Option<&Self>,
        needed: &(dyn Fn(&ItemKey) -> bool + Sync),
    ) -> Self
    where
        G: ProgramAccess<'a> + Sync,
    {
        let adj = ItemAdj(graph);
        let mut names: HashMap<ItemKey, String> = HashMap::default();
        for entry in graph.modules.iter().flatten() {
            for item in &entry.decl.items {
                if let Ok(key) = entry.identities.declaration_key(item.key) {
                    let name = format!(
                        "{} {} {} {}",
                        entry.decl.path.display(),
                        item.key.item_key.role as u8,
                        item.key.name.as_str(),
                        item.key.ordinal
                    );
                    names.insert(key, name);
                }
            }
        }

        let resolved = |key: ItemKey| {
            let mut deps = Vec::new();
            adj.deps(key, &mut deps);
            let mut deps: Vec<&str> = deps
                .iter()
                .filter_map(|d| names.get(d).map(String::as_str))
                .collect();
            deps.sort_unstable();
            deps.dedup();
            hash_of(deps)
        };
        let is_function = |k: ItemKey| matches!(k.role, ItemRole::FuncSig | ItemRole::FuncBody);

        let mut shape = BTreeSet::new();

        #[derive(Default)]
        struct FunctionHashInfo {
            keys: Vec<ItemKey>,
            hashes: Vec<u64>,
        }
        let mut functions: BTreeMap<String, FunctionHashInfo> = BTreeMap::new();

        let mut pending = Vec::new();
        for entry in graph.modules.iter().flatten() {
            for item in &entry.decl.items {
                let Ok(key) = entry.identities.declaration_key(item.key) else {
                    continue;
                };
                let lang = item.lang.is_some();
                if is_function(key) {
                    let name = format!(
                        "{} {} {}",
                        entry.decl.path.display(),
                        item.key.name.as_str(),
                        item.key.ordinal
                    );
                    if key.role == ItemRole::FuncSig {
                        shape.insert((name.clone(), hash_of((item.iface_fp.0, lang))));
                    }
                    let parts = functions.entry(name).or_default();
                    parts.keys.push(key);
                    parts.hashes.push(hash_of((
                        key.role as u8,
                        item.iface_fp.0,
                        item.body_fp.0,
                        resolved(key),
                    )));
                } else {
                    let fps = (item.iface_fp.0, item.body_fp.0, lang, resolved(key));
                    shape.insert((names[&key].clone(), hash_of(fps)));
                    adj.deps(key, &mut pending);
                }
            }
        }
        let mut seen = BTreeSet::new();
        let mut used = BTreeSet::new();
        while let Some(key) = pending.pop() {
            if is_function(key) && seen.insert(key) {
                used.extend(names.get(&key).map(|n| (n.as_str(), resolved(key))));
                adj.deps(key, &mut pending);
            }
        }
        let used_bodies: Vec<u64> = graph
            .modules
            .iter()
            .flatten()
            .flat_map(|e| e.decl.items.iter().map(move |i| (e, i)))
            .filter(|(e, i)| {
                e.identities
                    .declaration_key(i.key)
                    .is_ok_and(|k| seen.contains(&k))
            })
            .map(|(_, i)| hash_of(i.body_fp.0))
            .collect();
        let shape = hash_of((shape, used, used_bodies));

        let functions: Vec<_> = functions.into_iter().collect();
        let inferred = std::sync::atomic::AtomicUsize::new(0);
        let functions = functions
            .into_par_iter()
            .map(|(name, FunctionHashInfo { keys, mut hashes })| {
                hashes.sort_unstable();
                let source = hash_of(hashes);
                let kept = previous
                    .filter(|p| p.shape == shape)
                    .and_then(|p| p.functions.get(&name))
                    .filter(|then| then.source_hash == source);
                let calls = match kept {
                    Some(this) => this.calls_hash,
                    None if !keys.iter().any(|k| needed(k)) => source,
                    None => {
                        inferred.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                        calls_of(sess, it, &keys)
                    }
                };
                let function_hash = FunctionHash {
                    source_hash: source,
                    calls_hash: calls,
                };
                (name, function_hash)
            })
            .collect::<Vec<_>>()
            .into_iter()
            .collect();
        Self { shape, functions }
    }
}

fn calls_of<'c, 'a, 'ty, G: ProgramAccess<'a>>(
    sess: &Session<'c, 'a, 'ty, G>,
    it: &GraphTypeInterner<'ty>,
    keys: &[ItemKey],
) -> u64 {
    let Some(body) = keys.iter().find_map(|&k| sess.infer_body(k)) else {
        return 0;
    };
    let fp =
        |item: ItemKey, args: Vec<GenericArg<'ty>>| Instance::new(item, args).key(it, sess).args;

    let mut calls: BTreeSet<(
        u128,
        u128,
        Option<(u128, u128, crate::checks::ContainerKind, u128)>,
    )> = BTreeSet::new();
    for callee in body.types.callees.values() {
        let Callee::Func {
            func,
            generic_args,
            container,
        } = callee
        else {
            continue;
        };
        let container = container.as_ref().map(|c| {
            (
                sess.stable_id(c.owner),
                fp(c.owner, c.owner_args.iter().copied().collect()),
                c.container_kind,
                fp(c.owner, vec![GenericArg::Type(c.receiver_ty)]),
            )
        });
        calls.insert((
            sess.stable_id(*func),
            fp(*func, generic_args.iter().copied().collect()),
            container,
        ));
    }
    let mut coercions = BTreeSet::new();
    for (&expr, list) in body.types.adjustments.iter() {
        for adjustment in list.iter() {
            if let Adjustment::UnsizeDyn(interface) = *adjustment {
                let found = fp(interface, vec![GenericArg::Type(body.types.get_ty(expr))]);
                coercions.insert((sess.stable_id(interface), found));
            }
        }
    }
    hash_of((calls, coercions))
}
