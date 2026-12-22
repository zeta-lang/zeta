use std::{collections::VecDeque, sync::Arc};

use ir::ir_hasher::{HashMap, HashSet};

use crate::{
    nodes::*,
    sccs::{Repair, tarjan},
};

/// Cap on the number of start nodes tried per strict component when looking for the globally shortest cycle.
const MAX_STARTS: usize = 32;

impl<'a, 'bump> DepGraphCompilation<'a, 'bump> {
    pub(crate) fn recompute_cycles(&mut self, rep: &Repair, recheck: &HashSet<ItemKey>) {
        for id in &rep.removed {
            self.cycles.remove(id);
        }
        let mut todo: HashSet<SccId> = rep.changed.iter().copied().collect();
        for k in recheck {
            if let Some(c) = self.item_sccs.get_component_id(*k) {
                todo.insert(c);
            }
        }
        let mut todo: Vec<SccId> = todo.into_iter().collect();
        todo.sort();

        for c in todo {
            let members = match self.item_sccs.get_component(c) {
                Some(comp) if comp.cyclic => comp.members.clone(),
                _ => {
                    self.cycles.remove(&c);
                    continue;
                }
            };
            let chains = self.find_strict_cycles(&members);
            if chains.is_empty() {
                self.cycles.remove(&c);
            } else {
                self.cycles.insert(c, Arc::new(chains));
            }
        }
    }

    /// Returns the strict outgoing edges of the provided key that stay inside `within` in a stable order
    fn strict_edges(&self, key: ItemKey, within: &HashSet<ItemKey>) -> Vec<&Edge<'a>> {
        let Some(edges) = self
            .dependencies
            .owners
            .get(&Owner::Item(key))
            .and_then(|o| o.resolved.as_ref())
        else {
            return Vec::new();
        };
        let mut out: Vec<&Edge<'a>> = edges
            .iter()
            .filter(|e| e.edge_kind.is_strict())
            .filter(|e| matches!(e.to, Target::Item(t) if within.contains(&t)))
            .collect();
        out.sort_by_key(|e| match e.to {
            Target::Item(t) => t,
            _ => key,
        });
        out
    }

    fn find_strict_cycles(&self, members: &[ItemKey]) -> Vec<CycleChain<'a>> {
        let all: HashSet<ItemKey> = members.iter().copied().collect();
        let strict_deps = |k: ItemKey, out: &mut Vec<ItemKey>| {
            for e in self.strict_edges(k, &all) {
                if let Target::Item(t) = e.to {
                    out.push(t);
                }
            }
        };

        let mut chains = Vec::new();
        for piece in tarjan(members, &strict_deps) {
            let self_loop = piece.len() == 1 && {
                let mut d = Vec::new();
                strict_deps(piece[0], &mut d);
                d.contains(&piece[0])
            };
            if piece.len() < 2 && !self_loop {
                continue;
            }
            if let Some(chain) = self.shortest_cycle(&piece) {
                chains.push(chain);
            }
        }
        chains.sort_by_key(|c| c.links.first().map(|l| l.from));
        chains
    }

    /// The shortest strict cycle inside one strict component.
    fn shortest_cycle(&self, piece: &[ItemKey]) -> Option<CycleChain<'a>> {
        let within: HashSet<ItemKey> = piece.iter().copied().collect();
        let mut starts = piece.to_vec();
        starts.sort();
        starts.truncate(MAX_STARTS);

        let mut best: Option<Vec<CycleLink<'a>>> = None;
        for start in starts {
            if let Some(links) = self.cycle_through(start, &within)
                && best.as_ref().is_none_or(|b| links.len() < b.len())
            {
                best = Some(links);
            }
        }
        best.map(|links| CycleChain {
            kind: classify(&links),
            links,
        })
    }

    /// BFS from `start` over strict edges until an edge returns to `start`.
    fn cycle_through(
        &self,
        start: ItemKey,
        within: &HashSet<ItemKey>,
    ) -> Option<Vec<CycleLink<'a>>> {
        let mut pred: HashMap<ItemKey, CycleLink<'a>> = HashMap::default();
        let mut queue: VecDeque<ItemKey> = VecDeque::new();
        queue.push_back(start);

        while let Some(u) = queue.pop_front() {
            for e in self.strict_edges(u, within) {
                let Target::Item(t) = e.to else { continue };
                let link = CycleLink {
                    from: u,
                    to: t,
                    edge_kind: e.edge_kind,
                    span: e.span,
                };
                if t == start {
                    let mut links = vec![link];
                    let mut cur = u;
                    while cur != start {
                        let p = pred.get(&cur)?.clone();
                        cur = p.from;
                        links.push(p);
                    }
                    links.reverse();
                    return Some(links);
                }
                if let std::collections::hash_map::Entry::Vacant(e) = pred.entry(t) {
                    e.insert(link);
                    queue.push_back(t);
                }
            }
        }
        None
    }
}

fn classify(links: &[CycleLink<'_>]) -> CycleKind {
    let mut kind: Option<CycleKind> = None;
    for l in links {
        let k = match l.edge_kind {
            EdgeKind::TypeByValue => CycleKind::TypeLayout,
            EdgeKind::ConstEval => CycleKind::ConstEval,
            EdgeKind::StaticInit => CycleKind::StaticInit,
            EdgeKind::Alias => CycleKind::Alias,
            _ => CycleKind::Mixed,
        };
        match kind {
            None => kind = Some(k),
            Some(prev) if prev == k => {}
            Some(_) => return CycleKind::Mixed,
        }
    }
    kind.unwrap_or(CycleKind::Mixed)
}
