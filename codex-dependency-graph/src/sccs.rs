use std::{
    hash::Hash,
    sync::{Arc, OnceLock},
};

use ir::ir_hasher::{HashMap, HashSet};

use crate::cow_map::CowMap;

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub struct SccId(pub u32);

/// Node adjacency of the underlying graph, in its current (post-commit) state.
pub trait Adjacency<N> {
    /// Nodes `n` depends on.
    fn deps(&self, n: N, out: &mut Vec<N>);
    /// Nodes that depend on `n`.
    fn rdeps(&self, n: N, out: &mut Vec<N>);
}

#[derive(Clone, Debug)]
pub struct Component<N> {
    pub id: SccId,
    /// A sorted vector of members with `members[0]` being the component's stable representative.
    pub members: Vec<N>,
    /// More than one member, or a member that depends on itself.
    pub cyclic: bool,
}

#[derive(Debug)]
pub struct Delta<N> {
    pub added_nodes: Vec<N>,
    pub removed_nodes: Vec<N>,
    pub added_edges: Vec<(N, N)>,
    pub removed_edges: Vec<(N, N)>,
}

impl<N> Default for Delta<N> {
    fn default() -> Self {
        Self {
            added_nodes: Vec::new(),
            removed_nodes: Vec::new(),
            added_edges: Vec::new(),
            removed_edges: Vec::new(),
        }
    }
}

impl<N> Delta<N> {
    pub fn is_empty(&self) -> bool {
        self.added_nodes.is_empty()
            && self.removed_nodes.is_empty()
            && self.added_edges.is_empty()
            && self.removed_edges.is_empty()
    }
}

/// Which components a repair created, changed or deleted.
#[derive(Debug, Default)]
pub struct Repair {
    pub changed: Vec<SccId>,
    pub removed: Vec<SccId>,
}

pub struct DynScc<N> {
    comp_of: CowMap<N, SccId>,
    comps: CowMap<SccId, Arc<Component<N>>>,
    next: u32,
    order: Arc<OnceLock<Arc<Vec<SccId>>>>,
}

impl<N> Clone for DynScc<N> {
    fn clone(&self) -> Self {
        Self {
            comp_of: self.comp_of.clone(),
            comps: self.comps.clone(),
            next: self.next,
            order: self.order.clone(),
        }
    }
}

impl<N> Default for DynScc<N> {
    fn default() -> Self {
        Self {
            comp_of: CowMap::default(),
            comps: CowMap::default(),
            next: 0,
            order: Arc::new(OnceLock::new()),
        }
    }
}

impl<N: Copy + Eq + Hash + Ord> DynScc<N> {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn get_component_id(&self, n: N) -> Option<SccId> {
        self.comp_of.get(&n).copied()
    }

    pub fn get_component(&self, id: SccId) -> Option<&Component<N>> {
        self.comps.get(&id).map(|c| c.as_ref())
    }

    /// Every node in the same component as `n`, including `n`.
    pub fn get_members_of(&self, n: N) -> &[N] {
        self.get_component_id(n)
            .and_then(|c| self.get_component(c))
            .map(|c| c.members.as_slice())
            .unwrap_or(&[])
    }

    pub fn is_cyclic(&self, n: N) -> bool {
        self.get_component_id(n)
            .and_then(|c| self.get_component(c))
            .is_some_and(|c| c.cyclic)
    }

    pub fn get_components(&self) -> impl Iterator<Item = &Component<N>> {
        self.comps.values().map(|c| c.as_ref())
    }

    pub fn get_component_count(&self) -> usize {
        self.comps.len()
    }

    pub fn find_cyclic_components(&self) -> impl Iterator<Item = &Component<N>> {
        self.get_components().filter(|c| c.cyclic)
    }

    pub fn find_deps_of_component<A: Adjacency<N>>(&self, adj: &A, id: SccId) -> Vec<SccId> {
        self.neighbours(adj, id, true)
    }

    pub fn find_rdeps_of_component<A: Adjacency<N>>(&self, adj: &A, id: SccId) -> Vec<SccId> {
        self.neighbours(adj, id, false)
    }

    pub fn topo_order<A: Adjacency<N>>(&self, adj: &A) -> Arc<Vec<SccId>> {
        self.order
            .get_or_init(|| Arc::new(self.compute_order(adj)))
            .clone()
    }

    pub fn repair<A: Adjacency<N>>(&mut self, adj: &A, d: &Delta<N>) -> Repair {
        if d.is_empty() {
            return Repair::default();
        }
        self.order = Arc::new(OnceLock::new());

        let mut changed: HashSet<SccId> = HashSet::default();
        let mut removed: HashSet<SccId> = HashSet::default();
        let mut resplit: HashSet<SccId> = HashSet::default();

        for &n in &d.removed_nodes {
            let Some(c) = self.comp_of.remove(&n) else {
                continue;
            };
            let empty = {
                let Some(arc) = self.comps.get_mut(&c) else {
                    continue;
                };
                let comp = Arc::make_mut(arc);
                comp.members.retain(|m| *m != n);
                comp.members.is_empty()
            };
            if empty {
                self.comps.remove(&c);
                removed.insert(c);
                resplit.remove(&c);
            } else {
                resplit.insert(c);
            }
        }

        for &(a, b) in &d.removed_edges {
            if let (Some(ca), Some(cb)) = (self.get_component_id(a), self.get_component_id(b)) {
                if ca == cb {
                    resplit.insert(ca);
                }
            }
        }

        let mut order: Vec<SccId> = resplit.into_iter().collect();
        order.sort();
        for c in order {
            self.resplit(adj, c, &mut changed);
        }

        for &n in &d.added_nodes {
            if self.comp_of.contains_key(&n) {
                continue;
            }
            let id = self.alloc();
            let cyclic = self_edge(adj, n);
            self.comp_of.insert(n, id);
            self.comps.insert(
                id,
                Arc::new(Component {
                    id,
                    members: vec![n],
                    cyclic,
                }),
            );
            changed.insert(id);
        }

        for &(a, b) in &d.added_edges {
            let (Some(ca), Some(cb)) = (self.get_component_id(a), self.get_component_id(b)) else {
                continue;
            };
            let mut buf = Vec::new();
            adj.deps(a, &mut buf);
            if !buf.contains(&b) {
                continue;
            }
            if ca == cb {
                if a == b {
                    self.set_cyclic(ca, true);
                    changed.insert(ca);
                }
                continue;
            }
            if self.reaches(adj, cb, ca) {
                let merged = self.merge(adj, cb, ca, &mut removed);
                changed.insert(merged);
            }
        }

        let mut changed: Vec<SccId> = changed
            .into_iter()
            .filter(|c| !removed.contains(c))
            .collect();
        changed.sort();
        let mut removed: Vec<SccId> = removed.into_iter().collect();
        removed.sort();
        Repair { changed, removed }
    }

    fn alloc(&mut self) -> SccId {
        let id = SccId(self.next);
        self.next += 1;
        id
    }

    fn set_cyclic(&mut self, c: SccId, v: bool) {
        if let Some(arc) = self.comps.get_mut(&c) {
            if arc.cyclic != v {
                Arc::make_mut(arc).cyclic = v;
            }
        }
    }

    fn resplit<A: Adjacency<N>>(&mut self, adj: &A, c: SccId, changed: &mut HashSet<SccId>) {
        let Some(comp) = self.comps.get(&c) else {
            return;
        };
        let members = comp.members.clone();
        let was_cyclic = comp.cyclic;

        if members.len() == 1 {
            let cyclic = self_edge(adj, members[0]);
            if cyclic != was_cyclic {
                self.set_cyclic(c, cyclic);
                changed.insert(c);
            }
            return;
        }

        let mut pieces = tarjan(&members, &|v, out| adj.deps(v, out));
        if pieces.len() == 1 {
            return;
        }

        let keep = (0..pieces.len())
            .max_by_key(|&i| (pieces[i].len(), std::cmp::Reverse(pieces[i][0])))
            .unwrap_or(0);
        for (i, piece) in pieces.drain(..).enumerate() {
            let id = if i == keep { c } else { self.alloc() };
            let cyclic = piece.len() > 1 || self_edge(adj, piece[0]);
            for &m in &piece {
                self.comp_of.insert(m, id);
            }
            self.comps.insert(
                id,
                Arc::new(Component {
                    id,
                    members: piece,
                    cyclic,
                }),
            );
            changed.insert(id);
        }
    }

    fn neighbours<A: Adjacency<N>>(&self, adj: &A, id: SccId, forward: bool) -> Vec<SccId> {
        let Some(comp) = self.get_component(id) else {
            return Vec::new();
        };
        let mut out: Vec<SccId> = Vec::new();
        let mut buf: Vec<N> = Vec::new();
        for &m in &comp.members {
            buf.clear();
            if forward {
                adj.deps(m, &mut buf);
            } else {
                adj.rdeps(m, &mut buf);
            }
            for n in &buf {
                if let Some(c) = self.get_component_id(*n) {
                    if c != id {
                        out.push(c);
                    }
                }
            }
        }
        out.sort_by_key(|c| self.rep(*c));
        out.dedup();
        out
    }

    fn rep(&self, c: SccId) -> Option<N> {
        self.get_component(c).map(|c| c.members[0])
    }

    fn reaches<A: Adjacency<N>>(&self, adj: &A, from: SccId, to: SccId) -> bool {
        if from == to {
            return true;
        }
        let mut fw: HashSet<SccId> = HashSet::default();
        let mut bw: HashSet<SccId> = HashSet::default();
        fw.insert(from);
        bw.insert(to);
        let mut ff = vec![from];
        let mut bf = vec![to];
        while !ff.is_empty() && !bf.is_empty() {
            if ff.len() <= bf.len() {
                let mut next = Vec::new();
                for c in ff {
                    for d in self.neighbours(adj, c, true) {
                        if bw.contains(&d) {
                            return true;
                        }
                        if fw.insert(d) {
                            next.push(d);
                        }
                    }
                }
                ff = next;
            } else {
                let mut next = Vec::new();
                for c in bf {
                    for r in self.neighbours(adj, c, false) {
                        if fw.contains(&r) {
                            return true;
                        }
                        if bw.insert(r) {
                            next.push(r);
                        }
                    }
                }
                bf = next;
            }
        }
        false
    }

    /// Merges every component on a path `from ~> to` together with `to`
    /// (the edge `to -> from` closes the cycle) and returns the surviving [`SccId`]
    fn merge<A: Adjacency<N>>(
        &mut self,
        adj: &A,
        from: SccId,
        to: SccId,
        removed: &mut HashSet<SccId>,
    ) -> SccId {
        // Components that can reach `to`.
        let mut can_reach_to: HashSet<SccId> = HashSet::default();
        can_reach_to.insert(to);
        let mut work = vec![to];
        while let Some(c) = work.pop() {
            for r in self.neighbours(adj, c, false) {
                if can_reach_to.insert(r) {
                    work.push(r);
                }
            }
        }
        // Of those, the ones `from` can reach are exactly the ones on a path.
        let mut on_path: HashSet<SccId> = HashSet::default();
        on_path.insert(from);
        let mut work = vec![from];
        while let Some(c) = work.pop() {
            for d in self.neighbours(adj, c, true) {
                if can_reach_to.contains(&d) && on_path.insert(d) {
                    work.push(d);
                }
            }
        }
        on_path.insert(to);

        let keep = *on_path.iter().min().expect("non-empty");
        let mut members: Vec<N> = Vec::new();
        for c in &on_path {
            if let Some(comp) = self.get_component(*c) {
                members.extend(comp.members.iter().copied());
            }
        }
        members.sort();
        for c in &on_path {
            if *c != keep {
                self.comps.remove(c);
                removed.insert(*c);
            }
        }
        for &m in &members {
            self.comp_of.insert(m, keep);
        }
        self.comps.insert(
            keep,
            Arc::new(Component {
                id: keep,
                members,
                cyclic: true,
            }),
        );
        keep
    }

    fn compute_order<A: Adjacency<N>>(&self, adj: &A) -> Vec<SccId> {
        let mut starts: Vec<(N, SccId)> = self
            .get_components()
            .map(|c| (c.members[0], c.id))
            .collect();
        starts.sort();

        let mut seen: HashSet<SccId> = HashSet::default();
        let mut out: Vec<SccId> = Vec::with_capacity(starts.len());
        for (_, root) in starts {
            if !seen.insert(root) {
                continue;
            }
            let mut stack: Vec<(SccId, Vec<SccId>, usize)> =
                vec![(root, self.neighbours(adj, root, true), 0)];
            while let Some(frame) = stack.last_mut() {
                if frame.2 < frame.1.len() {
                    let next = frame.1[frame.2];
                    frame.2 += 1;
                    if seen.insert(next) {
                        let nb = self.neighbours(adj, next, true);
                        stack.push((next, nb, 0));
                    }
                } else {
                    out.push(frame.0);
                    stack.pop();
                }
            }
        }
        out
    }
}

fn self_edge<N: Copy + Eq, A: Adjacency<N>>(adj: &A, n: N) -> bool {
    let mut buf = Vec::new();
    adj.deps(n, &mut buf);
    buf.contains(&n)
}

pub fn tarjan<N: Copy + Eq + Hash + Ord>(
    nodes: &[N],
    deps: &dyn Fn(N, &mut Vec<N>),
) -> Vec<Vec<N>> {
    let set: HashSet<N> = nodes.iter().copied().collect();
    let mut sorted = nodes.to_vec();
    sorted.sort();

    let mut index: HashMap<N, usize> = HashMap::default();
    let mut low: HashMap<N, usize> = HashMap::default();
    let mut on: HashSet<N> = HashSet::default();
    let mut stack: Vec<N> = Vec::new();
    let mut out: Vec<Vec<N>> = Vec::new();
    let mut counter = 0usize;

    let neighbours = |v: N| -> Vec<N> {
        let mut nb = Vec::new();
        deps(v, &mut nb);
        nb.retain(|x| set.contains(x));
        nb.sort();
        nb.dedup();
        nb
    };

    for &root in &sorted {
        if index.contains_key(&root) {
            continue;
        }
        index.insert(root, counter);
        low.insert(root, counter);
        counter += 1;
        stack.push(root);
        on.insert(root);
        let mut call: Vec<(N, Vec<N>, usize)> = vec![(root, neighbours(root), 0)];

        while let Some(frame) = call.last_mut() {
            let v = frame.0;
            let next = if frame.2 < frame.1.len() {
                let w = frame.1[frame.2];
                frame.2 += 1;
                Some(w)
            } else {
                None
            };
            match next {
                Some(w) => {
                    if !index.contains_key(&w) {
                        index.insert(w, counter);
                        low.insert(w, counter);
                        counter += 1;
                        stack.push(w);
                        on.insert(w);
                        call.push((w, neighbours(w), 0));
                    } else if on.contains(&w) {
                        let iw = index[&w];
                        let lv = low.get_mut(&v).expect("visited");
                        *lv = (*lv).min(iw);
                    }
                }
                None => {
                    call.pop();
                    if low[&v] == index[&v] {
                        let mut comp = Vec::new();
                        loop {
                            let w = stack.pop().expect("tarjan stack");
                            on.remove(&w);
                            comp.push(w);
                            if w == v {
                                break;
                            }
                        }
                        comp.sort();
                        out.push(comp);
                    }
                    if let Some(parent) = call.last() {
                        let lv = low[&v];
                        let lp = low.get_mut(&parent.0).expect("visited");
                        *lp = (*lp).min(lv);
                    }
                }
            }
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use std::collections::{BTreeSet, HashMap, HashSet};

    use super::*;

    #[derive(Default)]
    struct G {
        deps: HashMap<u32, HashSet<u32>>,
        rdeps: HashMap<u32, HashSet<u32>>,
    }

    impl Adjacency<u32> for G {
        fn deps(&self, n: u32, out: &mut Vec<u32>) {
            if let Some(s) = self.deps.get(&n) {
                out.extend(s.iter().copied());
            }
        }
        fn rdeps(&self, n: u32, out: &mut Vec<u32>) {
            if let Some(s) = self.rdeps.get(&n) {
                out.extend(s.iter().copied());
            }
        }
    }

    impl G {
        fn add(&mut self, a: u32, b: u32) {
            self.deps.entry(a).or_default().insert(b);
            self.rdeps.entry(b).or_default().insert(a);
        }
        fn del(&mut self, a: u32, b: u32) {
            if let Some(s) = self.deps.get_mut(&a) {
                s.remove(&b);
            }
            if let Some(s) = self.rdeps.get_mut(&b) {
                s.remove(&a);
            }
        }
        fn has(&self, a: u32, b: u32) -> bool {
            self.deps.get(&a).is_some_and(|s| s.contains(&b))
        }
    }

    fn init(g: &G, nodes: &[u32]) -> DynScc<u32> {
        let mut s = DynScc::new();
        s.repair(
            g,
            &Delta {
                added_nodes: nodes.to_vec(),
                ..Delta::default()
            },
        );
        s
    }

    fn edit(s: &mut DynScc<u32>, g: &mut G, add: &[(u32, u32)], del: &[(u32, u32)]) -> Repair {
        for &(a, b) in add {
            g.add(a, b);
        }
        for &(a, b) in del {
            g.del(a, b);
        }
        s.repair(
            g,
            &Delta {
                added_edges: add.to_vec(),
                removed_edges: del.to_vec(),
                ..Delta::default()
            },
        )
    }

    fn comps(s: &DynScc<u32>) -> BTreeSet<Vec<u32>> {
        s.get_components().map(|c| c.members.clone()).collect()
    }

    fn set(v: &[&[u32]]) -> BTreeSet<Vec<u32>> {
        v.iter().map(|c| c.to_vec()).collect()
    }

    #[test]
    fn every_node_starts_alone_and_acyclic() {
        let g = G::default();
        let s = init(&g, &[1, 2, 3]);
        assert_eq!(comps(&s), set(&[&[1], &[2], &[3]]));
        assert!(!s.is_cyclic(1));
        assert_eq!(s.get_members_of(2), &[2]);
    }

    #[test]
    fn self_edge_is_cyclic() {
        let mut g = G::default();
        let mut s = init(&g, &[1, 2]);
        edit(&mut s, &mut g, &[(1, 1)], &[]);
        assert!(s.is_cyclic(1));
        assert!(!s.is_cyclic(2));
        assert_eq!(s.find_cyclic_components().count(), 1);
        edit(&mut s, &mut g, &[], &[(1, 1)]);
        assert!(!s.is_cyclic(1));
    }

    #[test]
    fn closing_a_cycle_merges_and_breaking_it_splits() {
        let mut g = G::default();
        let mut s = init(&g, &[1, 2, 3, 4]);
        edit(&mut s, &mut g, &[(1, 2), (2, 3)], &[]);
        assert_eq!(comps(&s), set(&[&[1], &[2], &[3], &[4]]));
        edit(&mut s, &mut g, &[(3, 1)], &[]);
        assert_eq!(comps(&s), set(&[&[1, 2, 3], &[4]]));
        assert!(s.is_cyclic(2));
        assert_eq!(s.get_members_of(3), &[1, 2, 3]);
        edit(&mut s, &mut g, &[], &[(2, 3)]);
        assert_eq!(comps(&s), set(&[&[1], &[2], &[3], &[4]]));
    }

    #[test]
    fn removing_one_cycle_edge_keeps_a_remaining_cycle() {
        let mut g = G::default();
        let mut s = init(&g, &[1, 2, 3]);
        edit(&mut s, &mut g, &[(1, 2), (2, 1), (2, 3), (3, 2)], &[]);
        assert_eq!(comps(&s), set(&[&[1, 2, 3]]));
        edit(&mut s, &mut g, &[], &[(1, 2)]);
        assert_eq!(comps(&s), set(&[&[1], &[2, 3]]));
    }

    #[test]
    fn cross_component_edges_that_do_not_close_a_cycle_change_nothing() {
        let mut g = G::default();
        let mut s = init(&g, &[1, 2, 3, 4]);
        edit(&mut s, &mut g, &[(1, 2), (2, 1)], &[]);
        let r = edit(&mut s, &mut g, &[(3, 1), (4, 3)], &[]);
        assert_eq!(comps(&s), set(&[&[1, 2], &[3], &[4]]));
        assert!(r.removed.is_empty());
    }

    #[test]
    fn repair_reports_removed_components_on_merge() {
        let mut g = G::default();
        let mut s = init(&g, &[1, 2]);
        let before: Vec<SccId> = s.get_components().map(|c| c.id).collect();
        edit(&mut s, &mut g, &[(1, 2)], &[]);
        let r = edit(&mut s, &mut g, &[(2, 1)], &[]);
        assert_eq!(comps(&s), set(&[&[1, 2]]));
        let survivor = s.get_component_id(1).unwrap();
        assert!(!r.changed.is_empty());
        for id in before {
            if id != survivor {
                assert!(
                    r.removed.contains(&id),
                    "merged-away component not reported"
                );
                assert!(s.get_component(id).is_none());
            }
        }
    }

    #[test]
    fn topo_order_puts_dependencies_first_and_is_deterministic() {
        let mut g = G::default();
        let mut s = init(&g, &[1, 2, 3, 4, 5]);
        edit(
            &mut s,
            &mut g,
            &[(1, 2), (2, 3), (1, 4), (4, 3), (3, 5)],
            &[],
        );
        let order = s.topo_order(&g);
        let pos: HashMap<SccId, usize> = order.iter().enumerate().map(|(i, c)| (*c, i)).collect();
        for (a, b) in [(1, 2), (2, 3), (1, 4), (4, 3), (3, 5)] {
            let (ca, cb) = (
                s.get_component_id(a).unwrap(),
                s.get_component_id(b).unwrap(),
            );
            assert!(pos[&cb] < pos[&ca], "{b} must come before {a}");
        }
        let again = s.topo_order(&g);
        assert!(
            Arc::ptr_eq(&order, &again),
            "order is cached until the next repair"
        );
        // A fresh structure built from the same graph yields the same member order.
        let mut g2 = G::default();
        let mut s2 = init(&g2, &[1, 2, 3, 4, 5]);
        edit(
            &mut s2,
            &mut g2,
            &[(3, 5), (4, 3), (1, 4), (2, 3), (1, 2)],
            &[],
        );
        let members = |s: &DynScc<u32>| -> Vec<Vec<u32>> {
            s.topo_order(&g)
                .iter()
                .map(|c| s.get_component(*c).unwrap().members.clone())
                .collect()
        };
        assert_eq!(members(&s), members(&s2));
    }

    #[test]
    fn cache_is_reset_by_a_repair() {
        let mut g = G::default();
        let mut s = init(&g, &[1, 2]);
        let o1 = s.topo_order(&g);
        edit(&mut s, &mut g, &[(1, 2)], &[]);
        let o2 = s.topo_order(&g);
        assert!(!Arc::ptr_eq(&o1, &o2));
        let pos = |id| o2.iter().position(|c| *c == id).unwrap();
        assert!(pos(s.get_component_id(2).unwrap()) < pos(s.get_component_id(1).unwrap()));
    }

    #[test]
    fn removing_nodes_drops_them_and_splits_their_component() {
        let mut g = G::default();
        let mut s = init(&g, &[1, 2, 3]);
        edit(&mut s, &mut g, &[(1, 2), (2, 3), (3, 1)], &[]);
        assert_eq!(comps(&s), set(&[&[1, 2, 3]]));
        g.del(2, 3);
        g.del(1, 2);
        s.repair(
            &g,
            &Delta {
                removed_nodes: vec![2],
                removed_edges: vec![(2, 3), (1, 2)],
                ..Delta::default()
            },
        );
        assert_eq!(comps(&s), set(&[&[1], &[3]]));
        assert!(s.get_component_id(2).is_none());
    }

    #[test]
    fn clone_is_independent() {
        let mut g = G::default();
        let mut s = init(&g, &[1, 2]);
        let snapshot = s.clone();
        edit(&mut s, &mut g, &[(1, 2), (2, 1)], &[]);
        assert_eq!(comps(&s), set(&[&[1, 2]]));
        assert_eq!(comps(&snapshot), set(&[&[1], &[2]]));
    }

    #[test]
    fn tarjan_matches_known_shapes() {
        let mut g = G::default();
        for (a, b) in [(1, 2), (2, 3), (3, 1), (3, 4), (4, 5), (5, 4)] {
            g.add(a, b);
        }
        let got: BTreeSet<Vec<u32>> = tarjan(&[1, 2, 3, 4, 5], &|v, out| g.deps(v, out))
            .into_iter()
            .map(|mut c| {
                c.sort();
                c
            })
            .collect();
        assert_eq!(got, set(&[&[1, 2, 3], &[4, 5]]));
    }

    #[test]
    fn tarjan_handles_a_very_deep_chain_without_overflowing_the_stack() {
        let mut g = G::default();
        let n = 200_000u32;
        for i in 0..n - 1 {
            g.add(i, i + 1);
        }
        let nodes: Vec<u32> = (0..n).collect();
        assert_eq!(tarjan(&nodes, &|v, out| g.deps(v, out)).len(), n as usize);
    }

    fn rng(s: &mut u64) -> u64 {
        *s ^= *s << 13;
        *s ^= *s >> 7;
        *s ^= *s << 17;
        *s
    }

    /// Random edits (adds, removes, node removal), checked after every step
    /// against a from-scratch Tarjan, plus the `cyclic` flag and topo order.
    #[test]
    fn randomized_repair_matches_a_fresh_tarjan() {
        let mut seed = 0x9E37_79B9_7F4A_7C15u64;
        for round in 0..1500 {
            let n = 3 + (rng(&mut seed) % 14) as u32;
            let nodes: Vec<u32> = (0..n).collect();
            let mut g = G::default();
            let mut s = init(&g, &nodes);
            for step in 0..30 {
                let mut add = Vec::new();
                let mut del = Vec::new();
                for _ in 0..1 + rng(&mut seed) % 4 {
                    let a = (rng(&mut seed) % n as u64) as u32;
                    let b = (rng(&mut seed) % n as u64) as u32;
                    let queued_add = add.contains(&(a, b));
                    let queued_del = del.contains(&(a, b));
                    if queued_add || queued_del {
                        continue;
                    }
                    if g.has(a, b) {
                        if rng(&mut seed) % 2 == 0 {
                            del.push((a, b));
                        }
                    } else {
                        add.push((a, b));
                    }
                }
                edit(&mut s, &mut g, &add, &del);

                let want: BTreeSet<Vec<u32>> = tarjan(&nodes, &|v, out| g.deps(v, out))
                    .into_iter()
                    .collect();
                assert_eq!(comps(&s), want, "round {round} step {step}");
                for c in s.get_components() {
                    let self_edge = c.members.len() == 1 && g.has(c.members[0], c.members[0]);
                    assert_eq!(c.cyclic, c.members.len() > 1 || self_edge);
                }
                let order = s.topo_order(&g);
                assert_eq!(order.len(), s.get_component_count());
                let pos: HashMap<SccId, usize> =
                    order.iter().enumerate().map(|(i, c)| (*c, i)).collect();
                for &x in &nodes {
                    let cx = s.get_component_id(x).unwrap();
                    let mut ds = Vec::new();
                    g.deps(x, &mut ds);
                    for y in ds {
                        let cy = s.get_component_id(y).unwrap();
                        if cx != cy {
                            assert!(pos[&cy] < pos[&cx], "order round {round} step {step}");
                        }
                    }
                }
            }
        }
    }
}
