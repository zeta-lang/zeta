use std::sync::Arc;

use crate::{
    incremental::{GraphDb, ItemAdj},
    nodes::*,
};

#[derive(Debug, Default)]
pub struct CallReport {
    pub revision: u64,
    pub bodies_updated: usize,
    pub bodies_rejected: Vec<ItemKey>,
    pub calls_dropped: usize,
    pub item_sccs_changed: Vec<SccId>,
    pub item_sccs_removed: Vec<SccId>,
}

#[derive(PartialEq, Eq)]
pub(crate) enum Applied {
    Unchanged,
    /// Same callee set but different spans or kinds
    DetailsOnly,
    /// The set of callees changed so we'd need to rebuild the SCC directed graph
    Edges,
}

impl<'a, 'bump> GraphDb<'a, 'bump> {
    pub fn report_body_calls(&mut self, body: ItemKey, calls: Vec<ReportedCall<'a>>) -> CallReport {
        self.report_calls(vec![(body, calls)])
    }

    pub fn report_calls(&mut self, batch: Vec<(ItemKey, Vec<ReportedCall<'a>>)>) -> CallReport {
        let mut st: DepGraphCompilation<'a, 'bump> = (*self.current).clone();
        let mut delta = Delta::default();
        let mut rep = CallReport::default();
        let mut changed = false;

        for (body, calls) in batch {
            match st.set_reported_calls(body, calls, &mut delta, &mut rep.calls_dropped) {
                None => rep.bodies_rejected.push(body),
                Some(Applied::Unchanged) => {}
                Some(a) => {
                    rep.bodies_updated += 1;
                    changed = true;
                    let _ = a;
                }
            }
        }

        if !changed {
            rep.revision = self.current.revision.0;
            return rep;
        }

        delta.added_edges.sort();
        delta.added_edges.dedup();
        delta.removed_edges.sort();
        delta.removed_edges.dedup();
        let mut is = std::mem::take(&mut st.item_sccs);
        let irep = is.repair(&ItemAdj(&st), &delta);
        st.item_sccs = is;

        st.recompute_cycles(&irep, &Default::default());

        #[cfg(debug_assertions)]
        st.check_invariants();

        st.revision = Revision(st.revision.0 + 1);
        rep.revision = st.revision.0;
        rep.item_sccs_changed = irep.changed;
        rep.item_sccs_removed = irep.removed;
        self.current = Arc::new(st);
        rep
    }
}

impl<'a, 'bump> DepGraphCompilation<'a, 'bump> {
    fn sig_layer_has_edge(&self, from: ItemKey, to: ItemKey) -> bool {
        self.dependencies
            .owners
            .get(&Owner::Item(from))
            .and_then(|o| o.resolved.as_ref())
            .is_some_and(|v| v.iter().any(|e| e.to == Target::Item(to)))
    }

    fn delta_edge_added(&self, delta: &mut Delta<ItemKey>, from: ItemKey, to: ItemKey) {
        if !self.sig_layer_has_edge(from, to) {
            delta.added_edges.push((from, to));
        }
    }

    fn delta_edge_removed(&self, delta: &mut Delta<ItemKey>, from: ItemKey, to: ItemKey) {
        if !self.sig_layer_has_edge(from, to) {
            delta.removed_edges.push((from, to));
        }
    }

    pub(crate) fn is_live_body(&self, k: ItemKey) -> bool {
        k.role == ItemRole::FuncBody
            && self
                .get_entry(k.module)
                .is_some_and(|e| e.identities.describe(k).is_some())
    }

    fn normalize_call_target(&self, t: ItemKey) -> Option<ItemKey> {
        let body = match t.role {
            ItemRole::FuncBody => t,
            ItemRole::FuncSig => *self.get_entry(t.module)?.resolved.sig_to_body.get(&t)?,
            _ => return None,
        };
        self.is_live_body(body).then_some(body)
    }

    pub(crate) fn set_reported_calls(
        &mut self,
        body: ItemKey,
        calls: Vec<ReportedCall<'a>>,
        delta: &mut Delta<ItemKey>,
        dropped: &mut usize,
    ) -> Option<Applied> {
        if !self.is_live_body(body) {
            return None;
        }

        let mut new: Vec<ReportedCall<'a>> = Vec::with_capacity(calls.len());
        for c in calls {
            let target = if c.kind.is_call() {
                self.normalize_call_target(c.target)
            } else {
                None
            };
            match target {
                Some(target) => {
                    let c = ReportedCall { target, ..c };
                    if !new.contains(&c) {
                        new.push(c);
                    }
                }
                None => *dropped += 1,
            }
        }

        let old: Vec<ReportedCall<'a>> = self
            .dependencies
            .call_layer
            .get(&body)
            .cloned()
            .unwrap_or_default();
        if old == new {
            return Some(Applied::Unchanged);
        }

        let old_t = target_set(&old);
        let new_t = target_set(&new);
        for t in old_t.iter().filter(|t| !new_t.contains(t)) {
            self.unlink_caller(*t, body);
            self.delta_edge_removed(delta, body, *t);
        }
        for t in new_t.iter().filter(|t| !old_t.contains(t)) {
            self.link_caller(*t, body);
            self.delta_edge_added(delta, body, *t);
        }

        if new.is_empty() {
            self.dependencies.call_layer.remove(&body);
        } else {
            self.dependencies.call_layer.insert(body, new);
        }

        if old_t == new_t {
            Some(Applied::DetailsOnly)
        } else {
            Some(Applied::Edges)
        }
    }

    pub(crate) fn drop_reported_calls(&mut self, body: ItemKey, delta: &mut Delta<ItemKey>) {
        let Some(old) = self.dependencies.call_layer.get(&body).cloned() else {
            return;
        };
        for t in target_set(&old) {
            self.unlink_caller(t, body);
            self.delta_edge_removed(delta, body, t);
        }
        self.dependencies.call_layer.remove(&body);
    }

    pub(crate) fn forget_reported_calls(&mut self, k: ItemKey, delta: &mut Delta<ItemKey>) {
        self.drop_reported_calls(k, delta);

        let callers: Vec<ItemKey> = self
            .dependencies
            .call_reverse
            .get(&k)
            .map(|v| v.to_vec())
            .unwrap_or_default();
        for caller in callers {
            let Some(mut list) = self.dependencies.call_layer.get(&caller).cloned() else {
                continue;
            };
            list.retain(|c| c.target != k);
            if list.is_empty() {
                self.dependencies.call_layer.remove(&caller);
            } else {
                self.dependencies.call_layer.insert(caller, list);
            }
            self.delta_edge_removed(delta, caller, k);
        }
        self.dependencies.call_reverse.remove(&k);
    }

    fn link_caller(&mut self, callee: ItemKey, caller: ItemKey) {
        let v = self.dependencies.call_reverse.get_or_default(callee);
        if !v.contains(&caller) {
            v.push(caller);
        }
    }

    fn unlink_caller(&mut self, callee: ItemKey, caller: ItemKey) {
        let empty = {
            let v = self.dependencies.call_reverse.get_or_default(callee);
            v.retain(|c| *c != caller);
            v.is_empty()
        };
        if empty {
            self.dependencies.call_reverse.remove(&callee);
        }
    }
}

fn target_set(calls: &[ReportedCall<'_>]) -> Vec<ItemKey> {
    let mut v: Vec<ItemKey> = calls.iter().map(|c| c.target).collect();
    v.sort();
    v.dedup();
    v
}
