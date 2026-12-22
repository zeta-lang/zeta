use std::{collections::HashMap, hash::Hash};

use ir::span::SourceSpan;

use crate::nodes::{CycleChain, CycleKind, CycleLink, EdgeKind, ItemKey};

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum QueryKey {
    AliasTarget(ItemKey),
    /// A function, impl or declared-type signature.
    Signature(ItemKey),
    /// The declared generic parameters of an item, defaults converted.
    Generics(ItemKey),
    /// The field and variant types of a struct or enum.
    FieldTypes(ItemKey),
    /// The value of a const or an array length.
    ConstValue(ItemKey),
    InterfaceBounds(ItemKey),
    /// Types written inside a body.
    Body(ItemKey),
}

impl QueryKey {
    pub fn item(self) -> ItemKey {
        match self {
            Self::AliasTarget(k)
            | Self::Signature(k)
            | Self::Generics(k)
            | Self::FieldTypes(k)
            | Self::ConstValue(k)
            | Self::InterfaceBounds(k)
            | Self::Body(k) => k,
        }
    }

    /// The kind of edge "whoever asked depends on this query".
    pub fn edge_kind(self) -> EdgeKind {
        match self {
            Self::AliasTarget(_) => EdgeKind::Alias,
            Self::Signature(_) | Self::Generics(_) | Self::InterfaceBounds(_) => {
                EdgeKind::Signature
            }
            Self::Body(_) => EdgeKind::Use,
            Self::FieldTypes(_) => EdgeKind::TypeByValue,
            Self::ConstValue(_) => EdgeKind::ConstEval,
        }
    }
}

#[derive(Clone, Debug)]
pub enum QueryDiag<'a> {
    Cycle(CycleChain<'a>),
}

const CLEAN: usize = usize::MAX;

struct Frame<'a> {
    key: QueryKey,
    at: SourceSpan<'a>,
    /// Lowest stack index of a cycle target hit at or below this frame.
    taint: usize,
}

pub struct Queries<'a, V: Clone> {
    cache: HashMap<QueryKey, V>,
    stack: Vec<Frame<'a>>,
    diags: Vec<QueryDiag<'a>>,
}

impl<V: Clone> Default for Queries<'_, V> {
    fn default() -> Self {
        Self {
            cache: HashMap::new(),
            stack: Vec::new(),
            diags: Vec::new(),
        }
    }
}

impl<'a, V: Clone> Queries<'a, V> {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn run(
        &mut self,
        key: QueryKey,
        at: SourceSpan<'a>,
        on_cycle: impl FnOnce() -> V,
        compute: impl FnOnce(&mut Self) -> V,
    ) -> V {
        if let Some(v) = self.cache.get(&key) {
            return v.clone();
        }

        if let Some(pos) = self.stack.iter().position(|f| f.key == key) {
            let chain = self.chain_from(pos, key, at);
            for frame in &mut self.stack[pos..] {
                frame.taint = frame.taint.min(pos);
            }
            self.diags.push(QueryDiag::Cycle(chain));
            return on_cycle();
        }

        let idx = self.stack.len();
        self.stack.push(Frame {
            key,
            at,
            taint: CLEAN,
        });
        let value = compute(self);
        let frame = self.stack.pop().expect("query stack underflow");
        debug_assert_eq!(self.stack.len(), idx, "unbalanced query stack");

        // Clean, or the root of every cycle it touched
        if frame.taint == CLEAN || frame.taint == idx {
            self.cache.insert(key, value.clone());
        }
        value
    }

    fn chain_from(&self, pos: usize, key: QueryKey, at: SourceSpan<'a>) -> CycleChain<'a> {
        let frames = &self.stack[pos..];
        let mut links: Vec<CycleLink<'a>> = frames
            .windows(2)
            .map(|w| CycleLink {
                from: w[0].key.item(),
                to: w[1].key.item(),
                edge_kind: w[1].key.edge_kind(),
                span: w[1].at,
            })
            .collect();
        links.push(CycleLink {
            from: frames[frames.len() - 1].key.item(),
            to: key.item(),
            edge_kind: key.edge_kind(),
            span: at,
        });

        let kinds: Vec<EdgeKind> = links.iter().map(|l| l.edge_kind).collect();
        let kind = if kinds.iter().all(|k| *k == EdgeKind::Alias) {
            CycleKind::Alias
        } else if kinds.iter().all(|k| *k == EdgeKind::ConstEval) {
            CycleKind::ConstEval
        } else if kinds
            .iter()
            .all(|k| matches!(k, EdgeKind::TypeByValue | EdgeKind::Alias))
        {
            CycleKind::TypeLayout
        } else {
            CycleKind::Mixed
        };
        CycleChain { kind, links }
    }

    pub fn is_cached(&self, key: QueryKey) -> bool {
        self.cache.contains_key(&key)
    }

    /// How many queries are in flight.
    pub fn get_depth(&self) -> usize {
        self.stack.len()
    }

    pub fn get_diags(&self) -> &[QueryDiag<'a>] {
        &self.diags
    }

    pub fn take_diags(&mut self) -> Vec<QueryDiag<'a>> {
        std::mem::take(&mut self.diags)
    }

    /// Forgets a result (the graph calls this when something it read changed).
    pub fn invalidate(&mut self, key: QueryKey) {
        self.cache.remove(&key);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::nodes::{ItemId, ItemRole, ModuleId};

    fn k(i: u32) -> ItemKey {
        ItemKey {
            module: ModuleId(0),
            item: ItemId(i),
            role: ItemRole::Type,
        }
    }

    fn alias(i: u32) -> QueryKey {
        QueryKey::AliasTarget(k(i))
    }

    fn span(line: usize) -> SourceSpan<'static> {
        SourceSpan {
            line,
            ..SourceSpan::default()
        }
    }

    fn walk(
        q: &mut Queries<'static, i64>,
        edges: &'static [&'static [(u32, usize)]],
        ran: &mut Vec<u32>,
        i: u32,
        at: usize,
    ) -> i64 {
        q.run(
            alias(i),
            span(at),
            || -1,
            |q| {
                ran.push(i);
                let mut sum = 1;
                for &(to, line) in edges[i as usize] {
                    sum += walk(q, edges, ran, to, line);
                }
                sum
            },
        )
    }

    #[test]
    fn plain_queries_are_cached() {
        let mut q = Queries::new();
        let mut ran = Vec::new();
        // 0 -> 1 -> 2, and 0 -> 2 again (a diamond is not a cycle)
        const E: &[&[(u32, usize)]] = &[&[(1, 10), (2, 11)], &[(2, 20)], &[]];
        assert_eq!(walk(&mut q, E, &mut ran, 0, 1), 4);
        assert_eq!(ran, vec![0, 1, 2], "2 ran once");
        assert!(q.get_diags().is_empty());
        assert!((0..3).all(|i| q.is_cached(alias(i))));
        assert_eq!(q.get_depth(), 0);

        // Asking again runs nothing.
        assert_eq!(walk(&mut q, E, &mut ran, 0, 1), 4);
        assert_eq!(ran.len(), 3);
    }

    #[test]
    fn two_step_cycle_reports_a_chain_with_spans() {
        let mut q = Queries::new();
        let mut ran = Vec::new();
        // 0 - line 10 -> 1 - line 20 -> 0
        const E: &[&[(u32, usize)]] = &[&[(1, 10)], &[(0, 20)]];
        walk(&mut q, E, &mut ran, 0, 1);

        let [QueryDiag::Cycle(chain)] = q.get_diags() else {
            panic!("expected exactly one cycle, got {:?}", q.get_diags());
        };
        assert_eq!(chain.kind, CycleKind::Alias);
        let got: Vec<_> = chain
            .links
            .iter()
            .map(|l| (l.from, l.to, l.span.line))
            .collect();
        // A -> B at the line A names B, B -> A at the line B names A.
        assert_eq!(got, vec![(k(0), k(1), 10), (k(1), k(0), 20)]);
    }

    #[test]
    fn self_cycle() {
        let mut q = Queries::new();
        let mut ran = Vec::new();
        const E: &[&[(u32, usize)]] = &[&[(0, 7)]];
        let v = walk(&mut q, E, &mut ran, 0, 1);
        assert_eq!(v, 0, "1 (itself) + the stand-in -1");
        let [QueryDiag::Cycle(chain)] = q.get_diags() else {
            panic!()
        };
        assert_eq!(chain.links.len(), 1);
        assert_eq!(chain.links[0].span.line, 7);
    }

    #[test]
    fn only_the_cycle_root_is_cached() {
        let mut q = Queries::new();
        let mut ran = Vec::new();
        // 0 -> 1 -> 2 -> 0
        const E: &[&[(u32, usize)]] = &[&[(1, 10)], &[(2, 20)], &[(0, 30)]];
        walk(&mut q, E, &mut ran, 0, 1);

        assert!(q.is_cached(alias(0)), "the root keeps its answer");
        assert!(!q.is_cached(alias(1)), "computed while the cycle was cut");
        assert!(!q.is_cached(alias(2)));
        assert_eq!(q.get_diags().len(), 1);

        let before = ran.len();
        walk(&mut q, E, &mut ran, 1, 99);
        assert_eq!(q.get_diags().len(), 1, "same cycle, not reported twice");
        assert!(ran.len() > before);
    }

    #[test]
    fn work_outside_the_cycle_is_still_cached() {
        let mut q = Queries::new();
        let mut ran = Vec::new();
        // 0 -> 1 -> 0 (cycle), 0 -> 2 (clean leaf), 1 -> 3 (clean leaf)
        const E: &[&[(u32, usize)]] = &[&[(1, 10), (2, 11)], &[(0, 20), (3, 21)], &[], &[]];
        walk(&mut q, E, &mut ran, 0, 1);
        assert!(q.is_cached(alias(2)));
        assert!(q.is_cached(alias(3)));
    }

    #[test]
    fn mixed_kinds_are_labelled() {
        let mut q: Queries<'static, i64> = Queries::new();
        let a = QueryKey::ConstValue(k(0));
        let b = QueryKey::FieldTypes(k(1));
        q.run(
            a,
            span(1),
            || 0,
            |q| q.run(b, span(2), || 0, |q| q.run(a, span(3), || 0, |_| 0)),
        );
        let [QueryDiag::Cycle(chain)] = q.get_diags() else {
            panic!()
        };
        assert_eq!(chain.kind, CycleKind::Mixed);

        let mut q: Queries<'static, i64> = Queries::new();
        q.run(a, span(1), || 0, |q| q.run(a, span(2), || 0, |_| 0));
        let [QueryDiag::Cycle(chain)] = q.get_diags() else {
            panic!()
        };
        assert_eq!(chain.kind, CycleKind::ConstEval);
    }

    #[test]
    fn invalidate_forces_a_recompute() {
        let mut q: Queries<'static, i64> = Queries::new();
        assert_eq!(q.run(alias(0), span(1), || 0, |_| 5), 5);
        assert_eq!(q.run(alias(0), span(1), || 0, |_| 6), 5);
        q.invalidate(alias(0));
        assert_eq!(q.run(alias(0), span(1), || 0, |_| 6), 6);
    }
}
