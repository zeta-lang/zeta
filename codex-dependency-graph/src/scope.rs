use ir::graph_ids::ItemKey;
use ir::ir_hasher::HashSet;

#[derive(Debug, Default, Clone)]
pub struct FunctionScope {
    pub report: HashSet<ItemKey>,
    pub needed: HashSet<ItemKey>,
}

impl FunctionScope {
    pub fn reports(&self, function: Option<ItemKey>) -> bool {
        function.is_none_or(|f| self.report.contains(&f))
    }

    pub fn needs(&self, function: Option<ItemKey>) -> bool {
        function.is_none_or(|f| self.report.contains(&f) || self.needed.contains(&f))
    }
}

pub fn closure<K: Copy + Eq + std::hash::Hash>(
    start: impl IntoIterator<Item = K>,
    neighbours: impl Fn(K, &mut Vec<K>),
) -> HashSet<K> {
    let mut seen: HashSet<K> = HashSet::default();
    let mut stack: Vec<K> = start.into_iter().filter(|&k| seen.insert(k)).collect();
    let mut next = Vec::new();
    while let Some(k) = stack.pop() {
        neighbours(k, &mut next);
        stack.extend(next.drain(..).filter(|&n| seen.insert(n)));
    }
    seen
}
