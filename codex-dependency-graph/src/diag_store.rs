use std::collections::{BTreeMap, BTreeSet};

#[derive(Debug, Clone)]
pub struct FunctionDiags<D, A> {
    pub anchor: A,
    pub diags: Vec<D>,
}

#[derive(Debug, Clone)]
pub struct DiagStore<M, F, D, A> {
    modules: BTreeMap<M, BTreeMap<F, FunctionDiags<D, A>>>,
}

impl<M, F, D, A> Default for DiagStore<M, F, D, A> {
    fn default() -> Self {
        Self {
            modules: BTreeMap::new(),
        }
    }
}

impl<M: Ord + Copy, F: Ord + Copy, D, A> DiagStore<M, F, D, A> {
    /// Replaces what is known about one function.
    pub fn set(&mut self, module: M, function: F, anchor: A, diags: Vec<D>) {
        if diags.is_empty() {
            if let Some(functions) = self.modules.get_mut(&module) {
                functions.remove(&function);
                if functions.is_empty() {
                    self.modules.remove(&module);
                }
            }
            return;
        }
        self.modules
            .entry(module)
            .or_default()
            .insert(function, FunctionDiags { anchor, diags });
    }

    pub fn get(&self, module: M, function: F) -> Option<&FunctionDiags<D, A>> {
        self.modules.get(&module)?.get(&function)
    }

    /// Drops functions that no longer exist in `module`.
    pub fn retain(&mut self, module: M, live: &BTreeSet<F>) {
        if let Some(functions) = self.modules.get_mut(&module) {
            functions.retain(|f, _| live.contains(f));
            if functions.is_empty() {
                self.modules.remove(&module);
            }
        }
    }

    pub fn remove_module(&mut self, module: M) {
        self.modules.remove(&module);
    }

    /// Everything stored, in module then function order.
    pub fn iter(&self) -> impl Iterator<Item = (M, F, &FunctionDiags<D, A>)> {
        self.modules
            .iter()
            .flat_map(|(&m, functions)| functions.iter().map(move |(&f, d)| (m, f, d)))
    }

    pub fn is_empty(&self) -> bool {
        self.modules.is_empty()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    type Store = DiagStore<u32, u32, &'static str, u32>;

    fn all(s: &Store) -> Vec<(u32, u32, &'static str)> {
        s.iter()
            .flat_map(|(m, f, d)| d.diags.iter().map(move |&x| (m, f, x)))
            .collect()
    }

    #[test]
    fn replacing_one_function_leaves_the_others() {
        let mut s = Store::default();
        s.set(1, 1, 10, vec!["a"]);
        s.set(1, 2, 20, vec!["b"]);
        s.set(2, 1, 1, vec!["c"]);
        s.set(1, 1, 11, vec!["a2"]);
        assert_eq!(all(&s), [(1, 1, "a2"), (1, 2, "b"), (2, 1, "c")]);
        assert_eq!(s.get(1, 1).map(|d| d.anchor), Some(11));
    }

    #[test]
    fn a_fixed_or_deleted_function_is_forgotten() {
        let mut s = Store::default();
        s.set(1, 1, 0, vec!["a"]);
        s.set(1, 2, 0, vec!["b"]);
        s.set(1, 1, 0, vec![]);
        assert_eq!(all(&s), [(1, 2, "b")]);
        s.retain(1, &BTreeSet::new());
        assert!(s.is_empty());
    }
}
