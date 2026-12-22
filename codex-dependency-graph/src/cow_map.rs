use std::{
    collections::hash_map::DefaultHasher,
    hash::{Hash, Hasher},
    sync::Arc,
};

use ir::ir_hasher::HashMap;

const BUCKETS: usize = 256;

/// A hash map whose [`Clone`] implementation is O(buckets), not O(entries).
///
/// The map is split into [`BUCKETS`] buckets, each behind an `Arc`, and cloning copies the bucket pointers.
///
/// The first write to a bucket after a clone copies only that
/// bucket (`Arc::make_mut`), so a commit that touches N keys copies at most N
/// buckets of ~len/BUCKETS entries each instead of the whole map.
pub struct CowMap<K, V> {
    buckets: Vec<Arc<HashMap<K, V>>>,
    len: usize,
}

impl<K, V> Clone for CowMap<K, V> {
    fn clone(&self) -> Self {
        Self {
            buckets: self.buckets.clone(),
            len: self.len,
        }
    }
}

impl<K, V> Default for CowMap<K, V> {
    fn default() -> Self {
        let empty: Arc<HashMap<K, V>> = Arc::new(HashMap::default());
        Self {
            buckets: vec![empty; BUCKETS],
            len: 0,
        }
    }
}

impl<K, V> CowMap<K, V> {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn len(&self) -> usize {
        self.len
    }

    pub fn is_empty(&self) -> bool {
        self.len == 0
    }

    pub fn iter(&self) -> impl Iterator<Item = (&K, &V)> {
        self.buckets.iter().flat_map(|b| b.iter())
    }

    pub fn keys(&self) -> impl Iterator<Item = &K> {
        self.iter().map(|(k, _)| k)
    }

    pub fn values(&self) -> impl Iterator<Item = &V> {
        self.iter().map(|(_, v)| v)
    }
}

impl<K: Hash + Eq + Clone, V: Clone> CowMap<K, V> {
    fn slot(k: &K) -> usize {
        let mut h = DefaultHasher::new();
        k.hash(&mut h);
        (h.finish() as usize) % BUCKETS
    }

    pub fn get(&self, k: &K) -> Option<&V> {
        self.buckets[Self::slot(k)].get(k)
    }

    pub fn contains_key(&self, k: &K) -> bool {
        self.buckets[Self::slot(k)].contains_key(k)
    }

    pub fn get_mut(&mut self, k: &K) -> Option<&mut V> {
        let s = Self::slot(k);
        if !self.buckets[s].contains_key(k) {
            return None;
        }
        Arc::make_mut(&mut self.buckets[s]).get_mut(k)
    }

    pub fn insert(&mut self, k: K, v: V) -> Option<V> {
        let s = Self::slot(&k);
        let old = Arc::make_mut(&mut self.buckets[s]).insert(k, v);
        if old.is_none() {
            self.len += 1;
        }
        old
    }

    pub fn remove(&mut self, k: &K) -> Option<V> {
        let s = Self::slot(k);
        if !self.buckets[s].contains_key(k) {
            return None;
        }
        self.len -= 1;
        Arc::make_mut(&mut self.buckets[s]).remove(k)
    }

    pub fn get_or_insert_with(&mut self, k: K, f: impl FnOnce() -> V) -> &mut V {
        let s = Self::slot(&k);
        if !self.buckets[s].contains_key(&k) {
            self.len += 1;
        }
        Arc::make_mut(&mut self.buckets[s])
            .entry(k)
            .or_insert_with(f)
    }

    pub fn get_or_default(&mut self, k: K) -> &mut V
    where
        V: Default,
    {
        self.get_or_insert_with(k, V::default)
    }
}

impl<K: Hash + Eq + Clone, V: Clone> FromIterator<(K, V)> for CowMap<K, V> {
    fn from_iter<I: IntoIterator<Item = (K, V)>>(iter: I) -> Self {
        let mut m = Self::default();
        for (k, v) in iter {
            m.insert(k, v);
        }
        m
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn basic_map_behaviour() {
        let mut m: CowMap<u32, String> = CowMap::default();
        assert!(m.is_empty());
        assert_eq!(m.insert(1, "a".into()), None);
        assert_eq!(m.insert(1, "b".into()), Some("a".into()));
        assert_eq!(m.get(&1).map(String::as_str), Some("b"));
        assert!(m.contains_key(&1));
        assert_eq!(m.len(), 1);
        assert_eq!(m.remove(&1), Some("b".into()));
        assert_eq!(m.remove(&1), None);
        assert!(m.is_empty());
    }

    #[test]
    fn spreads_across_buckets_and_iterates_everything() {
        let mut m: CowMap<u32, u32> = CowMap::default();
        for i in 0..5000 {
            m.insert(i, i * 2);
        }
        assert_eq!(m.len(), 5000);
        assert_eq!(m.iter().count(), 5000);
        assert_eq!(m.keys().count(), 5000);
        assert_eq!(
            m.values().map(|v| *v as u64).sum::<u64>(),
            (0..5000u64).map(|i| i * 2).sum::<u64>()
        );
        for i in 0..5000 {
            assert_eq!(m.get(&i), Some(&(i * 2)));
        }
    }

    #[test]
    fn clone_is_isolated_both_ways() {
        let mut a: CowMap<u32, u32> = CowMap::default();
        for i in 0..100 {
            a.insert(i, i);
        }
        let mut b = a.clone();
        b.insert(1, 999);
        b.insert(1000, 1);
        b.remove(&2);
        *b.get_mut(&3).unwrap() = 333;
        assert_eq!(a.get(&1), Some(&1));
        assert_eq!(a.get(&2), Some(&2));
        assert_eq!(a.get(&3), Some(&3));
        assert!(a.get(&1000).is_none());
        a.insert(4, 444);
        assert_eq!(b.get(&4), Some(&4));
        assert_eq!(a.len(), 100);
        assert_eq!(b.len(), 100);
    }

    #[test]
    fn clone_shares_untouched_buckets() {
        let mut a: CowMap<u32, u32> = CowMap::default();
        for i in 0..2000 {
            a.insert(i, i);
        }
        let mut b = a.clone();
        b.insert(7, 7777);
        let shared = a
            .buckets
            .iter()
            .zip(b.buckets.iter())
            .filter(|(x, y)| Arc::ptr_eq(x, y))
            .count();
        assert_eq!(shared, BUCKETS - 1, "only the written bucket may be copied");
    }

    #[test]
    fn get_mut_on_missing_key_does_not_copy() {
        let mut a: CowMap<u32, u32> = CowMap::default();
        a.insert(1, 1);
        let mut b = a.clone();
        assert!(b.get_mut(&424242).is_none());
        let all_shared = a
            .buckets
            .iter()
            .zip(b.buckets.iter())
            .all(|(x, y)| Arc::ptr_eq(x, y));
        assert!(all_shared);
    }

    #[test]
    fn get_or_insert_and_default() {
        let mut m: CowMap<u32, Vec<u32>> = CowMap::default();
        m.get_or_default(1).push(10);
        m.get_or_default(1).push(11);
        m.get_or_insert_with(2, || vec![5]).push(6);
        assert_eq!(m.get(&1), Some(&vec![10, 11]));
        assert_eq!(m.get(&2), Some(&vec![5, 6]));
        let mut c = m.clone();
        c.get_or_default(1).push(12);
        assert_eq!(m.get(&1), Some(&vec![10, 11]));
    }
}
