//! Key-based read and limited mutable access for [`SkipMap`](super::SkipMap).

use super::SkipMap;
use crate::{
    comparator::{Comparator, ComparatorKey},
    level_generator::LevelGenerator,
    node::{
        Node,
        visitor::{IndexVisitor, OrdIndexVisitor, OrdVisitor, Visitor},
    },
};

impl<K, V, const N: usize, C: Comparator<K>, G: LevelGenerator> SkipMap<K, V, N, C, G> {
    /// Returns a shared reference to the comparator used by this map.
    ///
    /// # Examples
    ///
    /// ```rust
    /// use skiplist::skip_map::SkipMap;
    /// use skiplist::comparator::OrdComparator;
    ///
    /// let map = SkipMap::<i32, &str>::new();
    /// let _cmp: &OrdComparator = map.comparator();
    /// ```
    #[inline]
    #[must_use = "returns a reference to the comparator without modifying the collection"]
    pub fn comparator(&self) -> &C {
        &self.comparator
    }

    /// Returns references to the first (smallest-key) key-value pair, or
    /// `None` if the map is empty.
    ///
    /// This operation is `$O(1)$`.
    ///
    /// # Examples
    ///
    /// ```rust
    /// use skiplist::skip_map::SkipMap;
    ///
    /// let mut map = SkipMap::<i32, &str>::new();
    /// assert_eq!(map.first_key_value(), None);
    /// map.insert(3, "c");
    /// map.insert(1, "a");
    /// map.insert(2, "b");
    /// assert_eq!(map.first_key_value(), Some((&1, &"a")));
    /// ```
    #[inline]
    #[must_use = "returns a reference to the entry without modifying the collection"]
    pub fn first_key_value(&self) -> Option<(&K, &V)> {
        let kv = self.head_ref().next_as_ref()?.value()?;
        Some((&kv.0, &kv.1))
    }

    /// Returns references to the last (largest-key) key-value pair, or `None`
    /// if the map is empty.
    ///
    /// This operation is `$O(1)$`.
    ///
    /// # Examples
    ///
    /// ```rust
    /// use skiplist::skip_map::SkipMap;
    ///
    /// let mut map = SkipMap::<i32, &str>::new();
    /// assert_eq!(map.last_key_value(), None);
    /// map.insert(3, "c");
    /// map.insert(1, "a");
    /// map.insert(2, "b");
    /// assert_eq!(map.last_key_value(), Some((&3, &"c")));
    /// ```
    #[inline]
    #[must_use = "returns a reference to the entry without modifying the collection"]
    pub fn last_key_value(&self) -> Option<(&K, &V)> {
        // SAFETY: self.tail is Some iff len > 0, an invariant maintained by all
        // mutating operations.  The pointer remains valid for the lifetime of
        // &self.
        let kv = unsafe { self.tail?.as_ref() }.value()?;
        Some((&kv.0, &kv.1))
    }

    /// Returns `true` if the map contains any entry with the given key.
    ///
    /// This operation is `$O(\log n)$` on average.
    ///
    /// # Examples
    ///
    /// ```rust
    /// use skiplist::skip_map::SkipMap;
    ///
    /// let mut map = SkipMap::<i32, &str>::new();
    /// map.insert(1, "a");
    /// map.insert(3, "c");
    ///
    /// assert!(map.contains_key(&1));
    /// assert!(!map.contains_key(&2));
    /// ```
    #[inline]
    #[must_use = "returns whether the key is present without modifying the collection"]
    pub fn contains_key<Q>(&self, key: &Q) -> bool
    where
        Q: ?Sized,
        C: ComparatorKey<K, Q>,
    {
        let cmp = |entry: &(K, V), q: &Q| self.comparator.compare_key(&entry.0, q);
        OrdVisitor::new(self.head_ref(), key, cmp)
            .traverse()
            .is_some()
    }

    /// Returns a shared reference to the value for the given key, or `None`
    /// if the key is absent.
    ///
    /// When duplicate keys exist this may return any one of the matching
    /// values.
    ///
    /// This operation is `$O(\log n)$` on average.
    ///
    /// # Examples
    ///
    /// ```rust
    /// use skiplist::skip_map::SkipMap;
    ///
    /// let mut map = SkipMap::<i32, &str>::new();
    /// map.insert(1, "a");
    /// map.insert(2, "b");
    ///
    /// assert_eq!(map.get(&1), Some(&"a"));
    /// assert_eq!(map.get(&3), None);
    /// ```
    #[inline]
    #[must_use = "returns a reference to the value without modifying the collection"]
    pub fn get<Q>(&self, key: &Q) -> Option<&V>
    where
        Q: ?Sized,
        C: ComparatorKey<K, Q>,
    {
        let cmp = |entry: &(K, V), q: &Q| self.comparator.compare_key(&entry.0, q);
        let node = OrdVisitor::new(self.head_ref(), key, cmp).traverse()?;
        Some(&node.value()?.1)
    }

    /// Returns a shared reference to the key-value pair whose key equals
    /// `key`, or `None` if the key is absent.
    ///
    /// When duplicate keys exist this may return any one of the matching
    /// entries.
    ///
    /// This operation is `$O(\log n)$` on average.
    ///
    /// # Examples
    ///
    /// ```rust
    /// use skiplist::skip_map::SkipMap;
    ///
    /// let mut map = SkipMap::<i32, &str>::new();
    /// map.insert(1, "a");
    /// map.insert(2, "b");
    ///
    /// assert_eq!(map.get_key_value(&1), Some((&1, &"a")));
    /// assert_eq!(map.get_key_value(&3), None);
    /// ```
    #[inline]
    #[must_use = "returns a reference to the entry without modifying the collection"]
    pub fn get_key_value<Q>(&self, key: &Q) -> Option<(&K, &V)>
    where
        Q: ?Sized,
        C: ComparatorKey<K, Q>,
    {
        let cmp = |entry: &(K, V), q: &Q| self.comparator.compare_key(&entry.0, q);
        let node = OrdVisitor::new(self.head_ref(), key, cmp).traverse()?;
        let kv = node.value()?;
        Some((&kv.0, &kv.1))
    }

    /// Returns a mutable reference to the value for the given key, or `None`
    /// if the key is absent.
    ///
    /// Only the *value* may be mutated through this reference; modifying the
    /// key is not possible because doing so could violate the ordering
    /// invariant.
    ///
    /// When duplicate keys exist this may return any one of the matching
    /// entries.
    ///
    /// This operation is `$O(\log n)$` on average.
    ///
    /// # Examples
    ///
    /// ```rust
    /// use skiplist::skip_map::SkipMap;
    ///
    /// let mut map = SkipMap::<i32, i32>::new();
    /// map.insert(1, 10);
    /// map.insert(2, 20);
    ///
    /// if let Some(v) = map.get_mut(&1) {
    ///     *v += 5;
    /// }
    /// assert_eq!(map.get(&1), Some(&15));
    /// ```
    #[inline]
    #[must_use = "returns a mutable reference to the value and has no effect unless it is used"]
    pub fn get_mut<Q>(&mut self, key: &Q) -> Option<&mut V>
    where
        Q: ?Sized,
        C: ComparatorKey<K, Q>,
    {
        let cmp = |entry: &(K, V)| self.comparator.compare_key(&entry.0, key);
        // SAFETY: `self.head` heads this live map.
        let mut node = unsafe { Node::find_ptr(self.head, cmp) }?;
        // SAFETY: `node` is a live node of this map, exclusively borrowed
        // through `&mut self`.  Only the value is exposed, so the ordering
        // invariant is preserved.
        unsafe { Some(&mut node.as_mut().value_mut()?.1) }
    }

    /// Returns the key-value pair at the given 0-based `index`, or `None` if
    /// `index` is out of bounds.
    ///
    /// This operation is `$O(\log n)$` on average.
    ///
    /// # Examples
    ///
    /// ```rust
    /// use skiplist::skip_map::SkipMap;
    ///
    /// let mut map = SkipMap::<i32, &str>::new();
    /// map.insert(3, "c");
    /// map.insert(1, "a");
    /// map.insert(2, "b");
    ///
    /// assert_eq!(map.get_by_index(0), Some((&1, &"a")));
    /// assert_eq!(map.get_by_index(1), Some((&2, &"b")));
    /// assert_eq!(map.get_by_index(2), Some((&3, &"c")));
    /// assert_eq!(map.get_by_index(3), None);
    /// ```
    #[inline]
    #[must_use = "returns a reference to the entry without modifying the collection"]
    pub fn get_by_index(&self, index: usize) -> Option<(&K, &V)> {
        if index >= self.len {
            return None;
        }
        let node = IndexVisitor::new(self.head_ref(), index.saturating_add(1)).traverse()?;
        let kv = node.value()?;
        Some((&kv.0, &kv.1))
    }

    /// Returns the 0-based index of the first entry whose key compares equal
    /// to `key`, or `None` if no such entry is present.
    ///
    /// When duplicate keys exist the index of the first occurrence is returned.
    ///
    /// This operation is `$O(\log n)$` on average.
    ///
    /// # Examples
    ///
    /// ```rust
    /// use skiplist::skip_map::SkipMap;
    ///
    /// let mut map = SkipMap::<i32, &str>::new();
    /// map.insert(10, "ten");
    /// map.insert(20, "twenty");
    /// map.insert(30, "thirty");
    ///
    /// assert_eq!(map.rank(&10), Some(0));
    /// assert_eq!(map.rank(&20), Some(1));
    /// assert_eq!(map.rank(&30), Some(2));
    /// assert_eq!(map.rank(&99), None);
    /// ```
    #[inline]
    #[must_use = "returns the rank of the key without modifying the collection"]
    pub fn rank<Q>(&self, key: &Q) -> Option<usize>
    where
        Q: ?Sized,
        C: ComparatorKey<K, Q>,
    {
        if self.is_empty() {
            return None;
        }
        let cmp = |entry: &(K, V), q: &Q| self.comparator.compare_key(&entry.0, q);
        let mut visitor = OrdIndexVisitor::new(self.head_ref(), key, cmp);
        visitor.traverse();
        visitor.found().then(|| visitor.rank())
    }
}

#[cfg(test)]
mod tests {
    use pretty_assertions::assert_eq;

    use super::super::SkipMap;
    use crate::comparator::{FnComparator, OrdComparator};

    // MARK: comparator

    #[test]
    fn comparator_default() {
        let map = SkipMap::<i32, &str>::new();
        let _cmp: &OrdComparator = map.comparator();
    }

    #[test]
    fn comparator_custom() {
        let map: SkipMap<i32, &str, 16, _> =
            SkipMap::with_comparator(FnComparator(|a: &i32, b: &i32| b.cmp(a)));
        assert_eq!(map.comparator().0(&1, &2), core::cmp::Ordering::Greater);
    }

    // MARK: first_key_value

    #[test]
    fn first_key_value_empty() {
        let map = SkipMap::<i32, &str>::new();
        assert_eq!(map.first_key_value(), None);
    }

    // Non-empty tests for first_key_value are exercised in
    // skip_map/insert_remove.rs once insert is implemented.

    // MARK: last_key_value

    #[test]
    fn last_key_value_empty() {
        let map = SkipMap::<i32, &str>::new();
        assert_eq!(map.last_key_value(), None);
    }

    // Non-empty tests for last_key_value are exercised in
    // skip_map/insert_remove.rs once insert is implemented.

    // MARK: contains_key

    #[test]
    fn contains_key_empty() {
        let map = SkipMap::<i32, &str>::new();
        assert!(!map.contains_key(&1));
    }

    #[test]
    fn contains_key_empty_custom_comparator() {
        let map: SkipMap<i32, &str, 16, _> =
            SkipMap::with_comparator(FnComparator(|a: &i32, b: &i32| b.cmp(a)));
        assert!(!map.contains_key(&99));
    }

    // MARK: get

    #[test]
    fn get_empty() {
        let map = SkipMap::<i32, &str>::new();
        assert_eq!(map.get(&1), None);
    }

    #[test]
    fn get_empty_custom_comparator() {
        let map: SkipMap<i32, &str, 16, _> =
            SkipMap::with_comparator(FnComparator(|a: &i32, b: &i32| b.cmp(a)));
        assert_eq!(map.get(&99), None);
    }

    // MARK: get_key_value

    #[test]
    fn get_key_value_empty() {
        let map = SkipMap::<i32, &str>::new();
        assert_eq!(map.get_key_value(&1), None);
    }

    // MARK: get_mut

    #[test]
    fn get_mut_empty() {
        let mut map = SkipMap::<i32, i32>::new();
        assert_eq!(map.get_mut(&1), None);
    }

    #[test]
    fn get_mut_empty_custom_comparator() {
        let mut map: SkipMap<i32, i32, 16, _> =
            SkipMap::with_comparator(FnComparator(|a: &i32, b: &i32| b.cmp(a)));
        assert_eq!(map.get_mut(&42), None);
    }

    // MARK: get_by_index

    #[test]
    fn get_by_index_empty() {
        let map = SkipMap::<i32, &str>::new();
        assert_eq!(map.get_by_index(0), None);
    }

    #[test]
    fn get_by_index_in_order() {
        let mut map = SkipMap::<i32, &str>::new();
        map.insert(3, "c");
        map.insert(1, "a");
        map.insert(2, "b");
        assert_eq!(map.get_by_index(0), Some((&1, &"a")));
        assert_eq!(map.get_by_index(1), Some((&2, &"b")));
        assert_eq!(map.get_by_index(2), Some((&3, &"c")));
        assert_eq!(map.get_by_index(3), None);
    }

    #[test]
    fn get_by_index_out_of_bounds() {
        let mut map = SkipMap::<i32, i32>::new();
        map.insert(1, 10);
        assert_eq!(map.get_by_index(1), None);
        assert_eq!(map.get_by_index(usize::MAX), None);
    }

    #[test]
    fn get_by_index_large_map() {
        let mut map = SkipMap::<i32, i32>::new();
        for i in 0..20 {
            map.insert(i, i * 10);
        }
        for (i, expected_key) in (0..20_usize).zip(0..20_i32) {
            assert_eq!(
                map.get_by_index(i),
                Some((&expected_key, &(expected_key * 10)))
            );
        }
        assert_eq!(map.get_by_index(20), None);
    }

    // MARK: rank

    #[test]
    fn rank_empty() {
        let map = SkipMap::<i32, i32>::new();
        assert_eq!(map.rank(&1), None);
    }

    #[test]
    fn rank_present_keys() {
        let mut map = SkipMap::<i32, &str>::new();
        map.insert(10, "ten");
        map.insert(20, "twenty");
        map.insert(30, "thirty");
        assert_eq!(map.rank(&10), Some(0));
        assert_eq!(map.rank(&20), Some(1));
        assert_eq!(map.rank(&30), Some(2));
    }

    #[test]
    fn rank_absent_key() {
        let mut map = SkipMap::<i32, &str>::new();
        map.insert(1, "a");
        map.insert(3, "c");
        assert_eq!(map.rank(&2), None);
        assert_eq!(map.rank(&99), None);
    }

    #[test]
    fn rank_first_of_duplicates() {
        let mut map = SkipMap::<i32, i32>::new();
        map.insert(1, 10);
        map.insert(2, 20);
        map.insert(2, 21); // duplicate key
        map.insert(3, 30);
        // rank returns the index of the first matching key
        assert_eq!(map.rank(&2), Some(1));
    }

    #[test]
    fn get_by_index_and_rank_roundtrip() {
        let mut map = SkipMap::<i32, i32>::new();
        for i in [5, 2, 8, 1, 9] {
            map.insert(i, i);
        }
        // Sorted order: 1, 2, 5, 8, 9
        for (idx, &key) in [1, 2, 5, 8, 9].iter().enumerate() {
            assert_eq!(map.rank(&key), Some(idx));
            assert_eq!(map.get_by_index(idx).map(|(&k, _)| k), Some(key));
        }
    }

    // MARK: Borrow<Q> lookups

    #[test]
    fn get_str_on_string_key() {
        let mut map: SkipMap<String, i32> = SkipMap::new();
        map.insert("hello".to_owned(), 1);
        map.insert("world".to_owned(), 2);
        assert_eq!(map.get("hello"), Some(&1));
        assert_eq!(map.get("world"), Some(&2));
        assert_eq!(map.get("missing"), None);
    }

    #[test]
    fn contains_key_str_on_string_key() {
        let mut map: SkipMap<String, i32> = SkipMap::new();
        map.insert("hello".to_owned(), 1);
        assert!(map.contains_key("hello"));
        assert!(!map.contains_key("missing"));
    }

    #[test]
    fn get_key_value_str_on_string_key() {
        let mut map: SkipMap<String, i32> = SkipMap::new();
        map.insert("hello".to_owned(), 1);
        map.insert("world".to_owned(), 2);
        assert_eq!(map.get_key_value("hello"), Some((&"hello".to_owned(), &1)));
        assert_eq!(map.get_key_value("missing"), None);
    }

    #[test]
    fn get_mut_str_on_string_key() {
        let mut map: SkipMap<String, i32> = SkipMap::new();
        map.insert("hello".to_owned(), 1);
        *map.get_mut("hello").expect("key present") += 10;
        assert_eq!(map.get("hello"), Some(&11));
        assert_eq!(map.get_mut("missing"), None);
    }

    #[test]
    fn rank_str_on_string_key() {
        let mut map: SkipMap<String, i32> = SkipMap::new();
        map.insert("apple".to_owned(), 1);
        map.insert("banana".to_owned(), 2);
        map.insert("cherry".to_owned(), 3);
        assert_eq!(map.rank("apple"), Some(0));
        assert_eq!(map.rank("banana"), Some(1));
        assert_eq!(map.rank("cherry"), Some(2));
        assert_eq!(map.rank("date"), None);
    }
}
