//! Entry API for [`SkipSet`].
//!
//! [`Entry`] is the return type of [`SkipSet::entry`] and represents either an
//! [`OccupiedEntry`] (an element that compares equal to the probe is already
//! present) or a [`VacantEntry`] (no such element exists).

use core::{fmt, ptr::NonNull};

use crate::{
    comparator::{Comparator, ComparatorKey, OrdComparator, total_order_violation},
    level_generator::{LevelGenerator, geometric::Geometric},
    node::Node,
    skip_set::SkipSet,
};

// MARK: Entry

/// A view into a single entry in a [`SkipSet`], obtained from [`SkipSet::entry`].
///
/// The entry is either occupied (an equal element is already present) or vacant
/// (no equal element exists).
///
/// # Examples
///
/// ```rust
/// use skiplist::skip_set::{Entry, SkipSet};
///
/// let mut set = SkipSet::<i32>::new();
/// set.insert(1);
///
/// match set.entry(1) {
///     Entry::Occupied(e) => assert_eq!(e.get(), &1),
///     Entry::Vacant(_) => panic!("expected occupied"),
/// }
/// match set.entry(2) {
///     Entry::Occupied(_) => panic!("expected vacant"),
///     Entry::Vacant(e) => { e.insert(); }
/// }
/// assert_eq!(set.len(), 2);
/// ```
#[expect(
    clippy::exhaustive_enums,
    reason = "Entry is intentionally exhaustive with only Occupied and Vacant variants"
)]
pub enum Entry<
    'a,
    T,
    const N: usize = 16,
    C: Comparator<T> = OrdComparator,
    G: LevelGenerator = Geometric,
> {
    /// An occupied entry: an element comparing equal to the probe is present.
    Occupied(OccupiedEntry<'a, T, N, C, G>),
    /// A vacant entry: no element comparing equal to the probe is present.
    Vacant(VacantEntry<'a, T, N, C, G>),
}

// MARK: VacantEntry

/// A view into a vacant entry in a [`SkipSet`].
///
/// Obtained from [`Entry::Vacant`].
///
/// # Examples
///
/// ```rust
/// use skiplist::skip_set::{Entry, SkipSet};
///
/// let mut set = SkipSet::<i32>::new();
/// if let Entry::Vacant(e) = set.entry(5) {
///     e.insert();
/// }
/// assert!(set.contains(&5));
/// ```
#[non_exhaustive]
pub struct VacantEntry<
    'a,
    T,
    const N: usize = 16,
    C: Comparator<T> = OrdComparator,
    G: LevelGenerator = Geometric,
> {
    /// The set for which this entry is vacant.
    set: &'a mut SkipSet<T, N, C, G>,
    /// The probe value used for comparator-based lookups on this entry.
    value: T,
}

// MARK: OccupiedEntry

/// A view into an occupied entry in a [`SkipSet`].
///
/// Obtained from [`Entry::Occupied`].
///
/// # Examples
///
/// ```rust
/// use skiplist::skip_set::{Entry, SkipSet};
///
/// let mut set = SkipSet::<i32>::new();
/// set.insert(5);
/// if let Entry::Occupied(e) = set.entry(5) {
///     assert_eq!(e.get(), &5);
/// }
/// ```
#[non_exhaustive]
pub struct OccupiedEntry<
    'a,
    T,
    const N: usize = 16,
    C: Comparator<T> = OrdComparator,
    G: LevelGenerator = Geometric,
> {
    /// The set for which this entry is occupied.
    set: &'a mut SkipSet<T, N, C, G>,
    /// The probe value used for comparator-based lookups on this entry.
    value: T,
    /// The node holding the equal element, found by [`SkipSet::entry`].  It
    /// stays live while `set` is borrowed, and its pointer derives from the
    /// head's, not from a reborrow of `set`.
    node: NonNull<Node<T, N>>,
}

// SAFETY: `node` points into the set that `set` borrows exclusively, so the
// entry is as safe to send as that borrow and the probe value, which is
// what the auto trait required before `node` was added.
unsafe impl<T: Send, C: Comparator<T> + Send, G: LevelGenerator + Send, const N: usize> Send
    for OccupiedEntry<'_, T, N, C, G>
{
}

// SAFETY: as for `Send`; shared access only reads the element through `node`.
unsafe impl<T: Sync, C: Comparator<T> + Sync, G: LevelGenerator + Sync, const N: usize> Sync
    for OccupiedEntry<'_, T, N, C, G>
{
}

// MARK: Entry methods

impl<'a, T, C: Comparator<T>, G: LevelGenerator, const N: usize> Entry<'a, T, N, C, G> {
    /// Returns a shared reference to the probe key, whether occupied or vacant.
    ///
    /// # Examples
    ///
    /// ```rust
    /// use skiplist::skip_set::SkipSet;
    ///
    /// let mut set = SkipSet::<i32>::new();
    /// assert_eq!(set.entry(7).key(), &7);
    /// ```
    #[inline]
    #[must_use = "returns a reference to the key without modifying the entry"]
    pub fn key(&self) -> &T {
        match self {
            Self::Occupied(e) => e.key(),
            Self::Vacant(e) => e.key(),
        }
    }

    /// If vacant, inserts the probe key and returns a shared reference to the
    /// element (either newly inserted or already present).
    ///
    /// This operation is `$O(\log n)$` on average.
    ///
    /// # Examples
    ///
    /// ```rust
    /// use skiplist::skip_set::SkipSet;
    ///
    /// let mut set = SkipSet::<i32>::new();
    /// set.entry(1).or_insert();
    /// set.entry(1).or_insert(); // no-op: already present
    /// assert_eq!(set.len(), 1);
    /// ```
    #[inline]
    pub fn or_insert(self) -> &'a T
    where
        C: ComparatorKey<T, T>,
    {
        match self {
            Self::Occupied(e) => e.into_ref(),
            Self::Vacant(VacantEntry { set, value }) => set.inner.get_or_insert(value),
        }
    }

    /// If vacant, calls `f()` to produce the element to insert, then returns a
    /// shared reference to it (or to the already-present element).
    ///
    /// `f` is only called when the entry is vacant.
    ///
    /// This operation is `$O(\log n)$` on average.
    ///
    /// # Examples
    ///
    /// ```rust
    /// use skiplist::skip_set::SkipSet;
    ///
    /// let mut set = SkipSet::<i32>::new();
    /// set.entry(1).or_insert_with(|| 1);
    /// assert_eq!(set.len(), 1);
    /// ```
    #[inline]
    pub fn or_insert_with<F>(self, f: F) -> &'a T
    where
        F: FnOnce() -> T,
        C: ComparatorKey<T, T>,
    {
        match self {
            Self::Occupied(e) => e.into_ref(),
            Self::Vacant(VacantEntry { set, .. }) => set.inner.get_or_insert(f()),
        }
    }

    /// If vacant, inserts `T::default()` and returns a shared reference to the
    /// element.
    ///
    /// This operation is `$O(\log n)$` on average.
    ///
    /// # Examples
    ///
    /// ```rust
    /// use skiplist::skip_set::SkipSet;
    ///
    /// let mut set = SkipSet::<i32>::new();
    /// set.entry(0).or_default();
    /// assert!(set.contains(&0));
    /// ```
    #[inline]
    pub fn or_default(self) -> &'a T
    where
        T: Default,
        C: ComparatorKey<T, T>,
    {
        self.or_insert_with(T::default)
    }
}

// MARK: VacantEntry methods

impl<'a, T, C: Comparator<T>, G: LevelGenerator, const N: usize> VacantEntry<'a, T, N, C, G> {
    /// Returns a shared reference to the probe key.
    ///
    /// # Examples
    ///
    /// ```rust
    /// use skiplist::skip_set::{Entry, SkipSet};
    ///
    /// let mut set = SkipSet::<i32>::new();
    /// if let Entry::Vacant(e) = set.entry(5) {
    ///     assert_eq!(e.key(), &5);
    /// }
    /// ```
    #[inline]
    #[must_use = "returns a reference to the key without modifying the entry"]
    pub fn key(&self) -> &T {
        &self.value
    }

    /// Consumes the entry without inserting, returning the probe key.
    ///
    /// # Examples
    ///
    /// ```rust
    /// use skiplist::skip_set::{Entry, SkipSet};
    ///
    /// let mut set = SkipSet::<i32>::new();
    /// if let Entry::Vacant(e) = set.entry(5) {
    ///     assert_eq!(e.into_value(), 5);
    /// }
    /// assert!(set.is_empty()); // nothing was inserted
    /// ```
    #[inline]
    #[must_use = "consumes the entry and has no effect unless the result is used"]
    pub fn into_value(self) -> T {
        self.value
    }

    /// Inserts the probe key into the set and returns a shared reference to it.
    ///
    /// This operation is `$O(\log n)$` on average.
    ///
    /// # Examples
    ///
    /// ```rust
    /// use skiplist::skip_set::{Entry, SkipSet};
    ///
    /// let mut set = SkipSet::<i32>::new();
    /// if let Entry::Vacant(e) = set.entry(5) {
    ///     assert_eq!(e.insert(), &5);
    /// }
    /// assert!(set.contains(&5));
    /// ```
    #[inline]
    pub fn insert(self) -> &'a T {
        self.set.inner.get_or_insert(self.value)
    }
}

// MARK: OccupiedEntry methods

impl<'a, T, C: Comparator<T>, G: LevelGenerator, const N: usize> OccupiedEntry<'a, T, N, C, G> {
    /// Returns a shared reference to the probe key.
    ///
    /// # Examples
    ///
    /// ```rust
    /// use skiplist::skip_set::{Entry, SkipSet};
    ///
    /// let mut set = SkipSet::<i32>::new();
    /// set.insert(5);
    /// if let Entry::Occupied(e) = set.entry(5) {
    ///     assert_eq!(e.key(), &5);
    /// }
    /// ```
    #[inline]
    #[must_use = "returns a reference to the key without modifying the entry"]
    pub fn key(&self) -> &T {
        &self.value
    }

    /// Returns a shared reference to the element in the set that compares
    /// equal to the probe key.
    ///
    /// This operation is `$O(1)$`.
    ///
    /// # Examples
    ///
    /// ```rust
    /// use skiplist::skip_set::{Entry, SkipSet};
    ///
    /// let mut set = SkipSet::<i32>::new();
    /// set.insert(5);
    /// if let Entry::Occupied(e) = set.entry(5) {
    ///     assert_eq!(e.get(), &5);
    /// }
    /// ```
    #[expect(
        clippy::expect_used,
        clippy::missing_panics_doc,
        reason = "the entry holds a data node, which always has a value"
    )]
    #[inline]
    #[must_use = "returns a reference to the element in the set without modifying it"]
    pub fn get(&self) -> &T {
        // SAFETY: `node` is a live data node of `set`, which is borrowed for
        // the life of `self`.
        unsafe { self.node.as_ref() }
            .value()
            .expect("data node has value")
    }

    /// Consumes the entry and returns a shared reference to the element valid
    /// for the lifetime `'a` of the original set borrow.
    ///
    /// This operation is `$O(1)$`.
    ///
    /// # Examples
    ///
    /// ```rust
    /// use skiplist::skip_set::{Entry, SkipSet};
    ///
    /// let mut set = SkipSet::<i32>::new();
    /// set.insert(5);
    /// let r: &i32 = match set.entry(5) {
    ///     Entry::Occupied(e) => e.into_ref(),
    ///     Entry::Vacant(_) => unreachable!(),
    /// };
    /// assert_eq!(r, &5);
    /// ```
    #[expect(
        clippy::expect_used,
        clippy::missing_panics_doc,
        reason = "the entry holds a data node, which always has a value"
    )]
    #[inline]
    #[must_use = "consumes the entry and has no effect unless the result is used"]
    pub fn into_ref(self) -> &'a T {
        let Self { node, .. } = self;
        // SAFETY: `node` is a live data node of the set, which stays borrowed
        // for `'a`.
        unsafe { node.as_ref() }
            .value()
            .expect("data node has value")
    }

    /// Removes the element from the set and returns it.
    ///
    /// This operation is `$O(\log n)$` on average.
    ///
    /// # Panics
    ///
    /// Panics if the comparator does not implement a total order and the
    /// lookup no longer finds the element the entry found.
    ///
    /// # Examples
    ///
    /// ```rust
    /// use skiplist::skip_set::{Entry, SkipSet};
    ///
    /// let mut set = SkipSet::<i32>::new();
    /// set.insert(5);
    /// let v = match set.entry(5) {
    ///     Entry::Occupied(e) => e.remove(),
    ///     Entry::Vacant(_) => unreachable!(),
    /// };
    /// assert_eq!(v, 5);
    /// assert!(!set.contains(&5));
    /// ```
    #[inline]
    pub fn remove(self) -> T
    where
        C: ComparatorKey<T, T>,
    {
        self.set
            .inner
            .take_first(&self.value)
            .unwrap_or_else(|| total_order_violation())
    }
}

// MARK: SkipSet::entry

impl<T, C: Comparator<T>, G: LevelGenerator, const N: usize> SkipSet<T, N, C, G> {
    /// Returns an [`Entry`] for the given `value`.
    ///
    /// The entry is [`Entry::Occupied`] if an element comparing equal to
    /// `value` is already in the set, or [`Entry::Vacant`] otherwise.
    ///
    /// This operation is `$O(\log n)$` on average.
    ///
    /// # Examples
    ///
    /// ```rust
    /// use skiplist::skip_set::{Entry, SkipSet};
    ///
    /// let mut set = SkipSet::<i32>::new();
    /// set.entry(1).or_insert();
    /// assert!(set.contains(&1));
    /// ```
    #[inline]
    pub fn entry(&mut self, value: T) -> Entry<'_, T, N, C, G>
    where
        C: ComparatorKey<T, T>,
    {
        let cmp = |v: &T| self.inner.comparator().compare_key(v, &value);
        // SAFETY: `head_ptr` is the live head of this set's list.
        match unsafe { Node::find_ptr(self.inner.head_ptr(), cmp) } {
            Some(node) => Entry::Occupied(OccupiedEntry {
                set: self,
                value,
                node,
            }),
            None => Entry::Vacant(VacantEntry { set: self, value }),
        }
    }
}

// MARK: Debug

impl<T: fmt::Debug, C: Comparator<T> + ComparatorKey<T, T>, G: LevelGenerator, const N: usize>
    fmt::Debug for Entry<'_, T, N, C, G>
{
    #[inline]
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Occupied(e) => fmt::Debug::fmt(e, f),
            Self::Vacant(e) => fmt::Debug::fmt(e, f),
        }
    }
}

impl<T: fmt::Debug, C: Comparator<T>, G: LevelGenerator, const N: usize> fmt::Debug
    for VacantEntry<'_, T, N, C, G>
{
    #[inline]
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("VacantEntry")
            .field("key", &self.value)
            .finish()
    }
}

impl<T: fmt::Debug, C: Comparator<T> + ComparatorKey<T, T>, G: LevelGenerator, const N: usize>
    fmt::Debug for OccupiedEntry<'_, T, N, C, G>
{
    #[inline]
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("OccupiedEntry")
            .field("element", self.get())
            .finish()
    }
}

#[cfg(test)]
mod tests {
    use pretty_assertions::{assert_eq, assert_matches};

    use super::Entry;
    use crate::{comparator::FnComparator, skip_set::SkipSet};

    #[test]
    fn entry_is_send_and_sync() {
        const fn assert_send_sync<X>()
        where
            X: Send + Sync,
        {
        }
        assert_send_sync::<Entry<'static, i32>>();
    }

    fn make_set(values: &[i32]) -> SkipSet<i32> {
        let mut set = SkipSet::new();
        for &v in values {
            set.insert(v);
        }
        set
    }

    // MARK: entry

    #[test]
    fn entry_vacant_on_empty_set() {
        let mut set = SkipSet::<i32>::new();
        assert_matches!(set.entry(1), Entry::Vacant(_));
    }

    #[test]
    fn entry_vacant_when_absent() {
        let mut set = make_set(&[1, 3]);
        assert_matches!(set.entry(2), Entry::Vacant(_));
    }

    #[test]
    fn entry_occupied_when_present() {
        let mut set = make_set(&[1, 2, 3]);
        assert_matches!(set.entry(2), Entry::Occupied(_));
    }

    #[test]
    fn entry_occupied_first() {
        let mut set = make_set(&[1, 2, 3]);
        assert_matches!(set.entry(1), Entry::Occupied(_));
    }

    #[test]
    fn entry_occupied_last() {
        let mut set = make_set(&[1, 2, 3]);
        assert_matches!(set.entry(3), Entry::Occupied(_));
    }

    #[test]
    fn entry_custom_comparator_vacant() {
        let mut set: SkipSet<i32, 16, _> =
            SkipSet::with_comparator(FnComparator(|a: &i32, b: &i32| b.cmp(a)));
        set.insert(3);
        set.insert(1);
        assert_matches!(set.entry(2), Entry::Vacant(_));
    }

    #[test]
    fn entry_custom_comparator_occupied() {
        let mut set: SkipSet<i32, 16, _> =
            SkipSet::with_comparator(FnComparator(|a: &i32, b: &i32| b.cmp(a)));
        set.insert(3);
        set.insert(1);
        assert_matches!(set.entry(3), Entry::Occupied(_));
    }

    // MARK: Entry::key

    #[test]
    fn entry_key_vacant() {
        let mut set = SkipSet::<i32>::new();
        assert_eq!(set.entry(7).key(), &7);
    }

    #[test]
    fn entry_key_occupied() {
        let mut set = make_set(&[7]);
        assert_eq!(set.entry(7).key(), &7);
    }

    // MARK: Entry::or_insert

    #[test]
    fn or_insert_vacant_inserts() {
        let mut set = SkipSet::<i32>::new();
        assert_eq!(set.entry(5).or_insert(), &5);
        assert_eq!(set.len(), 1);
        assert!(set.contains(&5));
    }

    #[test]
    fn or_insert_occupied_does_not_insert() {
        let mut set = make_set(&[5]);
        assert_eq!(set.entry(5).or_insert(), &5);
        assert_eq!(set.len(), 1);
    }

    #[test]
    fn or_insert_custom_comparator() {
        let mut set: SkipSet<i32, 16, _> =
            SkipSet::with_comparator(FnComparator(|a: &i32, b: &i32| b.cmp(a)));
        set.insert(3);
        assert_eq!(set.entry(2).or_insert(), &2);
        assert_eq!(set.entry(3).or_insert(), &3);
        assert_eq!(set.len(), 2);
    }

    // MARK: Entry::or_insert_with

    #[test]
    fn or_insert_with_vacant_calls_f() {
        let mut set = SkipSet::<i32>::new();
        let mut called = false;
        let r = set.entry(5).or_insert_with(|| {
            called = true;
            5
        });
        assert_eq!(r, &5);
        assert!(called);
        assert_eq!(set.len(), 1);
    }

    #[test]
    fn or_insert_with_occupied_does_not_call_f() {
        let mut set = make_set(&[5]);
        let r = set
            .entry(5)
            .or_insert_with(|| panic!("f should not be called"));
        assert_eq!(r, &5);
        assert_eq!(set.len(), 1);
    }

    // MARK: Entry::or_default

    #[test]
    fn or_default_vacant_inserts_default() {
        let mut set = SkipSet::<i32>::new();
        set.entry(0).or_default();
        assert!(set.contains(&0));
        assert_eq!(set.len(), 1);
    }

    #[test]
    fn or_default_occupied_does_not_insert() {
        let mut set = make_set(&[0]);
        set.entry(0).or_default();
        assert_eq!(set.len(), 1);
    }

    // MARK: VacantEntry::key

    #[test]
    fn vacant_entry_key() {
        let mut set = SkipSet::<i32>::new();
        if let Entry::Vacant(e) = set.entry(42) {
            assert_eq!(e.key(), &42);
        } else {
            panic!("expected vacant");
        }
    }

    // MARK: VacantEntry::into_value

    #[test]
    fn vacant_entry_into_value_no_insert() {
        let mut set = SkipSet::<i32>::new();
        if let Entry::Vacant(e) = set.entry(42) {
            assert_eq!(e.into_value(), 42);
        } else {
            panic!("expected vacant");
        }
        assert!(set.is_empty());
    }

    // MARK: VacantEntry::insert

    #[test]
    fn vacant_entry_insert() {
        let mut set = SkipSet::<i32>::new();
        if let Entry::Vacant(e) = set.entry(5) {
            assert_eq!(e.insert(), &5);
        } else {
            panic!("expected vacant");
        }
        assert!(set.contains(&5));
        assert_eq!(set.len(), 1);
    }

    #[test]
    fn vacant_entry_insert_at_front() {
        let mut set = make_set(&[5, 10]);
        if let Entry::Vacant(e) = set.entry(1) {
            e.insert();
        } else {
            panic!("expected vacant");
        }
        assert_eq!(set.first(), Some(&1));
    }

    #[test]
    fn vacant_entry_insert_at_back() {
        let mut set = make_set(&[1, 5]);
        if let Entry::Vacant(e) = set.entry(10) {
            e.insert();
        } else {
            panic!("expected vacant");
        }
        assert_eq!(set.last(), Some(&10));
    }

    #[test]
    fn vacant_entry_insert_custom_comparator() {
        let mut set: SkipSet<i32, 16, _> =
            SkipSet::with_comparator(FnComparator(|a: &i32, b: &i32| b.cmp(a)));
        set.insert(3);
        set.insert(1);
        if let Entry::Vacant(e) = set.entry(2) {
            assert_eq!(e.insert(), &2);
        } else {
            panic!("expected vacant");
        }
        assert_eq!(set.len(), 3);
        assert_eq!(set.first(), Some(&3)); // largest-first
    }

    // MARK: OccupiedEntry::key

    #[test]
    fn occupied_entry_key() {
        let mut set = make_set(&[5]);
        if let Entry::Occupied(e) = set.entry(5) {
            assert_eq!(e.key(), &5);
        } else {
            panic!("expected occupied");
        }
    }

    // MARK: OccupiedEntry::get

    #[test]
    fn occupied_entry_get() {
        let mut set = make_set(&[1, 2, 3]);
        if let Entry::Occupied(e) = set.entry(2) {
            assert_eq!(e.get(), &2);
        } else {
            panic!("expected occupied");
        }
    }

    #[test]
    fn occupied_entry_get_first() {
        let mut set = make_set(&[1, 2, 3]);
        if let Entry::Occupied(e) = set.entry(1) {
            assert_eq!(e.get(), &1);
        } else {
            panic!("expected occupied");
        }
    }

    #[test]
    fn occupied_entry_get_custom_comparator() {
        let mut set: SkipSet<i32, 16, _> =
            SkipSet::with_comparator(FnComparator(|a: &i32, b: &i32| b.cmp(a)));
        set.insert(3);
        set.insert(2);
        set.insert(1);
        if let Entry::Occupied(e) = set.entry(2) {
            assert_eq!(e.get(), &2);
        } else {
            panic!("expected occupied");
        }
    }

    // MARK: OccupiedEntry::into_ref

    #[test]
    fn occupied_entry_into_ref() {
        let mut set = make_set(&[1, 2, 3]);
        let r: &i32 = match set.entry(2) {
            Entry::Occupied(e) => e.into_ref(),
            Entry::Vacant(_) => panic!("expected occupied"),
        };
        assert_eq!(r, &2);
    }

    #[test]
    fn occupied_entry_into_ref_lifetime() {
        // Ensure the returned reference lives as long as the set borrow.
        let mut set = make_set(&[42]);
        let r: &i32 = match set.entry(42) {
            Entry::Occupied(e) => e.into_ref(),
            Entry::Vacant(_) => panic!("expected occupied"),
        };
        // `r` is still usable after the entry is consumed.
        assert_eq!(*r, 42);
    }

    // MARK: OccupiedEntry::remove

    #[test]
    fn occupied_entry_remove() {
        let mut set = make_set(&[1, 2, 3]);
        let v = match set.entry(2) {
            Entry::Occupied(e) => e.remove(),
            Entry::Vacant(_) => panic!("expected occupied"),
        };
        assert_eq!(v, 2);
        assert_eq!(set.len(), 2);
        assert!(!set.contains(&2));
    }

    #[test]
    fn occupied_entry_remove_first_element() {
        let mut set = make_set(&[1, 2, 3]);
        let v = match set.entry(1) {
            Entry::Occupied(e) => e.remove(),
            Entry::Vacant(_) => panic!("expected occupied"),
        };
        assert_eq!(v, 1);
        assert_eq!(set.first(), Some(&2));
    }

    #[test]
    fn occupied_entry_remove_last_element() {
        let mut set = make_set(&[1, 2, 3]);
        let v = match set.entry(3) {
            Entry::Occupied(e) => e.remove(),
            Entry::Vacant(_) => panic!("expected occupied"),
        };
        assert_eq!(v, 3);
        assert_eq!(set.last(), Some(&2));
    }

    #[test]
    fn occupied_entry_remove_custom_comparator() {
        let mut set: SkipSet<i32, 16, _> =
            SkipSet::with_comparator(FnComparator(|a: &i32, b: &i32| b.cmp(a)));
        set.insert(3);
        set.insert(2);
        set.insert(1);
        let v = match set.entry(2) {
            Entry::Occupied(e) => e.remove(),
            Entry::Vacant(_) => panic!("expected occupied"),
        };
        assert_eq!(v, 2);
        assert_eq!(set.len(), 2);
        assert!(!set.contains(&2));
    }

    // MARK: Debug

    #[test]
    fn debug_vacant_entry() {
        let mut set = SkipSet::<i32>::new();
        if let Entry::Vacant(e) = set.entry(5) {
            let s = format!("{e:?}");
            assert!(s.contains("VacantEntry"));
            assert!(s.contains('5'));
        } else {
            panic!("expected vacant");
        }
    }

    #[test]
    fn debug_occupied_entry() {
        let mut set = make_set(&[5]);
        if let Entry::Occupied(e) = set.entry(5) {
            let s = format!("{e:?}");
            assert!(s.contains("OccupiedEntry"));
            assert!(s.contains('5'));
        } else {
            panic!("expected occupied");
        }
    }

    #[test]
    fn debug_entry_vacant() {
        let mut set = SkipSet::<i32>::new();
        let s = format!("{:?}", set.entry(5));
        assert!(s.contains("VacantEntry"));
    }

    #[test]
    fn debug_entry_occupied() {
        let mut set = make_set(&[5]);
        let s = format!("{:?}", set.entry(5));
        assert!(s.contains("OccupiedEntry"));
    }

    // MARK: comparator contradiction

    std::thread_local! {
        /// When set, [`flipping_cmp`] calls a stored `5` less than a probe `5`.
        static FLIPPED: core::cell::Cell<bool> = const { core::cell::Cell::new(false) };
    }

    /// Integer order, except that a flipped comparator answers `Less` for
    /// `(5, 5)`.  A lookup started before the flip finds `5`; one started
    /// after walks past it.
    #[expect(
        clippy::trivially_copy_pass_by_ref,
        reason = "FnComparator passes both operands by reference"
    )]
    fn flipping_cmp(a: &i32, b: &i32) -> core::cmp::Ordering {
        if FLIPPED.with(core::cell::Cell::get) && *a == 5 && *b == 5 {
            core::cmp::Ordering::Less
        } else {
            a.cmp(b)
        }
    }

    type FlippingSet = SkipSet<i32, 16, FnComparator<fn(&i32, &i32) -> core::cmp::Ordering>>;
    type FlippingEntry<'a> =
        super::OccupiedEntry<'a, i32, 16, FnComparator<fn(&i32, &i32) -> core::cmp::Ordering>>;

    /// Finds `5` through [`SkipSet::entry`], flips the comparator, then runs
    /// `op` on the occupied entry.  `op` must panic with the total-order
    /// message and leave the set intact.
    fn assert_flipped_entry_panics(op: impl FnOnce(FlippingEntry<'_>) -> i32) {
        use core::panic::AssertUnwindSafe;
        use std::panic::catch_unwind;

        use crate::test_util::TOTAL_ORDER_PANIC;

        FLIPPED.with(|f| f.set(false));
        let mut set = FlippingSet::with_comparator(FnComparator(flipping_cmp));
        set.extend(0..10);

        let result = catch_unwind(AssertUnwindSafe(|| {
            let Entry::Occupied(entry) = set.entry(5) else {
                panic!("5 must be found before the flip");
            };
            FLIPPED.with(|f| f.set(true));
            op(entry)
        }));
        FLIPPED.with(|f| f.set(false));

        let payload = result.expect_err("a lookup that loses the element must panic");
        assert_eq!(payload.downcast_ref::<&str>(), Some(&TOTAL_ORDER_PANIC));
        set.assert_well_formed();
        assert_eq!(
            set.iter().copied().collect::<Vec<_>>(),
            (0..10).collect::<Vec<_>>()
        );
    }

    /// Finds `5` through [`SkipSet::entry`], flips the comparator, then runs
    /// `op` on the occupied entry.  `op` must still see the element the entry
    /// found, since reading it does not consult the comparator.
    fn assert_flipped_entry_reads(op: impl FnOnce(FlippingEntry<'_>) -> i32) {
        FLIPPED.with(|f| f.set(false));
        let mut set = FlippingSet::with_comparator(FnComparator(flipping_cmp));
        set.extend(0..10);

        let Entry::Occupied(entry) = set.entry(5) else {
            panic!("5 must be found before the flip");
        };
        FLIPPED.with(|f| f.set(true));
        let read = op(entry);
        FLIPPED.with(|f| f.set(false));

        assert_eq!(read, 5);
        set.assert_well_formed();
    }

    #[test]
    fn occupied_get_reads_found_element_after_flip() {
        assert_flipped_entry_reads(|entry| *entry.get());
    }

    #[test]
    fn occupied_into_ref_reads_found_element_after_flip() {
        assert_flipped_entry_reads(|entry| *entry.into_ref());
    }

    #[test]
    #[expect(
        clippy::redundant_closure_for_method_calls,
        reason = "a method path fixes one lifetime; the helper needs any lifetime"
    )]
    fn occupied_remove_panics_when_element_vanishes() {
        assert_flipped_entry_panics(|entry| entry.remove());
    }
}
