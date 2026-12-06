//! A fixed-size bitset over a segment's rows.

/// Set of row numbers in `0..rows`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct RowSet {
    words: Vec<u64>,
    rows: usize,
}

impl RowSet {
    /// No rows.
    pub fn empty(rows: usize) -> RowSet {
        RowSet {
            words: vec![0; rows.div_ceil(64)],
            rows,
        }
    }

    /// All rows.
    pub fn full(rows: usize) -> RowSet {
        let mut s = RowSet {
            words: vec![u64::MAX; rows.div_ceil(64)],
            rows,
        };
        s.clear_tail();
        s
    }

    fn clear_tail(&mut self) {
        if !self.rows.is_multiple_of(64)
            && let Some(w) = self.words.last_mut()
        {
            *w &= (1u64 << (self.rows % 64)) - 1;
        }
    }

    /// Adds a row.
    #[inline]
    pub fn insert(&mut self, row: u32) {
        let r = row as usize;
        self.words[r / 64] |= 1 << (r % 64);
    }

    /// Whether a row is in the set.
    #[inline]
    pub fn contains(&self, row: u32) -> bool {
        let r = row as usize;
        self.words[r / 64] >> (r % 64) & 1 == 1
    }

    /// Number of rows in the set.
    pub fn count(&self) -> usize {
        self.words.iter().map(|w| w.count_ones() as usize).sum()
    }

    /// Size of the universe.
    pub fn rows(&self) -> usize {
        self.rows
    }

    /// Intersection in place.
    pub fn and(&mut self, other: &RowSet) {
        for (a, b) in self.words.iter_mut().zip(&other.words) {
            *a &= b;
        }
    }

    /// Union in place.
    pub fn or(&mut self, other: &RowSet) {
        for (a, b) in self.words.iter_mut().zip(&other.words) {
            *a |= b;
        }
    }

    /// Complement in place.
    pub fn not(&mut self) {
        for w in &mut self.words {
            *w = !*w;
        }
        self.clear_tail();
    }

    /// Rows in increasing order.
    pub fn iter(&self) -> impl Iterator<Item = u32> + '_ {
        self.words.iter().enumerate().flat_map(|(i, &w)| {
            let mut w = w;
            std::iter::from_fn(move || {
                if w == 0 {
                    return None;
                }
                let b = w.trailing_zeros();
                w &= w - 1;
                Some((i * 64) as u32 + b)
            })
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn set_operations() {
        let mut a = RowSet::empty(130);
        for r in [0, 5, 64, 129] {
            a.insert(r);
        }
        assert_eq!(a.iter().collect::<Vec<_>>(), vec![0, 5, 64, 129]);
        let mut b = RowSet::full(130);
        assert_eq!(b.count(), 130);
        b.and(&a);
        assert_eq!(b, a);
        b.not();
        assert_eq!(b.count(), 126);
        assert!(!b.contains(129) && b.contains(128));
        b.or(&a);
        assert_eq!(b, RowSet::full(130));
        assert_eq!(RowSet::full(0).count(), 0);
    }
}
