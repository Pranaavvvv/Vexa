//! Total ordering for distances, the [`Neighbor`] result type, and the bounded [`TopK`] heap.
//!
//! `f32` is only partially ordered. Distances use [`f32::total_cmp`] through [`OrdF32`] so heaps
//! never panic or misorder. NaN never reaches them in practice: vectors are validated at insert
//! and query time (D007).

use std::cmp::Ordering;
use std::collections::BinaryHeap;

/// `f32` with the IEEE 754 total order.
#[derive(Debug, Clone, Copy, Default)]
pub struct OrdF32(pub f32);

impl PartialEq for OrdF32 {
    fn eq(&self, other: &Self) -> bool {
        self.cmp(other) == Ordering::Equal
    }
}
impl Eq for OrdF32 {}
impl PartialOrd for OrdF32 {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}
impl Ord for OrdF32 {
    fn cmp(&self, other: &Self) -> Ordering {
        self.0.total_cmp(&other.0)
    }
}

/// A candidate result: internal id and distance. Ordered by distance, then id, so ties break
/// deterministically.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
pub struct Neighbor {
    /// Distance to the query (smaller is closer).
    pub dist: OrdF32,
    /// Internal (dense) id.
    pub id: u32,
}

impl Neighbor {
    /// Creates a neighbor.
    #[inline]
    pub fn new(id: u32, dist: f32) -> Neighbor {
        Neighbor {
            dist: OrdF32(dist),
            id,
        }
    }

    /// The distance as a plain `f32`.
    #[inline]
    pub fn distance(&self) -> f32 {
        self.dist.0
    }
}

/// Keeps the `k` closest neighbors seen so far (a bounded max-heap on distance).
#[derive(Debug, Clone)]
pub struct TopK {
    k: usize,
    heap: BinaryHeap<Neighbor>,
}

impl TopK {
    /// An empty collector for `k` results.
    pub fn new(k: usize) -> TopK {
        TopK {
            k,
            heap: BinaryHeap::with_capacity(k.saturating_add(1).min(1 << 16)),
        }
    }

    /// Capacity `k`.
    pub fn k(&self) -> usize {
        self.k
    }

    /// Number of results held.
    pub fn len(&self) -> usize {
        self.heap.len()
    }

    /// True when no result is held.
    pub fn is_empty(&self) -> bool {
        self.heap.is_empty()
    }

    /// True when `k` results are held.
    pub fn is_full(&self) -> bool {
        self.heap.len() >= self.k
    }

    /// Distance of the worst held result, if any.
    pub fn worst(&self) -> Option<f32> {
        self.heap.peek().map(Neighbor::distance)
    }

    /// Whether a candidate at `dist` would be kept.
    #[inline]
    pub fn would_accept(&self, dist: f32) -> bool {
        self.k > 0 && (!self.is_full() || self.heap.peek().is_some_and(|w| OrdF32(dist) < w.dist))
    }

    /// Offers a candidate; returns true if it was kept.
    #[inline]
    pub fn push(&mut self, n: Neighbor) -> bool {
        if self.k == 0 {
            return false;
        }
        if self.heap.len() < self.k {
            self.heap.push(n);
            return true;
        }
        match self.heap.peek() {
            Some(w) if n < *w => {
                self.heap.pop();
                self.heap.push(n);
                true
            }
            _ => false,
        }
    }

    /// Merges another collector into this one.
    pub fn merge(&mut self, other: TopK) {
        for n in other.heap {
            self.push(n);
        }
    }

    /// Results sorted from closest to farthest.
    pub fn into_sorted_vec(self) -> Vec<Neighbor> {
        self.heap.into_sorted_vec()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn total_order_handles_signed_zero_and_nan() {
        assert!(OrdF32(-0.0) < OrdF32(0.0));
        assert!(OrdF32(1.0) < OrdF32(f32::NAN));
        assert!(OrdF32(f32::NEG_INFINITY) < OrdF32(-1e30));
    }

    #[test]
    fn topk_keeps_k_smallest_sorted() {
        let mut t = TopK::new(3);
        for (i, d) in [5.0, 1.0, 4.0, 2.0, 3.0, 0.5].iter().enumerate() {
            t.push(Neighbor::new(i as u32, *d));
        }
        let ids: Vec<u32> = t.into_sorted_vec().iter().map(|n| n.id).collect();
        assert_eq!(ids, vec![5, 1, 3]);
    }

    #[test]
    fn topk_zero_and_ties() {
        let mut z = TopK::new(0);
        assert!(!z.push(Neighbor::new(0, 1.0)));
        assert!(!z.would_accept(0.0));
        let mut t = TopK::new(2);
        for id in [7, 3, 9, 1] {
            t.push(Neighbor::new(id, 1.0));
        }
        let ids: Vec<u32> = t.into_sorted_vec().iter().map(|n| n.id).collect();
        assert_eq!(ids, vec![1, 3], "ties break by id");
    }

    #[test]
    fn topk_merge() {
        let mut a = TopK::new(2);
        let mut b = TopK::new(2);
        a.push(Neighbor::new(1, 3.0));
        a.push(Neighbor::new(2, 1.0));
        b.push(Neighbor::new(3, 0.5));
        b.push(Neighbor::new(4, 9.0));
        a.merge(b);
        let ids: Vec<u32> = a.into_sorted_vec().iter().map(|n| n.id).collect();
        assert_eq!(ids, vec![3, 2]);
    }
}
