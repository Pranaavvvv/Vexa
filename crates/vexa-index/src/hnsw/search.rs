//! Search: greedy descent, beam search per layer, filtered traversal, pooled scratch space.

use super::graph::GraphLinks;
use std::cell::RefCell;
use std::cmp::Reverse;
use std::collections::BinaryHeap;
use vexa_core::{Distance, Neighbor, VectorView, simd};

/// Work counters for one search, reported in query stats.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct SearchStats {
    /// Distance evaluations.
    pub distance_computations: u64,
    /// Distinct nodes visited (marked in the visited set).
    pub nodes_visited: u64,
}

impl SearchStats {
    /// Adds another search's counters.
    pub fn add(&mut self, o: SearchStats) {
        self.distance_computations += o.distance_computations;
        self.nodes_visited += o.nodes_visited;
    }
}

/// Visited set as an epoch-stamped array: "clearing" is incrementing the epoch, so a query
/// costs no allocation and no memset. The array is reset only when the epoch wraps.
#[derive(Debug, Default)]
struct Visited {
    marks: Vec<u32>,
    epoch: u32,
}

impl Visited {
    fn reset(&mut self, n: usize) {
        if self.marks.len() < n {
            self.marks.resize(n, 0);
        }
        self.epoch = self.epoch.wrapping_add(1);
        if self.epoch == 0 {
            self.marks.fill(0);
            self.epoch = 1;
        }
    }

    /// Marks `id`; returns false if it was already marked this epoch.
    #[inline]
    fn insert(&mut self, id: u32) -> bool {
        let m = &mut self.marks[id as usize];
        if *m == self.epoch {
            false
        } else {
            *m = self.epoch;
            true
        }
    }
}

/// Per-thread reusable buffers.
#[derive(Debug, Default)]
struct Scratch {
    visited: Visited,
    candidates: BinaryHeap<Reverse<Neighbor>>,
    results: BinaryHeap<Neighbor>,
}

thread_local! {
    static SCRATCH: RefCell<Scratch> = RefCell::new(Scratch::default());
}

/// Beam search on one layer from `entry` points. Returns up to `ef` results sorted ascending.
///
/// Nodes rejected by `filter` are still expanded (they keep the graph connected) but are never
/// added to the results. With a filter the result heap may stay below `ef` for a long time, which
/// widens the search: that is the intended cost of selective filters and why the planner (M5)
/// switches to an exact scan when few rows match.
#[allow(clippy::too_many_arguments)]
pub(super) fn search_layer<G, V>(
    g: &G,
    vectors: &V,
    dist: &Distance,
    q: &[f32],
    entry: &[Neighbor],
    ef: usize,
    level: usize,
    filter: Option<&dyn Fn(u32) -> bool>,
    stats: &mut SearchStats,
) -> Vec<Neighbor>
where
    G: GraphLinks + ?Sized,
    V: VectorView + ?Sized,
{
    SCRATCH.with_borrow_mut(|s| {
        let Scratch {
            visited,
            candidates,
            results,
        } = s;
        visited.reset(g.node_count());
        candidates.clear();
        results.clear();
        let ef = ef.max(1);
        let accept = |id: u32| filter.is_none_or(|f| f(id));

        for &e in entry {
            if visited.insert(e.id) {
                stats.nodes_visited += 1;
                candidates.push(Reverse(e));
                if accept(e.id) {
                    results.push(e);
                    if results.len() > ef {
                        results.pop();
                    }
                }
            }
        }

        while let Some(Reverse(c)) = candidates.pop() {
            if results.len() >= ef && results.peek().is_some_and(|w| c.dist > w.dist) {
                break;
            }
            let ns = g.neighbors(c.id, level);
            for (i, &e) in ns.iter().enumerate() {
                if let Some(&next) = ns.get(i + 1) {
                    simd::prefetch(vectors.row(next));
                }
                if !visited.insert(e) {
                    continue;
                }
                stats.nodes_visited += 1;
                let d = dist.eval(q, vectors.row(e));
                stats.distance_computations += 1;
                let n = Neighbor::new(e, d);
                if results.len() < ef || results.peek().is_some_and(|w| n.dist < w.dist) {
                    candidates.push(Reverse(n));
                    if accept(e) {
                        results.push(n);
                        if results.len() > ef {
                            results.pop();
                        }
                    }
                }
            }
        }
        let mut out: Vec<Neighbor> = results.drain().collect();
        out.sort_unstable();
        out
    })
}

/// Greedy walk on `level` (beam width 1) from `start`: moves to the closest neighbor until no
/// neighbor is closer.
pub(super) fn greedy<G, V>(
    g: &G,
    vectors: &V,
    dist: &Distance,
    q: &[f32],
    mut cur: Neighbor,
    level: usize,
    stats: &mut SearchStats,
) -> Neighbor
where
    G: GraphLinks + ?Sized,
    V: VectorView + ?Sized,
{
    loop {
        let mut changed = false;
        for &e in g.neighbors(cur.id, level) {
            let d = dist.eval(q, vectors.row(e));
            stats.distance_computations += 1;
            let n = Neighbor::new(e, d);
            if n < cur {
                cur = n;
                changed = true;
            }
        }
        if !changed {
            return cur;
        }
    }
}

/// k-NN search: greedy descent to layer 1, then a beam of `max(ef, k)` on layer 0.
///
/// `q` must be prepared for the metric. `filter` (for example "not deleted and matches the
/// payload filter") restricts results without restricting traversal.
pub fn search<G, V>(
    g: &G,
    vectors: &V,
    dist: &Distance,
    q: &[f32],
    k: usize,
    ef: usize,
    filter: Option<&dyn Fn(u32) -> bool>,
) -> (Vec<Neighbor>, SearchStats)
where
    G: GraphLinks + ?Sized,
    V: VectorView + ?Sized,
{
    let mut stats = SearchStats::default();
    let Some(ep) = g.entry_point() else {
        return (Vec::new(), stats);
    };
    if k == 0 {
        return (Vec::new(), stats);
    }
    let mut cur = Neighbor::new(ep, dist.eval(q, vectors.row(ep)));
    stats.distance_computations += 1;
    for level in (1..=g.max_level()).rev() {
        cur = greedy(g, vectors, dist, q, cur, level, &mut stats);
    }
    let mut res = search_layer(
        g,
        vectors,
        dist,
        q,
        &[cur],
        ef.max(k),
        0,
        filter,
        &mut stats,
    );
    res.truncate(k);
    (res, stats)
}

/// Exposes [`search_layer`] on layer 0 for white-box tests in other crates.
#[doc(hidden)]
pub fn search_layer_for_tests<G, V>(
    g: &G,
    vectors: &V,
    dist: &Distance,
    q: &[f32],
    entry: u32,
    ef: usize,
) -> Vec<Neighbor>
where
    G: GraphLinks + ?Sized,
    V: VectorView + ?Sized,
{
    let mut st = SearchStats::default();
    let e = Neighbor::new(entry, dist.eval(q, vectors.row(entry)));
    search_layer(g, vectors, dist, q, &[e], ef, 0, None, &mut st)
}
