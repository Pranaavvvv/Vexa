//! Sequential, deterministic construction.

use super::graph::{HnswGraph, MAX_LEVEL};
use super::params::HnswParams;
use super::search::{SearchStats, greedy, search_layer};
use vexa_core::rng::SeededRng;
use vexa_core::{Distance, Neighbor, VectorView};

impl HnswGraph {
    /// Builds a graph over every row of `vectors` (rows must be prepared for the metric).
    ///
    /// Deterministic: the same rows, parameters and seed give the same graph on every platform.
    pub fn build<V: VectorView + ?Sized>(
        vectors: &V,
        dist: &Distance,
        params: HnswParams,
    ) -> HnswGraph {
        let n = vectors.len();
        let mut rng = SeededRng::new(params.seed);
        let mut g = HnswGraph::new(params);
        // Levels are drawn in id order (independent of insertion order) so they depend only on
        // the seed. Nodes are created up front; insertion then links them one by one.
        let ml = params.level_multiplier();
        for _ in 0..n {
            let u = 1.0 - rng.next_f64(); // (0, 1]
            let level = ((-u.ln()) * ml).floor().min(MAX_LEVEL as f64) as usize;
            g.add_node(level);
        }
        let mut order: Vec<u32> = (0..n as u32).collect();
        if params.shuffle_insert {
            rng.shuffle(&mut order);
        }
        let mut stats = SearchStats::default();
        for id in order {
            g.link(vectors, dist, id, &mut stats);
        }
        g
    }

    /// Links an already created node into the graph (the paper's INSERT).
    fn link<V: VectorView + ?Sized>(
        &mut self,
        vectors: &V,
        dist: &Distance,
        id: u32,
        stats: &mut SearchStats,
    ) {
        let level = usize::from(self.levels[id as usize]);
        let Some(ep) = self.entry else {
            self.entry = Some(id);
            self.max_level = level;
            return;
        };
        let q = vectors.row(id);
        let mut cur = Neighbor::new(ep, dist.eval(q, vectors.row(ep)));
        for l in (level + 1..=self.max_level).rev() {
            cur = greedy(self, vectors, dist, q, cur, l, stats);
        }
        let mut entry = vec![cur];
        for l in (0..=level.min(self.max_level)).rev() {
            let found = search_layer(
                self,
                vectors,
                dist,
                q,
                &entry,
                self.params.ef_construction,
                l,
                None,
                stats,
            );
            let mut candidates = if self.params.extend_candidates {
                self.extend(vectors, dist, q, &found, l)
            } else {
                found.clone()
            };
            candidates.retain(|n| n.id != id);
            let selected =
                select_neighbors(vectors, dist, &candidates, self.params.m, &self.params);
            let ids: Vec<u32> = selected.iter().map(|n| n.id).collect();
            self.set_neighbors(id, l, &ids);
            for nb in selected {
                self.add_link(vectors, dist, nb.id, id, nb.distance(), l);
            }
            entry = found;
        }
        if level > self.max_level {
            self.entry = Some(id);
            self.max_level = level;
        }
    }

    /// Adds `new` to `node`'s list on `level`, shrinking with the heuristic if over the cap.
    fn add_link<V: VectorView + ?Sized>(
        &mut self,
        vectors: &V,
        dist: &Distance,
        node: u32,
        new: u32,
        d_new: f32,
        level: usize,
    ) {
        use super::graph::GraphLinks;
        let cap = self.params.cap(level);
        let current = self.neighbors(node, level);
        if current.contains(&new) {
            return;
        }
        if current.len() < cap {
            let mut ns = current.to_vec();
            ns.push(new);
            self.set_neighbors(node, level, &ns);
            return;
        }
        let base = vectors.row(node);
        let mut cands: Vec<Neighbor> = current
            .iter()
            .map(|&x| Neighbor::new(x, dist.eval(base, vectors.row(x))))
            .collect();
        cands.push(Neighbor::new(new, d_new));
        cands.sort_unstable();
        let kept = select_neighbors(vectors, dist, &cands, cap, &self.params);
        let ids: Vec<u32> = kept.iter().map(|n| n.id).collect();
        self.set_neighbors(node, level, &ids);
    }

    /// Candidates plus their neighbors on `level` (paper's `extendCandidates`), sorted.
    fn extend<V: VectorView + ?Sized>(
        &self,
        vectors: &V,
        dist: &Distance,
        q: &[f32],
        found: &[Neighbor],
        level: usize,
    ) -> Vec<Neighbor> {
        use super::graph::GraphLinks;
        let mut seen: std::collections::HashSet<u32> = found.iter().map(|n| n.id).collect();
        let mut out = found.to_vec();
        for c in found {
            for &e in self.neighbors(c.id, level) {
                if seen.insert(e) {
                    out.push(Neighbor::new(e, dist.eval(q, vectors.row(e))));
                }
            }
        }
        out.sort_unstable();
        out
    }
}

/// The paper's SELECT-NEIGHBORS-HEURISTIC.
///
/// `candidates` are sorted by distance to the base node. A candidate is kept only if it is closer
/// to the base than to every already kept neighbor; this spreads links across directions instead
/// of spending them all inside one dense cluster, which is what keeps clustered data navigable.
pub(super) fn select_neighbors<V: VectorView + ?Sized>(
    vectors: &V,
    dist: &Distance,
    candidates: &[Neighbor],
    m: usize,
    params: &HnswParams,
) -> Vec<Neighbor> {
    let mut kept: Vec<Neighbor> = Vec::with_capacity(m);
    let mut pruned: Vec<Neighbor> = Vec::new();
    for &c in candidates {
        if kept.len() >= m {
            break;
        }
        let cv = vectors.row(c.id);
        let good = kept
            .iter()
            .all(|r| dist.eval(cv, vectors.row(r.id)) > c.distance());
        if good {
            kept.push(c);
        } else if params.keep_pruned {
            pruned.push(c);
        }
    }
    if params.keep_pruned {
        for c in pruned {
            if kept.len() >= m {
                break;
            }
            kept.push(c);
        }
    }
    kept
}
