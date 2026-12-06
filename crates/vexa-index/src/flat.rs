//! Exact top-k search by scanning every row.
//!
//! Used for the growing segment, as the ground-truth reference in tests and benchmarks, for small
//! collections, and by the filter planner when few rows match.

use rayon::prelude::*;
use vexa_core::{AlignedVectors, Distance, Metric, Neighbor, Result, TopK, VectorView};

/// Row count above which [`exact_top_k`] splits the scan across the rayon pool.
pub const PARALLEL_THRESHOLD: usize = 32_768;

/// Minimum rows per rayon task, so tasks are large enough to amortize scheduling.
const PARALLEL_MIN_LEN: usize = 4_096;

/// Exact top-k of `query` over every row of `vectors` that passes `filter`.
///
/// `query` must already be prepared for the metric. Scans of at least [`PARALLEL_THRESHOLD`]
/// rows run in parallel; results are identical either way (ties break by id).
pub fn exact_top_k<V: VectorView + ?Sized>(
    dist: &Distance,
    vectors: &V,
    query: &[f32],
    k: usize,
    filter: Option<&(dyn Fn(u32) -> bool + Sync)>,
) -> Vec<Neighbor> {
    let n = vectors.len() as u32;
    let scan = |mut top: TopK, id: u32| {
        if filter.is_none_or(|f| f(id)) {
            let d = dist.eval(query, vectors.row(id));
            top.push(Neighbor::new(id, d));
        }
        top
    };
    if vectors.len() >= PARALLEL_THRESHOLD {
        (0..n)
            .into_par_iter()
            .with_min_len(PARALLEL_MIN_LEN)
            .fold(|| TopK::new(k), scan)
            .reduce(
                || TopK::new(k),
                |mut a, b| {
                    a.merge(b);
                    a
                },
            )
            .into_sorted_vec()
    } else {
        (0..n).fold(TopK::new(k), scan).into_sorted_vec()
    }
}

/// Exact top-k of `query` over an explicit list of row ids (the planner's "few matches" path).
pub fn exact_top_k_ids<V: VectorView + ?Sized>(
    dist: &Distance,
    vectors: &V,
    query: &[f32],
    k: usize,
    ids: impl IntoIterator<Item = u32>,
) -> Vec<Neighbor> {
    let mut top = TopK::new(k);
    for id in ids {
        top.push(Neighbor::new(id, dist.eval(query, vectors.row(id))));
    }
    top.into_sorted_vec()
}

/// A brute-force index owning its rows.
#[derive(Debug, Clone)]
pub struct FlatIndex {
    dist: Distance,
    vectors: AlignedVectors,
}

impl FlatIndex {
    /// Empty index using the best kernels for this CPU.
    pub fn new(dim: usize, metric: Metric) -> FlatIndex {
        FlatIndex::with_distance(dim, Distance::new(metric))
    }

    /// Empty index with an explicit distance (kernel choice).
    pub fn with_distance(dim: usize, dist: Distance) -> FlatIndex {
        FlatIndex {
            dist,
            vectors: AlignedVectors::new(dim),
        }
    }

    /// Builds an index from row-major data, preparing each row for the metric.
    pub fn from_rows(dim: usize, metric: Metric, data: &[f32]) -> Result<FlatIndex> {
        let mut idx = FlatIndex::new(dim, metric);
        for row in data.chunks(dim) {
            idx.add(row)?;
        }
        Ok(idx)
    }

    /// Validates, prepares and appends a vector; returns its internal id.
    pub fn add(&mut self, v: &[f32]) -> Result<u32> {
        let prepared = self.dist.metric().prepare(v, self.vectors.dim())?;
        self.vectors.push(&prepared)
    }

    /// Number of vectors.
    pub fn len(&self) -> usize {
        self.vectors.len()
    }

    /// True when empty.
    pub fn is_empty(&self) -> bool {
        self.vectors.is_empty()
    }

    /// The distance in use.
    pub fn distance(&self) -> &Distance {
        &self.dist
    }

    /// The stored (prepared) rows.
    pub fn vectors(&self) -> &AlignedVectors {
        &self.vectors
    }

    /// Exact top-k for a raw (unprepared) query.
    pub fn search(&self, query: &[f32], k: usize) -> Result<Vec<Neighbor>> {
        let q = self.dist.metric().prepare(query, self.vectors.dim())?;
        Ok(exact_top_k(&self.dist, &self.vectors, &q, k, None))
    }

    /// Exact top-k among ids accepted by `filter`.
    pub fn search_filtered(
        &self,
        query: &[f32],
        k: usize,
        filter: &(dyn Fn(u32) -> bool + Sync),
    ) -> Result<Vec<Neighbor>> {
        let q = self.dist.metric().prepare(query, self.vectors.dim())?;
        Ok(exact_top_k(&self.dist, &self.vectors, &q, k, Some(filter)))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use vexa_core::{simd, synth};

    /// Brute force with f64 accumulation and a full sort: an independent reference.
    fn naive(data: &[f32], dim: usize, q: &[f32], k: usize) -> Vec<u32> {
        let mut all: Vec<(f64, u32)> = data
            .chunks(dim)
            .enumerate()
            .map(|(i, r)| {
                let d = r
                    .iter()
                    .zip(q)
                    .map(|(a, b)| (f64::from(*a) - f64::from(*b)).powi(2));
                (d.sum(), i as u32)
            })
            .collect();
        all.sort_by(|a, b| a.0.total_cmp(&b.0).then(a.1.cmp(&b.1)));
        all.into_iter().take(k).map(|x| x.1).collect()
    }

    #[test]
    fn matches_naive_reference() {
        let dim = 24;
        let data = synth::uniform(2_000, dim, 5);
        let queries = synth::uniform(20, dim, 6);
        let idx = FlatIndex::from_rows(dim, Metric::L2, &data).unwrap();
        for q in queries.chunks(dim) {
            let got: Vec<u32> = idx.search(q, 10).unwrap().iter().map(|n| n.id).collect();
            assert_eq!(got, naive(&data, dim, q, 10));
        }
    }

    #[test]
    fn parallel_and_sequential_agree_exactly() {
        let dim = 16;
        let n = PARALLEL_THRESHOLD + 1_000;
        let data = synth::clustered(n, dim, 20, 0.05, 9);
        let idx = FlatIndex::from_rows(dim, Metric::L2, &data).unwrap();
        let q = &synth::uniform(1, dim, 10);
        let par = exact_top_k(idx.distance(), idx.vectors(), q, 50, None);
        let seq = exact_top_k_ids(idx.distance(), idx.vectors(), q, 50, 0..n as u32);
        assert_eq!(par, seq);
    }

    #[test]
    fn all_kernels_give_same_ids() {
        let dim = 100;
        let data = synth::uniform(1_000, dim, 1);
        let q = &synth::uniform(1, dim, 2);
        let mut results = Vec::new();
        for k in simd::available() {
            let mut idx = FlatIndex::with_distance(dim, Distance::with_kernels(Metric::L2, k));
            for r in data.chunks(dim) {
                idx.add(r).unwrap();
            }
            let ids: Vec<u32> = idx.search(q, 10).unwrap().iter().map(|n| n.id).collect();
            results.push(ids);
        }
        assert!(results.windows(2).all(|w| w[0] == w[1]));
    }

    #[test]
    fn filter_k_edge_cases_and_metrics() {
        let dim = 8;
        let data = synth::uniform(500, dim, 3);
        let q = &data[..dim];
        for m in [Metric::L2, Metric::Cosine, Metric::Dot] {
            let idx = FlatIndex::from_rows(dim, m, &data).unwrap();
            let even = idx.search_filtered(q, 5, &|id| id % 2 == 0).unwrap();
            assert_eq!(even.len(), 5);
            assert!(even.iter().all(|n| n.id % 2 == 0));
            assert!(idx.search(q, 0).unwrap().is_empty());
            assert_eq!(idx.search(q, 10_000).unwrap().len(), 500);
            assert!(idx.search_filtered(q, 5, &|_| false).unwrap().is_empty());
            if m != Metric::Dot {
                assert_eq!(
                    idx.search(q, 1).unwrap()[0].id,
                    0,
                    "{m}: a vector is its own NN"
                );
            }
            let r = idx.search(q, 50).unwrap();
            assert!(r.windows(2).all(|w| w[0] <= w[1]), "sorted ascending");
        }
        let idx = FlatIndex::new(dim, Metric::L2);
        assert!(idx.search(q, 3).unwrap().is_empty());
        assert!(idx.search(&[1.0], 3).is_err());
    }
}
