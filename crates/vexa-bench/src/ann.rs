//! ANN benchmark: build an index over a dataset, then sweep `ef_search` and report recall,
//! throughput and latency percentiles for each value.

use crate::io::Matrix;
use hdrhistogram::Histogram;
use rayon::prelude::*;
use serde::Serialize;
use std::time::Instant;
use vexa_core::{AlignedVectors, Distance, Metric, VectorView};
use vexa_index::flat::exact_top_k;
use vexa_index::hnsw::{HnswGraph, HnswParams, search};
use vexa_index::recall::recall_at_k;

/// A dataset ready for benchmarking.
pub struct Dataset {
    /// Short name recorded in results.
    pub name: String,
    /// Metric.
    pub metric: Metric,
    /// Base vectors (raw, unprepared).
    pub base: Matrix<f32>,
    /// Query vectors (raw).
    pub queries: Matrix<f32>,
    /// Ground-truth neighbor ids per query, if supplied with the dataset.
    pub ground_truth: Option<Vec<Vec<u32>>>,
}

/// Build measurements.
#[derive(Debug, Clone, Serialize)]
pub struct BuildResult {
    /// HNSW `M`.
    pub m: usize,
    /// `ef_construction`.
    pub ef_construction: usize,
    /// Build mode (`sequential` or `parallel`).
    pub mode: String,
    /// Wall-clock build time in seconds (excluding data loading and preparation).
    pub build_seconds: f64,
    /// Adjacency memory in bytes.
    pub graph_bytes: usize,
    /// Vector memory in bytes (aligned rows).
    pub vector_bytes: usize,
}

/// One point of the recall/QPS curve.
#[derive(Debug, Clone, Serialize)]
pub struct SweepPoint {
    /// Beam width.
    pub ef_search: usize,
    /// Neighbors requested.
    pub k: usize,
    /// Mean recall@1.
    pub recall_at_1: f64,
    /// Mean recall@k.
    pub recall_at_k: f64,
    /// Single-thread queries per second.
    pub qps_1t: f64,
    /// Multi-thread queries per second (all CPUs available to the run, rayon).
    pub qps_mt: f64,
    /// Threads used for `qps_mt`.
    pub threads: usize,
    /// Single-thread latency percentiles in microseconds.
    pub p50_us: f64,
    /// 95th percentile.
    pub p95_us: f64,
    /// 99th percentile.
    pub p99_us: f64,
    /// Mean distance computations per query.
    pub mean_distance_computations: f64,
}

/// Prepares rows for the metric (normalizing for cosine).
pub fn prepare_rows(m: &Matrix<f32>, metric: Metric) -> AlignedVectors {
    let mut v = AlignedVectors::with_capacity(m.dim, m.rows());
    for i in 0..m.rows() {
        let row = metric.prepare(m.row(i), m.dim).expect("finite base vector");
        v.push(&row).expect("push");
    }
    v
}

/// Exact ground truth with the flat index, in parallel over queries.
pub fn ground_truth(
    vectors: &AlignedVectors,
    dist: &Distance,
    queries: &[Vec<f32>],
    k: usize,
) -> Vec<Vec<u32>> {
    queries
        .par_iter()
        .map(|q| {
            exact_top_k(dist, vectors, q, k, None)
                .iter()
                .map(|n| n.id)
                .collect()
        })
        .collect()
}

/// Builds an HNSW graph and measures it.
pub fn build(
    vectors: &AlignedVectors,
    dist: &Distance,
    params: HnswParams,
) -> (HnswGraph, BuildResult) {
    let t = Instant::now();
    let g = HnswGraph::build(vectors, dist, params);
    let secs = t.elapsed().as_secs_f64();
    let r = BuildResult {
        m: params.m,
        ef_construction: params.ef_construction,
        mode: "sequential".into(),
        build_seconds: secs,
        graph_bytes: g.memory_bytes(),
        vector_bytes: vectors.memory_bytes(),
    };
    (g, r)
}

/// Sweeps `ef_search` values.
pub fn sweep(
    g: &HnswGraph,
    vectors: &AlignedVectors,
    dist: &Distance,
    queries: &[Vec<f32>],
    truth: &[Vec<u32>],
    k: usize,
    efs: &[usize],
) -> Vec<SweepPoint> {
    let mut out = Vec::new();
    for &ef in efs {
        // warm-up pass
        for q in queries.iter().take(100) {
            std::hint::black_box(search(g, vectors, dist, q, k, ef, None));
        }
        let mut hist = Histogram::<u64>::new(3).expect("histogram");
        let mut results = Vec::with_capacity(queries.len());
        let mut dcs = 0u64;
        let t = Instant::now();
        for q in queries {
            let s = Instant::now();
            let (r, st) = search(g, vectors, dist, q, k, ef, None);
            hist.record(s.elapsed().as_nanos() as u64).expect("record");
            dcs += st.distance_computations;
            results.push(r);
        }
        let qps_1t = queries.len() as f64 / t.elapsed().as_secs_f64();
        let t = Instant::now();
        let n_mt: usize = queries
            .par_iter()
            .map(|q| search(g, vectors, dist, q, k, ef, None).0.len())
            .sum();
        std::hint::black_box(n_mt);
        let qps_mt = queries.len() as f64 / t.elapsed().as_secs_f64();
        let ids: Vec<Vec<u32>> = results
            .iter()
            .map(|r| r.iter().map(|n| n.id).collect())
            .collect();
        let nq = queries.len() as f64;
        let r1 = ids
            .iter()
            .zip(truth)
            .map(|(f, t)| recall_at_k(f, t, 1))
            .sum::<f64>()
            / nq;
        let rk = ids
            .iter()
            .zip(truth)
            .map(|(f, t)| recall_at_k(f, t, k))
            .sum::<f64>()
            / nq;
        out.push(SweepPoint {
            ef_search: ef,
            k,
            recall_at_1: r1,
            recall_at_k: rk,
            qps_1t,
            qps_mt,
            threads: rayon::current_num_threads(),
            p50_us: hist.value_at_quantile(0.50) as f64 / 1e3,
            p95_us: hist.value_at_quantile(0.95) as f64 / 1e3,
            p99_us: hist.value_at_quantile(0.99) as f64 / 1e3,
            mean_distance_computations: dcs as f64 / nq,
        });
    }
    out
}

/// Prepared query rows.
pub fn prepare_queries(m: &Matrix<f32>, metric: Metric) -> Vec<Vec<f32>> {
    (0..m.rows())
        .map(|i| {
            metric
                .prepare(m.row(i), m.dim)
                .expect("finite query")
                .into_owned()
        })
        .collect()
}

/// Validates ground truth ids against the base size.
pub fn check_truth(truth: &[Vec<u32>], vectors: &AlignedVectors) -> bool {
    truth
        .iter()
        .flatten()
        .all(|&id| (id as usize) < vectors.len())
}
