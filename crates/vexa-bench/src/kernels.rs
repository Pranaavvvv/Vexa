//! Kernel micro-benchmark: nanoseconds per distance call for every kernel set at common
//! embedding dimensions, and the speedup over the scalar reference.
//!
//! Method: one query against a pool of rows. A small *hot* pool stays in L1/L2 and measures pure
//! compute; a 16 MiB *cold* pool exceeds L2 and measures the streaming case of a flat scan.
//! Kernel sets are interleaved within every round of timed passes; the median is reported.

use serde::Serialize;
use std::hint::black_box;
use std::time::Instant;
use vexa_core::simd::{self, KernelFn, Kernels};
use vexa_core::{AlignedVectors, VectorView, synth};

/// One measured cell.
#[derive(Debug, Clone, Serialize)]
pub struct KernelResult {
    /// `dot` or `l2_sq`.
    pub op: String,
    /// Kernel set name.
    pub kernels: String,
    /// Vector dimension.
    pub dim: usize,
    /// `hot` (rows stay in L1/L2: pure compute) or `cold` (16 MiB pool: streaming from L3/RAM).
    pub pool: String,
    /// Rows in the pool.
    pub pool_rows: usize,
    /// Median nanoseconds per call.
    pub ns_per_call: f64,
    /// Scalar time divided by this time (same op, dim, pool).
    pub speedup_vs_scalar: f64,
}

/// Parameters for [`run`].
#[derive(Debug, Clone, Serialize)]
pub struct KernelParams {
    /// Dimensions measured.
    pub dims: Vec<usize>,
    /// Bytes of row data in the cold pool.
    pub cold_pool_bytes: usize,
    /// Rows in the hot pool.
    pub hot_pool_rows: usize,
    /// Minimum floats processed per timed pass (the hot pool is rescanned to reach it).
    pub floats_per_pass: usize,
    /// Timed passes per cell; kernel sets are interleaved within each pass round so that clock
    /// and scheduling drift affects all of them equally. The median is reported.
    pub reps: usize,
}

impl Default for KernelParams {
    fn default() -> Self {
        KernelParams {
            dims: vec![96, 128, 384, 768, 1536],
            cold_pool_bytes: 16 << 20,
            hot_pool_rows: 32,
            floats_per_pass: 4 << 20,
            reps: 31,
        }
    }
}

fn time_pass(f: KernelFn, q: &[f32], rows: &AlignedVectors, repeats: usize) -> f64 {
    let n = rows.len() as u32;
    let start = Instant::now();
    let mut acc = 0.0f32;
    for _ in 0..repeats {
        for i in 0..n {
            acc += f(black_box(q), black_box(rows.row(i)));
        }
    }
    black_box(acc);
    start.elapsed().as_nanos() as f64 / (f64::from(n) * repeats as f64)
}

fn median(mut v: Vec<f64>) -> f64 {
    v.sort_by(f64::total_cmp);
    v[v.len() / 2]
}

/// Runs the benchmark and returns one result per (op, kernel set, dim, pool).
pub fn run(p: &KernelParams) -> Vec<KernelResult> {
    let sets = simd::available();
    let mut out = Vec::new();
    for &dim in &p.dims {
        let q = synth::uniform(1, dim, 2);
        let cold_rows = (p.cold_pool_bytes / (dim * 4)).max(64);
        for (pool, n_rows) in [("hot", p.hot_pool_rows), ("cold", cold_rows)] {
            let rows =
                AlignedVectors::from_rows(dim, &synth::uniform(n_rows, dim, 1)).expect("rows");
            let repeats = (p.floats_per_pass / (n_rows * dim)).max(1);
            for op in ["dot", "l2_sq"] {
                let pick = |k: &Kernels| if op == "dot" { k.dot } else { k.l2_sq };
                let mut samples = vec![Vec::with_capacity(p.reps); sets.len()];
                for k in &sets {
                    time_pass(pick(k), &q, &rows, repeats); // warm-up
                }
                for _ in 0..p.reps {
                    for (s, k) in samples.iter_mut().zip(&sets) {
                        s.push(time_pass(pick(k), &q, &rows, repeats));
                    }
                }
                let times: Vec<f64> = samples.into_iter().map(median).collect();
                for (k, t) in sets.iter().zip(&times) {
                    out.push(KernelResult {
                        op: op.into(),
                        kernels: k.name.into(),
                        dim,
                        pool: pool.into(),
                        pool_rows: n_rows,
                        ns_per_call: *t,
                        speedup_vs_scalar: times[0] / t,
                    });
                }
            }
        }
    }
    out
}
