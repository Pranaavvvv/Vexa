//! Filtered-search benchmark: recall, latency and the planner's choices across selectivities,
//! with the filtered field indexed and not indexed.

use hdrhistogram::Histogram;
use serde::Serialize;
use serde_json::json;
use std::collections::BTreeMap;
use std::path::Path;
use std::sync::Arc;
use std::time::Instant;
use vexa_core::{AlignedVectors, Distance, Metric, PointId, rng::SeededRng, synth};
use vexa_engine::planner::Strategy;
use vexa_engine::{CollectionConfig, Database, DbOptions, Filter, IndexKind, Point, SearchRequest};
use vexa_index::flat::exact_top_k_ids;
use vexa_storage::RealFs;

/// Benchmark parameters.
#[derive(Debug, Clone, Serialize)]
pub struct FilteredParams {
    /// Points.
    pub n: usize,
    /// Dimension.
    pub dim: usize,
    /// Queries per filter.
    pub queries: usize,
    /// Results per query.
    pub k: usize,
    /// Beam width requested.
    pub ef: usize,
    /// Rows per sealed segment.
    pub seal_threshold: usize,
    /// Bucket thresholds: filter `field < t` over buckets `0..1000`.
    pub thresholds: Vec<u32>,
}

/// One filter's measurements.
#[derive(Debug, Clone, Serialize)]
pub struct FilteredPoint {
    /// Filter text.
    pub filter: String,
    /// Whether the field is indexed.
    pub indexed: bool,
    /// Fraction of points matching.
    pub selectivity: f64,
    /// Mean recall@k against exact filtered search.
    pub recall_at_k: f64,
    /// Single-thread queries per second.
    pub qps_1t: f64,
    /// Median latency.
    pub p50_us: f64,
    /// 99th percentile latency.
    pub p99_us: f64,
    /// Mean distance evaluations per query.
    pub mean_distance_computations: f64,
    /// Strategy chosen per sealed segment, counted over all queries.
    pub strategies: BTreeMap<String, usize>,
    /// Segment searches that fell back from the graph walk to brute force.
    pub fallbacks: usize,
}

/// Build measurements.
#[derive(Debug, Clone, Serialize)]
pub struct FilteredBuild {
    /// Seconds to insert everything and seal it (including HNSW builds).
    pub load_seconds: f64,
    /// Sealed segments.
    pub segments: usize,
}

/// Deterministic bucket in `0..1000`, independent of the cluster a point was drawn from.
pub fn bucket(i: usize) -> u32 {
    ((i as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15) >> 40) as u32 % 1000
}

fn strategy_name(s: Strategy) -> &'static str {
    match s {
        Strategy::Skip => "skip",
        Strategy::BruteForce => "brute_force",
        Strategy::ExactScan => "exact_scan",
        Strategy::Hnsw { .. } => "hnsw",
        Strategy::FilteredHnsw { .. } => "filtered_hnsw",
    }
}

/// Loads a database in `dir` and measures every filter.
pub fn run(p: &FilteredParams, dir: &Path) -> (FilteredBuild, Vec<FilteredPoint>) {
    let opts = DbOptions {
        seal_threshold: p.seal_threshold,
        ..DbOptions::default()
    };
    let db = Database::open(Arc::new(RealFs), dir, opts).expect("open");
    let mut cfg = CollectionConfig::new(p.dim, Metric::L2);
    cfg.ef_search = p.ef;
    db.create_collection("bench", cfg).expect("create");
    db.create_index("bench", "b", IndexKind::Numeric)
        .expect("index");
    let data = synth::clustered(p.n, p.dim, (p.n / 1000).max(10), 0.1, 1);
    let t = Instant::now();
    for start in (0..p.n).step_by(1000) {
        let end = (start + 1000).min(p.n);
        let pts = (start..end)
            .map(|i| {
                Point::new(i as u64, data[i * p.dim..(i + 1) * p.dim].to_vec())
                    .with_payload(json!({"b": bucket(i), "u": bucket(i)}))
            })
            .collect();
        db.upsert("bench", pts).expect("upsert");
    }
    db.checkpoint().expect("checkpoint");
    let build = FilteredBuild {
        load_seconds: t.elapsed().as_secs_f64(),
        segments: db.collection_info("bench").expect("info").segments,
    };

    let vectors = AlignedVectors::from_rows(p.dim, &data).expect("rows");
    let dist = Distance::new(Metric::L2);
    let mut rng = SeededRng::new(2);
    let queries: Vec<Vec<f32>> = (0..p.queries)
        .map(|_| {
            let i = rng.below(p.n as u64) as usize;
            data[i * p.dim..(i + 1) * p.dim]
                .iter()
                .map(|x| x + 0.05 * rng.gaussian() as f32)
                .collect()
        })
        .collect();

    let mut out = Vec::new();
    // Unfiltered baseline through the same engine path.
    {
        let truth: Vec<Vec<u32>> = queries
            .iter()
            .map(|q| {
                exact_top_k_ids(&dist, &vectors, q, p.k, 0..p.n as u32)
                    .iter()
                    .map(|n| n.id)
                    .collect()
            })
            .collect();
        out.push(measure(&db, p, &queries, &truth, None, false, 1.0));
    }
    for &t in &p.thresholds {
        let rows: Vec<u32> = (0..p.n as u32)
            .filter(|&i| bucket(i as usize) < t)
            .collect();
        let truth: Vec<Vec<u32>> = queries
            .iter()
            .map(|q| {
                exact_top_k_ids(&dist, &vectors, q, p.k, rows.iter().copied())
                    .iter()
                    .map(|n| n.id)
                    .collect()
            })
            .collect();
        for (field, indexed) in [("b", true), ("u", false)] {
            let filter = Filter::parse(&format!("{field} < {t}")).expect("filter");
            let sel = rows.len() as f64 / p.n as f64;
            out.push(measure(
                &db,
                p,
                &queries,
                &truth,
                Some(filter),
                indexed,
                sel,
            ));
        }
    }
    (build, out)
}

fn measure(
    db: &Database,
    p: &FilteredParams,
    queries: &[Vec<f32>],
    truth: &[Vec<u32>],
    filter: Option<Filter>,
    indexed: bool,
    selectivity: f64,
) -> FilteredPoint {
    let request = |q: &[f32]| {
        let mut r = SearchRequest::new(q.to_vec(), p.k);
        r.filter = filter.clone();
        r
    };
    for q in queries.iter().take(20) {
        std::hint::black_box(db.search("bench", &request(q)).expect("search"));
    }
    let mut hist = Histogram::<u64>::new(3).expect("histogram");
    let mut strategies = BTreeMap::new();
    let (mut fallbacks, mut dcs, mut found, mut total) = (0, 0u64, 0usize, 0usize);
    let start = Instant::now();
    for (q, want) in queries.iter().zip(truth) {
        let req = request(q);
        let t0 = Instant::now();
        let (hits, explain) = db.search_explain("bench", &req).expect("search");
        hist.record(t0.elapsed().as_nanos() as u64).expect("record");
        for sp in explain.segments.iter().filter(|s| s.segment.is_some()) {
            *strategies
                .entry(strategy_name(sp.strategy).to_string())
                .or_insert(0) += 1;
            fallbacks += usize::from(sp.fallback);
            dcs += sp.distance_computations;
        }
        total += want.len();
        found += hits
            .iter()
            .filter(|h| matches!(h.id, PointId::Num(n) if want.contains(&(n as u32))))
            .count();
    }
    let secs = start.elapsed().as_secs_f64();
    FilteredPoint {
        filter: filter.map_or_else(|| "(none)".to_string(), |f| f.to_string()),
        indexed,
        selectivity,
        recall_at_k: if total == 0 {
            1.0
        } else {
            found as f64 / total as f64
        },
        qps_1t: queries.len() as f64 / secs,
        p50_us: hist.value_at_quantile(0.5) as f64 / 1e3,
        p99_us: hist.value_at_quantile(0.99) as f64 / 1e3,
        mean_distance_computations: dcs as f64 / queries.len() as f64,
        strategies,
        fallbacks,
    }
}
