//! Writes and searches at the same time, with sealing on the background worker versus inline
//! (the writer that fills the growing segment builds the segment before returning).

use hdrhistogram::Histogram;
use serde::Serialize;
use std::path::Path;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::Instant;
use vexa_core::{Metric, rng::SeededRng, synth};
use vexa_engine::{CollectionConfig, Database, DbOptions, FsyncPolicy, Point, SearchRequest};
use vexa_storage::RealFs;

/// Benchmark parameters.
#[derive(Debug, Clone, Serialize)]
pub struct ConcurrentParams {
    /// Points loaded (and sealed) before measuring.
    pub preload: usize,
    /// Dimension.
    pub dim: usize,
    /// Upsert batches written while measuring.
    pub write_batches: usize,
    /// Points per batch.
    pub batch: usize,
    /// Rows per sealed segment.
    pub seal_threshold: usize,
    /// Reader threads searching throughout.
    pub readers: usize,
}

/// One mode's measurements.
#[derive(Debug, Clone, Serialize)]
pub struct ConcurrentPoint {
    /// `background` or `inline`.
    pub mode: String,
    /// Points written per second while readers ran.
    pub write_points_per_sec: f64,
    /// Upsert batch latency percentiles, microseconds.
    pub write_p50_us: f64,
    /// 99th percentile.
    pub write_p99_us: f64,
    /// Slowest batch.
    pub write_max_us: f64,
    /// Searches completed by all readers.
    pub searches: u64,
    /// Search latency percentiles, microseconds.
    pub search_p50_us: f64,
    /// 99th percentile.
    pub search_p99_us: f64,
    /// 99.9th percentile.
    pub search_p999_us: f64,
    /// Sealed segments at the end (after a final checkpoint).
    pub segments_end: usize,
}

fn us(h: &Histogram<u64>, q: f64) -> f64 {
    h.value_at_quantile(q) as f64 / 1e3
}

/// Runs one mode in `dir`.
pub fn run(p: &ConcurrentParams, dir: &Path, background: bool) -> ConcurrentPoint {
    let opts = DbOptions {
        // fsync cost would hide the seal stalls this measures
        fsync: FsyncPolicy::Never,
        seal_threshold: p.seal_threshold,
        max_unsealed_rows: p.seal_threshold * 3,
        background,
        ..DbOptions::default()
    };
    let db = Database::open(Arc::new(RealFs), dir, opts).expect("open");
    db.create_collection("c", CollectionConfig::new(p.dim, Metric::L2))
        .expect("create");
    let total = p.preload + p.write_batches * p.batch;
    let data = Arc::new(synth::clustered(total, p.dim, 100, 0.1, 5));
    let dim = p.dim;
    let point = |i: usize| Point::new(i as u64, data[i * dim..(i + 1) * dim].to_vec());
    for start in (0..p.preload).step_by(1000) {
        let pts = (start..(start + 1000).min(p.preload)).map(point).collect();
        db.upsert("c", pts).expect("preload");
    }
    db.checkpoint().expect("checkpoint");

    let done = Arc::new(AtomicBool::new(false));
    let readers: Vec<_> = (0..p.readers)
        .map(|r| {
            let (db, done, data) = (db.clone(), done.clone(), data.clone());
            let preload = p.preload;
            std::thread::spawn(move || {
                let mut h = Histogram::<u64>::new(3).expect("histogram");
                let mut rng = SeededRng::new(100 + r as u64);
                while !done.load(Ordering::Relaxed) {
                    let i = rng.below(preload as u64) as usize;
                    let req = SearchRequest::new(data[i * dim..(i + 1) * dim].to_vec(), 10);
                    let t = Instant::now();
                    std::hint::black_box(db.search("c", &req).expect("search"));
                    h.record(t.elapsed().as_nanos() as u64).expect("record");
                }
                h
            })
        })
        .collect();

    let mut writes = Histogram::<u64>::new(3).expect("histogram");
    let t = Instant::now();
    for b in 0..p.write_batches {
        let start = p.preload + b * p.batch;
        let pts = (start..start + p.batch).map(point).collect();
        let t0 = Instant::now();
        db.upsert("c", pts).expect("upsert");
        writes
            .record(t0.elapsed().as_nanos() as u64)
            .expect("record");
    }
    let secs = t.elapsed().as_secs_f64();
    done.store(true, Ordering::Relaxed);
    let mut searches = Histogram::<u64>::new(3).expect("histogram");
    for h in readers {
        searches.add(h.join().expect("reader")).expect("merge");
    }
    db.checkpoint().expect("checkpoint");
    let segments_end = db.collection_info("c").expect("info").segments;
    ConcurrentPoint {
        mode: if background { "background" } else { "inline" }.into(),
        write_points_per_sec: (p.write_batches * p.batch) as f64 / secs,
        write_p50_us: us(&writes, 0.5),
        write_p99_us: us(&writes, 0.99),
        write_max_us: writes.max() as f64 / 1e3,
        searches: searches.len(),
        search_p50_us: us(&searches, 0.5),
        search_p99_us: us(&searches, 0.99),
        search_p999_us: us(&searches, 0.999),
        segments_end,
    }
}
