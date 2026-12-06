//! Randomized schedule exploration with shuttle: the engine's locks, condition variables and
//! threads are shuttle's under the `shuttle` feature, so each iteration runs one random
//! interleaving of writers, a reader, a checkpointing thread and the background worker.
//!
//! `cargo test -p vexa-engine --features shuttle --test shuttle`
//! (iterations: `VEXA_SHUTTLE_ITERS`, default 300).
#![cfg(feature = "shuttle")]

use serde_json::json;
use shuttle::thread;
use std::collections::BTreeSet;
use std::sync::Arc;
use vexa_engine::{
    CollectionConfig, Database, DbOptions, Filter, FsyncPolicy, IndexKind, Metric, Point, PointId,
    SearchRequest,
};
use vexa_sim::SimFs;

const DIM: usize = 2;

fn opts(fsync: FsyncPolicy) -> DbOptions {
    DbOptions {
        fsync,
        seal_threshold: 4,
        max_unsealed_rows: 8,
        min_graph_rows: 1_000, // no graphs: keep each schedule short
        compaction_fanin: 2,
        wal_roll_bytes: 400,
        ..DbOptions::default()
    }
}

fn group(generation: u64) -> Vec<Point> {
    (0..3)
        .map(|i| {
            Point::new(100 + i, vec![i as f32, generation as f32])
                .with_payload(json!({"g": 1, "gen": generation}))
        })
        .collect()
}

fn scenario(fsync: FsyncPolicy) {
    let fs = SimFs::new(1);
    let db = Database::open(Arc::new(fs.clone()), "/db", opts(fsync)).unwrap();
    db.create_collection("c", CollectionConfig::new(DIM, Metric::L2))
        .unwrap();
    db.create_index("c", "g", IndexKind::Numeric).unwrap();

    // Rewrites the same three points, one batch per generation.
    let w1 = {
        let db = db.clone();
        thread::spawn(move || {
            for generation in 1..=3 {
                db.upsert("c", group(generation)).unwrap();
            }
        })
    };
    // Inserts fresh points and deletes some, driving seals and compactions.
    let w2 = {
        let db = db.clone();
        thread::spawn(move || {
            for i in 0..12u64 {
                db.upsert("c", vec![Point::new(i, vec![i as f32, 0.0])])
                    .unwrap();
                if i % 3 == 2 {
                    db.delete("c", vec![PointId::Num(i - 1)]).unwrap();
                }
            }
        })
    };
    let checkpointer = {
        let db = db.clone();
        thread::spawn(move || db.checkpoint().unwrap())
    };
    // Batches are atomic: the three group points always share one generation.
    let reader = {
        let db = db.clone();
        thread::spawn(move || {
            for _ in 0..3 {
                let mut req = SearchRequest::new(vec![0.0, 0.0], 10)
                    .with_filter(Filter::parse("g = 1").unwrap());
                req.with_payload = true;
                let hits = db.search("c", &req).unwrap();
                let gens: BTreeSet<u64> = hits
                    .iter()
                    .map(|h| h.payload.as_ref().unwrap()["gen"].as_u64().unwrap())
                    .collect();
                assert!(hits.is_empty() || hits.len() == 3, "{hits:?}");
                assert!(gens.len() <= 1, "torn batch: {gens:?}");
            }
        })
    };
    for h in [w1, w2, checkpointer, reader] {
        h.join().unwrap();
    }

    let want: BTreeSet<PointId> = (0..12u64)
        .filter(|i| i % 3 != 1)
        .map(PointId::Num)
        .chain((100..103).map(PointId::Num))
        .collect();
    let check = |db: &Database| {
        let got: BTreeSet<PointId> = db.ids("c").unwrap().into_iter().collect();
        assert_eq!(got, want);
        let hits = db
            .search("c", &SearchRequest::new(vec![0.0, 0.0], 100))
            .unwrap();
        let ids: BTreeSet<PointId> = hits.into_iter().map(|h| h.id).collect();
        assert_eq!(ids, want, "search sees exactly the live points");
        let r = db.get("c", &PointId::Num(101)).unwrap().unwrap();
        assert_eq!(r.payload, Some(json!({"g": 1, "gen": 3})));
    };
    check(&db);
    db.shutdown().unwrap();
    drop(db);
    let db = Database::open(Arc::new(fs), "/db", opts(fsync)).unwrap();
    check(&db);
}

fn iterations() -> usize {
    std::env::var("VEXA_SHUTTLE_ITERS")
        .ok()
        .and_then(|s| s.parse().ok())
        .unwrap_or(300)
}

#[test]
fn random_schedules_fsync_always() {
    shuttle::check_random(|| scenario(FsyncPolicy::Always), iterations());
}

#[test]
fn random_schedules_fsync_never() {
    shuttle::check_random(|| scenario(FsyncPolicy::Never), iterations());
}

#[test]
fn pct_schedules() {
    shuttle::check_pct(|| scenario(FsyncPolicy::Always), iterations(), 3);
}
