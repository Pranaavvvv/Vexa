//! Real threads against a database with background sealing and compaction: writers, a
//! deleter and readers run together while segments are sealed, merged and swapped in.
//!
//! Invariants checked while everything runs:
//! * batch atomicity: each "group" writer rewrites its ten points in one upsert, all with one
//!   generation number, so a reader must always see ten points of a single generation;
//! * no point is lost or duplicated while it moves growing -> frozen -> sealed -> merged.
//!
//! At the end the database is shut down, reopened, and compared with what was written.

use serde_json::json;
use std::collections::BTreeSet;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};
use std::thread;
use vexa_engine::{
    CollectionConfig, Database, DbOptions, Filter, IndexKind, Metric, Point, PointId, SearchRequest,
};
use vexa_storage::RealFs;

const DIM: usize = 8;
const GROUPS: u64 = 3;
const GENERATIONS: u64 = 150;
const FILLERS: u64 = 2;
const FILL_BATCHES: u64 = 60;
const FILL_BATCH: u64 = 50;

fn opts() -> DbOptions {
    DbOptions {
        seal_threshold: 400,
        max_unsealed_rows: 1_200,
        min_graph_rows: 64,
        compaction_fanin: 3,
        ..DbOptions::default()
    }
}

fn vector(seed: u64) -> Vec<f32> {
    (0..DIM as u64)
        .map(|i| ((seed.wrapping_mul(2654435761) >> (i * 3)) % 97) as f32 / 97.0)
        .collect()
}

fn group_ids(g: u64) -> Vec<PointId> {
    (0..10)
        .map(|i| PointId::Num(1_000_000 + g * 10 + i))
        .collect()
}

/// The ten points of group `g`, exactly, with their generations.
fn read_group(db: &Database, g: u64) -> Vec<u64> {
    let f = Filter::parse(&format!("group = {g}")).unwrap();
    let mut req = SearchRequest::new(vector(g), 20).with_filter(f);
    req.with_payload = true;
    req.ef = Some(200);
    let hits = db.search("c", &req).unwrap();
    let ids: BTreeSet<PointId> = hits.iter().map(|h| h.id.clone()).collect();
    assert_eq!(ids.len(), hits.len(), "duplicate point in results");
    if hits.is_empty() {
        return Vec::new();
    }
    assert_eq!(
        ids,
        group_ids(g).into_iter().collect(),
        "group {g} incomplete"
    );
    hits.iter()
        .map(|h| h.payload.as_ref().unwrap()["gen"].as_u64().unwrap())
        .collect()
}

#[test]
fn writers_readers_and_background_maintenance() {
    let dir = tempfile::tempdir().unwrap();
    let db = Database::open(Arc::new(RealFs), dir.path(), opts()).unwrap();
    db.create_collection("c", CollectionConfig::new(DIM, Metric::L2))
        .unwrap();
    db.create_index("c", "group", IndexKind::Numeric).unwrap();
    let done = Arc::new(AtomicBool::new(false));
    let mut handles = Vec::new();

    for g in 0..GROUPS {
        let db = db.clone();
        handles.push(thread::spawn(move || {
            for generation in 1..=GENERATIONS {
                let pts = group_ids(g)
                    .into_iter()
                    .map(|id| {
                        Point::new(id, vector(g * 1000 + generation))
                            .with_payload(json!({"group": g, "gen": generation}))
                    })
                    .collect();
                db.upsert("c", pts).unwrap();
            }
        }));
    }
    for w in 0..FILLERS {
        let db = db.clone();
        handles.push(thread::spawn(move || {
            for b in 0..FILL_BATCHES {
                let base = w * 100_000 + b * FILL_BATCH;
                let pts = (base..base + FILL_BATCH)
                    .map(|i| Point::new(i, vector(i)).with_payload(json!({"f": i % 7})))
                    .collect();
                db.upsert("c", pts).unwrap();
                // delete most of an older batch: segments become worth rewriting
                if b >= 2 {
                    let old = w * 100_000 + (b - 2) * FILL_BATCH;
                    let ids = (old..old + FILL_BATCH)
                        .filter(|i| i % 5 != 0)
                        .map(PointId::Num)
                        .collect();
                    db.delete("c", ids).unwrap();
                }
            }
        }));
    }
    let mut readers = Vec::new();
    for r in 0..2 {
        let db = db.clone();
        let done = done.clone();
        readers.push(thread::spawn(move || {
            let mut checks = 0u64;
            while !done.load(Ordering::Relaxed) || checks < 20 {
                let gens = read_group(&db, checks % GROUPS);
                if let Some(first) = gens.first() {
                    assert!(
                        gens.iter().all(|x| x == first),
                        "reader {r}: torn batch {gens:?}"
                    );
                }
                let _ = db
                    .search("c", &SearchRequest::new(vector(checks), 10))
                    .unwrap();
                checks += 1;
            }
            checks
        }));
    }
    for h in handles {
        h.join().unwrap();
    }
    done.store(true, Ordering::Relaxed);
    let checks: u64 = readers.into_iter().map(|h| h.join().unwrap()).sum();
    assert!(checks >= 40);

    let expected = |db: &Database| {
        let mut want: BTreeSet<PointId> = BTreeSet::new();
        for g in 0..GROUPS {
            want.extend(group_ids(g));
            assert_eq!(read_group(db, g), vec![GENERATIONS; 10]);
        }
        for w in 0..FILLERS {
            for b in 0..FILL_BATCHES {
                let base = w * 100_000 + b * FILL_BATCH;
                let deleted = b + 2 < FILL_BATCHES;
                want.extend(
                    (base..base + FILL_BATCH)
                        .filter(|i| !deleted || i % 5 == 0)
                        .map(PointId::Num),
                );
            }
        }
        let got: BTreeSet<PointId> = db.ids("c").unwrap().into_iter().collect();
        assert_eq!(got.len(), want.len());
        assert!(got == want, "live ids differ from what was written");
    };
    expected(&db);
    db.checkpoint().unwrap();
    let info = db.collection_info("c").unwrap();
    assert!(info.segments >= 1, "{info:?}");
    assert_eq!(info.sealing_rows, 0, "{info:?}");
    db.shutdown().unwrap();
    assert!(db.upsert("c", vec![Point::new(1, vector(1))]).is_err());
    expected(&db); // reads still work after shutdown
    drop(db);

    let db = Database::open(Arc::new(RealFs), dir.path(), opts()).unwrap();
    expected(&db);
}

/// A writer far ahead of the sealer waits (backpressure) instead of growing memory without
/// bound, and makes progress once seals catch up.
#[test]
fn backpressure_bounds_unsealed_rows() {
    let dir = tempfile::tempdir().unwrap();
    let o = DbOptions {
        seal_threshold: 200,
        max_unsealed_rows: 400,
        min_graph_rows: 32,
        ..DbOptions::default()
    };
    let db = Database::open(Arc::new(RealFs), dir.path(), o).unwrap();
    db.create_collection("c", CollectionConfig::new(DIM, Metric::L2))
        .unwrap();
    for b in 0..40u64 {
        let pts = (b * 100..b * 100 + 100)
            .map(|i| Point::new(i, vector(i)))
            .collect();
        db.upsert("c", pts).unwrap();
        let info = db.collection_info("c").unwrap();
        // at most the limit plus one batch is unsealed when a write returns
        assert!(
            info.growing_rows + info.sealing_rows <= 500,
            "batch {b}: {info:?}"
        );
    }
    assert_eq!(db.count("c").unwrap(), 4_000);
}

/// `FsyncPolicy::Interval`: the worker fsyncs without any flush call.
#[test]
fn interval_policy_syncs_in_the_background() {
    let dir = tempfile::tempdir().unwrap();
    let o = DbOptions {
        fsync: vexa_engine::FsyncPolicy::Interval { millis: 5 },
        ..DbOptions::default()
    };
    let db = Database::open(Arc::new(RealFs), dir.path(), o.clone()).unwrap();
    db.create_collection("c", CollectionConfig::new(DIM, Metric::L2))
        .unwrap();
    db.upsert("c", vec![Point::new(7, vector(7))]).unwrap();
    // `forget` skips the flush a dropped handle does, like a crash after the interval.
    thread::sleep(std::time::Duration::from_millis(200));
    std::mem::forget(db);
    let db = Database::open(Arc::new(RealFs), dir.path(), o).unwrap();
    assert_eq!(db.count("c").unwrap(), 1);
}
