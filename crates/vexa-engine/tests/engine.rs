//! End-to-end engine behavior on the real filesystem.

use serde_json::json;
use std::sync::Arc;
use vexa_core::{Distance, Metric, PointId, synth};
use vexa_engine::{
    CollectionConfig, Database, DbOptions, EngineError, FsyncPolicy, Point, SearchRequest,
};
use vexa_index::flat::exact_top_k_ids;
use vexa_storage::{Fs, RealFs};

fn fs() -> Arc<dyn Fs> {
    Arc::new(RealFs)
}

fn opts() -> DbOptions {
    DbOptions {
        auto_seal: false,
        ..DbOptions::default()
    }
}

#[test]
fn basic_crud_and_reopen() {
    let dir = tempfile::tempdir().unwrap();
    let db = Database::open(fs(), dir.path(), opts()).unwrap();
    db.create_collection("docs", CollectionConfig::new(3, Metric::L2))
        .unwrap();
    assert!(matches!(
        db.create_collection("docs", CollectionConfig::new(3, Metric::L2)),
        Err(EngineError::CollectionExists(_))
    ));
    db.upsert(
        "docs",
        vec![
            Point::new(1, vec![0.0, 0.0, 0.0]).with_payload(json!({"t": "a"})),
            Point::new("two", vec![1.0, 0.0, 0.0]),
            Point::new(3, vec![5.0, 5.0, 5.0]),
        ],
    )
    .unwrap();
    // dimension and payload validation
    assert!(matches!(
        db.upsert("docs", vec![Point::new(9, vec![1.0])]),
        Err(EngineError::Invalid(_))
    ));
    assert!(
        db.upsert(
            "docs",
            vec![Point::new(9, vec![1.0, 1.0, 1.0]).with_payload(json!([1]))]
        )
        .is_err()
    );
    assert!(matches!(
        db.upsert("nope", vec![Point::new(9, vec![1.0])]),
        Err(EngineError::CollectionNotFound(_))
    ));

    let mut req = SearchRequest::new(vec![0.9, 0.0, 0.0], 2);
    req.with_payload = true;
    let hits = db.search("docs", &req).unwrap();
    assert_eq!(hits[0].id, PointId::from("two"));
    assert_eq!(hits[1].id, PointId::Num(1));
    assert_eq!(hits[1].payload, Some(json!({"t": "a"})));

    // replace and delete
    db.upsert("docs", vec![Point::new(3, vec![0.9, 0.1, 0.0])])
        .unwrap();
    db.delete("docs", vec![PointId::from("two"), PointId::Num(77)])
        .unwrap();
    assert_eq!(db.count("docs").unwrap(), 2);
    let hits = db
        .search("docs", &SearchRequest::new(vec![0.9, 0.0, 0.0], 5))
        .unwrap();
    assert_eq!(
        hits.iter().map(|h| h.id.clone()).collect::<Vec<_>>(),
        vec![PointId::Num(3), PointId::Num(1)]
    );
    drop(db);

    // WAL replay
    let db = Database::open(fs(), dir.path(), opts()).unwrap();
    assert_eq!(db.count("docs").unwrap(), 2);
    assert_eq!(
        db.get("docs", &PointId::Num(1)).unwrap().unwrap().payload,
        Some(json!({"t": "a"}))
    );
    assert_eq!(
        db.get("docs", &PointId::Num(3)).unwrap().unwrap().vector,
        vec![0.9, 0.1, 0.0]
    );
    // checkpoint, then everything comes from segments
    db.checkpoint().unwrap();
    db.delete("docs", vec![PointId::Num(1)]).unwrap();
    db.checkpoint().unwrap();
    drop(db);
    let (db, report) = Database::open_with_report(fs(), dir.path(), opts()).unwrap();
    assert_eq!(report.wal_records, 0, "{report:?}");
    assert_eq!(db.ids("docs").unwrap(), vec![PointId::Num(3)]);
    let info = db.collection_info("docs").unwrap();
    assert_eq!(
        (info.segments, info.deleted_rows, info.growing_rows),
        (1, 0, 0),
        "half the segment was deleted, so the checkpoint's compaction rewrote it"
    );

    db.drop_collection("docs").unwrap();
    assert!(db.list_collections().unwrap().is_empty());
    let files: Vec<String> = RealFs.list(dir.path()).unwrap();
    assert!(
        files.iter().all(|f| !f.starts_with("seg-")),
        "dropped segment files removed: {files:?}"
    );
    drop(db);
    let db = Database::open(fs(), dir.path(), opts()).unwrap();
    assert!(db.list_collections().unwrap().is_empty());
}

#[test]
fn hnsw_segments_match_exact_search() {
    let dir = tempfile::tempdir().unwrap();
    let o = DbOptions {
        seal_threshold: 1_500,
        auto_seal: true,
        background: false, // seal inside the upsert, so the count below is exact
        ..DbOptions::default()
    };
    let db = Database::open(fs(), dir.path(), o.clone()).unwrap();
    let dim = 16;
    db.create_collection("v", CollectionConfig::new(dim, Metric::Cosine))
        .unwrap();
    let n = 4_000;
    let data = synth::clustered(n, dim, 20, 0.1, 3);
    for (b, chunk) in data.chunks(dim * 250).enumerate() {
        let pts = chunk
            .chunks(dim)
            .enumerate()
            .map(|(i, v)| Point::new((b * 250 + i) as u64, v.to_vec()))
            .collect();
        db.upsert("v", pts).unwrap();
    }
    // delete every 10th point
    let dead: Vec<PointId> = (0..n as u64).step_by(10).map(PointId::Num).collect();
    db.delete("v", dead).unwrap();
    let info = db.collection_info("v").unwrap();
    assert_eq!(info.segments, 2, "auto-sealed twice: {info:?}");
    assert_eq!(info.points, n - n / 10);
    drop(db);
    let db = Database::open(fs(), dir.path(), o).unwrap();

    // exact answer over live points
    let metric = Metric::Cosine;
    let mut live = vexa_core::AlignedVectors::new(dim);
    let mut live_ids = Vec::new();
    for (i, v) in data.chunks(dim).enumerate() {
        if i % 10 != 0 {
            live.push(&metric.prepare(v, dim).unwrap()).unwrap();
            live_ids.push(i as u64);
        }
    }
    let dist = Distance::new(metric);
    let mut rng = vexa_core::rng::SeededRng::new(5);
    let (mut found, mut total) = (0, 0);
    for _ in 0..100 {
        let base = rng.below(n as u64) as usize;
        let q: Vec<f32> = data[base * dim..(base + 1) * dim]
            .iter()
            .map(|x| x + 0.05 * rng.gaussian() as f32)
            .collect();
        let qp = metric.prepare(&q, dim).unwrap();
        let truth: Vec<u64> = exact_top_k_ids(&dist, &live, &qp, 10, 0..live_ids.len() as u32)
            .iter()
            .map(|nb| live_ids[nb.id as usize])
            .collect();
        let mut req = SearchRequest::new(q, 10);
        req.ef = Some(128);
        let hits = db.search("v", &req).unwrap();
        for h in &hits {
            let PointId::Num(id) = h.id else { panic!() };
            assert!(id % 10 != 0, "deleted point {id} returned");
            if truth.contains(&id) {
                found += 1;
            }
        }
        total += truth.len();
    }
    let recall = f64::from(found) / total as f64;
    assert!(recall >= 0.95, "recall@10 {recall}");
}

#[test]
fn wal_files_are_removed_after_checkpoint() {
    let dir = tempfile::tempdir().unwrap();
    let o = DbOptions {
        wal_roll_bytes: 4 << 10,
        ..opts()
    };
    let db = Database::open(fs(), dir.path(), o.clone()).unwrap();
    db.create_collection("a", CollectionConfig::new(8, Metric::Dot))
        .unwrap();
    for i in 0..200u64 {
        db.upsert("a", vec![Point::new(i, vec![i as f32; 8])])
            .unwrap();
    }
    let wal_files = |d: &std::path::Path| {
        RealFs
            .list(d)
            .unwrap()
            .into_iter()
            .filter(|n| n.starts_with("wal-"))
            .count()
    };
    assert!(wal_files(dir.path()) > 3);
    db.checkpoint().unwrap();
    assert_eq!(wal_files(dir.path()), 1);
    drop(db);
    let db = Database::open(fs(), dir.path(), o).unwrap();
    assert_eq!(db.count("a").unwrap(), 200);
}

#[test]
fn fsync_never_keeps_data_after_flush() {
    let dir = tempfile::tempdir().unwrap();
    let o = DbOptions {
        fsync: FsyncPolicy::Never,
        ..opts()
    };
    let db = Database::open(fs(), dir.path(), o.clone()).unwrap();
    db.create_collection("a", CollectionConfig::new(2, Metric::L2))
        .unwrap();
    db.upsert("a", vec![Point::new(1, vec![1.0, 2.0])]).unwrap();
    assert_eq!(db.count("a").unwrap(), 1, "visible before any fsync");
    db.close().unwrap();
    let db = Database::open(fs(), dir.path(), o).unwrap();
    assert_eq!(db.count("a").unwrap(), 1);
}

#[test]
fn concurrent_writers_share_fsyncs_and_lose_nothing() {
    let dir = tempfile::tempdir().unwrap();
    let db = Database::open(fs(), dir.path(), opts()).unwrap();
    db.create_collection("a", CollectionConfig::new(4, Metric::L2))
        .unwrap();
    std::thread::scope(|s| {
        for t in 0..8u64 {
            let db = db.clone();
            s.spawn(move || {
                for i in 0..50u64 {
                    db.upsert("a", vec![Point::new(t * 1000 + i, vec![t as f32; 4])])
                        .unwrap();
                }
            });
        }
    });
    assert_eq!(db.count("a").unwrap(), 400);
    drop(db);
    let db = Database::open(fs(), dir.path(), opts()).unwrap();
    assert_eq!(db.count("a").unwrap(), 400);
}
