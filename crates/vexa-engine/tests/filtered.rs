//! Filtered search against brute force at many selectivities, through indexes, partial
//! indexes and unindexed fields, across sealed segments, deletions and a reopen.

use serde_json::{Value, json};
use std::collections::HashSet;
use std::sync::Arc;
use vexa_core::{AlignedVectors, Distance, Metric, PointId, rng::SeededRng, synth};
use vexa_engine::planner::Strategy;
use vexa_engine::{CollectionConfig, Database, DbOptions, Filter, IndexKind, Point, SearchRequest};
use vexa_index::flat::exact_top_k_ids;
use vexa_storage::RealFs;

const N: usize = 12_000;
const DIM: usize = 16;

fn payload(i: usize) -> Value {
    json!({
        "cat": format!("c{}", i % 100),
        "price": i % 1000,
        "flag": i.is_multiple_of(2),
        "tags": [format!("t{}", i % 7), format!("u{}", i % 11)],
        "meta": {"rank": (i % 50) as f64 / 10.0}
    })
}

struct Fixture {
    _dir: tempfile::TempDir,
    db: Database,
    data: Vec<f32>,
    deleted: HashSet<usize>,
}

fn fixture() -> Fixture {
    let dir = tempfile::tempdir().unwrap();
    let opts = DbOptions {
        seal_threshold: 5_000,
        background: false,
        ..DbOptions::default()
    };
    let db = Database::open(Arc::new(RealFs), dir.path(), opts.clone()).unwrap();
    db.create_collection("c", CollectionConfig::new(DIM, Metric::L2))
        .unwrap();
    db.create_index("c", "cat", IndexKind::Keyword).unwrap();
    let data = synth::clustered(N, DIM, 30, 0.1, 9);
    for start in (0..N).step_by(500) {
        let pts = (start..start + 500)
            .map(|i| {
                Point::new(i as u64, data[i * DIM..(i + 1) * DIM].to_vec()).with_payload(payload(i))
            })
            .collect();
        db.upsert("c", pts).unwrap();
    }
    // index created after data is sealed, and on a nested field
    db.create_index("c", "price", IndexKind::Numeric).unwrap();
    db.create_index("c", "meta.rank", IndexKind::Numeric)
        .unwrap();
    db.create_index("c", "tags", IndexKind::Keyword).unwrap();
    db.create_index("c", "cat", IndexKind::Keyword).unwrap(); // same kind: no-op
    assert!(db.create_index("c", "cat", IndexKind::Numeric).is_err());
    assert!(db.create_index("c", "bad..field", IndexKind::Bool).is_err());
    let deleted: HashSet<usize> = (0..N).filter(|i| i % 13 == 0).collect();
    let ids: Vec<PointId> = deleted.iter().map(|&i| PointId::Num(i as u64)).collect();
    for chunk in ids.chunks(1000) {
        db.delete("c", chunk.to_vec()).unwrap();
    }
    let info = db.collection_info("c").unwrap();
    assert_eq!(info.segments, 2, "{info:?}");
    assert!(info.growing_rows > 0);
    drop(db);
    let db = Database::open(Arc::new(RealFs), dir.path(), opts).unwrap();
    assert_eq!(db.collection_info("c").unwrap().indexes.len(), 4);
    Fixture {
        _dir: dir,
        db,
        data,
        deleted,
    }
}

fn truth(fx: &Fixture, f: &Filter, q: &[f32], k: usize) -> Vec<u64> {
    let mut v = AlignedVectors::new(DIM);
    let mut ids = Vec::new();
    for i in 0..N {
        if !fx.deleted.contains(&i) && f.matches(Some(&payload(i))) {
            v.push(&fx.data[i * DIM..(i + 1) * DIM]).unwrap();
            ids.push(i as u64);
        }
    }
    exact_top_k_ids(&Distance::new(Metric::L2), &v, q, k, 0..ids.len() as u32)
        .iter()
        .map(|n| ids[n.id as usize])
        .collect()
}

#[test]
fn filtered_search_matches_brute_force() {
    let fx = fixture();
    let cases = [
        // (filter, expected strategy class on sealed segments, minimum mean recall)
        (r#"cat = "c7""#, "brute", 1.0), // 1%, indexed
        ("price < 1", "brute", 1.0),     // 0.1%, indexed
        ("price < 100", "any", 0.95),    // 10%
        ("price >= 0", "hnsw", 0.95),    // 100%
        ("flag = true", "hnsw", 0.95),   // 50%, not indexed
        (r#"cat = "c3" AND flag = true"#, "brute", 1.0), // partial index
        (r#"tags = "t3" AND meta.rank < 1"#, "any", 0.95),
        (r#"tags IN ["u1", "u2"] OR price > 990"#, "any", 0.95),
        ("price > 5000", "skip", 1.0), // nothing
        ("NOT flag = true AND price < 50", "any", 0.95),
        (r#"cat != "c1" AND missing != 3"#, "hnsw", 0.95),
        ("meta.rank EXISTS AND NOT nothing EXISTS", "hnsw", 0.95),
    ];
    let mut rng = SeededRng::new(17);
    for (text, class, min_recall) in cases {
        let f = Filter::parse(text).unwrap();
        let (mut found, mut total) = (0usize, 0usize);
        for qi in 0..25 {
            let base = rng.below(N as u64) as usize;
            let q: Vec<f32> = fx.data[base * DIM..(base + 1) * DIM]
                .iter()
                .map(|x| x + 0.05 * rng.gaussian() as f32)
                .collect();
            let want = truth(&fx, &f, &q, 10);
            let req = SearchRequest::new(q, 10).with_filter(f.clone());
            let (hits, explain) = fx.db.search_explain("c", &req).unwrap();
            let got: Vec<u64> = hits
                .iter()
                .map(|h| match h.id {
                    PointId::Num(n) => n,
                    PointId::Str(_) => unreachable!(),
                })
                .collect();
            for &id in &got {
                assert!(!fx.deleted.contains(&(id as usize)), "{text}: deleted {id}");
                assert!(
                    f.matches(Some(&payload(id as usize))),
                    "{text}: {id} does not match"
                );
            }
            assert_eq!(
                got.len(),
                want.len(),
                "{text}: returned {} of {} available",
                got.len(),
                want.len()
            );
            found += got.iter().filter(|id| want.contains(id)).count();
            total += want.len();
            if qi == 0 {
                for p in explain.segments.iter().filter(|p| p.segment.is_some()) {
                    let ok = match class {
                        "brute" => p.strategy == Strategy::BruteForce,
                        "skip" => p.strategy == Strategy::Skip,
                        "hnsw" => matches!(p.strategy, Strategy::FilteredHnsw { .. }),
                        _ => true,
                    };
                    assert!(ok, "{text}: unexpected plan {p:?}");
                }
            }
        }
        let recall = if total == 0 {
            1.0
        } else {
            found as f64 / total as f64
        };
        assert!(recall >= min_recall, "{text}: recall {recall}");
    }
}

#[test]
fn explain_reports_index_use_and_counts() {
    let fx = fixture();
    let req = SearchRequest::new(fx.data[..DIM].to_vec(), 5)
        .with_filter(Filter::parse("price < 1").unwrap());
    let (_, explain) = fx.db.search_explain("c", &req).unwrap();
    assert_eq!(explain.filter.as_deref(), Some("price < 1.0"));
    let sealed: Vec<_> = explain
        .segments
        .iter()
        .filter(|p| p.segment.is_some())
        .collect();
    assert_eq!(sealed.len(), 2);
    for p in sealed {
        assert!(p.index_used && p.exact_count);
        // rows 0, 1000, ... with price 0, minus deleted multiples of 13
        assert!(p.estimated_matches.unwrap() <= 6.0, "{p:?}");
        assert!(p.distance_computations <= 6, "{p:?}");
    }
    let json = serde_json::to_string(&explain).unwrap();
    assert!(json.contains("\"brute_force\""), "{json}");
}

/// An `AND` of an indexed condition matching every row and an unindexed one matching only five
/// rows: the index gives a superset of 5,000 candidates, so the planner expects plenty of
/// matches and walks the graph with a narrow beam. The walk cannot find ten matches, so the
/// segment must fall back to brute force over the candidates and return exactly the five.
#[test]
fn optimistic_superset_estimate_falls_back_to_brute_force() {
    let dir = tempfile::tempdir().unwrap();
    let opts = DbOptions {
        auto_seal: false,
        ..DbOptions::default()
    };
    let db = Database::open(Arc::new(RealFs), dir.path(), opts).unwrap();
    db.create_collection("c", CollectionConfig::new(DIM, Metric::L2))
        .unwrap();
    db.create_index("c", "s", IndexKind::Numeric).unwrap();
    let n = 5_000;
    let rare = [7usize, 1234, 2500, 3999, 4998];
    let data = synth::clustered(n, DIM, 10, 0.1, 4);
    let pts: Vec<Point> = (0..n)
        .map(|i| {
            Point::new(i as u64, data[i * DIM..(i + 1) * DIM].to_vec())
                .with_payload(json!({"s": 1, "u": u8::from(rare.contains(&i))}))
        })
        .collect();
    for chunk in pts.chunks(1000) {
        db.upsert("c", chunk.to_vec()).unwrap();
    }
    db.checkpoint().unwrap();
    let f = Filter::parse("s = 1 AND u = 1").unwrap();
    let mut rng = SeededRng::new(3);
    for _ in 0..10 {
        let base = rng.below(n as u64) as usize;
        let q = data[base * DIM..(base + 1) * DIM].to_vec();
        let mut req = SearchRequest::new(q.clone(), 10).with_filter(f.clone());
        req.ef = Some(16);
        let (hits, explain) = db.search_explain("c", &req).unwrap();
        let seg = &explain.segments[0];
        assert!(seg.index_used && !seg.exact_count, "{seg:?}");
        assert!(
            matches!(seg.strategy, Strategy::FilteredHnsw { .. }),
            "{seg:?}"
        );
        assert!(seg.fallback, "{seg:?}");
        let mut v = AlignedVectors::new(DIM);
        for &r in &rare {
            v.push(&data[r * DIM..(r + 1) * DIM]).unwrap();
        }
        let want: Vec<u64> =
            exact_top_k_ids(&Distance::new(Metric::L2), &v, &q, 10, 0..rare.len() as u32)
                .iter()
                .map(|nb| rare[nb.id as usize] as u64)
                .collect();
        let got: Vec<u64> = hits
            .iter()
            .map(|h| match h.id {
                PointId::Num(n) => n,
                PointId::Str(_) => unreachable!(),
            })
            .collect();
        assert_eq!(got, want);
    }
}
