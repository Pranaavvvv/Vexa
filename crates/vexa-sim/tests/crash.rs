//! Deterministic crash simulation: run a seeded workload on `SimFs`, crash at every
//! mutating filesystem operation in turn, recover, and check the recovered state against a
//! model of the acknowledged operations.
//!
//! Seal and compaction jobs are begun, interleaved with writes, drops and checkpoints, and run
//! later, so every crash point of a job installing over concurrent changes is covered.
//!
//! Scale with `VEXA_CRASH_SEEDS` (default 6 seeds per policy).

use serde_json::{Value, json};
use std::collections::{BTreeMap, BTreeSet};
use std::path::Path;
use std::sync::Arc;
use vexa_core::rng::SeededRng;
use vexa_engine::manifest::Manifest;
use vexa_engine::segment::parse_segment_file_name;
use vexa_engine::tombstones;
use vexa_engine::{
    CollectionConfig, Database, DbOptions, Filter, FsyncPolicy, IndexKind, MaintenanceJob, Metric,
    Point, PointId, SearchRequest,
};
use vexa_sim::SimFs;
use vexa_storage::Fs;

const DIR: &str = "/db";
const DIM: usize = 4;

#[derive(Debug, Clone)]
enum Action {
    Create(&'static str),
    Drop(&'static str),
    Upsert(&'static str, Vec<Point>),
    Delete(&'static str, Vec<PointId>),
    Checkpoint,
    Flush,
    CreateIndex(&'static str),
    /// Begin a seal job (frozen rows stay searchable; writes continue).
    BeginSeal(&'static str),
    /// Begin a compaction job chosen by the policy.
    BeginCompact(&'static str),
    /// Build and install every begun job, oldest first.
    FinishJobs,
    /// Compact synchronously until the policy finds nothing.
    Compact(&'static str),
}

type Coll = BTreeMap<PointId, (Vec<f32>, Option<Value>)>;

#[derive(Debug, Clone, Default, PartialEq)]
struct Model(BTreeMap<String, Coll>);

impl Model {
    fn apply(&mut self, a: &Action) {
        match a {
            Action::Create(n) => {
                self.0.insert((*n).into(), Coll::new());
            }
            Action::Drop(n) => {
                self.0.remove(*n);
            }
            Action::Upsert(n, pts) => {
                let c = self.0.get_mut(*n).expect("generated against the model");
                for p in pts {
                    c.insert(p.id.clone(), (p.vector.clone(), p.payload.clone()));
                }
            }
            Action::Delete(n, ids) => {
                let c = self.0.get_mut(*n).expect("generated against the model");
                for id in ids {
                    c.remove(id);
                }
            }
            Action::Checkpoint
            | Action::Flush
            | Action::CreateIndex(_)
            | Action::BeginSeal(_)
            | Action::BeginCompact(_)
            | Action::FinishJobs
            | Action::Compact(_) => {}
        }
    }

    /// After this action succeeds, everything before it is durable under any policy.
    fn is_sync_point(a: &Action) -> bool {
        matches!(
            a,
            Action::Create(_)
                | Action::Drop(_)
                | Action::Checkpoint
                | Action::Flush
                | Action::CreateIndex(_)
        )
    }
}

fn workload(seed: u64, len: usize) -> Vec<Action> {
    let mut rng = SeededRng::new(seed);
    let mut model = Model::default();
    let mut out = Vec::new();
    let names = ["a", "b"];
    while out.len() < len {
        let name = names[rng.below(2) as usize];
        let exists = model.0.contains_key(name);
        let r = rng.below(100);
        let a = if !exists {
            if r < 70 {
                Action::Create(name)
            } else {
                continue;
            }
        } else if r < 50 {
            let n = 1 + rng.below(4) as usize;
            let pts = (0..n)
                .map(|_| {
                    let id = if rng.below(4) == 0 {
                        PointId::Str(format!("s{}", rng.below(10)))
                    } else {
                        PointId::Num(rng.below(30))
                    };
                    let v: Vec<f32> = (0..DIM).map(|_| rng.uniform(-1.0, 1.0)).collect();
                    let mut p = Point {
                        id,
                        vector: v,
                        payload: None,
                    };
                    if rng.below(2) == 0 {
                        p.payload = Some(json!({"n": rng.below(1000), "tag": "x"}));
                    }
                    p
                })
                .collect();
            Action::Upsert(name, pts)
        } else if r < 68 {
            let n = 1 + rng.below(3) as usize;
            Action::Delete(name, (0..n).map(|_| PointId::Num(rng.below(30))).collect())
        } else if r < 77 {
            Action::Checkpoint
        } else if r < 81 {
            Action::Flush
        } else if r < 86 {
            Action::BeginSeal(name)
        } else if r < 89 {
            Action::BeginCompact(name)
        } else if r < 94 {
            Action::FinishJobs
        } else if r < 96 {
            Action::Compact(name)
        } else if r < 98 {
            Action::Drop(name)
        } else {
            Action::CreateIndex(name)
        };
        model.apply(&a);
        out.push(a);
    }
    out
}

fn opts(policy: FsyncPolicy) -> DbOptions {
    DbOptions {
        fsync: policy,
        // small thresholds so sealing (and its crash points) happens inside upserts too
        seal_threshold: 12,
        auto_seal: true,
        wal_roll_bytes: 600,
        min_graph_rows: 8,
        // deterministic: seals and compactions run inside the calls that trigger them
        background: false,
        max_unsealed_rows: 1_000,
        compaction_fanin: 3,
        ..DbOptions::default()
    }
}

#[derive(Default)]
struct Jobs {
    pending: Vec<MaintenanceJob>,
    /// Compaction jobs begun (a clean run must exercise some).
    compactions: usize,
}

fn exec(db: &Database, a: &Action, jobs: &mut Jobs) -> Result<(), vexa_engine::EngineError> {
    match a {
        Action::BeginSeal(n) => {
            jobs.pending.extend(db.begin_seal(n)?);
            Ok(())
        }
        Action::BeginCompact(n) => {
            if let Some(j) = db.begin_compaction(n)? {
                jobs.compactions += 1;
                jobs.pending.push(j);
            }
            Ok(())
        }
        Action::FinishJobs => {
            for j in std::mem::take(&mut jobs.pending) {
                db.run_job(j)?;
            }
            Ok(())
        }
        Action::Compact(n) => {
            jobs.compactions += db.compact(n)?;
            Ok(())
        }
        Action::Create(n) => db.create_collection(n, CollectionConfig::new(DIM, Metric::L2)),
        Action::Drop(n) => db.drop_collection(n),
        Action::Upsert(n, pts) => db.upsert(n, pts.clone()).map(|_| ()),
        Action::Delete(n, ids) => db.delete(n, ids.clone()).map(|_| ()),
        Action::Checkpoint => db.checkpoint(),
        Action::Flush => db.flush(),
        Action::CreateIndex(n) => db.create_index(n, "n", IndexKind::Numeric),
    }
}

struct Outcome {
    /// Model state after each acknowledged action (index 0: before any).
    states: Vec<Model>,
    /// Index into `states` of the last state known durable.
    durable_from: usize,
    /// The action that failed (crash), if any.
    inflight: Option<Action>,
    compactions: usize,
}

fn run(fs: &SimFs, actions: &[Action], policy: FsyncPolicy) -> Outcome {
    let mut out = Outcome {
        states: vec![Model::default()],
        durable_from: 0,
        inflight: None,
        compactions: 0,
    };
    let Ok(db) = Database::open(Arc::new(fs.clone()), DIR, opts(policy)) else {
        return out;
    };
    let mut model = Model::default();
    let mut jobs = Jobs::default();
    for a in actions {
        let r = exec(&db, a, &mut jobs);
        out.compactions = jobs.compactions;
        if let Err(_e) = r {
            out.inflight = Some(a.clone());
            return out;
        }
        model.apply(a);
        out.states.push(model.clone());
        if policy == FsyncPolicy::Always || Model::is_sync_point(a) {
            out.durable_from = out.states.len() - 1;
        }
    }
    out
}

fn snapshot(db: &Database) -> Model {
    let mut m = Model::default();
    for name in db.list_collections().unwrap() {
        let mut c = Coll::new();
        for id in db.ids(&name).unwrap() {
            let r = db.get(&name, &id).unwrap().expect("listed id exists");
            c.insert(id, (r.vector, r.payload));
        }
        m.0.insert(name, c);
    }
    m
}

/// Search must return exactly the live points (k = count; small segments are exact).
fn check_search(db: &Database, m: &Model) {
    for (name, c) in &m.0 {
        if c.is_empty() {
            continue;
        }
        let mut req = SearchRequest::new(vec![0.1; DIM], c.len());
        req.ef = Some(256);
        let got: BTreeSet<PointId> = db
            .search(name, &req)
            .unwrap()
            .into_iter()
            .map(|h| h.id)
            .collect();
        let want: BTreeSet<PointId> = c.keys().cloned().collect();
        assert_eq!(
            got, want,
            "search over {name} returns exactly the live points"
        );

        // Filtered (indexed once CreateIndex ran): exactly the live points that match.
        let f = Filter::parse("n < 500").unwrap();
        let want: BTreeSet<PointId> = c
            .iter()
            .filter(|(_, (_, p))| f.matches(p.as_ref()))
            .map(|(id, _)| id.clone())
            .collect();
        let mut req = SearchRequest::new(vec![0.1; DIM], c.len()).with_filter(f);
        req.ef = Some(256);
        let got: BTreeSet<PointId> = db
            .search(name, &req)
            .unwrap()
            .into_iter()
            .map(|h| h.id)
            .collect();
        assert_eq!(got, want, "filtered search over {name}");
    }
}

/// Every segment or tombstone file on disk is referenced by the manifest; no temp files.
fn check_no_orphans(fs: &SimFs) {
    let manifest = Manifest::load(fs, Path::new(DIR)).unwrap().unwrap();
    let referenced: BTreeSet<u64> = manifest
        .collections
        .iter()
        .flat_map(|c| c.segments.iter().map(|s| s.id))
        .collect();
    for name in fs.list(Path::new(DIR)).unwrap() {
        assert!(!name.ends_with(".tmp"), "temp file left: {name}");
        if let Some(id) = parse_segment_file_name(&name).or(tombstones::parse_file_name(&name)) {
            assert!(referenced.contains(&id), "orphan {name}");
        }
    }
}

fn seeds() -> u64 {
    std::env::var("VEXA_CRASH_SEEDS")
        .ok()
        .and_then(|s| s.parse().ok())
        .unwrap_or(6)
}

#[allow(clippy::print_stderr)]
fn crash_sweep(policy: FsyncPolicy, seed_base: u64) {
    let mut crash_points = 0u64;
    let mut compactions = 0usize;
    for seed in 0..seeds() {
        let actions = workload(seed_base + seed, 45);
        // Count the filesystem operations of a clean run.
        let clean = SimFs::new(seed);
        let o = run(&clean, &actions, policy);
        assert!(o.inflight.is_none(), "clean run fails");
        compactions += o.compactions;
        let total = clean.ops();
        for crash_at in 1..=total {
            crash_points += 1;
            let fs = SimFs::new(seed * 1_000_003 + crash_at);
            fs.set_torn_tails(crash_at % 2 == 0);
            fs.crash_after(crash_at);
            let o = run(&fs, &actions, policy);
            let ctx = format!("policy {policy:?} seed {seed} crash at op {crash_at}/{total}");
            fs.restart();

            let db = Database::open(Arc::new(fs.clone()), DIR, opts(policy))
                .unwrap_or_else(|e| panic!("{ctx}: recovery failed: {e}"));
            let got = snapshot(&db);
            let mut allowed: Vec<Model> = o.states[o.durable_from..].to_vec();
            if let Some(a) = &o.inflight {
                let mut m = o.states.last().unwrap().clone();
                m.apply(a);
                allowed.push(m);
            }
            assert!(
                allowed.contains(&got),
                "{ctx}: recovered state is not an allowed state\n got: {got:?}\n inflight: {:?}",
                o.inflight
            );
            check_search(&db, &got);
            check_no_orphans(&fs);

            // Recovery is repeatable, and the database keeps working.
            drop(db);
            let db = Database::open(Arc::new(fs.clone()), DIR, opts(policy))
                .unwrap_or_else(|e| panic!("{ctx}: second recovery failed: {e}"));
            assert_eq!(snapshot(&db), got, "{ctx}: second recovery differs");
            let name = "post";
            db.create_collection(name, CollectionConfig::new(DIM, Metric::L2))
                .unwrap();
            db.upsert(name, vec![Point::new(1, vec![1.0; DIM])])
                .unwrap();
            db.checkpoint().unwrap();
            drop(db);
            let db = Database::open(Arc::new(fs.clone()), DIR, opts(policy)).unwrap();
            assert_eq!(db.count(name).unwrap(), 1, "{ctx}");
        }
    }
    eprintln!(
        "{policy:?}: {crash_points} crash points over {} seeds ({compactions} explicit compactions)",
        seeds()
    );
    assert!(crash_points > 100, "only {crash_points} crash points");
    assert!(compactions > 0, "no compaction job ran in the clean runs");
}

#[test]
fn crash_at_every_op_fsync_always() {
    crash_sweep(FsyncPolicy::Always, 100);
}

#[test]
fn crash_at_every_op_fsync_never() {
    crash_sweep(FsyncPolicy::Never, 200);
}
