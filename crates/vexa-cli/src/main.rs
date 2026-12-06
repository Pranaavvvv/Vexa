//! `vexa-cli`: work with a Vexa data directory from the command line.
//!
//! It opens the directory directly (no server needed). The directory is locked while the CLI
//! runs, so stop the server first.
#![forbid(unsafe_code)]
#![allow(clippy::print_stdout, clippy::print_stderr)]

use clap::{Parser, Subcommand};
use serde_json::{Value, json};
use std::path::{Path, PathBuf};
use std::process::ExitCode;
use std::sync::Arc;
use vexa_engine::segment::{Segment, Verify, parse_segment_file_name};
use vexa_engine::{
    CollectionConfig, Database, DbOptions, Filter, IndexKind, Metric, Point, PointId, SearchRequest,
};
use vexa_storage::{Fs, RealFs, fs::lock_dir};

#[derive(Parser)]
#[command(name = "vexa-cli", about = "Vexa command-line tool", version)]
struct Cli {
    /// Database directory.
    #[arg(long, global = true, default_value = "./data")]
    data_dir: PathBuf,
    #[command(subcommand)]
    cmd: Cmd,
}

#[derive(Subcommand)]
enum Cmd {
    /// List collections.
    List,
    /// Create a collection.
    Create {
        /// Collection name.
        name: String,
        /// Vector dimension.
        #[arg(long)]
        dim: usize,
        /// Distance: cosine, l2 or dot.
        #[arg(long, default_value = "cosine")]
        metric: String,
    },
    /// Drop a collection and its files.
    Drop {
        /// Collection name.
        name: String,
    },
    /// Index a payload field (kind: keyword, numeric or bool).
    Index {
        /// Collection name.
        name: String,
        /// Field path, e.g. `year` or `meta.lang`.
        field: String,
        /// keyword, numeric or bool.
        kind: String,
    },
    /// Insert points from a JSON file: `{"points": [...]}` or one point object per line.
    /// A point is `{"id": 1, "vector": [..], "payload": {..}}`.
    Insert {
        /// Collection name.
        name: String,
        /// JSON or JSON-lines file.
        file: PathBuf,
    },
    /// Search for the nearest neighbours of a vector.
    Search {
        /// Collection name.
        name: String,
        /// Comma-separated numbers, e.g. `0.1,0.2,0.3`.
        #[arg(long)]
        vector: String,
        /// Number of results.
        #[arg(long, default_value_t = 10)]
        k: usize,
        /// Filter, e.g. `year > 2000 AND genre = "scifi"`.
        #[arg(long)]
        filter: Option<String>,
    },
    /// Print one point.
    Get {
        /// Collection name.
        name: String,
        /// Point id (digits mean a numeric id).
        id: String,
    },
    /// Collection statistics.
    Info {
        /// Collection name.
        name: String,
    },
    /// Seal everything into segment files and trim the log.
    Checkpoint,
    /// Check a database: open it (replaying the log) and verify every segment file fully.
    /// With file arguments, verify only those segment files.
    Verify {
        /// Segment files (`seg-*.vxs`); default: every segment of `--data-dir`.
        paths: Vec<PathBuf>,
    },
    /// Print a segment file's metadata.
    Inspect {
        /// Segment file.
        path: PathBuf,
    },
}

type CliResult = Result<(), String>;

fn main() -> ExitCode {
    let cli = Cli::parse();
    match run(cli) {
        Ok(()) => ExitCode::SUCCESS,
        Err(e) => {
            eprintln!("error: {e}");
            ExitCode::FAILURE
        }
    }
}

fn open(dir: &Path) -> Result<(vexa_storage::fs::DirLock, Database), String> {
    let lock = lock_dir(dir).map_err(|e| e.to_string())?;
    let opts = DbOptions {
        background: false, // a short-lived process: seal inside the call
        ..DbOptions::default()
    };
    let db = Database::open(Arc::new(RealFs), dir, opts).map_err(|e| e.to_string())?;
    Ok((lock, db))
}

fn print(v: &Value) {
    println!(
        "{}",
        serde_json::to_string_pretty(v).unwrap_or_else(|_| v.to_string())
    );
}

fn id_json(id: &PointId) -> Value {
    match id {
        PointId::Num(n) => json!(n),
        PointId::Str(s) => json!(s),
    }
}

fn parse_point(v: &Value) -> Result<Point, String> {
    let id = match &v["id"] {
        Value::Number(n) => PointId::Num(n.as_u64().ok_or("ids must be non-negative integers")?),
        Value::String(s) => PointId::Str(s.clone()),
        _ => return Err(format!("point without a valid id: {v}")),
    };
    let vector = v["vector"]
        .as_array()
        .ok_or_else(|| format!("point {id} has no vector"))?
        .iter()
        .map(|x| x.as_f64().map(|f| f as f32))
        .collect::<Option<Vec<f32>>>()
        .ok_or_else(|| format!("point {id}: vector must hold numbers"))?;
    let payload = v.get("payload").filter(|p| !p.is_null()).cloned();
    Ok(Point {
        id,
        vector,
        payload,
    })
}

fn read_points(file: &Path) -> Result<Vec<Point>, String> {
    let text = std::fs::read_to_string(file).map_err(|e| format!("{}: {e}", file.display()))?;
    let values: Vec<Value> = match serde_json::from_str::<Value>(&text) {
        Ok(Value::Object(o)) if o.contains_key("points") => o["points"]
            .as_array()
            .ok_or("\"points\" must be an array")?
            .clone(),
        Ok(Value::Array(a)) => a,
        _ => text
            .lines()
            .filter(|l| !l.trim().is_empty())
            .enumerate()
            .map(|(i, l)| serde_json::from_str(l).map_err(|e| format!("line {}: {e}", i + 1)))
            .collect::<Result<_, _>>()?,
    };
    values.iter().map(parse_point).collect()
}

fn run(cli: Cli) -> CliResult {
    let dir = &cli.data_dir;
    let e = |e: vexa_engine::EngineError| e.to_string();
    match cli.cmd {
        Cmd::List => {
            let (_l, db) = open(dir)?;
            for name in db.list_collections().map_err(e)? {
                println!("{name}");
            }
        }
        Cmd::Create { name, dim, metric } => {
            let metric: Metric = metric.parse().map_err(|x| format!("{x}"))?;
            let (_l, db) = open(dir)?;
            db.create_collection(&name, CollectionConfig::new(dim, metric))
                .map_err(e)?;
            println!("created {name} (dim {dim}, {metric})");
        }
        Cmd::Drop { name } => {
            let (_l, db) = open(dir)?;
            db.drop_collection(&name).map_err(e)?;
            println!("dropped {name}");
        }
        Cmd::Index { name, field, kind } => {
            let kind: IndexKind = kind
                .parse()
                .map_err(|_| "kind must be keyword, numeric or bool".to_string())?;
            let (_l, db) = open(dir)?;
            db.create_index(&name, &field, kind).map_err(e)?;
            println!("indexed {field} ({kind})");
        }
        Cmd::Insert { name, file } => {
            let points = read_points(&file)?;
            let (_l, db) = open(dir)?;
            let n = points.len();
            for chunk in points.chunks(1_000) {
                db.upsert(&name, chunk.to_vec()).map_err(e)?;
            }
            db.checkpoint().map_err(e)?;
            println!("inserted {n} points into {name}");
        }
        Cmd::Search {
            name,
            vector,
            k,
            filter,
        } => {
            let vector = vector
                .split(',')
                .map(|x| x.trim().parse::<f32>())
                .collect::<Result<Vec<f32>, _>>()
                .map_err(|_| "--vector must be comma-separated numbers".to_string())?;
            let mut req = SearchRequest::new(vector, k);
            req.with_payload = true;
            if let Some(f) = filter {
                req.filter = Some(Filter::parse(&f).map_err(|x| format!("filter: {x}"))?);
            }
            let (_l, db) = open(dir)?;
            for h in db.search(&name, &req).map_err(e)? {
                print(&json!({"id": id_json(&h.id), "score": h.score, "payload": h.payload}));
            }
        }
        Cmd::Get { name, id } => {
            let id = id
                .parse::<u64>()
                .map_or_else(|_| PointId::Str(id.clone()), PointId::Num);
            let (_l, db) = open(dir)?;
            match db.get(&name, &id).map_err(e)? {
                Some(r) => {
                    print(&json!({"id": id_json(&r.id), "vector": r.vector, "payload": r.payload}))
                }
                None => return Err(format!("point {id} not found")),
            }
        }
        Cmd::Info { name } => {
            let (_l, db) = open(dir)?;
            let i = db.collection_info(&name).map_err(e)?;
            print(&json!({
                "name": i.name,
                "dim": i.config.dim,
                "metric": i.config.metric.as_str(),
                "points": i.points,
                "segments": i.segments,
                "unsealed_rows": i.growing_rows,
                "deleted_rows": i.deleted_rows,
                "indexes": i.indexes.iter().map(|(f, k)| format!("{f} ({k})")).collect::<Vec<_>>(),
            }));
        }
        Cmd::Checkpoint => {
            let (_l, db) = open(dir)?;
            db.checkpoint().map_err(e)?;
            println!("checkpoint done");
        }
        Cmd::Verify { paths } => {
            let (_lock, paths) = if paths.is_empty() {
                let (lock, db) = open(dir)?; // opening checks the manifest, log and tombstones
                drop(db);
                let mut segs: Vec<PathBuf> = RealFs
                    .list(dir)
                    .map_err(|x| x.to_string())?
                    .into_iter()
                    .filter(|n| parse_segment_file_name(n).is_some())
                    .map(|n| dir.join(n))
                    .collect();
                segs.sort();
                println!("OK   database {} opens cleanly", dir.display());
                (Some(lock), segs)
            } else {
                (None, paths)
            };
            let mut failed = 0;
            for p in &paths {
                match Segment::open(&RealFs, p, Verify::Full) {
                    Ok(s) => println!("OK   {} ({} vectors)", p.display(), s.len()),
                    Err(x) => {
                        failed += 1;
                        println!("FAIL {}: {x}", p.display());
                    }
                }
            }
            if failed > 0 {
                return Err(format!("{failed} segment file(s) failed verification"));
            }
        }
        Cmd::Inspect { path } => {
            let s = Segment::open(&RealFs, &path, Verify::Light).map_err(|x| x.to_string())?;
            let m = s.meta();
            println!(
                "segment {:#x}: {} vectors, dim {}, metric {}",
                m.segment_id, m.count, m.dim, m.metric
            );
            println!(
                "seq range {}..={}, file {} bytes",
                m.min_seq,
                m.max_seq,
                s.file_len()
            );
            match &m.graph {
                Some(g) => println!(
                    "hnsw: M={} M0={} ef_construction={} entry={:?}",
                    g.params.m, g.params.m0, g.params.ef_construction, g.entry
                ),
                None => println!("no graph (exact search)"),
            }
        }
    }
    Ok(())
}
