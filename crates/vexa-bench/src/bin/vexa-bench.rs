//! `vexa-bench`: benchmark and dataset tool. Results go to `bench/results/` as JSON + markdown.
#![forbid(unsafe_code)]
#![allow(clippy::print_stdout, clippy::print_stderr)]

use clap::{Parser, Subcommand};
use serde::Serialize;
use std::path::PathBuf;
use std::time::Instant;
use vexa_bench::{env, io, kernels, report};
use vexa_core::{Metric, VectorView};
use vexa_index::FlatIndex;

#[derive(Parser)]
#[command(about = "Vexa benchmark harness")]
struct Cli {
    /// Repository root (for git metadata).
    #[arg(long, default_value = ".")]
    root: PathBuf,
    /// Output directory for results.
    #[arg(long, default_value = "bench/results")]
    out: PathBuf,
    #[command(subcommand)]
    cmd: Cmd,
}

#[derive(Subcommand)]
enum Cmd {
    /// Distance-kernel speed per kernel set and dimension.
    Kernels {
        /// Timed passes per cell.
        #[arg(long, default_value_t = 31)]
        reps: usize,
    },
    /// Exact ground truth with the flat index: writes an .ivecs of the k nearest base ids.
    GroundTruth {
        /// Base vectors (.fvecs).
        #[arg(long)]
        base: PathBuf,
        /// Query vectors (.fvecs).
        #[arg(long)]
        query: PathBuf,
        /// Neighbors per query.
        #[arg(long, default_value_t = 100)]
        k: usize,
        /// Metric: l2, cosine or dot.
        #[arg(long, default_value = "l2")]
        metric: String,
        /// Output .ivecs path.
        #[arg(long)]
        output: PathBuf,
    },
    /// HNSW recall/QPS sweep over ef_search on a synthetic or fvecs dataset.
    Ann(AnnArgs),
    /// Filtered search through the engine across selectivities, indexed and not.
    Filtered {
        /// Points.
        #[arg(long, default_value_t = 100_000)]
        n: usize,
        /// Dimension.
        #[arg(long, default_value_t = 64)]
        dim: usize,
        /// Queries per filter.
        #[arg(long, default_value_t = 300)]
        queries: usize,
        /// Rows per sealed segment.
        #[arg(long, default_value_t = 50_000)]
        seal_threshold: usize,
        /// Data directory (default: a temporary directory).
        #[arg(long)]
        data_dir: Option<PathBuf>,
    },
    /// Concurrent writes and searches, background sealing versus inline.
    Concurrent {
        /// Points loaded before measuring.
        #[arg(long, default_value_t = 50_000)]
        preload: usize,
        /// Dimension.
        #[arg(long, default_value_t = 64)]
        dim: usize,
        /// Batches written while measuring.
        #[arg(long, default_value_t = 100)]
        write_batches: usize,
        /// Points per batch.
        #[arg(long, default_value_t = 1_000)]
        batch: usize,
        /// Rows per sealed segment.
        #[arg(long, default_value_t = 20_000)]
        seal_threshold: usize,
        /// Reader threads.
        #[arg(long, default_value_t = 2)]
        readers: usize,
    },
}

#[derive(clap::Args)]
struct AnnArgs {
    /// `synthetic-clustered`, `synthetic-uniform`, or a directory with base/query/groundtruth
    /// files (SIFT naming `*_base.fvecs` or `base.fvecs`).
    #[arg(long, default_value = "synthetic-clustered")]
    dataset: String,
    /// Metric (ignored for SIFT, which is l2).
    #[arg(long, default_value = "l2")]
    metric: String,
    /// Synthetic: number of base vectors.
    #[arg(long, default_value_t = 100_000)]
    n: usize,
    /// Synthetic: dimension.
    #[arg(long, default_value_t = 128)]
    dim: usize,
    /// Number of queries to use.
    #[arg(long, default_value_t = 1_000)]
    queries: usize,
    /// Limit base vectors read from files.
    #[arg(long)]
    limit: Option<usize>,
    /// HNSW M.
    #[arg(long, default_value_t = 16)]
    m: usize,
    /// ef_construction.
    #[arg(long, default_value_t = 200)]
    ef_construction: usize,
    /// k.
    #[arg(long, default_value_t = 10)]
    k: usize,
    /// ef_search values.
    #[arg(long, value_delimiter = ',', default_value = "10,16,32,64,128,256,512")]
    ef: Vec<usize>,
    /// Result file name (without extension).
    #[arg(long)]
    name: Option<String>,
}

#[derive(Serialize)]
struct AnnReport {
    benchmark: &'static str,
    dataset: String,
    metric: String,
    base_vectors: usize,
    dim: usize,
    queries: usize,
    ground_truth: &'static str,
    host: env::HostInfo,
    build: vexa_bench::ann::BuildResult,
    sweep: Vec<vexa_bench::ann::SweepPoint>,
}

fn load_dataset(a: &AnnArgs) -> Result<vexa_bench::ann::Dataset, Box<dyn std::error::Error>> {
    use vexa_bench::ann::Dataset;
    use vexa_core::synth;
    let metric: Metric = a.metric.parse()?;
    if let Some(kind) = a.dataset.strip_prefix("synthetic-") {
        let base = match kind {
            "clustered" => synth::clustered(a.n, a.dim, (a.n / 1_000).max(10), 0.1, 1),
            "uniform" => synth::uniform(a.n, a.dim, 1),
            other => return Err(format!("unknown synthetic dataset {other}").into()),
        };
        // Queries: perturbed base points from a different seed's sample (in-distribution).
        let mut rng = vexa_core::rng::SeededRng::new(2);
        let mut q = Vec::with_capacity(a.queries * a.dim);
        for _ in 0..a.queries {
            let i = rng.below(a.n as u64) as usize;
            q.extend(
                base[i * a.dim..(i + 1) * a.dim]
                    .iter()
                    .map(|x| x + 0.05 * rng.gaussian() as f32),
            );
        }
        return Ok(Dataset {
            name: format!("{}-{}x{}", a.dataset, a.n, a.dim),
            metric,
            base: io::Matrix {
                dim: a.dim,
                data: base,
            },
            queries: io::Matrix {
                dim: a.dim,
                data: q,
            },
            ground_truth: None,
        });
    }
    let dir = PathBuf::from(&a.dataset);
    let pick = |names: &[&str]| names.iter().map(|n| dir.join(n)).find(|p| p.exists());
    let base = pick(&["sift_base.fvecs", "base.fvecs"]).ok_or("no base fvecs")?;
    let query = pick(&["sift_query.fvecs", "query.fvecs"]).ok_or("no query fvecs")?;
    let gt = pick(&["sift_groundtruth.ivecs", "groundtruth.ivecs"]);
    let base = io::read_fvecs(&base, a.limit)?;
    let queries = io::read_fvecs(&query, Some(a.queries))?;
    // File ground truth is only valid against the full base set.
    let ground_truth = match (gt, a.limit) {
        (Some(p), None) => {
            let m = io::read_ivecs(&p, Some(a.queries))?;
            Some(
                (0..m.rows())
                    .map(|i| m.row(i).iter().map(|&x| x as u32).collect())
                    .collect(),
            )
        }
        _ => None,
    };
    let name = dir
        .file_name()
        .map(|s| s.to_string_lossy().into_owned())
        .unwrap_or_default();
    Ok(Dataset {
        name,
        metric,
        base,
        queries,
        ground_truth,
    })
}

#[derive(Serialize)]
struct ConcurrentReport {
    benchmark: &'static str,
    host: env::HostInfo,
    params: vexa_bench::concurrent::ConcurrentParams,
    results: Vec<vexa_bench::concurrent::ConcurrentPoint>,
}

#[derive(Serialize)]
struct FilteredReport {
    benchmark: &'static str,
    host: env::HostInfo,
    params: vexa_bench::filtered::FilteredParams,
    build: vexa_bench::filtered::FilteredBuild,
    results: Vec<vexa_bench::filtered::FilteredPoint>,
}

#[derive(Serialize)]
struct KernelReport {
    benchmark: &'static str,
    host: env::HostInfo,
    params: kernels::KernelParams,
    results: Vec<kernels::KernelResult>,
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let cli = Cli::parse();
    match cli.cmd {
        Cmd::Kernels { reps } => {
            let params = kernels::KernelParams {
                reps,
                ..Default::default()
            };
            let host = env::host_info(&cli.root);
            eprintln!("measuring kernels on {} ({})", host.cpu, host.simd);
            let results = kernels::run(&params);
            let mut md = format!(
                "# Distance kernels\n\nCPU: {} ({} logical, {} available to the run), {}{}. rustc: {}. commit: {}. \
                 Profile: {}. Pools: hot = {} rows (L1/L2 resident), cold = {} MiB (exceeds L2). \
                 Median of {} interleaved passes; ns/call is per distance evaluation.\n\n",
                host.cpu,
                host.logical_cpus,
                host.cpus_available,
                host.os,
                host.virtualization
                    .as_deref()
                    .map(|v| format!(", {v}"))
                    .unwrap_or_default(),
                host.rustc,
                host.git_commit.as_deref().unwrap_or("unknown"),
                host.profile,
                params.hot_pool_rows,
                params.cold_pool_bytes >> 20,
                params.reps
            );
            let rows: Vec<Vec<String>> = results
                .iter()
                .map(|r| {
                    vec![
                        r.op.clone(),
                        r.dim.to_string(),
                        r.pool.clone(),
                        r.kernels.clone(),
                        format!("{:.1}", r.ns_per_call),
                        format!("{:.2}x", r.speedup_vs_scalar),
                    ]
                })
                .collect();
            md.push_str(&report::table(
                &["op", "dim", "pool", "kernels", "ns/call", "vs scalar"],
                &rows,
            ));
            print!("{md}");
            let rep = KernelReport {
                benchmark: "kernels",
                host,
                params,
                results,
            };
            report::write_result(&cli.out, "kernels", &rep, &md)?;
        }
        Cmd::Ann(a) => {
            use vexa_bench::ann;
            let ds = load_dataset(&a)?;
            let host = env::host_info(&cli.root);
            let dist = vexa_core::Distance::new(ds.metric);
            eprintln!(
                "preparing {} ({} x {})",
                ds.name,
                ds.base.rows(),
                ds.base.dim
            );
            let vectors = ann::prepare_rows(&ds.base, ds.metric);
            let queries = ann::prepare_queries(&ds.queries, ds.metric);
            let want_k = a.k.max(100);
            let (truth, gt_src) = match ds.ground_truth {
                Some(t) if ann::check_truth(&t, &vectors) => (t, "dataset file"),
                _ => {
                    eprintln!("computing exact ground truth with the flat index");
                    (
                        ann::ground_truth(&vectors, &dist, &queries, want_k),
                        "flat index (exact)",
                    )
                }
            };
            let params = vexa_index::HnswParams {
                ef_construction: a.ef_construction,
                ..vexa_index::HnswParams::with_m(a.m)
            };
            eprintln!("building HNSW M={} efc={}", a.m, a.ef_construction);
            let (g, build) = ann::build(&vectors, &dist, params);
            eprintln!("built in {:.1}s", build.build_seconds);
            let sweep = ann::sweep(&g, &vectors, &dist, &queries, &truth, a.k, &a.ef);
            let name = a.name.clone().unwrap_or_else(|| format!("ann-{}", ds.name));
            let mut md = format!(
                "# HNSW sweep: {}\n\n{} base vectors x {} dims, {} queries, metric {}, k={}. \
                 Ground truth: {}. M={}, ef_construction={}, build {:.1}s (sequential). \
                 CPU: {}{}. commit {}.\n\n",
                ds.name,
                vectors.len(),
                ds.base.dim,
                queries.len(),
                ds.metric,
                a.k,
                gt_src,
                a.m,
                a.ef_construction,
                build.build_seconds,
                host.cpu,
                host.virtualization
                    .as_deref()
                    .map(|v| format!(", {v}"))
                    .unwrap_or_default(),
                host.git_commit.as_deref().unwrap_or("unknown"),
            );
            let rows: Vec<Vec<String>> = sweep
                .iter()
                .map(|p| {
                    vec![
                        p.ef_search.to_string(),
                        format!("{:.4}", p.recall_at_1),
                        format!("{:.4}", p.recall_at_k),
                        format!("{:.0}", p.qps_1t),
                        format!("{:.0} ({}t)", p.qps_mt, p.threads),
                        format!("{:.0}", p.p50_us),
                        format!("{:.0}", p.p99_us),
                        format!("{:.0}", p.mean_distance_computations),
                    ]
                })
                .collect();
            md.push_str(&report::table(
                &[
                    "ef",
                    "recall@1",
                    "recall@k",
                    "QPS 1t",
                    "QPS mt",
                    "p50 us",
                    "p99 us",
                    "dist/query",
                ],
                &rows,
            ));
            print!("{md}");
            let rep = AnnReport {
                benchmark: "ann",
                dataset: ds.name,
                metric: ds.metric.to_string(),
                base_vectors: vectors.len(),
                dim: ds.base.dim,
                queries: queries.len(),
                ground_truth: gt_src,
                host,
                build,
                sweep,
            };
            report::write_result(&cli.out, &name, &rep, &md)?;
        }
        Cmd::Filtered {
            n,
            dim,
            queries,
            seal_threshold,
            data_dir,
        } => {
            use vexa_bench::filtered;
            let params = filtered::FilteredParams {
                n,
                dim,
                queries,
                k: 10,
                ef: 64,
                seal_threshold,
                thresholds: vec![1, 10, 100, 500, 1000],
            };
            let tmp = tempfile::tempdir()?;
            let dir = data_dir.unwrap_or_else(|| tmp.path().to_path_buf());
            let host = env::host_info(&cli.root);
            eprintln!("loading {n} x {dim} into {}", dir.display());
            let (build, results) = filtered::run(&params, &dir);
            let mut md = format!(
                "# Filtered search\n\n{n} points x {dim} dims (synthetic clustered), {} sealed \
                 segments (loaded and sealed in {:.1}s), {queries} queries per filter, k=10, \
                 ef=64, one thread pinned. Field `b` has a numeric index, `u` holds the same \
                 values unindexed; buckets are hashed, so the filter is independent of the \
                 clusters. Recall is against exact filtered search. CPU: {}. commit {}.\n\n",
                build.segments,
                build.load_seconds,
                host.cpu,
                host.git_commit.as_deref().unwrap_or("unknown"),
            );
            let rows: Vec<Vec<String>> = results
                .iter()
                .map(|r| {
                    vec![
                        r.filter.clone(),
                        if r.indexed { "yes" } else { "no" }.into(),
                        format!("{:.3}", r.selectivity),
                        format!("{:.4}", r.recall_at_k),
                        format!("{:.0}", r.qps_1t),
                        format!("{:.0}", r.p50_us),
                        format!("{:.0}", r.p99_us),
                        format!("{:.0}", r.mean_distance_computations),
                        r.strategies
                            .iter()
                            .map(|(k, v)| format!("{k}:{v}"))
                            .collect::<Vec<_>>()
                            .join(" "),
                        r.fallbacks.to_string(),
                    ]
                })
                .collect();
            md.push_str(&report::table(
                &[
                    "filter",
                    "indexed",
                    "selectivity",
                    "recall@10",
                    "QPS 1t",
                    "p50 us",
                    "p99 us",
                    "dist/query",
                    "plans (per segment)",
                    "fallbacks",
                ],
                &rows,
            ));
            print!("{md}");
            let rep = FilteredReport {
                benchmark: "filtered",
                host,
                params,
                build,
                results,
            };
            report::write_result(&cli.out, &format!("filtered-{n}x{dim}"), &rep, &md)?;
        }
        Cmd::Concurrent {
            preload,
            dim,
            write_batches,
            batch,
            seal_threshold,
            readers,
        } => {
            use vexa_bench::concurrent;
            let params = concurrent::ConcurrentParams {
                preload,
                dim,
                write_batches,
                batch,
                seal_threshold,
                readers,
            };
            let host = env::host_info(&cli.root);
            let mut results = Vec::new();
            for background in [true, false] {
                let tmp = tempfile::tempdir()?;
                eprintln!("background = {background}");
                results.push(concurrent::run(&params, tmp.path(), background));
            }
            let mut md = format!(
                "# Concurrent writes and searches\n\n{preload} points x {dim} dims preloaded and \
                 sealed, then {write_batches} upsert batches of {batch} new points from one \
                 writer while {readers} reader threads search (k=10, ef=64) without pause. \
                 Segments seal at {seal_threshold} rows; backpressure at 3x that. Fsync \
                 policy `Never`, so the numbers show sealing stalls, not fsync cost. \
                 CPU: {}. commit {}.\n\n",
                host.cpu,
                host.git_commit.as_deref().unwrap_or("unknown"),
            );
            let rows: Vec<Vec<String>> = results
                .iter()
                .map(|r| {
                    vec![
                        r.mode.clone(),
                        format!("{:.0}", r.write_points_per_sec),
                        format!("{:.0}", r.write_p50_us),
                        format!("{:.0}", r.write_p99_us),
                        format!("{:.0}", r.write_max_us),
                        r.searches.to_string(),
                        format!("{:.0}", r.search_p50_us),
                        format!("{:.0}", r.search_p99_us),
                        format!("{:.0}", r.search_p999_us),
                        r.segments_end.to_string(),
                    ]
                })
                .collect();
            md.push_str(&report::table(
                &[
                    "sealing",
                    "points/s written",
                    "write p50 us",
                    "write p99 us",
                    "write max us",
                    "searches",
                    "search p50 us",
                    "search p99 us",
                    "search p99.9 us",
                    "segments at end",
                ],
                &rows,
            ));
            print!("{md}");
            let rep = ConcurrentReport {
                benchmark: "concurrent",
                host,
                params,
                results,
            };
            report::write_result(&cli.out, &format!("concurrent-{preload}x{dim}"), &rep, &md)?;
        }
        Cmd::GroundTruth {
            base,
            query,
            k,
            metric,
            output,
        } => {
            let metric: Metric = metric.parse()?;
            let base = io::read_fvecs(&base, None)?;
            let query = io::read_fvecs(&query, None)?;
            let t = Instant::now();
            let idx = FlatIndex::from_rows(base.dim, metric, &base.data)?;
            let mut out = Vec::with_capacity(query.rows() * k);
            for i in 0..query.rows() {
                let res = idx.search(query.row(i), k)?;
                out.extend(res.iter().map(|n| n.id as i32));
            }
            io::write_ivecs(&output, k, &out)?;
            eprintln!(
                "ground truth for {} queries over {} vectors in {:.1}s",
                query.rows(),
                base.rows(),
                t.elapsed().as_secs_f64()
            );
        }
    }
    Ok(())
}
