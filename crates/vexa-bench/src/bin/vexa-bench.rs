//! `vexa-bench`: benchmark and dataset tool. Results go to `bench/results/` as JSON + markdown.
#![forbid(unsafe_code)]
#![allow(clippy::print_stdout, clippy::print_stderr)]

use clap::{Parser, Subcommand};
use serde::Serialize;
use std::path::PathBuf;
use std::time::Instant;
use vexa_bench::{env, io, kernels, report};
use vexa_core::Metric;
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
