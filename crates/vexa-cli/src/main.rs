//! `vexa-cli`: administration and query tool.
//!
//! M3 provides `verify` and `inspect` for segment files; the remaining commands arrive with the
//! server API in M8.
#![forbid(unsafe_code)]
#![allow(clippy::print_stdout, clippy::print_stderr)]

use clap::{Parser, Subcommand};
use std::path::PathBuf;
use std::process::ExitCode;
use vexa_engine::segment::{Segment, Verify};
use vexa_storage::RealFs;

#[derive(Parser)]
#[command(name = "vexa-cli", about = "Vexa administration tool", version)]
struct Cli {
    #[command(subcommand)]
    cmd: Cmd,
}

#[derive(Subcommand)]
enum Cmd {
    /// Verify every checksum and structural invariant of segment files.
    Verify {
        /// Segment files (`seg-*.vxs`).
        paths: Vec<PathBuf>,
    },
    /// Print a segment's metadata and section table.
    Inspect {
        /// Segment file.
        path: PathBuf,
    },
}

fn main() -> ExitCode {
    let cli = Cli::parse();
    match cli.cmd {
        Cmd::Verify { paths } => {
            let mut failed = 0;
            for p in &paths {
                match Segment::open(&RealFs, p, Verify::Full) {
                    Ok(s) => println!("OK   {} ({} vectors)", p.display(), s.len()),
                    Err(e) => {
                        failed += 1;
                        println!("FAIL {}: {e}", p.display());
                    }
                }
            }
            if failed == 0 {
                ExitCode::SUCCESS
            } else {
                ExitCode::FAILURE
            }
        }
        Cmd::Inspect { path } => match Segment::open(&RealFs, &path, Verify::Light) {
            Ok(s) => {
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
                ExitCode::SUCCESS
            }
            Err(e) => {
                eprintln!("{e}");
                ExitCode::FAILURE
            }
        },
    }
}
