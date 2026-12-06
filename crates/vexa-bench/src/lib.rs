//! Benchmark harness for Vexa: dataset readers (`fvecs`/`ivecs`/`bvecs`), host metadata for
//! result files, and the measurement routines behind the `vexa-bench` binary.
//!
//! Every result file written by this crate records the hardware, OS, Rust version, git commit and
//! parameters it was produced with (engineering rule 5).
#![forbid(unsafe_code)]

pub mod ann;
pub mod concurrent;
pub mod env;
pub mod filtered;
pub mod io;
pub mod kernels;
pub mod report;

/// Crate version, for diagnostics and `stats` output.
pub const VERSION: &str = env!("CARGO_PKG_VERSION");
