//! The Vexa database engine: collections, segments, the write path and recovery, filtered
//! search with a query planner, background sealing and compaction.
#![forbid(unsafe_code)]

pub mod error;
pub mod segment;

pub use error::{EngineError, EngineResult};

/// Crate version, for diagnostics and `stats` output.
pub const VERSION: &str = env!("CARGO_PKG_VERSION");
