//! The Vexa database engine: collections, segments, the write path and recovery, filtered
//! search with a query planner, background sealing and compaction.
#![forbid(unsafe_code)]

mod collection;
pub mod db;
pub mod error;
mod growing;
pub mod manifest;
pub mod ops;
pub mod options;
pub mod segment;
pub mod tombstones;

pub use db::{CollectionInfo, Database, Hit, Point, Record, RecoveryReport, SearchRequest};
pub use error::{EngineError, EngineResult};
pub use options::{CollectionConfig, DbOptions, FsyncPolicy};
pub use vexa_core::{Metric, PointId};

/// Crate version, for diagnostics and `stats` output.
pub const VERSION: &str = env!("CARGO_PKG_VERSION");
