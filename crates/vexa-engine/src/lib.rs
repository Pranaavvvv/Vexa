//! The Vexa database engine: collections, segments, the write path and recovery, filtered
//! search with a query planner, background sealing and compaction.
#![forbid(unsafe_code)]

mod collection;
pub mod db;
pub mod error;
pub mod filter;
mod growing;
pub mod manifest;
pub mod ops;
pub mod options;
pub mod payload_index;
pub mod planner;
pub mod rowset;
pub mod segment;
mod sync;
pub mod tombstones;

pub use db::{
    CollectionInfo, Database, Hit, MaintenanceJob, Point, Record, RecoveryReport, SearchRequest,
};
pub use error::{EngineError, EngineResult};
pub use filter::Filter;
pub use options::{CollectionConfig, DbOptions, FsyncPolicy};
pub use payload_index::IndexKind;
pub use planner::Explain;
pub use vexa_core::{Metric, PointId};

/// Crate version, for diagnostics and `stats` output.
pub const VERSION: &str = env!("CARGO_PKG_VERSION");
