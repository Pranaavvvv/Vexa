//! Vector indexes: exact [`flat`] search and (from M2) the HNSW graph index.
//!
//! Indexes work on prepared vectors (validated, and normalized for cosine; see
//! [`vexa_core::Metric::prepare`]) stored behind [`vexa_core::VectorView`], so the same code
//! searches in-memory rows and memory-mapped segment files.
#![forbid(unsafe_code)]

pub mod flat;
pub mod recall;

pub use flat::FlatIndex;

/// Crate version, for diagnostics and `stats` output.
pub const VERSION: &str = env!("CARGO_PKG_VERSION");
