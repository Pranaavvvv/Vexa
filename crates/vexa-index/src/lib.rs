//! Vector indexes: exact [`flat`] search and the [`hnsw`] graph index.
//!
//! Indexes work on prepared vectors (validated, and normalized for cosine; see
//! [`vexa_core::Metric::prepare`]) stored behind [`vexa_core::VectorView`], so the same code
//! searches in-memory rows and memory-mapped segment files.
#![forbid(unsafe_code)]

pub mod flat;
pub mod hnsw;
pub mod recall;

pub use flat::FlatIndex;
pub use hnsw::{GraphLinks, HnswGraph, HnswParams};

/// Crate version, for diagnostics and `stats` output.
pub const VERSION: &str = env!("CARGO_PKG_VERSION");
