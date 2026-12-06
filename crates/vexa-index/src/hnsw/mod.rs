//! Hierarchical Navigable Small World graphs (Malkov & Yashunin, 2016), written from scratch.
//!
//! * [`HnswParams`]: `M`, `M0 = 2M`, `ef_construction`, level multiplier `1/ln(M)`, seed.
//! * [`HnswGraph`]: the mutable in-memory graph and its sequential, deterministic builder.
//! * [`GraphLinks`]: read-only adjacency. Search is written against this trait so the same code
//!   runs on the in-memory graph and on a memory-mapped segment (M3).
//! * [`search`]: greedy descent through the upper layers, then a beam search on layer 0, with an
//!   optional filter (non-matching nodes are traversed but never returned).

mod build;
mod frozen;
mod graph;
mod params;
mod search;

pub use frozen::GraphRef;
pub use graph::{GraphLinks, HnswGraph, InvariantViolation, MAX_LEVEL, check_links};
pub use params::HnswParams;
pub use search::{SearchStats, search, search_layer_for_tests};

#[cfg(test)]
mod tests;
