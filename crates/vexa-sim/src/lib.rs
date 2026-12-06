//! Deterministic simulation for Vexa: an in-memory filesystem that models what survives a power
//! failure ([`SimFs`]), and the crash and model-based test harnesses built on it (`tests/`).
#![forbid(unsafe_code)]

pub mod simfs;

pub use simfs::{CrashReport, SimFs};

/// Crate version, for diagnostics and `stats` output.
pub const VERSION: &str = env!("CARGO_PKG_VERSION");
