//! Core types for Vexa: errors, distance metrics, SIMD distance kernels, aligned vector
//! storage, ordering helpers and deterministic test-data generators.
//!
//! On-disk layouts assume a little-endian target (D014); big-endian targets fail to compile.
//!
//! This crate performs no I/O and never reads the wall clock (enforced by `clippy.toml`, D003).
// Unsafe policy (docs/DECISIONS.md D002): this crate does not `forbid(unsafe_code)` because
// exactly one module, `simd`, opts in with `#[allow(unsafe_code)]`. The workspace lint denies
// unsafe code everywhere else in the crate.

pub mod error;
pub mod metric;
pub mod ord;
pub mod point;
pub mod rng;
#[allow(unsafe_code)]
pub mod simd;
pub mod synth;
pub mod vectors;

pub use error::{Result, VexaError};
pub use metric::{Distance, Metric};
pub use ord::{Neighbor, OrdF32, TopK};
pub use point::PointId;
pub use vectors::{AlignedVectors, RowsRef, VectorView};

#[cfg(target_endian = "big")]
compile_error!(
    "Vexa's on-disk formats are little-endian and read zero-copy; big-endian targets are not supported"
);

/// Crate version, for diagnostics and `stats` output.
pub const VERSION: &str = env!("CARGO_PKG_VERSION");
