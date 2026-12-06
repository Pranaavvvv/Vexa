//! Core types, errors, distance metrics, SIMD kernels and quantization.
//!
//! Part of Vexa; see the repository `docs/DESIGN.md`.
// Unsafe policy (docs/DECISIONS.md D002): this crate does not `forbid(unsafe_code)` because
// exactly one module will opt in with `#[allow(unsafe_code)]`. The workspace lint denies it elsewhere.

/// Crate version, for diagnostics and `stats` output.
pub const VERSION: &str = env!("CARGO_PKG_VERSION");

#[cfg(test)]
mod tests {
    #[test]
    fn version_is_set() {
        assert!(!super::VERSION.is_empty());
    }
}
