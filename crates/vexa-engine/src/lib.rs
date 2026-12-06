//! Collections, upsert/delete/search, payloads, filters, planner, background workers.
//!
//! Part of Vexa; see the repository `docs/DESIGN.md`.
#![forbid(unsafe_code)]

/// Crate version, for diagnostics and `stats` output.
pub const VERSION: &str = env!("CARGO_PKG_VERSION");

#[cfg(test)]
mod tests {
    #[test]
    fn version_is_set() {
        assert!(!super::VERSION.is_empty());
    }
}
