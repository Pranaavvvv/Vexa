//! Error type shared by the pure (no I/O) crates.

/// Errors raised by core and index operations.
#[derive(Debug, Clone, PartialEq, thiserror::Error)]
#[non_exhaustive]
pub enum VexaError {
    /// A vector's length does not match the collection dimension.
    #[error("dimension mismatch: expected {expected}, got {got}")]
    DimensionMismatch {
        /// Dimension the collection was created with.
        expected: usize,
        /// Length of the vector that was supplied.
        got: usize,
    },
    /// A vector component is NaN or infinite.
    #[error("vector component {index} is not finite")]
    NonFinite {
        /// Position of the first offending component.
        index: usize,
    },
    /// A zero vector was supplied for the cosine metric, which has no direction.
    #[error("zero vector cannot be used with the cosine metric")]
    ZeroVector,
    /// Any other invalid argument, with a human-readable reason.
    #[error("invalid argument: {0}")]
    InvalidArgument(String),
}

/// Result alias using [`VexaError`].
pub type Result<T> = std::result::Result<T, VexaError>;
