//! Engine errors, with stable codes for the API layer.

use vexa_core::VexaError;
use vexa_storage::StorageError;

/// Errors returned by the engine.
#[derive(Debug, thiserror::Error)]
#[non_exhaustive]
pub enum EngineError {
    /// Invalid input (dimension, non-finite values, bad parameters).
    #[error(transparent)]
    Invalid(#[from] VexaError),
    /// Durable storage failed or found corruption.
    #[error(transparent)]
    Storage(#[from] StorageError),
    /// The named collection does not exist.
    #[error("collection '{0}' not found")]
    CollectionNotFound(String),
    /// A collection with that name already exists.
    #[error("collection '{0}' already exists")]
    CollectionExists(String),
    /// The engine is shutting down or a background worker failed.
    #[error("engine unavailable: {0}")]
    Unavailable(String),
    /// A structural invariant check failed (verify).
    #[error("invariant violated: {0}")]
    Invariant(String),
}

impl EngineError {
    /// Stable machine-readable code.
    pub fn code(&self) -> &'static str {
        match self {
            EngineError::Invalid(_) => "invalid_argument",
            EngineError::Storage(e) if e.is_corrupt() => "data_corruption",
            EngineError::Storage(_) => "io_error",
            EngineError::CollectionNotFound(_) => "not_found",
            EngineError::CollectionExists(_) => "already_exists",
            EngineError::Unavailable(_) => "unavailable",
            EngineError::Invariant(_) => "data_corruption",
        }
    }
}

/// Result alias.
pub type EngineResult<T> = Result<T, EngineError>;
