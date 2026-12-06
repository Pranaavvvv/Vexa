//! Durable storage for Vexa: the [`fs::Fs`] abstraction (real and simulated filesystems),
//! checksummed sectioned files read zero-copy through memory maps, the write-ahead log and the
//! manifest.
//!
//! All durable I/O goes through [`fs::Fs`]; that is what lets `vexa-sim` crash the database at
//! any write, fsync or rename and check recovery.
// Unsafe policy (docs/DECISIONS.md D002): this crate does not `forbid(unsafe_code)` because
// exactly one module, `mmap`, opts in with `#[allow(unsafe_code)]`. The workspace lint denies
// unsafe code everywhere else in the crate.

pub mod bytes;
pub mod checksum;
pub mod codec;
pub mod error;
pub mod fs;
pub mod fsutil;
#[allow(unsafe_code)]
pub mod mmap;
pub mod sectioned;
pub mod wal;

pub use bytes::{AlignedBytes, Region};
pub use error::{StorageError, StorageResult};
pub use fs::{Fs, RealFs, SyncHandle, WritableFile};

/// Crate version, for diagnostics and `stats` output.
pub const VERSION: &str = env!("CARGO_PKG_VERSION");
