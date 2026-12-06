//! The platform-specific parts of durability, in one place.
//!
//! * **Directory fsync.** After creating, renaming or removing a file, the directory entry is
//!   durable only once the directory itself is fsynced (POSIX). On Linux and macOS this opens the
//!   directory and calls `fsync`. On Windows a directory cannot be opened with `std` and NTFS
//!   journals metadata changes, so this is a no-op there (documented in D013).
//! * **File fsync.** `File::sync_all`; on macOS this is `fcntl(F_FULLFSYNC)` in recent Rust
//!   versions, which flushes the drive cache too.
//! * **Atomic rename.** `std::fs::rename` replaces the target atomically on POSIX and uses
//!   `MoveFileExW(MOVEFILE_REPLACE_EXISTING)` on Windows.

use std::io;
use std::path::Path;

/// Makes the directory's entries (creations, renames, removals) durable.
pub fn sync_dir(dir: &Path) -> io::Result<()> {
    #[cfg(unix)]
    {
        std::fs::File::open(dir)?.sync_all()
    }
    #[cfg(not(unix))]
    {
        let _ = dir;
        Ok(())
    }
}

/// Atomically replaces `to` with `from`.
pub fn rename(from: &Path, to: &Path) -> io::Result<()> {
    std::fs::rename(from, to)
}
