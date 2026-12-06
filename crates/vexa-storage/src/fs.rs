//! The filesystem abstraction. All durable I/O in Vexa goes through [`Fs`].
//!
//! Durability contract (what [`RealFs`] provides and the simulator models):
//! * Bytes written to a file are durable only after [`WritableFile::sync`].
//! * A newly created, renamed or removed directory entry is durable only after
//!   [`Fs::sync_dir`] on its parent directory.
//! * [`Fs::rename`] is atomic: after a crash the target holds either the old or the new file.

use crate::bytes::Region;
use crate::error::{StorageError, StorageResult};
use crate::fsutil;
use crate::mmap::ReadOnlyMap;
use std::fs::{File, OpenOptions};
use std::io::Write;
use std::path::{Path, PathBuf};

/// A handle that can fsync a file without exclusive access to its writer (group commit: the
/// fsync runs while other threads keep appending).
pub trait SyncHandle: Send + Sync {
    /// Makes everything written to the file so far durable.
    fn sync(&self) -> StorageResult<()>;
}

/// A file open for appending.
pub trait WritableFile: Send {
    /// A handle for syncing this file from another thread.
    fn sync_handle(&self) -> StorageResult<std::sync::Arc<dyn SyncHandle>>;
    /// Appends `buf`.
    fn write_all(&mut self, buf: &[u8]) -> StorageResult<()>;
    /// Makes everything written so far durable.
    fn sync(&mut self) -> StorageResult<()>;
    /// Current length in bytes.
    fn len(&self) -> u64;
    /// True when empty.
    fn is_empty(&self) -> bool {
        self.len() == 0
    }
}

/// Filesystem operations used by the storage engine.
pub trait Fs: Send + Sync + std::fmt::Debug + 'static {
    /// Creates (or truncates) a file for writing.
    fn create(&self, path: &Path) -> StorageResult<Box<dyn WritableFile>>;
    /// Opens an existing file for appending.
    fn open_append(&self, path: &Path) -> StorageResult<Box<dyn WritableFile>>;
    /// Reads a whole file.
    fn read(&self, path: &Path) -> StorageResult<Vec<u8>>;
    /// Opens an immutable file as a shared, 64-byte aligned region (memory map on real disks).
    fn map(&self, path: &Path) -> StorageResult<Region>;
    /// Truncates a file to `len` bytes and syncs it.
    fn truncate(&self, path: &Path, len: u64) -> StorageResult<()>;
    /// Atomically renames `from` to `to`, replacing `to`.
    fn rename(&self, from: &Path, to: &Path) -> StorageResult<()>;
    /// Removes a file.
    fn remove_file(&self, path: &Path) -> StorageResult<()>;
    /// Creates a directory and its parents.
    fn create_dir_all(&self, path: &Path) -> StorageResult<()>;
    /// Names of the entries in a directory, sorted.
    fn list(&self, dir: &Path) -> StorageResult<Vec<String>>;
    /// Whether a path exists.
    fn exists(&self, path: &Path) -> bool;
    /// Makes directory entry changes in `dir` durable.
    fn sync_dir(&self, dir: &Path) -> StorageResult<()>;
}

/// The operating system's filesystem.
#[derive(Debug, Default, Clone, Copy)]
pub struct RealFs;

struct RealFile {
    file: File,
    path: PathBuf,
    len: u64,
}

struct RealSync {
    file: File,
    path: PathBuf,
}

impl SyncHandle for RealSync {
    fn sync(&self) -> StorageResult<()> {
        self.file
            .sync_data()
            .map_err(|e| StorageError::io(&self.path, e))
    }
}

impl WritableFile for RealFile {
    fn sync_handle(&self) -> StorageResult<std::sync::Arc<dyn SyncHandle>> {
        let file = self
            .file
            .try_clone()
            .map_err(|e| StorageError::io(&self.path, e))?;
        Ok(std::sync::Arc::new(RealSync {
            file,
            path: self.path.clone(),
        }))
    }
    fn write_all(&mut self, buf: &[u8]) -> StorageResult<()> {
        self.file
            .write_all(buf)
            .map_err(|e| StorageError::io(&self.path, e))?;
        self.len += buf.len() as u64;
        Ok(())
    }
    fn sync(&mut self) -> StorageResult<()> {
        self.file
            .sync_data()
            .map_err(|e| StorageError::io(&self.path, e))
    }
    fn len(&self) -> u64 {
        self.len
    }
}

fn io<T>(path: &Path, r: std::io::Result<T>) -> StorageResult<T> {
    r.map_err(|e| StorageError::io(path, e))
}

impl Fs for RealFs {
    fn create(&self, path: &Path) -> StorageResult<Box<dyn WritableFile>> {
        let file = io(path, File::create(path))?;
        Ok(Box::new(RealFile {
            file,
            path: path.into(),
            len: 0,
        }))
    }
    fn open_append(&self, path: &Path) -> StorageResult<Box<dyn WritableFile>> {
        let file = io(path, OpenOptions::new().append(true).open(path))?;
        let len = io(path, file.metadata())?.len();
        Ok(Box::new(RealFile {
            file,
            path: path.into(),
            len,
        }))
    }
    fn read(&self, path: &Path) -> StorageResult<Vec<u8>> {
        io(path, std::fs::read(path))
    }
    fn map(&self, path: &Path) -> StorageResult<Region> {
        let f = io(path, File::open(path))?;
        Ok(Region::mapped(io(path, ReadOnlyMap::map(&f))?))
    }
    fn truncate(&self, path: &Path, len: u64) -> StorageResult<()> {
        let f = io(path, OpenOptions::new().write(true).open(path))?;
        io(path, f.set_len(len))?;
        io(path, f.sync_all())
    }
    fn rename(&self, from: &Path, to: &Path) -> StorageResult<()> {
        io(from, fsutil::rename(from, to))
    }
    fn remove_file(&self, path: &Path) -> StorageResult<()> {
        io(path, std::fs::remove_file(path))
    }
    fn create_dir_all(&self, path: &Path) -> StorageResult<()> {
        io(path, std::fs::create_dir_all(path))
    }
    fn list(&self, dir: &Path) -> StorageResult<Vec<String>> {
        let mut out = Vec::new();
        for e in io(dir, std::fs::read_dir(dir))? {
            let e = io(dir, e)?;
            out.push(e.file_name().to_string_lossy().into_owned());
        }
        out.sort();
        Ok(out)
    }
    fn exists(&self, path: &Path) -> bool {
        path.exists()
    }
    fn sync_dir(&self, dir: &Path) -> StorageResult<()> {
        io(dir, fsutil::sync_dir(dir))
    }
}

/// Writes `data` to `path` atomically and durably: write `path.tmp`, fsync, rename over `path`,
/// fsync the directory. After a crash `path` holds the old or the new content, never a mix.
pub fn write_atomic(fs: &dyn Fs, path: &Path, data: &[u8]) -> StorageResult<()> {
    let tmp = tmp_path(path);
    let mut f = fs.create(&tmp)?;
    f.write_all(data)?;
    f.sync()?;
    drop(f);
    fs.rename(&tmp, path)?;
    fs.sync_dir(parent(path))
}

/// `path` with `.tmp` appended.
pub fn tmp_path(path: &Path) -> PathBuf {
    let mut s = path.as_os_str().to_owned();
    s.push(".tmp");
    PathBuf::from(s)
}

/// Parent directory (or `.`).
pub fn parent(path: &Path) -> &Path {
    path.parent()
        .filter(|p| !p.as_os_str().is_empty())
        .unwrap_or(Path::new("."))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn real_fs_basics() {
        let dir = tempfile::tempdir().unwrap();
        let fs = RealFs;
        let p = dir.path().join("a");
        let mut f = fs.create(&p).unwrap();
        f.write_all(b"hello ").unwrap();
        f.sync().unwrap();
        drop(f);
        let mut f = fs.open_append(&p).unwrap();
        assert_eq!(f.len(), 6);
        f.write_all(b"world").unwrap();
        f.sync_handle().unwrap().sync().unwrap();
        assert_eq!(fs.read(&p).unwrap(), b"hello world");
        assert_eq!(fs.map(&p).unwrap().bytes(), b"hello world");
        fs.truncate(&p, 5).unwrap();
        assert_eq!(fs.read(&p).unwrap(), b"hello");
        write_atomic(&fs, &dir.path().join("b"), b"x").unwrap();
        assert_eq!(fs.list(dir.path()).unwrap(), vec!["a", "b"]);
        fs.rename(&p, &dir.path().join("b")).unwrap();
        assert_eq!(fs.read(&dir.path().join("b")).unwrap(), b"hello");
        fs.remove_file(&dir.path().join("b")).unwrap();
        assert!(!fs.exists(&dir.path().join("b")));
        fs.sync_dir(dir.path()).unwrap();
        assert!(fs.read(&dir.path().join("missing")).is_err());
    }
}

use std::fs::TryLockError;

/// Holds an exclusive lock on a data directory for as long as it is alive, so that two
/// processes (say the server and the CLI) never open the same database at once. The lock is
/// released by the OS when the process exits, even after a crash.
#[derive(Debug)]
pub struct DirLock {
    _file: File,
}

/// Locks `dir` (creating it and its `LOCK` file if needed). Fails if another process holds it.
pub fn lock_dir(dir: &Path) -> std::io::Result<DirLock> {
    std::fs::create_dir_all(dir)?;
    let file = OpenOptions::new()
        .create(true)
        .truncate(false)
        .write(true)
        .open(dir.join("LOCK"))?;
    match file.try_lock() {
        Ok(()) => Ok(DirLock { _file: file }),
        Err(TryLockError::WouldBlock) => Err(std::io::Error::new(
            std::io::ErrorKind::WouldBlock,
            format!("{} is in use by another Vexa process", dir.display()),
        )),
        Err(TryLockError::Error(e)) => Err(e),
    }
}

#[cfg(test)]
mod lock_tests {
    #[test]
    fn second_lock_fails_until_the_first_is_dropped() {
        let dir = tempfile::tempdir().unwrap();
        let a = super::lock_dir(dir.path()).unwrap();
        assert!(super::lock_dir(dir.path()).is_err());
        drop(a);
        super::lock_dir(dir.path()).unwrap();
    }
}
