//! Read-only memory maps of immutable files.
//!
//! # Unsafe policy
//!
//! This is the second of the two modules allowed to contain `unsafe` (D002). It has exactly one
//! unsafe operation, `memmap2::Mmap::map`, which is unsafe because the mapped bytes would change
//! (or the process could fault) if another party modified or truncated the file while it is
//! mapped.
//!
//! **Invariant:** Vexa only maps files that are immutable once published: sealed segment files
//! are written to a temporary name, fsynced, renamed into place and never opened for writing
//! again. Replacing a segment always creates a new file; the old file is removed only after every
//! reader holding a [`crate::Region`] on it has dropped it (on Unix an unlinked file stays valid
//! while mapped). External tools modifying the data directory while Vexa runs are outside the
//! supported model, as for every mmap-based database.

use std::fs::File;
use std::io;

/// A read-only memory map.
pub struct ReadOnlyMap {
    map: Option<memmap2::Mmap>,
}

impl ReadOnlyMap {
    /// Maps the whole of `file` read-only. Empty files are represented without a mapping
    /// (mapping zero bytes fails on some platforms).
    pub fn map(file: &File) -> io::Result<ReadOnlyMap> {
        if file.metadata()?.len() == 0 {
            return Ok(ReadOnlyMap { map: None });
        }
        // SAFETY: see the module documentation: the file is an immutable, published Vexa file
        // that is never written or truncated after publication, so the mapping stays valid and
        // its contents stay constant for the lifetime of the map.
        let map = unsafe { memmap2::Mmap::map(file)? };
        Ok(ReadOnlyMap { map: Some(map) })
    }

    /// The mapped bytes (page aligned).
    #[inline]
    pub fn as_slice(&self) -> &[u8] {
        self.map.as_deref().unwrap_or(&[])
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::Write;

    #[test]
    fn maps_file_contents() {
        let dir = tempfile::tempdir().unwrap();
        let p = dir.path().join("f");
        let data: Vec<u8> = (0..10_000u32).map(|i| (i % 251) as u8).collect();
        File::create(&p).unwrap().write_all(&data).unwrap();
        let m = ReadOnlyMap::map(&File::open(&p).unwrap()).unwrap();
        assert_eq!(m.as_slice(), &data[..]);
        assert_eq!(m.as_slice().as_ptr() as usize % 4096, 0, "page aligned");
        let e = dir.path().join("empty");
        File::create(&e).unwrap();
        assert!(
            ReadOnlyMap::map(&File::open(&e).unwrap())
                .unwrap()
                .as_slice()
                .is_empty()
        );
    }
}
