//! Sectioned files: the container format for immutable segment files.
//!
//! ```text
//! offset 0   header (64 bytes)
//!            magic[8] = "VEXASEG\0" | version u32 | file_kind u32 | reserved (48 bytes, zero)
//! offset 64  section 0 data, then padding to a 64-byte boundary
//!            section 1 data, ...
//! table      section_count entries of 32 bytes:
//!            kind u32 | reserved u32 | offset u64 | len u64 | crc32c u32 | reserved u32
//! trailer    (24 bytes, the last bytes of the file)
//!            table_offset u64 | section_count u32 | table_crc32c u32 | end_magic[8] = "VEXAEND\0"
//! ```
//!
//! Every section starts 64-byte aligned, so an mmap'd file can be cast to `&[f32]` / `&[u32]`
//! in place (D009). The trailer is written last: a file without a valid trailer is incomplete
//! and is rejected (and removed by recovery). The table carries a checksum per section; the
//! table itself and the header are checked at open, sections when first read or by `verify`.
//! Reserved header bytes and alignment padding must be zero, so every byte of the file is
//! covered by some check: a single flipped byte anywhere is detected (tested exhaustively).

use crate::bytes::Region;
use crate::checksum::crc32c;
use crate::error::{StorageError, StorageResult};
use crate::fs::{Fs, WritableFile};
use std::path::{Path, PathBuf};

/// File magic.
pub const MAGIC: [u8; 8] = *b"VEXASEG\0";
/// Trailer magic.
pub const END_MAGIC: [u8; 8] = *b"VEXAEND\0";
/// Current container version.
pub const VERSION: u32 = 1;
/// Header size.
pub const HEADER_LEN: usize = 64;
/// Section alignment.
pub const ALIGN: usize = 64;
const ENTRY_LEN: usize = 32;
const TRAILER_LEN: usize = 24;
/// Upper bound on sections per file (guards against absurd tables in corrupt files).
pub const MAX_SECTIONS: usize = 256;

/// A section's location and checksum.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct SectionEntry {
    /// Caller-defined section kind.
    pub kind: u32,
    /// Byte offset in the file.
    pub offset: u64,
    /// Length in bytes.
    pub len: u64,
    /// CRC32C of the section bytes.
    pub crc: u32,
}

/// Streams sections to a file.
pub struct SectionedWriter {
    file: Box<dyn WritableFile>,
    path: PathBuf,
    entries: Vec<SectionEntry>,
    pos: u64,
}

impl SectionedWriter {
    /// Creates `path` and writes the header.
    pub fn create(fs: &dyn Fs, path: &Path, file_kind: u32) -> StorageResult<SectionedWriter> {
        let mut file = fs.create(path)?;
        let mut header = [0u8; HEADER_LEN];
        header[..8].copy_from_slice(&MAGIC);
        header[8..12].copy_from_slice(&VERSION.to_le_bytes());
        header[12..16].copy_from_slice(&file_kind.to_le_bytes());
        file.write_all(&header)?;
        Ok(SectionedWriter {
            file,
            path: path.into(),
            entries: Vec::new(),
            pos: HEADER_LEN as u64,
        })
    }

    /// Appends a section. Kinds must be unique within a file.
    pub fn section(&mut self, kind: u32, data: &[u8]) -> StorageResult<()> {
        assert!(
            self.entries.iter().all(|e| e.kind != kind),
            "duplicate section kind {kind}"
        );
        assert!(self.entries.len() < MAX_SECTIONS, "too many sections");
        self.entries.push(SectionEntry {
            kind,
            offset: self.pos,
            len: data.len() as u64,
            crc: crc32c(data),
        });
        self.file.write_all(data)?;
        self.pos += data.len() as u64;
        self.pad()
    }

    fn pad(&mut self) -> StorageResult<()> {
        let rem = (self.pos % ALIGN as u64) as usize;
        if rem != 0 {
            let zeros = [0u8; ALIGN];
            self.file.write_all(&zeros[..ALIGN - rem])?;
            self.pos += (ALIGN - rem) as u64;
        }
        Ok(())
    }

    /// Writes the table and trailer and fsyncs the file. The caller publishes it (rename +
    /// directory fsync).
    pub fn finish(mut self) -> StorageResult<()> {
        let table_offset = self.pos;
        let mut table = Vec::with_capacity(self.entries.len() * ENTRY_LEN);
        for e in &self.entries {
            table.extend_from_slice(&e.kind.to_le_bytes());
            table.extend_from_slice(&0u32.to_le_bytes());
            table.extend_from_slice(&e.offset.to_le_bytes());
            table.extend_from_slice(&e.len.to_le_bytes());
            table.extend_from_slice(&e.crc.to_le_bytes());
            table.extend_from_slice(&0u32.to_le_bytes());
        }
        let mut trailer = Vec::with_capacity(TRAILER_LEN);
        trailer.extend_from_slice(&table_offset.to_le_bytes());
        trailer.extend_from_slice(&(self.entries.len() as u32).to_le_bytes());
        trailer.extend_from_slice(&crc32c(&table).to_le_bytes());
        trailer.extend_from_slice(&END_MAGIC);
        self.file.write_all(&table)?;
        self.file.write_all(&trailer)?;
        self.file.sync()
    }

    /// Path being written.
    pub fn path(&self) -> &Path {
        &self.path
    }
}

/// An opened, structurally validated sectioned file.
#[derive(Debug, Clone)]
pub struct SectionedFile {
    region: Region,
    path: PathBuf,
    file_kind: u32,
    entries: Vec<SectionEntry>,
}

fn le_u32(b: &[u8]) -> u32 {
    u32::from_le_bytes(b.try_into().expect("4 bytes"))
}

fn le_u64(b: &[u8]) -> u64 {
    u64::from_le_bytes(b.try_into().expect("8 bytes"))
}

impl SectionedFile {
    /// Maps and validates a file: header, trailer, table checksum and section bounds.
    /// Section checksums are not checked here (see [`SectionedFile::section_verified`]).
    pub fn open(fs: &dyn Fs, path: &Path) -> StorageResult<SectionedFile> {
        let region = fs.map(path)?;
        SectionedFile::parse(region, path)
    }

    /// Validates an already loaded region.
    pub fn parse(region: Region, path: &Path) -> StorageResult<SectionedFile> {
        let bad = |r: String| StorageError::corrupt(path, r);
        let b = region.bytes();
        if b.len() < HEADER_LEN + TRAILER_LEN {
            return Err(bad(format!("file too short ({} bytes)", b.len())));
        }
        if b[..8] != MAGIC {
            return Err(bad("bad magic".into()));
        }
        let version = le_u32(&b[8..12]);
        if version != VERSION {
            return Err(bad(format!(
                "unsupported version {version} (expected {VERSION})"
            )));
        }
        let file_kind = le_u32(&b[12..16]);
        if b[16..HEADER_LEN].iter().any(|&x| x != 0) {
            return Err(bad("reserved header bytes are not zero".into()));
        }
        let t = &b[b.len() - TRAILER_LEN..];
        if t[16..24] != END_MAGIC {
            return Err(bad("missing trailer (incomplete file)".into()));
        }
        let table_offset = le_u64(&t[0..8]);
        let count = le_u32(&t[8..12]) as usize;
        let table_crc = le_u32(&t[12..16]);
        if count > MAX_SECTIONS {
            return Err(bad(format!("{count} sections exceeds limit")));
        }
        let table_end = (b.len() - TRAILER_LEN) as u64;
        if table_offset.checked_add((count * ENTRY_LEN) as u64) != Some(table_end) {
            return Err(bad(
                "section table location inconsistent with file size".into()
            ));
        }
        let table = &b[table_offset as usize..table_end as usize];
        if crc32c(table) != table_crc {
            return Err(bad("section table checksum mismatch".into()));
        }
        let mut entries: Vec<SectionEntry> = Vec::with_capacity(count);
        let mut prev_end = HEADER_LEN as u64;
        for chunk in table.as_chunks::<ENTRY_LEN>().0 {
            let e = SectionEntry {
                kind: le_u32(&chunk[0..4]),
                offset: le_u64(&chunk[8..16]),
                len: le_u64(&chunk[16..24]),
                crc: le_u32(&chunk[24..28]),
            };
            let end = e.offset.checked_add(e.len);
            if !e.offset.is_multiple_of(ALIGN as u64)
                || e.offset < prev_end
                || end.is_none_or(|end| end > table_offset)
            {
                return Err(bad(format!("section {} has invalid bounds", e.kind)));
            }
            if entries.iter().any(|x| x.kind == e.kind) {
                return Err(bad(format!("duplicate section {}", e.kind)));
            }
            if b[prev_end as usize..e.offset as usize]
                .iter()
                .any(|&x| x != 0)
            {
                return Err(bad(format!("non-zero padding before section {}", e.kind)));
            }
            prev_end = end.unwrap_or(u64::MAX);
            entries.push(e);
        }
        if b[prev_end as usize..table_offset as usize]
            .iter()
            .any(|&x| x != 0)
        {
            return Err(bad("non-zero padding before section table".into()));
        }
        Ok(SectionedFile {
            region,
            path: path.into(),
            file_kind,
            entries,
        })
    }

    /// Caller-defined file kind from the header.
    pub fn file_kind(&self) -> u32 {
        self.file_kind
    }

    /// Section entries in file order.
    pub fn entries(&self) -> &[SectionEntry] {
        &self.entries
    }

    /// The backing region.
    pub fn region(&self) -> &Region {
        &self.region
    }

    /// Path the file was opened from.
    pub fn path(&self) -> &Path {
        &self.path
    }

    /// Total size in bytes.
    pub fn len(&self) -> usize {
        self.region.len()
    }

    /// True for an empty file (never the case for a valid one).
    pub fn is_empty(&self) -> bool {
        self.region.is_empty()
    }

    fn entry(&self, kind: u32) -> Option<&SectionEntry> {
        self.entries.iter().find(|e| e.kind == kind)
    }

    /// Bytes of section `kind` without checksum verification (bounds were checked at open).
    pub fn section(&self, kind: u32) -> Option<&[u8]> {
        self.entry(kind)
            .map(|e| &self.region.bytes()[e.offset as usize..(e.offset + e.len) as usize])
    }

    /// Bytes of section `kind` after verifying its checksum.
    pub fn section_verified(&self, kind: u32) -> StorageResult<Option<&[u8]>> {
        let Some(e) = self.entry(kind) else {
            return Ok(None);
        };
        let data = &self.region.bytes()[e.offset as usize..(e.offset + e.len) as usize];
        if crc32c(data) != e.crc {
            return Err(StorageError::corrupt(
                &self.path,
                format!("section {kind} checksum mismatch"),
            ));
        }
        Ok(Some(data))
    }

    /// Verifies every section checksum.
    pub fn verify_all(&self) -> StorageResult<()> {
        for e in &self.entries {
            self.section_verified(e.kind)?;
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::bytes::Region;
    use crate::fs::RealFs;

    fn sample(dir: &Path) -> PathBuf {
        let p = dir.join("f.vxs");
        let mut w = SectionedWriter::create(&RealFs, &p, 7).unwrap();
        w.section(1, b"hello").unwrap();
        w.section(2, &[]).unwrap();
        w.section(3, &vec![9u8; 1000]).unwrap();
        w.finish().unwrap();
        p
    }

    #[test]
    fn round_trip_alignment_and_checksums() {
        let dir = tempfile::tempdir().unwrap();
        let p = sample(dir.path());
        let f = SectionedFile::open(&RealFs, &p).unwrap();
        assert_eq!(f.file_kind(), 7);
        assert_eq!(f.section(1).unwrap(), b"hello");
        assert_eq!(f.section(2).unwrap(), b"");
        assert_eq!(
            f.section_verified(3).unwrap().unwrap(),
            &vec![9u8; 1000][..]
        );
        assert!(f.section(4).is_none());
        for e in f.entries() {
            assert_eq!(e.offset % 64, 0);
            assert_eq!(f.section(e.kind).unwrap().as_ptr() as usize % 64, 0);
        }
        f.verify_all().unwrap();
    }

    #[test]
    fn every_truncation_is_rejected() {
        let dir = tempfile::tempdir().unwrap();
        let p = sample(dir.path());
        let bytes = std::fs::read(&p).unwrap();
        for cut in 0..bytes.len() {
            let r = Region::owned(crate::bytes::AlignedBytes::from_slice(&bytes[..cut]));
            assert!(
                SectionedFile::parse(r, &p).is_err(),
                "truncation at {cut} accepted"
            );
        }
    }

    #[test]
    fn every_byte_flip_is_detected() {
        let dir = tempfile::tempdir().unwrap();
        let p = sample(dir.path());
        let bytes = std::fs::read(&p).unwrap();
        for i in 0..bytes.len() {
            for flip in [0x01u8, 0x80, 0xFF] {
                let mut b = bytes.clone();
                b[i] ^= flip;
                let r = Region::owned(crate::bytes::AlignedBytes::from_slice(&b));
                let detected = match SectionedFile::parse(r, &p) {
                    Err(_) => true,
                    // the file kind is checked by the caller against what it expects
                    Ok(f) => f.file_kind() != 7 || f.verify_all().is_err(),
                };
                assert!(detected, "flip {flip:#x} at byte {i} not detected");
            }
        }
    }
}
