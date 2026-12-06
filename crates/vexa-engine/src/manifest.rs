//! The manifest: the catalog and the set of live segments, replaced atomically.
//!
//! File `MANIFEST` (little-endian): magic `VEXAMAN\0`, version u32, generation u64, seq u64,
//! next segment id u64, next collection id u64, collection count u32, then per collection: id
//! u64, name (u32 length + UTF-8), config, persisted_upto u64, segment count u32, per
//! segment: id u64, rows u64, deleted u64, then index count u32, per index: field (u32 length +
//! UTF-8), kind u8. A CRC32C u32 of everything before it ends the file.
//!
//! `seq`: every catalog operation (create, drop) with a sequence number `<= seq` is reflected.
//! `persisted_upto`: every data operation on the collection with a sequence number `<=` it is
//! in the collection's segments and tombstone files.

use crate::options::{CollectionConfig, MAX_NAME_LEN};
use crate::payload_index::IndexKind;
use std::path::Path;
use vexa_storage::checksum::crc32c;
use vexa_storage::codec::{DecodeError, Decoder, Encoder};
use vexa_storage::fs::write_atomic;
use vexa_storage::{Fs, StorageError, StorageResult};

/// File name.
pub const FILE_NAME: &str = "MANIFEST";
/// Magic.
pub const MAGIC: [u8; 8] = *b"VEXAMAN\0";
/// Format version (2: payload indexes).
pub const VERSION: u32 = 2;

/// A segment referenced by the manifest.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SegmentEntry {
    /// Segment id.
    pub id: u64,
    /// Rows in the segment file.
    pub rows: u64,
    /// Deleted rows recorded in the tombstone file at the time of writing (the file may be
    /// ahead, never behind).
    pub deleted: u64,
}

/// A collection in the catalog.
#[derive(Debug, Clone, PartialEq)]
pub struct CollectionEntry {
    /// Collection id.
    pub id: u64,
    /// Name.
    pub name: String,
    /// Configuration.
    pub config: CollectionConfig,
    /// Data operations up to this sequence number are persisted in segments.
    pub persisted_upto: u64,
    /// Segments, oldest first.
    pub segments: Vec<SegmentEntry>,
    /// Indexed payload fields.
    pub indexes: Vec<(String, IndexKind)>,
}

/// The manifest contents.
#[derive(Debug, Clone, PartialEq)]
pub struct Manifest {
    /// Incremented on every write.
    pub generation: u64,
    /// Catalog operations up to this sequence number are reflected.
    pub seq: u64,
    /// Next segment id to assign.
    pub next_segment_id: u64,
    /// Next collection id to assign.
    pub next_collection_id: u64,
    /// Collections.
    pub collections: Vec<CollectionEntry>,
}

impl Default for Manifest {
    fn default() -> Self {
        Manifest {
            generation: 0,
            seq: 0,
            next_segment_id: 1,
            next_collection_id: 1,
            collections: Vec::new(),
        }
    }
}

fn de(e: DecodeError) -> String {
    e.0
}

impl Manifest {
    /// WAL replay floor: records at or below it are reflected in the manifest and segments.
    pub fn wal_floor(&self) -> u64 {
        self.collections
            .iter()
            .map(|c| c.persisted_upto)
            .fold(self.seq, u64::min)
    }

    /// Serializes.
    pub fn encode(&self) -> Vec<u8> {
        let mut e = Encoder::new();
        e.bytes(&MAGIC)
            .u32(VERSION)
            .u64(self.generation)
            .u64(self.seq)
            .u64(self.next_segment_id)
            .u64(self.next_collection_id)
            .u32(self.collections.len() as u32);
        for c in &self.collections {
            e.u64(c.id).str(&c.name);
            c.config.encode(&mut e);
            e.u64(c.persisted_upto).u32(c.segments.len() as u32);
            for s in &c.segments {
                e.u64(s.id).u64(s.rows).u64(s.deleted);
            }
            e.u32(c.indexes.len() as u32);
            for (f, k) in &c.indexes {
                e.str(f).u8(k.code());
            }
        }
        let mut b = e.finish();
        let crc = crc32c(&b);
        b.extend_from_slice(&crc.to_le_bytes());
        b
    }

    /// Parses and checks.
    pub fn decode(b: &[u8]) -> Result<Manifest, String> {
        let body_len = b.len().checked_sub(4).ok_or("file too short")?;
        let (body, crc) = b.split_at(body_len);
        if crc32c(body).to_le_bytes() != crc {
            return Err("checksum mismatch".into());
        }
        let mut d = Decoder::new(body);
        if d.take(8).map_err(de)? != MAGIC {
            return Err("bad magic".into());
        }
        let version = d.u32().map_err(de)?;
        if version != VERSION {
            return Err(format!("unsupported manifest version {version}"));
        }
        let mut m = Manifest {
            generation: d.u64().map_err(de)?,
            seq: d.u64().map_err(de)?,
            next_segment_id: d.u64().map_err(de)?,
            next_collection_id: d.u64().map_err(de)?,
            collections: Vec::new(),
        };
        let n = d.u32().map_err(de)?;
        for _ in 0..n {
            let id = d.u64().map_err(de)?;
            let name = d.str(MAX_NAME_LEN).map_err(de)?.to_owned();
            let config = CollectionConfig::decode(&mut d)?;
            let persisted_upto = d.u64().map_err(de)?;
            let ns = d.u32().map_err(de)?;
            let mut segments = Vec::new();
            for _ in 0..ns {
                segments.push(SegmentEntry {
                    id: d.u64().map_err(de)?,
                    rows: d.u64().map_err(de)?,
                    deleted: d.u64().map_err(de)?,
                });
            }
            let ni = d.u32().map_err(de)?;
            let mut indexes = Vec::new();
            for _ in 0..ni {
                let f = d.str(crate::filter::MAX_FIELD_LEN).map_err(de)?.to_owned();
                let k = d.u8().map_err(de)?;
                let k = IndexKind::from_code(k).ok_or(format!("unknown index kind {k}"))?;
                indexes.push((f, k));
            }
            m.collections.push(CollectionEntry {
                id,
                name,
                config,
                persisted_upto,
                segments,
                indexes,
            });
        }
        d.finish().map_err(de)?;
        m.check()?;
        Ok(m)
    }

    fn check(&self) -> Result<(), String> {
        let mut names = std::collections::HashSet::new();
        let mut ids = std::collections::HashSet::new();
        let mut segs = std::collections::HashSet::new();
        for c in &self.collections {
            if !names.insert(&c.name) || !ids.insert(c.id) || c.id >= self.next_collection_id {
                return Err(format!(
                    "collection {} duplicated or id out of range",
                    c.name
                ));
            }
            for s in &c.segments {
                if !segs.insert(s.id) || s.id >= self.next_segment_id || s.deleted > s.rows {
                    return Err(format!("segment {} duplicated or out of range", s.id));
                }
            }
        }
        Ok(())
    }

    /// Reads `dir/MANIFEST`, or `None` if there is none.
    pub fn load(fs: &dyn Fs, dir: &Path) -> StorageResult<Option<Manifest>> {
        let path = dir.join(FILE_NAME);
        if !fs.exists(&path) {
            return Ok(None);
        }
        let b = fs.read(&path)?;
        Manifest::decode(&b)
            .map(Some)
            .map_err(|r| StorageError::corrupt(&path, r))
    }

    /// Writes `dir/MANIFEST` atomically and durably.
    pub fn store(&self, fs: &dyn Fs, dir: &Path) -> StorageResult<()> {
        write_atomic(fs, &dir.join(FILE_NAME), &self.encode())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use vexa_core::Metric;

    #[test]
    fn round_trip_and_corruption() {
        let m = Manifest {
            generation: 3,
            seq: 40,
            next_segment_id: 5,
            next_collection_id: 3,
            collections: vec![CollectionEntry {
                id: 2,
                name: "a".into(),
                config: CollectionConfig::new(8, Metric::L2),
                persisted_upto: 33,
                segments: vec![
                    SegmentEntry {
                        id: 1,
                        rows: 10,
                        deleted: 2,
                    },
                    SegmentEntry {
                        id: 4,
                        rows: 3,
                        deleted: 0,
                    },
                ],
                indexes: vec![("lang".into(), IndexKind::Keyword)],
            }],
        };
        let b = m.encode();
        assert_eq!(Manifest::decode(&b).unwrap(), m);
        assert_eq!(m.wal_floor(), 33);
        for i in 0..b.len() {
            let mut c = b.clone();
            c[i] ^= 1;
            assert!(Manifest::decode(&c).is_err(), "flip at {i}");
        }
        for cut in 0..b.len() {
            assert!(Manifest::decode(&b[..cut]).is_err());
        }
    }
}
