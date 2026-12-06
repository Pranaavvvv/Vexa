//! Per-segment deletion bitsets and their files (`seg-<id>.del`).
//!
//! File layout (little-endian): magic `VEXADEL\0`, version u32, segment id u64, rows u64,
//! deleted count u64, `ceil(rows / 64)` u64 words, CRC32C u32 of everything before it.

use vexa_storage::checksum::crc32c;
use vexa_storage::codec::{Decoder, Encoder};

/// File magic.
pub const MAGIC: [u8; 8] = *b"VEXADEL\0";
/// Format version.
pub const VERSION: u32 = 1;

/// `seg-<id>.del`
pub fn file_name(segment_id: u64) -> String {
    format!("seg-{segment_id:016x}.del")
}

/// Parses a tombstone file name.
pub fn parse_file_name(name: &str) -> Option<u64> {
    let hex = name.strip_prefix("seg-")?.strip_suffix(".del")?;
    (hex.len() == 16)
        .then(|| u64::from_str_radix(hex, 16).ok())
        .flatten()
}

/// A deletion bitset over a segment's rows.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Tombstones {
    words: Vec<u64>,
    rows: usize,
    count: usize,
}

impl Tombstones {
    /// No deletions.
    pub fn new(rows: usize) -> Tombstones {
        Tombstones {
            words: vec![0; rows.div_ceil(64)],
            rows,
            count: 0,
        }
    }

    /// Whether `row` is deleted.
    #[inline]
    pub fn is_deleted(&self, row: u32) -> bool {
        let r = row as usize;
        self.words[r / 64] >> (r % 64) & 1 == 1
    }

    /// Marks `row` deleted; returns false if it already was.
    pub fn set(&mut self, row: u32) -> bool {
        let r = row as usize;
        let bit = 1u64 << (r % 64);
        let w = &mut self.words[r / 64];
        if *w & bit != 0 {
            return false;
        }
        *w |= bit;
        self.count += 1;
        true
    }

    /// Number of deleted rows.
    pub fn count(&self) -> usize {
        self.count
    }

    /// Number of rows covered.
    pub fn rows(&self) -> usize {
        self.rows
    }

    /// Serializes the file contents.
    pub fn encode(&self, segment_id: u64) -> Vec<u8> {
        let mut e = Encoder::new();
        e.bytes(&MAGIC)
            .u32(VERSION)
            .u64(segment_id)
            .u64(self.rows as u64)
            .u64(self.count as u64);
        for &w in &self.words {
            e.u64(w);
        }
        let mut b = e.finish();
        let crc = crc32c(&b);
        b.extend_from_slice(&crc.to_le_bytes());
        b
    }

    /// Parses and checks a file for `segment_id` with `rows` rows.
    pub fn decode(b: &[u8], segment_id: u64, rows: usize) -> Result<Tombstones, String> {
        let body_len = b.len().checked_sub(4).ok_or("file too short")?;
        let (body, crc) = b.split_at(body_len);
        if crc32c(body).to_le_bytes() != crc {
            return Err("checksum mismatch".into());
        }
        let mut d = Decoder::new(body);
        let e = |e: vexa_storage::codec::DecodeError| e.0;
        if d.take(8).map_err(e)? != MAGIC || d.u32().map_err(e)? != VERSION {
            return Err("bad magic or version".into());
        }
        if d.u64().map_err(e)? != segment_id || d.u64().map_err(e)? != rows as u64 {
            return Err("segment id or row count does not match".into());
        }
        let count = d.u64().map_err(e)? as usize;
        let mut t = Tombstones::new(rows);
        for w in &mut t.words {
            *w = d.u64().map_err(e)?;
        }
        d.finish().map_err(e)?;
        if !rows.is_multiple_of(64) && t.words.last().is_some_and(|w| w >> (rows % 64) != 0) {
            return Err("bits set past the last row".into());
        }
        t.count = t.words.iter().map(|w| w.count_ones() as usize).sum();
        if t.count != count {
            return Err("deleted count does not match the bitset".into());
        }
        Ok(t)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn round_trip_and_corruption() {
        let mut t = Tombstones::new(130);
        assert!(t.set(0));
        assert!(t.set(129));
        assert!(!t.set(129));
        assert_eq!(t.count(), 2);
        let b = t.encode(9);
        assert_eq!(Tombstones::decode(&b, 9, 130).unwrap(), t);
        assert!(Tombstones::decode(&b, 8, 130).is_err());
        assert!(Tombstones::decode(&b, 9, 131).is_err());
        for i in 0..b.len() {
            let mut c = b.clone();
            c[i] ^= 0x10;
            assert!(Tombstones::decode(&c, 9, 130).is_err(), "flip at {i}");
        }
        for cut in 0..b.len() {
            assert!(Tombstones::decode(&b[..cut], 9, 130).is_err());
        }
        assert_eq!(parse_file_name(&file_name(9)), Some(9));
    }
}
