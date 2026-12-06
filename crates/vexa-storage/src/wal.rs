//! The write-ahead log: generic, checksummed, sequence-numbered records in rolling files.
//!
//! ```text
//! file  wal-<first_seq:016x>.log
//! header (16 bytes): magic "VEXAWAL\0" | version u32 = 1 | reserved u32 = 0
//! record:            len u32 | crc32c u32 | seq u64 | op u8 | payload (len - 9 bytes)
//!                    len counts seq + op + payload; crc32c covers the len bytes, then
//!                    seq, op and payload.
//! ```
//!
//! Sequence numbers are strictly increasing across all files, and a file's name carries the
//! sequence of its first record. The engine defines what `op` and `payload` mean.
//!
//! Recovery reads files in sequence order. An invalid or incomplete record in the **last** file
//! is a torn tail from a crash: it and everything after it are truncated away (those writes were
//! never acknowledged under `fsync = always`). An invalid record in an **earlier** file is
//! corruption of acknowledged data and is a hard error.

use crate::checksum::{crc32c, crc32c_append};
use crate::error::{StorageError, StorageResult};
use crate::fs::{Fs, SyncHandle, WritableFile};
use std::path::{Path, PathBuf};
use std::sync::Arc;

/// File magic.
pub const MAGIC: [u8; 8] = *b"VEXAWAL\0";
/// Format version.
pub const VERSION: u32 = 1;
/// Header length.
pub const HEADER_LEN: usize = 16;
/// Bytes before the payload: len, crc, seq, op.
pub const RECORD_OVERHEAD: usize = 4 + 4 + 8 + 1;
/// Largest accepted record body (seq + op + payload).
pub const MAX_RECORD_LEN: usize = 256 << 20;
/// Default size at which a new file is started.
pub const DEFAULT_ROLL_BYTES: u64 = 64 << 20;

/// A decoded record.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct WalRecord {
    /// Sequence number.
    pub seq: u64,
    /// Operation code (engine defined).
    pub op: u8,
    /// Payload (engine defined).
    pub payload: Vec<u8>,
}

/// `wal-<seq>.log`
pub fn file_name(first_seq: u64) -> String {
    format!("wal-{first_seq:016x}.log")
}

/// Parses a WAL file name.
pub fn parse_file_name(name: &str) -> Option<u64> {
    let hex = name.strip_prefix("wal-")?.strip_suffix(".log")?;
    (hex.len() == 16)
        .then(|| u64::from_str_radix(hex, 16).ok())
        .flatten()
}

/// Encodes one record.
pub fn encode_record(seq: u64, op: u8, payload: &[u8]) -> Vec<u8> {
    let len = u32::try_from(9 + payload.len()).expect("record too large");
    let mut body = Vec::with_capacity(RECORD_OVERHEAD + payload.len());
    body.extend_from_slice(&len.to_le_bytes());
    body.extend_from_slice(&[0; 4]);
    body.extend_from_slice(&seq.to_le_bytes());
    body.push(op);
    body.extend_from_slice(payload);
    let crc = crc32c_append(crc32c(&body[0..4]), &body[8..]);
    body[4..8].copy_from_slice(&crc.to_le_bytes());
    body
}

/// Result of decoding at one position.
#[derive(Debug, PartialEq, Eq)]
pub enum Decoded {
    /// A valid record and the number of bytes it used.
    Record(WalRecord, usize),
    /// End of data exactly at a record boundary.
    End,
    /// The bytes do not form a valid record (truncated, bad length or bad checksum).
    Invalid(String),
}

/// Decodes the record at the start of `buf`. Never panics on any input.
pub fn decode_record(buf: &[u8]) -> Decoded {
    if buf.is_empty() {
        return Decoded::End;
    }
    if buf.len() < 8 {
        return Decoded::Invalid(format!("truncated header ({} bytes)", buf.len()));
    }
    let len = u32::from_le_bytes(buf[0..4].try_into().expect("4 bytes")) as usize;
    let crc = u32::from_le_bytes(buf[4..8].try_into().expect("4 bytes"));
    if !(9..=MAX_RECORD_LEN).contains(&len) {
        return Decoded::Invalid(format!("invalid record length {len}"));
    }
    let Some(body) = buf.get(8..8 + len) else {
        return Decoded::Invalid(format!(
            "truncated record: need {len} bytes, have {}",
            buf.len() - 8
        ));
    };
    if crc32c_append(crc32c(&buf[0..4]), body) != crc {
        return Decoded::Invalid("record checksum mismatch".into());
    }
    let seq = u64::from_le_bytes(body[0..8].try_into().expect("8 bytes"));
    let rec = WalRecord {
        seq,
        op: body[8],
        payload: body[9..].to_vec(),
    };
    Decoded::Record(rec, 8 + len)
}

fn header() -> [u8; HEADER_LEN] {
    let mut h = [0u8; HEADER_LEN];
    h[..8].copy_from_slice(&MAGIC);
    h[8..12].copy_from_slice(&VERSION.to_le_bytes());
    h
}

/// Appends records to the current WAL file, rolling to a new file at the size limit.
pub struct WalWriter {
    fs: Arc<dyn Fs>,
    dir: PathBuf,
    file: Box<dyn WritableFile>,
    roll_bytes: u64,
    last_seq: Option<u64>,
}

impl std::fmt::Debug for WalWriter {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("WalWriter")
            .field("dir", &self.dir)
            .field("last_seq", &self.last_seq)
            .finish()
    }
}

impl WalWriter {
    /// Starts a new file whose first record will be `first_seq`. The header and the directory
    /// entry are made durable before returning.
    pub fn create(
        fs: Arc<dyn Fs>,
        dir: &Path,
        first_seq: u64,
        roll_bytes: u64,
    ) -> StorageResult<WalWriter> {
        let file = Self::new_file(&*fs, dir, first_seq)?;
        Ok(WalWriter {
            fs,
            dir: dir.into(),
            file,
            roll_bytes,
            last_seq: None,
        })
    }

    fn new_file(fs: &dyn Fs, dir: &Path, first_seq: u64) -> StorageResult<Box<dyn WritableFile>> {
        let mut file = fs.create(&dir.join(file_name(first_seq)))?;
        file.write_all(&header())?;
        file.sync()?;
        fs.sync_dir(dir)?;
        Ok(file)
    }

    /// Appends a record (not yet durable; see [`WalWriter::sync_handle`]). Sequence numbers
    /// must increase. When the current file is over the roll size, it is synced and a new file
    /// starting at `seq` is created first.
    pub fn append(&mut self, seq: u64, op: u8, payload: &[u8]) -> StorageResult<()> {
        assert!(
            self.last_seq.is_none_or(|l| seq > l),
            "WAL sequence must increase"
        );
        if self.file.len() >= self.roll_bytes && self.last_seq.is_some() {
            self.file.sync()?;
            self.file = Self::new_file(&*self.fs, &self.dir, seq)?;
        }
        self.file.write_all(&encode_record(seq, op, payload))?;
        self.last_seq = Some(seq);
        Ok(())
    }

    /// A handle that fsyncs the current file. Records in earlier files were synced when the
    /// file rolled.
    pub fn sync_handle(&self) -> StorageResult<Arc<dyn SyncHandle>> {
        self.file.sync_handle()
    }

    /// Syncs the current file.
    pub fn sync(&mut self) -> StorageResult<()> {
        self.file.sync()
    }

    /// Last appended sequence number.
    pub fn last_seq(&self) -> Option<u64> {
        self.last_seq
    }
}

/// What recovery found.
#[derive(Debug, Default, Clone, PartialEq, Eq)]
pub struct ReplaySummary {
    /// WAL files found, with their first sequence numbers, in order.
    pub files: Vec<(u64, String)>,
    /// Records passed to the callback.
    pub records: u64,
    /// Highest valid sequence number seen.
    pub last_seq: Option<u64>,
    /// If a torn tail was cut off: the file and the number of bytes removed.
    pub truncated: Option<(String, u64)>,
}

/// Lists WAL files in `dir` in sequence order.
pub fn list_files(fs: &dyn Fs, dir: &Path) -> StorageResult<Vec<(u64, String)>> {
    let mut files: Vec<(u64, String)> = fs
        .list(dir)?
        .into_iter()
        .filter_map(|n| parse_file_name(&n).map(|s| (s, n)))
        .collect();
    files.sort();
    Ok(files)
}

/// Replays every valid record in `dir` in sequence order, calling `apply` for each record with
/// `seq > after`. Truncates a torn tail in the last file; any invalid data in an earlier file is
/// a [`StorageError::Corrupt`].
pub fn replay(
    fs: &dyn Fs,
    dir: &Path,
    after: u64,
    mut apply: impl FnMut(WalRecord) -> StorageResult<()>,
) -> StorageResult<ReplaySummary> {
    let files = list_files(fs, dir)?;
    let mut summary = ReplaySummary {
        files: files.clone(),
        ..Default::default()
    };
    for (i, (first_seq, name)) in files.iter().enumerate() {
        let last_file = i + 1 == files.len();
        let path = dir.join(name);
        let data = fs.read(&path)?;
        let corrupt = |reason: String| StorageError::corrupt(&path, reason);
        if data.len() < HEADER_LEN || data[..HEADER_LEN] != header() {
            // The header is fsynced before any record is written, so a short or garbled header
            // in the last file means a crash while creating it: nothing in it was acknowledged.
            // A valid record after a bad header is bit rot, not a torn write.
            let records_follow = data.len() > HEADER_LEN
                && matches!(decode_record(&data[HEADER_LEN..]), Decoded::Record(..));
            if last_file && !records_follow {
                fs.remove_file(&path)?;
                fs.sync_dir(dir)?;
                summary.truncated = Some((name.clone(), data.len() as u64));
                break;
            }
            return Err(corrupt("bad or truncated header".into()));
        }
        let mut pos = HEADER_LEN;
        let mut first = true;
        loop {
            match decode_record(&data[pos..]) {
                Decoded::End => break,
                Decoded::Record(rec, used) => {
                    if first && rec.seq != *first_seq {
                        return Err(corrupt(format!(
                            "first record has seq {}, file name says {first_seq}",
                            rec.seq
                        )));
                    }
                    if summary.last_seq.is_some_and(|l| rec.seq <= l) {
                        return Err(corrupt(format!("sequence {} does not increase", rec.seq)));
                    }
                    first = false;
                    summary.last_seq = Some(rec.seq);
                    pos += used;
                    if rec.seq > after {
                        summary.records += 1;
                        apply(rec)?;
                    }
                }
                Decoded::Invalid(reason) => {
                    if !last_file {
                        return Err(corrupt(format!(
                            "{reason} at offset {pos} (not the last file)"
                        )));
                    }
                    let cut = (data.len() - pos) as u64;
                    fs.truncate(&path, pos as u64)?;
                    summary.truncated = Some((name.clone(), cut));
                    break;
                }
            }
        }
    }
    Ok(summary)
}

/// Removes WAL files all of whose records have `seq <= floor`. File `i` covers sequences up to
/// the next file's first sequence minus one, so only files followed by a file starting at or
/// below `floor + 1` are removed; the last file is never removed. Returns the removed names.
pub fn remove_obsolete(fs: &dyn Fs, dir: &Path, floor: u64) -> StorageResult<Vec<String>> {
    let files = list_files(fs, dir)?;
    let mut removed = Vec::new();
    for w in files.windows(2) {
        let next_first = w[1].0;
        if next_first <= floor.saturating_add(1) {
            fs.remove_file(&dir.join(&w[0].1))?;
            removed.push(w[0].1.clone());
        }
    }
    if !removed.is_empty() {
        fs.sync_dir(dir)?;
    }
    Ok(removed)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::fs::RealFs;

    fn records(fs: &dyn Fs, dir: &Path, after: u64) -> (Vec<WalRecord>, ReplaySummary) {
        let mut v = Vec::new();
        let s = replay(fs, dir, after, |r| {
            v.push(r);
            Ok(())
        })
        .unwrap();
        (v, s)
    }

    #[test]
    fn record_round_trip_and_rejections() {
        let r = encode_record(42, 3, b"payload");
        assert_eq!(
            decode_record(&r),
            Decoded::Record(
                WalRecord {
                    seq: 42,
                    op: 3,
                    payload: b"payload".to_vec()
                },
                r.len()
            )
        );
        assert_eq!(decode_record(&[]), Decoded::End);
        for cut in 1..r.len() {
            assert!(
                matches!(decode_record(&r[..cut]), Decoded::Invalid(_)),
                "cut {cut}"
            );
        }
        for i in 0..r.len() {
            let mut c = r.clone();
            c[i] ^= 0x01;
            assert!(
                matches!(decode_record(&c), Decoded::Invalid(_)),
                "flip at {i}"
            );
        }
    }

    #[test]
    fn write_roll_replay_and_cleanup() {
        let dir = tempfile::tempdir().unwrap();
        let fs: Arc<dyn Fs> = Arc::new(RealFs);
        let mut w = WalWriter::create(fs.clone(), dir.path(), 1, 200).unwrap();
        for seq in 1..=50u64 {
            w.append(seq, (seq % 4) as u8, &vec![seq as u8; (seq % 13) as usize])
                .unwrap();
        }
        w.sync().unwrap();
        let files = list_files(&*fs, dir.path()).unwrap();
        assert!(files.len() > 3, "rolled into several files");
        let (all, s) = records(&*fs, dir.path(), 0);
        assert_eq!(all.len(), 50);
        assert!(all.iter().enumerate().all(|(i, r)| r.seq == i as u64 + 1));
        assert_eq!(s.last_seq, Some(50));
        assert!(s.truncated.is_none());
        let (tail, _) = records(&*fs, dir.path(), 40);
        assert_eq!(tail.len(), 10);

        let removed = remove_obsolete(&*fs, dir.path(), 30).unwrap();
        assert!(!removed.is_empty());
        let (after, _) = records(&*fs, dir.path(), 30);
        assert_eq!(after.len(), 20, "records above the floor survive cleanup");
        let first_left = list_files(&*fs, dir.path()).unwrap()[0].0;
        assert!(first_left <= 31);
    }

    #[test]
    fn torn_tail_is_truncated_only_in_last_file() {
        let dir = tempfile::tempdir().unwrap();
        let fs: Arc<dyn Fs> = Arc::new(RealFs);
        let mut w = WalWriter::create(fs.clone(), dir.path(), 1, 1 << 20).unwrap();
        for seq in 1..=5u64 {
            w.append(seq, 1, b"abc").unwrap();
        }
        w.sync().unwrap();
        drop(w);
        let path = dir.path().join(file_name(1));
        let full = std::fs::read(&path).unwrap();
        let rec_len = encode_record(1, 1, b"abc").len();
        // cut in the middle of the last record
        std::fs::write(&path, &full[..full.len() - 3]).unwrap();
        let (recs, s) = records(&*fs, dir.path(), 0);
        assert_eq!(recs.len(), 4);
        assert_eq!(
            s.truncated.as_ref().map(|t| t.1),
            Some((rec_len - 3) as u64)
        );
        assert_eq!(
            std::fs::read(&path).unwrap().len(),
            HEADER_LEN + 4 * rec_len
        );
        // idempotent
        let (recs2, s2) = records(&*fs, dir.path(), 0);
        assert_eq!((recs2.len(), s2.truncated), (4, None));

        // corruption in a non-last file is fatal
        let mut w = WalWriter::create(fs.clone(), dir.path(), 5, 1 << 20).unwrap();
        w.append(5, 1, b"x").unwrap();
        w.sync().unwrap();
        let mut b = std::fs::read(&path).unwrap();
        let last = b.len() - 1;
        b[last] ^= 0xFF;
        std::fs::write(&path, &b).unwrap();
        let err = replay(&*fs, dir.path(), 0, |_| Ok(())).unwrap_err();
        assert!(err.is_corrupt());
    }

    #[test]
    fn header_only_and_torn_header() {
        let dir = tempfile::tempdir().unwrap();
        let fs: Arc<dyn Fs> = Arc::new(RealFs);
        drop(WalWriter::create(fs.clone(), dir.path(), 7, 1 << 20).unwrap());
        let (recs, s) = records(&*fs, dir.path(), 0);
        assert!(recs.is_empty() && s.last_seq.is_none());
        std::fs::write(dir.path().join(file_name(7)), b"VEXA").unwrap();
        let (_, s) = records(&*fs, dir.path(), 0);
        assert_eq!(s.truncated, Some((file_name(7), 4)));
        assert!(
            list_files(&*fs, dir.path()).unwrap().is_empty(),
            "torn file removed"
        );

        // Garbled header with nothing valid after it (torn creation): removed.
        let mut torn = header().to_vec();
        torn[3] ^= 0xff;
        torn.extend_from_slice(&[0xAB; 7]);
        std::fs::write(dir.path().join(file_name(7)), &torn).unwrap();
        let (_, s) = records(&*fs, dir.path(), 0);
        assert_eq!(s.truncated, Some((file_name(7), 23)));

        // Garbled header followed by a valid record (bit rot): corruption, nothing removed.
        let mut rot = header().to_vec();
        rot[3] ^= 0xff;
        rot.extend_from_slice(&encode_record(7, 1, b"x"));
        std::fs::write(dir.path().join(file_name(7)), &rot).unwrap();
        let err = replay(&*fs, dir.path(), 0, |_| Ok(())).unwrap_err();
        assert!(err.is_corrupt());
        assert_eq!(list_files(&*fs, dir.path()).unwrap().len(), 1);
    }

    #[test]
    fn file_names() {
        assert_eq!(parse_file_name(&file_name(0xabc)), Some(0xabc));
        assert_eq!(parse_file_name("wal-1.log"), None);
        assert_eq!(parse_file_name("seg-0000000000000001.vxs"), None);
    }
}
