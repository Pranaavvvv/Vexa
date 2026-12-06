//! Database and collection options.

use vexa_core::{Metric, VexaError};
use vexa_index::HnswParams;
use vexa_storage::codec::{Decoder, Encoder};

/// Largest accepted vector dimension.
pub const MAX_DIM: usize = 4096;
/// Longest collection name in bytes.
pub const MAX_NAME_LEN: usize = 64;
/// Largest payload (serialized JSON) in bytes.
pub const MAX_PAYLOAD_BYTES: usize = 64 << 10;
/// Most points in one upsert or delete call.
pub const MAX_BATCH: usize = 10_000;
/// Largest `k` for a search.
pub const MAX_K: usize = 10_000;

/// When the write-ahead log is fsynced.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum FsyncPolicy {
    /// Every acknowledged write is durable: writers wait for an fsync covering their record.
    /// Concurrent writers share one fsync (group commit).
    Always,
    /// Records are written but not fsynced until [`crate::Database::flush`], a checkpoint or a
    /// catalog change. A crash may lose acknowledged writes (never corrupt the database).
    Never,
    /// Like `Never`, plus a background fsync every `millis` milliseconds, which bounds how
    /// much acknowledged work a crash can lose (by time, not by count).
    Interval {
        /// Milliseconds between background fsyncs (at least 1).
        millis: u64,
    },
}

/// Database-wide options.
#[derive(Debug, Clone)]
pub struct DbOptions {
    /// WAL durability policy.
    pub fsync: FsyncPolicy,
    /// Seal a collection's growing segment when it holds this many rows.
    pub seal_threshold: usize,
    /// Seal automatically when the threshold is reached (otherwise only on `checkpoint`).
    pub auto_seal: bool,
    /// Start a new WAL file once the current one exceeds this size.
    pub wal_roll_bytes: u64,
    /// Segments smaller than this are searched exactly and get no HNSW graph.
    pub min_graph_rows: usize,
    /// Seal and compact on a background thread while writes continue. When `false`, a write
    /// that fills the growing segment seals it before returning, and compaction runs after
    /// such seals and on [`crate::Database::compact`] (deterministic; used by the crash
    /// simulator).
    pub background: bool,
    /// Backpressure: with background sealing, a writer whose collection holds this many
    /// unsealed rows (growing plus frozen) waits until a seal job catches up.
    pub max_unsealed_rows: usize,
    /// Merge segments automatically (size-tiered, plus rewriting heavily deleted segments).
    pub compaction: bool,
    /// Segments of one size tier merged at once.
    pub compaction_fanin: usize,
    /// Rewrite a segment once this fraction of its rows is deleted.
    pub compaction_deleted_ratio: f64,
    /// Compaction never produces a segment with more live rows than this.
    pub max_segment_rows: usize,
}

impl Default for DbOptions {
    fn default() -> Self {
        DbOptions {
            fsync: FsyncPolicy::Always,
            seal_threshold: 50_000,
            auto_seal: true,
            wal_roll_bytes: vexa_storage::wal::DEFAULT_ROLL_BYTES,
            min_graph_rows: 256,
            background: true,
            max_unsealed_rows: 150_000,
            compaction: true,
            compaction_fanin: 4,
            compaction_deleted_ratio: 0.3,
            max_segment_rows: 2_000_000,
        }
    }
}

impl DbOptions {
    /// Checks the options.
    pub fn validate(&self) -> Result<(), VexaError> {
        let bad = |m: &str| Err(VexaError::InvalidArgument(m.into()));
        if self.seal_threshold == 0 {
            return bad("seal_threshold must be at least 1");
        }
        if self.max_unsealed_rows < self.seal_threshold {
            return bad("max_unsealed_rows must be at least seal_threshold");
        }
        if self.compaction_fanin < 2 {
            return bad("compaction_fanin must be at least 2");
        }
        if !(self.compaction_deleted_ratio > 0.0 && self.compaction_deleted_ratio <= 1.0) {
            return bad("compaction_deleted_ratio must be in (0, 1]");
        }
        if self.max_segment_rows == 0 || self.max_segment_rows > u32::MAX as usize {
            return bad("max_segment_rows must be in 1..=u32::MAX");
        }
        if matches!(self.fsync, FsyncPolicy::Interval { millis: 0 }) {
            return bad("fsync interval must be at least 1 ms");
        }
        Ok(())
    }

    pub(crate) fn compaction_policy(&self) -> crate::collection::CompactionPolicy {
        crate::collection::CompactionPolicy {
            base: self.seal_threshold,
            fanin: self.compaction_fanin,
            deleted_ratio: self.compaction_deleted_ratio,
            max_rows: self.max_segment_rows,
        }
    }
}

/// Per-collection configuration, fixed at creation.
#[derive(Debug, Clone, PartialEq)]
pub struct CollectionConfig {
    /// Vector dimension.
    pub dim: usize,
    /// Distance metric.
    pub metric: Metric,
    /// HNSW build parameters for sealed segments.
    pub hnsw: HnswParams,
    /// Default search beam width.
    pub ef_search: usize,
}

impl CollectionConfig {
    /// Defaults (M=16, ef_construction=200, ef_search=64) for a dimension and metric.
    pub fn new(dim: usize, metric: Metric) -> CollectionConfig {
        CollectionConfig {
            dim,
            metric,
            hnsw: HnswParams::default(),
            ef_search: 64,
        }
    }

    /// Checks the configuration.
    pub fn validate(&self) -> Result<(), VexaError> {
        if self.dim == 0 || self.dim > MAX_DIM {
            return Err(VexaError::InvalidArgument(format!(
                "dimension must be in 1..={MAX_DIM}, got {}",
                self.dim
            )));
        }
        if self.ef_search == 0 || self.ef_search > MAX_K {
            return Err(VexaError::InvalidArgument(format!(
                "ef_search must be in 1..={MAX_K}"
            )));
        }
        self.hnsw.validate().map_err(VexaError::InvalidArgument)
    }

    pub(crate) fn encode(&self, e: &mut Encoder) {
        let h = &self.hnsw;
        e.u32(self.dim as u32)
            .u8(self.metric.code())
            .u32(h.m as u32)
            .u32(h.m0 as u32)
            .u32(h.ef_construction as u32)
            .u64(h.seed)
            .u8(u8::from(h.shuffle_insert)
                | u8::from(h.extend_candidates) << 1
                | u8::from(h.keep_pruned) << 2)
            .u32(self.ef_search as u32);
    }

    pub(crate) fn decode(d: &mut Decoder<'_>) -> Result<CollectionConfig, String> {
        let err = |e: vexa_storage::codec::DecodeError| e.0;
        let dim = d.u32().map_err(err)? as usize;
        let metric = d.u8().map_err(err)?;
        let metric = Metric::from_code(metric).ok_or(format!("unknown metric code {metric}"))?;
        let m = d.u32().map_err(err)? as usize;
        let m0 = d.u32().map_err(err)? as usize;
        let ef_construction = d.u32().map_err(err)? as usize;
        let seed = d.u64().map_err(err)?;
        let flags = d.u8().map_err(err)?;
        let ef_search = d.u32().map_err(err)? as usize;
        let c = CollectionConfig {
            dim,
            metric,
            hnsw: HnswParams {
                m,
                m0,
                ef_construction,
                seed,
                shuffle_insert: flags & 1 != 0,
                extend_candidates: flags & 2 != 0,
                keep_pruned: flags & 4 != 0,
            },
            ef_search,
        };
        c.validate().map_err(|e| e.to_string())?;
        Ok(c)
    }
}

/// Checks a collection name: 1 to 64 bytes of `[A-Za-z0-9_-]`.
pub fn validate_name(name: &str) -> Result<(), VexaError> {
    let ok = !name.is_empty()
        && name.len() <= MAX_NAME_LEN
        && name
            .bytes()
            .all(|b| b.is_ascii_alphanumeric() || b == b'_' || b == b'-');
    if ok {
        Ok(())
    } else {
        Err(VexaError::InvalidArgument(format!(
            "collection name must be 1 to {MAX_NAME_LEN} characters of [A-Za-z0-9_-]"
        )))
    }
}
