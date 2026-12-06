//! The growing (mutable, in-memory) segment: append-only rows plus a deleted flag per row.
//! Searched exactly; sealed into an immutable segment with an HNSW graph.

use vexa_core::{AlignedVectors, Distance, Neighbor, PointId, VectorView};
use vexa_index::flat::exact_top_k;

/// Append-only rows of one collection that are not yet in a segment.
#[derive(Debug)]
pub struct Growing {
    vectors: AlignedVectors,
    ids: Vec<PointId>,
    payloads: Vec<Option<Vec<u8>>>,
    /// Parsed payloads, for filter evaluation without reparsing.
    parsed: Vec<Option<serde_json::Value>>,
    deleted: Vec<bool>,
    live: usize,
    min_seq: u64,
    max_seq: u64,
}

impl Growing {
    /// Empty.
    pub fn new(dim: usize) -> Growing {
        Growing {
            vectors: AlignedVectors::new(dim),
            ids: Vec::new(),
            payloads: Vec::new(),
            parsed: Vec::new(),
            deleted: Vec::new(),
            live: 0,
            min_seq: u64::MAX,
            max_seq: 0,
        }
    }

    /// Appends a prepared row written at `seq`; returns its row number.
    pub fn push(&mut self, seq: u64, id: PointId, vector: &[f32], payload: Option<Vec<u8>>) -> u32 {
        let row = self
            .vectors
            .push(vector)
            .expect("vector validated before logging");
        self.ids.push(id);
        self.parsed.push(
            payload
                .as_deref()
                .and_then(|b| serde_json::from_slice(b).ok()),
        );
        self.payloads.push(payload);
        self.deleted.push(false);
        self.live += 1;
        self.min_seq = self.min_seq.min(seq);
        self.max_seq = self.max_seq.max(seq);
        row
    }

    /// Marks a row deleted.
    pub fn delete(&mut self, row: u32) {
        let d = &mut self.deleted[row as usize];
        if !*d {
            *d = true;
            self.live -= 1;
        }
    }

    /// Rows, including deleted ones.
    pub fn len(&self) -> usize {
        self.ids.len()
    }

    /// True when no rows were appended.
    pub fn is_empty(&self) -> bool {
        self.ids.is_empty()
    }

    /// Live rows.
    pub fn live(&self) -> usize {
        self.live
    }

    /// Sequence range of the appended rows (`None` when empty).
    pub fn seq_range(&self) -> Option<(u64, u64)> {
        (!self.is_empty()).then_some((self.min_seq, self.max_seq))
    }

    /// Prepared vector of a row.
    pub fn vector(&self, row: u32) -> &[f32] {
        self.vectors.row(row)
    }

    /// Id of a row.
    pub fn id(&self, row: u32) -> &PointId {
        &self.ids[row as usize]
    }

    /// Payload of a row.
    pub fn payload(&self, row: u32) -> Option<&[u8]> {
        self.payloads[row as usize].as_deref()
    }

    /// Whether a row is deleted.
    pub fn is_deleted(&self, row: u32) -> bool {
        self.deleted[row as usize]
    }

    /// Live rows in order.
    pub fn live_rows(&self) -> impl Iterator<Item = u32> + '_ {
        (0..self.len() as u32).filter(|&r| !self.is_deleted(r))
    }

    /// Exact top-k over live rows matching `filter`, skipping rows set in `extra_deleted`
    /// (deletions made after these rows were frozen).
    pub fn search(
        &self,
        dist: &Distance,
        q: &[f32],
        k: usize,
        filter: Option<&crate::filter::Filter>,
        extra_deleted: Option<&[bool]>,
    ) -> Vec<Neighbor> {
        if self.live == 0 {
            return Vec::new();
        }
        let pred = |r: u32| {
            !self.deleted[r as usize]
                && extra_deleted.is_none_or(|d| !d[r as usize])
                && filter.is_none_or(|f| f.matches(self.parsed[r as usize].as_ref()))
        };
        let f: Option<&(dyn Fn(u32) -> bool + Sync)> =
            (self.live < self.len() || filter.is_some() || extra_deleted.is_some())
                .then_some(&pred);
        exact_top_k(dist, &self.vectors, q, k, f)
    }
}
