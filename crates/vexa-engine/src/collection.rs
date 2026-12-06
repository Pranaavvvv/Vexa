//! One collection's in-memory state: sealed segments with their tombstones, the growing
//! segment, and the id map.

use crate::growing::Growing;
use crate::ops::{Op, PreparedPoint};
use crate::options::CollectionConfig;
use crate::segment::Segment;
use crate::tombstones::Tombstones;
use std::collections::HashMap;
use vexa_core::{Distance, Neighbor, PointId};

/// Where a live point is stored.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum Loc {
    /// Row of the growing segment.
    Growing(u32),
    /// Segment index (in `Collection::segments`) and row.
    Sealed(u32, u32),
}

/// A sealed segment and its deletions.
#[derive(Debug)]
pub(crate) struct SealedSegment {
    pub seg: Segment,
    pub tomb: Tombstones,
    /// Deleted count in the tombstone file on disk (`tomb.count()` differs when deletions are
    /// not yet persisted).
    pub persisted_deleted: usize,
}

impl SealedSegment {
    pub fn id(&self) -> u64 {
        self.seg.meta().segment_id
    }
}

/// A search candidate before ids and payloads are resolved.
#[derive(Debug, Clone, Copy)]
pub(crate) struct Candidate {
    pub dist: f32,
    pub loc: Loc,
}

#[derive(Debug)]
pub(crate) struct Collection {
    pub id: u64,
    pub name: String,
    pub config: CollectionConfig,
    pub dist: Distance,
    /// Data ops up to here are in segments + tombstone files.
    pub persisted_upto: u64,
    /// Last data op applied.
    pub last_seq: u64,
    pub segments: Vec<SealedSegment>,
    pub growing: Growing,
    pub map: HashMap<PointId, Loc>,
}

impl Collection {
    pub fn new(id: u64, name: String, config: CollectionConfig, seq: u64) -> Collection {
        Collection {
            id,
            name,
            dist: Distance::new(config.metric),
            growing: Growing::new(config.dim),
            config,
            persisted_upto: seq,
            last_seq: seq,
            segments: Vec::new(),
            map: HashMap::new(),
        }
    }

    /// True when some data op is not yet persisted in segments.
    pub fn dirty(&self) -> bool {
        self.last_seq > self.persisted_upto
    }

    fn remove(&mut self, id: &PointId) -> bool {
        match self.map.remove(id) {
            None => false,
            Some(Loc::Growing(r)) => {
                self.growing.delete(r);
                true
            }
            Some(Loc::Sealed(s, r)) => {
                self.segments[s as usize].tomb.set(r);
                true
            }
        }
    }

    /// Applies a data op. Ops at or below `persisted_upto` are already reflected and skipped.
    pub fn apply(&mut self, seq: u64, op: Op) {
        if seq <= self.persisted_upto {
            return;
        }
        self.last_seq = seq;
        match op {
            Op::Upsert { points, .. } => {
                for PreparedPoint {
                    id,
                    vector,
                    payload,
                } in points
                {
                    self.remove(&id);
                    let row = self.growing.push(seq, id.clone(), &vector, payload);
                    self.map.insert(id, Loc::Growing(row));
                }
            }
            Op::Delete { ids, .. } => {
                for id in &ids {
                    self.remove(id);
                }
            }
            Op::Create { .. } | Op::Drop { .. } => {
                unreachable!("catalog op applied to a collection")
            }
        }
    }

    pub fn len(&self) -> usize {
        self.map.len()
    }

    pub fn vector(&self, loc: Loc) -> &[f32] {
        match loc {
            Loc::Growing(r) => self.growing.vector(r),
            Loc::Sealed(s, r) => self.segments[s as usize].seg.vectors().get(r),
        }
    }

    pub fn payload(&self, loc: Loc) -> Option<&[u8]> {
        match loc {
            Loc::Growing(r) => self.growing.payload(r),
            Loc::Sealed(s, r) => self.segments[s as usize].seg.payload(r),
        }
    }

    pub fn point_id(&self, loc: Loc) -> PointId {
        match loc {
            Loc::Growing(r) => self.growing.id(r).clone(),
            Loc::Sealed(s, r) => self.segments[s as usize].seg.point_id(r),
        }
    }

    /// Top-k candidates over every segment and the growing rows, ties broken by location.
    pub fn search(&self, q: &[f32], k: usize, ef: usize) -> Vec<Candidate> {
        let mut all: Vec<Candidate> = Vec::new();
        for (si, s) in self.segments.iter().enumerate() {
            if s.tomb.count() == s.tomb.rows() {
                continue;
            }
            let tomb = &s.tomb;
            let live = |r: u32| !tomb.is_deleted(r);
            let filter: Option<&(dyn Fn(u32) -> bool + Sync)> = (tomb.count() > 0).then_some(&live);
            let (res, _) = s.seg.search(&self.dist, q, k, ef.max(k), filter);
            all.extend(res.into_iter().map(|n: Neighbor| Candidate {
                dist: n.distance(),
                loc: Loc::Sealed(si as u32, n.id),
            }));
        }
        all.extend(
            self.growing
                .search(&self.dist, q, k)
                .into_iter()
                .map(|n| Candidate {
                    dist: n.distance(),
                    loc: Loc::Growing(n.id),
                }),
        );
        let key = |c: &Candidate| {
            let loc = match c.loc {
                Loc::Sealed(s, r) => (s, r),
                Loc::Growing(r) => (u32::MAX, r),
            };
            (vexa_core::OrdF32(c.dist), loc)
        };
        all.sort_by_key(key);
        all.truncate(k);
        all
    }
}
