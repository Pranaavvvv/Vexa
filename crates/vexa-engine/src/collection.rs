//! One collection's in-memory state: sealed segments with their tombstones and payload indexes,
//! the growing segment, the id map, and the filtered-search planner.

use crate::filter::Filter;
use crate::growing::Growing;
use crate::ops::{Op, PreparedPoint};
use crate::options::CollectionConfig;
use crate::payload_index::{IndexKind, PayloadIndex};
use crate::planner::{self, Explain, SegmentPlan, Strategy};
use crate::segment::Segment;
use crate::tombstones::Tombstones;
use std::collections::HashMap;
use vexa_core::{Distance, Neighbor, PointId, VectorView};
use vexa_index::flat::{exact_top_k, exact_top_k_ids};

/// Where a live point is stored.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum Loc {
    /// Row of the growing segment.
    Growing(u32),
    /// Segment index (in `Collection::segments`) and row.
    Sealed(u32, u32),
}

/// A sealed segment, its deletions and its payload indexes.
#[derive(Debug)]
pub(crate) struct SealedSegment {
    pub seg: Segment,
    pub tomb: Tombstones,
    /// Deleted count in the tombstone file on disk (`tomb.count()` differs when deletions are
    /// not yet persisted).
    pub persisted_deleted: usize,
    pub index: PayloadIndex,
}

impl SealedSegment {
    pub fn new(seg: Segment, tomb: Tombstones, specs: &[(String, IndexKind)]) -> SealedSegment {
        let index = PayloadIndex::build(seg.len(), specs, |r| parse(seg.payload(r)));
        SealedSegment {
            persisted_deleted: tomb.count(),
            tomb,
            seg,
            index,
        }
    }

    pub fn id(&self) -> u64 {
        self.seg.meta().segment_id
    }

    fn live(&self) -> usize {
        self.seg.len() - self.tomb.count()
    }

    fn matches(&self, f: &Filter, row: u32) -> bool {
        f.matches_bytes(self.seg.payload(row))
    }
}

fn parse(b: Option<&[u8]>) -> Option<serde_json::Value> {
    b.and_then(|b| serde_json::from_slice(b).ok())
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
    pub indexes: Vec<(String, IndexKind)>,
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
            indexes: Vec::new(),
        }
    }

    /// True when some data op is not yet persisted in segments.
    pub fn dirty(&self) -> bool {
        self.last_seq > self.persisted_upto
    }

    /// Indexes `field` in every sealed segment (growing rows are always scanned).
    pub fn add_index(&mut self, field: String, kind: IndexKind) {
        if self.indexes.iter().any(|(f, _)| *f == field) {
            return;
        }
        for s in &mut self.segments {
            let seg = &s.seg;
            s.index.add_field(&field, kind, |r| parse(seg.payload(r)));
        }
        self.indexes.push((field, kind));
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
            Op::Create { .. } | Op::Drop { .. } | Op::CreateIndex { .. } => {
                unreachable!("catalog op applied as a data op")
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

    /// Top-k candidates matching `filter` over every segment and the growing rows, with the
    /// plan chosen per segment.
    pub fn search(
        &self,
        q: &[f32],
        k: usize,
        ef: usize,
        filter: Option<&Filter>,
    ) -> (Vec<Candidate>, Explain) {
        let mut all: Vec<Candidate> = Vec::new();
        let mut explain = Explain {
            filter: filter.map(ToString::to_string),
            segments: Vec::new(),
        };
        for (si, s) in self.segments.iter().enumerate() {
            let (res, plan) = self.search_segment(s, q, k, ef, filter);
            all.extend(res.into_iter().map(|n| Candidate {
                dist: n.distance(),
                loc: Loc::Sealed(si as u32, n.id),
            }));
            explain.segments.push(plan);
        }
        if self.growing.live() > 0 {
            let res = self.growing.search(&self.dist, q, k, filter);
            explain.segments.push(SegmentPlan {
                segment: None,
                rows: self.growing.len(),
                live: self.growing.live(),
                strategy: Strategy::ExactScan,
                estimated_matches: None,
                index_used: false,
                exact_count: false,
                distance_computations: self.growing.live() as u64,
                fallback: false,
                returned: res.len(),
            });
            all.extend(res.into_iter().map(|n| Candidate {
                dist: n.distance(),
                loc: Loc::Growing(n.id),
            }));
        }
        let key = |c: &Candidate| {
            let loc = match c.loc {
                Loc::Sealed(s, r) => (s, r),
                Loc::Growing(r) => (u32::MAX, r),
            };
            (vexa_core::OrdF32(c.dist), loc)
        };
        all.sort_by_key(key);
        all.truncate(k);
        (all, explain)
    }

    fn search_segment(
        &self,
        s: &SealedSegment,
        q: &[f32],
        k: usize,
        ef: usize,
        filter: Option<&Filter>,
    ) -> (Vec<Neighbor>, SegmentPlan) {
        let mut plan = SegmentPlan {
            segment: Some(s.id()),
            rows: s.seg.len(),
            live: s.live(),
            strategy: Strategy::Skip,
            estimated_matches: None,
            index_used: false,
            exact_count: false,
            distance_computations: 0,
            fallback: false,
            returned: 0,
        };
        if plan.live == 0 {
            return (Vec::new(), plan);
        }
        let tomb = &s.tomb;
        let has_graph = s.seg.graph().is_some();
        let Some(f) = filter else {
            let live = |r: u32| !tomb.is_deleted(r);
            let pred: Option<&(dyn Fn(u32) -> bool + Sync)> = (tomb.count() > 0).then_some(&live);
            let (res, stats) = s.seg.search(&self.dist, q, k, ef.max(k), pred);
            plan.strategy = if has_graph {
                Strategy::Hnsw { ef: ef.max(k) }
            } else {
                Strategy::ExactScan
            };
            plan.distance_computations = stats.distance_computations;
            plan.returned = res.len();
            return (res, plan);
        };

        // Estimate how many live rows match.
        let cand = s.index.candidates(f);
        let (estimate, exact_count) = match &cand {
            Some((set, exact)) => {
                let n = if tomb.count() == 0 {
                    set.count()
                } else {
                    set.iter().filter(|&r| !tomb.is_deleted(r)).count()
                };
                (n as f64, *exact)
            }
            None => {
                let sel = planner::sample_selectivity(
                    s.seg.len(),
                    |r| !tomb.is_deleted(r) && s.matches(f, r),
                    |r| !tomb.is_deleted(r),
                );
                (sel * plan.live as f64, false)
            }
        };
        plan.index_used = cand.is_some();
        plan.estimated_matches = Some(estimate);
        plan.exact_count = exact_count;
        let strategy = planner::choose(planner::Inputs {
            live: plan.live,
            estimate,
            exact_count,
            candidate_rows: cand.as_ref().map(|(set, _)| set.count()),
            has_graph,
            k,
            ef,
        });
        plan.strategy = strategy;
        let vectors = s.seg.vectors();
        let (res, dc) = match strategy {
            Strategy::Skip => (Vec::new(), 0),
            Strategy::BruteForce => self.brute_force(s, cand.as_ref(), f, q, k),
            Strategy::ExactScan => {
                let pred = |r: u32| {
                    !tomb.is_deleted(r)
                        && match &cand {
                            Some((set, true)) => set.contains(r),
                            Some((set, false)) => set.contains(r) && s.matches(f, r),
                            None => s.matches(f, r),
                        }
                };
                let res = exact_top_k(&self.dist, &vectors, q, k, Some(&pred));
                (res, vectors.len() as u64)
            }
            Strategy::Hnsw { ef } | Strategy::FilteredHnsw { ef } => {
                let pred = |r: u32| {
                    !tomb.is_deleted(r)
                        && match &cand {
                            Some((set, true)) => set.contains(r),
                            Some((set, false)) => set.contains(r) && s.matches(f, r),
                            None => s.matches(f, r),
                        }
                };
                let (res, stats) = s.seg.search(&self.dist, q, k, ef, Some(&pred));
                (res, stats.distance_computations)
            }
        };
        plan.distance_computations = dc;
        // The graph walk can miss matches when the estimate was too optimistic: if it found
        // fewer than k and more may exist, answer exactly instead.
        let want = if exact_count {
            k.min(estimate as usize)
        } else {
            k
        };
        if matches!(strategy, Strategy::FilteredHnsw { .. }) && res.len() < want {
            let (res2, dc2) = self.brute_force(s, cand.as_ref(), f, q, k);
            plan.fallback = true;
            plan.distance_computations += dc2;
            plan.returned = res2.len();
            return (res2, plan);
        }
        plan.returned = res.len();
        (res, plan)
    }

    /// Exact top-k over the matching rows: the index's candidate set when there is one,
    /// otherwise every row (checking the predicate on each).
    fn brute_force(
        &self,
        s: &SealedSegment,
        cand: Option<&(crate::rowset::RowSet, bool)>,
        f: &Filter,
        q: &[f32],
        k: usize,
    ) -> (Vec<Neighbor>, u64) {
        let vectors = s.seg.vectors();
        let rows: Vec<u32> = match cand {
            Some((set, exact)) => set
                .iter()
                .filter(|&r| !s.tomb.is_deleted(r) && (*exact || s.matches(f, r)))
                .collect(),
            None => (0..s.seg.len() as u32)
                .filter(|&r| !s.tomb.is_deleted(r) && s.matches(f, r))
                .collect(),
        };
        let n = rows.len() as u64;
        (exact_top_k_ids(&self.dist, &vectors, q, k, rows), n)
    }
}
