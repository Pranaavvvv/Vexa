//! One collection's in-memory state: sealed segments with their tombstones and payload indexes,
//! the frozen rows being sealed, the growing segment, the id map, the filtered-search planner
//! and the compaction policy.

use crate::filter::Filter;
use crate::growing::Growing;
use crate::ops::{Op, PreparedPoint};
use crate::options::CollectionConfig;
use crate::payload_index::{IndexKind, PayloadIndex};
use crate::planner::{self, Explain, SegmentPlan, Strategy};
use crate::segment::Segment;
use crate::tombstones::Tombstones;
use std::collections::HashMap;
use std::sync::Arc;
use vexa_core::{Distance, Neighbor, PointId, VectorView};
use vexa_index::flat::{exact_top_k, exact_top_k_ids};

/// Where a live point is stored.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum Loc {
    /// Row of the growing segment.
    Growing(u32),
    /// Row of the frozen rows being sealed.
    Frozen(u32),
    /// Segment slot (in `Collection::segments`) and row.
    Sealed(u32, u32),
}

/// A sealed segment, its deletions and its payload indexes.
#[derive(Debug)]
pub(crate) struct SealedSegment {
    /// Shared so that a compaction job can read it without holding the state lock.
    pub seg: Arc<Segment>,
    pub tomb: Tombstones,
    /// Deleted count in the tombstone file on disk (`tomb.count()` differs when deletions are
    /// not yet persisted).
    pub persisted_deleted: usize,
    pub index: PayloadIndex,
}

impl SealedSegment {
    pub fn new(
        seg: Arc<Segment>,
        tomb: Tombstones,
        specs: &[(String, IndexKind)],
    ) -> SealedSegment {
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

    pub fn live(&self) -> usize {
        self.seg.len() - self.tomb.count()
    }

    /// Adds the indexes in `specs` that this segment does not have yet.
    pub fn ensure_indexes(&mut self, specs: &[(String, IndexKind)]) {
        for (field, kind) in specs {
            if self.index.kind(field).is_none() {
                let seg = &self.seg;
                self.index
                    .add_field(field, *kind, |r| parse(seg.payload(r)));
            }
        }
    }

    fn matches(&self, f: &Filter, row: u32) -> bool {
        f.matches_bytes(self.seg.payload(row))
    }
}

fn parse(b: Option<&[u8]>) -> Option<serde_json::Value> {
    b.and_then(|b| serde_json::from_slice(b).ok())
}

/// Growing rows handed to a seal job: immutable and shared with the job, plus the deletions
/// that happened after the freeze (applied to the sealed segment's tombstones at install).
#[derive(Debug)]
pub(crate) struct Frozen {
    pub rows: Arc<Growing>,
    /// Rows deleted or replaced after the freeze.
    pub deleted: Vec<bool>,
    deleted_count: usize,
}

impl Frozen {
    pub fn live(&self) -> usize {
        self.rows.live() - self.deleted_count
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
    /// Sealed segments by slot. Slots are stable (a `Loc` names one); compaction empties them
    /// and later segments reuse them.
    pub segments: Vec<Option<SealedSegment>>,
    /// Rows a seal job is turning into a segment.
    pub frozen: Option<Frozen>,
    /// A seal job is in flight (possibly with no rows to seal).
    pub sealing: bool,
    /// A compaction job is in flight.
    pub compacting: bool,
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
            frozen: None,
            sealing: false,
            compacting: false,
            map: HashMap::new(),
            indexes: Vec::new(),
        }
    }

    /// True when some data op is not yet persisted in segments.
    pub fn dirty(&self) -> bool {
        self.last_seq > self.persisted_upto
    }

    /// Sealed segments with their slots.
    pub fn sealed(&self) -> impl Iterator<Item = (u32, &SealedSegment)> {
        self.segments
            .iter()
            .enumerate()
            .filter_map(|(i, s)| s.as_ref().map(|s| (i as u32, s)))
    }

    /// The segment in a slot.
    pub fn slot(&self, slot: u32) -> &SealedSegment {
        self.segments[slot as usize]
            .as_ref()
            .expect("a location names a live slot")
    }

    /// The segment in a slot, mutably.
    pub fn slot_mut(&mut self, slot: u32) -> &mut SealedSegment {
        self.segments[slot as usize]
            .as_mut()
            .expect("a location names a live slot")
    }

    /// Puts a segment in the first free slot.
    pub fn insert_segment(&mut self, s: SealedSegment) -> u32 {
        match self.segments.iter().position(Option::is_none) {
            Some(i) => {
                self.segments[i] = Some(s);
                i as u32
            }
            None => {
                self.segments.push(Some(s));
                (self.segments.len() - 1) as u32
            }
        }
    }

    /// Indexes `field` in every sealed segment (growing and frozen rows are always scanned).
    pub fn add_index(&mut self, field: String, kind: IndexKind) {
        if self.indexes.iter().any(|(f, _)| *f == field) {
            return;
        }
        for s in self.segments.iter_mut().flatten() {
            let seg = &s.seg;
            s.index.add_field(&field, kind, |r| parse(seg.payload(r)));
        }
        self.indexes.push((field, kind));
    }

    /// Moves the growing rows into `frozen` for a seal job and starts a new growing segment.
    /// Returns the frozen rows, or `None` when there are no rows.
    pub fn freeze(&mut self) -> Option<Arc<Growing>> {
        debug_assert!(self.frozen.is_none(), "one seal job per collection");
        if self.growing.is_empty() {
            return None;
        }
        let rows = Arc::new(std::mem::replace(
            &mut self.growing,
            Growing::new(self.config.dim),
        ));
        for r in rows.live_rows() {
            self.map.insert(rows.id(r).clone(), Loc::Frozen(r));
        }
        self.frozen = Some(Frozen {
            deleted: vec![false; rows.len()],
            deleted_count: 0,
            rows: rows.clone(),
        });
        Some(rows)
    }

    fn remove(&mut self, id: &PointId) -> bool {
        match self.map.remove(id) {
            None => false,
            Some(Loc::Growing(r)) => {
                self.growing.delete(r);
                true
            }
            Some(Loc::Frozen(r)) => {
                let f = self.frozen.as_mut().expect("frozen rows exist");
                let d = &mut f.deleted[r as usize];
                if !*d {
                    *d = true;
                    f.deleted_count += 1;
                }
                true
            }
            Some(Loc::Sealed(s, r)) => {
                self.slot_mut(s).tomb.set(r);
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

    fn frozen_rows(&self) -> &Growing {
        &self.frozen.as_ref().expect("frozen rows exist").rows
    }

    pub fn vector(&self, loc: Loc) -> &[f32] {
        match loc {
            Loc::Growing(r) => self.growing.vector(r),
            Loc::Frozen(r) => self.frozen_rows().vector(r),
            Loc::Sealed(s, r) => self.slot(s).seg.vectors().get(r),
        }
    }

    pub fn payload(&self, loc: Loc) -> Option<&[u8]> {
        match loc {
            Loc::Growing(r) => self.growing.payload(r),
            Loc::Frozen(r) => self.frozen_rows().payload(r),
            Loc::Sealed(s, r) => self.slot(s).seg.payload(r),
        }
    }

    pub fn point_id(&self, loc: Loc) -> PointId {
        match loc {
            Loc::Growing(r) => self.growing.id(r).clone(),
            Loc::Frozen(r) => self.frozen_rows().id(r).clone(),
            Loc::Sealed(s, r) => self.slot(s).seg.point_id(r),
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
        for (si, s) in self.sealed() {
            let (res, plan) = self.search_segment(s, q, k, ef, filter);
            all.extend(res.into_iter().map(|n| Candidate {
                dist: n.distance(),
                loc: Loc::Sealed(si, n.id),
            }));
            explain.segments.push(plan);
        }
        let mut scan = |g: &Growing, extra: Option<&[bool]>, live: usize, loc: fn(u32) -> Loc| {
            if live == 0 {
                return;
            }
            let res = g.search(&self.dist, q, k, filter, extra);
            explain.segments.push(SegmentPlan {
                segment: None,
                rows: g.len(),
                live,
                strategy: Strategy::ExactScan,
                estimated_matches: None,
                index_used: false,
                exact_count: false,
                distance_computations: live as u64,
                fallback: false,
                returned: res.len(),
            });
            all.extend(res.into_iter().map(|n| Candidate {
                dist: n.distance(),
                loc: loc(n.id),
            }));
        };
        if let Some(f) = &self.frozen {
            scan(&f.rows, Some(&f.deleted), f.live(), Loc::Frozen);
        }
        scan(&self.growing, None, self.growing.live(), Loc::Growing);
        let key = |c: &Candidate| {
            let loc = match c.loc {
                Loc::Sealed(s, r) => (s, r),
                Loc::Frozen(r) => (u32::MAX - 1, r),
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

/// A segment as the compaction policy sees it.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct SegmentSize {
    pub slot: u32,
    pub rows: usize,
    pub live: usize,
}

/// Compaction policy parameters.
#[derive(Debug, Clone, Copy)]
pub(crate) struct CompactionPolicy {
    /// Rows in a freshly sealed segment: the size of tier 0.
    pub base: usize,
    /// Segments of one tier merged at once; each tier is `fanin` times the one below.
    pub fanin: usize,
    /// Rewrite a segment once this fraction of its rows is deleted.
    pub deleted_ratio: f64,
    /// Never produce a segment with more live rows than this.
    pub max_rows: usize,
}

impl CompactionPolicy {
    fn tier(&self, live: usize) -> u32 {
        let fanin = self.fanin.max(2);
        let mut cap = self.base.max(1).saturating_mul(fanin);
        let mut t = 0;
        while live >= cap {
            t += 1;
            if cap == usize::MAX {
                break; // saturated: everything this large shares the top tier
            }
            cap = cap.saturating_mul(fanin);
        }
        t
    }

    /// The slots to merge into one new segment, if any.
    ///
    /// 1. Segments with at least `deleted_ratio` of their rows deleted are rewritten (merged
    ///    together, smallest first, up to `max_rows`), which reclaims space and removes dead
    ///    graph nodes; an entirely deleted segment is simply dropped.
    /// 2. Otherwise, size-tiered: once a tier holds `fanin` segments, its `fanin` smallest are
    ///    merged into one segment of the next tier, so each row is rewritten O(log n) times.
    pub fn plan(&self, segs: &[SegmentSize]) -> Option<Vec<u32>> {
        let mut heavy: Vec<SegmentSize> = segs
            .iter()
            .copied()
            .filter(|s| {
                s.rows > 0 && (s.rows - s.live) as f64 >= self.deleted_ratio * s.rows as f64
            })
            .collect();
        if !heavy.is_empty() {
            heavy.sort_by_key(|s| (s.live, s.slot));
            let mut total = 0usize;
            let mut out = Vec::new();
            for s in heavy {
                if !out.is_empty() && total + s.live > self.max_rows {
                    break;
                }
                total += s.live;
                out.push(s.slot);
            }
            return Some(out);
        }
        let fanin = self.fanin.max(2);
        let mut tiers: std::collections::BTreeMap<u32, Vec<SegmentSize>> = Default::default();
        for s in segs {
            tiers.entry(self.tier(s.live)).or_default().push(*s);
        }
        for (_, mut group) in tiers {
            if group.len() < fanin {
                continue;
            }
            group.sort_by_key(|s| (s.live, s.slot));
            group.truncate(fanin);
            if group.iter().map(|s| s.live).sum::<usize>() <= self.max_rows {
                return Some(group.iter().map(|s| s.slot).collect());
            }
        }
        None
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn seg(slot: u32, rows: usize, live: usize) -> SegmentSize {
        SegmentSize { slot, rows, live }
    }

    const P: CompactionPolicy = CompactionPolicy {
        base: 100,
        fanin: 4,
        deleted_ratio: 0.3,
        max_rows: 10_000,
    };

    #[test]
    fn tiers_are_powers_of_the_fanin() {
        assert_eq!(P.tier(0), 0);
        assert_eq!(P.tier(399), 0);
        assert_eq!(P.tier(400), 1);
        assert_eq!(P.tier(1_599), 1);
        assert_eq!(P.tier(1_600), 2);
        assert!(P.tier(usize::MAX) > P.tier(1_600)); // terminates when the cap saturates
    }

    #[test]
    fn merges_a_full_tier_smallest_first() {
        let segs = [seg(0, 100, 100), seg(1, 90, 90), seg(2, 100, 100)];
        assert_eq!(P.plan(&segs), None);
        let segs = [
            seg(0, 100, 100),
            seg(1, 90, 90),
            seg(2, 100, 100),
            seg(3, 400, 400), // tier 1
            seg(4, 95, 95),
            seg(5, 99, 99),
        ];
        assert_eq!(P.plan(&segs), Some(vec![1, 4, 5, 0]));
    }

    #[test]
    fn rewrites_heavily_deleted_segments_first() {
        let segs = [
            seg(0, 100, 100),
            seg(1, 100, 100),
            seg(2, 100, 100),
            seg(3, 100, 100),
            seg(7, 1000, 600),
            seg(8, 50, 0),
        ];
        assert_eq!(P.plan(&segs), Some(vec![8, 7]));
        let small = CompactionPolicy { max_rows: 500, ..P };
        // over the cap: the first heavy segment still goes alone
        assert_eq!(
            small.plan(&[seg(7, 1000, 600), seg(9, 1000, 650)]),
            Some(vec![7])
        );
    }

    #[test]
    fn respects_the_size_cap() {
        let small = CompactionPolicy { max_rows: 300, ..P };
        let segs = [
            seg(0, 100, 100),
            seg(1, 100, 100),
            seg(2, 100, 100),
            seg(3, 100, 100),
        ];
        assert_eq!(small.plan(&segs), None);
    }
}
