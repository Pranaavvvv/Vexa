//! Seal and compaction jobs.
//!
//! A job is *begun* under `wal` and `state` (cheap: freeze the growing rows, or pick segments
//! and snapshot their tombstones), *built* with no engine lock held (the HNSW graph and the
//! segment file, the expensive part), and *installed* under `sync`, `wal` and `state`. Writes
//! and searches continue between begin and install; install reconciles what changed meanwhile
//! (rows deleted or replaced after the begin become tombstones of the new segment).
//!
//! Install order on disk, which is what makes a crash at any point recoverable:
//! 1. the log is fsynced (everything the new files reflect is durable in the WAL first, so a
//!    file can never hold a write that a crash could take out of the log);
//! 2. the new segment file was written and fsynced by the build;
//! 3. tombstone files are written (they may run ahead of the manifest, never behind);
//! 4. the manifest is replaced atomically: this is the commit point;
//! 5. files the manifest no longer references are deleted (deferred until after the commit
//!    and after the in-memory swap, so no search can still be reading them; a crash before
//!    the deletion leaves orphans that the next open removes).

use super::{Database, lock, read, write};
use crate::collection::{Loc, SealedSegment, SegmentSize};
use crate::error::{EngineError, EngineResult};
use crate::growing::Growing;
use crate::manifest::SegmentEntry;
use crate::options::CollectionConfig;
use crate::payload_index::IndexKind;
use crate::segment::{Segment, SegmentData, Verify, segment_file_name, write_segment};
use crate::tombstones::{self, Tombstones};
use std::collections::HashSet;
use std::sync::Arc;
use vexa_core::{AlignedVectors, Distance, PointId};
use vexa_index::HnswGraph;
use vexa_storage::StorageError;
use vexa_storage::fs::write_atomic;

/// A seal or compaction job, begun with [`Database::begin_seal`] or
/// [`Database::begin_compaction`] and completed with [`Database::run_job`].
///
/// Background maintenance uses the same jobs; the explicit API exists so tests (the crash
/// simulator in particular) can interleave writes with a job deterministically. A begun job
/// must be run: until then its collection cannot be sealed again.
#[derive(Debug)]
pub struct MaintenanceJob {
    cid: u64,
    /// Id for the new segment.
    sid: u64,
    config: CollectionConfig,
    specs: Vec<(String, IndexKind)>,
    kind: JobKind,
    built: Option<Built>,
}

#[derive(Debug)]
enum JobKind {
    Seal {
        /// Every data op on the collection up to here is in segments or in `rows`.
        seq: u64,
        rows: Option<Arc<Growing>>,
    },
    Compact {
        sources: Vec<Source>,
    },
}

#[derive(Debug)]
struct Source {
    slot: u32,
    id: u64,
    seg: Arc<Segment>,
    /// Deletions when the job began: rows deleted later become tombstones of the new segment.
    snapshot: Tombstones,
}

#[derive(Debug)]
struct Built {
    seg: Option<SealedSegment>,
    /// Per new row: (source index, source row); seals use source 0, the frozen rows.
    origin: Vec<(u32, u32)>,
    ids: Vec<PointId>,
}

impl MaintenanceJob {
    /// True for a seal job, false for a compaction.
    pub fn is_seal(&self) -> bool {
        matches!(self.kind, JobKind::Seal { .. })
    }

    /// Segments a compaction merges (0 for a seal).
    pub fn sources(&self) -> usize {
        match &self.kind {
            JobKind::Seal { .. } => 0,
            JobKind::Compact { sources } => sources.len(),
        }
    }
}

impl Database {
    /// Begins sealing a collection: its growing rows are frozen (still searchable) and new
    /// writes go to a fresh growing segment. `None` when there is nothing to seal or a seal is
    /// already in flight.
    pub fn begin_seal(&self, collection: &str) -> EngineResult<Option<MaintenanceJob>> {
        let id = self.lookup(collection)?.id;
        self.begin_seal_id(id)
    }

    /// Begins a compaction chosen by the collection's policy. `None` when the policy finds
    /// nothing to merge or a compaction is already in flight.
    pub fn begin_compaction(&self, collection: &str) -> EngineResult<Option<MaintenanceJob>> {
        let id = self.lookup(collection)?.id;
        self.begin_compaction_id(id)
    }

    pub(super) fn begin_seal_id(&self, cid: u64) -> EngineResult<Option<MaintenanceJob>> {
        let inner = &*self.inner;
        let w = lock(&inner.wal)?;
        w.check()?;
        let mut st = write(&inner.state)?;
        let (seq, sid) = (st.applied, st.next_segment_id);
        let Some(c) = st.collections.get_mut(&cid) else {
            return Ok(None);
        };
        if c.sealing || !c.dirty() {
            return Ok(None);
        }
        c.sealing = true;
        let rows = c.freeze();
        let job = MaintenanceJob {
            cid,
            sid,
            config: c.config.clone(),
            specs: c.indexes.clone(),
            kind: JobKind::Seal {
                seq,
                rows: rows.clone(),
            },
            built: None,
        };
        if rows.is_some() {
            st.next_segment_id += 1;
        }
        Ok(Some(job))
    }

    pub(super) fn begin_compaction_id(&self, cid: u64) -> EngineResult<Option<MaintenanceJob>> {
        let inner = &*self.inner;
        let w = lock(&inner.wal)?;
        w.check()?;
        let mut st = write(&inner.state)?;
        let sid = st.next_segment_id;
        let Some(c) = st.collections.get_mut(&cid) else {
            return Ok(None);
        };
        if c.compacting {
            return Ok(None);
        }
        let sizes: Vec<SegmentSize> = c
            .sealed()
            .map(|(slot, s)| SegmentSize {
                slot,
                rows: s.seg.len(),
                live: s.live(),
            })
            .collect();
        let Some(slots) = inner.opts.compaction_policy().plan(&sizes) else {
            return Ok(None);
        };
        c.compacting = true;
        let sources = slots
            .into_iter()
            .map(|slot| {
                let s = c.slot(slot);
                Source {
                    slot,
                    id: s.id(),
                    seg: s.seg.clone(),
                    snapshot: s.tomb.clone(),
                }
            })
            .collect();
        let job = MaintenanceJob {
            cid,
            sid,
            config: c.config.clone(),
            specs: c.indexes.clone(),
            kind: JobKind::Compact { sources },
            built: None,
        };
        st.next_segment_id += 1;
        Ok(Some(job))
    }

    /// Builds (if not yet built) and installs a job.
    pub fn run_job(&self, mut job: MaintenanceJob) -> EngineResult<()> {
        if job.built.is_none() {
            let built = self.build(&job);
            match built {
                Ok(b) => job.built = Some(b),
                Err(e) => return Err(lock(&self.inner.wal)?.poison(e)),
            }
        }
        match job.kind {
            JobKind::Seal { .. } => self.install_seal(job),
            JobKind::Compact { .. } => self.install_compaction(job),
        }
    }

    /// Writes the job's segment file. Takes no engine lock.
    fn build(&self, job: &MaintenanceJob) -> Result<Built, StorageError> {
        let dim = job.config.dim;
        let mut vectors = AlignedVectors::new(dim);
        let mut ids = Vec::new();
        let mut payloads = Vec::new();
        let mut origin = Vec::new();
        let (mut min_seq, mut max_seq) = (u64::MAX, 0u64);
        match &job.kind {
            JobKind::Seal { rows: None, .. } => {}
            JobKind::Seal { rows: Some(g), .. } => {
                for r in g.live_rows() {
                    vectors.push(g.vector(r)).expect("same dimension");
                    ids.push(g.id(r).clone());
                    payloads.push(g.payload(r).map(<[u8]>::to_vec));
                    origin.push((0, r));
                }
                if let Some((lo, hi)) = g.seq_range() {
                    (min_seq, max_seq) = (lo, hi);
                }
            }
            JobKind::Compact { sources } => {
                for (si, src) in sources.iter().enumerate() {
                    let rows = src.seg.vectors();
                    for r in 0..src.seg.len() as u32 {
                        if src.snapshot.is_deleted(r) {
                            continue;
                        }
                        vectors.push(rows.get(r)).expect("same dimension");
                        ids.push(src.seg.point_id(r));
                        payloads.push(src.seg.payload(r).map(<[u8]>::to_vec));
                        origin.push((si as u32, r));
                    }
                    min_seq = min_seq.min(src.seg.meta().min_seq);
                    max_seq = max_seq.max(src.seg.meta().max_seq);
                }
            }
        }
        if ids.is_empty() {
            return Ok(Built {
                seg: None,
                origin,
                ids,
            });
        }
        let dist = Distance::new(job.config.metric);
        let graph = (ids.len() >= self.inner.opts.min_graph_rows)
            .then(|| HnswGraph::build(&vectors, &dist, job.config.hnsw));
        let (fs, dir) = (&*self.inner.fs, &*self.inner.dir);
        let path = dir.join(segment_file_name(job.sid));
        write_segment(
            fs,
            &path,
            &SegmentData {
                segment_id: job.sid,
                metric: job.config.metric,
                min_seq: min_seq.min(max_seq),
                max_seq,
                vectors: &vectors,
                graph: graph.as_ref(),
                ids: &ids,
                payloads: &payloads,
            },
        )?;
        let seg = Segment::open(fs, &path, Verify::Light)?;
        let tomb = Tombstones::new(seg.len());
        Ok(Built {
            seg: Some(SealedSegment::new(Arc::new(seg), tomb, &job.specs)),
            origin,
            ids,
        })
    }

    /// The collection went away while the job ran: drop its file (best effort; the next open
    /// removes it otherwise).
    fn discard(&self, job: &MaintenanceJob) {
        if job.built.as_ref().is_some_and(|b| b.seg.is_some()) {
            let fs = &*self.inner.fs;
            let _ = fs.remove_file(&self.inner.dir.join(segment_file_name(job.sid)));
            let _ = fs.sync_dir(&self.inner.dir);
        }
    }

    fn install_seal(&self, mut job: MaintenanceJob) -> EngineResult<()> {
        let inner = &*self.inner;
        let (fs, dir) = (&*inner.fs, &*inner.dir);
        let JobKind::Seal { seq, .. } = job.kind else {
            unreachable!("seal job")
        };
        let mut durable = lock(&inner.sync)?;
        let mut w = lock(&inner.wal)?;
        w.check()?;
        self.sync_locked(&mut durable, &mut w)?;
        let st = read(&inner.state)?;
        let Some(c) = st.collections.get(&job.cid) else {
            drop((st, w, durable));
            self.discard(&job);
            return Ok(());
        };
        let built = job.built.take().expect("built before install");
        // Rows deleted or replaced after the freeze.
        let new_tomb = built.seg.as_ref().map(|s| {
            let mut t = Tombstones::new(s.seg.len());
            let f = c.frozen.as_ref().expect("a seal with rows froze them");
            for (i, &(_, r)) in built.origin.iter().enumerate() {
                if f.deleted[r as usize] {
                    t.set(i as u32);
                }
            }
            t
        });
        // Deletions in older segments not yet on disk: `persisted_upto` moves to `seq`, so the
        // ones up to `seq` must be; writing all of them is allowed (ahead, never behind).
        let tomb_writes: Vec<(u32, u64, Vec<u8>, usize)> = c
            .sealed()
            .filter(|(_, s)| s.tomb.count() != s.persisted_deleted)
            .map(|(slot, s)| (slot, s.id(), s.tomb.encode(s.id()), s.tomb.count()))
            .collect();
        let applied = st.applied;
        let clean: Vec<u64> = st
            .collections
            .values()
            .filter(|o| o.id != job.cid && !o.dirty())
            .map(|o| o.id)
            .collect();
        let mut m = st.manifest();
        m.generation += 1;
        for ce in &mut m.collections {
            if ce.id == job.cid {
                ce.persisted_upto = ce.persisted_upto.max(seq);
                for (_, id, _, n) in &tomb_writes {
                    for se in ce.segments.iter_mut().filter(|se| se.id == *id) {
                        se.deleted = *n as u64;
                    }
                }
                if let (Some(s), Some(t)) = (&built.seg, &new_tomb) {
                    ce.segments.push(SegmentEntry {
                        id: job.sid,
                        rows: s.seg.len() as u64,
                        deleted: t.count() as u64,
                    });
                }
            } else if clean.contains(&ce.id) {
                // Nothing unpersisted: lets the WAL floor move past this collection.
                ce.persisted_upto = applied;
            }
        }
        drop(st);

        for (_, id, bytes, _) in &tomb_writes {
            if let Err(e) = write_atomic(fs, &dir.join(tombstones::file_name(*id)), bytes) {
                return Err(w.poison(e));
            }
        }
        if let Some(t) = new_tomb.as_ref().filter(|t| t.count() > 0) {
            let path = dir.join(tombstones::file_name(job.sid));
            if let Err(e) = write_atomic(fs, &path, &t.encode(job.sid)) {
                return Err(w.poison(e));
            }
        }
        if let Err(e) = m.store(fs, dir) {
            return Err(w.poison(e));
        }

        // Committed: swap in memory.
        let mut st = write(&inner.state)?;
        st.generation = m.generation;
        st.manifest_seq = m.seq;
        for id in &clean {
            if let Some(o) = st.collections.get_mut(id) {
                o.persisted_upto = applied;
            }
        }
        let c = st.collections.get_mut(&job.cid).expect("checked above");
        for (slot, _, _, n) in tomb_writes {
            c.slot_mut(slot).persisted_deleted = n;
        }
        let frozen = c.frozen.take();
        if let (Some(mut s), Some(t), Some(f)) = (built.seg, new_tomb, frozen) {
            s.persisted_deleted = t.count();
            s.tomb = t;
            s.ensure_indexes(&c.indexes);
            let slot = c.insert_segment(s);
            for (i, &(_, r)) in built.origin.iter().enumerate() {
                if !f.deleted[r as usize] {
                    let prev = c
                        .map
                        .insert(built.ids[i].clone(), Loc::Sealed(slot, i as u32));
                    debug_assert_eq!(prev, Some(Loc::Frozen(r)));
                }
            }
        }
        c.sealing = false;
        c.persisted_upto = c.persisted_upto.max(seq);
        let floor = st.wal_floor();
        drop(st);

        // Start a new log file so the old ones can go.
        if w.writer.last_seq().is_some() {
            match vexa_storage::wal::WalWriter::create(
                inner.fs.clone(),
                dir,
                w.next_seq,
                inner.opts.wal_roll_bytes,
            ) {
                Ok(nw) => w.writer = nw,
                Err(e) => return Err(w.poison(e)),
            }
        }
        if let Err(e) = vexa_storage::wal::remove_obsolete(fs, dir, floor) {
            return Err(w.poison(e));
        }
        Ok(())
    }

    fn install_compaction(&self, mut job: MaintenanceJob) -> EngineResult<()> {
        let inner = &*self.inner;
        let (fs, dir) = (&*inner.fs, &*inner.dir);
        let JobKind::Compact { sources } =
            std::mem::replace(&mut job.kind, JobKind::Seal { seq: 0, rows: None })
        else {
            unreachable!("compaction job")
        };
        let mut durable = lock(&inner.sync)?;
        let mut w = lock(&inner.wal)?;
        w.check()?;
        // The new segment leaves out rows deleted before the job began: those deletions must
        // be durable before a manifest references it.
        self.sync_locked(&mut durable, &mut w)?;
        let st = read(&inner.state)?;
        let Some(c) = st.collections.get(&job.cid) else {
            drop((st, w, durable));
            self.discard(&job);
            return Ok(());
        };
        for src in &sources {
            if c.segments
                .get(src.slot as usize)
                .and_then(Option::as_ref)
                .map(SealedSegment::id)
                != Some(src.id)
            {
                return Err(EngineError::Invariant(format!(
                    "segment {} left slot {} during its compaction",
                    src.id, src.slot
                )));
            }
        }
        let built = job.built.take().expect("built before install");
        let new_tomb = built.seg.as_ref().map(|s| {
            let mut t = Tombstones::new(s.seg.len());
            for (i, &(si, r)) in built.origin.iter().enumerate() {
                if c.slot(sources[si as usize].slot).tomb.is_deleted(r) {
                    t.set(i as u32);
                }
            }
            t
        });
        let gone: HashSet<u64> = sources.iter().map(|s| s.id).collect();
        let mut m = st.manifest();
        m.generation += 1;
        for ce in m.collections.iter_mut().filter(|ce| ce.id == job.cid) {
            ce.segments.retain(|se| !gone.contains(&se.id));
            if let (Some(s), Some(t)) = (&built.seg, &new_tomb) {
                ce.segments.push(SegmentEntry {
                    id: job.sid,
                    rows: s.seg.len() as u64,
                    deleted: t.count() as u64,
                });
            }
        }
        drop(st);

        if let Some(t) = new_tomb.as_ref().filter(|t| t.count() > 0) {
            let path = dir.join(tombstones::file_name(job.sid));
            if let Err(e) = write_atomic(fs, &path, &t.encode(job.sid)) {
                return Err(w.poison(e));
            }
        }
        if let Err(e) = m.store(fs, dir) {
            return Err(w.poison(e));
        }

        let mut st = write(&inner.state)?;
        st.generation = m.generation;
        st.manifest_seq = m.seq;
        let c = st.collections.get_mut(&job.cid).expect("checked above");
        for src in &sources {
            c.segments[src.slot as usize] = None;
        }
        if let (Some(mut s), Some(t)) = (built.seg, new_tomb) {
            s.persisted_deleted = t.count();
            s.ensure_indexes(&c.indexes);
            let slot = c.insert_segment(SealedSegment { tomb: t, ..s });
            for (i, &(si, r)) in built.origin.iter().enumerate() {
                if !c.slot(slot).tomb.is_deleted(i as u32) {
                    let prev = c
                        .map
                        .insert(built.ids[i].clone(), Loc::Sealed(slot, i as u32));
                    debug_assert_eq!(prev, Some(Loc::Sealed(sources[si as usize].slot, r)));
                }
            }
        }
        c.compacting = false;
        drop(st);
        drop((w, durable));

        // Deferred deletion: the manifest no longer references the sources and no search can
        // reach them (they left the state under the write lock); drop our mappings, then the
        // files. Anything left after a crash is an orphan the next open removes.
        let ids: Vec<u64> = sources.iter().map(|s| s.id).collect();
        drop(sources);
        for id in ids {
            let _ = fs.remove_file(&dir.join(segment_file_name(id)));
            let del = dir.join(tombstones::file_name(id));
            if fs.exists(&del) {
                let _ = fs.remove_file(&del);
            }
        }
        let _ = fs.sync_dir(dir);
        Ok(())
    }
}
