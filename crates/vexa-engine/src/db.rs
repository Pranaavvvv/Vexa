//! The database: catalog, write path with group commit, checkpoints, background maintenance
//! and recovery.
//!
//! Lock order is always `maint` -> `compaction` -> `sync` -> `wal` -> `state`.
//! * `maint` serializes seal runs (the sealer thread, inline seals, checkpoint);
//!   `compaction` serializes compaction runs (the compactor thread, `compact`, the compaction
//!   step of checkpoint). Seal and compaction jobs install independently. A job itself runs in three steps: *begin* (under `wal` and `state`, cheap:
//!   freeze rows or snapshot segments), *build* (no engine lock: HNSW graph and segment file)
//!   and *install* (under `sync`, `wal` and `state`: tombstones, manifest, in-memory swap), so
//!   writes and searches continue while segments are built (D023).
//! * `wal` serializes sequence assignment and appends, and holds the catalog view that writes
//!   are validated against, so validation and logging are atomic.
//! * `sync` is held by whoever is making the log durable and applying the ops it covers, so ops
//!   are applied to `state` in sequence order and only once durable (policy `Always`).
//! * `state` is the queryable in-memory state; searches take it shared. Everything that
//!   changes it also holds `wal`.
//!
//! Any I/O error on the write path poisons the database: later writes fail with `unavailable`
//! until it is reopened (after a failed fsync the page cache can no longer be trusted, D017).

use crate::collection::{Collection, Loc, SealedSegment};

mod maintenance;
mod worker;

use crate::error::{EngineError, EngineResult};
use crate::filter::{Filter, valid_field};
use crate::manifest::{CollectionEntry, Manifest, SegmentEntry};
use crate::ops::{Op, PreparedPoint};
use crate::options::{
    CollectionConfig, DbOptions, FsyncPolicy, MAX_BATCH, MAX_K, MAX_PAYLOAD_BYTES, validate_name,
};
use crate::payload_index::IndexKind;
use crate::planner::Explain;
use crate::segment::{Verify, open_referenced, parse_segment_file_name, segment_file_name};
use crate::sync::{Mutex, MutexGuard, RwLock, RwLockReadGuard, RwLockWriteGuard, TryLockError};
use crate::tombstones::{self, Tombstones};
pub use maintenance::MaintenanceJob;
use std::collections::{BTreeMap, HashMap, HashSet, VecDeque};
use std::path::{Path, PathBuf};
use std::sync::Arc;
use vexa_core::{PointId, VexaError};
use vexa_storage::wal::{self, WalWriter};
use vexa_storage::{Fs, StorageError};

/// A point as supplied by a client.
#[derive(Debug, Clone, PartialEq)]
pub struct Point {
    /// External id.
    pub id: PointId,
    /// Vector (any finite values; normalized on insert for cosine).
    pub vector: Vec<f32>,
    /// Optional JSON object.
    pub payload: Option<serde_json::Value>,
}

impl Point {
    /// A point without payload.
    pub fn new(id: impl Into<PointId>, vector: Vec<f32>) -> Point {
        Point {
            id: id.into(),
            vector,
            payload: None,
        }
    }

    /// Adds a payload.
    pub fn with_payload(mut self, payload: serde_json::Value) -> Point {
        self.payload = Some(payload);
        self
    }
}

/// A k-nearest-neighbor query.
#[derive(Debug, Clone, PartialEq)]
pub struct SearchRequest {
    /// Query vector.
    pub vector: Vec<f32>,
    /// Number of results.
    pub k: usize,
    /// Beam width (defaults to the collection's `ef_search`).
    pub ef: Option<usize>,
    /// Return payloads.
    pub with_payload: bool,
    /// Return stored (prepared) vectors.
    pub with_vector: bool,
    /// Only points whose payload matches.
    pub filter: Option<Filter>,
}

impl SearchRequest {
    /// Top-`k` for `vector` with defaults.
    pub fn new(vector: Vec<f32>, k: usize) -> SearchRequest {
        SearchRequest {
            vector,
            k,
            ef: None,
            with_payload: false,
            with_vector: false,
            filter: None,
        }
    }

    /// Adds a filter.
    pub fn with_filter(mut self, filter: Filter) -> SearchRequest {
        self.filter = Some(filter);
        self
    }
}

/// One search result.
#[derive(Debug, Clone, PartialEq)]
pub struct Hit {
    /// Point id.
    pub id: PointId,
    /// Score: L2 squared distance (smaller is closer), cosine similarity or dot product
    /// (larger is closer).
    pub score: f32,
    /// Payload, if requested.
    pub payload: Option<serde_json::Value>,
    /// Stored vector, if requested.
    pub vector: Option<Vec<f32>>,
}

/// A stored point.
#[derive(Debug, Clone, PartialEq)]
pub struct Record {
    /// Point id.
    pub id: PointId,
    /// Stored (prepared) vector.
    pub vector: Vec<f32>,
    /// Payload.
    pub payload: Option<serde_json::Value>,
}

/// Collection statistics.
#[derive(Debug, Clone, PartialEq)]
pub struct CollectionInfo {
    /// Name.
    pub name: String,
    /// Configuration.
    pub config: CollectionConfig,
    /// Live points.
    pub points: usize,
    /// Sealed segments.
    pub segments: usize,
    /// Rows in the growing segment (including replaced or deleted ones).
    pub growing_rows: usize,
    /// Live rows a seal job is turning into a segment.
    pub sealing_rows: usize,
    /// Deleted rows still held by sealed segments.
    pub deleted_rows: usize,
    /// Indexed payload fields.
    pub indexes: Vec<(String, IndexKind)>,
    /// Approximate memory held by payload indexes, in bytes.
    pub index_bytes: usize,
    /// Data operations up to this sequence number are in segments.
    pub persisted_upto: u64,
}

/// What `open` found and repaired.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct RecoveryReport {
    /// Manifest generation found (1: new database).
    pub manifest_generation: u64,
    /// WAL records replayed past the floor.
    pub wal_records: u64,
    /// Torn WAL tail removed: file and bytes.
    pub wal_truncated: Option<(String, u64)>,
    /// Unreferenced files removed (temporary files, segments of unfinished checkpoints).
    pub orphans_removed: Vec<String>,
    /// WAL files no longer needed.
    pub wal_files_removed: Vec<String>,
}

#[derive(Debug, Clone)]
struct CatalogEntry {
    id: u64,
    config: CollectionConfig,
}

#[derive(Debug)]
struct WalState {
    writer: WalWriter,
    next_seq: u64,
    /// Logged but not yet durable+applied (policy `Always`), in sequence order.
    pending: VecDeque<(u64, Op)>,
    poisoned: Option<String>,
    /// `shutdown` was called.
    closed: bool,
    catalog: HashMap<String, CatalogEntry>,
}

impl WalState {
    fn check(&self) -> EngineResult<()> {
        if self.closed {
            return Err(EngineError::Unavailable(
                "the database was shut down".into(),
            ));
        }
        match &self.poisoned {
            None => Ok(()),
            Some(why) => Err(EngineError::Unavailable(format!(
                "database is read-only after an I/O error ({why}); reopen it"
            ))),
        }
    }

    fn poison(&mut self, e: StorageError) -> EngineError {
        if self.poisoned.is_none() {
            self.poisoned = Some(e.to_string());
        }
        EngineError::Storage(e)
    }
}

#[derive(Debug, Default)]
struct State {
    collections: BTreeMap<u64, Collection>,
    names: HashMap<String, u64>,
    generation: u64,
    next_segment_id: u64,
    next_collection_id: u64,
    /// Highest sequence number applied.
    applied: u64,
    /// `seq` of the manifest on disk.
    manifest_seq: u64,
}

impl State {
    fn apply(&mut self, seq: u64, op: Op) {
        self.applied = self.applied.max(seq);
        match op {
            Op::Create { id, name, config } => {
                self.next_collection_id = self.next_collection_id.max(id + 1);
                self.names.insert(name.clone(), id);
                self.collections
                    .insert(id, Collection::new(id, name, config, seq));
            }
            Op::Drop { id } => {
                if let Some(c) = self.collections.remove(&id) {
                    self.names.remove(&c.name);
                }
            }
            Op::CreateIndex {
                collection,
                field,
                kind,
            } => {
                if let Some(c) = self.collections.get_mut(&collection) {
                    c.add_index(field, kind);
                }
            }
            Op::Upsert { collection, .. } | Op::Delete { collection, .. } => {
                if let Some(c) = self.collections.get_mut(&collection) {
                    c.apply(seq, op);
                }
            }
        }
    }

    fn collection(&self, name: &str) -> EngineResult<&Collection> {
        self.names
            .get(name)
            .and_then(|id| self.collections.get(id))
            .ok_or_else(|| EngineError::CollectionNotFound(name.into()))
    }

    /// The manifest describing what is on disk now (persisted tombstone counts).
    fn manifest(&self) -> Manifest {
        Manifest {
            generation: self.generation,
            seq: self.applied,
            next_segment_id: self.next_segment_id,
            next_collection_id: self.next_collection_id,
            collections: self
                .collections
                .values()
                .map(|c| CollectionEntry {
                    id: c.id,
                    name: c.name.clone(),
                    config: c.config.clone(),
                    persisted_upto: c.persisted_upto,
                    segments: c
                        .sealed()
                        .map(|(_, s)| SegmentEntry {
                            id: s.id(),
                            rows: s.seg.len() as u64,
                            deleted: s.persisted_deleted as u64,
                        })
                        .collect(),
                    indexes: c.indexes.clone(),
                })
                .collect(),
        }
    }

    fn wal_floor(&self) -> u64 {
        self.collections
            .values()
            .map(|c| c.persisted_upto)
            .fold(self.manifest_seq, u64::min)
    }
}

#[derive(Debug)]
struct Inner {
    fs: Arc<dyn Fs>,
    dir: PathBuf,
    opts: DbOptions,
    /// Serializes seal runs.
    maint: Mutex<()>,
    /// Serializes compaction runs.
    compaction: Mutex<()>,
    /// Highest durable sequence number.
    sync: Mutex<u64>,
    wal: Mutex<WalState>,
    state: RwLock<State>,
    signals: worker::Signals,
}

/// An open database. Cheap to clone; all clones share one instance. Dropping the last clone
/// stops the background worker (waiting for a job in progress) and flushes the log.
#[derive(Debug, Clone)]
pub struct Database {
    inner: Arc<Inner>,
    /// Present in handles given to users (not in the worker's own handle): the last one to
    /// drop stops the worker.
    guard: Option<Arc<worker::Guard>>,
}

fn poisoned_lock() -> EngineError {
    EngineError::Unavailable("a thread panicked while holding an engine lock".into())
}

fn lock<T>(m: &Mutex<T>) -> EngineResult<MutexGuard<'_, T>> {
    m.lock().map_err(|_| poisoned_lock())
}

fn read<T>(m: &RwLock<T>) -> EngineResult<RwLockReadGuard<'_, T>> {
    m.read().map_err(|_| poisoned_lock())
}

fn write<T>(m: &RwLock<T>) -> EngineResult<RwLockWriteGuard<'_, T>> {
    m.write().map_err(|_| poisoned_lock())
}

fn corrupt(path: &Path, reason: impl Into<String>) -> EngineError {
    EngineError::Storage(StorageError::corrupt(path, reason))
}

fn invalid(reason: impl Into<String>) -> EngineError {
    EngineError::Invalid(VexaError::InvalidArgument(reason.into()))
}

fn parse_payload(b: Option<&[u8]>) -> EngineResult<Option<serde_json::Value>> {
    b.map(|b| {
        serde_json::from_slice(b)
            .map_err(|e| EngineError::Invariant(format!("stored payload is not JSON: {e}")))
    })
    .transpose()
}

fn prepare_point(cfg: &CollectionConfig, p: Point) -> EngineResult<PreparedPoint> {
    p.id.validate()?;
    let vector = cfg.metric.prepare(&p.vector, cfg.dim)?.into_owned();
    let payload = match p.payload {
        None => None,
        Some(v) if v.is_object() => {
            let b = serde_json::to_vec(&v).map_err(|e| invalid(e.to_string()))?;
            if b.len() > MAX_PAYLOAD_BYTES {
                return Err(invalid(format!(
                    "payload of {} bytes exceeds {MAX_PAYLOAD_BYTES}",
                    b.len()
                )));
            }
            Some(b)
        }
        Some(_) => return Err(invalid("payload must be a JSON object")),
    };
    Ok(PreparedPoint {
        id: p.id,
        vector,
        payload,
    })
}

impl Database {
    /// Opens (or creates) the database in `dir`, recovering from the WAL.
    pub fn open(fs: Arc<dyn Fs>, dir: impl AsRef<Path>, opts: DbOptions) -> EngineResult<Database> {
        Ok(Database::open_with_report(fs, dir, opts)?.0)
    }

    /// Like [`Database::open`], also returning what recovery did.
    pub fn open_with_report(
        fs: Arc<dyn Fs>,
        dir: impl AsRef<Path>,
        opts: DbOptions,
    ) -> EngineResult<(Database, RecoveryReport)> {
        opts.validate()?;
        let dir = dir.as_ref().to_path_buf();
        fs.create_dir_all(&dir)?;
        let mut report = RecoveryReport::default();
        let manifest = match Manifest::load(&*fs, &dir)? {
            Some(m) => m,
            None => {
                if !wal::list_files(&*fs, &dir)?.is_empty() {
                    return Err(corrupt(&dir, "WAL files exist but the MANIFEST is missing"));
                }
                let m = Manifest {
                    generation: 1,
                    ..Manifest::default()
                };
                m.store(&*fs, &dir)?;
                m
            }
        };
        report.manifest_generation = manifest.generation;
        let mut st = State {
            generation: manifest.generation,
            next_segment_id: manifest.next_segment_id,
            next_collection_id: manifest.next_collection_id,
            applied: manifest.seq,
            manifest_seq: manifest.seq,
            ..State::default()
        };
        for ce in &manifest.collections {
            let c = load_collection(&*fs, &dir, ce)?;
            st.names.insert(c.name.clone(), c.id);
            st.collections.insert(c.id, c);
        }

        // Replay the log past the floor.
        let floor = manifest.wal_floor();
        let mut catalog_changed = false;
        let summary = wal::replay(&*fs, &dir, floor, |rec| {
            let op = Op::decode(rec.op, &rec.payload)
                .map_err(|r| StorageError::corrupt(&dir, format!("WAL record {}: {r}", rec.seq)))?;
            if op.is_catalog() {
                if rec.seq <= manifest.seq {
                    return Ok(());
                }
                if let Op::Create { id, name, .. } = &op
                    && (st.collections.contains_key(id) || st.names.contains_key(name))
                {
                    return Err(StorageError::corrupt(
                        &dir,
                        format!("WAL record {} recreates collection {name}", rec.seq),
                    ));
                }
                catalog_changed = true;
            }
            st.apply(rec.seq, op);
            Ok(())
        })?;
        report.wal_records = summary.records;
        report.wal_truncated = summary.truncated.clone();
        let last = st
            .collections
            .values()
            .map(|c| c.persisted_upto)
            .chain([manifest.seq, st.applied, summary.last_seq.unwrap_or(0)])
            .max()
            .unwrap_or(0);
        st.applied = last;
        let next_seq = last + 1;
        if catalog_changed {
            st.generation += 1;
            st.manifest().store(&*fs, &dir)?;
            st.manifest_seq = st.applied;
        }

        // Remove files no manifest refers to: leftovers of unfinished writes.
        let referenced: HashSet<u64> = st
            .collections
            .values()
            .flat_map(|c| c.sealed().map(|(_, s)| s.id()))
            .collect();
        for name in fs.list(&dir)? {
            let orphan = name.ends_with(".tmp")
                || parse_segment_file_name(&name).is_some_and(|id| !referenced.contains(&id))
                || tombstones::parse_file_name(&name).is_some_and(|id| !referenced.contains(&id));
            if orphan {
                fs.remove_file(&dir.join(&name))?;
                report.orphans_removed.push(name);
            }
        }
        if !report.orphans_removed.is_empty() {
            fs.sync_dir(&dir)?;
        }

        // New records go to a new file; old files go once the floor passes them.
        let writer = WalWriter::create(fs.clone(), &dir, next_seq, opts.wal_roll_bytes)?;
        report.wal_files_removed = wal::remove_obsolete(&*fs, &dir, st.wal_floor())?;
        let catalog = st
            .collections
            .values()
            .map(|c| {
                (
                    c.name.clone(),
                    CatalogEntry {
                        id: c.id,
                        config: c.config.clone(),
                    },
                )
            })
            .collect();
        let background = opts.background || matches!(opts.fsync, FsyncPolicy::Interval { .. });
        let inner = Arc::new(Inner {
            fs,
            dir,
            opts,
            maint: Mutex::new(()),
            compaction: Mutex::new(()),
            sync: Mutex::new(last),
            wal: Mutex::new(WalState {
                writer,
                next_seq,
                pending: VecDeque::new(),
                poisoned: None,
                closed: false,
                catalog,
            }),
            state: RwLock::new(st),
            signals: worker::Signals::default(),
        });
        let mut roles = Vec::new();
        if background {
            roles.push(worker::Role::Sealer);
        }
        if inner.opts.background && inner.opts.compaction {
            roles.push(worker::Role::Compactor);
        }
        let mut threads = Vec::new();
        for role in roles {
            match worker::spawn(inner.clone(), role) {
                Ok(t) => threads.push(t),
                Err(e) => {
                    worker::Guard::new(inner.clone(), threads).stop();
                    return Err(EngineError::Unavailable(format!(
                        "cannot start a background thread: {e}"
                    )));
                }
            }
        }
        let guard = worker::Guard::new(inner.clone(), threads);
        Ok((
            Database {
                inner,
                guard: Some(Arc::new(guard)),
            },
            report,
        ))
    }

    /// The data directory.
    pub fn dir(&self) -> &Path {
        &self.inner.dir
    }

    /// Options the database was opened with.
    pub fn options(&self) -> &DbOptions {
        &self.inner.opts
    }

    // ---------------------------------------------------------------- catalog

    /// Creates a collection.
    pub fn create_collection(&self, name: &str, config: CollectionConfig) -> EngineResult<()> {
        validate_name(name)?;
        config.validate()?;
        self.catalog_op(|w, st| {
            if w.catalog.contains_key(name) {
                return Err(EngineError::CollectionExists(name.into()));
            }
            Ok(Some(Op::Create {
                id: st.next_collection_id,
                name: name.into(),
                config,
            }))
        })
    }

    /// Drops a collection and deletes its files.
    pub fn drop_collection(&self, name: &str) -> EngineResult<()> {
        self.catalog_op(|w, _| match w.catalog.get(name) {
            Some(e) => Ok(Some(Op::Drop { id: e.id })),
            None => Err(EngineError::CollectionNotFound(name.into())),
        })
    }

    /// Indexes a payload field in every sealed segment (and future ones). Creating an index
    /// that exists with the same kind does nothing; with another kind it is an error.
    pub fn create_index(&self, collection: &str, field: &str, kind: IndexKind) -> EngineResult<()> {
        if !valid_field(field) {
            return Err(invalid(format!("invalid field path {field:?}")));
        }
        self.catalog_op(|w, st| {
            let e = w
                .catalog
                .get(collection)
                .ok_or_else(|| EngineError::CollectionNotFound(collection.into()))?;
            let c = &st.collections[&e.id];
            match c.indexes.iter().find(|(f, _)| f == field) {
                Some((_, k)) if *k == kind => Ok(None),
                Some((_, k)) => Err(invalid(format!("field {field} already has a {k} index"))),
                None => Ok(Some(Op::CreateIndex {
                    collection: e.id,
                    field: field.into(),
                    kind,
                })),
            }
        })
    }

    /// Collection names, sorted.
    pub fn list_collections(&self) -> EngineResult<Vec<String>> {
        let st = read(&self.inner.state)?;
        let mut v: Vec<String> = st.names.keys().cloned().collect();
        v.sort();
        Ok(v)
    }

    /// Collection statistics.
    pub fn collection_info(&self, name: &str) -> EngineResult<CollectionInfo> {
        let st = read(&self.inner.state)?;
        let c = st.collection(name)?;
        Ok(CollectionInfo {
            name: c.name.clone(),
            config: c.config.clone(),
            points: c.len(),
            segments: c.sealed().count(),
            growing_rows: c.growing.len(),
            sealing_rows: c.frozen.as_ref().map_or(0, |f| f.live()),
            deleted_rows: c.sealed().map(|(_, s)| s.tomb.count()).sum(),
            indexes: c.indexes.clone(),
            index_bytes: c.sealed().map(|(_, s)| s.index.memory_bytes()).sum(),
            persisted_upto: c.persisted_upto,
        })
    }

    /// Logs a catalog op durably, applies it with everything pending, and writes the manifest.
    /// Every catalog call, even one that changes nothing, makes all earlier writes durable.
    fn catalog_op(
        &self,
        build: impl FnOnce(&WalState, &State) -> EngineResult<Option<Op>>,
    ) -> EngineResult<()> {
        let inner = &*self.inner;
        let mut durable = lock(&inner.sync)?;
        let mut w = lock(&inner.wal)?;
        w.check()?;
        let Some(op) = build(&w, &*read(&inner.state)?)? else {
            // A no-op is still a durability barrier, like every catalog call.
            return self.sync_locked(&mut durable, &mut w);
        };
        let seq = w.next_seq;
        let logged = w
            .writer
            .append(seq, op.code(), &op.encode())
            .and_then(|()| w.writer.sync());
        if let Err(e) = logged {
            return Err(w.poison(e));
        }
        w.next_seq += 1;
        *durable = seq;
        let pending: Vec<(u64, Op)> = w.pending.drain(..).collect();
        match &op {
            Op::Create { id, name, config } => {
                w.catalog.insert(
                    name.clone(),
                    CatalogEntry {
                        id: *id,
                        config: config.clone(),
                    },
                );
            }
            Op::Drop { id } => w.catalog.retain(|_, e| e.id != *id),
            Op::CreateIndex { .. } => {}
            Op::Upsert { .. } | Op::Delete { .. } => unreachable!("not a catalog op"),
        }
        let mut st = write(&inner.state)?;
        for (s, o) in pending {
            st.apply(s, o);
        }
        let dropped: Vec<u64> = match &op {
            Op::Drop { id } => st.collections[id].sealed().map(|(_, s)| s.id()).collect(),
            _ => Vec::new(),
        };
        st.apply(seq, op);
        st.generation += 1;
        if let Err(e) = st.manifest().store(&*inner.fs, &inner.dir) {
            return Err(w.poison(e));
        }
        st.manifest_seq = st.applied;
        drop(st); // unmaps the dropped collection's segments
        if !dropped.is_empty() {
            // Best effort: anything left is removed as an orphan at the next open.
            for id in dropped {
                let _ = inner.fs.remove_file(&inner.dir.join(segment_file_name(id)));
                let del = inner.dir.join(tombstones::file_name(id));
                if inner.fs.exists(&del) {
                    let _ = inner.fs.remove_file(&del);
                }
            }
            let _ = inner.fs.sync_dir(&inner.dir);
        }
        Ok(())
    }

    // ------------------------------------------------------------ data writes

    fn lookup(&self, name: &str) -> EngineResult<CatalogEntry> {
        let w = lock(&self.inner.wal)?;
        w.catalog
            .get(name)
            .cloned()
            .ok_or_else(|| EngineError::CollectionNotFound(name.into()))
    }

    /// Inserts or replaces points (atomically as a batch). Returns the operation's sequence
    /// number; under [`FsyncPolicy::Always`] it is durable when this returns.
    pub fn upsert(&self, collection: &str, points: Vec<Point>) -> EngineResult<u64> {
        if points.is_empty() || points.len() > MAX_BATCH {
            return Err(invalid(format!("a batch holds 1 to {MAX_BATCH} points")));
        }
        let e = self.lookup(collection)?;
        let points = points
            .into_iter()
            .map(|p| prepare_point(&e.config, p))
            .collect::<EngineResult<Vec<_>>>()?;
        let seq = self.submit(
            collection,
            e.id,
            Op::Upsert {
                collection: e.id,
                points,
            },
        )?;
        self.after_upsert(e.id)?;
        Ok(seq)
    }

    /// Deletes points by id (atomically as a batch; unknown ids are ignored).
    pub fn delete(&self, collection: &str, ids: Vec<PointId>) -> EngineResult<u64> {
        if ids.is_empty() || ids.len() > MAX_BATCH {
            return Err(invalid(format!("a batch holds 1 to {MAX_BATCH} ids")));
        }
        for id in &ids {
            id.validate()?;
        }
        let e = self.lookup(collection)?;
        let seq = self.submit(
            collection,
            e.id,
            Op::Delete {
                collection: e.id,
                ids,
            },
        )?;
        if self.inner.opts.background && self.inner.opts.compaction {
            // deletions can make a segment worth rewriting
            self.inner.signals.wake(worker::Role::Compactor);
        }
        Ok(seq)
    }

    fn submit(&self, name: &str, cid: u64, op: Op) -> EngineResult<u64> {
        let inner = &*self.inner;
        let bytes = op.encode();
        let seq = {
            let mut w = lock(&inner.wal)?;
            w.check()?;
            if w.catalog.get(name).map(|e| e.id) != Some(cid) {
                return Err(EngineError::CollectionNotFound(name.into()));
            }
            let seq = w.next_seq;
            if let Err(e) = w.writer.append(seq, op.code(), &bytes) {
                return Err(w.poison(e));
            }
            w.next_seq += 1;
            match inner.opts.fsync {
                FsyncPolicy::Never | FsyncPolicy::Interval { .. } => {
                    write(&inner.state)?.apply(seq, op);
                    return Ok(seq);
                }
                FsyncPolicy::Always => w.pending.push_back((seq, op)),
            }
            seq
        };
        self.wait_durable(seq)?;
        Ok(seq)
    }

    /// Group commit: the first writer to take `sync` fsyncs everything logged so far and
    /// applies it; writers whose records that fsync covered return without one of their own.
    fn wait_durable(&self, target: u64) -> EngineResult<()> {
        let inner = &*self.inner;
        let mut durable = lock(&inner.sync)?;
        if *durable >= target {
            return Ok(());
        }
        let (handle, upto) = {
            let mut w = lock(&inner.wal)?;
            w.check()?;
            match w.writer.sync_handle() {
                Ok(h) => (h, w.next_seq - 1),
                Err(e) => return Err(w.poison(e)),
            }
        };
        if let Err(e) = handle.sync() {
            return Err(lock(&inner.wal)?.poison(e));
        }
        *durable = upto;
        let batch: Vec<(u64, Op)> = {
            let mut w = lock(&inner.wal)?;
            let n = w.pending.iter().take_while(|(s, _)| *s <= upto).count();
            w.pending.drain(..n).collect()
        };
        let mut st = write(&inner.state)?;
        for (s, op) in batch {
            st.apply(s, op);
        }
        Ok(())
    }

    /// Fsyncs everything logged and applies what is pending. Caller holds `sync` and `wal`.
    fn sync_locked(&self, durable: &mut u64, w: &mut WalState) -> EngineResult<()> {
        if let Err(e) = w.writer.sync() {
            return Err(w.poison(e));
        }
        *durable = w.next_seq - 1;
        let pending: Vec<(u64, Op)> = w.pending.drain(..).collect();
        let mut st = write(&self.inner.state)?;
        for (s, op) in pending {
            st.apply(s, op);
        }
        Ok(())
    }

    /// Makes every acknowledged write durable (needed under [`FsyncPolicy::Never`]).
    pub fn flush(&self) -> EngineResult<()> {
        let mut durable = lock(&self.inner.sync)?;
        let mut w = lock(&self.inner.wal)?;
        w.check()?;
        self.sync_locked(&mut durable, &mut w)
    }

    /// Flushes and closes this handle. Other clones stay usable.
    pub fn close(self) -> EngineResult<()> {
        self.flush()
    }

    /// Stops background work (waiting for a job in progress), flushes the log and refuses
    /// further writes from every handle. Reads keep working. Idempotent.
    pub fn shutdown(&self) -> EngineResult<()> {
        if let Some(g) = &self.guard {
            g.stop();
        }
        let _m = lock(&self.inner.maint)?;
        let mut durable = lock(&self.inner.sync)?;
        let mut w = lock(&self.inner.wal)?;
        if w.closed {
            return Ok(());
        }
        let r = w
            .check()
            .and_then(|()| self.sync_locked(&mut durable, &mut w));
        w.closed = true;
        r
    }

    // ------------------------------------------------------------------ reads

    /// Fetches a point.
    pub fn get(&self, collection: &str, id: &PointId) -> EngineResult<Option<Record>> {
        let st = read(&self.inner.state)?;
        let c = st.collection(collection)?;
        c.map
            .get(id)
            .map(|&loc| {
                Ok(Record {
                    id: id.clone(),
                    vector: c.vector(loc).to_vec(),
                    payload: parse_payload(c.payload(loc))?,
                })
            })
            .transpose()
    }

    /// Number of live points.
    pub fn count(&self, collection: &str) -> EngineResult<usize> {
        Ok(read(&self.inner.state)?.collection(collection)?.len())
    }

    /// Every live point id, sorted (for tests and tools; O(n)).
    pub fn ids(&self, collection: &str) -> EngineResult<Vec<PointId>> {
        let st = read(&self.inner.state)?;
        let mut v: Vec<PointId> = st.collection(collection)?.map.keys().cloned().collect();
        v.sort();
        Ok(v)
    }

    /// k-nearest-neighbor search.
    pub fn search(&self, collection: &str, req: &SearchRequest) -> EngineResult<Vec<Hit>> {
        Ok(self.search_explain(collection, req)?.0)
    }

    /// Search, also returning the plan chosen for each segment.
    pub fn search_explain(
        &self,
        collection: &str,
        req: &SearchRequest,
    ) -> EngineResult<(Vec<Hit>, Explain)> {
        if req.k == 0 || req.k > MAX_K {
            return Err(invalid(format!("k must be in 1..={MAX_K}")));
        }
        if req.ef.is_some_and(|ef| ef == 0 || ef > MAX_K) {
            return Err(invalid(format!("ef must be in 1..={MAX_K}")));
        }
        let st = read(&self.inner.state)?;
        let c = st.collection(collection)?;
        let q = c.config.metric.prepare(&req.vector, c.config.dim)?;
        let ef = req.ef.unwrap_or(c.config.ef_search);
        let (cands, explain) = c.search(&q, req.k, ef, req.filter.as_ref());
        let hits = cands
            .into_iter()
            .map(|cand| {
                Ok(Hit {
                    id: c.point_id(cand.loc),
                    score: c.config.metric.score(cand.dist),
                    payload: if req.with_payload {
                        parse_payload(c.payload(cand.loc))?
                    } else {
                        None
                    },
                    vector: req.with_vector.then(|| c.vector(cand.loc).to_vec()),
                })
            })
            .collect::<EngineResult<Vec<Hit>>>()?;
        Ok((hits, explain))
    }

    // ------------------------------------------------------------- checkpoint

    /// Seals and backpressure after an upsert into collection `cid`.
    fn after_upsert(&self, cid: u64) -> EngineResult<()> {
        let opts = &self.inner.opts;
        if !opts.auto_seal {
            return Ok(());
        }
        let (growing, unsealed) = match read(&self.inner.state)?.collections.get(&cid) {
            Some(c) => (
                c.growing.len(),
                c.growing.len() + c.frozen.as_ref().map_or(0, |f| f.rows.len()),
            ),
            None => return Ok(()),
        };
        if growing < opts.seal_threshold {
            return Ok(());
        }
        if !opts.background {
            // Inline: seal now, unless another thread is already maintaining.
            let _m = match self.inner.maint.try_lock() {
                Ok(g) => g,
                Err(TryLockError::WouldBlock) => return Ok(()),
                Err(TryLockError::Poisoned(_)) => return Err(poisoned_lock()),
            };
            return self.seal_and_compact(cid);
        }
        self.inner.signals.wake(worker::Role::Sealer);
        if unsealed >= opts.max_unsealed_rows {
            self.backpressure(cid)?;
        }
        Ok(())
    }

    /// Waits until collection `cid` holds fewer than `max_unsealed_rows` unsealed rows.
    fn backpressure(&self, cid: u64) -> EngineResult<()> {
        let limit = self.inner.opts.max_unsealed_rows;
        loop {
            let since = self.inner.signals.progress();
            let unsealed = read(&self.inner.state)?
                .collections
                .get(&cid)
                .map_or(0, |c| {
                    c.growing.len() + c.frozen.as_ref().map_or(0, |f| f.rows.len())
                });
            if unsealed < limit {
                return Ok(());
            }
            lock(&self.inner.wal)?.check()?;
            self.inner.signals.wake(worker::Role::Sealer);
            if !self.inner.signals.wait_progress(since) {
                return Ok(()); // shutting down
            }
        }
    }

    /// Seals every collection's growing rows into segments, persists tombstones, removes WAL
    /// files the manifest no longer needs, then compacts (if enabled). Collections with a seal
    /// job begun through [`Database::begin_seal`] and not yet run are skipped.
    pub fn checkpoint(&self) -> EngineResult<()> {
        let _m = lock(&self.inner.maint)?;
        self.flush()?;
        let targets: Vec<u64> = read(&self.inner.state)?
            .collections
            .values()
            .filter(|c| c.dirty() && !c.sealing)
            .map(|c| c.id)
            .collect();
        for cid in targets {
            self.seal_and_compact(cid)?;
        }
        Ok(())
    }

    /// Seals one collection (then compacts it, if enabled).
    pub fn seal_collection(&self, name: &str) -> EngineResult<()> {
        let id = self.lookup(name)?.id;
        let _m = lock(&self.inner.maint)?;
        self.seal_and_compact(id)
    }

    /// Runs compaction on a collection until its policy finds nothing to merge (whether or not
    /// automatic compaction is enabled). Returns the number of merges.
    pub fn compact(&self, name: &str) -> EngineResult<usize> {
        let id = self.lookup(name)?.id;
        let _c = lock(&self.inner.compaction)?;
        self.compact_locked(id)
    }

    /// Seals, then compacts in the calling thread (waiting for the compactor if it is busy).
    /// Caller holds `maint`.
    fn seal_and_compact(&self, cid: u64) -> EngineResult<()> {
        if let Some(job) = self.begin_seal_id(cid)? {
            self.inner.signals.bump();
            self.run_job(job)?;
        }
        if self.inner.opts.compaction {
            let _c = lock(&self.inner.compaction)?;
            self.compact_locked(cid)?;
        }
        Ok(())
    }

    /// Caller holds `compaction`.
    fn compact_locked(&self, cid: u64) -> EngineResult<usize> {
        let mut n = 0;
        while let Some(job) = self.begin_compaction_id(cid)? {
            self.run_job(job)?;
            n += 1;
        }
        Ok(n)
    }

    /// One sealer pass: seal every full collection. Caller is the sealer thread.
    fn seal_pass(&self) -> EngineResult<()> {
        let _m = lock(&self.inner.maint)?;
        let opts = &self.inner.opts;
        let full: Vec<u64> = read(&self.inner.state)?
            .collections
            .values()
            .filter(|c| opts.auto_seal && !c.sealing && c.growing.len() >= opts.seal_threshold)
            .map(|c| c.id)
            .collect();
        for cid in full {
            if let Some(job) = self.begin_seal_id(cid)? {
                self.inner.signals.bump(); // the growing segment is empty again
                self.run_job(job)?;
                self.inner.signals.wake(worker::Role::Compactor);
            }
        }
        Ok(())
    }

    /// One compactor pass over every collection. Caller is the compactor thread.
    fn compact_pass(&self) -> EngineResult<()> {
        let _c = lock(&self.inner.compaction)?;
        let all: Vec<u64> = read(&self.inner.state)?
            .collections
            .keys()
            .copied()
            .collect();
        for cid in all {
            self.compact_locked(cid)?;
        }
        Ok(())
    }
}

fn load_collection(fs: &dyn Fs, dir: &Path, ce: &CollectionEntry) -> EngineResult<Collection> {
    let mut c = Collection::new(ce.id, ce.name.clone(), ce.config.clone(), ce.persisted_upto);
    c.indexes = ce.indexes.clone();
    for se in &ce.segments {
        let path = dir.join(segment_file_name(se.id));
        let seg = open_referenced(fs, &path, Verify::Light)?;
        let m = seg.meta();
        if m.segment_id != se.id
            || m.count as u64 != se.rows
            || m.dim != ce.config.dim
            || m.metric != ce.config.metric
        {
            return Err(corrupt(&path, "segment does not match its manifest entry"));
        }
        let tpath = dir.join(tombstones::file_name(se.id));
        let tomb = if fs.exists(&tpath) {
            Tombstones::decode(&fs.read(&tpath)?, se.id, m.count).map_err(|r| corrupt(&tpath, r))?
        } else {
            Tombstones::new(m.count)
        };
        if (tomb.count() as u64) < se.deleted {
            return Err(corrupt(&tpath, "tombstone file is behind the manifest"));
        }
        let si = c.segments.len() as u32;
        let count = m.count;
        for row in 0..count as u32 {
            if tomb.is_deleted(row) {
                continue;
            }
            let id = seg.try_point_id(row).map_err(|r| corrupt(&path, r))?;
            if c.map.insert(id.clone(), Loc::Sealed(si, row)).is_some() {
                return Err(EngineError::Invariant(format!(
                    "point {id} is live in two segments of collection {}",
                    ce.name
                )));
            }
        }
        c.segments
            .push(Some(SealedSegment::new(Arc::new(seg), tomb, &ce.indexes)));
    }
    Ok(c)
}
