//! A simulated filesystem with POSIX-like durability and crash injection.
//!
//! Model (deliberately pessimistic, within what POSIX allows):
//! * File contents are durable up to the length at the last `sync` of that file. At a crash,
//!   unsynced appended bytes may survive as any prefix, and the tail of that prefix may be torn
//!   (garbage), modelling partially written sectors.
//! * Directory operations (create, rename, remove) are durable after `sync_dir` on their
//!   directory. At a crash, a random *prefix* of the unsynced directory operations survives
//!   (metadata journals commit in order).
//! * Truncation (`create` over an existing file, `truncate`) is applied to durable state at once.
//! * Directories are created durably.
//!
//! Crash injection: every mutating operation (create, write, sync, rename, remove, truncate,
//! sync_dir) increments an operation counter. When it reaches the configured crash point the
//! operation is partially applied (a write keeps a random prefix; other operations happen or not
//! at random), it returns an error, and every later call fails until [`SimFs::restart`] rebuilds
//! the durable state. Handles from before a restart are dead. All randomness is seeded.

use std::collections::{BTreeMap, BTreeSet, HashMap};
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex, MutexGuard};
use vexa_core::rng::SeededRng;
use vexa_storage::bytes::{AlignedBytes, Region};
use vexa_storage::fs::{Fs, SyncHandle, WritableFile};
use vexa_storage::{StorageError, StorageResult};

#[derive(Debug, Clone)]
struct Inode {
    data: Vec<u8>,
    durable_len: usize,
}

#[derive(Debug, Clone)]
enum DirOp {
    Link(PathBuf, u64),
    Unlink(PathBuf),
    Rename(PathBuf, PathBuf),
}

impl DirOp {
    fn dir(&self) -> PathBuf {
        let p = match self {
            DirOp::Link(p, _) | DirOp::Unlink(p) | DirOp::Rename(_, p) => p,
        };
        p.parent().map(Path::to_path_buf).unwrap_or_default()
    }

    fn apply(&self, ns: &mut BTreeMap<PathBuf, u64>) {
        match self {
            DirOp::Link(p, ino) => {
                ns.insert(p.clone(), *ino);
            }
            DirOp::Unlink(p) => {
                ns.remove(p);
            }
            DirOp::Rename(from, to) => {
                if let Some(ino) = ns.remove(from) {
                    ns.insert(to.clone(), ino);
                }
            }
        }
    }
}

#[derive(Debug)]
struct State {
    inodes: HashMap<u64, Inode>,
    next_inode: u64,
    live: BTreeMap<PathBuf, u64>,
    durable: BTreeMap<PathBuf, u64>,
    dirs: BTreeSet<PathBuf>,
    pending: Vec<DirOp>,
    ops: u64,
    crash_at: Option<u64>,
    crashed: bool,
    epoch: u64,
    rng: SeededRng,
    torn_tails: bool,
}

/// What a crash did, for test diagnostics.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct CrashReport {
    /// Unsynced directory operations that were dropped.
    pub dir_ops_lost: usize,
    /// Files whose unsynced bytes were (partly) lost.
    pub files_torn: usize,
}

/// The simulated filesystem. Cloning shares the same state.
#[derive(Debug, Clone)]
pub struct SimFs {
    inner: Arc<Mutex<State>>,
}

fn crash_err(path: &Path) -> StorageError {
    StorageError::io(path, std::io::Error::other("simulated crash"))
}

fn not_found(path: &Path) -> StorageError {
    StorageError::io(path, std::io::Error::from(std::io::ErrorKind::NotFound))
}

impl SimFs {
    /// Empty filesystem with a seed for crash randomness.
    pub fn new(seed: u64) -> SimFs {
        SimFs {
            inner: Arc::new(Mutex::new(State {
                inodes: HashMap::new(),
                next_inode: 1,
                live: BTreeMap::new(),
                durable: BTreeMap::new(),
                dirs: BTreeSet::new(),
                pending: Vec::new(),
                ops: 0,
                crash_at: None,
                crashed: false,
                epoch: 0,
                rng: SeededRng::new(seed),
                torn_tails: true,
            })),
        }
    }

    fn lock(&self) -> MutexGuard<'_, State> {
        self.inner.lock().unwrap_or_else(|e| e.into_inner())
    }

    /// Crash when the mutating-operation counter reaches `op` (1-based, counted from now).
    pub fn crash_after(&self, op: u64) {
        let mut s = self.lock();
        s.crash_at = Some(s.ops + op);
    }

    /// Whether to tear unsynced tails at a crash (default true).
    pub fn set_torn_tails(&self, on: bool) {
        self.lock().torn_tails = on;
    }

    /// Mutating operations performed so far.
    pub fn ops(&self) -> u64 {
        self.lock().ops
    }

    /// True after the crash point was hit and before [`SimFs::restart`].
    pub fn crashed(&self) -> bool {
        self.lock().crashed
    }

    /// Simulates power loss now (if it has not already happened) and reboot: rebuilds the
    /// namespace and contents from durable state plus the allowed random survivors.
    pub fn restart(&self) -> CrashReport {
        let mut s = self.lock();
        let mut report = CrashReport::default();
        let n_pending = s.pending.len() as u64;
        let keep = if n_pending == 0 {
            0
        } else {
            s.rng.below(n_pending + 1) as usize
        };
        report.dir_ops_lost = s.pending.len() - keep;
        let pending = std::mem::take(&mut s.pending);
        let mut durable = s.durable.clone();
        for op in &pending[..keep] {
            op.apply(&mut durable);
        }
        let referenced: BTreeSet<u64> = durable.values().copied().collect();
        let torn = s.torn_tails;
        let mut inodes = std::mem::take(&mut s.inodes);
        inodes.retain(|ino, _| referenced.contains(ino));
        let mut ids: Vec<u64> = inodes.keys().copied().collect();
        ids.sort_unstable();
        for ino in ids {
            let node = inodes.get_mut(&ino).expect("inode");
            let unsynced = node.data.len() - node.durable_len;
            if unsynced == 0 {
                continue;
            }
            report.files_torn += 1;
            let survive = if torn {
                s.rng.below(unsynced as u64 + 1) as usize
            } else {
                0
            };
            node.data.truncate(node.durable_len + survive);
            if torn && survive > 0 && s.rng.below(4) == 0 {
                let garble = survive.min(1 + s.rng.below(16) as usize);
                let len = node.data.len();
                for b in &mut node.data[len - garble..] {
                    *b = s.rng.next_u64() as u8;
                }
            }
            node.durable_len = node.data.len();
        }
        s.inodes = inodes;
        s.live = durable.clone();
        s.durable = durable;
        s.crashed = false;
        s.crash_at = None;
        s.epoch += 1;
        report
    }

    /// Names of all files currently visible (for leak checks).
    pub fn all_files(&self) -> Vec<PathBuf> {
        self.lock().live.keys().cloned().collect()
    }

    /// Total bytes of all visible files.
    pub fn total_bytes(&self) -> usize {
        let s = self.lock();
        s.live.values().map(|i| s.inodes[i].data.len()).sum()
    }
}

impl State {
    /// Counts a mutating operation; returns Ok(true) if this op is the crash point (the caller
    /// applies it partially and fails), Ok(false) to proceed normally, Err if already crashed.
    fn step(&mut self, path: &Path) -> StorageResult<bool> {
        if self.crashed {
            return Err(crash_err(path));
        }
        self.ops += 1;
        if self.crash_at == Some(self.ops) {
            self.crashed = true;
            return Ok(true);
        }
        Ok(false)
    }

    fn check(&self, path: &Path) -> StorageResult<()> {
        if self.crashed {
            Err(crash_err(path))
        } else {
            Ok(())
        }
    }

    fn flip(&mut self) -> bool {
        self.rng.below(2) == 0
    }

    fn link(&mut self, path: &Path, ino: u64) {
        self.live.insert(path.into(), ino);
        self.pending.push(DirOp::Link(path.into(), ino));
    }
}

struct SimFile {
    fs: SimFs,
    ino: u64,
    epoch: u64,
    path: PathBuf,
}

impl SimFile {
    fn state(&self) -> StorageResult<MutexGuard<'_, State>> {
        let s = self.fs.lock();
        if s.epoch != self.epoch {
            return Err(crash_err(&self.path));
        }
        Ok(s)
    }
}

struct SimSync {
    fs: SimFs,
    ino: u64,
    epoch: u64,
    path: PathBuf,
}

fn sync_inode(s: &mut State, ino: u64, path: &Path) -> StorageResult<()> {
    let crash = s.step(path)?;
    if crash && s.flip() {
        return Err(crash_err(path));
    }
    if let Some(n) = s.inodes.get_mut(&ino) {
        n.durable_len = n.data.len();
    }
    if crash { Err(crash_err(path)) } else { Ok(()) }
}

impl SyncHandle for SimSync {
    fn sync(&self) -> StorageResult<()> {
        let mut s = self.fs.lock();
        if s.epoch != self.epoch {
            return Err(crash_err(&self.path));
        }
        sync_inode(&mut s, self.ino, &self.path)
    }
}

impl WritableFile for SimFile {
    fn sync_handle(&self) -> StorageResult<Arc<dyn SyncHandle>> {
        let s = self.state()?;
        s.check(&self.path)?;
        Ok(Arc::new(SimSync {
            fs: self.fs.clone(),
            ino: self.ino,
            epoch: self.epoch,
            path: self.path.clone(),
        }))
    }

    fn write_all(&mut self, buf: &[u8]) -> StorageResult<()> {
        let mut s = self.state()?;
        let crash = s.step(&self.path)?;
        let n = if crash {
            s.rng.below(buf.len() as u64 + 1) as usize
        } else {
            buf.len()
        };
        let ino = self.ino;
        if let Some(node) = s.inodes.get_mut(&ino) {
            node.data.extend_from_slice(&buf[..n]);
        }
        if crash {
            Err(crash_err(&self.path))
        } else {
            Ok(())
        }
    }

    fn sync(&mut self) -> StorageResult<()> {
        let mut s = self.state()?;
        sync_inode(&mut s, self.ino, &self.path)
    }

    fn len(&self) -> u64 {
        self.state()
            .map(|s| s.inodes.get(&self.ino).map_or(0, |n| n.data.len() as u64))
            .unwrap_or(0)
    }
}

impl Fs for SimFs {
    fn create(&self, path: &Path) -> StorageResult<Box<dyn WritableFile>> {
        let mut s = self.lock();
        let crash = s.step(path)?;
        if crash && s.flip() {
            return Err(crash_err(path));
        }
        let ino = match s.live.get(path) {
            Some(&ino) => {
                let n = s.inodes.get_mut(&ino).expect("inode");
                n.data.clear();
                n.durable_len = 0;
                ino
            }
            None => {
                let ino = s.next_inode;
                s.next_inode += 1;
                s.inodes.insert(
                    ino,
                    Inode {
                        data: Vec::new(),
                        durable_len: 0,
                    },
                );
                s.link(path, ino);
                ino
            }
        };
        if crash {
            return Err(crash_err(path));
        }
        Ok(Box::new(SimFile {
            fs: self.clone(),
            ino,
            epoch: s.epoch,
            path: path.into(),
        }))
    }

    fn open_append(&self, path: &Path) -> StorageResult<Box<dyn WritableFile>> {
        let s = self.lock();
        s.check(path)?;
        let ino = *s.live.get(path).ok_or_else(|| not_found(path))?;
        Ok(Box::new(SimFile {
            fs: self.clone(),
            ino,
            epoch: s.epoch,
            path: path.into(),
        }))
    }

    fn read(&self, path: &Path) -> StorageResult<Vec<u8>> {
        let s = self.lock();
        s.check(path)?;
        let ino = s.live.get(path).ok_or_else(|| not_found(path))?;
        Ok(s.inodes[ino].data.clone())
    }

    fn map(&self, path: &Path) -> StorageResult<Region> {
        let s = self.lock();
        s.check(path)?;
        let ino = s.live.get(path).ok_or_else(|| not_found(path))?;
        Ok(Region::owned(AlignedBytes::from_slice(&s.inodes[ino].data)))
    }

    fn truncate(&self, path: &Path, len: u64) -> StorageResult<()> {
        let mut s = self.lock();
        let crash = s.step(path)?;
        if crash && s.flip() {
            return Err(crash_err(path));
        }
        let ino = *s.live.get(path).ok_or_else(|| not_found(path))?;
        let n = s.inodes.get_mut(&ino).expect("inode");
        n.data.truncate(len as usize);
        n.durable_len = n.data.len();
        if crash { Err(crash_err(path)) } else { Ok(()) }
    }

    fn rename(&self, from: &Path, to: &Path) -> StorageResult<()> {
        let mut s = self.lock();
        let crash = s.step(from)?;
        if crash && s.flip() {
            return Err(crash_err(from));
        }
        let ino = s.live.remove(from).ok_or_else(|| not_found(from))?;
        s.live.insert(to.into(), ino);
        s.pending.push(DirOp::Rename(from.into(), to.into()));
        if crash { Err(crash_err(from)) } else { Ok(()) }
    }

    fn remove_file(&self, path: &Path) -> StorageResult<()> {
        let mut s = self.lock();
        let crash = s.step(path)?;
        if crash && s.flip() {
            return Err(crash_err(path));
        }
        s.live.remove(path).ok_or_else(|| not_found(path))?;
        s.pending.push(DirOp::Unlink(path.into()));
        if crash { Err(crash_err(path)) } else { Ok(()) }
    }

    fn create_dir_all(&self, path: &Path) -> StorageResult<()> {
        let mut s = self.lock();
        s.check(path)?;
        let mut p = Some(path);
        while let Some(d) = p {
            if !d.as_os_str().is_empty() {
                s.dirs.insert(d.into());
            }
            p = d.parent();
        }
        Ok(())
    }

    fn list(&self, dir: &Path) -> StorageResult<Vec<String>> {
        let s = self.lock();
        s.check(dir)?;
        if !s.dirs.contains(dir) {
            return Err(not_found(dir));
        }
        let mut out: Vec<String> = s
            .live
            .keys()
            .filter(|p| p.parent() == Some(dir))
            .filter_map(|p| p.file_name().map(|n| n.to_string_lossy().into_owned()))
            .collect();
        out.sort();
        Ok(out)
    }

    fn exists(&self, path: &Path) -> bool {
        let s = self.lock();
        s.live.contains_key(path) || s.dirs.contains(path)
    }

    fn sync_dir(&self, dir: &Path) -> StorageResult<()> {
        let mut s = self.lock();
        let crash = s.step(dir)?;
        if crash && s.flip() {
            return Err(crash_err(dir));
        }
        let pending = std::mem::take(&mut s.pending);
        let (mine, rest): (Vec<DirOp>, Vec<DirOp>) =
            pending.into_iter().partition(|op| op.dir() == dir);
        for op in &mine {
            op.apply(&mut s.durable);
        }
        s.pending = rest;
        if crash { Err(crash_err(dir)) } else { Ok(()) }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use vexa_storage::fs::write_atomic;

    fn dir() -> PathBuf {
        PathBuf::from("/db")
    }

    #[test]
    fn unsynced_data_and_entries_are_lost() {
        let fs = SimFs::new(1);
        fs.set_torn_tails(false);
        fs.create_dir_all(&dir()).unwrap();
        let a = dir().join("a");
        let mut f = fs.create(&a).unwrap();
        f.write_all(b"durable").unwrap();
        f.sync().unwrap();
        fs.sync_dir(&dir()).unwrap();
        f.write_all(b" volatile").unwrap();
        let b = dir().join("b");
        let mut g = fs.create(&b).unwrap();
        g.write_all(b"x").unwrap();
        g.sync().unwrap(); // data synced but entry never synced
        fs.restart();
        assert_eq!(fs.read(&a).unwrap(), b"durable");
        // b's directory entry may or may not have survived (random prefix of pending ops)
        if let Ok(d) = fs.read(&b) {
            assert_eq!(d, b"x");
        }
        assert!(f.write_all(b"z").is_err(), "old handles are dead");
    }

    #[test]
    fn atomic_write_is_all_or_nothing_at_every_crash_point() {
        for seed in 0..20u64 {
            for crash in 1..=6u64 {
                let fs = SimFs::new(seed);
                fs.create_dir_all(&dir()).unwrap();
                let p = dir().join("m");
                write_atomic(&fs, &p, b"old").unwrap();
                fs.crash_after(crash);
                let r = write_atomic(&fs, &p, b"new contents");
                fs.restart();
                let got = fs.read(&p).unwrap();
                assert!(
                    got == b"old" || got == b"new contents",
                    "seed {seed} crash {crash}: {got:?}"
                );
                if r.is_ok() {
                    assert_eq!(got, b"new contents", "acknowledged write lost");
                }
            }
        }
    }

    #[test]
    fn crash_point_fails_everything_after() {
        let fs = SimFs::new(3);
        fs.create_dir_all(&dir()).unwrap();
        fs.crash_after(2);
        let mut f = fs.create(&dir().join("x")).unwrap();
        assert!(f.write_all(&[1; 100]).is_err());
        assert!(fs.crashed());
        assert!(fs.list(&dir()).is_err());
        assert!(fs.create(&dir().join("y")).is_err());
        fs.restart();
        assert!(!fs.crashed());
        assert!(fs.list(&dir()).is_ok());
    }

    #[test]
    fn torn_tails_keep_a_prefix() {
        let mut saw_partial = false;
        for seed in 0..50 {
            let fs = SimFs::new(seed);
            fs.create_dir_all(&dir()).unwrap();
            let p = dir().join("f");
            let mut f = fs.create(&p).unwrap();
            f.write_all(b"AAAA").unwrap();
            f.sync().unwrap();
            fs.sync_dir(&dir()).unwrap();
            f.write_all(b"BBBBBBBB").unwrap();
            fs.restart();
            let d = fs.read(&p).unwrap();
            assert!(d.len() >= 4 && d.len() <= 12);
            assert_eq!(&d[..4], b"AAAA");
            saw_partial |= d.len() > 4 && d.len() < 12;
        }
        assert!(saw_partial);
    }
}
