//! Background workers: a sealer thread (seals full growing segments and, with
//! [`FsyncPolicy::Interval`], fsyncs the log periodically) and a compactor thread. They are
//! separate so that a long merge never delays a seal: writers waiting in backpressure depend
//! only on the sealer.

use super::{Database, Inner};
use crate::options::FsyncPolicy;
use crate::sync::{Condvar, Mutex, thread};
use std::sync::Arc;
use std::time::Duration;

/// Which background thread.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum Role {
    Sealer = 0,
    Compactor = 1,
}

#[derive(Debug, Default)]
struct Flags {
    /// Work may be waiting, per role.
    wake: [bool; 2],
    shutdown: bool,
    /// Bumped whenever a job frees unsealed rows (or fails); backpressure waits on it.
    progress: u64,
}

/// Wake-ups between writers and the worker.
#[derive(Debug, Default)]
pub(super) struct Signals {
    flags: Mutex<Flags>,
    work: Condvar,
    progress: Condvar,
}

impl Signals {
    /// Tells a background thread there may be work.
    pub fn wake(&self, role: Role) {
        if let Ok(mut f) = self.flags.lock() {
            f.wake[role as usize] = true;
            self.work.notify_all();
        }
    }

    /// Records progress and wakes writers waiting in backpressure.
    pub fn bump(&self) {
        if let Ok(mut f) = self.flags.lock() {
            f.progress += 1;
            self.progress.notify_all();
        }
    }

    pub fn progress(&self) -> u64 {
        self.flags.lock().map_or(0, |f| f.progress)
    }

    /// Waits until progress moves past `since`. Returns `false` when shutting down.
    pub fn wait_progress(&self, since: u64) -> bool {
        let Ok(mut f) = self.flags.lock() else {
            return false;
        };
        while f.progress == since && !f.shutdown {
            f = match self.progress.wait(f) {
                Ok(f) => f,
                Err(_) => return false,
            };
        }
        !f.shutdown
    }

    fn shut(&self) {
        if let Ok(mut f) = self.flags.lock() {
            f.shutdown = true;
            self.work.notify_all();
            self.progress.notify_all();
        }
    }

    /// Waits for work or for the interval to pass. Returns `false` when shutting down.
    fn next(&self, role: Role, interval: Option<Duration>) -> bool {
        let Ok(mut f) = self.flags.lock() else {
            return false;
        };
        loop {
            if f.shutdown {
                return false;
            }
            if f.wake[role as usize] {
                f.wake[role as usize] = false;
                return true;
            }
            match interval {
                None => match self.work.wait(f) {
                    Ok(g) => f = g,
                    Err(_) => return false,
                },
                Some(d) => match self.work.wait_timeout(f, d) {
                    Ok((g, t)) => {
                        f = g;
                        if t.timed_out() {
                            return !f.shutdown;
                        }
                    }
                    Err(_) => return false,
                },
            }
        }
    }
}

/// Owned by user handles; the last one to drop stops the background threads and flushes.
#[derive(Debug)]
pub(super) struct Guard {
    inner: Arc<Inner>,
    threads: Mutex<Vec<thread::JoinHandle<()>>>,
}

impl Guard {
    pub fn new(inner: Arc<Inner>, threads: Vec<thread::JoinHandle<()>>) -> Guard {
        Guard {
            inner,
            threads: Mutex::new(threads),
        }
    }

    /// Stops the background threads, waiting for the jobs they are running. Idempotent.
    pub fn stop(&self) {
        self.inner.signals.shut();
        let handles = self
            .threads
            .lock()
            .map(|mut t| std::mem::take(&mut *t))
            .unwrap_or_default();
        for h in handles {
            // A panic in a worker already poisoned an engine lock; nothing more to do.
            let _ = h.join();
        }
    }
}

impl Drop for Guard {
    fn drop(&mut self) {
        self.stop();
        let db = Database {
            inner: self.inner.clone(),
            guard: None,
        };
        // Best effort: a failure here leaves the log as a crash would.
        let _ = db.flush();
    }
}

pub(super) fn spawn(inner: Arc<Inner>, role: Role) -> std::io::Result<thread::JoinHandle<()>> {
    let name = match role {
        Role::Sealer => "vexa-sealer",
        Role::Compactor => "vexa-compactor",
    };
    thread::Builder::new()
        .name(name.into())
        .spawn(move || run(Database { inner, guard: None }, role))
}

fn run(db: Database, role: Role) {
    let interval = match (role, db.inner.opts.fsync) {
        (Role::Sealer, FsyncPolicy::Interval { millis }) => Some(Duration::from_millis(millis)),
        _ => None,
    };
    while db.inner.signals.next(role, interval) {
        match role {
            Role::Sealer => {
                if interval.is_some() {
                    // An I/O error poisons the database; later writes report it.
                    let _ = db.flush();
                }
                if db.inner.opts.background {
                    let _ = db.seal_pass();
                }
                // Wake writers in backpressure even when the pass failed, so they see it.
                db.inner.signals.bump();
            }
            Role::Compactor => {
                let _ = db.compact_pass();
            }
        }
    }
}
