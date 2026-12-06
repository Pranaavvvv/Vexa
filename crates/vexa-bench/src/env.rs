//! Host and build metadata recorded in every result file.

use serde::Serialize;
use std::path::Path;

/// Where and how a result was produced.
#[derive(Debug, Clone, Serialize)]
pub struct HostInfo {
    /// CPU model string.
    pub cpu: String,
    /// Logical CPUs on the host (from /proc/cpuinfo when available).
    pub logical_cpus: usize,
    /// CPUs this process may run on (affinity, e.g. `taskset`).
    pub cpus_available: usize,
    /// Total memory in bytes, if known.
    pub mem_total_bytes: Option<u64>,
    /// OS description.
    pub os: String,
    /// Kernel release, if known.
    pub kernel: Option<String>,
    /// True when running inside a container (`/.dockerenv` exists).
    pub in_container: bool,
    /// Note about virtualization that affects numbers (for example Docker Desktop on WSL2).
    pub virtualization: Option<String>,
    /// `rustc --version` of the toolchain that built the binary.
    pub rustc: String,
    /// Git commit of the source tree, with `-dirty` if there were uncommitted changes.
    pub git_commit: Option<String>,
    /// Kernel set chosen by runtime dispatch.
    pub simd: String,
    /// Build profile (`release` or `debug`).
    pub profile: String,
    /// Unix time in seconds when the run started.
    pub unix_time: u64,
}

fn read(path: &str) -> Option<String> {
    std::fs::read_to_string(path).ok()
}

fn cpu_model() -> String {
    read("/proc/cpuinfo")
        .and_then(|s| {
            s.lines()
                .find(|l| l.starts_with("model name") || l.starts_with("Model"))
                .and_then(|l| l.split(':').nth(1))
                .map(|s| s.trim().to_string())
        })
        .unwrap_or_else(|| std::env::consts::ARCH.to_string())
}

fn mem_total() -> Option<u64> {
    let s = read("/proc/meminfo")?;
    let line = s.lines().find(|l| l.starts_with("MemTotal:"))?;
    let kb: u64 = line.split_whitespace().nth(1)?.parse().ok()?;
    Some(kb * 1024)
}

fn os_name() -> String {
    read("/etc/os-release")
        .and_then(|s| {
            s.lines().find(|l| l.starts_with("PRETTY_NAME=")).map(|l| {
                l.trim_start_matches("PRETTY_NAME=")
                    .trim_matches('"')
                    .to_string()
            })
        })
        .unwrap_or_else(|| std::env::consts::OS.to_string())
}

/// Reads the commit from `.git` without invoking `git` (works inside the container).
fn git_commit(root: &Path) -> Option<String> {
    let git = root.join(".git");
    let head = std::fs::read_to_string(git.join("HEAD")).ok()?;
    let head = head.trim();
    let id = if let Some(r) = head.strip_prefix("ref: ") {
        std::fs::read_to_string(git.join(r))
            .ok()
            .map(|s| s.trim().to_string())
            .or_else(|| {
                let packed = std::fs::read_to_string(git.join("packed-refs")).ok()?;
                packed
                    .lines()
                    .find(|l| l.ends_with(r))
                    .map(|l| l[..40.min(l.len())].to_string())
            })?
    } else {
        head.to_string()
    };
    Some(id.chars().take(12).collect())
}

/// True when tracked files differ from the commit (needs `git`; false if unavailable).
fn git_dirty(root: &Path) -> bool {
    std::process::Command::new("git")
        .args(["status", "--porcelain", "--untracked-files=no"])
        .current_dir(root)
        .output()
        .ok()
        .filter(|o| o.status.success())
        .is_some_and(|o| !o.stdout.is_empty())
}

fn rustc_version() -> String {
    std::process::Command::new("rustc")
        .arg("--version")
        .output()
        .ok()
        .and_then(|o| String::from_utf8(o.stdout).ok())
        .map(|s| s.trim().to_string())
        .unwrap_or_else(|| "unknown".into())
}

/// Collects host metadata. `repo_root` is used to find the git commit.
pub fn host_info(repo_root: &Path) -> HostInfo {
    let kernel = read("/proc/sys/kernel/osrelease").map(|s| s.trim().to_string());
    let virtualization = kernel
        .as_deref()
        .filter(|k| k.contains("microsoft") || k.contains("WSL"))
        .map(|_| "Docker Desktop / WSL2 virtual machine on Windows".to_string());
    HostInfo {
        cpu: cpu_model(),
        logical_cpus: read("/proc/cpuinfo")
            .map(|s| s.lines().filter(|l| l.starts_with("processor")).count())
            .filter(|&n| n > 0)
            .unwrap_or_else(|| std::thread::available_parallelism().map_or(1, |n| n.get())),
        cpus_available: std::thread::available_parallelism().map_or(1, |n| n.get()),
        mem_total_bytes: mem_total(),
        os: os_name(),
        kernel,
        in_container: Path::new("/.dockerenv").exists(),
        virtualization,
        rustc: rustc_version(),
        git_commit: git_commit(repo_root).map(|c| {
            if git_dirty(repo_root) {
                c + "-dirty"
            } else {
                c
            }
        }),
        simd: vexa_core::simd::best().name.to_string(),
        profile: if cfg!(debug_assertions) {
            "debug"
        } else {
            "release"
        }
        .into(),
        unix_time: std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .map_or(0, |d| d.as_secs()),
    }
}
