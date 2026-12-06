//! Distance kernels: a scalar reference, a loop shaped for auto-vectorization, and explicit
//! SIMD (x86-64 AVX2+FMA, aarch64 NEON) chosen once at runtime.
//!
//! # Unsafe policy
//!
//! This is one of the two modules allowed to contain `unsafe` (D002). The unsafe operations are:
//!
//! | Where | Operation | Invariant |
//! |---|---|---|
//! | `x86::load8` | `_mm256_loadu_ps` | reads exactly the 8 floats of a `&[f32; 8]` |
//! | `x86::dot`, `x86::l2_sq` | call an `avx2,fma` function | only reachable via the private `AVX2_FMA` table, handed out only after runtime detection |
//! | `neon::load4` | `vld1q_f32` | reads exactly the 4 floats of a `&[f32; 4]` |
//! | `neon::dot`, `neon::l2_sq` | call a `neon` function | NEON is in the aarch64 baseline (compile-time checked) |
//! | [`prefetch`] | `_mm_prefetch` | a hint that never faults; pointer comes from a live slice |
//!
//! Every kernel is differential-tested against [`scalar`] (see `tests` below).
//!
//! # Contract
//!
//! Kernels compare `a` and `b` over `min(a.len(), b.len())` elements; callers pass equal lengths.
//! Any length works (tails are handled), and no input can cause an out-of-bounds read.

use std::sync::OnceLock;

pub mod autovec;
pub mod scalar;

#[cfg(target_arch = "x86_64")]
mod x86;

#[cfg(target_arch = "aarch64")]
mod neon;

/// A distance kernel: `f(a, b)`.
pub type KernelFn = fn(&[f32], &[f32]) -> f32;

/// A set of kernels implemented with one technique.
#[derive(Debug)]
pub struct Kernels {
    /// Short name (`scalar`, `autovec`, `avx2-fma`, `neon`).
    pub name: &'static str,
    /// Inner product.
    pub dot: KernelFn,
    /// Squared Euclidean distance.
    pub l2_sq: KernelFn,
}

/// Plain loops with one accumulator: the reference every other kernel is tested against.
pub static SCALAR: Kernels = Kernels {
    name: "scalar",
    dot: scalar::dot,
    l2_sq: scalar::l2_sq,
};

/// Chunked loops with 8 independent accumulators that the compiler vectorizes for the
/// baseline target (SSE2 on x86-64, NEON on aarch64).
pub static AUTOVEC: Kernels = Kernels {
    name: "autovec",
    dot: autovec::dot,
    l2_sq: autovec::l2_sq,
};

#[cfg(target_arch = "x86_64")]
static AVX2_FMA: Kernels = Kernels {
    name: "avx2-fma",
    dot: x86::dot,
    l2_sq: x86::l2_sq,
};

#[cfg(target_arch = "aarch64")]
static NEON: Kernels = Kernels {
    name: "neon",
    dot: neon::dot,
    l2_sq: neon::l2_sq,
};

/// Whether the AVX2+FMA kernels can run on this CPU.
#[cfg(target_arch = "x86_64")]
fn has_avx2_fma() -> bool {
    std::arch::is_x86_feature_detected!("avx2") && std::arch::is_x86_feature_detected!("fma")
}

/// All kernel sets that can run on this CPU, slowest first.
pub fn available() -> Vec<&'static Kernels> {
    #[allow(unused_mut)]
    let mut v: Vec<&'static Kernels> = vec![&SCALAR, &AUTOVEC];
    #[cfg(target_arch = "x86_64")]
    if has_avx2_fma() {
        v.push(&AVX2_FMA);
    }
    #[cfg(target_arch = "aarch64")]
    v.push(&NEON);
    v
}

/// Looks up a runnable kernel set by name.
pub fn by_name(name: &str) -> Option<&'static Kernels> {
    available().into_iter().find(|k| k.name == name)
}

/// The fastest kernel set for this CPU, detected once and cached.
pub fn best() -> &'static Kernels {
    static BEST: OnceLock<&'static Kernels> = OnceLock::new();
    BEST.get_or_init(|| available().last().copied().unwrap_or(&AUTOVEC))
}

/// Hints the CPU to start loading the first cache lines of `v` (used for the next candidate
/// during graph search). A no-op where unsupported.
#[inline(always)]
pub fn prefetch(v: &[f32]) {
    #[cfg(target_arch = "x86_64")]
    {
        use std::arch::x86_64::{_MM_HINT_T0, _mm_prefetch};
        // Two 64-byte lines cover the first 32 floats; the hardware prefetcher follows the rest.
        for line in v.chunks(16).take(2) {
            // SAFETY: `_mm_prefetch` is a hint that never faults, and SSE is part of the x86-64
            // baseline. The pointer is derived from a live slice.
            unsafe { _mm_prefetch::<_MM_HINT_T0>(line.as_ptr().cast::<i8>()) };
        }
    }
    #[cfg(not(target_arch = "x86_64"))]
    let _ = v;
}

#[cfg(test)]
mod tests;
