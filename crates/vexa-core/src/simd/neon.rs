//! NEON kernels (aarch64, where NEON is part of the baseline): 4 independent 4-wide
//! accumulators, then single-register steps, then a scalar tail.

use std::arch::aarch64::{
    float32x4_t, vaddq_f32, vaddvq_f32, vdupq_n_f32, vfmaq_f32, vld1q_f32, vsubq_f32,
};

#[inline]
#[target_feature(enable = "neon")]
fn load4(c: &[f32; 4]) -> float32x4_t {
    // SAFETY: `c` refers to exactly 4 initialized, contiguous f32 values, which is what the
    // 128-bit load reads. NEON is always available on aarch64 targets.
    unsafe { vld1q_f32(c.as_ptr()) }
}

/// Inner product.
pub(super) fn dot(a: &[f32], b: &[f32]) -> f32 {
    // SAFETY: NEON is part of every aarch64 target's baseline (`target_feature = "neon"` is
    // enabled at compile time, checked by the `cfg` below), so the CPU always supports it.
    unsafe { dot_neon(a, b) }
}

/// Squared Euclidean distance.
pub(super) fn l2_sq(a: &[f32], b: &[f32]) -> f32 {
    // SAFETY: as for `dot`: NEON is guaranteed by the target baseline.
    unsafe { l2_sq_neon(a, b) }
}

#[cfg(not(target_feature = "neon"))]
compile_error!("the aarch64 kernels assume NEON is enabled in the target baseline");

#[target_feature(enable = "neon")]
fn dot_neon(a: &[f32], b: &[f32]) -> f32 {
    let n = a.len().min(b.len());
    let (ac, at) = a[..n].as_chunks::<4>();
    let (bc, bt) = b[..n].as_chunks::<4>();
    let mut acc = [vdupq_n_f32(0.0); 4];
    let (a4, ar) = ac.as_chunks::<4>();
    let (b4, br) = bc.as_chunks::<4>();
    for (x, y) in a4.iter().zip(b4) {
        for ((s, p), q) in acc.iter_mut().zip(x).zip(y) {
            *s = vfmaq_f32(*s, load4(p), load4(q));
        }
    }
    for (x, y) in ar.iter().zip(br) {
        acc[0] = vfmaq_f32(acc[0], load4(x), load4(y));
    }
    let v = vaddq_f32(vaddq_f32(acc[0], acc[1]), vaddq_f32(acc[2], acc[3]));
    let mut s = vaddvq_f32(v);
    for (x, y) in at.iter().zip(bt) {
        s = x.mul_add(*y, s);
    }
    s
}

#[target_feature(enable = "neon")]
fn l2_sq_neon(a: &[f32], b: &[f32]) -> f32 {
    let n = a.len().min(b.len());
    let (ac, at) = a[..n].as_chunks::<4>();
    let (bc, bt) = b[..n].as_chunks::<4>();
    let mut acc = [vdupq_n_f32(0.0); 4];
    let (a4, ar) = ac.as_chunks::<4>();
    let (b4, br) = bc.as_chunks::<4>();
    for (x, y) in a4.iter().zip(b4) {
        for ((s, p), q) in acc.iter_mut().zip(x).zip(y) {
            let d = vsubq_f32(load4(p), load4(q));
            *s = vfmaq_f32(*s, d, d);
        }
    }
    for (x, y) in ar.iter().zip(br) {
        let d = vsubq_f32(load4(x), load4(y));
        acc[0] = vfmaq_f32(acc[0], d, d);
    }
    let v = vaddq_f32(vaddq_f32(acc[0], acc[1]), vaddq_f32(acc[2], acc[3]));
    let mut s = vaddvq_f32(v);
    for (x, y) in at.iter().zip(bt) {
        let d = x - y;
        s = d.mul_add(d, s);
    }
    s
}
