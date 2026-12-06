//! AVX2 + FMA kernels: 4 independent 8-wide accumulators (32 floats per iteration) to hide
//! FMA latency, then single-register steps, then a scalar tail.

use std::arch::x86_64::{
    __m256, _mm_add_ps, _mm_add_ss, _mm_cvtss_f32, _mm_movehdup_ps, _mm_movehl_ps, _mm256_add_ps,
    _mm256_castps256_ps128, _mm256_extractf128_ps, _mm256_fmadd_ps, _mm256_loadu_ps,
    _mm256_setzero_ps, _mm256_sub_ps,
};

/// Public entry point stored in `AVX2_FMA`.
pub(super) fn dot(a: &[f32], b: &[f32]) -> f32 {
    // SAFETY: this function is only reachable through `simd::AVX2_FMA`, which `simd::available`
    // returns only after `is_x86_feature_detected!` confirmed both `avx2` and `fma`.
    unsafe { dot_avx2(a, b) }
}

/// Public entry point stored in `AVX2_FMA`.
pub(super) fn l2_sq(a: &[f32], b: &[f32]) -> f32 {
    // SAFETY: as for `dot`: reachable only after runtime detection of `avx2` and `fma`.
    unsafe { l2_sq_avx2(a, b) }
}

#[inline]
#[target_feature(enable = "avx")]
fn load8(c: &[f32; 8]) -> __m256 {
    // SAFETY: `c` refers to exactly 8 initialized, contiguous f32 values, which is what the
    // unaligned 256-bit load reads. AVX is enabled for this function.
    unsafe { _mm256_loadu_ps(c.as_ptr()) }
}

#[inline]
#[target_feature(enable = "avx")]
fn hsum(v: __m256) -> f32 {
    let s = _mm_add_ps(_mm256_castps256_ps128(v), _mm256_extractf128_ps::<1>(v));
    let shuf = _mm_movehdup_ps(s);
    let s = _mm_add_ps(s, shuf);
    let shuf = _mm_movehl_ps(shuf, s);
    _mm_cvtss_f32(_mm_add_ss(s, shuf))
}

#[target_feature(enable = "avx2,fma")]
fn dot_avx2(a: &[f32], b: &[f32]) -> f32 {
    let n = a.len().min(b.len());
    let (ac, at) = a[..n].as_chunks::<8>();
    let (bc, bt) = b[..n].as_chunks::<8>();
    let mut acc = [_mm256_setzero_ps(); 4];
    let (a4, ar) = ac.as_chunks::<4>();
    let (b4, br) = bc.as_chunks::<4>();
    for (x, y) in a4.iter().zip(b4) {
        for ((s, p), q) in acc.iter_mut().zip(x).zip(y) {
            *s = _mm256_fmadd_ps(load8(p), load8(q), *s);
        }
    }
    for (x, y) in ar.iter().zip(br) {
        acc[0] = _mm256_fmadd_ps(load8(x), load8(y), acc[0]);
    }
    let v = _mm256_add_ps(_mm256_add_ps(acc[0], acc[1]), _mm256_add_ps(acc[2], acc[3]));
    let mut s = hsum(v);
    for (x, y) in at.iter().zip(bt) {
        s = x.mul_add(*y, s);
    }
    s
}

#[target_feature(enable = "avx2,fma")]
fn l2_sq_avx2(a: &[f32], b: &[f32]) -> f32 {
    let n = a.len().min(b.len());
    let (ac, at) = a[..n].as_chunks::<8>();
    let (bc, bt) = b[..n].as_chunks::<8>();
    let mut acc = [_mm256_setzero_ps(); 4];
    let (a4, ar) = ac.as_chunks::<4>();
    let (b4, br) = bc.as_chunks::<4>();
    for (x, y) in a4.iter().zip(b4) {
        for ((s, p), q) in acc.iter_mut().zip(x).zip(y) {
            let d = _mm256_sub_ps(load8(p), load8(q));
            *s = _mm256_fmadd_ps(d, d, *s);
        }
    }
    for (x, y) in ar.iter().zip(br) {
        let d = _mm256_sub_ps(load8(x), load8(y));
        acc[0] = _mm256_fmadd_ps(d, d, acc[0]);
    }
    let v = _mm256_add_ps(_mm256_add_ps(acc[0], acc[1]), _mm256_add_ps(acc[2], acc[3]));
    let mut s = hsum(v);
    for (x, y) in at.iter().zip(bt) {
        let d = x - y;
        s = d.mul_add(d, s);
    }
    s
}
