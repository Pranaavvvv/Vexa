//! Kernels shaped for the auto-vectorizer: fixed-width chunks and 8 independent accumulators,
//! so the loop has no cross-iteration dependency on a single register.

const W: usize = 8;

/// Inner product.
pub fn dot(a: &[f32], b: &[f32]) -> f32 {
    let n = a.len().min(b.len());
    let (ac, at) = a[..n].as_chunks::<W>();
    let (bc, bt) = b[..n].as_chunks::<W>();
    let mut acc = [0.0f32; W];
    for (x, y) in ac.iter().zip(bc) {
        for ((s, p), q) in acc.iter_mut().zip(x).zip(y) {
            *s += p * q;
        }
    }
    let mut s = reduce(acc);
    for (x, y) in at.iter().zip(bt) {
        s += x * y;
    }
    s
}

/// Squared Euclidean distance.
pub fn l2_sq(a: &[f32], b: &[f32]) -> f32 {
    let n = a.len().min(b.len());
    let (ac, at) = a[..n].as_chunks::<W>();
    let (bc, bt) = b[..n].as_chunks::<W>();
    let mut acc = [0.0f32; W];
    for (x, y) in ac.iter().zip(bc) {
        for ((s, p), q) in acc.iter_mut().zip(x).zip(y) {
            let d = p - q;
            *s += d * d;
        }
    }
    let mut s = reduce(acc);
    for (x, y) in at.iter().zip(bt) {
        let d = x - y;
        s += d * d;
    }
    s
}

#[inline(always)]
fn reduce(a: [f32; W]) -> f32 {
    ((a[0] + a[4]) + (a[1] + a[5])) + ((a[2] + a[6]) + (a[3] + a[7]))
}
