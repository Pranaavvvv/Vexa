//! Deterministic synthetic datasets so tests and CI never need downloads.
//! All functions return row-major data (`n * dim` floats).

use crate::rng::SeededRng;

/// `n` vectors with components uniform in `[-1, 1)`.
pub fn uniform(n: usize, dim: usize, seed: u64) -> Vec<f32> {
    let mut rng = SeededRng::new(seed);
    (0..n * dim).map(|_| rng.uniform(-1.0, 1.0)).collect()
}

/// `n` vectors drawn from `clusters` isotropic Gaussians with standard deviation `spread`,
/// centred at points uniform in `[-1, 1)^dim`. Points are assigned to clusters round-robin
/// after a seeded shuffle, so cluster sizes are balanced.
///
/// Clustered data is harder for graph indexes than uniform data (dense regions, gaps between
/// clusters), which is why the recall tests use both.
pub fn clustered(n: usize, dim: usize, clusters: usize, spread: f32, seed: u64) -> Vec<f32> {
    assert!(clusters > 0, "need at least one cluster");
    let mut rng = SeededRng::new(seed);
    let centers: Vec<f32> = (0..clusters * dim)
        .map(|_| rng.uniform(-1.0, 1.0))
        .collect();
    let mut assign: Vec<usize> = (0..n).map(|i| i % clusters).collect();
    rng.shuffle(&mut assign);
    let mut out = Vec::with_capacity(n * dim);
    for c in assign {
        let center = &centers[c * dim..(c + 1) * dim];
        out.extend(center.iter().map(|&x| x + spread * rng.gaussian() as f32));
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn deterministic_and_sized() {
        assert_eq!(uniform(10, 4, 1), uniform(10, 4, 1));
        assert_ne!(uniform(10, 4, 1), uniform(10, 4, 2));
        assert_eq!(clustered(50, 8, 5, 0.1, 3).len(), 400);
        assert_eq!(clustered(50, 8, 5, 0.1, 3), clustered(50, 8, 5, 0.1, 3));
    }
}
