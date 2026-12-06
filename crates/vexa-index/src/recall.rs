//! Recall measurement shared by tests and the benchmark harness.

/// Recall@k of one result list: `|found ∩ truth[..k]| / k`, where `found` is truncated to `k`.
///
/// Uses id overlap, the standard definition used by ann-benchmarks. Returns 1.0 when `k == 0`.
pub fn recall_at_k(found: &[u32], truth: &[u32], k: usize) -> f64 {
    let k = k.min(truth.len());
    if k == 0 {
        return 1.0;
    }
    let truth = &truth[..k];
    let hits = found.iter().take(k).filter(|id| truth.contains(id)).count();
    hits as f64 / k as f64
}

/// Mean recall@k over many queries.
pub fn mean_recall(found: &[Vec<u32>], truth: &[Vec<u32>], k: usize) -> f64 {
    assert_eq!(found.len(), truth.len(), "one result list per query");
    if found.is_empty() {
        return 1.0;
    }
    found
        .iter()
        .zip(truth)
        .map(|(f, t)| recall_at_k(f, t, k))
        .sum::<f64>()
        / found.len() as f64
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn recall_values() {
        assert!((recall_at_k(&[1, 2, 3], &[1, 2, 3], 3) - 1.0).abs() < 1e-12);
        assert!((recall_at_k(&[1, 9, 8], &[1, 2, 3], 3) - 1.0 / 3.0).abs() < 1e-12);
        assert!((recall_at_k(&[3, 2, 1, 4], &[1, 2, 3, 5], 3) - 1.0).abs() < 1e-12);
        assert!((recall_at_k(&[], &[1], 1)).abs() < 1e-12);
        assert!((recall_at_k(&[], &[], 10) - 1.0).abs() < 1e-12);
        let m = mean_recall(&[vec![1], vec![5]], &[vec![1], vec![2]], 1);
        assert!((m - 0.5).abs() < 1e-12);
    }
}
