//! The filtered-search planner: per segment, pick brute force over the matching rows or a
//! filtered HNSW walk, from an estimate of how many live rows match.
//!
//! Estimates come from payload indexes when every part of the filter is indexed (an exact
//! count), from an index superset (an upper bound) when some `AND` branches are, and otherwise
//! from evaluating the filter on a sample of rows. Costs are counted in distance
//! evaluations: brute force costs one per matching row, plus a predicate evaluation per row
//! examined when the index cannot answer exactly; a filtered HNSW walk with beam `ef'` visits
//! about [`HNSW_COST_PER_EF`] nodes per unit of beam (at most the whole segment) and pays a
//! distance plus, without an exact index, a predicate evaluation at each. The beam is widened to
//! `ef / selectivity` (capped at [`MAX_FILTER_EF`]) so that roughly `ef` matching nodes are in
//! it. If the walk returns fewer than `k` results while more may exist, the segment is answered
//! by brute force instead (`fallback` in the explain output), so results never silently drop.

use serde::Serialize;

/// Rows sampled for a selectivity estimate when no index helps.
pub const SAMPLE_ROWS: usize = 256;
/// Upper bound for the widened beam of a filtered HNSW walk.
pub const MAX_FILTER_EF: usize = 4096;
/// Distance evaluations per unit of beam width in an HNSW walk. Measured in M2 (synthetic
/// clustered 100k x 128, M = 16): 789 evaluations at ef = 64, i.e. about 12 per unit. On that
/// data the cost grows more slowly than ef for wide beams (1,128 at ef = 512), so the model
/// overestimates wide walks, which biases the planner towards brute force (exact) answers.
pub const HNSW_COST_PER_EF: f64 = 12.0;
/// Cost of evaluating a filter on a stored JSON payload, in units of one brute-force distance
/// evaluation (64 dimensions, rows read in order). Calibrated on the first `vexa-bench
/// filtered` run (100k x 64, i5-1240P): about 0.35 us per payload check against about 0.2 us
/// per distance evaluation.
pub const PREDICATE_COST: f64 = 2.0;
/// Cost of one node visit in a graph walk (random access, heap and visited-set work) in the
/// same units. Calibrated on the same run: a walk spent about 1.3 us per visited node with
/// unindexed predicates.
pub const WALK_VISIT_COST: f64 = 4.0;

/// How a segment is searched.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum Strategy {
    /// Nothing can match.
    Skip,
    /// Exact distances to the matching rows only.
    BruteForce,
    /// Exact scan of every row with the predicate (segments without a graph, growing rows).
    ExactScan,
    /// Unfiltered HNSW walk.
    Hnsw {
        /// Beam width.
        ef: usize,
    },
    /// HNSW walk returning only matching rows.
    FilteredHnsw {
        /// Widened beam width.
        ef: usize,
    },
}

/// The plan and outcome for one segment.
#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct SegmentPlan {
    /// Segment id (`None`: the growing rows).
    pub segment: Option<u64>,
    /// Rows in the segment.
    pub rows: usize,
    /// Live (not deleted) rows.
    pub live: usize,
    /// Chosen strategy.
    pub strategy: Strategy,
    /// Estimated matching live rows (`None` without a filter).
    pub estimated_matches: Option<f64>,
    /// Whether a payload index was used.
    pub index_used: bool,
    /// Whether the estimate is an exact count.
    pub exact_count: bool,
    /// Distance evaluations performed.
    pub distance_computations: u64,
    /// Whether the HNSW walk fell back to brute force.
    pub fallback: bool,
    /// Results returned by this segment.
    pub returned: usize,
}

/// The plan for a whole search.
#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct Explain {
    /// The filter in canonical text form.
    pub filter: Option<String>,
    /// One entry per sealed segment, then the growing rows.
    pub segments: Vec<SegmentPlan>,
}

/// What the planner decides from.
#[derive(Debug, Clone, Copy)]
pub struct Inputs {
    /// Live rows.
    pub live: usize,
    /// Estimated matching live rows.
    pub estimate: f64,
    /// The estimate is exact.
    pub exact_count: bool,
    /// Size of the index candidate set, if an index helped.
    pub candidate_rows: Option<usize>,
    /// The segment has an HNSW graph.
    pub has_graph: bool,
    /// Results wanted.
    pub k: usize,
    /// Requested beam width.
    pub ef: usize,
}

/// Picks a strategy.
pub fn choose(i: Inputs) -> Strategy {
    if i.exact_count && i.estimate < 0.5 {
        return Strategy::Skip;
    }
    if !i.has_graph {
        return if i.candidate_rows.is_some() {
            Strategy::BruteForce
        } else {
            Strategy::ExactScan
        };
    }
    let live = i.live.max(1) as f64;
    let sel = (i.estimate / live).clamp(1.0 / live, 1.0);
    let base = i.ef.max(i.k);
    let ef = ((base as f64 / sel).ceil() as usize).clamp(base, MAX_FILTER_EF.max(base));
    let predicate = if i.exact_count { 0.0 } else { PREDICATE_COST };
    let brute = match i.candidate_rows {
        Some(c) => i.estimate + c as f64 * predicate,
        None => i.estimate + live * PREDICATE_COST,
    };
    // A walk evaluates a distance and the predicate at every node it visits, and cannot visit
    // more nodes than the segment has.
    let visited = (HNSW_COST_PER_EF * ef as f64).min(live);
    let walk = visited * (WALK_VISIT_COST + predicate);
    if brute <= walk {
        Strategy::BruteForce
    } else {
        Strategy::FilteredHnsw { ef }
    }
}

/// The rows [`sample_selectivity`] looks at: all rows when there are at most
/// [`SAMPLE_ROWS`], otherwise `floor(frac(j * phi) * rows)` for `j < SAMPLE_ROWS`.
pub fn sample_rows(rows: usize) -> impl Iterator<Item = u32> {
    const PHI_FRAC: f64 = 0.618_033_988_749_894_9;
    (0..SAMPLE_ROWS.min(rows)).map(move |j| {
        if rows <= SAMPLE_ROWS {
            j as u32
        } else {
            ((j as f64 * PHI_FRAC).fract() * rows as f64) as u32
        }
    })
}

/// Fraction of sampled live rows that match, over up to [`SAMPLE_ROWS`] rows picked by a
/// golden-ratio sequence (spread evenly but not periodic, so a filter on `row % m` cannot alias
/// with the sample stride). A sample with no match reports half a match, so a rare filter is
/// never estimated at zero.
pub fn sample_selectivity(
    rows: usize,
    matches: impl Fn(u32) -> bool,
    live: impl Fn(u32) -> bool,
) -> f64 {
    if rows == 0 {
        return 0.0;
    }
    let (mut seen, mut hit) = (0usize, 0usize);
    for r in sample_rows(rows) {
        if live(r) {
            seen += 1;
            if matches(r) {
                hit += 1;
            }
        }
    }
    if seen == 0 {
        return 1.0;
    }
    if hit == 0 {
        0.5 / seen as f64
    } else {
        hit as f64 / seen as f64
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn inputs(live: usize, estimate: f64, exact: bool, cand: Option<usize>) -> Inputs {
        Inputs {
            live,
            estimate,
            exact_count: exact,
            candidate_rows: cand,
            has_graph: true,
            k: 10,
            ef: 64,
        }
    }

    #[test]
    fn choices() {
        // nothing matches (exact): skip
        assert_eq!(choose(inputs(100_000, 0.0, true, Some(0))), Strategy::Skip);
        // few exact matches: brute force
        assert_eq!(
            choose(inputs(100_000, 500.0, true, Some(500))),
            Strategy::BruteForce
        );
        // most rows match: plain-width walk
        assert_eq!(
            choose(inputs(100_000, 90_000.0, true, Some(90_000))),
            Strategy::FilteredHnsw { ef: 72 }
        );
        // 10% selectivity: brute force over 10k rows beats a 640-wide walk
        assert_eq!(
            choose(inputs(100_000, 10_000.0, true, Some(10_000))),
            Strategy::BruteForce
        );
        // 30%: widened beam
        assert_eq!(
            choose(inputs(100_000, 30_000.0, true, Some(30_000))),
            Strategy::FilteredHnsw { ef: 214 }
        );
        // no index, rare: brute force would scan and parse everything, the walk is cheaper
        // unless the segment is small
        assert_eq!(
            choose(inputs(2_000, 10.0, false, None)),
            Strategy::BruteForce
        );
        assert!(matches!(
            choose(inputs(1_000_000, 100_000.0, false, None)),
            Strategy::FilteredHnsw { .. }
        ));
        // no graph
        let mut i = inputs(100, 5.0, false, None);
        i.has_graph = false;
        assert_eq!(choose(i), Strategy::ExactScan);
    }

    #[test]
    fn sampling() {
        assert_eq!(sample_selectivity(0, |_| true, |_| true), 0.0);
        assert_eq!(sample_selectivity(1000, |_| true, |_| true), 1.0);
        for m in [2, 7, 10, 40, 100] {
            let s = sample_selectivity(10_000, |r| r % m == 0, |_| true);
            let want = 1.0 / f64::from(m);
            assert!((s - want).abs() < 0.03 + want / 3.0, "row % {m}: {s}");
        }
        assert!(sample_selectivity(10_000, |_| false, |_| true) > 0.0);
        assert_eq!(sample_selectivity(10, |_| true, |_| false), 1.0);
    }
}
