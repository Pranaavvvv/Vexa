use super::*;
use crate::flat::exact_top_k;
use crate::recall::mean_recall;
use vexa_core::{AlignedVectors, Distance, Metric, VectorView, synth};

fn prepared(data: &[f32], dim: usize, metric: Metric) -> AlignedVectors {
    let mut v = AlignedVectors::new(dim);
    for r in data.chunks(dim) {
        v.push(&metric.prepare(r, dim).unwrap()).unwrap();
    }
    v
}

/// Mean recall@k of HNSW vs exact search over `queries`.
fn recall(
    g: &HnswGraph,
    v: &AlignedVectors,
    dist: &Distance,
    queries: &[f32],
    k: usize,
    ef: usize,
) -> f64 {
    let dim = v.dim();
    let mut found = Vec::new();
    let mut truth = Vec::new();
    for q in queries.chunks(dim) {
        let q = dist.metric().prepare(q, dim).unwrap();
        let (res, _) = search(g, v, dist, &q, k, ef, None);
        found.push(res.iter().map(|n| n.id).collect());
        truth.push(
            exact_top_k(dist, v, &q, k, None)
                .iter()
                .map(|n| n.id)
                .collect(),
        );
    }
    mean_recall(&found, &truth, k)
}

fn reachable_from_entry(g: &HnswGraph) -> usize {
    let n = g.node_count();
    let Some(e) = g.entry_point() else { return 0 };
    let mut seen = vec![false; n];
    let mut stack = vec![e];
    seen[e as usize] = true;
    let mut count = 1;
    while let Some(x) = stack.pop() {
        for &y in g.neighbors(x, 0) {
            if !seen[y as usize] {
                seen[y as usize] = true;
                count += 1;
                stack.push(y);
            }
        }
    }
    count
}

#[test]
fn invariants_hold_for_parameter_variants() {
    let dim = 16;
    for (data, name) in [
        (synth::uniform(2_000, dim, 1), "uniform"),
        (synth::clustered(2_000, dim, 10, 0.05, 2), "clustered"),
    ] {
        for m in [2, 4, 16] {
            for (extend, keep) in [(false, false), (true, false), (false, true)] {
                let p = HnswParams {
                    extend_candidates: extend,
                    keep_pruned: keep,
                    ef_construction: 64.max(m),
                    ..HnswParams::with_m(m)
                };
                let v = prepared(&data, dim, Metric::L2);
                let g = HnswGraph::build(&v, &Distance::new(Metric::L2), p);
                g.check_invariants()
                    .unwrap_or_else(|e| panic!("{name} m={m} ext={extend} keep={keep}: {e}"));
                assert_eq!(g.node_count(), 2_000);
                // The pruning heuristic can strand nodes when M is small (a known HNSW property;
                // hnswlib behaves the same). Measured on this data: M=2 leaves 1266/2000 reachable
                // on clustered data, M=4 1982/2000, M=16 all. M=2 is checked structurally only.
                let reach = reachable_from_entry(&g);
                let floor = match m {
                    2 => 0,
                    4 => 1_950,
                    _ => 2_000,
                };
                assert!(
                    reach >= floor,
                    "{name} m={m}: only {reach} nodes reachable on layer 0"
                );
            }
        }
    }
}

/// Queries near stored points (each a base row plus a small offset): the common case.
fn in_distribution(data: &[f32], dim: usize, count: usize) -> Vec<f32> {
    let n = data.len() / dim;
    let step = (n / count).max(1);
    (0..count)
        .flat_map(|i| {
            data[i * step * dim..(i * step + 1) * dim]
                .iter()
                .map(|x| x + 0.01)
        })
        .collect()
}

#[test]
fn recall_uniform_and_clustered() {
    let dim = 32;
    let dist = Distance::new(Metric::L2);

    let uniform = synth::uniform(10_000, dim, 11);
    let v = prepared(&uniform, dim, Metric::L2);
    let g = HnswGraph::build(&v, &dist, HnswParams::default());
    let r = recall(&g, &v, &dist, &synth::uniform(100, dim, 13), 10, 64);
    assert!(r >= 0.95, "uniform: recall@10 at ef=64 is {r}");

    let clustered = synth::clustered(10_000, dim, 50, 0.1, 12);
    let v = prepared(&clustered, dim, Metric::L2);
    let g = HnswGraph::build(&v, &dist, HnswParams::default());
    let r = recall(
        &g,
        &v,
        &dist,
        &in_distribution(&clustered, dim, 100),
        10,
        64,
    );
    assert!(
        r >= 0.95,
        "clustered, in-distribution: recall@10 at ef=64 is {r}"
    );
    // Uniform queries against tight clusters land far from every cluster; their true neighbours
    // spread over several clusters, so a wider beam is needed (measured: 0.90 at ef=64, 0.995 at
    // ef=256; docs/M02-hnsw.md).
    let r = recall(&g, &v, &dist, &synth::uniform(100, dim, 13), 10, 256);
    assert!(
        r >= 0.95,
        "clustered, out-of-distribution: recall@10 at ef=256 is {r}"
    );
}

#[test]
fn recall_grows_with_ef() {
    let dim = 24;
    let data = synth::clustered(5_000, dim, 30, 0.08, 21);
    let dist = Distance::new(Metric::L2);
    let v = prepared(&data, dim, Metric::L2);
    let g = HnswGraph::build(
        &v,
        &dist,
        HnswParams {
            ef_construction: 40,
            ..HnswParams::with_m(6)
        },
    );
    let q = synth::uniform(100, dim, 22);
    let rs: Vec<f64> = [10, 40, 160, 640]
        .iter()
        .map(|&ef| recall(&g, &v, &dist, &q, 10, ef))
        .collect();
    assert!(
        rs.windows(2).all(|w| w[1] + 0.01 >= w[0]),
        "recall not increasing with ef: {rs:?}"
    );
    assert!(rs[3] > 0.97, "ef 640 recall {rs:?}");
}

#[test]
fn cosine_and_dot_recall() {
    let dim = 32;
    let data = synth::clustered(5_000, dim, 20, 0.2, 31);
    let q = in_distribution(&data, dim, 50);
    for m in [Metric::Cosine, Metric::Dot] {
        let dist = Distance::new(m);
        let v = prepared(&data, dim, m);
        let g = HnswGraph::build(&v, &dist, HnswParams::default());
        let r = recall(&g, &v, &dist, &q, 10, 128);
        // Inner product is not a metric (no triangle inequality), so graph search on it is
        // harder; the bar is lower.
        let min = if m == Metric::Dot { 0.80 } else { 0.95 };
        assert!(r >= min, "{m}: recall {r}");
    }
}

#[test]
fn deterministic_by_seed() {
    let dim = 8;
    let data = synth::uniform(1_000, dim, 41);
    let v = prepared(&data, dim, Metric::L2);
    let d = Distance::new(Metric::L2);
    let a = HnswGraph::build(&v, &d, HnswParams::default());
    let b = HnswGraph::build(&v, &d, HnswParams::default());
    assert_eq!(a.layer0_slots(), b.layer0_slots());
    assert_eq!(a.levels(), b.levels());
    assert_eq!(a.entry_point(), b.entry_point());
    let c = HnswGraph::build(
        &v,
        &d,
        HnswParams {
            seed: 7,
            ..HnswParams::default()
        },
    );
    assert_ne!(a.layer0_slots(), c.layer0_slots());
}

#[test]
fn level_distribution_matches_ml() {
    let dim = 4;
    let n = 20_000;
    let v = prepared(&synth::uniform(n, dim, 51), dim, Metric::L2);
    let p = HnswParams {
        ef_construction: 16,
        ..HnswParams::with_m(16)
    };
    let g = HnswGraph::build(&v, &Distance::new(Metric::L2), p);
    let above0 = g.levels().iter().filter(|&&l| l >= 1).count() as f64 / n as f64;
    // P(level >= 1) = exp(-1/mL) = 1/M
    assert!(
        (above0 - 1.0 / 16.0).abs() < 0.01,
        "fraction above layer 0: {above0}"
    );
    assert!(g.max_level() >= 2);
}

#[test]
fn edge_cases_and_filters() {
    let dim = 4;
    let d = Distance::new(Metric::L2);
    let empty = HnswGraph::build(&AlignedVectors::new(dim), &d, HnswParams::default());
    assert!(
        search(
            &empty,
            &AlignedVectors::new(dim),
            &d,
            &[0.0; 4],
            5,
            10,
            None
        )
        .0
        .is_empty()
    );

    let one = prepared(&[1.0, 2.0, 3.0, 4.0], dim, Metric::L2);
    let g1 = HnswGraph::build(&one, &d, HnswParams::default());
    g1.check_invariants().unwrap();
    let (r, _) = search(&g1, &one, &d, &[0.0; 4], 5, 10, None);
    assert_eq!(r.len(), 1);

    let data = synth::uniform(500, dim, 61);
    let v = prepared(&data, dim, Metric::L2);
    let g = HnswGraph::build(&v, &d, HnswParams::default());
    let q = &data[..dim];
    assert!(search(&g, &v, &d, q, 0, 10, None).0.is_empty());
    let (all, _) = search(&g, &v, &d, q, 1_000, 10, None);
    assert_eq!(all.len(), 500, "k > n returns every node");
    assert_eq!(search(&g, &v, &d, q, 1, 10, None).0[0].id, 0);

    let even = |id: u32| id.is_multiple_of(2);
    let (r, stats) = search(&g, &v, &d, q, 10, 64, Some(&even));
    assert_eq!(r.len(), 10);
    assert!(r.iter().all(|n| n.id.is_multiple_of(2)));
    assert!(stats.distance_computations > 0 && stats.nodes_visited > 0);
    let none = |_: u32| false;
    assert!(search(&g, &v, &d, q, 10, 64, Some(&none)).0.is_empty());
    // a filter matching one far node still finds it: traversal continues through rejected nodes
    let only = |id: u32| id == 499;
    assert_eq!(
        search(&g, &v, &d, q, 10, 64, Some(&only))
            .0
            .iter()
            .map(|n| n.id)
            .collect::<Vec<_>>(),
        vec![499]
    );
}

#[test]
fn duplicate_vectors_do_not_break_the_graph() {
    let dim = 8;
    let mut data = synth::uniform(300, dim, 71);
    let first = data[..dim].to_vec();
    for _ in 0..300 {
        data.extend_from_slice(&first);
    }
    let v = prepared(&data, dim, Metric::L2);
    let d = Distance::new(Metric::L2);
    let g = HnswGraph::build(&v, &d, HnswParams::default());
    g.check_invariants().unwrap();
    let (r, _) = search(&g, &v, &d, &data[dim..2 * dim], 1, 64, None);
    assert_eq!(r[0].id, 1);
}

#[test]
#[ignore = "long: 100k vectors; run with --include-ignored (nightly CI)"]
fn recall_100k() {
    let dim = 64;
    let data = synth::clustered(100_000, dim, 200, 0.1, 81);
    let dist = Distance::new(Metric::L2);
    let v = prepared(&data, dim, Metric::L2);
    let g = HnswGraph::build(&v, &dist, HnswParams::default());
    g.check_invariants().unwrap();
    let r = recall(&g, &v, &dist, &synth::uniform(200, dim, 82), 10, 64);
    assert!(r >= 0.95, "recall {r}");
}

#[test]
fn frozen_graph_matches_in_memory_graph() {
    let dim = 16;
    let data = synth::clustered(3_000, dim, 15, 0.1, 91);
    let v = prepared(&data, dim, Metric::L2);
    let d = Distance::new(Metric::L2);
    let p = HnswParams::default();
    let g = HnswGraph::build(&v, &d, p);
    let (offsets, upper) = g.upper_csr();
    let f = GraphRef::new(
        p.m,
        p.m0,
        g.entry_point(),
        g.levels(),
        g.layer0_slots(),
        &offsets,
        &upper,
    )
    .unwrap();
    f.check().unwrap();
    assert_eq!(f.max_level(), g.max_level());
    for node in 0..3_000u32 {
        for level in 0..=g.level(node) + 1 {
            assert_eq!(f.neighbors(node, level), g.neighbors(node, level));
        }
    }
    for q in synth::uniform(50, dim, 92).chunks(dim) {
        assert_eq!(
            search(&g, &v, &d, q, 10, 64, None),
            search(&f, &v, &d, q, 10, 64, None)
        );
    }
}

#[test]
fn frozen_graph_rejects_inconsistent_parts() {
    let levels = [0u8, 1];
    let l0 = [1u32, 1, 0, 1, 0, 0];
    let off = [0u32, 0, 3];
    let up = [0u32, 0, 0];
    assert!(GraphRef::new(2, 2, Some(1), &levels, &l0, &off, &up).is_ok());
    assert!(GraphRef::new(2, 2, Some(1), &levels, &l0[..5], &off, &up).is_err());
    assert!(GraphRef::new(2, 2, Some(1), &levels, &l0, &[0, 0, 2], &up[..2]).is_err());
    assert!(GraphRef::new(2, 2, Some(1), &levels, &l0, &[0, 1, 3], &up).is_err());
    assert!(GraphRef::new(2, 2, Some(5), &levels, &l0, &off, &up).is_err());
    assert!(GraphRef::new(2, 2, None, &levels, &l0, &off, &up).is_err());
    assert!(GraphRef::new(2, 2, Some(1), &levels, &[9, 1, 0, 1, 0, 0], &off, &up).is_err());
    // link out of range is caught by the full check
    let g = GraphRef::new(2, 2, Some(1), &levels, &[1, 7, 0, 1, 0, 0], &off, &up).unwrap();
    assert!(g.check().is_err());
}
