//! Criterion benchmarks for the distance kernels at common embedding dimensions.
//! `scripts`/`vexa-bench kernels` produces the stored JSON report; these are for local iteration.

use criterion::{BenchmarkId, Criterion, Throughput, criterion_group, criterion_main};
use std::hint::black_box;
use vexa_core::simd;
use vexa_core::synth;

fn kernels(c: &mut Criterion) {
    for dim in [96usize, 128, 384, 768, 1536] {
        let data = synth::uniform(2, dim, 1);
        let (a, b) = data.split_at(dim);
        let mut g = c.benchmark_group(format!("l2_sq/{dim}"));
        g.throughput(Throughput::Elements(dim as u64));
        for k in simd::available() {
            g.bench_with_input(
                BenchmarkId::from_parameter(k.name),
                &(a, b),
                |bn, (a, b)| bn.iter(|| (k.l2_sq)(black_box(a), black_box(b))),
            );
        }
        g.finish();
        let mut g = c.benchmark_group(format!("dot/{dim}"));
        g.throughput(Throughput::Elements(dim as u64));
        for k in simd::available() {
            g.bench_with_input(
                BenchmarkId::from_parameter(k.name),
                &(a, b),
                |bn, (a, b)| bn.iter(|| (k.dot)(black_box(a), black_box(b))),
            );
        }
        g.finish();
    }
}

criterion_group!(benches, kernels);
criterion_main!(benches);
