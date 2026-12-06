use super::*;
use vexa_core::synth;
use vexa_storage::bytes::{AlignedBytes, Region};
use vexa_storage::fs::RealFs;

struct Built {
    vectors: AlignedVectors,
    graph: HnswGraph,
    ids: Vec<PointId>,
    payloads: Vec<Option<Vec<u8>>>,
    dist: Distance,
}

fn build(n: usize, dim: usize, metric: Metric) -> Built {
    let data = synth::clustered(n, dim, 10, 0.1, 5);
    let mut vectors = AlignedVectors::new(dim);
    for r in data.chunks(dim) {
        vectors.push(&metric.prepare(r, dim).unwrap()).unwrap();
    }
    let dist = Distance::new(metric);
    let graph = HnswGraph::build(&vectors, &dist, HnswParams::default());
    let ids = (0..n)
        .map(|i| {
            if i % 3 == 0 {
                PointId::Str(format!("doc-{i}"))
            } else {
                PointId::Num(i as u64 * 7)
            }
        })
        .collect();
    let payloads = (0..n)
        .map(|i| (i % 2 == 0).then(|| format!("{{\"i\":{i}}}").into_bytes()))
        .collect();
    Built {
        vectors,
        graph,
        ids,
        payloads,
        dist,
    }
}

fn write(dir: &Path, b: &Built, with_graph: bool) -> std::path::PathBuf {
    let path = dir.join(segment_file_name(42));
    let data = SegmentData {
        segment_id: 42,
        metric: b.dist.metric(),
        min_seq: 10,
        max_seq: 20,
        vectors: &b.vectors,
        graph: with_graph.then_some(&b.graph),
        ids: &b.ids,
        payloads: &b.payloads,
    };
    write_segment(&RealFs, &path, &data).unwrap();
    path
}

#[test]
fn round_trip_mmap_and_in_memory_search_equal() {
    let dir = tempfile::tempdir().unwrap();
    let b = build(2_000, 24, Metric::Cosine);
    let path = write(dir.path(), &b, true);
    assert!(!RealFs.exists(&tmp_path(&path)), "temp file renamed away");
    let seg = Segment::open(&RealFs, &path, Verify::Full).unwrap();
    assert!(seg.is_mapped());
    assert_eq!(seg.len(), 2_000);
    assert_eq!(seg.meta().metric, Metric::Cosine);
    assert_eq!((seg.meta().min_seq, seg.meta().max_seq), (10, 20));
    for i in [0u32, 1, 2, 3, 1999] {
        assert_eq!(seg.point_id(i), b.ids[i as usize]);
        assert_eq!(seg.vectors().row(i), b.vectors.row(i));
        assert_eq!(seg.payload(i), b.payloads[i as usize].as_deref());
    }
    // same file through an in-memory region (the simulator's path)
    let bytes = std::fs::read(&path).unwrap();
    let mem = Segment::from_file(
        SectionedFile::parse(Region::owned(AlignedBytes::from_slice(&bytes)), &path).unwrap(),
        Verify::Full,
    )
    .unwrap();
    assert!(!mem.is_mapped());
    for q in synth::uniform(30, 24, 6).chunks(24) {
        let q = Metric::Cosine.prepare(q, 24).unwrap();
        let in_memory = hnsw::search(&b.graph, &b.vectors, &b.dist, &q, 10, 64, None);
        assert_eq!(seg.search(&b.dist, &q, 10, 64, None), in_memory);
        assert_eq!(mem.search(&b.dist, &q, 10, 64, None), in_memory);
    }
}

#[test]
fn segment_without_graph_uses_exact_search() {
    let dir = tempfile::tempdir().unwrap();
    let b = build(300, 8, Metric::L2);
    let path = write(dir.path(), &b, false);
    let seg = Segment::open(&RealFs, &path, Verify::Full).unwrap();
    assert!(seg.graph().is_none());
    let q = &synth::uniform(1, 8, 9);
    let (res, st) = seg.search(&b.dist, q, 5, 64, None);
    assert_eq!(res, exact_top_k(&b.dist, &b.vectors, q, 5, None));
    assert_eq!(st.distance_computations, 300);
}

#[test]
fn empty_segment() {
    let dir = tempfile::tempdir().unwrap();
    let vectors = AlignedVectors::new(4);
    let dist = Distance::new(Metric::L2);
    let graph = HnswGraph::build(&vectors, &dist, HnswParams::default());
    let path = dir.path().join(segment_file_name(1));
    let data = SegmentData {
        segment_id: 1,
        metric: Metric::L2,
        min_seq: 0,
        max_seq: 0,
        vectors: &vectors,
        graph: Some(&graph),
        ids: &[],
        payloads: &[],
    };
    write_segment(&RealFs, &path, &data).unwrap();
    let seg = Segment::open(&RealFs, &path, Verify::Full).unwrap();
    assert!(seg.is_empty());
    assert!(seg.search(&dist, &[0.0; 4], 3, 10, None).0.is_empty());
}

/// Flips sampled bytes across the whole file: opening with `Full` must fail for every flip
/// (never panic, never succeed); `Light` must fail for every flip outside the vectors section.
#[test]
fn corruption_is_always_detected() {
    let dir = tempfile::tempdir().unwrap();
    let b = build(200, 8, Metric::L2);
    let path = write(dir.path(), &b, true);
    let bytes = std::fs::read(&path).unwrap();
    let seg = Segment::open(&RealFs, &path, Verify::Full).unwrap();
    let vec_entry = *seg
        .file
        .entries()
        .iter()
        .find(|e| e.kind == kind::VECTORS)
        .unwrap();
    let vec_range = vec_entry.offset as usize..(vec_entry.offset + vec_entry.len) as usize;
    let step = (bytes.len() / 4000).max(1);
    let mut checked = 0;
    for i in (0..bytes.len()).step_by(step).chain([bytes.len() - 1]) {
        let mut c = bytes.clone();
        c[i] ^= 0x10;
        let open = |v| {
            SectionedFile::parse(Region::owned(AlignedBytes::from_slice(&c)), &path)
                .and_then(|f| Segment::from_file(f, v))
        };
        assert!(
            open(Verify::Full).is_err(),
            "Full accepted a flip at byte {i}"
        );
        if !vec_range.contains(&i) {
            assert!(
                open(Verify::Light).is_err(),
                "Light accepted a flip at byte {i}"
            );
        }
        checked += 1;
    }
    assert!(checked > 1000);
}

#[test]
fn truncated_and_foreign_files_are_rejected() {
    let dir = tempfile::tempdir().unwrap();
    let b = build(100, 8, Metric::L2);
    let path = write(dir.path(), &b, true);
    let bytes = std::fs::read(&path).unwrap();
    for cut in (0..bytes.len()).step_by(97) {
        let r = SectionedFile::parse(
            Region::owned(AlignedBytes::from_slice(&bytes[..cut])),
            &path,
        );
        assert!(r.is_err(), "truncation at {cut} accepted");
    }
    let other = dir.path().join("other.vxs");
    let mut w = SectionedWriter::create(&RealFs, &other, 99).unwrap();
    w.section(kind::META, b"x").unwrap();
    w.finish().unwrap();
    let err = Segment::open(&RealFs, &other, Verify::Light).unwrap_err();
    assert!(err.is_corrupt());
}

#[test]
fn file_names() {
    assert_eq!(segment_file_name(255), "seg-00000000000000ff.vxs");
    assert_eq!(
        parse_segment_file_name("seg-00000000000000ff.vxs"),
        Some(255)
    );
    assert_eq!(parse_segment_file_name("seg-ff.vxs"), None);
    assert_eq!(
        parse_segment_file_name("seg-00000000000000ff.vxs.tmp"),
        None
    );
}
