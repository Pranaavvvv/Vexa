//! Sealed segments: immutable files holding vectors, an optional HNSW graph and external ids,
//! searched in place from a memory map. Layout in `docs/FORMAT.md`.

use crate::error::{EngineError, EngineResult};
use std::path::Path;
use vexa_core::{AlignedVectors, Distance, Metric, Neighbor, PointId, RowsRef, VectorView};
use vexa_index::flat::exact_top_k;
use vexa_index::hnsw::{self, GraphRef, HnswGraph, HnswParams, SearchStats};
use vexa_storage::codec::{Decoder, Encoder};
use vexa_storage::fs::{Fs, parent, tmp_path};
use vexa_storage::sectioned::{SectionedFile, SectionedWriter};
use vexa_storage::{StorageError, StorageResult};

/// File kind in the sectioned header.
pub const FILE_KIND_SEGMENT: u32 = 1;
/// Segment metadata format version (inside the META section).
pub const META_VERSION: u32 = 1;

/// Section kinds.
pub mod kind {
    /// Segment metadata.
    pub const META: u32 = 1;
    /// Aligned f32 rows.
    pub const VECTORS: u32 = 2;
    /// HNSW node levels (u8 per node).
    pub const LEVELS: u32 = 3;
    /// HNSW layer-0 slot array (u32).
    pub const LAYER0: u32 = 4;
    /// HNSW upper-layer CSR offsets (u32, n + 1).
    pub const UPPER_OFFSETS: u32 = 5;
    /// HNSW upper-layer slots (u32).
    pub const UPPER: u32 = 6;
    /// External id table offsets (u64, n + 1).
    pub const ID_OFFSETS: u32 = 7;
    /// External id table data.
    pub const ID_DATA: u32 = 8;
    /// Payload table offsets (u64, n + 1).
    pub const PAYLOAD_OFFSETS: u32 = 9;
    /// Payload table data: per row, tag u8 (0 = none, 1 = JSON bytes follow).
    pub const PAYLOAD_DATA: u32 = 10;
}

const NO_ENTRY: u32 = u32::MAX;

/// Segment metadata (the META section).
#[derive(Debug, Clone, PartialEq)]
pub struct SegmentMeta {
    /// Unique segment id (also in the file name).
    pub segment_id: u64,
    /// Vector dimension.
    pub dim: usize,
    /// Row stride in floats.
    pub stride: usize,
    /// Number of vectors.
    pub count: usize,
    /// Metric the vectors were prepared for.
    pub metric: Metric,
    /// Lowest WAL sequence number of any write in the segment.
    pub min_seq: u64,
    /// Highest WAL sequence number of any write in the segment.
    pub max_seq: u64,
    /// HNSW parameters and entry point, if the segment has a graph.
    pub graph: Option<GraphMeta>,
}

/// HNSW header fields.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct GraphMeta {
    /// Build parameters.
    pub params: HnswParams,
    /// Entry point.
    pub entry: Option<u32>,
}

impl SegmentMeta {
    fn encode(&self) -> Vec<u8> {
        let mut e = Encoder::new();
        e.u32(META_VERSION)
            .u64(self.segment_id)
            .u32(self.dim as u32)
            .u32(self.stride as u32)
            .u64(self.count as u64)
            .u8(self.metric.code())
            .u64(self.min_seq)
            .u64(self.max_seq);
        match &self.graph {
            None => {
                e.u8(0);
            }
            Some(g) => {
                e.u8(1)
                    .u32(g.params.m as u32)
                    .u32(g.params.m0 as u32)
                    .u32(g.params.ef_construction as u32)
                    .u64(g.params.seed)
                    .u32(g.entry.unwrap_or(NO_ENTRY));
            }
        }
        e.finish()
    }

    fn decode(b: &[u8]) -> Result<SegmentMeta, String> {
        let mut d = Decoder::new(b);
        let r = (|| {
            let version = d.u32()?;
            if version != META_VERSION {
                return Ok(Err(format!("unsupported segment meta version {version}")));
            }
            let segment_id = d.u64()?;
            let dim = d.u32()? as usize;
            let stride = d.u32()? as usize;
            let count = d.u64()? as usize;
            let metric_code = d.u8()?;
            let min_seq = d.u64()?;
            let max_seq = d.u64()?;
            let graph = match d.u8()? {
                0 => None,
                1 => {
                    let m = d.u32()? as usize;
                    let m0 = d.u32()? as usize;
                    let ef_construction = d.u32()? as usize;
                    let seed = d.u64()?;
                    let entry = d.u32()?;
                    let params = HnswParams {
                        m,
                        m0,
                        ef_construction,
                        seed,
                        ..HnswParams::default()
                    };
                    Some(GraphMeta {
                        params,
                        entry: (entry != NO_ENTRY).then_some(entry),
                    })
                }
                t => return Ok(Err(format!("invalid graph flag {t}"))),
            };
            let Some(metric) = Metric::from_code(metric_code) else {
                return Ok(Err(format!("unknown metric code {metric_code}")));
            };
            Ok(Ok(SegmentMeta {
                segment_id,
                dim,
                stride,
                count,
                metric,
                min_seq,
                max_seq,
                graph,
            }))
        })();
        let meta = r.map_err(|e: vexa_storage::codec::DecodeError| e.to_string())??;
        d.finish().map_err(|e| e.to_string())?;
        if meta.dim == 0
            || meta.dim > 65_536
            || meta.stride != vexa_core::vectors::padded_dim(meta.dim)
        {
            return Err(format!(
                "invalid dimension {} / stride {}",
                meta.dim, meta.stride
            ));
        }
        if meta.count > u32::MAX as usize {
            return Err(format!("count {} exceeds u32 ids", meta.count));
        }
        Ok(meta)
    }
}

/// Encodes one external id.
pub fn encode_point_id(e: &mut Encoder, id: &PointId) {
    match id {
        PointId::Num(n) => {
            e.u8(0).u64(*n);
        }
        PointId::Str(s) => {
            e.u8(1).str(s);
        }
    }
}

/// Decodes one external id.
pub fn decode_point_id(d: &mut Decoder<'_>) -> Result<PointId, String> {
    match d.u8().map_err(|e| e.to_string())? {
        0 => Ok(PointId::Num(d.u64().map_err(|e| e.to_string())?)),
        1 => {
            let s = d
                .str(vexa_core::point::MAX_STR_ID_LEN)
                .map_err(|e| e.to_string())?;
            if s.is_empty() {
                return Err("empty string id".into());
            }
            Ok(PointId::Str(s.to_string()))
        }
        t => Err(format!("invalid id tag {t}")),
    }
}

/// Everything needed to write a segment.
#[derive(Debug)]
pub struct SegmentData<'a> {
    /// Segment id.
    pub segment_id: u64,
    /// Metric (vectors are already prepared for it).
    pub metric: Metric,
    /// Lowest WAL sequence in the segment.
    pub min_seq: u64,
    /// Highest WAL sequence in the segment.
    pub max_seq: u64,
    /// Rows; internal id = row index.
    pub vectors: &'a AlignedVectors,
    /// Graph over the rows, if built.
    pub graph: Option<&'a HnswGraph>,
    /// External id per row.
    pub ids: &'a [PointId],
    /// JSON payload per row (empty slice: no payloads).
    pub payloads: &'a [Option<Vec<u8>>],
}

/// Writes a segment to a temporary file, fsyncs it, renames it to `path` and fsyncs the
/// directory. On return the file is complete and durable; it is not referenced by anything yet
/// (the manifest publishes it).
pub fn write_segment(fs: &dyn Fs, path: &Path, data: &SegmentData<'_>) -> StorageResult<()> {
    let n = data.vectors.len();
    assert_eq!(data.ids.len(), n, "one id per row");
    let meta = SegmentMeta {
        segment_id: data.segment_id,
        dim: data.vectors.dim(),
        stride: data.vectors.stride(),
        count: n,
        metric: data.metric,
        min_seq: data.min_seq,
        max_seq: data.max_seq,
        graph: data.graph.map(|g| {
            use vexa_index::GraphLinks;
            GraphMeta {
                params: *g.params(),
                entry: g.entry_point(),
            }
        }),
    };
    let tmp = tmp_path(path);
    let mut w = SectionedWriter::create(fs, &tmp, FILE_KIND_SEGMENT)?;
    w.section(kind::META, &meta.encode())?;
    w.section(
        kind::VECTORS,
        bytemuck::cast_slice(data.vectors.as_padded_slice()),
    )?;
    if let Some(g) = data.graph {
        assert_eq!(g.levels().len(), n, "graph covers every row");
        let (offsets, upper) = g.upper_csr();
        w.section(kind::LEVELS, g.levels())?;
        w.section(kind::LAYER0, bytemuck::cast_slice(g.layer0_slots()))?;
        w.section(kind::UPPER_OFFSETS, bytemuck::cast_slice(&offsets))?;
        w.section(kind::UPPER, bytemuck::cast_slice(&upper))?;
    }
    let mut offsets: Vec<u64> = Vec::with_capacity(n + 1);
    let mut ids = Encoder::new();
    offsets.push(0);
    for id in data.ids {
        encode_point_id(&mut ids, id);
        offsets.push(ids.len() as u64);
    }
    w.section(kind::ID_OFFSETS, bytemuck::cast_slice(&offsets))?;
    w.section(kind::ID_DATA, &ids.finish())?;
    assert!(
        data.payloads.is_empty() || data.payloads.len() == n,
        "one payload slot per row"
    );
    let mut offsets: Vec<u64> = Vec::with_capacity(n + 1);
    let mut pay = Vec::new();
    offsets.push(0);
    for i in 0..n {
        match data.payloads.get(i).and_then(Option::as_ref) {
            None => pay.push(0u8),
            Some(p) => {
                pay.push(1u8);
                pay.extend_from_slice(p);
            }
        }
        offsets.push(pay.len() as u64);
    }
    w.section(kind::PAYLOAD_OFFSETS, bytemuck::cast_slice(&offsets))?;
    w.section(kind::PAYLOAD_DATA, &pay)?;
    w.finish()?;
    fs.rename(&tmp, path)?;
    fs.sync_dir(parent(path))
}

/// How much to check when opening a segment.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Verify {
    /// Header, trailer, section table, and the checksums of every section except the vectors;
    /// structural graph checks. Fast: opening a large segment does not read its vectors.
    Light,
    /// Additionally the vector checksum, every graph link target, and every id.
    Full,
}

/// An open, immutable segment.
#[derive(Debug, Clone)]
pub struct Segment {
    file: SectionedFile,
    meta: SegmentMeta,
}

fn cast<'a, T: bytemuck::Pod>(path: &Path, what: &str, b: &'a [u8]) -> StorageResult<&'a [T]> {
    bytemuck::try_cast_slice(b)
        .map_err(|e| StorageError::corrupt(path, format!("{what}: misaligned or bad size ({e})")))
}

impl Segment {
    /// Opens and validates a segment file.
    pub fn open(fs: &dyn Fs, path: &Path, verify: Verify) -> StorageResult<Segment> {
        let file = SectionedFile::open(fs, path)?;
        Segment::from_file(file, verify)
    }

    /// Validates an already opened sectioned file as a segment.
    pub fn from_file(file: SectionedFile, verify: Verify) -> StorageResult<Segment> {
        let path = file.path().to_path_buf();
        let bad = |r: String| StorageError::corrupt(&path, r);
        if file.file_kind() != FILE_KIND_SEGMENT {
            return Err(bad(format!(
                "file kind {} is not a segment",
                file.file_kind()
            )));
        }
        let meta_bytes = file
            .section_verified(kind::META)?
            .ok_or_else(|| bad("missing meta section".into()))?;
        let meta = SegmentMeta::decode(meta_bytes).map_err(&bad)?;
        // checksums of everything except the (large) vectors section
        for e in file.entries() {
            if e.kind != kind::VECTORS || verify == Verify::Full {
                file.section_verified(e.kind)?;
            }
        }
        let seg = Segment { file, meta };
        let need = |k: u32| -> StorageResult<&[u8]> {
            seg.file
                .section(k)
                .ok_or_else(|| bad(format!("missing section {k}")))
        };
        // structural checks: sizes and casts (cheap)
        let rows = seg.try_vectors()?;
        if rows.len() != seg.meta.count {
            return Err(bad("vector count mismatch".into()));
        }
        let offsets: &[u64] = cast(&path, "id offsets", need(kind::ID_OFFSETS)?)?;
        let id_data = need(kind::ID_DATA)?;
        if offsets.len() != seg.meta.count + 1
            || offsets.first() != Some(&0)
            || offsets.last().copied() != Some(id_data.len() as u64)
            || offsets.windows(2).any(|w| w[1] < w[0])
        {
            return Err(bad("id table offsets invalid".into()));
        }
        let poffsets: &[u64] = cast(&path, "payload offsets", need(kind::PAYLOAD_OFFSETS)?)?;
        let pdata = need(kind::PAYLOAD_DATA)?;
        if poffsets.len() != seg.meta.count + 1
            || poffsets.first() != Some(&0)
            || poffsets.last().copied() != Some(pdata.len() as u64)
            || poffsets.windows(2).any(|w| w[1] <= w[0])
            || poffsets
                .windows(2)
                .any(|w| !matches!(pdata[w[0] as usize], 0 | 1))
        {
            return Err(bad("payload table invalid".into()));
        }
        let graph = seg.try_graph()?;
        if verify == Verify::Full {
            if let Some(g) = graph {
                g.check().map_err(|e| bad(e.to_string()))?;
            }
            for i in 0..seg.meta.count as u32 {
                seg.try_point_id(i).map_err(&bad)?;
            }
        }
        Ok(seg)
    }

    /// Metadata.
    pub fn meta(&self) -> &SegmentMeta {
        &self.meta
    }

    /// File path.
    pub fn path(&self) -> &Path {
        self.file.path()
    }

    /// Size on disk in bytes.
    pub fn file_len(&self) -> usize {
        self.file.len()
    }

    /// Whether the file is memory-mapped (vs. an in-memory copy).
    pub fn is_mapped(&self) -> bool {
        self.file.region().is_mapped()
    }

    fn try_vectors(&self) -> StorageResult<RowsRef<'_>> {
        let b = self
            .file
            .section(kind::VECTORS)
            .ok_or_else(|| StorageError::corrupt(self.path(), "missing vectors section"))?;
        let floats: &[f32] = cast(self.path(), "vectors", b)?;
        RowsRef::new(floats, self.meta.dim, self.meta.stride, self.meta.count)
            .map_err(|e| StorageError::corrupt(self.path(), e.to_string()))
    }

    /// The graph sections as slices (cheap casts), or `None` without a graph.
    #[allow(clippy::type_complexity)]
    fn graph_parts(&self) -> StorageResult<Option<(&[u8], &[u32], &[u32], &[u32])>> {
        if self.meta.graph.is_none() {
            return Ok(None);
        }
        let p = self.path();
        let sec = |k: u32| {
            self.file
                .section(k)
                .ok_or_else(|| StorageError::corrupt(p, format!("missing section {k}")))
        };
        Ok(Some((
            sec(kind::LEVELS)?,
            cast(p, "layer0", sec(kind::LAYER0)?)?,
            cast(p, "upper offsets", sec(kind::UPPER_OFFSETS)?)?,
            cast(p, "upper", sec(kind::UPPER)?)?,
        )))
    }

    fn try_graph(&self) -> StorageResult<Option<GraphRef<'_>>> {
        let Some(gm) = self.meta.graph else {
            return Ok(None);
        };
        let p = self.path();
        let sec = |k: u32| {
            self.file
                .section(k)
                .ok_or_else(|| StorageError::corrupt(p, format!("missing section {k}")))
        };
        let levels = sec(kind::LEVELS)?;
        let layer0: &[u32] = cast(p, "layer0", sec(kind::LAYER0)?)?;
        let offsets: &[u32] = cast(p, "upper offsets", sec(kind::UPPER_OFFSETS)?)?;
        let upper: &[u32] = cast(p, "upper", sec(kind::UPPER)?)?;
        if levels.len() != self.meta.count {
            return Err(StorageError::corrupt(p, "graph node count mismatch"));
        }
        GraphRef::new(
            gm.params.m,
            gm.params.m0,
            gm.entry,
            levels,
            layer0,
            offsets,
            upper,
        )
        .map(Some)
        .map_err(|e| StorageError::corrupt(p, e.to_string()))
    }

    /// The vectors, borrowed from the mapped file.
    pub fn vectors(&self) -> RowsRef<'_> {
        self.try_vectors().expect("validated at open")
    }

    /// The graph, borrowed from the mapped file. O(1): the structure was validated at open.
    pub fn graph(&self) -> Option<GraphRef<'_>> {
        let gm = self.meta.graph?;
        let (levels, layer0, offsets, upper) = self.graph_parts().expect("validated at open")?;
        Some(GraphRef::revalidated(
            gm.params.m,
            gm.params.m0,
            gm.entry,
            levels,
            layer0,
            offsets,
            upper,
        ))
    }

    /// External id of an internal id, or why it cannot be decoded.
    pub fn try_point_id(&self, internal: u32) -> Result<PointId, String> {
        let offsets: &[u64] =
            bytemuck::cast_slice(self.file.section(kind::ID_OFFSETS).unwrap_or(&[]));
        let data = self.file.section(kind::ID_DATA).unwrap_or(&[]);
        let i = internal as usize;
        let (s, e) = (offsets[i] as usize, offsets[i + 1] as usize);
        let mut d = Decoder::new(&data[s..e]);
        let id = decode_point_id(&mut d)?;
        d.finish().map_err(|e| e.to_string())?;
        Ok(id)
    }

    /// Raw JSON payload of a row, if any.
    pub fn payload(&self, internal: u32) -> Option<&[u8]> {
        let offsets: &[u64] =
            bytemuck::cast_slice(self.file.section(kind::PAYLOAD_OFFSETS).unwrap_or(&[]));
        let data = self.file.section(kind::PAYLOAD_DATA).unwrap_or(&[]);
        let i = internal as usize;
        let (s, e) = (offsets[i] as usize, offsets[i + 1] as usize);
        (data[s] == 1).then(|| &data[s + 1..e])
    }

    /// External id of an internal id.
    pub fn point_id(&self, internal: u32) -> PointId {
        self.try_point_id(internal)
            .expect("ids are validated at open")
    }

    /// Number of vectors.
    pub fn len(&self) -> usize {
        self.meta.count
    }

    /// True when the segment holds no vectors.
    pub fn is_empty(&self) -> bool {
        self.meta.count == 0
    }

    /// Top-k for a prepared query: HNSW when the segment has a graph, exact scan otherwise.
    pub fn search(
        &self,
        dist: &Distance,
        q: &[f32],
        k: usize,
        ef: usize,
        filter: Option<&(dyn Fn(u32) -> bool + Sync)>,
    ) -> (Vec<Neighbor>, SearchStats) {
        let v = self.vectors();
        match self.graph() {
            Some(g) => {
                let f = filter.map(|f| f as &dyn Fn(u32) -> bool);
                hnsw::search(&g, &v, dist, q, k, ef, f)
            }
            None => {
                let res = exact_top_k(dist, &v, q, k, filter);
                let stats = SearchStats {
                    distance_computations: v.len() as u64,
                    nodes_visited: v.len() as u64,
                };
                (res, stats)
            }
        }
    }

    /// Full verification: every checksum, every graph link, every id (`vexa-cli verify`).
    pub fn verify_full(&self) -> EngineResult<()> {
        Segment::from_file(self.file.clone(), Verify::Full)?;
        Ok(())
    }
}

/// `seg-<id>.vxs`
pub fn segment_file_name(id: u64) -> String {
    format!("seg-{id:016x}.vxs")
}

/// Parses a segment file name back to its id.
pub fn parse_segment_file_name(name: &str) -> Option<u64> {
    let hex = name.strip_prefix("seg-")?.strip_suffix(".vxs")?;
    if hex.len() != 16 {
        return None;
    }
    u64::from_str_radix(hex, 16).ok()
}

/// Opens a segment, mapping a missing file to a corruption error (the manifest referenced it).
pub fn open_referenced(fs: &dyn Fs, path: &Path, verify: Verify) -> EngineResult<Segment> {
    if !fs.exists(path) {
        return Err(EngineError::Storage(StorageError::corrupt(
            path,
            "segment referenced by the manifest is missing",
        )));
    }
    Ok(Segment::open(fs, path, verify)?)
}

#[cfg(test)]
mod tests;
