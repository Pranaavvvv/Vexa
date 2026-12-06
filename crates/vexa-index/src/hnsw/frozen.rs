//! A borrowed, read-only HNSW graph in the on-disk layout (searched zero-copy from an mmap).

use super::graph::{GraphLinks, InvariantViolation, MAX_LEVEL, check_links};

/// Adjacency borrowed from serialized sections:
/// * `levels`: one byte per node;
/// * `layer0`: `node_count * (m0 + 1)` slots (count, then neighbours);
/// * `upper_offsets`: `node_count + 1` monotone offsets into `upper`;
/// * `upper`: for each node, `level * (m + 1)` slots in the layer-0 format.
#[derive(Debug, Clone, Copy)]
pub struct GraphRef<'a> {
    m: usize,
    m0: usize,
    entry: Option<u32>,
    max_level: usize,
    levels: &'a [u8],
    layer0: &'a [u32],
    upper_offsets: &'a [u32],
    upper: &'a [u32],
}

impl<'a> GraphRef<'a> {
    /// Wraps serialized parts after checking that their sizes and offsets are consistent, so that
    /// later accesses cannot go out of bounds. Link targets are checked by [`GraphRef::check`].
    pub fn new(
        m: usize,
        m0: usize,
        entry: Option<u32>,
        levels: &'a [u8],
        layer0: &'a [u32],
        upper_offsets: &'a [u32],
        upper: &'a [u32],
    ) -> Result<GraphRef<'a>, InvariantViolation> {
        let bad = |s: String| Err(InvariantViolation(s));
        let n = levels.len();
        if m == 0 || m0 < m {
            return bad(format!("invalid degrees m={m} m0={m0}"));
        }
        if Some(layer0.len()) != n.checked_mul(m0 + 1) {
            return bad("layer-0 size does not match node count".into());
        }
        if upper_offsets.len() != n + 1 || upper_offsets.first() != Some(&0) {
            return bad("upper offsets size does not match node count".into());
        }
        if *upper_offsets.last().unwrap_or(&0) as usize != upper.len() {
            return bad("upper offsets do not end at the slot count".into());
        }
        for (i, w) in upper_offsets.windows(2).enumerate() {
            let lvl = usize::from(levels[i]);
            if lvl > MAX_LEVEL || w[1] < w[0] || (w[1] - w[0]) as usize != lvl * (m + 1) {
                return bad(format!("node {i}: upper slots do not match level {lvl}"));
            }
        }
        let degree_ok =
            |slots: &[u32], cap: usize| slots.chunks_exact(cap + 1).all(|c| c[0] as usize <= cap);
        if !degree_ok(layer0, m0) || !degree_ok(upper, m) {
            return bad("a neighbour count exceeds its cap".into());
        }
        let max_level = match entry {
            Some(e) if e as usize >= n => return bad(format!("entry point {e} out of range")),
            Some(e) => usize::from(levels[e as usize]),
            None if n > 0 => return bad("non-empty graph without entry point".into()),
            None => 0,
        };
        Ok(GraphRef {
            m,
            m0,
            entry,
            max_level,
            levels,
            layer0,
            upper_offsets,
            upper,
        })
    }

    /// Rebuilds a view over slices that already passed [`GraphRef::new`] (for example when
    /// the file was opened), skipping its O(nodes + slots) checks so that per-query access is
    /// O(1). The caller must pass exactly the slices that were validated. Malformed input can
    /// make a search panic on an out-of-bounds index, but cannot cause undefined behavior:
    /// this is safe code with bounds-checked indexing.
    pub fn revalidated(
        m: usize,
        m0: usize,
        entry: Option<u32>,
        levels: &'a [u8],
        layer0: &'a [u32],
        upper_offsets: &'a [u32],
        upper: &'a [u32],
    ) -> GraphRef<'a> {
        debug_assert_eq!(layer0.len(), levels.len() * (m0 + 1));
        let max_level = entry.map_or(0, |e| usize::from(levels[e as usize]));
        GraphRef {
            m,
            m0,
            entry,
            max_level,
            levels,
            layer0,
            upper_offsets,
            upper,
        }
    }

    /// Full structural check including every link target (O(edges)).
    pub fn check(&self) -> Result<(), InvariantViolation> {
        check_links(self, self.m, self.m0)
    }

    /// Degree cap above layer 0.
    pub fn m(&self) -> usize {
        self.m
    }

    /// Degree cap on layer 0.
    pub fn m0(&self) -> usize {
        self.m0
    }
}

impl GraphLinks for GraphRef<'_> {
    fn node_count(&self) -> usize {
        self.levels.len()
    }
    fn entry_point(&self) -> Option<u32> {
        self.entry
    }
    fn max_level(&self) -> usize {
        self.max_level
    }
    #[inline]
    fn level(&self, node: u32) -> usize {
        usize::from(self.levels[node as usize])
    }
    #[inline]
    fn neighbors(&self, node: u32, level: usize) -> &[u32] {
        if level > self.level(node) {
            return &[];
        }
        let slots = if level == 0 {
            let s = node as usize * (self.m0 + 1);
            &self.layer0[s..s + self.m0 + 1]
        } else {
            let s = self.upper_offsets[node as usize] as usize + (level - 1) * (self.m + 1);
            &self.upper[s..s + self.m + 1]
        };
        &slots[1..=slots[0] as usize]
    }
}
