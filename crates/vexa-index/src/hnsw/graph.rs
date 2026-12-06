//! Adjacency storage and structural invariants.

use super::params::HnswParams;

/// Highest level a node can be assigned (probability of exceeding it is negligible).
pub const MAX_LEVEL: usize = 15;

/// Read-only access to an HNSW graph's adjacency.
pub trait GraphLinks: Sync {
    /// Number of nodes.
    fn node_count(&self) -> usize;
    /// Entry point (a node on the top level), or `None` when empty.
    fn entry_point(&self) -> Option<u32>;
    /// Top level of the graph.
    fn max_level(&self) -> usize;
    /// Level of `node` (it is present on levels `0..=level`).
    fn level(&self, node: u32) -> usize;
    /// Neighbors of `node` on `level`. Empty if the node is not on that level.
    fn neighbors(&self, node: u32, level: usize) -> &[u32];
}

/// Mutable in-memory HNSW graph.
///
/// Layer 0 is one contiguous slot array: node `i` owns `m0 + 1` `u32` slots starting at
/// `i * (m0 + 1)`, the first holding the neighbor count. Visiting a node's neighbors touches one
/// contiguous run of memory. Upper layers hold few nodes (a fraction `1/M` per level), so each
/// node with `level > 0` owns a small vector of `level * (m + 1)` slots in the same format.
#[derive(Debug, Clone)]
pub struct HnswGraph {
    pub(super) params: HnswParams,
    pub(super) levels: Vec<u8>,
    pub(super) layer0: Vec<u32>,
    pub(super) upper: Vec<Vec<u32>>,
    pub(super) entry: Option<u32>,
    pub(super) max_level: usize,
}

impl HnswGraph {
    /// Empty graph.
    pub fn new(params: HnswParams) -> HnswGraph {
        HnswGraph {
            params,
            levels: Vec::new(),
            layer0: Vec::new(),
            upper: Vec::new(),
            entry: None,
            max_level: 0,
        }
    }

    /// Build parameters.
    pub fn params(&self) -> &HnswParams {
        &self.params
    }

    /// Per-node levels.
    pub fn levels(&self) -> &[u8] {
        &self.levels
    }

    /// Raw layer-0 slot array (`node_count * (m0 + 1)` values).
    pub fn layer0_slots(&self) -> &[u32] {
        &self.layer0
    }

    /// Raw upper-layer slots of `node` (`level * (m + 1)` values).
    pub fn upper_slots(&self, node: u32) -> &[u32] {
        &self.upper[node as usize]
    }

    /// Approximate heap memory of the adjacency in bytes.
    pub fn memory_bytes(&self) -> usize {
        self.layer0.capacity() * 4
            + self.levels.capacity()
            + self.upper.capacity() * size_of::<Vec<u32>>()
            + self.upper.iter().map(|u| u.capacity() * 4).sum::<usize>()
    }

    /// Reassembles a graph from its parts (used when loading a segment into memory).
    pub fn from_parts(
        params: HnswParams,
        levels: Vec<u8>,
        layer0: Vec<u32>,
        upper: Vec<Vec<u32>>,
        entry: Option<u32>,
    ) -> HnswGraph {
        let max_level = entry.map_or(0, |e| usize::from(levels[e as usize]));
        HnswGraph {
            params,
            levels,
            layer0,
            upper,
            entry,
            max_level,
        }
    }

    /// Appends a node with `level` and no links; returns its id.
    pub(super) fn add_node(&mut self, level: usize) -> u32 {
        let id = self.levels.len() as u32;
        self.levels.push(level as u8);
        self.layer0
            .resize(self.layer0.len() + self.params.m0 + 1, 0);
        self.upper.push(if level == 0 {
            Vec::new()
        } else {
            vec![0; level * (self.params.m + 1)]
        });
        id
    }

    fn slot_range(&self, node: u32, level: usize) -> (bool, usize) {
        if level == 0 {
            (true, node as usize * (self.params.m0 + 1))
        } else {
            (false, (level - 1) * (self.params.m + 1))
        }
    }

    /// Replaces the neighbor list of `node` on `level`.
    pub(super) fn set_neighbors(&mut self, node: u32, level: usize, ns: &[u32]) {
        let cap = self.params.cap(level);
        assert!(ns.len() <= cap, "neighbor list exceeds cap");
        let (l0, start) = self.slot_range(node, level);
        let slots = if l0 {
            &mut self.layer0[start..start + cap + 1]
        } else {
            &mut self.upper[node as usize][start..start + cap + 1]
        };
        slots[0] = ns.len() as u32;
        slots[1..=ns.len()].copy_from_slice(ns);
    }

    /// Checks every structural invariant; used by tests and `vexa verify`.
    pub fn check_invariants(&self) -> Result<(), InvariantViolation> {
        let n = self.levels.len();
        if self.layer0.len() != n * (self.params.m0 + 1) || self.upper.len() != n {
            return Err(InvariantViolation(
                "storage sizes do not match node count".into(),
            ));
        }
        for node in 0..n as u32 {
            if self.upper[node as usize].len() != self.level(node) * (self.params.m + 1) {
                return Err(InvariantViolation(format!(
                    "node {node}: upper storage does not match its level"
                )));
            }
        }
        check_links(self, self.params.m, self.params.m0)
    }

    /// Upper layers in CSR form: `offsets[i]..offsets[i + 1]` indexes node `i`'s slots in
    /// `slots` (`level * (m + 1)` values per node). Used by the segment writer.
    pub fn upper_csr(&self) -> (Vec<u32>, Vec<u32>) {
        let mut offsets = Vec::with_capacity(self.upper.len() + 1);
        let mut slots = Vec::new();
        offsets.push(0);
        for u in &self.upper {
            slots.extend_from_slice(u);
            offsets.push(u32::try_from(slots.len()).expect("upper layers exceed u32 slots"));
        }
        (offsets, slots)
    }
}

/// Checks the invariants of any [`GraphLinks`] with degree caps `m` (upper) and `m0` (layer 0):
/// entry point on the top level, degrees within caps, links in range, no self or duplicate
/// links, every neighbour present on that level.
pub fn check_links<G: GraphLinks + ?Sized>(
    g: &G,
    m: usize,
    m0: usize,
) -> Result<(), InvariantViolation> {
    let n = g.node_count();
    let bad = |s: String| Err(InvariantViolation(s));
    let cap = |level: usize| if level == 0 { m0 } else { m };
    match g.entry_point() {
        None if n > 0 => return bad("non-empty graph without entry point".into()),
        Some(e) if e as usize >= n => return bad(format!("entry point {e} out of range")),
        Some(e) => {
            let top = (0..n as u32).map(|i| g.level(i)).max().unwrap_or(0);
            if g.level(e) != top || top != g.max_level() {
                return bad("entry point is not on the top level".into());
            }
        }
        None => {}
    }
    let mut seen = std::collections::HashSet::new();
    for node in 0..n as u32 {
        let lvl = g.level(node);
        if lvl > MAX_LEVEL {
            return bad(format!("node {node} level {lvl} exceeds {MAX_LEVEL}"));
        }
        for level in 0..=lvl {
            let ns = g.neighbors(node, level);
            if ns.len() > cap(level) {
                return bad(format!(
                    "node {node} level {level}: degree {} > cap",
                    ns.len()
                ));
            }
            seen.clear();
            for &x in ns {
                if x as usize >= n {
                    return bad(format!(
                        "node {node} level {level}: link to {x} out of range"
                    ));
                }
                if x == node {
                    return bad(format!("node {node} level {level}: self link"));
                }
                if g.level(x) < level {
                    return bad(format!("node {node} level {level}: {x} is not on level"));
                }
                if !seen.insert(x) {
                    return bad(format!("node {node} level {level}: duplicate link {x}"));
                }
            }
        }
    }
    Ok(())
}

/// A broken structural invariant, with a description.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct InvariantViolation(pub String);

impl std::fmt::Display for InvariantViolation {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "HNSW invariant violated: {}", self.0)
    }
}

impl std::error::Error for InvariantViolation {}

impl GraphLinks for HnswGraph {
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
        let (l0, start) = self.slot_range(node, level);
        let slots = if l0 {
            &self.layer0[start..]
        } else {
            &self.upper[node as usize][start..]
        };
        let count = slots[0] as usize;
        &slots[1..=count]
    }
}
