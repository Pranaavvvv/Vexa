/// Build parameters. Search-time `ef` is passed per query.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct HnswParams {
    /// Neighbors selected per node on insert, and the degree cap on layers above 0.
    pub m: usize,
    /// Degree cap on layer 0 (default `2 * m`).
    pub m0: usize,
    /// Beam width while inserting.
    pub ef_construction: usize,
    /// Seed for level assignment and insertion order.
    pub seed: u64,
    /// Insert rows in a seeded random order instead of id order (guards against sorted input).
    pub shuffle_insert: bool,
    /// Heuristic option: also consider the candidates' neighbors (paper's `extendCandidates`).
    pub extend_candidates: bool,
    /// Heuristic option: fill up to `M` from pruned candidates (paper's `keepPrunedConnections`).
    pub keep_pruned: bool,
}

impl Default for HnswParams {
    fn default() -> Self {
        HnswParams::with_m(16)
    }
}

impl HnswParams {
    /// Defaults with a given `M`.
    pub fn with_m(m: usize) -> HnswParams {
        HnswParams {
            m,
            m0: 2 * m,
            ef_construction: 200,
            seed: 0x005E_ED0F_4E5A,
            shuffle_insert: true,
            extend_candidates: false,
            keep_pruned: false,
        }
    }

    /// Level multiplier `mL = 1 / ln(M)`.
    pub fn level_multiplier(&self) -> f64 {
        1.0 / (self.m.max(2) as f64).ln()
    }

    /// Degree cap at `level`.
    #[inline]
    pub fn cap(&self, level: usize) -> usize {
        if level == 0 { self.m0 } else { self.m }
    }

    /// Checks the parameters are usable.
    pub fn validate(&self) -> Result<(), String> {
        if !(2..=256).contains(&self.m) {
            return Err(format!("m must be in 2..=256, got {}", self.m));
        }
        if self.m0 < self.m || self.m0 > 1024 {
            return Err(format!("m0 must be in m..=1024, got {}", self.m0));
        }
        if self.ef_construction < self.m || self.ef_construction > 10_000 {
            return Err(format!(
                "ef_construction must be in m..=10000, got {}",
                self.ef_construction
            ));
        }
        Ok(())
    }
}
