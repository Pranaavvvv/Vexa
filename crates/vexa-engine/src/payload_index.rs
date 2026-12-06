//! Payload indexes: per segment, per indexed field, the rows matching a value or range.
//!
//! Indexes answer filters exactly or not at all, with the evaluator's semantics (any array
//! element matches, numbers as `f64`, `!=` is `NOT =`): a keyword index answers string equality
//! and string ranges, a numeric index number equality and ranges, a bool index boolean
//! equality; every index answers `EXISTS`. A filter whose parts are not all answerable yields a
//! superset (an `AND` with some indexed children) or nothing.

use crate::filter::{CmpOp, Filter, Scalar, elements, lookup, present};
use crate::rowset::RowSet;
use serde_json::Value;
use std::collections::{BTreeMap, HashMap};
use std::fmt;
use std::ops::Bound;
use std::str::FromStr;

/// What an index holds.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum IndexKind {
    /// Strings: equality, `IN`, ranges.
    Keyword,
    /// Numbers: equality, `IN`, ranges.
    Numeric,
    /// Booleans: equality.
    Bool,
}

impl IndexKind {
    /// Stable code for files.
    pub fn code(self) -> u8 {
        match self {
            IndexKind::Keyword => 1,
            IndexKind::Numeric => 2,
            IndexKind::Bool => 3,
        }
    }

    /// From a code.
    pub fn from_code(c: u8) -> Option<IndexKind> {
        Some(match c {
            1 => IndexKind::Keyword,
            2 => IndexKind::Numeric,
            3 => IndexKind::Bool,
            _ => return None,
        })
    }

    /// Name.
    pub fn as_str(self) -> &'static str {
        match self {
            IndexKind::Keyword => "keyword",
            IndexKind::Numeric => "numeric",
            IndexKind::Bool => "bool",
        }
    }
}

impl fmt::Display for IndexKind {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

impl FromStr for IndexKind {
    type Err = String;
    fn from_str(s: &str) -> Result<IndexKind, String> {
        match s {
            "keyword" => Ok(IndexKind::Keyword),
            "numeric" => Ok(IndexKind::Numeric),
            "bool" => Ok(IndexKind::Bool),
            _ => Err(format!("unknown index kind '{s}' (keyword, numeric, bool)")),
        }
    }
}

#[derive(Debug, Clone)]
enum Data {
    Keyword(BTreeMap<String, Vec<u32>>),
    /// Sorted by value (total order).
    Numeric(Vec<(f64, u32)>),
    Bool {
        t: RowSet,
        f: RowSet,
    },
}

/// One field's index over one segment.
#[derive(Debug, Clone)]
pub struct FieldIndex {
    kind: IndexKind,
    present: RowSet,
    data: Data,
}

impl FieldIndex {
    fn new(kind: IndexKind, rows: usize) -> FieldIndex {
        FieldIndex {
            kind,
            present: RowSet::empty(rows),
            data: match kind {
                IndexKind::Keyword => Data::Keyword(BTreeMap::new()),
                IndexKind::Numeric => Data::Numeric(Vec::new()),
                IndexKind::Bool => Data::Bool {
                    t: RowSet::empty(rows),
                    f: RowSet::empty(rows),
                },
            },
        }
    }

    fn add(&mut self, row: u32, v: Option<&Value>) {
        if !present(v) {
            return;
        }
        let v = v.expect("present");
        self.present.insert(row);
        for e in elements(v) {
            match (&mut self.data, e) {
                (Data::Keyword(m), Value::String(s)) => {
                    let rows = m.entry(s.clone()).or_default();
                    if rows.last() != Some(&row) {
                        rows.push(row);
                    }
                }
                (Data::Numeric(n), Value::Number(x)) => {
                    if let Some(x) = x.as_f64() {
                        n.push((x, row));
                    }
                }
                (Data::Bool { t, .. }, Value::Bool(true)) => t.insert(row),
                (Data::Bool { f, .. }, Value::Bool(false)) => f.insert(row),
                _ => {}
            }
        }
    }

    fn finish(&mut self) {
        if let Data::Numeric(n) = &mut self.data {
            n.sort_by(|a, b| a.0.total_cmp(&b.0).then(a.1.cmp(&b.1)));
        }
    }

    fn rows(&self) -> usize {
        self.present.rows()
    }

    fn set_of(&self, rows: impl Iterator<Item = u32>) -> RowSet {
        let mut s = RowSet::empty(self.rows());
        rows.for_each(|r| s.insert(r));
        s
    }

    /// Rows where some element equals `v`, if this index can tell.
    fn eq(&self, v: &Scalar) -> Option<RowSet> {
        match (&self.data, v) {
            (Data::Keyword(m), Scalar::Str(s)) => {
                Some(self.set_of(m.get(s).into_iter().flatten().copied()))
            }
            (Data::Numeric(n), Scalar::Num(x)) => {
                let lo = n.partition_point(|(v, _)| v < x);
                let hi = n.partition_point(|(v, _)| v <= x);
                Some(self.set_of(n[lo..hi].iter().map(|&(_, r)| r)))
            }
            (Data::Bool { t, .. }, Scalar::Bool(true)) => Some(t.clone()),
            (Data::Bool { f, .. }, Scalar::Bool(false)) => Some(f.clone()),
            _ => None,
        }
    }

    /// Rows where some element compares `op` to `v` (ordering operators).
    fn range(&self, op: CmpOp, v: &Scalar) -> Option<RowSet> {
        match (&self.data, v) {
            (Data::Keyword(m), Scalar::Str(s)) => {
                let s = s.as_str();
                let (lo, hi): (Bound<&str>, Bound<&str>) = match op {
                    CmpOp::Lt => (Bound::Unbounded, Bound::Excluded(s)),
                    CmpOp::Le => (Bound::Unbounded, Bound::Included(s)),
                    CmpOp::Gt => (Bound::Excluded(s), Bound::Unbounded),
                    CmpOp::Ge => (Bound::Included(s), Bound::Unbounded),
                    CmpOp::Eq | CmpOp::Ne => return None,
                };
                Some(
                    self.set_of(
                        m.range::<str, _>((lo, hi))
                            .flat_map(|(_, rows)| rows.iter().copied()),
                    ),
                )
            }
            (Data::Numeric(n), Scalar::Num(x)) => {
                let below = n.partition_point(|(v, _)| v < x);
                let upto = n.partition_point(|(v, _)| v <= x);
                let slice = match op {
                    CmpOp::Lt => &n[..below],
                    CmpOp::Le => &n[..upto],
                    CmpOp::Gt => &n[upto..],
                    CmpOp::Ge => &n[below..],
                    CmpOp::Eq | CmpOp::Ne => return None,
                };
                Some(self.set_of(slice.iter().map(|&(_, r)| r)))
            }
            _ => None,
        }
    }

    /// Approximate memory use in bytes.
    fn memory_bytes(&self) -> usize {
        let set = self.rows().div_ceil(8);
        set + match &self.data {
            Data::Keyword(m) => m.iter().map(|(k, v)| k.len() + 4 * v.len() + 48).sum(),
            Data::Numeric(n) => n.len() * 16,
            Data::Bool { .. } => 2 * set,
        }
    }
}

/// All field indexes of one segment.
#[derive(Debug, Clone, Default)]
pub struct PayloadIndex {
    rows: usize,
    fields: HashMap<String, FieldIndex>,
}

/// A candidate row set and whether it is exact (`false`: a superset to be checked).
pub type Candidates = (RowSet, bool);

impl PayloadIndex {
    /// Builds indexes for `specs` over `rows` rows, reading each row's payload once.
    pub fn build(
        rows: usize,
        specs: &[(String, IndexKind)],
        mut payload: impl FnMut(u32) -> Option<Value>,
    ) -> PayloadIndex {
        let mut fields: HashMap<String, FieldIndex> = specs
            .iter()
            .map(|(f, k)| (f.clone(), FieldIndex::new(*k, rows)))
            .collect();
        if !fields.is_empty() {
            for r in 0..rows as u32 {
                let p = payload(r);
                for (name, idx) in &mut fields {
                    idx.add(r, p.as_ref().and_then(|p| lookup(p, name)));
                }
            }
        }
        fields.values_mut().for_each(FieldIndex::finish);
        PayloadIndex { rows, fields }
    }

    /// Adds one field's index.
    pub fn add_field(
        &mut self,
        field: &str,
        kind: IndexKind,
        payload: impl FnMut(u32) -> Option<Value>,
    ) {
        let one = PayloadIndex::build(self.rows, &[(field.to_owned(), kind)], payload);
        self.fields.extend(one.fields);
    }

    /// Index kind of a field, if indexed.
    pub fn kind(&self, field: &str) -> Option<IndexKind> {
        self.fields.get(field).map(|f| f.kind)
    }

    /// Approximate memory use in bytes.
    pub fn memory_bytes(&self) -> usize {
        self.fields.values().map(FieldIndex::memory_bytes).sum()
    }

    /// Rows that may match `f` (see [`Candidates`]), or `None` if no index helps.
    pub fn candidates(&self, f: &Filter) -> Option<Candidates> {
        match f {
            Filter::Cmp { field, op, value } => {
                let idx = self.fields.get(field)?;
                match op {
                    CmpOp::Eq => idx.eq(value).map(|s| (s, true)),
                    CmpOp::Ne => idx.eq(value).map(|mut s| {
                        s.not();
                        (s, true)
                    }),
                    _ => idx.range(*op, value).map(|s| (s, true)),
                }
            }
            Filter::In { field, values } => {
                let idx = self.fields.get(field)?;
                let mut out = RowSet::empty(self.rows);
                for v in values {
                    out.or(&idx.eq(v)?);
                }
                Some((out, true))
            }
            Filter::Exists { field } => self.fields.get(field).map(|i| (i.present.clone(), true)),
            Filter::Not(inner) => match self.candidates(inner)? {
                (mut s, true) => {
                    s.not();
                    Some((s, true))
                }
                (_, false) => None,
            },
            Filter::And(fs) => {
                let mut acc: Option<RowSet> = None;
                let mut exact = true;
                for c in fs {
                    match self.candidates(c) {
                        Some((s, e)) => {
                            exact &= e;
                            match &mut acc {
                                None => acc = Some(s),
                                Some(a) => a.and(&s),
                            }
                        }
                        None => exact = false,
                    }
                }
                acc.map(|a| (a, exact))
            }
            Filter::Or(fs) => {
                let mut acc = RowSet::empty(self.rows);
                let mut exact = true;
                for c in fs {
                    let (s, e) = self.candidates(c)?;
                    exact &= e;
                    acc.or(&s);
                }
                Some((acc, exact))
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::filter::tests::{arb_filter, arb_payload};
    use proptest::prelude::*;

    fn all_specs() -> Vec<(String, IndexKind)> {
        vec![
            ("a".into(), IndexKind::Keyword),
            ("b".into(), IndexKind::Numeric),
            ("tags".into(), IndexKind::Keyword),
            ("m.x".into(), IndexKind::Bool),
        ]
    }

    proptest! {
        #![proptest_config(ProptestConfig::with_cases(256))]

        /// Index answers agree with the evaluator: exact answers equal the matching rows,
        /// inexact answers contain them.
        #[test]
        fn candidates_agree_with_evaluation(
            docs in prop::collection::vec(arb_payload(), 0..40),
            f in arb_filter(),
            mask in 0u8..16,
        ) {
            let specs: Vec<_> = all_specs()
                .into_iter()
                .enumerate()
                .filter(|(i, _)| mask >> i & 1 == 1)
                .map(|(_, s)| s)
                .collect();
            let idx = PayloadIndex::build(docs.len(), &specs, |r| docs[r as usize].clone());
            let truth: Vec<u32> = (0..docs.len() as u32)
                .filter(|&r| f.matches(docs[r as usize].as_ref()))
                .collect();
            if let Some((set, exact)) = idx.candidates(&f) {
                let got: Vec<u32> = set.iter().collect();
                if exact {
                    prop_assert_eq!(got, truth, "filter {}", f);
                } else {
                    for r in &truth {
                        prop_assert!(set.contains(*r), "superset misses row {} for {}", r, f);
                    }
                }
            }
        }
    }

    #[test]
    fn kinds_parse() {
        for k in [IndexKind::Keyword, IndexKind::Numeric, IndexKind::Bool] {
            assert_eq!(k.as_str().parse::<IndexKind>().unwrap(), k);
            assert_eq!(IndexKind::from_code(k.code()), Some(k));
        }
        assert!("text".parse::<IndexKind>().is_err());
    }
}
