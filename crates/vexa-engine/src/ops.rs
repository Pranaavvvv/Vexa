//! Write-ahead log operations and their encoding.

use crate::options::CollectionConfig;
use crate::payload_index::IndexKind;
use crate::segment::{decode_point_id, encode_point_id};
use vexa_core::PointId;
use vexa_storage::codec::{DecodeError, Decoder, Encoder};

/// Operation codes stored in WAL records.
pub mod code {
    /// Create a collection.
    pub const CREATE: u8 = 1;
    /// Drop a collection.
    pub const DROP: u8 = 2;
    /// Upsert a batch of points.
    pub const UPSERT: u8 = 3;
    /// Delete a batch of ids.
    pub const DELETE: u8 = 4;
    /// Create a payload index.
    pub const CREATE_INDEX: u8 = 5;
}

/// A point after validation: the vector is prepared for the metric (normalized for cosine) and
/// the payload is serialized JSON.
#[derive(Debug, Clone, PartialEq)]
pub struct PreparedPoint {
    /// External id.
    pub id: PointId,
    /// Prepared vector.
    pub vector: Vec<f32>,
    /// Serialized JSON object, if any.
    pub payload: Option<Vec<u8>>,
}

/// One logged operation. Each is applied atomically: a batch is all or nothing.
#[derive(Debug, Clone, PartialEq)]
pub enum Op {
    /// Create a collection.
    Create {
        /// Collection id (never reused).
        id: u64,
        /// Name.
        name: String,
        /// Configuration.
        config: CollectionConfig,
    },
    /// Drop a collection.
    Drop {
        /// Collection id.
        id: u64,
    },
    /// Insert or replace points.
    Upsert {
        /// Collection id.
        collection: u64,
        /// Points, applied in order (a later duplicate id wins).
        points: Vec<PreparedPoint>,
    },
    /// Delete points (missing ids are ignored).
    Delete {
        /// Collection id.
        collection: u64,
        /// Ids.
        ids: Vec<PointId>,
    },
    /// Index a payload field.
    CreateIndex {
        /// Collection id.
        collection: u64,
        /// Field path.
        field: String,
        /// Index kind.
        kind: IndexKind,
    },
}

fn de(e: DecodeError) -> String {
    e.0
}

impl Op {
    /// The record's op code.
    pub fn code(&self) -> u8 {
        match self {
            Op::Create { .. } => code::CREATE,
            Op::Drop { .. } => code::DROP,
            Op::Upsert { .. } => code::UPSERT,
            Op::Delete { .. } => code::DELETE,
            Op::CreateIndex { .. } => code::CREATE_INDEX,
        }
    }

    /// True for ops recorded in the manifest's catalog (create, drop, create index).
    pub fn is_catalog(&self) -> bool {
        matches!(
            self,
            Op::Create { .. } | Op::Drop { .. } | Op::CreateIndex { .. }
        )
    }

    /// Encodes the record payload.
    pub fn encode(&self) -> Vec<u8> {
        let mut e = Encoder::new();
        match self {
            Op::Create { id, name, config } => {
                e.u64(*id).str(name);
                config.encode(&mut e);
            }
            Op::Drop { id } => {
                e.u64(*id);
            }
            Op::Upsert { collection, points } => {
                let dim = points.first().map_or(0, |p| p.vector.len());
                e.u64(*collection).u32(dim as u32).u32(points.len() as u32);
                for p in points {
                    debug_assert_eq!(p.vector.len(), dim);
                    encode_point_id(&mut e, &p.id);
                    for &x in &p.vector {
                        e.f32(x);
                    }
                    match &p.payload {
                        None => {
                            e.u8(0);
                        }
                        Some(b) => {
                            e.u8(1).len_bytes(b);
                        }
                    }
                }
            }
            Op::Delete { collection, ids } => {
                e.u64(*collection).u32(ids.len() as u32);
                for id in ids {
                    encode_point_id(&mut e, id);
                }
            }
            Op::CreateIndex {
                collection,
                field,
                kind,
            } => {
                e.u64(*collection).str(field).u8(kind.code());
            }
        }
        e.finish()
    }

    /// Decodes a record payload.
    pub fn decode(op: u8, payload: &[u8]) -> Result<Op, String> {
        let mut d = Decoder::new(payload);
        let out = match op {
            code::CREATE => {
                let id = d.u64().map_err(de)?;
                let name = d.str(crate::options::MAX_NAME_LEN).map_err(de)?.to_owned();
                let config = CollectionConfig::decode(&mut d)?;
                Op::Create { id, name, config }
            }
            code::DROP => Op::Drop {
                id: d.u64().map_err(de)?,
            },
            code::UPSERT => {
                let collection = d.u64().map_err(de)?;
                let dim = d.u32().map_err(de)? as usize;
                let n = d.u32().map_err(de)? as usize;
                if dim > crate::options::MAX_DIM || n > crate::options::MAX_BATCH {
                    return Err(format!("upsert of {n} x {dim} exceeds limits"));
                }
                let mut points = Vec::with_capacity(n);
                for _ in 0..n {
                    let id = decode_point_id(&mut d)?;
                    let vector = (0..dim)
                        .map(|_| d.f32())
                        .collect::<Result<Vec<f32>, _>>()
                        .map_err(de)?;
                    let payload = match d.u8().map_err(de)? {
                        0 => None,
                        1 => Some(
                            d.len_bytes(crate::options::MAX_PAYLOAD_BYTES)
                                .map_err(de)?
                                .to_vec(),
                        ),
                        t => return Err(format!("bad payload tag {t}")),
                    };
                    points.push(PreparedPoint {
                        id,
                        vector,
                        payload,
                    });
                }
                Op::Upsert { collection, points }
            }
            code::DELETE => {
                let collection = d.u64().map_err(de)?;
                let n = d.u32().map_err(de)? as usize;
                if n > crate::options::MAX_BATCH {
                    return Err(format!("delete of {n} ids exceeds limits"));
                }
                let ids = (0..n)
                    .map(|_| decode_point_id(&mut d))
                    .collect::<Result<Vec<_>, _>>()?;
                Op::Delete { collection, ids }
            }
            code::CREATE_INDEX => {
                let collection = d.u64().map_err(de)?;
                let field = d.str(crate::filter::MAX_FIELD_LEN).map_err(de)?.to_owned();
                let k = d.u8().map_err(de)?;
                let kind = IndexKind::from_code(k).ok_or(format!("unknown index kind {k}"))?;
                if !crate::filter::valid_field(&field) {
                    return Err(format!("invalid index field {field:?}"));
                }
                Op::CreateIndex {
                    collection,
                    field,
                    kind,
                }
            }
            other => return Err(format!("unknown op code {other}")),
        };
        d.finish().map_err(de)?;
        Ok(out)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use vexa_core::Metric;

    #[test]
    fn round_trip_every_op() {
        let ops = vec![
            Op::Create {
                id: 7,
                name: "docs".into(),
                config: CollectionConfig::new(3, Metric::Cosine),
            },
            Op::Drop { id: 7 },
            Op::Upsert {
                collection: 7,
                points: vec![
                    PreparedPoint {
                        id: PointId::Num(1),
                        vector: vec![1.0, -2.0, 0.5],
                        payload: Some(br#"{"a":1}"#.to_vec()),
                    },
                    PreparedPoint {
                        id: PointId::Str("x".into()),
                        vector: vec![0.0, 0.0, 1.0],
                        payload: None,
                    },
                ],
            },
            Op::Delete {
                collection: 7,
                ids: vec![PointId::Num(1), PointId::Str("x".into())],
            },
            Op::CreateIndex {
                collection: 7,
                field: "meta.lang".into(),
                kind: IndexKind::Keyword,
            },
        ];
        for op in ops {
            let b = op.encode();
            assert_eq!(Op::decode(op.code(), &b).unwrap(), op);
            // every strict prefix fails to decode, and so does a trailing byte
            for cut in 0..b.len() {
                assert!(Op::decode(op.code(), &b[..cut]).is_err(), "prefix {cut}");
            }
            let mut long = b.clone();
            long.push(0);
            assert!(Op::decode(op.code(), &long).is_err());
        }
        assert!(Op::decode(99, &[]).is_err());
    }
}
