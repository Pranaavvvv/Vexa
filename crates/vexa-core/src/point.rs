//! External point identifiers.

use std::fmt;

/// Maximum length of a string id in bytes.
pub const MAX_STR_ID_LEN: usize = 256;

/// The id a client uses for a point: an unsigned integer or a string.
#[derive(Debug, Clone, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub enum PointId {
    /// Numeric id.
    Num(u64),
    /// String id (1 to 256 bytes of UTF-8).
    Str(String),
}

impl PointId {
    /// Validates a string id's length.
    pub fn validate(&self) -> crate::Result<()> {
        match self {
            PointId::Num(_) => Ok(()),
            PointId::Str(s) if s.is_empty() || s.len() > MAX_STR_ID_LEN => {
                Err(crate::VexaError::InvalidArgument(format!(
                    "string id must be 1 to {MAX_STR_ID_LEN} bytes, got {}",
                    s.len()
                )))
            }
            PointId::Str(_) => Ok(()),
        }
    }
}

impl fmt::Display for PointId {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            PointId::Num(n) => write!(f, "{n}"),
            PointId::Str(s) => write!(f, "{s:?}"),
        }
    }
}

impl From<u64> for PointId {
    fn from(v: u64) -> Self {
        PointId::Num(v)
    }
}

impl From<&str> for PointId {
    fn from(v: &str) -> Self {
        PointId::Str(v.to_string())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn validation_and_display() {
        assert!(PointId::Num(3).validate().is_ok());
        assert!(PointId::from("a").validate().is_ok());
        assert!(PointId::from("").validate().is_err());
        assert!(PointId::Str("x".repeat(257)).validate().is_err());
        assert_eq!(PointId::Num(7).to_string(), "7");
        assert_eq!(PointId::from("k").to_string(), "\"k\"");
    }
}
