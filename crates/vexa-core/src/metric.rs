//! Distance metrics and the [`Distance`] evaluator used on every hot path.
//!
//! Internally every metric is a *distance*: smaller is closer. User-facing scores are derived
//! with [`Metric::score`].

use crate::error::{Result, VexaError};
use crate::simd::{self, Kernels};
use std::borrow::Cow;
use std::fmt;
use std::str::FromStr;

/// Similarity metric of a collection.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum Metric {
    /// Squared Euclidean distance.
    L2,
    /// Cosine distance `1 - cos(a, b)`, computed as `1 - dot` on vectors normalized at insert.
    Cosine,
    /// Negative inner product `-dot(a, b)` (maximum inner product search).
    Dot,
}

impl Metric {
    /// Stable on-disk code.
    pub fn code(self) -> u8 {
        match self {
            Metric::L2 => 1,
            Metric::Cosine => 2,
            Metric::Dot => 3,
        }
    }

    /// Inverse of [`Metric::code`].
    pub fn from_code(code: u8) -> Option<Metric> {
        match code {
            1 => Some(Metric::L2),
            2 => Some(Metric::Cosine),
            3 => Some(Metric::Dot),
            _ => None,
        }
    }

    /// Lower-case name used in APIs and config (`l2`, `cosine`, `dot`).
    pub fn as_str(self) -> &'static str {
        match self {
            Metric::L2 => "l2",
            Metric::Cosine => "cosine",
            Metric::Dot => "dot",
        }
    }

    /// Converts an internal distance into the user-facing score:
    /// squared L2 distance for `l2`, cosine similarity for `cosine`, inner product for `dot`.
    pub fn score(self, distance: f32) -> f32 {
        match self {
            Metric::L2 => distance,
            Metric::Cosine => 1.0 - distance,
            Metric::Dot => -distance,
        }
    }

    /// Validates `v` against `dim` and, for cosine, normalizes it in place.
    pub fn prepare_in_place(self, v: &mut [f32], dim: usize) -> Result<()> {
        validate(v, dim)?;
        if self == Metric::Cosine {
            normalize(v)?;
        }
        Ok(())
    }

    /// Validates `v` and returns it ready for distance computation (normalized copy for
    /// cosine, borrowed otherwise).
    pub fn prepare<'a>(self, v: &'a [f32], dim: usize) -> Result<Cow<'a, [f32]>> {
        validate(v, dim)?;
        if self == Metric::Cosine {
            let mut owned = v.to_vec();
            normalize(&mut owned)?;
            Ok(Cow::Owned(owned))
        } else {
            Ok(Cow::Borrowed(v))
        }
    }
}

impl fmt::Display for Metric {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

impl FromStr for Metric {
    type Err = VexaError;
    fn from_str(s: &str) -> Result<Metric> {
        match s.to_ascii_lowercase().as_str() {
            "l2" | "euclid" | "euclidean" => Ok(Metric::L2),
            "cosine" | "cos" => Ok(Metric::Cosine),
            "dot" | "ip" | "inner_product" => Ok(Metric::Dot),
            other => Err(VexaError::InvalidArgument(format!(
                "unknown metric '{other}'"
            ))),
        }
    }
}

/// Checks the dimension and that every component is finite.
pub fn validate(v: &[f32], dim: usize) -> Result<()> {
    if v.len() != dim {
        return Err(VexaError::DimensionMismatch {
            expected: dim,
            got: v.len(),
        });
    }
    if let Some(index) = v.iter().position(|x| !x.is_finite()) {
        return Err(VexaError::NonFinite { index });
    }
    Ok(())
}

/// Normalizes `v` to unit length. The norm is accumulated in `f64` so that very large or very
/// small components do not overflow or underflow.
pub fn normalize(v: &mut [f32]) -> Result<()> {
    let norm = v
        .iter()
        .map(|&x| f64::from(x) * f64::from(x))
        .sum::<f64>()
        .sqrt();
    if norm == 0.0 || !norm.is_finite() {
        return Err(VexaError::ZeroVector);
    }
    for x in v.iter_mut() {
        *x = (f64::from(*x) / norm) as f32;
    }
    Ok(())
}

/// A metric bound to a kernel set: the function every index calls to compare two vectors.
#[derive(Clone, Copy)]
pub struct Distance {
    metric: Metric,
    kernels: &'static Kernels,
}

impl Distance {
    /// Uses the best kernels detected on this CPU.
    pub fn new(metric: Metric) -> Distance {
        Distance {
            metric,
            kernels: simd::best(),
        }
    }

    /// Uses an explicit kernel set (benchmarks, differential tests).
    pub fn with_kernels(metric: Metric, kernels: &'static Kernels) -> Distance {
        Distance { metric, kernels }
    }

    /// The metric.
    pub fn metric(&self) -> Metric {
        self.metric
    }

    /// The kernel set in use.
    pub fn kernels(&self) -> &'static Kernels {
        self.kernels
    }

    /// Distance between two prepared vectors of equal length (smaller is closer).
    #[inline(always)]
    pub fn eval(&self, a: &[f32], b: &[f32]) -> f32 {
        match self.metric {
            Metric::L2 => (self.kernels.l2_sq)(a, b),
            Metric::Dot => -(self.kernels.dot)(a, b),
            Metric::Cosine => 1.0 - (self.kernels.dot)(a, b),
        }
    }
}

impl fmt::Debug for Distance {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("Distance")
            .field("metric", &self.metric)
            .field("kernels", &self.kernels.name)
            .finish()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn metric_codes_and_names_round_trip() {
        for m in [Metric::L2, Metric::Cosine, Metric::Dot] {
            assert_eq!(Metric::from_code(m.code()), Some(m));
            assert_eq!(m.as_str().parse::<Metric>().unwrap(), m);
        }
        assert!(Metric::from_code(0).is_none());
        assert!("manhattan".parse::<Metric>().is_err());
    }

    #[test]
    fn validation_rejects_bad_vectors() {
        assert_eq!(
            validate(&[1.0, 2.0], 3),
            Err(VexaError::DimensionMismatch {
                expected: 3,
                got: 2
            })
        );
        assert_eq!(
            validate(&[1.0, f32::NAN], 2),
            Err(VexaError::NonFinite { index: 1 })
        );
        assert_eq!(
            validate(&[f32::INFINITY], 1),
            Err(VexaError::NonFinite { index: 0 })
        );
        assert_eq!(
            Metric::Cosine.prepare(&[0.0, 0.0], 2),
            Err(VexaError::ZeroVector)
        );
    }

    #[test]
    fn cosine_is_scale_invariant() {
        let d = Distance::new(Metric::Cosine);
        let a = Metric::Cosine.prepare(&[1.0, 2.0, 3.0], 3).unwrap();
        let b = Metric::Cosine.prepare(&[10.0, 20.0, 30.0], 3).unwrap();
        assert!(d.eval(&a, &b).abs() < 1e-6);
        let c = Metric::Cosine.prepare(&[-1.0, -2.0, -3.0], 3).unwrap();
        assert!((d.eval(&a, &c) - 2.0).abs() < 1e-6);
        assert!((Metric::Cosine.score(d.eval(&a, &b)) - 1.0).abs() < 1e-6);
    }

    #[test]
    fn normalize_handles_extreme_magnitudes() {
        let mut v = vec![3e30_f32, 4e30];
        normalize(&mut v).unwrap();
        assert!((v[0] - 0.6).abs() < 1e-6 && (v[1] - 0.8).abs() < 1e-6);
        let mut tiny = vec![3e-40_f32, 4e-40];
        normalize(&mut tiny).unwrap();
        assert!((tiny[0] - 0.6).abs() < 1e-3);
    }

    #[test]
    fn l2_and_dot_distances() {
        let l2 = Distance::new(Metric::L2);
        assert!((l2.eval(&[0.0, 0.0], &[3.0, 4.0]) - 25.0).abs() < 1e-6);
        let dot = Distance::new(Metric::Dot);
        assert!((dot.eval(&[1.0, 2.0], &[3.0, 4.0]) + 11.0).abs() < 1e-6);
        assert!((Metric::Dot.score(dot.eval(&[1.0, 2.0], &[3.0, 4.0])) - 11.0).abs() < 1e-6);
    }
}
