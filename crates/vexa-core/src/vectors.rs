//! Row storage with every row starting on a 64-byte boundary.
//!
//! Rows are padded to a multiple of 16 `f32` (64 bytes), so a row never straddles more cache
//! lines than necessary and SIMD loads of a row start aligned. The same layout is used on disk
//! (`vectors.f32`, docs/FORMAT.md), which is what lets sealed segments be searched zero-copy.

use crate::error::{Result, VexaError};

/// Number of `f32` per 64-byte line.
pub const LINE_FLOATS: usize = 16;

/// Row stride in floats for a dimension: `dim` rounded up to a multiple of 16.
#[inline]
pub fn padded_dim(dim: usize) -> usize {
    dim.div_ceil(LINE_FLOATS) * LINE_FLOATS
}

/// Read access to a set of equally sized rows addressed by dense `u32` ids.
///
/// Implemented by in-memory storage here and by memory-mapped segment files in `vexa-storage`,
/// so the indexes are written once against this trait.
pub trait VectorView: Sync {
    /// Logical dimension.
    fn dim(&self) -> usize;
    /// Number of rows.
    fn len(&self) -> usize;
    /// True when there are no rows.
    fn is_empty(&self) -> bool {
        self.len() == 0
    }
    /// Row `id`, exactly `dim` floats. Panics if `id` is out of range.
    fn row(&self, id: u32) -> &[f32];
}

/// Borrowed rows in the aligned layout (for example a section of a memory-mapped segment).
#[derive(Debug, Clone, Copy)]
pub struct RowsRef<'a> {
    data: &'a [f32],
    dim: usize,
    stride: usize,
    len: usize,
}

impl<'a> RowsRef<'a> {
    /// Wraps `len` rows of `stride` floats, of which the first `dim` are used.
    pub fn new(data: &'a [f32], dim: usize, stride: usize, len: usize) -> Result<RowsRef<'a>> {
        if dim == 0 || stride < dim || stride.checked_mul(len) != Some(data.len()) {
            return Err(VexaError::InvalidArgument(format!(
                "{} floats do not hold {len} rows of stride {stride} (dim {dim})",
                data.len()
            )));
        }
        Ok(RowsRef {
            data,
            dim,
            stride,
            len,
        })
    }

    /// Row stride in floats.
    pub fn stride(&self) -> usize {
        self.stride
    }

    /// All rows including padding.
    pub fn as_padded_slice(&self) -> &'a [f32] {
        self.data
    }

    /// Row `id` with the lifetime of the underlying data.
    #[inline]
    pub fn get(&self, id: u32) -> &'a [f32] {
        let start = id as usize * self.stride;
        &self.data[start..start + self.dim]
    }
}

impl VectorView for RowsRef<'_> {
    fn dim(&self) -> usize {
        self.dim
    }
    fn len(&self) -> usize {
        self.len
    }
    #[inline]
    fn row(&self, id: u32) -> &[f32] {
        self.get(id)
    }
}

#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
#[repr(C, align(64))]
struct Line([f32; LINE_FLOATS]);

/// Growable in-memory rows, 64-byte aligned, zero padded.
#[derive(Clone)]
pub struct AlignedVectors {
    dim: usize,
    stride: usize,
    len: usize,
    lines: Vec<Line>,
}

impl AlignedVectors {
    /// Empty storage for `dim`-dimensional rows. `dim` must be at least 1.
    pub fn new(dim: usize) -> AlignedVectors {
        AlignedVectors::with_capacity(dim, 0)
    }

    /// Empty storage with room for `n` rows.
    pub fn with_capacity(dim: usize, n: usize) -> AlignedVectors {
        assert!(dim > 0, "dimension must be positive");
        let stride = padded_dim(dim);
        AlignedVectors {
            dim,
            stride,
            len: 0,
            lines: Vec::with_capacity(n * stride / LINE_FLOATS),
        }
    }

    /// Builds storage from row-major data of `dim` floats per row.
    pub fn from_rows(dim: usize, data: &[f32]) -> Result<AlignedVectors> {
        if dim == 0 || !data.len().is_multiple_of(dim) {
            return Err(VexaError::InvalidArgument(format!(
                "{} floats is not a whole number of {dim}-dimensional rows",
                data.len()
            )));
        }
        let mut v = AlignedVectors::with_capacity(dim, data.len() / dim);
        for row in data.chunks_exact(dim) {
            v.push(row)?;
        }
        Ok(v)
    }

    /// Row stride in floats (multiple of 16).
    pub fn stride(&self) -> usize {
        self.stride
    }

    /// Appends a row and returns its id.
    pub fn push(&mut self, row: &[f32]) -> Result<u32> {
        if row.len() != self.dim {
            return Err(VexaError::DimensionMismatch {
                expected: self.dim,
                got: row.len(),
            });
        }
        let id = u32::try_from(self.len)
            .map_err(|_| VexaError::InvalidArgument("more than u32::MAX rows".into()))?;
        let start = self.lines.len();
        self.lines
            .resize(start + self.stride / LINE_FLOATS, Line([0.0; LINE_FLOATS]));
        let floats: &mut [f32] = bytemuck::cast_slice_mut(&mut self.lines[start..]);
        floats[..self.dim].copy_from_slice(row);
        self.len += 1;
        Ok(id)
    }

    /// All rows including padding, as one slice of `len * stride` floats.
    pub fn as_padded_slice(&self) -> &[f32] {
        bytemuck::cast_slice(&self.lines)
    }

    /// Borrowed view of the rows.
    pub fn as_rows_ref(&self) -> RowsRef<'_> {
        RowsRef {
            data: self.as_padded_slice(),
            dim: self.dim,
            stride: self.stride,
            len: self.len,
        }
    }

    /// Bytes of heap memory used by the rows.
    pub fn memory_bytes(&self) -> usize {
        self.lines.capacity() * size_of::<Line>()
    }
}

impl VectorView for AlignedVectors {
    fn dim(&self) -> usize {
        self.dim
    }
    fn len(&self) -> usize {
        self.len
    }
    #[inline]
    fn row(&self, id: u32) -> &[f32] {
        let start = id as usize * self.stride;
        &self.as_padded_slice()[start..start + self.dim]
    }
}

impl std::fmt::Debug for AlignedVectors {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("AlignedVectors")
            .field("dim", &self.dim)
            .field("stride", &self.stride)
            .field("len", &self.len)
            .finish()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn rows_are_64_byte_aligned_and_round_trip() {
        for dim in [1, 15, 16, 17, 100, 128, 129] {
            let data: Vec<f32> = (0..dim * 5).map(|i| i as f32).collect();
            let v = AlignedVectors::from_rows(dim, &data).unwrap();
            assert_eq!(v.len(), 5);
            assert_eq!(v.stride() % 16, 0);
            for i in 0..5u32 {
                let r = v.row(i);
                assert_eq!(r, &data[i as usize * dim..(i as usize + 1) * dim]);
                assert_eq!(
                    r.as_ptr() as usize % 64,
                    0,
                    "row {i} of dim {dim} misaligned"
                );
            }
            // padding is zero
            let all = v.as_padded_slice();
            assert!(all[dim..v.stride()].iter().all(|&x| x.to_bits() == 0));
        }
    }

    #[test]
    fn rows_ref_matches_owner() {
        let v = AlignedVectors::from_rows(3, &[1.0, 2.0, 3.0, 4.0, 5.0, 6.0]).unwrap();
        let r = v.as_rows_ref();
        assert_eq!(r.len(), 2);
        assert_eq!(r.row(1), v.row(1));
        assert!(RowsRef::new(v.as_padded_slice(), 3, 16, 3).is_err());
        assert!(RowsRef::new(v.as_padded_slice(), 17, 16, 2).is_err());
        assert!(RowsRef::new(v.as_padded_slice(), 3, 16, 2).is_ok());
    }

    #[test]
    fn dimension_checks() {
        let mut v = AlignedVectors::new(3);
        assert!(v.push(&[1.0, 2.0]).is_err());
        assert!(AlignedVectors::from_rows(3, &[1.0; 7]).is_err());
        assert_eq!(v.push(&[1.0, 2.0, 3.0]).unwrap(), 0);
        assert_eq!(v.push(&[4.0, 5.0, 6.0]).unwrap(), 1);
    }
}
