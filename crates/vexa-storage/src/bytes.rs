//! Read-only byte regions with 64-byte alignment: a memory map of a real file, or an aligned
//! in-memory buffer (simulated filesystem, tests). Sections are cast to `&[f32]` / `&[u32]` with
//! `bytemuck`, which checks alignment and length, so no unsafe code is needed here.

use std::sync::Arc;

#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
#[repr(C, align(64))]
struct Line([u8; 64]);

/// An owned byte buffer whose start is 64-byte aligned.
#[derive(Clone)]
pub struct AlignedBytes {
    lines: Vec<Line>,
    len: usize,
}

impl AlignedBytes {
    /// Copies `data` into an aligned buffer.
    pub fn from_slice(data: &[u8]) -> AlignedBytes {
        let mut lines = vec![Line([0; 64]); data.len().div_ceil(64)];
        bytemuck::cast_slice_mut::<Line, u8>(&mut lines)[..data.len()].copy_from_slice(data);
        AlignedBytes {
            lines,
            len: data.len(),
        }
    }

    /// The bytes.
    pub fn as_slice(&self) -> &[u8] {
        &bytemuck::cast_slice::<Line, u8>(&self.lines)[..self.len]
    }
}

impl std::fmt::Debug for AlignedBytes {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "AlignedBytes({} bytes)", self.len)
    }
}

enum Inner {
    Mapped(crate::mmap::ReadOnlyMap),
    Owned(AlignedBytes),
}

/// A shared, immutable, 64-byte aligned view of a whole file.
#[derive(Clone)]
pub struct Region(Arc<Inner>);

impl Region {
    /// Wraps a memory map.
    pub(crate) fn mapped(m: crate::mmap::ReadOnlyMap) -> Region {
        Region(Arc::new(Inner::Mapped(m)))
    }

    /// Wraps an in-memory copy.
    pub fn owned(bytes: AlignedBytes) -> Region {
        Region(Arc::new(Inner::Owned(bytes)))
    }

    /// The bytes.
    #[inline]
    pub fn bytes(&self) -> &[u8] {
        match &*self.0 {
            Inner::Mapped(m) => m.as_slice(),
            Inner::Owned(b) => b.as_slice(),
        }
    }

    /// Length in bytes.
    pub fn len(&self) -> usize {
        self.bytes().len()
    }

    /// True when empty.
    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    /// True when backed by a memory map.
    pub fn is_mapped(&self) -> bool {
        matches!(&*self.0, Inner::Mapped(_))
    }
}

impl std::fmt::Debug for Region {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(
            f,
            "Region({} bytes, mapped: {})",
            self.len(),
            self.is_mapped()
        )
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn aligned_copy() {
        for n in [0usize, 1, 63, 64, 65, 1000] {
            let data: Vec<u8> = (0..n).map(|i| i as u8).collect();
            let a = AlignedBytes::from_slice(&data);
            assert_eq!(a.as_slice(), &data[..]);
            assert_eq!(a.as_slice().as_ptr() as usize % 64, 0);
            let r = Region::owned(a);
            assert_eq!(r.bytes(), &data[..]);
            assert!(!r.is_mapped());
        }
    }
}
