//! Readers and writers for the TEXMEX vector formats used by SIFT1M and ann-benchmarks.
//!
//! Each record is `[dim: i32 LE][dim components]`, components being `f32` (fvecs), `i32` (ivecs)
//! or `u8` (bvecs). All records in a file must share one dimension.

use std::fs::File;
use std::io::{self, BufReader, BufWriter, Read, Write};
use std::path::Path;

/// A dense row-major matrix read from disk.
#[derive(Debug, Clone, PartialEq)]
pub struct Matrix<T> {
    /// Components per row.
    pub dim: usize,
    /// Row-major data, `rows * dim` values.
    pub data: Vec<T>,
}

impl<T> Matrix<T> {
    /// Number of rows.
    pub fn rows(&self) -> usize {
        self.data.len().checked_div(self.dim).unwrap_or(0)
    }

    /// Row `i`.
    pub fn row(&self, i: usize) -> &[T] {
        &self.data[i * self.dim..(i + 1) * self.dim]
    }
}

fn bad(msg: String) -> io::Error {
    io::Error::new(io::ErrorKind::InvalidData, msg)
}

fn read_vecs<T, const W: usize>(
    path: &Path,
    limit: Option<usize>,
    conv: fn([u8; W]) -> T,
) -> io::Result<Matrix<T>> {
    let mut r = BufReader::with_capacity(1 << 20, File::open(path)?);
    let mut dim: Option<usize> = None;
    let mut data = Vec::new();
    let mut rows = 0usize;
    let mut head = [0u8; 4];
    loop {
        if limit.is_some_and(|l| rows >= l) {
            break;
        }
        match r.read_exact(&mut head) {
            Ok(()) => {}
            Err(e) if e.kind() == io::ErrorKind::UnexpectedEof => break,
            Err(e) => return Err(e),
        }
        let d = i32::from_le_bytes(head);
        let d = usize::try_from(d)
            .ok()
            .filter(|&d| d > 0 && d <= 1 << 16)
            .ok_or_else(|| bad(format!("{}: row {rows}: bad dimension {d}", path.display())))?;
        if *dim.get_or_insert(d) != d {
            return Err(bad(format!(
                "{}: row {rows}: dimension {d} differs",
                path.display()
            )));
        }
        let mut buf = vec![0u8; d * W];
        r.read_exact(&mut buf).map_err(|e| {
            bad(format!(
                "{}: row {rows}: truncated record ({e})",
                path.display()
            ))
        })?;
        let (chunks, _) = buf.as_chunks::<W>();
        data.extend(chunks.iter().map(|c| conv(*c)));
        rows += 1;
    }
    Ok(Matrix {
        dim: dim.unwrap_or(0),
        data,
    })
}

/// Reads an `.fvecs` file (optionally only the first `limit` rows).
pub fn read_fvecs(path: &Path, limit: Option<usize>) -> io::Result<Matrix<f32>> {
    read_vecs::<f32, 4>(path, limit, f32::from_le_bytes)
}

/// Reads an `.ivecs` file (ground-truth neighbor ids).
pub fn read_ivecs(path: &Path, limit: Option<usize>) -> io::Result<Matrix<i32>> {
    read_vecs::<i32, 4>(path, limit, i32::from_le_bytes)
}

/// Reads a `.bvecs` file, converting components to `f32`.
pub fn read_bvecs(path: &Path, limit: Option<usize>) -> io::Result<Matrix<f32>> {
    read_vecs::<f32, 1>(path, limit, |b| f32::from(b[0]))
}

fn write_vecs<T: Copy>(
    path: &Path,
    dim: usize,
    data: &[T],
    enc: fn(T) -> [u8; 4],
) -> io::Result<()> {
    let d = i32::try_from(dim).map_err(|_| bad(format!("dimension {dim} too large")))?;
    if dim == 0 || !data.len().is_multiple_of(dim) {
        return Err(bad(format!(
            "{} values is not a whole number of rows",
            data.len()
        )));
    }
    let mut w = BufWriter::new(File::create(path)?);
    for row in data.chunks_exact(dim) {
        w.write_all(&d.to_le_bytes())?;
        for &x in row {
            w.write_all(&enc(x))?;
        }
    }
    w.flush()
}

/// Writes an `.fvecs` file.
pub fn write_fvecs(path: &Path, dim: usize, data: &[f32]) -> io::Result<()> {
    write_vecs(path, dim, data, f32::to_le_bytes)
}

/// Writes an `.ivecs` file.
pub fn write_ivecs(path: &Path, dim: usize, data: &[i32]) -> io::Result<()> {
    write_vecs(path, dim, data, i32::to_le_bytes)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn round_trip_and_limit() {
        let dir = tempfile::tempdir().unwrap();
        let p = dir.path().join("x.fvecs");
        let data: Vec<f32> = (0..30).map(|i| i as f32 * 0.5).collect();
        write_fvecs(&p, 3, &data).unwrap();
        let m = read_fvecs(&p, None).unwrap();
        assert_eq!((m.dim, m.rows()), (3, 10));
        assert_eq!(m.data, data);
        assert_eq!(m.row(2), &data[6..9]);
        assert_eq!(read_fvecs(&p, Some(4)).unwrap().rows(), 4);

        let q = dir.path().join("x.ivecs");
        write_ivecs(&q, 2, &[1, 2, 3, 4]).unwrap();
        assert_eq!(read_ivecs(&q, None).unwrap().data, vec![1, 2, 3, 4]);
    }

    #[test]
    fn bvecs_and_errors() {
        let dir = tempfile::tempdir().unwrap();
        let p = dir.path().join("x.bvecs");
        let mut bytes = 2i32.to_le_bytes().to_vec();
        bytes.extend([7u8, 255]);
        std::fs::write(&p, &bytes).unwrap();
        assert_eq!(read_bvecs(&p, None).unwrap().data, vec![7.0, 255.0]);

        // truncated record
        bytes.extend(2i32.to_le_bytes());
        bytes.push(1);
        std::fs::write(&p, &bytes).unwrap();
        assert!(read_bvecs(&p, None).is_err());

        // negative dimension
        std::fs::write(&p, (-1i32).to_le_bytes()).unwrap();
        assert!(read_fvecs(&p, None).is_err());

        // mixed dimensions
        let mut mixed = 1i32.to_le_bytes().to_vec();
        mixed.extend(1.0f32.to_le_bytes());
        mixed.extend(2i32.to_le_bytes());
        mixed.extend([0u8; 8]);
        std::fs::write(&p, &mixed).unwrap();
        assert!(read_fvecs(&p, None).is_err());

        // empty file
        std::fs::write(&p, []).unwrap();
        assert_eq!(read_fvecs(&p, None).unwrap().rows(), 0);
    }
}
