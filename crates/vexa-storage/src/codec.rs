//! Bounds-checked little-endian encoding used by every on-disk structure.

/// Appends little-endian values to a buffer.
#[derive(Debug, Default, Clone)]
pub struct Encoder {
    buf: Vec<u8>,
}

impl Encoder {
    /// New empty encoder.
    pub fn new() -> Encoder {
        Encoder::default()
    }
    /// Appends a byte.
    pub fn u8(&mut self, v: u8) -> &mut Self {
        self.buf.push(v);
        self
    }
    /// Appends a `u32`.
    pub fn u32(&mut self, v: u32) -> &mut Self {
        self.buf.extend_from_slice(&v.to_le_bytes());
        self
    }
    /// Appends a `u64`.
    pub fn u64(&mut self, v: u64) -> &mut Self {
        self.buf.extend_from_slice(&v.to_le_bytes());
        self
    }
    /// Appends an `f32`.
    pub fn f32(&mut self, v: f32) -> &mut Self {
        self.buf.extend_from_slice(&v.to_le_bytes());
        self
    }
    /// Appends raw bytes.
    pub fn bytes(&mut self, v: &[u8]) -> &mut Self {
        self.buf.extend_from_slice(v);
        self
    }
    /// Appends a `u32` length then the bytes.
    pub fn len_bytes(&mut self, v: &[u8]) -> &mut Self {
        self.u32(u32::try_from(v.len()).expect("field longer than 4 GiB"));
        self.bytes(v)
    }
    /// Appends a length-prefixed UTF-8 string.
    pub fn str(&mut self, v: &str) -> &mut Self {
        self.len_bytes(v.as_bytes())
    }
    /// Current length.
    pub fn len(&self) -> usize {
        self.buf.len()
    }
    /// True when nothing was written.
    pub fn is_empty(&self) -> bool {
        self.buf.is_empty()
    }
    /// The encoded bytes.
    pub fn finish(self) -> Vec<u8> {
        self.buf
    }
}

/// Reads little-endian values; every read is bounds checked and returns a description of the
/// failure instead of panicking.
#[derive(Debug, Clone)]
pub struct Decoder<'a> {
    buf: &'a [u8],
    pos: usize,
}

/// A decoding failure (truncated or invalid input).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct DecodeError(pub String);

impl std::fmt::Display for DecodeError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(&self.0)
    }
}

impl std::error::Error for DecodeError {}

/// Decoding result.
pub type DecodeResult<T> = Result<T, DecodeError>;

impl<'a> Decoder<'a> {
    /// Decoder over `buf`.
    pub fn new(buf: &'a [u8]) -> Decoder<'a> {
        Decoder { buf, pos: 0 }
    }
    /// Bytes not yet consumed.
    pub fn remaining(&self) -> usize {
        self.buf.len() - self.pos
    }
    /// Current offset.
    pub fn position(&self) -> usize {
        self.pos
    }
    /// Takes `n` bytes.
    pub fn take(&mut self, n: usize) -> DecodeResult<&'a [u8]> {
        if n > self.remaining() {
            return Err(DecodeError(format!(
                "truncated: need {n} bytes at offset {}, have {}",
                self.pos,
                self.remaining()
            )));
        }
        let s = &self.buf[self.pos..self.pos + n];
        self.pos += n;
        Ok(s)
    }
    fn array<const N: usize>(&mut self) -> DecodeResult<[u8; N]> {
        let s = self.take(N)?;
        let mut a = [0u8; N];
        a.copy_from_slice(s);
        Ok(a)
    }
    /// Reads a byte.
    pub fn u8(&mut self) -> DecodeResult<u8> {
        Ok(self.array::<1>()?[0])
    }
    /// Reads a `u32`.
    pub fn u32(&mut self) -> DecodeResult<u32> {
        Ok(u32::from_le_bytes(self.array()?))
    }
    /// Reads a `u64`.
    pub fn u64(&mut self) -> DecodeResult<u64> {
        Ok(u64::from_le_bytes(self.array()?))
    }
    /// Reads an `f32`.
    pub fn f32(&mut self) -> DecodeResult<f32> {
        Ok(f32::from_le_bytes(self.array()?))
    }
    /// Reads a `u32` length then that many bytes; the length must not exceed `max`.
    pub fn len_bytes(&mut self, max: usize) -> DecodeResult<&'a [u8]> {
        let n = self.u32()? as usize;
        if n > max {
            return Err(DecodeError(format!("length {n} exceeds limit {max}")));
        }
        self.take(n)
    }
    /// Reads a length-prefixed UTF-8 string.
    pub fn str(&mut self, max: usize) -> DecodeResult<&'a str> {
        let b = self.len_bytes(max)?;
        std::str::from_utf8(b).map_err(|e| DecodeError(format!("invalid UTF-8: {e}")))
    }
    /// Fails unless every byte was consumed.
    pub fn finish(self) -> DecodeResult<()> {
        if self.remaining() == 0 {
            Ok(())
        } else {
            Err(DecodeError(format!("{} trailing bytes", self.remaining())))
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn round_trip_and_truncation() {
        let mut e = Encoder::new();
        e.u8(7)
            .u32(0xDEAD_BEEF)
            .u64(u64::MAX - 1)
            .f32(1.5)
            .str("héllo")
            .len_bytes(&[1, 2]);
        let b = e.finish();
        let mut d = Decoder::new(&b);
        assert_eq!(d.u8().unwrap(), 7);
        assert_eq!(d.u32().unwrap(), 0xDEAD_BEEF);
        assert_eq!(d.u64().unwrap(), u64::MAX - 1);
        assert!((d.f32().unwrap() - 1.5).abs() < f32::EPSILON);
        assert_eq!(d.str(100).unwrap(), "héllo");
        assert_eq!(d.len_bytes(2).unwrap(), &[1, 2]);
        d.finish().unwrap();
        for cut in 0..b.len() {
            let mut d = Decoder::new(&b[..cut]);
            let r = (|| -> DecodeResult<()> {
                d.u8()?;
                d.u32()?;
                d.u64()?;
                d.f32()?;
                d.str(100)?;
                d.len_bytes(2)?;
                Ok(())
            })();
            assert!(r.is_err(), "cut at {cut} decoded");
        }
        let mut d = Decoder::new(&b[13..]);
        assert!(d.len_bytes(1).is_err(), "limit enforced");
    }
}
