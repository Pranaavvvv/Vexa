//! CRC32C (Castagnoli), hardware accelerated where available. Used for every section, WAL record
//! and manifest.

/// CRC32C of `data`.
#[inline]
pub fn crc32c(data: &[u8]) -> u32 {
    crc32c::crc32c(data)
}

/// CRC32C continued over more data.
#[inline]
pub fn crc32c_append(crc: u32, data: &[u8]) -> u32 {
    crc32c::crc32c_append(crc, data)
}

#[cfg(test)]
mod tests {
    #[test]
    fn known_vector() {
        // RFC 3720 test vector: 32 bytes of zeros.
        assert_eq!(super::crc32c(&[0u8; 32]), 0x8A91_36AA);
        let whole = super::crc32c(b"hello world");
        let split = super::crc32c_append(super::crc32c(b"hello "), b"world");
        assert_eq!(whole, split);
    }
}
