// Hash maps for keys that the guest does not choose, such as addresses of
// blocks. The standard hasher resists flooding attacks, which costs about a
// hundred cycles per lookup. These keys need none of that.

use std::collections::{HashMap, HashSet};
use std::hash::{BuildHasherDefault, Hasher};

#[derive(Default, Clone, Copy)]
pub struct Fast(u64);

impl Hasher for Fast {
    fn finish(&self) -> u64 {
        // Spread the bits, because hashbrown takes the top seven for its tags
        self.0.wrapping_mul(0x9E37_79B9_7F4A_7C15).rotate_left(26)
    }

    fn write(&mut self, bytes: &[u8]) {
        for chunk in bytes.chunks(8) {
            let mut word = [0; 8];
            word[..chunk.len()].copy_from_slice(chunk);
            self.write_u64(u64::from_le_bytes(word));
        }
    }

    fn write_u64(&mut self, n: u64) { self.0 = (self.0.rotate_left(5) ^ n).wrapping_mul(0x51_7CC1_B727_220A_95); }
    fn write_u32(&mut self, n: u32) { self.write_u64(n as u64); }
    fn write_u16(&mut self, n: u16) { self.write_u64(n as u64); }
    fn write_u8(&mut self, n: u8) { self.write_u64(n as u64); }
    fn write_usize(&mut self, n: usize) { self.write_u64(n as u64); }
}

pub type FastMap<K, V> = HashMap<K, V, BuildHasherDefault<Fast>>;
pub type FastSet<K> = HashSet<K, BuildHasherDefault<Fast>>;

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn neighbouring_keys_spread_over_the_table() {
        let map: FastMap<(u64, u64), u64> = (0..4096u64).map(|i| ((0x10000 + i * 4, 0), i)).collect();
        assert!((0..4096u64).all(|i| map[&(0x10000 + i * 4, 0)] == i));
        let tags: FastSet<u64> = (0..256u64).map(|i| {
            let mut h = Fast::default();
            h.write_u64(0x10000 + i * 4);
            h.finish() >> 57
        }).collect();
        assert!(tags.len() > 64, "only {} of 128 tags in use", tags.len());
    }
}
