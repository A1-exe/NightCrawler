// Cryptography instructions: scalar (Zbkb, Zbkx, Zkn, Zks) and vector (Zvkn,
// Zvks, Zvkg and their parts).
//
// Both sets work on the same primitives. The scalar ones process 64 bits of a
// cipher's state at a time, the vector ones a whole element group.

use crate::emu::{EmuExit, Emulator};
use crate::riscv::vector::VectorState;

// Multiply in the field GF(2^8) with the given reduction polynomial
const fn gf_mul(mut a: u16, mut b: u16, poly: u16) -> u8 {
    let mut out = 0;
    while b != 0 {
        if b & 1 != 0 { out ^= a; }
        a <<= 1;
        if a & 0x100 != 0 { a ^= poly; }
        b >>= 1;
    }
    out as u8
}

// Both ciphers build their S-box from the field inverse and an affine map. Bit i
// of the map's result is the parity of `x` masked by `row` rotated left i times.
const fn affine(x: u8, row: u8, constant: u8) -> u8 {
    let mut out = 0;
    let mut i = 0;
    while i < 8 {
        out |= (((x & row.rotate_left(i)).count_ones() & 1) as u8) << i;
        i += 1;
    }
    out ^ constant
}

const fn inverse(x: u8, poly: u16) -> u8 {
    let mut y = 0;
    while y < 256 {
        if gf_mul(x as u16, y, poly) == 1 { return y as u8; }
        y += 1;
    }
    0
}

const fn aes_sbox(inverted: bool) -> [u8; 256] {
    let mut table = [0; 256];
    let mut i = 0;
    while i < 256 {
        let out = affine(inverse(i as u8, 0x11b), 0xf1, 0x63);
        if inverted { table[out as usize] = i as u8; } else { table[i] = out; }
        i += 1;
    }
    table
}

const fn sm4_sbox() -> [u8; 256] {
    let mut table = [0; 256];
    let mut i = 0;
    while i < 256 {
        table[i] = affine(inverse(affine(i as u8, 0xa7, 0xd3), 0x1f5), 0xa7, 0xd3);
        i += 1;
    }
    table
}

static AES_SBOX: [u8; 256] = aes_sbox(false);
static AES_INV_SBOX: [u8; 256] = aes_sbox(true);
static SM4_SBOX: [u8; 256] = sm4_sbox();

// Round constants of the AES key schedule
const RCON: [u32; 10] = [0x01, 0x02, 0x04, 0x08, 0x10, 0x20, 0x40, 0x80, 0x1b, 0x36];

// Replace every byte of a word
fn substitute(word: u32, table: &[u8; 256]) -> u32 {
    u32::from_le_bytes(word.to_le_bytes().map(|b| table[b as usize]))
}

// AES ShiftRows on a state whose byte 4c + r holds column c, row r
fn shift_rows(state: [u8; 16], inverted: bool) -> [u8; 16] {
    std::array::from_fn(|i| {
        let (column, row) = (i / 4, i % 4);
        let from = if inverted { column + 4 - row } else { column + row };
        state[from % 4 * 4 + row]
    })
}

fn mix_column(column: u32, inverted: bool) -> u32 {
    let bytes = column.to_le_bytes();
    let factors: [u16; 4] = if inverted { [14, 11, 13, 9] } else { [2, 3, 1, 1] };
    u32::from_le_bytes(std::array::from_fn(|row| {
        (0..4).fold(0, |acc, i| acc ^ gf_mul(bytes[(row + i) % 4] as u16, factors[i], 0x11b))
    }))
}

// One AES round without the round key, in the order that each direction uses
fn aes_round(state: [u8; 16], inverted: bool) -> [u8; 16] {
    let table = if inverted { &AES_INV_SBOX } else { &AES_SBOX };
    shift_rows(state, inverted).map(|b| table[b as usize])
}

fn mix_columns64(val: u64, inverted: bool) -> u64 {
    mix_column(val as u32, inverted) as u64 | (mix_column((val >> 32) as u32, inverted) as u64) << 32
}

// AES64ES, AES64ESM, AES64DS and AES64DSM: two columns of one round
pub fn aes64(a: u64, b: u64, inverted: bool, mix: bool) -> u64 {
    let state = ((b as u128) << 64 | a as u128).to_le_bytes();
    let out = u128::from_le_bytes(aes_round(state, inverted)) as u64;
    if mix { mix_columns64(out, inverted) } else { out }
}

pub fn aes64im(a: u64) -> u64 {
    mix_columns64(a, true)
}

pub fn aes64ks1i(a: u64, round: u32) -> Option<u64> {
    let word = substitute((a >> 32) as u32, &AES_SBOX);
    let word = match round {
        0..=9 => word.rotate_right(8) ^ RCON[round as usize],
        10 => word,
        _ => return None,
    } as u64;
    Some(word << 32 | word)
}

pub fn aes64ks2(a: u64, b: u64) -> u64 {
    let low = (a >> 32) as u32 ^ b as u32;
    let high = low ^ (b >> 32) as u32;
    (high as u64) << 32 | low as u64
}

// The sigma functions of the SHA-2 family: big sigma 0 and 1, small sigma 0 and 1
fn sha256_sigma(kind: u32, x: u32) -> u32 {
    let ror = |n| x.rotate_right(n);
    match kind {
        0 => ror(2) ^ ror(13) ^ ror(22),
        1 => ror(6) ^ ror(11) ^ ror(25),
        2 => ror(7) ^ ror(18) ^ x >> 3,
        _ => ror(17) ^ ror(19) ^ x >> 10,
    }
}

fn sha512_sigma(kind: u32, x: u64) -> u64 {
    let ror = |n| x.rotate_right(n);
    match kind {
        0 => ror(28) ^ ror(34) ^ ror(39),
        1 => ror(14) ^ ror(18) ^ ror(41),
        2 => ror(1) ^ ror(8) ^ x >> 7,
        _ => ror(19) ^ ror(61) ^ x >> 6,
    }
}

fn sm3_p0(x: u32) -> u32 { x ^ x.rotate_left(9) ^ x.rotate_left(17) }
fn sm3_p1(x: u32) -> u32 { x ^ x.rotate_left(15) ^ x.rotate_left(23) }

// SHA256SUM0 up to SM3P1, numbered as their encodings number them
pub fn hash_sigma(kind: u32, a: u64) -> Option<u64> {
    let word = a as u32;
    Some(match kind {
        0..=3 => sha256_sigma(kind, word) as i32 as u64,
        4..=7 => sha512_sigma(kind - 4, a),
        8 => sm3_p0(word) as i32 as u64,
        9 => sm3_p1(word) as i32 as u64,
        _ => return None,
    })
}

// Linear layers of the SM4 cipher and its key schedule
fn sm4_round(x: u32) -> u32 {
    x ^ x.rotate_left(2) ^ x.rotate_left(10) ^ x.rotate_left(18) ^ x.rotate_left(24)
}
fn sm4_key(x: u32) -> u32 { x ^ x.rotate_left(13) ^ x.rotate_left(23) }

// SM4ED and SM4KS process byte `select` of the word. The scalar instructions
// view words in little-endian order, which swaps the direction of the rotates.
pub fn sm4(a: u64, b: u64, select: u32, key: bool) -> u64 {
    let byte = SM4_SBOX[(b >> (8 * select)) as u8 as usize] as u32;
    let big_endian = if key { sm4_key(byte) } else { sm4_round(byte) };
    (big_endian.swap_bytes().rotate_left(8).rotate_left(8 * select) ^ a as u32) as i32 as u64
}

// XPERM4 and XPERM8: use each 4- or 8-bit lane of `b` as an index into `a`
pub fn xperm(a: u64, b: u64, bits: u32) -> u64 {
    let mask = (1u64 << bits) - 1;
    (0..64).step_by(bits as usize).fold(0, |out, at| {
        let index = b >> at & mask;
        let lane = if index < 64 / bits as u64 { a >> (index * bits as u64) & mask } else { 0 };
        out | lane << at
    })
}

// Reverse the bits within each byte
pub fn brev8(a: u64) -> u64 {
    a.reverse_bits().swap_bytes()
}

// --- Vector cryptography ---------------------------------------------------

type Words = [u32; 4];

fn state_bytes(words: Words) -> [u8; 16] {
    let mut out = [0; 16];
    for (chunk, word) in out.chunks_mut(4).zip(words) { chunk.copy_from_slice(&word.to_le_bytes()); }
    out
}

fn state_words(bytes: [u8; 16]) -> Words {
    std::array::from_fn(|i| u32::from_le_bytes(bytes[4 * i..4 * i + 4].try_into().unwrap()))
}

fn xor(a: Words, b: Words) -> Words {
    std::array::from_fn(|i| a[i] ^ b[i])
}

// VAESEM, VAESEF, VAESDM and VAESDF
fn aes_vector(state: Words, key: Words, inverted: bool, mix: bool) -> Words {
    let out = state_words(aes_round(state_bytes(state), inverted));
    match (mix, inverted) {
        (false, _) => xor(out, key),
        (true, false) => xor(out.map(|c| mix_column(c, false)), key),
        // Decryption adds the key before it mixes
        (true, true) => xor(out, key).map(|c| mix_column(c, true)),
    }
}

// Derive four key words from a first word and four earlier ones
fn chain(first: u32, earlier: Words) -> Words {
    let mut acc = first;
    earlier.map(|word| { acc ^= word; acc })
}

// VAESKF1: the next AES-128 round key
fn aes128_key(current: Words, round: u32) -> Words {
    let round = if (1..=10).contains(&round) { round } else { round ^ 8 };
    let word = substitute(current[3], &AES_SBOX).rotate_right(8) ^ RCON[round as usize - 1];
    chain(word, current)
}

// VAESKF2: the next half of an AES-256 key
fn aes256_key(previous: Words, current: Words, round: u32) -> Words {
    let round = if (2..=14).contains(&round) { round } else { round ^ 8 };
    let word = substitute(current[3], &AES_SBOX);
    let word = if round & 1 != 0 { word } else { word.rotate_right(8) ^ RCON[round as usize / 2 - 1] };
    chain(word, previous)
}

// VSM4R and VSM4K run four rounds over a sliding window of four words
fn sm4_rounds(mut x: Words, keys: Words, linear: fn(u32) -> u32) -> Words {
    for key in keys {
        let next = x[0] ^ linear(substitute(x[1] ^ x[2] ^ x[3] ^ key, &SM4_SBOX));
        x = [x[1], x[2], x[3], next];
    }
    x
}

// Constants of the SM4 key schedule: byte j of word i holds 7 * (4i + j)
fn sm4_constants(group: u32) -> Words {
    std::array::from_fn(|i| {
        let first = (4 * group + i as u32) * 4;
        u32::from_be_bytes(std::array::from_fn(|j| (7 * (first + j as u32)) as u8))
    })
}

// Multiply in GHASH's field, whose bit order runs from the top of each byte
fn ghash_multiply(x: u128, h: u128) -> u128 {
    let order = |v: u128| v.reverse_bits().swap_bytes();
    let (x, mut h) = (order(x), order(h));
    let mut out = 0;
    for i in 0..128 {
        if x >> i & 1 != 0 { out ^= h; }
        let carry = h >> 127;
        h = h << 1 ^ carry * 0x87;
    }
    order(out)
}

fn choose(x: u64, y: u64, z: u64) -> u64 { x & y ^ !x & z }
fn majority(x: u64, y: u64, z: u64) -> u64 { x & y ^ x & z ^ y & z }

// Word arithmetic of SHA-256 or SHA-512, depending on the element size
#[derive(Clone, Copy)]
struct Sha2 { wide: bool }

impl Sha2 {
    fn sigma(self, kind: u32, x: u64) -> u64 {
        if self.wide { sha512_sigma(kind, x) } else { sha256_sigma(kind, x as u32) as u64 }
    }

    // VSHA2MS: four more words of the message schedule
    fn schedule(self, vd: [u64; 4], vs2: [u64; 4], vs1: [u64; 4]) -> [u64; 4] {
        let next = |a: u64, b: u64, c: u64, d: u64| {
            self.sigma(3, a).wrapping_add(b).wrapping_add(self.sigma(2, c)).wrapping_add(d)
        };
        let w16 = next(vs1[2], vs2[1], vd[1], vd[0]);
        let w17 = next(vs1[3], vs2[2], vd[2], vd[1]);
        // The sums carry bits above a 32-bit word, and sigma ignores them
        let w18 = next(w16, vs2[3], vd[3], vd[2]);
        let w19 = next(w17, vs1[0], vs2[0], vd[3]);
        [w16, w17, w18, w19]
    }

    // VSHA2CH and VSHA2CL: two rounds of compression
    fn compress(self, vd: [u64; 4], vs2: [u64; 4], words: [u64; 2]) -> [u64; 4] {
        let [mut f, mut e, mut b, mut a] = vs2;
        let [mut h, mut g, mut d, mut c] = vd;
        for word in words {
            let t1 = h.wrapping_add(self.sigma(1, e)).wrapping_add(choose(e, f, g)).wrapping_add(word);
            let t2 = self.sigma(0, a).wrapping_add(majority(a, b, c));
            [h, g, f, e] = [g, f, e, d.wrapping_add(t1)];
            [d, c, b, a] = [c, b, a, t1.wrapping_add(t2)];
        }
        [f, e, b, a]
    }
}

// VSM3ME: eight more words of the SM3 message schedule
fn sm3_expand(vs1: [u32; 8], vs2: [u32; 8]) -> [u32; 8] {
    let mut w = [0u32; 24];
    w[..8].copy_from_slice(&vs1.map(u32::swap_bytes));
    w[8..16].copy_from_slice(&vs2.map(u32::swap_bytes));
    for i in 16..24 {
        w[i] = sm3_p1(w[i - 16] ^ w[i - 9] ^ w[i - 3].rotate_left(15)) ^ w[i - 13].rotate_left(7) ^ w[i - 6];
    }
    std::array::from_fn(|i| w[16 + i].swap_bytes())
}

// VSM3C: two rounds of SM3 compression
fn sm3_compress(vd: [u32; 8], vs2: [u32; 8], rounds: u32) -> [u32; 8] {
    let [mut a, mut b, mut c, mut d, mut e, mut f, mut g, mut h] = vd.map(u32::swap_bytes);
    let w = vs2.map(u32::swap_bytes);
    for i in 0..2 {
        let j = 2 * rounds + i as u32;
        let (constant, ff, gg) = if j <= 15 {
            (0x79cc4519u32, a ^ b ^ c, e ^ f ^ g)
        } else {
            (0x7a879d8a, a & b | a & c | b & c, e & f | !e & g)
        };
        let ss1 = a.rotate_left(12).wrapping_add(e).wrapping_add(constant.rotate_left(j % 32)).rotate_left(7);
        let ss2 = ss1 ^ a.rotate_left(12);
        let tt1 = ff.wrapping_add(d).wrapping_add(ss2).wrapping_add(w[i] ^ w[i + 4]);
        let tt2 = gg.wrapping_add(h).wrapping_add(ss1).wrapping_add(w[i]);
        [d, c, b, a] = [c, b.rotate_left(9), a, tt1];
        [h, g, f, e] = [g, f.rotate_left(19), e, sm3_p0(tt2)];
    }
    [a, b, c, d, e, f, g, h].map(u32::swap_bytes)
}

impl VectorState {
    // Read or write element group `group` of the registers that start at `reg`
    fn words<const N: usize>(&self, reg: usize, group: usize) -> [u32; N] {
        std::array::from_fn(|i| self.get(reg, group * N + i, 4) as u32)
    }

    fn set_words<const N: usize>(&mut self, reg: usize, group: usize, words: [u32; N]) {
        for (i, word) in words.into_iter().enumerate() { self.set(reg, group * N + i, 4, word as u64); }
    }
}

impl Emulator {
    pub fn exec_vector_crypto(&mut self, instr: u32) -> Result<(), EmuExit> {
        self.try_vector_crypto(instr).ok_or_else(|| self.illegal(instr))
    }

    fn try_vector_crypto(&mut self, instr: u32) -> Option<()> {
        let reg = |lo: u32| (instr >> lo & 0b11111) as usize;
        let (vd, vs1, vs2) = (reg(7), reg(15), reg(20));
        let imm = vs1 as u32;
        let funct6 = instr >> 26;
        // Every instruction uses the OPMVV format and runs unmasked
        if instr >> 12 & 0b111 != 0b010 || instr >> 25 & 1 == 0 { return None; }

        let sew = 8 << self.vector.element_size_log2()?;
        let sha2 = matches!(funct6, 0b101101..=0b101111);
        let sm3 = matches!(funct6, 0b100000 | 0b101011);
        if sew != 32 && !(sha2 && sew == 64) { return None; }

        // An element group holds 4 elements, or 8 for SM3
        let group_len = if sm3 { 8 } else { 4 };
        let group_bits = group_len * sew;
        let lmul = self.vector.lmul();
        let register_bits = 8 * crate::riscv::vector::VLENB;
        if lmul < 0 || group_bits > register_bits << lmul { return None; }
        let (vl, vstart) = (self.vector.vl as usize, self.vector.vstart as usize);
        if vl % group_len != 0 || vstart % group_len != 0 { return None; }

        // One scalar element group of vs2 feeds every group of vd
        let scalar = funct6 == 0b101001;
        let count = 1usize << lmul;
        let two_sources = sha2 || matches!(funct6, 0b100000 | 0b101100);
        if vd % count != 0 || (!scalar && vs2 % count != 0) || (two_sources && vs1 % count != 0) { return None; }
        let overlaps = |reg: usize, len: usize| vd < reg + len && reg < vd + count;
        if (scalar && overlaps(vs2, 1)) || ((sha2 || sm3) && overlaps(vs2, count)) || (sha2 && overlaps(vs1, count)) {
            return None;
        }

        let groups = vstart / group_len..vl / group_len;
        let v = &mut self.vector;
        // Compute vd = f(vd, vs2) for groups of four words
        macro_rules! each {
            ($f:expr) => {{
                for i in groups {
                    let source = v.words(vs2, if scalar { 0 } else { i });
                    let out: Words = $f(v.words::<4>(vd, i), source);
                    v.set_words(vd, i, out);
                }
            }};
        }
        let pack = |w: Words| u128::from_le_bytes(state_bytes(w));
        let unpack = |val: u128| state_words(val.to_le_bytes());

        match (funct6, vs1) {
            /* VAESDM */ (0b101000 | 0b101001, 0b00000) => each!(|d, k| aes_vector(d, k, true, true)),
            /* VAESDF */ (0b101000 | 0b101001, 0b00001) => each!(|d, k| aes_vector(d, k, true, false)),
            /* VAESEM */ (0b101000 | 0b101001, 0b00010) => each!(|d, k| aes_vector(d, k, false, true)),
            /* VAESEF */ (0b101000 | 0b101001, 0b00011) => each!(|d, k| aes_vector(d, k, false, false)),
            /* VAESZ.VS */ (0b101001, 0b00111) => each!(xor),
            /* VSM4R */ (0b101000 | 0b101001, 0b10000) => each!(|d, k| sm4_rounds(d, k, sm4_round)),
            /* VGMUL */ (0b101000, 0b10001) => each!(|d, h| unpack(ghash_multiply(pack(d), pack(h)))),
            /* VAESKF1 */ (0b100010, _) => each!(|_, k| aes128_key(k, imm & 0xf)),
            /* VAESKF2 */ (0b101010, _) => each!(|d, k| aes256_key(d, k, imm & 0xf)),
            /* VSM4K */ (0b100001, _) => each!(|_: Words, k| sm4_rounds(k, sm4_constants(imm & 7), sm4_key)),
            (0b101100, _) => {
                // VGHSH
                for i in groups {
                    let sum = pack(v.words(vd, i)) ^ pack(v.words(vs1, i));
                    let out = ghash_multiply(sum, pack(v.words(vs2, i)));
                    v.set_words(vd, i, unpack(out));
                }
            }
            (0b100000, _) => {
                // VSM3ME
                for i in groups {
                    let out = sm3_expand(v.words(vs1, i), v.words(vs2, i));
                    v.set_words(vd, i, out);
                }
            }
            (0b101011, _) => {
                // VSM3C
                for i in groups {
                    let out = sm3_compress(v.words(vd, i), v.words(vs2, i), imm);
                    v.set_words(vd, i, out);
                }
            }
            (0b101101..=0b101111, _) => {
                let sha = Sha2 { wide: sew == 64 };
                let size = sew / 8;
                for i in groups {
                    let read = |reg| -> [u64; 4] { std::array::from_fn(|j| v.get(reg, 4 * i + j, size)) };
                    let (d, two, one) = (read(vd), read(vs2), read(vs1));
                    let out = match funct6 {
                        /* VSHA2MS */ 0b101101 => sha.schedule(d, two, one),
                        /* VSHA2CH */ 0b101110 => sha.compress(d, two, [one[2], one[3]]),
                        /* VSHA2CL */ _ => sha.compress(d, two, [one[0], one[1]]),
                    };
                    for (j, word) in out.into_iter().enumerate() { v.set(vd, 4 * i + j, size, word); }
                }
            }
            _ => return None,
        }
        v.vstart = 0;
        Some(())
    }
}
