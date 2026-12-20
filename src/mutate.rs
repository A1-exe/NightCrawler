// Input mutation: random changes, and changes that satisfy a comparison which
// the program made

use nightcrawler::Rng;
use std::sync::Arc;

// Values near the limits of common integer types
const EDGE_VALUES: [u64; 22] = [
    0, 1, 2, 7, 8, 16, 32, 64, 100, 127, 128, 255, 256, 512, 1000, 1024, 4096, 32767, 32768, 65535, 0x7fff_ffff,
    0x8000_0000,
];

fn below(rng: &mut Rng, limit: usize) -> usize {
    // The low bits of a xorshift generator are its weakest
    (rng.rng() >> 8) % limit.max(1)
}

// Position and length of a random block, mostly a short one
fn block(rng: &mut Rng, len: usize) -> (usize, usize) {
    let longest = match below(rng, 4) { 0 => len, 1 => 128, _ => 16 };
    let size = 1 + below(rng, longest.min(len));
    (below(rng, len - size + 1), size)
}

fn insert(data: &mut Vec<u8>, at: usize, bytes: &[u8], max_len: usize) {
    let room = max_len.saturating_sub(data.len());
    data.splice(at..at, bytes[..bytes.len().min(room)].iter().copied());
}

fn overwrite(data: &mut Vec<u8>, at: usize, bytes: &[u8], max_len: usize) {
    let end = (at + bytes.len()).min(max_len).max(at);
    if data.len() < end { data.resize(end, 0); }
    data[at..end].copy_from_slice(&bytes[..end - at]);
}

// Apply a random number of random changes. `other` is a second input to take
// pieces from, and `tokens` holds values that the program compared against.
pub fn mutate(data: &mut Vec<u8>, rng: &mut Rng, other: &[u8], tokens: &[Arc<Vec<u8>>], max_len: usize) {
    for _ in 0..1usize << below(rng, 6) {
        mutate_once(data, rng, other, tokens, max_len);
    }
}

fn mutate_once(data: &mut Vec<u8>, rng: &mut Rng, other: &[u8], tokens: &[Arc<Vec<u8>>], max_len: usize) {
    let len = data.len();
    if len == 0 {
        // Only growth can change an empty input
        let bytes: Vec<u8> = (0..1 + below(rng, 64)).map(|_| below(rng, 256) as u8).collect();
        return insert(data, 0, &bytes, max_len);
    }
    let at = below(rng, len);
    match below(rng, 20) {
        0 | 1 => data[at] ^= 1 << below(rng, 8),
        2 | 3 => data[at] = below(rng, 256) as u8,
        4 => data[at] = data[at].wrapping_add(1 + below(rng, 35) as u8),
        5 => data[at] = data[at].wrapping_sub(1 + below(rng, 35) as u8),
        // Replace or adjust an integer of 2, 4 or 8 bytes in either byte order
        choice @ 6..=8 => {
            let size = 2usize << below(rng, 3);
            if at + size > len { return; }
            let swap = below(rng, 2) == 0;
            let field = &mut data[at..at + size];
            if swap { field.reverse(); }
            let mut raw = [0; 8];
            raw[..size].copy_from_slice(field);
            let old = u64::from_le_bytes(raw);
            let new = match (choice, below(rng, 2)) {
                (6, 0) => EDGE_VALUES[below(rng, EDGE_VALUES.len())],
                (6, _) => EDGE_VALUES[below(rng, EDGE_VALUES.len())].wrapping_neg(),
                (_, 0) => old.wrapping_add(1 + below(rng, 35) as u64),
                (_, _) => old.wrapping_sub(1 + below(rng, 35) as u64),
            };
            field.copy_from_slice(&new.to_le_bytes()[..size]);
            if swap { field.reverse(); }
        }
        // Delete, which shortens inputs as often as the cases below grow them
        9..=11 => {
            let (at, size) = block(rng, len);
            if size < len { data.drain(at..at + size); }
        }
        // Copy a block within the input
        choice @ 12..=13 => {
            let (from, size) = block(rng, len);
            let bytes = data[from..from + size].to_vec();
            if choice == 12 { insert(data, below(rng, len + 1), &bytes, max_len) } else { overwrite(data, at, &bytes, len) }
        }
        // Insert a run of one byte, or random bytes
        14 => {
            let byte = if below(rng, 2) == 0 { data[at] } else { below(rng, 256) as u8 };
            let longest = if below(rng, 8) == 0 { 1024 } else { 32 };
            let size = 1 + below(rng, longest);
            insert(data, at, &vec![byte; size], max_len);
        }
        15 => {
            let bytes: Vec<u8> = (0..1 + below(rng, 16)).map(|_| below(rng, 256) as u8).collect();
            insert(data, below(rng, len + 1), &bytes, max_len);
        }
        // Take a block from another input
        choice @ 16..=17 if !other.is_empty() => {
            let (from, size) = block(rng, other.len());
            let bytes = &other[from..from + size];
            if choice == 16 { insert(data, below(rng, len + 1), bytes, max_len) } else { overwrite(data, at, bytes, max_len) }
        }
        choice @ 18..=19 if !tokens.is_empty() => {
            let token = &tokens[below(rng, tokens.len())];
            if choice == 18 { insert(data, below(rng, len + 1), token, max_len) } else { overwrite(data, at, token, max_len) }
        }
        // Change one digit of a number in text
        _ => {
            if let Some(at) = (at..len).chain(0..at).find(|&i| data[i].is_ascii_digit()) {
                data[at] = b'0' + below(rng, 10) as u8;
            }
        }
    }
}

// Fewest bytes that hold a value with either sign extension
fn width(value: u64) -> usize {
    [1, 2, 4].into_iter().find(|&size| {
        let shift = 64 - 8 * size as u32;
        value << shift >> shift == value || ((value << shift) as i64 >> shift) as u64 == value
    }).unwrap_or(8)
}

// A number in decimal, without an allocation
fn decimal(value: i64, buffer: &mut [u8; 20]) -> &[u8] {
    let mut at = buffer.len();
    let mut rest = value.unsigned_abs();
    loop {
        at -= 1;
        buffer[at] = b'0' + (rest % 10) as u8;
        rest /= 10;
        if rest == 0 { break; }
    }
    if value < 0 {
        at -= 1;
        buffer[at] = b'-';
    }
    &buffer[at..]
}

// Bytes of a value up to the first zero, as a string function loads them
fn text(value: u64) -> Vec<u8> {
    value.to_le_bytes().into_iter().take_while(|&b| b != 0).collect()
}

// Drop the low bytes that are zero in both operands. Compilers load a whole word
// and shift it left to compare fewer than eight bytes.
fn align((a, b): (u64, u64)) -> (u64, u64) {
    let shift = (a | b).trailing_zeros() & !7;
    if shift < 64 { (a >> shift, b >> shift) } else { (a, b) }
}

// Strings worth inserting anywhere: the operands that take several bytes
pub fn tokens(comparisons: &[(u64, u64)]) -> Vec<Vec<u8>> {
    let mut found = Vec::new();
    for value in comparisons.iter().map(|&pair| align(pair)).flat_map(|(a, b)| [a, b]) {
        let text = text(value);
        if text.len() > 1 && text.iter().all(|b| (0x20..0x7f).contains(b)) {
            found.push(text);
        } else if width(value) > 1 {
            let bytes = value.to_le_bytes()[..width(value)].to_vec();
            found.push(bytes.iter().rev().copied().collect());
            found.push(bytes);
        }
    }
    found
}

// Produce inputs in which a comparison might hold. An operand that occurs in the
// input probably came from there, so the other operand takes its place.
pub fn solve(data: &[u8], comparisons: &[(u64, u64)], max_len: usize, limit: usize) -> Vec<Vec<u8>> {
    const MAX_PLACES: usize = 8;
    let mut out: Vec<Vec<u8>> = Vec::new();
    let mut lengths = Vec::new();
    // Most operands hold a byte that the input lacks, which rules them out early
    let mut present = [false; 256];
    for &byte in data { present[byte as usize] = true; }
    let replace = |out: &mut Vec<Vec<u8>>, from: &[u8], to: &[u8]| {
        if from.is_empty() || from == to || out.len() >= limit { return; }
        if !from.iter().all(|&byte| present[byte as usize]) { return; }
        for (at, _) in data.windows(from.len()).enumerate().filter(|(_, w)| *w == from).take(MAX_PLACES) {
            // A different size may move what follows, or overwrite it in case
            // the input records its own length
            let in_place = (at + to.len()).min(data.len());
            for end in [at + from.len(), in_place].into_iter().take(1 + (from.len() != to.len()) as usize) {
                let mut input = data.to_vec();
                input.splice(at..end, to.iter().copied());
                input.truncate(max_len);
                if out.len() < limit { out.push(input); }
            }
        }
    };
    for (from, to) in comparisons.iter().map(|&pair| align(pair)).flat_map(|(a, b)| [(a, b), (b, a)]) {
        // Later inputs would go unused
        if out.len() >= limit { return out; }
        // The neighbours of a limit matter for inequalities
        for to in [to, to.wrapping_add(1), to.wrapping_sub(1)] {
            let size = width(from).max(width(to));
            let (mut old, mut new) = (from.to_le_bytes()[..size].to_vec(), to.to_le_bytes()[..size].to_vec());
            replace(&mut out, &old, &new);
            if size > 1 {
                old.reverse();
                new.reverse();
                replace(&mut out, &old, &new);
            }
            // The operand may be the length of the input, or a parsed number
            if from == data.len() as u64 && to <= max_len as u64 { lengths.push(to as usize); }
            let (mut one, mut two) = ([0; 20], [0; 20]);
            replace(&mut out, decimal(from as i64, &mut one), decimal(to as i64, &mut two));
        }
        let (old, new) = (text(from), text(to));
        // Strings of one byte repeat the numbers above
        if old.len().max(new.len()) > 1 { replace(&mut out, &old, &new); }
    }
    for len in lengths {
        let mut input = data.to_vec();
        input.resize(len, b'A');
        if out.len() < limit { out.push(input); }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn numbers_print_like_the_standard_library() {
        for value in [0, 7, -7, 10, -10, 1234567890, i64::MAX, i64::MIN] {
            assert_eq!(decimal(value, &mut [0; 20]), value.to_string().as_bytes());
        }
    }

    #[test]
    fn mutation_respects_the_length_limit() {
        let mut rng = Rng::new();
        let (other, tokens) = (vec![7; 300], vec![Arc::new(vec![1, 2, 3, 4])]);
        let mut data = Vec::new();
        for _ in 0..100_000 {
            mutate(&mut data, &mut rng, &other, &tokens, 200);
            assert!(data.len() <= 200);
        }
    }

    #[test]
    fn solving_replaces_operands() {
        let solved = |data: &[u8], a: u64, b: u64| solve(data, &[(a, b)], 100, 1000);
        // One byte, and both byte orders of a 32-bit integer
        assert!(solved(b"xyz", b'y' as u64, b'!' as u64).contains(&b"x!z".to_vec()));
        assert!(solved(b"..\x44\x33\x22\x11..", 0x11223344, 0xcafebabe).contains(&b"..\xbe\xba\xfe\xca..".to_vec()));
        assert!(solved(b"..\x11\x22\x33\x44..", 0x11223344, 0xcafebabe).contains(&b"..\xca\xfe\xba\xbe..".to_vec()));
        // Strings of different lengths, loaded as words
        let (magic, short) = (u64::from_le_bytes(*b"magic\0\0\0"), u64::from_le_bytes(*b"abc\0\0\0\0\0"));
        assert!(solved(b"abc;", short, magic).contains(&b"magic;".to_vec()));
        // Six bytes that a shift moved to the top of a word
        let (magic, other) = (u64::from_le_bytes(*b"\0\0sesame"), u64::from_le_bytes(*b"\0\0abcdef"));
        assert!(solved(b"1abcdef2", other, magic).contains(&b"1sesame2".to_vec()));
        // A number in text
        assert!(solved(b"n=17;", 17, 4242).contains(&b"n=4242;".to_vec()));
        assert!(solved(b"n=17......", 17, 4242).contains(&b"n=4242....".to_vec()));
        // A length
        assert!(solved(b"abc", 3, 5).iter().any(|input| input.len() == 5));
    }
}
