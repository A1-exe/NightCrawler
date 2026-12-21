// Input mutation: random changes, and changes that satisfy a comparison which
// the program made

use nightcrawler::Rng;
use std::sync::Arc;

use crate::coverage::buffer_key;

// Values near the limits of common integer types. AFL chose the lists for 8,
// 16 and 32 bits, and LibAFL uses them too. The list for 64 bits adds the limits
// of that width. Each width also takes the values of narrower widths.
const INTERESTING_8: [i64; 9] = [-128, -1, 0, 1, 16, 32, 64, 100, 127];
const INTERESTING_16: [i64; 10] = [-32768, -129, 128, 255, 256, 512, 1000, 1024, 4096, 32767];
const INTERESTING_32: [i64; 8] = [-2147483648, -100663046, -32769, 32768, 65535, 65536, 100663045, 2147483647];
const INTERESTING_64: [i64; 4] = [i64::MIN, -2147483649, 2147483648, i64::MAX];

fn interesting(rng: &mut Rng, size: usize) -> i64 {
    let lists: [&[i64]; 4] = [&INTERESTING_8, &INTERESTING_16, &INTERESTING_32, &INTERESTING_64];
    let lists = &lists[..match size { 1 => 1, 2 => 2, 4 => 3, _ => 4 }];
    let mut pick = below(rng, lists.iter().map(|list| list.len()).sum());
    for list in lists {
        if pick < list.len() { return list[pick]; }
        pick -= list.len();
    }
    unreachable!()
}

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
// The kinds of change follow the havoc stage of AFL and LibAFL.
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
    match below(rng, 24) {
        0 => data[at] ^= 1 << below(rng, 8),
        // Invert or negate a byte
        1 => data[at] = if below(rng, 2) == 0 { !data[at] } else { data[at].wrapping_neg() },
        2 | 3 => data[at] = below(rng, 256) as u8,
        4 => {
            let step = 1 + below(rng, 35) as u8;
            data[at] = if below(rng, 2) == 0 { data[at].wrapping_add(step) } else { data[at].wrapping_sub(step) };
        }
        // Replace or adjust an integer of 1, 2, 4 or 8 bytes in either byte order
        choice @ 5..=7 => {
            let size = 1usize << below(rng, 4);
            if at + size > len { return; }
            let swap = below(rng, 2) == 0;
            let field = &mut data[at..at + size];
            if swap { field.reverse(); }
            let mut raw = [0; 8];
            raw[..size].copy_from_slice(field);
            let old = u64::from_le_bytes(raw);
            let step = 1 + below(rng, 35) as u64;
            let new = match choice {
                5 => interesting(rng, size) as u64,
                6 => old.wrapping_add(step),
                _ => old.wrapping_sub(step),
            };
            field.copy_from_slice(&new.to_le_bytes()[..size]);
            if swap { field.reverse(); }
        }
        // Delete, which shortens inputs as often as the cases below grow them
        8..=10 => {
            let (at, size) = block(rng, len);
            if size < len { data.drain(at..at + size); }
        }
        // Copy a block within the input
        choice @ 11..=12 => {
            let (from, size) = block(rng, len);
            let bytes = data[from..from + size].to_vec();
            if choice == 11 { insert(data, below(rng, len + 1), &bytes, max_len) } else { overwrite(data, at, &bytes, len) }
        }
        // Insert a run of one byte, or random bytes
        13 => {
            let byte = if below(rng, 2) == 0 { data[at] } else { below(rng, 256) as u8 };
            let longest = if below(rng, 8) == 0 { 1024 } else { 32 };
            let size = 1 + below(rng, longest);
            insert(data, at, &vec![byte; size], max_len);
        }
        14 => {
            let bytes: Vec<u8> = (0..1 + below(rng, 16)).map(|_| below(rng, 256) as u8).collect();
            insert(data, below(rng, len + 1), &bytes, max_len);
        }
        // Fill a block with one byte, from the input or at random
        15 => {
            let (at, size) = block(rng, len);
            let byte = if below(rng, 2) == 0 { data[below(rng, len)] } else { below(rng, 256) as u8 };
            data[at..at + size].fill(byte);
        }
        // Swap two blocks that do not overlap
        16 if len > 1 => {
            let (first, size) = block(rng, len / 2);
            let second = len / 2 + below(rng, len - len / 2 - size + 1);
            let (low, high) = data.split_at_mut(second);
            low[first..first + size].swap_with_slice(&mut high[..size]);
        }
        // Take a block from another input
        choice @ 17..=18 if !other.is_empty() => {
            let (from, size) = block(rng, other.len());
            let bytes = &other[from..from + size];
            if choice == 17 { insert(data, below(rng, len + 1), bytes, max_len) } else { overwrite(data, at, bytes, max_len) }
        }
        // Take a block from the same place in another input, which joins
        // fields that each input got right alone
        19 if !other.is_empty() => {
            let (from, size) = block(rng, other.len());
            overwrite(data, from.min(len), &other[from..from + size], max_len);
        }
        // Keep the start of this input and take the rest from another
        20 if !other.is_empty() => {
            let common = data.iter().zip(other).take_while(|(a, b)| a == b).count();
            let split = common + below(rng, len.min(other.len()).saturating_sub(common) + 1);
            data.truncate(split.min(len));
            data.extend_from_slice(&other[split.min(other.len())..other.len().min(max_len.max(split))]);
        }
        choice @ 21..=22 if !tokens.is_empty() => {
            let token = &tokens[below(rng, tokens.len())];
            if choice == 21 { insert(data, below(rng, len + 1), token, max_len) } else { overwrite(data, at, token, max_len) }
        }
        // Change one digit of a number in text
        _ => {
            if let Some(at) = (at..len).chain(0..at).find(|&i| data[i].is_ascii_digit()) {
                data[at] = b'0' + below(rng, 10) as u8;
            }
        }
    }
}

// Read a dictionary in the format of AFL and libFuzzer. Each line holds a
// value in quotes, perhaps after a name and `=`, or a comment after `#`. In
// the value, `\\` and `\"` stand for themselves and `\xNN` for any byte. AFL
// also allows `@level` after the name, which this ignores.
pub fn dictionary(text: &[u8]) -> Result<Vec<Vec<u8>>, String> {
    let mut tokens = Vec::new();
    for (number, line) in text.split(|&byte| byte == b'\n').enumerate() {
        let line = line.trim_ascii();
        if line.is_empty() || line[0] == b'#' { continue; }
        let wrong = |what: &str| format!("line {}: {what}", number + 1);
        let start = line.iter().position(|&byte| byte == b'"').ok_or_else(|| wrong("the value needs quotes"))?;
        if line.last() != Some(&b'"') || start == line.len() - 1 { return Err(wrong("the value needs quotes")); }
        let name = line[..start].trim_ascii();
        if !name.is_empty() && name.last() != Some(&b'=') { return Err(wrong("a name needs '=' after it")); }
        let mut token = Vec::new();
        let mut rest = &line[start + 1..line.len() - 1];
        while let Some((&byte, after)) = rest.split_first() {
            rest = after;
            match byte {
                b'\\' => match rest {
                    [b'\\' | b'"', ..] => { token.push(rest[0]); rest = &rest[1..]; }
                    [b'x', high, low, ..] => {
                        let digits = std::str::from_utf8(&[*high, *low]).ok().and_then(|hex| u8::from_str_radix(hex, 16).ok());
                        token.push(digits.ok_or_else(|| wrong("\\x needs two hexadecimal digits"))?);
                        rest = &rest[3..];
                    }
                    _ => return Err(wrong("unknown escape")),
                },
                b'"' => return Err(wrong("a quote inside the value needs a backslash")),
                _ => token.push(byte),
            }
        }
        tokens.push(token);
    }
    Ok(tokens)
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

// The same for a big-endian processor, which loads the first byte of a string
// into the top of the register
fn text_big(value: u64) -> Vec<u8> {
    value.to_be_bytes().into_iter().skip_while(|&b| b == 0).take_while(|&b| b != 0).collect()
}

// Bytes up to the highest one that is not zero. A big-endian load of a string
// with fewer than eight bytes leaves zeros above it.
fn significant(value: u64) -> usize {
    (8 - value.leading_zeros() as usize / 8).max(1)
}

// Drop the low bytes that are zero in both operands. Compilers load a whole word
// and shift it left to compare fewer than eight bytes.
fn align((a, b): (u64, u64)) -> (u64, u64) {
    let shift = (a | b).trailing_zeros() & !7;
    if shift < 64 { (a >> shift, b >> shift) } else { (a, b) }
}

fn printable(text: &[u8]) -> bool {
    text.len() > 1 && text.iter().all(|b| (0x20..0x7f).contains(b))
}

// Strings worth inserting anywhere: the operands that take several bytes, and
// the buffers that functions such as memcmp compared
pub fn tokens(comparisons: &[(u64, u64)], strings: &[(Vec<u8>, Vec<u8>)]) -> Vec<Vec<u8>> {
    let mut found = Vec::new();
    for value in comparisons.iter().map(|&pair| align(pair)).flat_map(|(a, b)| [a, b]) {
        let (little, big) = (text(value), text_big(value));
        if printable(&little) || printable(&big) {
            if printable(&little) { found.push(little); }
            if printable(&big) && big.len() != 2 { found.push(big); }
        } else if width(value) > 1 {
            let bytes = value.to_le_bytes()[..width(value)].to_vec();
            found.push(bytes.iter().rev().copied().collect());
            found.push(bytes);
        }
    }
    for text in strings.iter().flat_map(|(a, b)| [a, b]) {
        if text.len() > 1 { found.push(text.clone()); }
    }
    found
}

// An input that comparisons suggest, and where it came from. `targets` holds the
// values that should now take part in comparisons that hold, as keys of
// `Coverage::held`, and `pair` the position of the comparison in its list.
pub struct Solution {
    pub input: Vec<u8>,
    pub source: Source,
    pub targets: Vec<u64>,
    pub pair: usize,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Source {
    // Several comparisons at once
    Joint,
    // The buffers of a function such as memcmp
    Buffers,
    // The operands of one comparison
    Operands,
    // A neighbour of an operand, for inequalities, or a new length
    Neighbour,
}

// Produce inputs in which a comparison might hold. An operand that occurs in the
// input probably came from there, so the other operand takes its place.
// `strings` holds the buffers that functions such as memcmp compared.
pub fn solve(
    data: &[u8], comparisons: &[(u64, u64)], strings: &[(Vec<u8>, Vec<u8>)], max_len: usize, limit: usize,
) -> Vec<Solution> {
    const MAX_PLACES: usize = 8;
    let mut out: Vec<Solution> = Vec::new();
    let mut lengths = Vec::new();
    // Most operands hold a byte that the input lacks, which rules them out early
    let mut present = [false; 256];
    for &byte in data { present[byte as usize] = true; }
    let replace = |out: &mut Vec<Solution>, from: &[u8], to: &[u8], (source, target, pair): (Source, u64, usize)| {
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
                if out.len() < limit { out.push(Solution { input, source, targets: vec![target], pair }); }
            }
        }
    };
    for (input, targets) in joints(data, comparisons, limit) {
        if out.len() < limit { out.push(Solution { input, source: Source::Joint, targets, pair: usize::MAX }); }
    }
    for (pair, (from, to)) in strings.iter().enumerate().flat_map(|(i, (a, b))| [(i, (a, b)), (i, (b, a))]) {
        replace(&mut out, from, to, (Source::Buffers, buffer_key(to), pair));
    }
    let pairs = comparisons.iter().enumerate().flat_map(|(pair, &(a, b))| {
        let (x, y) = align((a, b));
        [(pair, x, y, b), (pair, y, x, a)]
    });
    for (pair, from, to, target) in pairs {
        // Later inputs would go unused
        if out.len() >= limit { return out; }
        // The neighbours of a limit matter for inequalities
        let (exact, near) = ((Source::Operands, target, pair), (Source::Neighbour, 0, pair));
        for (to, source) in [(to, exact), (to.wrapping_add(1), near), (to.wrapping_sub(1), near)] {
            let rounded = width(from).max(width(to));
            let least = significant(from).max(significant(to));
            for size in [rounded, least].into_iter().take(1 + (least < rounded) as usize) {
                let (mut old, mut new) = (from.to_le_bytes()[..size].to_vec(), to.to_le_bytes()[..size].to_vec());
                replace(&mut out, &old, &new, source);
                if size > 1 {
                    old.reverse();
                    new.reverse();
                    replace(&mut out, &old, &new, source);
                }
            }
            // The operand may be the length of the input, or a parsed number
            if from == data.len() as u64 && to <= max_len as u64 { lengths.push(to as usize); }
            let (mut one, mut two) = ([0; 20], [0; 20]);
            replace(&mut out, decimal(from as i64, &mut one), decimal(to as i64, &mut two), source);
        }
        for (old, new) in [(text(from), text(to)), (text_big(from), text_big(to))] {
            // Strings of one byte repeat the numbers above
            if old.len().max(new.len()) > 1 { replace(&mut out, &old, &new, (Source::Operands, target, pair)); }
        }
    }
    for len in lengths {
        let mut input = data.to_vec();
        input.resize(len, b'A');
        if out.len() < limit { out.push(Solution { input, source: Source::Neighbour, targets: Vec::new(), pair: usize::MAX }); }
    }
    out
}

// Places in the input where an operand of a comparison of at least two bytes
// occurs: position, the bytes of the other operand in the same order, and the
// other operand itself. `present` marks the bytes that occur in the input.
fn places(data: &[u8], (a, b): (u64, u64), present: &[bool; 256]) -> Vec<(usize, Vec<u8>, u64)> {
    const MAX_PLACES: usize = 8;
    let (x, y) = align((a, b));
    let size = width(x).max(width(y));
    if size < 2 { return Vec::new(); }
    let (little, big) = ((x.to_le_bytes(), y.to_le_bytes()), (x.to_be_bytes(), y.to_be_bytes()));
    let orders = [(&little.0[..size], &little.1[..size]), (&big.0[8 - size..], &big.1[8 - size..])];
    let mut found = Vec::new();
    for (from, to, target) in orders.into_iter().flat_map(|(x, y)| [(x, y, b), (y, x, a)]) {
        if !from.iter().all(|&byte| present[byte as usize]) { continue; }
        let at = data.windows(size).enumerate().filter(|(_, w)| *w == from).map(|(at, _)| at);
        found.extend(at.take(MAX_PLACES).map(|at| (at, to.to_vec(), target)));
    }
    found
}

// Inputs that satisfy two consecutive comparisons at once, and the operands that
// they aim at. Comparisons that decide a single branch together need this, such
// as the two halves of a 64-bit comparison on a 32-bit processor, or the pieces
// of one vector comparison. Such operands follow each other in the run and lie
// side by side in the input.
fn joints(data: &[u8], comparisons: &[(u64, u64)], limit: usize) -> Vec<(Vec<u8>, Vec<u64>)> {
    let mut present = [false; 256];
    for &byte in data { present[byte as usize] = true; }
    let mut found: Vec<(Vec<u8>, Vec<u64>)> = Vec::new();
    let mut known = std::collections::HashSet::new();
    let mut last = Vec::new();
    for &pair in comparisons {
        if found.len() >= limit { break; }
        let first = std::mem::replace(&mut last, places(data, pair, &present));
        let second = &last;
        let beside = first.iter().flat_map(|one| second.iter().map(move |two| (one, two)))
            .find(|((at, to, _), (other, more, _))| at + to.len() == *other || other + more.len() == *at);
        let Some(((at, to, one), (other, more, two))) = beside else { continue };
        let mut input = data.to_vec();
        input[*at..at + to.len()].copy_from_slice(to);
        input[*other..other + more.len()].copy_from_slice(more);
        if known.insert(input.clone()) { found.push((input, vec![*one, *two])); }
    }
    found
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

    // Every kind of change, on inputs of every short length, stays in bounds
    #[test]
    fn every_change_works_on_short_inputs() {
        let mut rng = Rng::new_with_seed(3);
        let tokens = [Arc::new(b"tok".to_vec())];
        for len in 0..6 {
            for other in [&b""[..], b"x", b"abcdefgh"] {
                for _ in 0..2000 {
                    let mut data = vec![0x41; len];
                    mutate_once(&mut data, &mut rng, other, &tokens, 8);
                    assert!(data.len() <= 8.max(len));
                }
            }
        }
    }

    #[test]
    fn dictionaries_read_like_afl() {
        let text = b"# comment\n\nkw1=\"GET\"\n  \"\\x00\\xffA\\\"\\\\\"  \nname@2=\"x\"\n";
        assert_eq!(dictionary(text).unwrap(), [b"GET".to_vec(), b"\0\xffA\"\\".to_vec(), b"x".to_vec()]);
        assert!(dictionary(b"kw=GET").unwrap_err().starts_with("line 1"));
        assert!(dictionary(b"\"\\x4\"").is_err());
        assert!(dictionary(b"kw \"a\"").is_err());
    }

    #[test]
    fn solving_replaces_operands() {
        let solved = |data: &[u8], a: u64, b: u64| {
            solve(data, &[(a, b)], &[], 100, 1000).into_iter().map(|s| s.input).collect::<Vec<_>>()
        };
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
        // Three bytes of a string that a big-endian processor loaded as a word
        let (input, wanted) = (u64::from_be_bytes(*b"\0\0\0\0\x09CI\0"), u64::from_be_bytes(*b"\0\0\0\0ABC\0"));
        assert!(solved(b"\x09CI", input, wanted).contains(&b"ABC".to_vec()));
    }

    #[test]
    fn solving_uses_the_buffers_of_string_functions() {
        let strings = [(b"9CI\xc1".to_vec(), b"0123".to_vec())];
        let solved: Vec<_> = solve(b"x9CI\xc1y", &[], &strings, 100, 1000).into_iter().map(|s| s.input).collect();
        assert!(solved.contains(&b"x0123y".to_vec()));
        assert!(tokens(&[], &strings).contains(&b"0123".to_vec()));
    }

    // The halves of one 64-bit comparison on a 32-bit processor only count
    // together
    #[test]
    fn one_input_satisfies_comparisons_that_decide_together() {
        let data = b"\x01\x02\x03\x04\x05\x06\x07\x08";
        let pairs = [(0x0403_0201, 0x4444_3333), (0x0807_0605, 0x6666_5555)];
        let solved = solve(data, &pairs, &[], 100, 1000);
        assert_eq!(solved[0].input, b"\x33\x33\x44\x44\x55\x55\x66\x66");
        assert_eq!(solved[0].targets, [0x4444_3333, 0x6666_5555]);
        // A single comparison needs no such input
        assert!(joints(data, &pairs[..1], 100).is_empty());
        // The second half goes next to the first, not to the first zeros
        let data = b"\0\0\0\0\0\0\0\x80\x0e\0\0\0\0\0\0\0";
        let found = joints(data, &[(0x8000_0000, 0xffff_ffff), (0xe, 0xdeadbeef), (0, 0xbaddcafe)], 100);
        assert!(found.iter().any(|(input, _)| input == b"\0\0\0\0\0\0\0\x80\xef\xbe\xad\xde\xfe\xca\xdd\xba"));
    }
}
