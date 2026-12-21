// Speed of vectorized emulation on this host, measured on hand-written stand-ins
// for JIT output. docs/vector.md discusses the results.
//
//   rustc -O bench/lanes.rs -o /tmp/lanes && /tmp/lanes
//
// The guest loop holds 10 RV64 instructions:
//   ld t0,0(a0); xor t1,t1,t0; slli t2,t1,13; add t1,t1,t2; srli t2,t1,7
//   xor t1,t1,t2; sd t1,0(a1); addi a0,a0,8; addi a1,a1,8; bltu a0,a2,loop

use std::arch::asm;
use std::arch::x86_64::*;
use std::time::Instant;

const WORDS: usize = 4096; // Words per pass
const PASSES: usize = 20_000;
const LANES: usize = 4;
const SIZE: usize = 2 * WORDS * 8; // Guest memory

// Where the code of four lanes uses a mask of the active lanes: nowhere, at
// stores, checks and branches, or at every instruction
const NONE: u8 = 0;
const NEEDED: u8 = 1;
const EVERYWHERE: u8 = 2;

const READ: u8 = 4;
const READ_WRITE: u8 = 6;

// Every check passes in this benchmark. A failure means that the code is wrong.
#[cold]
fn fail() -> ! {
    std::process::abort()
}

// 64-byte aligned memory that holds one repeated byte
fn filled(len: usize, byte: u8) -> *mut u8 {
    unsafe {
        let memory = std::alloc::alloc(std::alloc::Layout::from_size_align(len, 64).unwrap());
        std::ptr::write_bytes(memory, byte, len);
        memory
    }
}

fn report(name: &str, instructions: usize, start: Instant, scalar: Option<f64>, check: u64) -> f64 {
    let speed = instructions as f64 / start.elapsed().as_secs_f64();
    println!("{name:24} {:6.2} billion instructions/s, {:.2} times scalar (result {check:x})", speed / 1e9, speed / scalar.unwrap_or(speed));
    speed
}

fn main() {
    if !is_x86_feature_detected!("avx2") { return println!("This processor lacks AVX2"); }
    let dirty = vec![!0u64; SIZE / 128 / 64 + 1];
    unsafe {
        let speed = scalar(&dirty);
        lanes::<NONE>(&dirty, speed);
        lanes::<NEEDED>(&dirty, speed);
        lanes::<EVERYWHERE>(&dirty, speed);
        divergent(speed);
    }
}

unsafe fn scalar(dirty: &[u64]) -> f64 {
    let (memory, perms) = (filled(SIZE, 3), filled(SIZE, READ_WRITE));
    let mut t1 = 1u64;
    let start = Instant::now();
    for _ in 0..PASSES {
        asm!(
            "2:",
            // Load: bounds and permissions first
            "cmp {a0}, {last}", "ja 9f",
            "mov {p}, [{perms}+{a0}]", "and {p}, {read}", "cmp {p}, {read}", "jne 9f",
            "mov {t0}, [{memory}+{a0}]",
            "xor {t1}, {t0}", "mov {t2}, {t1}", "shl {t2}, 13", "add {t1}, {t2}",
            "mov {t2}, {t1}", "shr {t2}, 7", "xor {t1}, {t2}",
            // Store: all eight bytes already count as initialized
            "cmp {a1}, {last}", "ja 9f",
            "mov {p}, [{perms}+{a1}]", "cmp {p}, {read_write}", "jne 9f",
            "mov [{memory}+{a1}], {t1}",
            "mov {t2}, {a1}", "shr {t2}, 7", "bt [{dirty}], {t2}", "jnc 9f",
            "add {a0}, 8", "add {a1}, 8", "cmp {a0}, {a2}", "jb 2b", "jmp 8f",
            "9:", "ud2", "8:",
            a0 = inout(reg) 0usize => _, a1 = inout(reg) WORDS * 8 => _, a2 = in(reg) WORDS * 8,
            t0 = out(reg) _, t1 = inout(reg) t1, t2 = out(reg) _, p = out(reg) _,
            last = in(reg) SIZE - 8, memory = in(reg) memory, perms = in(reg) perms, dirty = in(reg) dirty.as_ptr(),
            read = in(reg) u64::from_ne_bytes([READ; 8]), read_write = in(reg) u64::from_ne_bytes([READ_WRITE; 8]),
        );
    }
    report("scalar", WORDS * PASSES * 10, start, None, t1)
}

// Four lanes that agree on every address. Code with masks also works with fewer
// active lanes. The address then comes from the first active lane.
#[target_feature(enable = "avx2")]
unsafe fn lanes<const MASKS: u8>(dirty: &[u64], scalar: f64) {
    let (memory, perms) = (filled(SIZE * LANES, 3), filled(SIZE * LANES, READ_WRITE));
    let (read, read_write) = (_mm256_set1_epi8(READ as i8), _mm256_set1_epi8(READ_WRITE as i8));
    let eight = _mm256_set1_epi64x(8);
    let mut mask = _mm256_set1_epi64x(-1);
    // Hide the value of the mask from the compiler
    asm!("/* {0} */", inout(ymm_reg) mask);
    let mut lead = _mm256_setr_epi32(0, 1, 0, 1, 0, 1, 0, 1);
    asm!("/* {0} */", inout(ymm_reg) lead);
    let update = |old, new| if MASKS == EVERYWHERE { _mm256_blendv_epi8(old, new, mask) } else { new };
    let clear = |v| if MASKS != NONE { _mm256_testz_si256(v, mask) == 1 } else { _mm256_testz_si256(v, v) == 1 };
    // Check that all lanes use one address inside memory, and return it
    let address = |v| {
        let all = if MASKS != NONE { _mm256_permutevar8x32_epi32(v, lead) } else { _mm256_permute4x64_epi64(v, 0) };
        let first = _mm_cvtsi128_si64(_mm256_castsi256_si128(all)) as usize;
        if !clear(_mm256_xor_si256(v, all)) || first > SIZE - 8 { fail(); }
        first
    };

    let mut t1 = _mm256_setr_epi64x(1, 2, 3, 4);
    let start = Instant::now();
    for _ in 0..PASSES {
        let mut a0 = _mm256_setzero_si256();
        let mut a1 = _mm256_set1_epi64x((WORDS * 8) as i64);
        let a2 = a1;
        loop {
            let at = address(a0);
            if !clear(_mm256_andnot_si256(_mm256_load_si256(perms.add(at * LANES) as _), read)) { fail(); }
            let t0 = _mm256_load_si256(memory.add(at * LANES) as _);
            t1 = update(t1, _mm256_xor_si256(t1, t0));
            t1 = update(t1, _mm256_add_epi64(t1, _mm256_slli_epi64(t1, 13)));
            t1 = update(t1, _mm256_xor_si256(t1, _mm256_srli_epi64(t1, 7)));
            let at = address(a1);
            if !clear(_mm256_xor_si256(_mm256_load_si256(perms.add(at * LANES) as _), read_write)) { fail(); }
            if MASKS != NONE {
                let row = memory.add(at * LANES) as *mut __m256i;
                _mm256_store_si256(row, _mm256_blendv_epi8(_mm256_load_si256(row), t1, mask));
            } else {
                _mm256_store_si256(memory.add(at * LANES) as _, t1);
            }
            let block = at >> 7;
            if *dirty.get_unchecked(block >> 6) >> (block & 63) & 1 == 0 { fail(); }
            a0 = update(a0, _mm256_add_epi64(a0, eight));
            a1 = update(a1, _mm256_add_epi64(a1, eight));
            // A compiler could prove that the lanes agree, and drop the check
            asm!("/* {0} {1} */", inout(ymm_reg) a0, inout(ymm_reg) a1);
            // The addresses are small, so a signed comparison suffices here
            let less = _mm256_cmpgt_epi64(a2, a0);
            let taken = if MASKS != NONE { _mm256_and_si256(less, mask) } else { less };
            match _mm256_movemask_pd(_mm256_castsi256_pd(taken)) {
                0b1111 => {}
                0 => break,
                _ => fail(),
            }
        }
    }
    let name = ["4 lanes", "4 lanes, few masks", "4 lanes, masked"][MASKS as usize];
    report(name, WORDS * PASSES * 10 * LANES, start, Some(scalar), _mm256_extract_epi64(t1, 0) as u64);
}

// Four lanes that each use an address of their own
#[target_feature(enable = "avx2")]
unsafe fn divergent(scalar: f64) {
    const PASSES: usize = self::PASSES / 4;
    const STEPS: usize = WORDS - 32;
    let (memory, perms) = (filled(SIZE * LANES, 3), filled(SIZE * LANES, READ_WRITE));
    let (read, read_write) = (_mm256_set1_epi8(READ as i8), _mm256_set1_epi8(READ_WRITE as i8));
    let lane = _mm256_setr_epi64x(0, 8, 16, 24);
    let eight = _mm256_set1_epi64x(8);
    let clear = |v| _mm256_testz_si256(v, v) == 1;

    let mut t1 = _mm256_setr_epi64x(1, 2, 3, 4);
    let start = Instant::now();
    for _ in 0..PASSES {
        let mut a0 = _mm256_setr_epi64x(0, 64, 128, 192);
        let mut a1 = _mm256_add_epi64(a0, _mm256_set1_epi64x((WORDS * 8) as i64));
        for _ in 0..STEPS {
            let at = _mm256_add_epi64(_mm256_slli_epi64(a0, 2), lane);
            if !clear(_mm256_andnot_si256(_mm256_i64gather_epi64(perms as _, at, 1), read)) { fail(); }
            let t0 = _mm256_i64gather_epi64(memory as _, at, 1);
            t1 = _mm256_xor_si256(t1, t0);
            t1 = _mm256_add_epi64(t1, _mm256_slli_epi64(t1, 13));
            t1 = _mm256_xor_si256(t1, _mm256_srli_epi64(t1, 7));
            let at = _mm256_add_epi64(_mm256_slli_epi64(a1, 2), lane);
            if !clear(_mm256_xor_si256(_mm256_i64gather_epi64(perms as _, at, 1), read_write)) { fail(); }
            // AVX2 has no scatter
            let (mut places, mut values) = ([0usize; LANES], [0u64; LANES]);
            _mm256_storeu_si256(places.as_mut_ptr() as _, at);
            _mm256_storeu_si256(values.as_mut_ptr() as _, t1);
            for i in 0..LANES { *(memory.add(places[i]) as *mut u64) = values[i]; }
            a0 = _mm256_add_epi64(a0, eight);
            a1 = _mm256_add_epi64(a1, eight);
        }
    }
    report("4 lanes, own addresses", STEPS * PASSES * 10 * LANES, start, Some(scalar), _mm256_extract_epi64(t1, 0) as u64);
}
