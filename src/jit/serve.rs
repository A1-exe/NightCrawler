// Serves the calls of the C library for a whole group.
//
// The lanes of a group mostly call a function with the same arguments. A single pass
// over the rows of their memory then does the work of four calls, and their registers
// change as rows as well. If some arguments differ, each lane gets an answer of its
// own, still without the detours of a helper. Only a lane that meets something
// unusual, such as undefined bytes, needs `run_call`.
//
// Rows matter for speed: the processor stalls if it has to put a vector together from
// four smaller stores that are still on their way to the cache.

use std::arch::x86_64::*;

use crate::arch::{Arch, Argument};
use crate::emu::Emulator;
use crate::heap::{served, Served, CALL_HELPERS};
use crate::jit::group::LANES;
use crate::jit::runtime::{Pair, EMU, GROUP_TAINTED};
use crate::profile;
use crate::routines::Routine;
use crate::state::{MODE, PC};

type Row = [u64; LANES];

type Serve = unsafe extern "C" fn(*mut u64, &ServePlan) -> Pair;

// What stays the same for all calls of one function
pub struct ServePlan {
    // The function that the generated code calls
    pub run: Serve,
    pub number: u64,
    served: Served,
    count: usize,
    // Registers of the arguments, or their distances from the stack pointer
    arguments: [usize; 4],
    on_stack: bool,
    // Zeros if the lanes may pass different values as the second argument
    second: u64,
    // Register with the return address. Without one, the stack holds it.
    link: Option<usize>,
    stack_pointer: usize,
    result: usize,
    // Size of a pointer in bytes, and its bits
    word: usize,
    pointer: u64,
    // Bits of a general register
    register: u64,
    // Whether the lowest bit of an address selects the decoder mode
    thumb: bool,
}

impl ServePlan {
    // The plans for all numbers that `Stop::Call` may carry
    pub fn all(arch: Arch, windows: bool) -> Box<[Self]> {
        let abi = arch.abi();
        // A function that NightCrawler serves has at most four arguments, and every
        // convention passes all of these in the same way
        let places: [Argument; 4] = std::array::from_fn(|n| arch.argument_of(n, windows));
        let on_stack = matches!(places[0], Argument::Stack(_));
        let arguments = places.map(|place| match place {
            Argument::Register(slot) if !on_stack => slot,
            Argument::Stack(offset) if on_stack => offset as usize,
            _ => unreachable!("a mix of registers and stack"),
        });
        let word = arch.word();
        // Whether pointers fill the registers that hold all arguments, so that they need
        // no conversion
        let plain = !on_stack && word * 8 == arch.register_bits() as usize && arch != Arch::Arm;
        (0..CALL_HELPERS.len() as u64).map(|number| {
            let served = served(number);
            Self {
                run: match (served, abi.link) {
                    (Served::Routine(Routine::Memcpy), Some(_)) if plain => serve_copy::<true>,
                    (Served::Routine(Routine::Memcpy), None) if plain => serve_copy::<false>,
                    _ => serve_group,
                },
                number,
                served,
                count: match served {
                    Served::Heap(call) => call.arguments(),
                    Served::Routine(routine) => routine.arguments(),
                    Served::Stub(_) => 0,
                },
                arguments,
                on_stack,
                second: if matches!(served, Served::Routine(routine) if routine.takes_byte()) { 0 } else { !0 },
                link: abi.link,
                stack_pointer: abi.stack_pointer,
                result: abi.result,
                word,
                pointer: if word == 8 { !0 } else { 0xFFFF_FFFF },
                register: crate::il::mask(arch.register_bits()),
                thumb: arch == Arch::Arm,
            }
        }).collect()
    }

    // Results of a calling convention with pointers of 32 bits in registers of 64
    // carry the sign
    #[inline(always)]
    fn extend(&self, result: u64) -> u64 { if self.word == 8 { result } else { result as i32 as i64 as u64 & self.register } }
}

// How the calls of a group ended, for the tests: with one pass for all lanes, with a
// quick answer for each lane, or with a lane that needed `run_call`
#[cfg(test)]
thread_local! {
    pub static ENDED: [std::cell::Cell<usize>; 3] = const { [const { std::cell::Cell::new(0) }; 3] };
}

#[inline(always)]
fn count(_way: usize) {
    #[cfg(test)]
    ENDED.with(|ended| ended[_way].set(ended[_way].get() + 1));
}

// All lanes stand at the same place now, with equal stack pointers and modes
const SERVED: Pair = Pair { first: 0, second: 0 };
const ALL: u64 = (1 << LANES) - 1;

// Some lanes still have to run the call. Those with a bit in `done` are through.
fn unfinished(done: u64) -> Pair { Pair { first: 1, second: done } }

// Serve a small copy for all lanes, which many programs perform all the time. All
// pointers fill a register, and the return address lies in a register if LINKED, or on
// the stack otherwise. `serve_group` takes everything unusual.
//
// SAFETY: as for `serve_group`
#[target_feature(enable = "avx2")]
unsafe extern "C" fn serve_copy<const LINKED: bool>(slots: *mut u64, plan: &ServePlan) -> Pair {
    let first = |slot: usize| unsafe { slots.add(slot * LANES) };
    // SAFETY: the bank holds an aligned row for each slot
    let row = |slot: usize| unsafe { _mm256_load_si256(first(slot) as *const __m256i) };
    let own = |slot: usize| unsafe { _mm256_xor_si256(row(slot), _mm256_castpd_si256(_mm256_broadcast_sd(&*(first(slot) as *const f64)))) };
    let [to, from, size, _] = plan.arguments;
    let differ = [plan.stack_pointer, MODE, from, size].into_iter().fold(own(to), |differ, slot| _mm256_or_si256(differ, own(slot)));
    // SAFETY: the row of EMU holds pointers to the lanes, and nothing else uses them
    unsafe {
        let memory = &(*(*first(EMU) as *const Emulator)).memory;
        let stack = *first(plan.stack_pointer);
        let (target, elsewhere) = match plan.link {
            Some(link) if LINKED => (Some(row(link)), own(link)),
            _ => (memory.read_group(stack as usize, 8), _mm256_setzero_si256()),
        };
        if let (Some(target), false) = (target, profile::enabled()) {
            let elsewhere = if LINKED { elsewhere } else { _mm256_xor_si256(target, _mm256_broadcastq_epi64(_mm256_castsi256_si128(target))) };
            let differ = _mm256_or_si256(differ, elsewhere);
            if *first(GROUP_TAINTED) == 0 && _mm256_testz_si256(differ, differ) != 0
                && memory.copy_small_group(*first(to) as usize, *first(from) as usize, *first(size) as usize)
            {
                let store = |slot: usize, row: __m256i| _mm256_store_si256(first(slot) as *mut __m256i, row);
                if plan.result != to { store(plan.result, row(to)); }
                store(PC, target);
                if !LINKED { store(plan.stack_pointer, _mm256_add_epi64(row(plan.stack_pointer), _mm256_set1_epi64x(8))); }
                count(0);
                return SERVED;
            }
        }
        serve_group(slots, plan)
    }
}

// Serve a call for all lanes. Returns SERVED or `unfinished`.
//
// SAFETY: `slots` leads to the registers of a group that nothing else uses meanwhile,
// and the processor needs AVX2
#[target_feature(enable = "avx2")]
pub unsafe extern "C" fn serve_group(slots: *mut u64, plan: &ServePlan) -> Pair {
    let rows = slots as *mut __m256i;
    // SAFETY: the bank holds an aligned row for each slot
    let row = |slot: usize| unsafe { _mm256_load_si256(rows.add(slot)) };
    let first = |slot: usize| unsafe { *slots.add(slot * LANES) };
    let _scope = profile::scope_at(plan.served.activity(), first(PC));
    if first(GROUP_TAINTED) != 0 { return unsafe { serve_lanes(slots, plan) }; }

    // SAFETY: each value of this row is a pointer to a lane
    let lanes = unsafe { &mut *(rows.add(EMU) as *mut [&mut Emulator; LANES]) };
    let compare = |row: __m256i, val: u64| _mm256_xor_si256(row, _mm256_set1_epi64x(val as i64));
    let stack = first(plan.stack_pointer);
    let mut differ = _mm256_or_si256(compare(row(plan.stack_pointer), stack), compare(row(MODE), first(MODE)));
    let mut values = [0; 4];
    let [mut leading, mut second] = [_mm256_setzero_si256(); 2];
    let target = if let Some(link) = plan.link {
        differ = _mm256_or_si256(differ, compare(row(link), first(link)));
        first(link)
    } else {
        let Some(own) = lanes[0].memory.read_group(stack as usize, plan.word) else { return unsafe { serve_lanes(slots, plan) } };
        let target = _mm_cvtsi128_si64(_mm256_castsi256_si128(own)) as u64;
        differ = _mm256_or_si256(differ, compare(own, target));
        target
    };
    for n in 0..plan.count {
        let (own, value) = if plan.on_stack {
            let place = stack.wrapping_add(plan.arguments[n] as u64);
            let Some(own) = lanes[0].memory.read_group(place as usize, plan.word) else { return unsafe { serve_lanes(slots, plan) } };
            (own, _mm_cvtsi128_si64(_mm256_castsi256_si128(own)) as u64)
        } else {
            (row(plan.arguments[n]), first(plan.arguments[n]))
        };
        let mut difference = compare(own, value);
        if n == 0 { leading = own; }
        if n == 1 {
            second = own;
            difference = _mm256_and_si256(difference, _mm256_set1_epi64x(plan.second as i64));
        }
        differ = _mm256_or_si256(differ, difference);
        values[n] = value & plan.pointer;
    }
    if _mm256_testz_si256(differ, differ) == 0 { return unsafe { serve_lanes(slots, plan) }; }

    // SAFETY: the same as for this function
    unsafe {
        match plan.served {
            // Many programs copy a few bytes at a time
            Served::Routine(Routine::Memcpy) if plan.pointer == plan.register && lanes[0].memory.copy_small_group(values[0] as usize, values[1] as usize, values[2] as usize) => {
                _mm256_store_si256(rows.add(plan.result), leading);
            }
            Served::Routine(routine) => {
                let second = std::mem::transmute::<__m256i, Row>(second);
                let Some(results) = Emulator::group_routine(lanes, routine, values, second) else { return serve_lanes(slots, plan) };
                let results = if plan.word == 8 { results } else { results.map(|result| plan.extend(result)) };
                _mm256_store_si256(rows.add(plan.result), std::mem::transmute::<Row, __m256i>(results));
            }
            Served::Heap(call) => {
                let Some(result) = Emulator::group_heap(lanes, call, [values[0], values[1]]) else { return serve_lanes(slots, plan) };
                if let Some(result) = result { _mm256_store_si256(rows.add(plan.result), _mm256_set1_epi64x(plan.extend(result) as i64)); }
            }
            Served::Stub(_) => return unfinished(0),
        }
        let thumb = plan.thumb && target & 1 != 0;
        _mm256_store_si256(rows.add(PC), _mm256_set1_epi64x((target & !(thumb as u64)) as i64));
        if plan.thumb { _mm256_store_si256(rows.add(MODE), _mm256_set1_epi64x(thumb as i64)); }
        if plan.link.is_none() {
            let stack = stack.wrapping_add(plan.word as u64) & plan.register;
            _mm256_store_si256(rows.add(plan.stack_pointer), _mm256_set1_epi64x(stack as i64));
        }
    }
    count(0);
    SERVED
}

// The same if the lanes disagree about something, or if the memory holds something
// unusual: each lane gets a quick answer of its own, as far as that is possible
#[inline(never)]
unsafe fn serve_lanes(slots: *mut u64, plan: &ServePlan) -> Pair {
    // SAFETY: as for `serve_group`
    let lanes = unsafe { &mut *(slots.add(EMU * LANES) as *mut [&mut Emulator; LANES]) };
    let mut done = 0;
    for (i, lane) in lanes.iter_mut().enumerate() {
        let live = lane.live_slots();
        let quick = match plan.served {
            Served::Routine(routine) => lane.quick_routine(routine, live),
            Served::Heap(call) => lane.quick_heap_call(call, live),
            Served::Stub(_) => false,
        };
        if quick {
            lane.define_result(live);
            done |= 1 << i;
        }
    }
    count(1 + (done != ALL) as usize);
    let place = |lane: &Emulator| (lane.pc(), lane.sp(), lane.regs.get(MODE));
    if done == ALL && lanes.iter().all(|lane| place(lane) == place(lanes[0])) { SERVED } else { unfinished(done) }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::arch::MipsAbi;
    use crate::emu::{EmuExit, EngineKind};
    use crate::heap::HeapCall;
    use crate::jit::group::Group;
    use crate::jit::runtime::{prepare_slots, tainted_halves};
    use crate::mmu::{Perm, PermBit, UninitMode, VirtAddr, PAGE_SIZE};
    use crate::routines::ROUTINES;
    use nightcrawler::Rng;

    const ARENA: usize = 1 << 17;
    const BUFFER: usize = 1024;
    const BACK: u64 = 0x1230;

    // An emulator with a heap, the place of three buffers, and a stack pointer
    fn base(arch: Arch, uninit: UninitMode) -> (Emulator, [u64; 3], u64) {
        let mut emu = Emulator::new(arch, 1 << 20, uninit);
        let start = emu.memory.reserve(ARENA, PAGE_SIZE).unwrap().0;
        emu.memory.set_arena(start..start + ARENA, 0x10);
        let places = [0; 3].map(|_| emu.memory.alloc(BUFFER).unwrap().0 as u64);
        let stack = emu.memory.alloc(256).unwrap().0;
        emu.memory.write_from(VirtAddr(stack), &[0; 256]).unwrap();
        emu.set_gpr(arch.abi().stack_pointer, stack as u64 + 64);
        (emu, places, stack as u64 + 64)
    }

    // Prepare a call the way the guest does
    fn call(emu: &mut Emulator, stack: u64, arguments: [u64; 4]) {
        emu.set_gpr(emu.arch.abi().stack_pointer, stack);
        emu.set_pc(0x40);
        match emu.arch.abi().link {
            Some(link) => emu.set_gpr(link, BACK),
            None => emu.write_words(stack, &[BACK]).unwrap(),
        }
        for (n, val) in arguments.into_iter().enumerate() {
            match emu.arch.argument(n) {
                Argument::Register(slot) => emu.set_gpr(slot, val),
                Argument::Stack(offset) => emu.write_words(stack + offset, &[val]).unwrap(),
            }
        }
    }

    // Serve the call of a group. Returns which way it took.
    fn serve(lanes: &mut [Emulator], plan: &ServePlan) -> (Pair, usize) {
        for lane in lanes.iter_mut() {
            prepare_slots(lane);
            lane.publish_taint();
        }
        let tainted = lanes.iter().fold(0, |all, lane| all | tainted_halves(lane.live_slots()));
        lanes[0].regs.set(GROUP_TAINTED, tainted);
        let before = ENDED.with(|ended| ended.each_ref().map(|n| n.get()));
        // SAFETY: the lanes belong to one group, and `main` checks for AVX2
        let pair = unsafe { (plan.run)(lanes[0].regs.base, plan) };
        let after = ENDED.with(|ended| ended.each_ref().map(|n| n.get()));
        (pair, (0..3).find(|&way| after[way] != before[way]).unwrap_or(2))
    }

    fn number(function: Served) -> usize { (0..CALL_HELPERS.len()).find(|&n| served(n as u64) == function).unwrap() }

    const ARCHES: [Arch; 6] = [
        Arch::Riscv64, Arch::X86_64, Arch::I386, Arch::Arm, Arch::Aarch64, Arch::Mips { abi: MipsAbi::N32, big: false },
    ];

    // Whichever way a call takes, each lane must end like a single run that goes the
    // long way through `serve_call`
    #[test]
    fn groups_serve_calls_like_single_runs() {
        let mut ways = [0; 3];
        for (arch, uninit) in ARCHES.into_iter().flat_map(|arch| [UninitMode::Off, UninitMode::Word, UninitMode::Precise].map(|mode| (arch, mode))) {
            let mut rng = Rng::new_with_seed(5);
            let mut pick = |n: usize| (rng.rng() >> 8) % n;
            let (emu, places, stack) = base(arch, uninit);
            let plans = ServePlan::all(arch, false);
            let mut lanes = emu.fork_lanes(LANES);
            let mut singles: Vec<Emulator> = (0..LANES).map(|_| emu.fork()).collect();
            // Allocations that the guest may still use, in each lane
            let mut blocks: Vec<[u64; LANES]> = Vec::new();
            for round in 0..1200 {
                if round % 200 == 0 {
                    Emulator::reset_group(&mut lanes, &emu);
                    for single in &mut singles { single.reset(&emu); }
                    blocks.clear();
                    // The third buffer stays without contents, except for its middle
                    for lane in 0..LANES {
                        for (at, size) in [(places[0], BUFFER), (places[1], BUFFER), (places[2] + 300, 200)] {
                            let shared = [0, b'a', b'A', b'b', 0x80, 0xFF, 1, b'a'];
                            let bytes: Vec<u8> = (0..size).map(|i| shared[(i * i / 7 + i / (30 + lane) + round) % 8]).collect();
                            for emu in [&mut lanes[lane], &mut singles[lane]] { emu.memory.write_from(VirtAddr(at as usize), &bytes).unwrap(); }
                        }
                    }
                }
                let plan = &plans[pick(crate::heap::HEAP + ROUTINES.len())];
                let size = [0, 1, 3, 8, 13, 28, 40, 64, 70, 200, 500][pick(11)] + pick(3);
                let place = |pick: &mut dyn FnMut(usize) -> usize| places[pick(8).min(4) % 3] + pick(60) as u64;
                let block = blocks.get(pick(blocks.len().max(1)).min(pick(200))).copied();
                let (a, b) = (place(&mut pick), place(&mut pick));
                let mut arguments = [[0u64; 4]; LANES];
                for (lane, own) in arguments.iter_mut().enumerate() {
                    *own = match plan.served {
                        Served::Heap(HeapCall::Malloc | HeapCall::Valloc | HeapCall::Pvalloc) => [size as u64, 0, 0, 0],
                        Served::Heap(HeapCall::Calloc) => [size as u64, 3, 0, 0],
                        Served::Heap(HeapCall::Memalign) => [64, size as u64, 0, 0],
                        Served::Heap(HeapCall::PosixMemalign) => [places[0], 64, size as u64, 0],
                        Served::Heap(_) => [block.map_or(0, |block| block[lane]), size as u64, 0, 0],
                        Served::Routine(routine) if routine.takes_byte() || routine == Routine::Strrchr || routine == Routine::Memrchr => {
                            [a, [0, b'a', b'b', 7][(round + lane * (round % 3)) % 4] as u64, size as u64, 0]
                        }
                        Served::Routine(Routine::Memmem) => [a, size as u64, b, 2],
                        Served::Routine(Routine::Strnlen) => [a, size as u64, 0, 0],
                        _ => [a, b, size as u64, 0],
                    };
                }
                // One lane goes its own way now and then
                if pick(4) == 0 && !matches!(plan.served, Served::Heap(HeapCall::Free | HeapCall::Realloc)) {
                    let (lane, n) = (pick(LANES), pick(plan.count));
                    arguments[lane][n] += pick(3) as u64;
                }
                for lane in 0..LANES {
                    for emu in [&mut lanes[lane], &mut singles[lane]] { call(emu, stack, arguments[lane]); }
                }
                let (pair, way) = serve(&mut lanes, plan);
                ways[way] += 1;
                let mut results = [0; LANES];
                for (i, (lane, single)) in lanes.iter_mut().zip(&mut singles).enumerate() {
                    let what = || format!("{arch:?} {uninit:?} round {round} lane {i}: {:?} {:x?}, way {way}", plan.served, arguments);
                    let expected = single.serve_call(plan.number);
                    let through = pair.first == SERVED.first || pair.second >> i & 1 != 0;
                    let got = if through { Ok(()) } else { lane.serve_call(plan.number) };
                    assert_eq!(got, expected, "{}", what());
                    assert_eq!(lane.regs.save(), single.regs.save(), "{}", what());
                    assert_eq!(lane.memory.first_difference(&single.memory), None, "{}", what());
                    results[i] = if expected.is_ok() { single.regs.get(arch.abi().result) & plan.pointer } else { 0 };
                }
                match plan.served {
                    Served::Heap(HeapCall::Free) => blocks.retain(|&kept| Some(kept) != block),
                    Served::Heap(HeapCall::Realloc) => {
                        blocks.retain(|&kept| Some(kept) != block);
                        if !results.contains(&0) { blocks.push(results); }
                    }
                    Served::Heap(HeapCall::Malloc | HeapCall::Calloc) if !results.contains(&0) => blocks.push(results),
                    _ => {}
                }
            }
        }
        assert!(ways.iter().all(|&n| n > 500), "{ways:?}");
    }

    // These calls make up most of those that programs perform. Each one must take the
    // quick way, or groups lose their lead: SHA-256 once fell to a fifth of the speed
    // of single runs, only because the quick way refused a copy with an overlap.
    #[test]
    fn one_pass_serves_equal_calls_of_a_group() {
        for arch in ARCHES {
            let (emu, [one, two, fresh], stack) = base(arch, UninitMode::Word);
            let plans = ServePlan::all(arch, false);
            let mut lanes = emu.fork_lanes(LANES);
            for (i, lane) in lanes.iter_mut().enumerate() {
                let mut bytes = vec![b'a' + i as u8; BUFFER];
                bytes[40 + i] = 0;
                for at in [one, two] { lane.memory.write_from(VirtAddr(at as usize), &bytes).unwrap(); }
            }
            use Routine::*;
            let routine = |routine| number(Served::Routine(routine));
            let heap = |call| number(Served::Heap(call));
            for (function, arguments) in [
                (routine(Memcpy), [one + 4, one, 28]), (routine(Memcpy), [one, one + 4, 28]), (routine(Memcpy), [one + 1, two + 6, 300]),
                (routine(Memcpy), [one + 8, one, 300]), (routine(Memcpy), [fresh + 3, two, 30]), (routine(Mempcpy), [one, two, 9]),
                (routine(Memcpy), [one, two, 0]), (routine(Memset), [fresh + 100, 7, 99]), (routine(Memcmp), [one + 3, two, 200]),
                (routine(Strlen), [one + 5, 0, 0]), (routine(Strnlen), [one + 5, 20, 0]), (routine(Strcmp), [one, two, 0]),
                (routine(Strncmp), [one + 1, two, 4]), (routine(Strcasecmp), [one, two + 1, 0]), (routine(Strchr), [one, b'b' as u64, 0]),
                (routine(Strchrnul), [one, b'x' as u64, 0]), (routine(Memchr), [one, b'c' as u64, 100]),
                (heap(HeapCall::Malloc), [24, 0, 0]), (heap(HeapCall::Calloc), [5, 9, 0]), (heap(HeapCall::Realloc), [fresh, 2000, 0]),
                (heap(HeapCall::Realloc), [0, 20, 0]), (heap(HeapCall::Free), [two, 0, 0]), (heap(HeapCall::Free), [0, 0, 0]),
            ] {
                for lane in &mut lanes { call(lane, stack, [arguments[0], arguments[1], arguments[2], 0]); }
                let (pair, way) = serve(&mut lanes, &plans[function]);
                assert_eq!((pair.first, way), (SERVED.first, 0), "{arch:?} {:?} {arguments:x?}", plans[function].served);
                assert!(lanes.iter().all(|lane| lane.pc() == BACK));
            }
        }
    }

    // Undefined bits in a register that a call does not use change nothing, and those in
    // an argument leave the call to the long way
    #[test]
    fn undefined_registers_matter_only_as_arguments() {
        let (emu, [one, two, _], stack) = base(Arch::Riscv64, UninitMode::Word);
        let plan = &ServePlan::all(Arch::Riscv64, false)[number(Served::Routine(Routine::Memcpy))];
        for (slot, served) in [(20, true), (10, false), (12, false), (1, false)] {
            let mut lanes = emu.fork_lanes(LANES);
            for lane in &mut lanes {
                lane.memory.write_from(VirtAddr(one as usize), &[1; 64]).unwrap();
                call(lane, stack, [two, one, 64, 0]);
            }
            lanes[2].taint.set(slot, 1, one as usize);
            let (pair, _) = serve(&mut lanes, plan);
            assert_eq!(pair.first == SERVED.first, served, "slot {slot}");
            assert_eq!(pair.second >> 2 & 1 != 0, false, "slot {slot}");
        }
    }

    // The same through generated code: a loop that moves an array by one entry, as
    // SHA-256 does with its state
    #[test]
    fn a_loop_of_copies_stays_in_vector_code() {
        const COUNT: u64 = 50;
        let program: [u32; 8] = [
            0x0044_0513, // addi a0, s0, 4
            0x0004_0593, // mv a1, s0
            0x01C0_0613, // li a2, 28
            0x0100_00EF, // jal ra, +16
            0xFFF4_8493, // addi s1, s1, -1
            0xFE04_96E3, // bnez s1, -20
            0x0000_0073, // ecall
            0x0000_8067, // ret
        ];
        let (mut emu, [one, ..], _) = base(Arch::Riscv64, UninitMode::Word);
        let code: Vec<u8> = program.iter().flat_map(|word| word.to_le_bytes()).collect();
        let at = emu.memory.reserve(code.len(), 16).unwrap();
        emu.memory.map(at, code.len(), &code, Perm(PermBit::Read as u8 | PermBit::Execute as u8)).unwrap();
        emu.routine_calls.insert(at.0 + 28, Routine::Memcpy);
        emu.memory.write_from(VirtAddr(one as usize), &std::array::from_fn::<u8, 64, _>(|i| i as u8)).unwrap();
        emu.set_pc(at.0 as u64);
        emu.set_gpr(8, one);
        emu.set_gpr(9, COUNT);
        emu.engine = EngineKind::Jit;
        let mut group = Group::new(&emu);
        for (i, lane) in group.lanes.iter_mut().enumerate() { lane.memory.write_from(VirtAddr(one as usize), &[i as u8 + 100]).unwrap(); }
        let before = ENDED.with(|ended| ended.each_ref().map(|n| n.get()));
        assert_eq!(group.run(|_, _, exit| Some(exit)), std::array::from_fn(|_| EmuExit::Syscall));
        let after = ENDED.with(|ended| ended.each_ref().map(|n| n.get()));
        assert_eq!(std::array::from_fn::<usize, 3, _>(|way| after[way] - before[way]), [COUNT as usize, 0, 0]);
        for (i, lane) in group.lanes.iter().enumerate() {
            let mut single = emu.fork();
            single.memory.write_from(VirtAddr(one as usize), &[i as u8 + 100]).unwrap();
            assert_eq!(single.run(), EmuExit::Syscall);
            assert_eq!(lane.memory.first_difference(&single.memory), None, "lane {i}");
            assert_eq!((lane.regs.save(), lane.instret), (single.regs.save(), single.instret), "lane {i}");
        }
    }
}
