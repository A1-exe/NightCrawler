// Registers of a lane, and the undefined bits in them.
//
// Every architecture keeps its registers in the same numbered slots of 64 bits.
// The lanes of a group interleave: slot 0 of every lane comes first, then slot 1
// of every lane, and so on. One 256-bit load then reads a register of four
// lanes.

use std::sync::Arc;

use crate::coverage::MAP_SIZE;
use crate::host::Pages;

// Slots 0 to 31 hold the general registers. RISC-V and MIPS leave zero in slot
// 0, and AArch64 keeps its stack pointer in slot 31.
pub const PC: usize = 32;
// Operation and operands that produced the condition flags (see il/flags.rs)
pub const CC_OP: usize = 33;
pub const CC_A: usize = 34;
pub const CC_B: usize = 35;
pub const CC_C: usize = 36;
// Thread pointer of architectures that keep it outside the general registers,
// and the second segment base of x86
pub const TLS: usize = 37;
pub const TLS2: usize = 38;
// Product and remainder registers of MIPS
pub const HI: usize = 39;
pub const LO: usize = 40;
// Floating-point control and status bits that the host register cannot hold
pub const FPCR: usize = 41;
pub const FPSR: usize = 42;
// Address after the instruction that stopped with a system call
pub const NEXT_PC: usize = 43;
// Decoder state that selects among translations of one address, such as Thumb
pub const MODE: usize = 44;
// Address, size and value of the last load-linked instruction. The address is
// all ones without a reservation.
pub const RESERVED: usize = 45;
pub const RESERVED_SIZE: usize = 46;
// Flags of x86 outside the arithmetic ones, such as the direction flag
pub const EFLAGS: usize = 47;
// Free for instructions that need a register of their own
pub const SCRATCH: usize = 48;
// The GE flags of 32-bit ARM code, as a mask of bytes, and the flags of its last
// floating-point comparison
pub const GE: usize = 49;
pub const CC_D: usize = 50;
// Floating-point and vector registers: 32 pairs of slots, low half first
pub const FP: usize = 64;

// Slots that hold guest state and may carry undefined bits
pub const SLOTS: usize = 128;

// The remaining slots serve generated code (see jit/runtime.rs)
pub const HOST_SLOTS: usize = 128;
// Control and status register of the host's SSE unit while guest code runs
pub const MXCSR: usize = SLOTS;
pub const MXCSR_DEFAULT: u64 = 0x1F80;

// Hashed edges that the lanes counted in their last run
#[repr(C)]
pub struct Touched {
    pub len: usize,
    pub list: [u16; MAP_SIZE],
}

// Host memory for the registers and the edge counters of a group
pub struct Bank {
    pages: Pages,
    pub lanes: usize,
}

impl Bank {
    pub fn new(lanes: usize) -> Arc<Self> {
        assert!(lanes.is_power_of_two());
        let len = ((SLOTS + HOST_SLOTS) * 8 + MAP_SIZE) * lanes + size_of::<Touched>();
        Arc::new(Self { pages: Pages::new(len), lanes })
    }

    fn slots(&self, lane: usize) -> *mut u64 {
        unsafe { (self.pages.base as *mut u64).add(lane) }
    }

    // Counter of edge 0. The counters of the lanes lie next to each other.
    pub fn counts(&self, lane: usize) -> *mut u8 {
        unsafe { self.pages.base.add((SLOTS + HOST_SLOTS) * 8 * self.lanes + lane) }
    }

    // Hashed edges that any lane visited
    pub fn touched(&self) -> *mut Touched {
        unsafe { self.counts(0).add(MAP_SIZE * self.lanes) as *mut Touched }
    }
}

// The registers of one lane
pub struct Registers {
    bank: Arc<Bank>,
    pub base: *mut u64,
    lanes: usize,
}

// SAFETY: `base` leads into `bank`. A lane touches only its own slots, and one
// host thread at a time uses a group.
unsafe impl Send for Registers {}
unsafe impl Sync for Registers {}

impl Registers {
    pub fn new(bank: &Arc<Bank>, lane: usize) -> Self {
        Self { base: bank.slots(lane), lanes: bank.lanes, bank: bank.clone() }
    }

    pub fn bank(&self) -> &Arc<Bank> {
        &self.bank
    }

    // Where a slot lives, for code that keeps a pointer to it
    pub fn slot_address(&self, slot: usize) -> *mut u64 {
        assert!(slot < SLOTS + HOST_SLOTS);
        unsafe { self.base.add(slot * self.lanes) }
    }

    #[inline(always)]
    pub fn get(&self, slot: usize) -> u64 {
        assert!(slot < SLOTS + HOST_SLOTS);
        unsafe { *self.base.add(slot * self.lanes) }
    }

    #[inline(always)]
    pub fn set(&mut self, slot: usize, val: u64) {
        assert!(slot < SLOTS + HOST_SLOTS);
        unsafe { *self.base.add(slot * self.lanes) = val; }
    }

    // Set a slot of all four lanes of a group. Any lane serves as `self`.
    #[inline(always)]
    pub fn set_row(&mut self, slot: usize, val: u64) {
        assert!(slot < SLOTS + HOST_SLOTS && self.lanes == 4);
        // SAFETY: the bank holds a row of four values for each slot
        unsafe { *(self.bank.slots(0) as *mut [u64; 4]).add(slot) = [val; 4]; }
    }

    // All guest state, including the floating-point environment
    pub fn save(&self) -> Vec<u64> {
        (0..=SLOTS).map(|slot| self.get(slot)).collect()
    }

    pub fn load(&mut self, saved: &[u64]) {
        for (slot, &val) in saved.iter().enumerate() { self.set(slot, val); }
    }
}

// Undefined bits of the registers (see il/taint.rs)
#[derive(Clone)]
pub struct Taint {
    // Slots with undefined bits. All others have zeros in `bits`.
    live: u128,
    // The same for the vector registers of RISC-V, which keep the bits themselves
    live_v: u32,
    bits: [u64; SLOTS],
    // Address of the memory that each undefined value came from
    origins: [usize; SLOTS + 32],
}

impl Taint {
    pub fn new() -> Self {
        Self { live: 0, live_v: 0, bits: [0; SLOTS], origins: [0; SLOTS + 32] }
    }

    // Whether any of these slots holds undefined bits
    pub fn overlaps(&self, slots: u128) -> bool { self.live & slots != 0 }

    #[inline(always)]
    pub fn any(&self) -> bool {
        self.live != 0 || self.live_v != 0
    }

    // The slots and vector registers that hold undefined bits
    pub fn live(&self) -> (u128, u32) { (self.live, self.live_v) }

    // Whether a slot or vector register gained undefined bits since `live`
    pub fn added_since(&self, (live, live_v): (u128, u32)) -> bool {
        self.live & !live != 0 || self.live_v & !live_v != 0
    }

    pub fn reset(&mut self, other: &Self) {
        if self.any() || other.any() { self.clone_from(other); }
    }

    #[inline(always)]
    pub fn get(&self, slot: usize) -> u64 { self.bits[slot] }
    pub fn origin(&self, slot: usize) -> usize { self.origins[slot] }

    #[inline(always)]
    pub fn set(&mut self, slot: usize, bits: u64, origin: usize) {
        self.bits[slot] = bits;
        if bits != 0 {
            self.live |= 1 << slot;
            self.origins[slot] = origin;
        } else {
            self.live &= !(1 << slot);
        }
    }

    // Declare everything defined that came from one address
    pub fn forget_origin(&mut self, origin: usize) {
        for slot in 0..SLOTS {
            if self.bits[slot] != 0 && self.origins[slot] == origin { self.set(slot, 0, 0); }
        }
    }

    // Declare every slot outside of `slots` defined
    pub fn keep_only(&mut self, slots: u128) {
        let mut gone = self.live & !slots;
        while gone != 0 {
            self.bits[gone.trailing_zeros() as usize] = 0;
            gone &= gone - 1;
        }
        self.live &= slots;
    }

    // Integer registers of RISC-V
    pub fn x(&self, reg: usize) -> u64 { self.bits[reg] }
    pub fn origin_x(&self, reg: usize) -> usize { self.origins[reg] }
    pub fn set_x(&mut self, reg: usize, bits: u64, origin: usize) {
        if reg != 0 { self.set(reg, bits, origin); }
    }

    // Floating-point registers
    pub fn f(&self, reg: usize) -> u128 {
        (self.bits[FP + 2 * reg + 1] as u128) << 64 | self.bits[FP + 2 * reg] as u128
    }

    pub fn origin_f(&self, reg: usize) -> usize {
        let low = FP + 2 * reg;
        self.origins[if self.bits[low] != 0 { low } else { low + 1 }]
    }

    pub fn set_f(&mut self, reg: usize, bits: u128, origin: usize) {
        self.set(FP + 2 * reg, bits as u64, origin);
        self.set(FP + 2 * reg + 1, (bits >> 64) as u64, origin);
    }

    // Vector registers of RISC-V
    pub fn any_vector(&self) -> bool { self.live_v != 0 }
    pub fn v(&self, reg: usize) -> bool { self.live_v >> reg & 1 != 0 }
    pub fn origin_v(&self, reg: usize) -> usize { self.origins[SLOTS + reg] }
    pub fn set_v(&mut self, reg: usize, undefined: bool, origin: usize) {
        if undefined {
            self.live_v |= 1 << reg;
            self.origins[SLOTS + reg] = origin;
        } else {
            self.live_v &= !(1 << reg);
        }
    }
}
