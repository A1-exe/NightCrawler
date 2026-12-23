// The machine behind an external snapshot (see snapshot.rs).
//
// NightCrawler emulates no kernel, no devices and no interrupts. Code from a
// kernel or from firmware still runs, as long as it only computes: this module
// keeps the control registers that such code reads and writes, answers accesses
// to devices with fixed values or with input, and replaces functions that would
// sleep, print or stop the machine. Everything beyond that ends the case with a
// report that names what the snapshot lacks. It never guesses a value.

use std::collections::HashSet;
use std::ops::Range;
use std::path::PathBuf;
use std::sync::atomic::{AtomicUsize, Ordering::Relaxed};
use std::sync::Mutex;

use crate::arch::{Arch, Argument};
use crate::emu::{EmuExit, Emulator};
use crate::hash::FastMap;
use crate::il::{sext, Builder, Helper, HelperFn};
use crate::mmu::{Perm, PermBit, VirtAddr, PAGE_SIZE};
use crate::state::{EFLAGS, MODE, PC, SCRATCH, TLS, TLS2};

// Which rules apply to the code of a snapshot
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Kind { User, Kernel, Firmware }

// Whose calling convention and system calls the code uses
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum System { Linux, Windows, None }

// What a read of a device returns. Writes to devices have no effect.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Answer {
    Value(u64),
    // The next bytes of the input: this many, or as many as the access asks for if
    // this is zero. The case ends in front of a read that the input cannot serve.
    Input(usize),
}

#[derive(Clone, Debug)]
pub struct Device {
    pub range: Range<u64>,
    pub answer: Answer,
}

// What happens instead of a function. Numbers name arguments, counted from zero.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Action {
    // Return this value at once
    Return(u64),
    // The function reports an error that ends the system or the program
    Abort,
    // Allocate as many bytes as an argument says
    Allocate { size: usize, zero: Zero },
    // Move a block to a new one of another size
    Reallocate { pointer: usize, size: usize, zero: Zero },
    // Free the block that an argument points to, and return this value
    Free { pointer: usize, result: u64 },
    // Return the size of a block
    Size { pointer: usize },
}

// Whether new memory holds zeros
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Zero {
    Always,
    Never,
    // If an argument has any of these bits, or if it has none of them
    If(usize, u64),
    Unless(usize, u64),
    // If the allocation flags of Linux in this argument say so. Some kernels pass
    // a pointer or zero there, and the flags in the next one.
    Gfp(usize),
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Stub {
    pub at: u64,
    pub action: Action,
    // Bytes of arguments that the function removes from the stack, as most
    // functions of 32-bit Windows do
    pub pops: u64,
}

// Most stubs of a snapshot (see `heap::CALL_HELPERS`)
pub const MAX_STUBS: usize = 128;

// An instruction that may fault on purpose, and where the kernel goes on then
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Repair {
    pub at: u64,
    pub target: u64,
    // Type and operands, as the architecture defines them
    pub data: u32,
}

// A trap that the kernel placed for BUG or WARN
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Bug {
    pub at: u64,
    // Whether the kernel goes on after it
    pub warning: bool,
}

// Memory that may hold code and data at once, and what the snapshot has there. The
// contents may be shorter than the range, and zeros follow then.
#[derive(Debug)]
pub struct Open {
    pub range: Range<u64>,
    pub contents: Vec<u8>,
}

#[derive(Debug)]
pub struct Machine {
    pub kind: Kind,
    pub system: System,
    // Directory of the snapshot
    pub directory: PathBuf,
    // Symbols by address
    pub symbols: Vec<(u64, String)>,
    // Memory that the machine had but the snapshot lacks, in ascending order
    pub absent: Vec<Range<u64>>,
    pub devices: Vec<Device>,
    pub stubs: Vec<Stub>,
    // Addresses that the snapshot leaves free. All memory that the emulator hands
    // out lies there.
    pub room: Range<u64>,
    // Both in the order of their addresses
    pub repairs: Vec<Repair>,
    pub bugs: Vec<Bug>,
    // Whether this is an ARM processor of the M profile, such as a Cortex-M
    pub m_profile: bool,
    // Memory of a kernel or of firmware that the guest may both write and run, and
    // the instructions that turned up there, in the order of their discovery (see
    // `Emulator::find_code`)
    pub open: Vec<Open>,
    pub code: Mutex<Vec<(u64, u8)>>,
    pub code_count: AtomicUsize,
    // Pages that some case missed, so that the file `missing` names each one once
    pub missed: Mutex<HashSet<u64>>,
}

impl Machine {
    pub fn privileged(&self) -> bool { self.kind != Kind::User }

    pub fn stub_at(&self, pc: u64) -> Option<usize> { self.stubs.iter().position(|stub| stub.at == pc) }

    // The address of a symbol. The name of its module, as in ntdll!RtlAllocateHeap,
    // may be missing.
    pub fn symbol(&self, name: &str) -> Option<u64> {
        let exact = self.symbols.iter().find(|(_, found)| found == name);
        exact.or_else(|| self.symbols.iter().find(|(_, found)| plain_name(found) == name)).map(|&(at, _)| at)
    }

    // The symbol at or below an address, and the distance to it
    pub fn nearest(&self, addr: u64) -> Option<(&str, u64)> {
        const FARTHEST: u64 = 1 << 20;
        let at = self.symbols.partition_point(|&(start, _)| start <= addr).checked_sub(1)?;
        let (start, name) = &self.symbols[at];
        (addr - start < FARTHEST).then_some((name, addr - start))
    }

    pub fn lacks(&self, addr: u64) -> bool {
        let at = self.absent.partition_point(|range| range.end <= addr);
        self.absent.get(at).is_some_and(|range| range.start <= addr)
    }

    // What the snapshot holds at an address of open memory. Later ranges replace
    // earlier ones.
    pub fn original(&self, addr: u64) -> Option<u8> {
        let open = self.open.iter().rev().find(|open| open.range.contains(&addr))?;
        Some(open.contents.get((addr - open.range.start) as usize).copied().unwrap_or(0))
    }

    pub fn is_open(&self, addr: u64) -> bool { self.open.iter().any(|open| open.range.contains(&addr)) }

    // Tell the capture script which page a case missed
    pub fn note_missing(&self, addr: u64) {
        use std::io::Write;
        let page = addr & !(PAGE_SIZE as u64 - 1);
        if !self.missed.lock().unwrap().insert(page) { return; }
        let file = std::fs::OpenOptions::new().append(true).create(true).open(self.directory.join("missing"));
        // Without the file, the report still names the page
        if let Ok(mut file) = file { let _ = writeln!(file, "{page:#x}"); }
    }
}

// ---- Control registers ----

// Values of control registers by number, and the position in the input of devices
#[derive(Clone, Debug, Default)]
pub struct Control {
    values: FastMap<u64, u64>,
    pub taken: usize,
    changed: bool,
}

impl Control {
    pub fn reset(&mut self, other: &Self) {
        self.taken = other.taken;
        if self.changed { self.clone_from(other); }
    }

    pub fn get(&self, id: u64) -> Option<u64> { self.values.get(&id).copied() }

    pub fn set(&mut self, id: u64, val: u64) {
        if self.values.insert(id, val) != Some(val) { self.changed = true; }
    }

    // The state from which cases start does not count as a change
    pub fn settle(&mut self) { self.changed = false; }
}

// Numbers of the control registers of x86. Model-specific registers follow from
// MSR on.
pub const CR0: u64 = 0;
pub const DR0: u64 = 0x10;
pub const XCR0: u64 = 0x20;
// Segment registers, in the order of the instructions
pub const ES: u64 = 0x30;
pub const MSR: u64 = 1 << 32;
const EFER: u64 = MSR | 0xC000_0080;
const FS_BASE: u64 = MSR | 0xC000_0100;
const GS_BASE: u64 = MSR | 0xC000_0101;
pub const KERNEL_GS_BASE: u64 = MSR | 0xC000_0102;
const TIME_STAMP: u64 = MSR | 0x10;
// What RDTSCP returns besides the time: the number of the processor
pub const TIME_STAMP_AUX: u64 = MSR | 0xC000_0103;
// Interrupt flag and access flag of x86
pub const IF: u64 = 1 << 9;
pub const AC: u64 = 1 << 18;

// AArch64 numbers its registers by the fields of MRS and MSR
pub const fn aarch64_id(op0: u64, op1: u64, crn: u64, crm: u64, op2: u64) -> u64 {
    (op0 & 1) << 14 | op1 << 11 | crn << 7 | crm << 3 | op2
}
pub const DAIF: u64 = aarch64_id(3, 3, 4, 2, 1);
pub const PAN: u64 = aarch64_id(3, 0, 4, 2, 3);
// Block size of DC ZVA
pub const ZERO_SIZE: u64 = aarch64_id(3, 3, 0, 0, 7);
// The generic timer: the physical and the virtual count
const COUNTS: [u64; 4] = [aarch64_id(3, 3, 14, 0, 1), aarch64_id(3, 3, 14, 0, 2), aarch64_id(3, 3, 14, 0, 5), aarch64_id(3, 3, 14, 0, 6)];

// 32-bit ARM: the control bits of CPSR, SPSR, the registers of coprocessor 15,
// and the special registers of the M profile
pub const CPSR: u64 = 1;
pub const SPSR: u64 = 2;
pub const fn arm_id(op1: u64, crn: u64, crm: u64, op2: u64) -> u64 { 1 << 20 | op1 << 12 | crn << 8 | crm << 4 | op2 }
pub const SPECIAL: u64 = 0x200;
const PRIMASK: u64 = SPECIAL | 16;
const FAULTMASK: u64 = SPECIAL | 19;

// MIPS: number and selection of a register of coprocessor 0
pub const fn mips_id(register: u64, select: u64) -> u64 { register << 3 | select }
pub const STATUS: u64 = mips_id(12, 0);
const COUNT: u64 = mips_id(9, 0);
const USER_LOCAL: u64 = mips_id(4, 2);

const X86_NAMES: [(&str, u64); 19] = [
    ("cr0", CR0), ("cr2", 2), ("cr3", 3), ("cr4", 4), ("cr8", 8), ("efer", EFER), ("k_gs_base", KERNEL_GS_BASE),
    ("xcr0", XCR0), ("dr0", DR0), ("dr6", DR0 + 6), ("dr7", DR0 + 7), ("tsc", TIME_STAMP),
    ("tsc_aux", TIME_STAMP_AUX), ("es", ES), ("cs", ES + 1), ("ss", ES + 2), ("ds", ES + 3), ("fs", ES + 4), ("gs", ES + 5),
];
const AARCH64_NAMES: [(&str, u64); 33] = [
    ("sp_el0", aarch64_id(3, 0, 4, 1, 0)), ("sp_el1", aarch64_id(3, 4, 4, 1, 0)), ("daif", DAIF),
    ("spsel", aarch64_id(3, 0, 4, 2, 0)), ("currentel", aarch64_id(3, 0, 4, 2, 2)), ("pan", aarch64_id(3, 0, 4, 2, 3)),
    ("tpidr_el1", aarch64_id(3, 0, 13, 0, 4)), ("tpidr_el2", aarch64_id(3, 4, 13, 0, 2)),
    ("tpidrro_el0", aarch64_id(3, 3, 13, 0, 3)), ("contextidr_el1", aarch64_id(3, 0, 13, 0, 1)),
    ("sctlr_el1", aarch64_id(3, 0, 1, 0, 0)), ("actlr_el1", aarch64_id(3, 0, 1, 0, 1)), ("cpacr_el1", aarch64_id(3, 0, 1, 0, 2)),
    ("ttbr0_el1", aarch64_id(3, 0, 2, 0, 0)), ("ttbr1_el1", aarch64_id(3, 0, 2, 0, 1)), ("tcr_el1", aarch64_id(3, 0, 2, 0, 2)),
    ("spsr_el1", aarch64_id(3, 0, 4, 0, 0)), ("elr_el1", aarch64_id(3, 0, 4, 0, 1)),
    ("esr_el1", aarch64_id(3, 0, 5, 2, 0)), ("far_el1", aarch64_id(3, 0, 6, 0, 0)), ("par_el1", aarch64_id(3, 0, 7, 4, 0)),
    ("mair_el1", aarch64_id(3, 0, 10, 2, 0)), ("vbar_el1", aarch64_id(3, 0, 12, 0, 0)),
    ("midr_el1", aarch64_id(3, 0, 0, 0, 0)), ("mpidr_el1", aarch64_id(3, 0, 0, 0, 5)),
    ("cntkctl_el1", aarch64_id(3, 0, 14, 1, 0)), ("cntv_ctl_el0", aarch64_id(3, 3, 14, 3, 1)), ("cntv_cval_el0", aarch64_id(3, 3, 14, 3, 2)),
    ("cntp_ctl_el0", aarch64_id(3, 3, 14, 2, 1)), ("cntp_cval_el0", aarch64_id(3, 3, 14, 2, 2)),
    ("mdscr_el1", aarch64_id(2, 0, 0, 2, 2)), ("amair_el1", aarch64_id(3, 0, 10, 3, 0)), ("csselr_el1", aarch64_id(3, 2, 0, 0, 0)),
];
const ARM_NAMES: [(&str, u64); 24] = [
    ("midr", arm_id(0, 0, 0, 0)), ("mpidr", arm_id(0, 0, 0, 5)), ("sctlr", arm_id(0, 1, 0, 0)), ("actlr", arm_id(0, 1, 0, 1)),
    ("cpacr", arm_id(0, 1, 0, 2)), ("ttbr0", arm_id(0, 2, 0, 0)), ("ttbr1", arm_id(0, 2, 0, 1)), ("ttbcr", arm_id(0, 2, 0, 2)),
    ("dacr", arm_id(0, 3, 0, 0)), ("dfsr", arm_id(0, 5, 0, 0)), ("ifsr", arm_id(0, 5, 0, 1)), ("dfar", arm_id(0, 6, 0, 0)),
    ("ifar", arm_id(0, 6, 0, 2)), ("vbar", arm_id(0, 12, 0, 0)), ("contextidr", arm_id(0, 13, 0, 1)), ("tpidrprw", arm_id(0, 13, 0, 4)),
    ("spsr", SPSR), ("msp", SPECIAL | 8), ("psp", SPECIAL | 9), ("primask", PRIMASK), ("basepri", SPECIAL | 17),
    ("basepri_max", SPECIAL | 18), ("faultmask", FAULTMASK), ("control", SPECIAL | 20),
];
const RISCV_NAMES: [(&str, u64); 31] = [
    ("sstatus", 0x100), ("sie", 0x104), ("stvec", 0x105), ("scounteren", 0x106), ("senvcfg", 0x10A), ("sscratch", 0x140), ("sepc", 0x141),
    ("scause", 0x142), ("stval", 0x143), ("sip", 0x144), ("stimecmp", 0x14D), ("satp", 0x180), ("mstatus", 0x300), ("misa", 0x301),
    ("medeleg", 0x302), ("mideleg", 0x303), ("mie", 0x304), ("mtvec", 0x305), ("mcounteren", 0x306), ("menvcfg", 0x30A),
    ("mscratch", 0x340), ("mepc", 0x341), ("mcause", 0x342), ("mtval", 0x343), ("mip", 0x344), ("pmpcfg0", 0x3A0), ("pmpaddr0", 0x3B0),
    ("mvendorid", 0xF11), ("marchid", 0xF12), ("mimpid", 0xF13), ("mhartid", 0xF14),
];
const MIPS_NAMES: [(&str, u64); 16] = [
    ("index", mips_id(0, 0)), ("context", mips_id(4, 0)), ("pagemask", mips_id(5, 0)), ("wired", mips_id(6, 0)),
    ("badvaddr", mips_id(8, 0)), ("entryhi", mips_id(10, 0)), ("compare", mips_id(11, 0)), ("status", STATUS),
    ("cause", mips_id(13, 0)), ("epc", mips_id(14, 0)), ("prid", mips_id(15, 0)), ("ebase", mips_id(15, 1)),
    ("config", mips_id(16, 0)), ("xcontext", mips_id(20, 0)), ("errorepc", mips_id(30, 0)), ("kscratch1", mips_id(31, 2)),
];

fn names(arch: Arch) -> &'static [(&'static str, u64)] {
    match arch {
        Arch::X86_64 | Arch::I386 => &X86_NAMES,
        Arch::Aarch64 => &AARCH64_NAMES,
        Arch::Arm => &ARM_NAMES,
        Arch::Riscv64 | Arch::Riscv32 => &RISCV_NAMES,
        Arch::Mips { .. } => &MIPS_NAMES,
    }
}

// The name of a symbol without that of its module
pub fn plain_name(symbol: &str) -> &str { symbol.split_once('!').map_or(symbol, |(_, name)| name) }

// Turn bytes into a number in the byte order of the guest
fn number(arch: Arch, bytes: &[u8]) -> u64 {
    let fold = |acc: u64, &byte: &u8| acc << 8 | byte as u64;
    if arch.big_endian() { bytes.iter().fold(0, fold) } else { bytes.iter().rev().fold(0, fold) }
}

// Read numbers out of a name such as s3_0_c13_c0_4, where `form` is s*_*_c*_c*_*
fn numbers<const N: usize>(name: &str, form: &str) -> Option<[u64; N]> {
    let mut found = [0; N];
    let (mut rest, mut parts) = (name, form.split('*'));
    rest = rest.strip_prefix(parts.next()?)?;
    for (number, part) in found.iter_mut().zip(parts) {
        let end = if part.is_empty() { rest.len() } else { rest.find(part)? };
        *number = rest[..end].parse().ok()?;
        rest = &rest[end + part.len()..];
    }
    rest.is_empty().then_some(found)
}

// Number of a control register, by its name or by the fields of the instruction
// that reads it
pub fn control_id(arch: Arch, name: &str) -> Option<u64> {
    if let Some(&(_, id)) = names(arch).iter().find(|(known, _)| *known == name) { return Some(id); }
    match arch {
        Arch::X86_64 | Arch::I386 => name.strip_prefix("msr_").and_then(|hex| u64::from_str_radix(hex, 16).ok()).map(|id| MSR | id),
        Arch::Aarch64 => {
            numbers::<5>(name, "s*_*_c*_c*_*").map(|[op0, op1, crn, crm, op2]| aarch64_id(op0, op1, crn, crm, op2))
        }
        Arch::Arm => numbers::<4>(name, "p15_*_c*_c*_*").map(|[op1, crn, crm, op2]| arm_id(op1, crn, crm, op2)),
        Arch::Riscv64 | Arch::Riscv32 => name.strip_prefix("csr_").and_then(|hex| u64::from_str_radix(hex, 16).ok()),
        Arch::Mips { .. } => numbers::<2>(name, "cp0_*_*").map(|[register, select]| mips_id(register, select)),
    }
}

// The name under which a file of registers lists a control register
pub fn control_name(arch: Arch, id: u64) -> String {
    if let Some(&(name, _)) = names(arch).iter().find(|&&(_, known)| known == id) { return name.to_string(); }
    match arch {
        Arch::X86_64 | Arch::I386 if id >= MSR => format!("msr_{:x}", id - MSR),
        Arch::X86_64 | Arch::I386 if id >= DR0 => format!("dr{}", id - DR0),
        Arch::X86_64 | Arch::I386 => format!("cr{id}"),
        Arch::Aarch64 => format!("s{}_{}_c{}_c{}_{}", 2 | id >> 14 & 1, id >> 11 & 7, id >> 7 & 15, id >> 3 & 15, id & 7),
        Arch::Arm if id >= 1 << 20 => format!("p15_{}_c{}_c{}_{}", id >> 12 & 7, id >> 8 & 15, id >> 4 & 15, id & 7),
        Arch::Arm if id == CPSR => "cpsr".to_string(),
        Arch::Arm => format!("special_{}", id - SPECIAL),
        Arch::Riscv64 | Arch::Riscv32 => format!("csr_{id:x}"),
        Arch::Mips { .. } => format!("cp0_{}_{}", id >> 3, id & 7),
    }
}

// Helpers for front ends. The arguments are the number of the control register
// and the slot of the general register, or NOWHERE. RISC-V has its own.
pub const NOWHERE: u64 = 128;

pub fn read_control(emu: &mut Emulator, [id, slot, _]: [u64; 3]) -> Result<(), EmuExit> {
    let val = emu.control(id)?;
    if slot != NOWHERE { emu.set_gpr(slot as usize, val); }
    Ok(())
}

pub fn write_control(emu: &mut Emulator, [id, slot, _]: [u64; 3]) -> Result<(), EmuExit> {
    let val = if slot == NOWHERE { 0 } else { emu.regs.get(slot as usize) };
    emu.set_control(id, val)
}

// Add the bits of a control register to a general one
pub fn join_control(emu: &mut Emulator, [id, slot, _]: [u64; 3]) -> Result<(), EmuExit> {
    let val = emu.control(id)?;
    emu.regs.set(slot as usize, emu.regs.get(slot as usize) | val);
    Ok(())
}

// Write the lower half of CPSR out of SCRATCH. `fields` has bit 0 for the lowest
// byte and bit 1 for the next one.
pub fn write_status(emu: &mut Emulator, [fields, ..]: [u64; 3]) -> Result<(), EmuExit> {
    // The mode, which selects other registers, and the byte order
    const FIXED: u64 = 0x21F;
    let old = emu.control(CPSR)?;
    let bits = if fields & 1 != 0 { 0xDF } else { 0 } | if fields & 2 != 0 { 0x300 } else { 0 };
    let new = old & !bits | emu.regs.get(SCRATCH) & bits;
    if (old ^ new) & FIXED != 0 { return unsupported(emu); }
    emu.set_control(CPSR, new)
}

// The special registers of the M profile. SP holds one of the two stack pointers,
// and a register of its own keeps the other.
pub fn read_special(emu: &mut Emulator, [number, slot, _]: [u64; 3]) -> Result<(), EmuExit> {
    let val = if emu.uses_stack(number)? { emu.sp() } else { emu.control(SPECIAL | number)? };
    emu.set_gpr(slot as usize, val);
    Ok(())
}

pub fn write_special(emu: &mut Emulator, [number, slot, _]: [u64; 3]) -> Result<(), EmuExit> {
    let val = emu.regs.get(slot as usize);
    if emu.uses_stack(number)? {
        emu.set_gpr(13, val);
        return Ok(());
    }
    match number {
        // BASEPRI_MAX only raises the priority
        18 => {
            let old = emu.control(SPECIAL | 17)?;
            if val & 0xFF != 0 && (old == 0 || val & 0xFF < old) { emu.set_control(SPECIAL | 17, val & 0xFF)?; }
            Ok(())
        }
        // Another stack pointer
        20 if (emu.control(SPECIAL | 20)? ^ val) & 2 != 0 => unsupported(emu),
        _ => emu.set_control(SPECIAL | number, val),
    }
}

// CPSIE and CPSID of the M profile: PRIMASK for bit 1 of `kinds`, and FAULTMASK
// for bit 0
pub fn change_masks(emu: &mut Emulator, [kinds, val, _]: [u64; 3]) -> Result<(), EmuExit> {
    if kinds & 2 != 0 { emu.set_control(PRIMASK, val)?; }
    if kinds & 1 != 0 { emu.set_control(FAULTMASK, val)?; }
    Ok(())
}

// Set or clear bits of a control register. The third argument holds the bits,
// with the highest one telling whether to set them.
pub fn change_control(emu: &mut Emulator, [id, slot, change]: [u64; 3]) -> Result<(), EmuExit> {
    let old = emu.control(id)?;
    let (set, bits) = (change >> 63 != 0, change & !(1 << 63));
    emu.set_control(id, if set { old | bits } else { old & !bits })?;
    if slot != NOWHERE { emu.set_gpr(slot as usize, if emu.arch.is_mips() { sext(old, 32) } else { old }); }
    Ok(())
}

// RDMSR and WRMSR, which name the register in ECX and split its value
pub fn read_msr(emu: &mut Emulator, _: [u64; 3]) -> Result<(), EmuExit> {
    let val = emu.control(MSR | emu.regs.get(1) & 0xFFFF_FFFF)?;
    emu.regs.set(0, val & 0xFFFF_FFFF);
    emu.regs.set(2, val >> 32);
    Ok(())
}

pub fn write_msr(emu: &mut Emulator, _: [u64; 3]) -> Result<(), EmuExit> {
    let val = emu.regs.get(0) & 0xFFFF_FFFF | emu.regs.get(2) << 32;
    emu.set_control(MSR | emu.regs.get(1) & 0xFFFF_FFFF, val)
}

// XGETBV, which names the register in ECX
pub fn read_extended_control(emu: &mut Emulator, _: [u64; 3]) -> Result<(), EmuExit> {
    let val = emu.control(XCR0 + (emu.regs.get(1) & 0xFFFF_FFFF))?;
    emu.regs.set(0, val & 0xFFFF_FFFF);
    emu.regs.set(2, val >> 32);
    Ok(())
}

pub fn swap_gs(emu: &mut Emulator, _: [u64; 3]) -> Result<(), EmuExit> {
    let other = emu.control(KERNEL_GS_BASE)?;
    let old = emu.regs.get(TLS2);
    emu.regs.set(TLS2, other);
    emu.set_control(KERNEL_GS_BASE, old)
}

// The end of a case whose instruction needs the rest of the machine
pub fn unsupported(emu: &Emulator) -> Result<(), EmuExit> { Err(EmuExit::Unsupported(VirtAddr(emu.pc() as usize))) }

// Emit a call of one of these functions
pub fn call(b: &mut Builder, run: HelperFn, args: [u64; 3], reads: u128, writes: u128) {
    b.helper(Helper { run, args, reads, writes, addresses: 0, exact: false });
}

// Origins of undefined bits that name a register instead of an address. The last
// page of the address space is empty in every snapshot.
const REGISTER_ORIGIN: usize = 0usize.wrapping_sub(PAGE_SIZE);

pub fn register_origin(slot: usize) -> usize { REGISTER_ORIGIN + slot }

impl Emulator {
    // Whether the guest runs with the rights of a kernel
    pub fn privileged(&self) -> bool { self.machine.as_ref().is_some_and(|machine| machine.privileged()) }

    pub fn windows(&self) -> bool { self.machine.as_ref().is_some_and(|machine| machine.system == System::Windows) }

    // The value of a control register
    pub fn control(&self, id: u64) -> Result<u64, EmuExit> {
        let known = match (self.arch, id) {
            (Arch::X86_64 | Arch::I386, FS_BASE) => Some(self.regs.get(TLS)),
            (Arch::X86_64 | Arch::I386, GS_BASE) => Some(self.regs.get(TLS2)),
            (Arch::X86_64 | Arch::I386, TIME_STAMP) | (Arch::Mips { .. }, COUNT) => Some(self.clock(id)),
            (Arch::Aarch64, id) if COUNTS.contains(&id) => Some(self.clock(id)),
            /* mcycle, minstret */ (Arch::Riscv64 | Arch::Riscv32, 0xB00 | 0xB02) => Some(self.clock(id)),
            (Arch::Mips { .. }, USER_LOCAL) => Some(self.regs.get(TLS)),
            _ => self.control.get(id),
        };
        known.ok_or_else(|| EmuExit::MissingRegister(control_name(self.arch, id)))
    }

    // Every clock follows the instruction count, so runs repeat exactly. It starts
    // with the value from the snapshot.
    pub fn clock(&self, id: u64) -> u64 { self.control.get(id).unwrap_or(0).wrapping_add(self.instret) }

    // Whether SP holds the stack pointer of this number, which is 8 for the main one
    // and 9 for that of the process
    fn uses_stack(&self, number: u64) -> Result<bool, EmuExit> {
        if number != 8 && number != 9 { return Ok(false); }
        let handler = self.control(CPSR)? & 0x1FF != 0;
        let process = !handler && self.control(SPECIAL | 20)? & 2 != 0;
        Ok(process == (number == 9))
    }

    pub fn set_control(&mut self, id: u64, val: u64) -> Result<(), EmuExit> {
        match (self.arch, id) {
            (Arch::X86_64 | Arch::I386, FS_BASE) => self.regs.set(TLS, val),
            (Arch::X86_64 | Arch::I386, GS_BASE) => self.regs.set(TLS2, val),
            (Arch::Mips { .. }, USER_LOCAL) => self.regs.set(TLS, val),
            // The width of the floating-point registers
            (Arch::Mips { .. }, STATUS) if (self.control(id)? ^ val) & 1 << 26 != 0 => return unsupported(self),
            (Arch::Riscv64 | Arch::Riscv32, _) => {
                self.set_riscv_control(id, val)?;
            }
            _ => {
                // Another address space would need the rest of the machine. The low
                // bits of CR3 and its highest one only steer the caches.
                let (tables, keep) = match self.arch {
                    Arch::X86_64 | Arch::I386 => (Some(3), !(1 << 63 | 0xFFF)),
                    Arch::Aarch64 => (Some(aarch64_id(3, 0, 2, 0, 1)), 0xFFFF_FFFF_F000),
                    Arch::Arm => (Some(arm_id(0, 2, 0, 0)), !0x7F),
                    Arch::Riscv64 | Arch::Riscv32 | Arch::Mips { .. } => (None, 0),
                };
                if tables == Some(id) && self.control.get(id).is_some_and(|old| (old ^ val) & keep != 0) {
                    return Err(EmuExit::Unsupported(VirtAddr(self.pc() as usize)));
                }
                self.control.set(id, val);
            }
        }
        Ok(())
    }

    fn set_riscv_control(&mut self, id: u64, val: u64) -> Result<(), EmuExit> {
        const SATP: u64 = 0x180;
        if id == SATP && self.control.get(id).is_some_and(|old| old != val) { return unsupported(self); }
        self.control.set(id, val);
        // The registers of the supervisor show a part of those of the machine
        for (part, whole, mask) in [(0x100, 0x300, 0x8000_0003_018D_E762), (0x104, 0x304, 0x222), (0x144, 0x344, 0x222)] {
            let (Some(low), Some(high)) = (self.control.get(part), self.control.get(whole)) else { continue };
            if id == part { self.control.set(whole, high & !mask | low & mask); }
            if id == whole { self.control.set(part, low & !mask | high & mask); }
        }
        Ok(())
    }

    // ---- Devices ----

    fn device(&self, addr: u64) -> Option<&Device> {
        self.machine.as_ref()?.devices.iter().find(|device| device.range.contains(&addr))
    }

    // What a device at this address would answer to a read, and how many bytes of the
    // input the answer takes. The first byte of memory is the lowest one of the
    // result, as for every load. Returns None if no device lies there, and an error if
    // the input is too short.
    pub fn device_answer(&self, addr: u64, size: usize) -> Option<Result<(u64, usize), EmuExit>> {
        let (val, taken) = match self.device(addr)?.answer {
            Answer::Value(val) => (val & crate::il::mask(8 * size as u8), 0),
            Answer::Input(count) => {
                let count = if count == 0 { size } else { count.min(size) };
                let Some(bytes) = self.files.input.get(self.control.taken..self.control.taken + count) else { return Some(Err(EmuExit::Exit(0))) };
                (number(self.arch, bytes), count)
            }
        };
        Some(Ok((if self.arch.big_endian() { val.swap_bytes() >> (64 - 8 * size) } else { val }, taken)))
    }

    // Read from a device, if one lies at this address
    #[cold]
    pub fn read_device(&mut self, addr: u64, size: usize) -> Option<Result<u64, EmuExit>> {
        Some(self.device_answer(addr, size)?.map(|(val, taken)| {
            self.control.taken += taken;
            val
        }))
    }

    // Whether a store goes to a device, where it has no effect
    pub fn writes_device(&self, addr: u64) -> bool { self.device(addr).is_some() }

    // ---- Exits ----

    // Say what an exit means on the machine of the snapshot. Returns None if the
    // guest goes on, because its kernel has an answer for the fault.
    #[cold]
    pub fn refine(&mut self, exit: EmuExit) -> Option<EmuExit> {
        let Some(machine) = self.machine.clone() else { return Some(exit) };
        if matches!(exit, EmuExit::ExecFault(_)) && self.find_code() { return None; }
        let addr = match exit {
            EmuExit::ReadFault(at) | EmuExit::WriteFault(at) | EmuExit::ExecFault(at) => at.0 as u64,
            EmuExit::UninitUse(at) | EmuExit::UninitFault(at) => {
                let Some(slot) = at.0.checked_sub(REGISTER_ORIGIN) else { return Some(exit) };
                return Some(EmuExit::MissingRegister(self.slot_name(slot)));
            }
            EmuExit::IllegalInstruction(at, word) => {
                if let Some(exit) = machine.trap_at(at) { return Some(exit); }
                // The machine may have had extensions that this emulator does not know
                let thumb = self.arch == Arch::Arm && self.regs.get(MODE) & 1 != 0;
                return Some(if may_exist(self.arch, thumb, word) { EmuExit::UnknownInstruction(at, word) } else { exit });
            }
            EmuExit::Breakpoint(at) => return Some(machine.trap_at(at).unwrap_or(exit)),
            EmuExit::Syscall if machine.system != System::Linux || machine.privileged() => {
                return Some(EmuExit::Unsupported(VirtAddr(self.pc() as usize)));
            }
            _ => return Some(exit),
        };
        if machine.lacks(addr) {
            machine.note_missing(addr);
            return Some(EmuExit::Missing(VirtAddr(addr as usize)));
        }
        // Only single loads and stores reach a device, not copies of whole blocks
        if self.device(addr).is_some() { return Some(EmuExit::Unsupported(VirtAddr(self.pc() as usize))); }
        // A processor of the M profile returns from an interrupt by a jump to one of
        // these addresses
        if machine.m_profile && matches!(exit, EmuExit::ExecFault(_)) && addr >= 0xFFFF_FFE0 { return Some(EmuExit::Exit(0)); }
        let pc = self.pc();
        let Ok(at) = machine.repairs.binary_search_by_key(&pc, |repair| repair.at) else { return Some(exit) };
        if matches!(exit, EmuExit::ExecFault(_)) || !self.repair(machine.repairs[at]) { return Some(exit); }
        self.instret += 1;
        None
    }

    // Whether an address may hold code. For memory that the snapshot lacks and for
    // memory that the guest may both write and run, only a visit can tell.
    pub fn may_hold_code(&self, addr: u64) -> bool {
        self.memory.check(VirtAddr(addr as usize), 1, Perm(PermBit::Execute as u8)).is_ok()
            || self.machine.as_ref().is_some_and(|machine| machine.lacks(addr) || machine.is_open(addr))
    }

    // Memory that the guest may write and run looks as if it could only write there,
    // until the guest runs some of it. Then this function finds the code from the
    // program counter to the end of the block. Returns whether it found any.
    //
    // Only what the snapshot held there counts as code. A program that runs what the
    // case wrote has most likely followed a corrupt pointer.
    fn find_code(&mut self) -> bool {
        let Some(machine) = self.machine.clone().filter(|machine| !machine.open.is_empty()) else { return false };
        let (mut builder, mut seen) = (Builder::default(), Vec::new());
        self.finding_code = true;
        // Whatever ends the block will show when it runs
        let _ = crate::lift::lift(self, self.pc(), self.regs.get(MODE), &mut builder, &mut seen, None);
        self.finding_code = false;
        let mut found = Vec::new();
        for (&(at, _), &size) in seen.iter().zip(&builder.sizes) {
            if (at..at + size as u64).any(|at| machine.is_open(at)) && self.is_original(&machine, at, size)
                && self.memory.learn_code(VirtAddr(at as usize), size as usize) { found.push((at, size)); }
        }
        if found.is_empty() { return false; }
        // Other emulators of this session learn it from there
        let mut code = machine.code.lock().unwrap();
        code.extend(&found);
        machine.code_count.store(code.len(), Relaxed);
        true
    }

    // Whether an instruction in open memory is still what the snapshot holds there
    fn is_original(&self, machine: &Machine, at: u64, size: u8) -> bool {
        let mut now = [0; 16];
        let now = &mut now[..size as usize];
        self.memory.peek(VirtAddr(at as usize), now);
        (at..).zip(&*now).all(|(at, &byte)| machine.original(at).is_none_or(|original| original == byte))
    }

    // Take over what other emulators found
    pub fn share_code(&mut self) {
        let Some(machine) = self.machine.as_ref().filter(|machine| machine.code_count.load(Relaxed) != self.code_known) else { return };
        let machine = machine.clone();
        let code = machine.code.lock().unwrap();
        for &(at, size) in &code[self.code_known..] {
            let addr = VirtAddr(at as usize);
            if self.is_original(&machine, at, size) { self.memory.learn_code(addr, size as usize); } else { self.memory.refuse_code(addr, size as usize); }
        }
        self.code_known = code.len();
    }

    fn slot_name(&self, slot: usize) -> String {
        if slot == PC { return "pc".to_string(); }
        if slot == TLS || slot == TLS2 { return ["thread pointer", "second thread pointer"][slot - TLS].to_string(); }
        self.arch.register_name(slot).unwrap_or_else(|| format!("slot {slot}"))
    }

    // Do what a Linux kernel does after a fault in an instruction of its exception
    // table. Returns false for an entry of an unknown type.
    fn repair(&mut self, repair: Repair) -> bool {
        const EFAULT: u64 = -14i64 as u64;
        let (kind, data) = (repair.data & 0xFFFF, repair.data >> 16);
        // Registers for the error number and for a zero
        let error_and_zero = |emu: &mut Self| {
            for (slot, val) in [(data & 31, EFAULT), (data >> 5 & 31, 0)] {
                // AArch64 and RISC-V name the register that always reads as zero
                // for nothing
                let nothing = if emu.arch == Arch::Aarch64 { 31 } else { 0 };
                if slot != nothing { emu.set_gpr(slot as usize, val); }
            }
        };
        match self.arch {
            Arch::X86_64 | Arch::I386 => {
                let (kind, slot, flags) = (repair.data & 0xFF, (repair.data >> 8 & 15) as usize, repair.data >> 12 & 15);
                let imm = sext(data as u64, 16);
                match kind {
                    // The plain kinds, and those for user memory and for control
                    // registers
                    1 | 3 | 6..=9 => {}
                    // The trap number: a page fault
                    2 => self.set_gpr(0, 14),
                    10 | 11 => self.set_gpr(slot, -5i64 as u64),
                    17 => self.set_gpr(slot, imm),
                    // A copy of words counts the bytes that are left
                    19 => {
                        let left = imm.wrapping_mul(self.regs.get(1)).wrapping_add(self.regs.get(slot));
                        self.set_gpr(1, left);
                    }
                    _ => return false,
                }
                if flags & 1 != 0 { self.set_gpr(0, 0); }
                if flags & 2 != 0 { self.set_gpr(2, 0); }
            }
            Arch::Aarch64 => match kind {
                0 => {}
                2 | 3 => error_and_zero(self),
                _ => return false,
            },
            Arch::Riscv64 | Arch::Riscv32 => match kind {
                0 | 1 => {}
                3 => error_and_zero(self),
                _ => return false,
            },
            Arch::Arm | Arch::Mips { .. } => {}
        }
        self.set_pc(repair.target);
        true
    }

    // Go on behind the trap of a warning
    pub fn pass_warning(&mut self) {
        let pc = self.pc();
        let mut bytes = [0; 8];
        let (read, exec) = (self.memory.peek(VirtAddr(pc as usize), &mut bytes).0, Perm(PermBit::Execute as u8));
        if read < 2 { let _ = self.memory.read_with_perms(VirtAddr(pc as usize), &mut bytes[..2], exec); }
        let size = match self.arch {
            Arch::X86_64 | Arch::I386 => trap_length(&bytes),
            Arch::Riscv64 | Arch::Riscv32 => if bytes[0] & 3 == 3 { 4 } else { 2 },
            Arch::Arm if self.regs.get(MODE) & 1 != 0 && bytes[1] >> 3 < 0b11101 => 2,
            _ => 4,
        };
        self.set_pc(pc + size);
        self.instret += 1;
    }

    // ---- Stubs ----

    // Argument `n` of the function that starts here
    fn stub_argument(&self, n: usize) -> Result<u64, EmuExit> {
        let val = match self.arch.argument_of(n, self.windows()) {
            Argument::Register(slot) => {
                self.require(slot)?;
                self.regs.get(slot)
            }
            Argument::Stack(offset) => self.read_word(self.sp() + offset, 0)?,
        };
        Ok(val & self.word_mask())
    }

    // Allocate a block for a stub. Returns zero if memory ran out.
    fn allocate_for(&mut self, size: u64, zero: Zero) -> Result<u64, EmuExit> {
        let zeroed = match zero {
            Zero::Always => true,
            Zero::Never => false,
            Zero::If(argument, bits) => self.stub_argument(argument)? & bits != 0,
            Zero::Unless(argument, bits) => self.stub_argument(argument)? & bits == 0,
            Zero::Gfp(argument) => {
                const ZERO: u64 = 0x100;
                let flags = self.stub_argument(argument)?;
                // No flag lies this high
                let flags = if flags == 0 || flags >> 30 != 0 { self.stub_argument(argument + 1)? } else { flags };
                flags & ZERO != 0
            }
        };
        let Ok(base) = self.memory.alloc(size as usize) else { return Ok(0) };
        if zeroed { self.memory.map(base, size as usize, &[], Perm(PermBit::Read as u8 | PermBit::Write as u8))?; }
        Ok(base.0 as u64)
    }

    pub fn serve_stub(&mut self, index: usize) -> Result<(), EmuExit> {
        let Stub { action, pops, .. } = self.machine.as_ref().expect("only a snapshot has stubs").stubs[index];
        // A block from before the snapshot belongs to the heap of the machine
        if let Action::Reallocate { pointer, .. } | Action::Free { pointer, .. } | Action::Size { pointer } = action {
            if self.is_foreign(self.stub_argument(pointer)? as usize) { return self.run_original(); }
        }
        let result = match action {
            Action::Return(val) => val,
            Action::Abort => return Err(EmuExit::Abort(VirtAddr(self.pc() as usize))),
            Action::Allocate { size, zero } => self.allocate_for(self.stub_argument(size)?, zero)?,
            Action::Reallocate { pointer, size, zero } => {
                let (old, size) = (self.stub_argument(pointer)? as usize, self.stub_argument(size)?);
                let held = if old == 0 { 0 } else { self.allocation_size(old)? };
                let new = self.allocate_for(size, zero)?;
                if old != 0 && new != 0 {
                    self.memory.copy_allocation(VirtAddr(old), VirtAddr(new as usize), held.min(size as usize))?;
                    self.memory.free(VirtAddr(old));
                }
                new
            }
            Action::Free { pointer, result } => {
                let base = self.stub_argument(pointer)? as usize;
                if base != 0 {
                    self.allocation_size(base)?;
                    self.memory.free(VirtAddr(base));
                }
                result
            }
            Action::Size { pointer } => self.allocation_size(self.stub_argument(pointer)? as usize)? as u64,
        };
        self.set_result(result);
        self.return_from_call()?;
        if pops > 0 { self.set_gpr(self.arch.abi().stack_pointer, self.sp() + pops); }
        Ok(())
    }

    // Whether the machine handed out this block before the snapshot
    pub fn is_foreign(&self, addr: usize) -> bool {
        addr != 0 && self.machine.as_ref().is_some_and(|machine| !machine.room.contains(&(addr as u64)))
    }

    // Run the first instruction of a function that a hook replaces, and with it
    // the rest. The caller counts the instruction.
    pub fn run_original(&mut self) -> Result<(), EmuExit> {
        let block = self.bare_block()?;
        self.interpret(&block, 1)?;
        self.instret -= 1;
        Ok(())
    }
}

// Whether an instruction that this emulator does not know may belong to an
// extension of the architecture. Otherwise it is illegal, and a jump to a wrong
// address probably led there.
fn may_exist(arch: Arch, thumb: bool, word: u32) -> bool {
    match arch {
        Arch::X86_64 | Arch::I386 => {
            let long = arch == Arch::X86_64;
            let prefix = |byte: &&u8| matches!(byte, 0x66 | 0x67 | 0xF0 | 0xF2 | 0xF3 | 0x26 | 0x2E | 0x36 | 0x3E | 0x64 | 0x65) || long && *byte & 0xF0 == 0x40;
            let bytes = word.to_be_bytes();
            let start = bytes.iter().take_while(prefix).count();
            let Some(&opcode) = bytes.get(start) else { return true };
            let next = bytes.get(start + 1).copied().unwrap_or(0xFF);
            match opcode {
                // AVX and AVX-512, whose first bytes mean something else in 32-bit code
                // if they address memory
                0xC4 | 0xC5 | 0x62 => long || next >= 0xC0,
                0x8F => next & 0x38 != 0,
                // Among them are UD2, UD1 and UD0
                0x0F => !matches!(next, 0x04 | 0x0A..=0x0C | 0x0E | 0x24..=0x27 | 0x36 | 0x39 | 0x3B..=0x3F | 0xA6 | 0xA7 | 0xB9 | 0xFF),
                _ => false,
            }
        }
        // UDF and the classes that ARM keeps for later
        Arch::Aarch64 => !matches!((word >> 25 & 15, word >> 31), (0, 0) | (1 | 3, _)),
        // Coprocessors and vectors, and in A32 the space without a condition
        Arch::Arm if thumb => word >> 26 & 0x3B == 0x3B,
        Arch::Arm => word >> 28 == 15 || word >> 26 & 3 == 3,
        // Compressed instructions and the major opcodes without a use are illegal, and so is
        // the instruction that UNIMP stands for
        Arch::Riscv64 | Arch::Riscv32 => word & 3 == 3 && word != 0xC000_1073 && !matches!(word & 0x7F, 0x1F | 0x3F | 0x5F | 0x7F),
        // Coprocessor 2, vectors, and the digital signal processing
        Arch::Mips { .. } => matches!(word >> 26, 0x12 | 0x1E | 0x1F | 0x32 | 0x36 | 0x3A | 0x3E),
    }
}

// Length of UD2, or of the UD1 that newer kernels use for warnings
fn trap_length(bytes: &[u8; 8]) -> u64 {
    let start = bytes.iter().position(|&byte| byte == 0x0F).unwrap_or(0);
    if bytes.get(start + 1) != Some(&0xB9) { return start as u64 + 2; }
    let raw = bytes.get(start + 2).copied().unwrap_or(0);
    let more = match (raw >> 6, raw & 7) {
        (0, 4) | (1, 0..=3 | 5..=7) => 1,
        (0, 5) | (2, 0..=3 | 5..=7) => 4,
        (1, _) => 2,
        (2, _) => 5,
        _ => 0,
    };
    start as u64 + 3 + more
}

impl Machine {
    // What the kernel's list of bugs says about a trap
    fn trap_at(&self, at: VirtAddr) -> Option<EmuExit> {
        let found = self.bugs.binary_search_by_key(&(at.0 as u64), |bug| bug.at).ok()?;
        Some(if self.bugs[found].warning { EmuExit::Warning(at) } else { EmuExit::Abort(at) })
    }
}

// Read the list of BUG and WARN of a Linux kernel. The size of an entry depends on
// the version and the options of the kernel, so take the one that makes the most
// sense. Every entry starts with the place of its trap and holds flags near the end.
pub fn read_bugs(emu: &Emulator, start: u64, bytes: &[u8]) -> Vec<Bug> {
    const WARNING: u64 = 1;
    // Bits that no kernel sets: the upper byte names one of about twenty taints
    const NEVER: u64 = 0xE0C0;
    let read = |at: usize, size: usize| number(emu.arch, &bytes[at..at + size]);
    // Size, place of the flags, and whether an entry holds distances
    let long = [(12, 10, true), (16, 14, true), (8, 4, true), (24, 18, false), (32, 26, false), (16, 8, false)];
    let short = [(12, 10, false), (16, 14, false), (8, 4, false), (12, 10, true), (16, 14, true), (8, 4, true)];
    let word = emu.arch.word();
    let mut best: Option<(usize, Vec<Bug>)> = None;
    for (size, flags, relative) in if word == 8 { long } else { short } {
        if bytes.len() % size != 0 { continue; }
        let mut wrong = 0;
        let bugs: Vec<Bug> = (0..bytes.len()).step_by(size).map(|entry| {
            let field = if relative { sext(read(entry, 4), 32).wrapping_add(start + entry as u64) } else { read(entry, word) };
            let (at, flags) = (field & emu.word_mask(), read(entry + flags, 2));
            wrong += (flags & NEVER != 0 || !emu.may_hold_code(at)) as usize;
            Bug { at, warning: flags & WARNING != 0 }
        }).collect();
        // Twice the size would skip every other entry
        if best.as_ref().is_none_or(|(least, found)| (wrong, found.len()) < (*least, bugs.len())) { best = Some((wrong, bugs)); }
    }
    let mut bugs = best.filter(|(wrong, bugs)| 10 * wrong <= bugs.len()).map_or(Vec::new(), |(_, bugs)| bugs);
    bugs.sort_by_key(|bug| bug.at);
    bugs
}

// Set the interrupt flag of x86, which lives with the other flags of the system
pub fn set_interrupts(b: &mut Builder, bits: u64, on: bool) {
    use crate::il::Code;
    let old = b.get(EFLAGS);
    let new = if on { b.alu_c(Code::Or, 64, old, bits) } else { b.and_c(old, !bits) };
    b.set(EFLAGS, new);
}

// Read the exception table of a Linux kernel. The size of an entry changed over
// time, and the right one gives addresses in ascending order.
pub fn read_repairs(arch: Arch, start: u64, bytes: &[u8]) -> Vec<Repair> {
    let word = arch.word();
    let number = |at: usize, size: usize| number(arch, &bytes[at..at + size]);
    let mask = crate::il::mask(8 * word as u8);
    let read = |size: usize, relative: bool| -> Vec<Repair> {
        (0..bytes.len() / size).map(|i| {
            let at = i * size;
            let place = |offset: usize| match relative {
                true => (start + (at + offset) as u64).wrapping_add(sext(number(at + offset, 4), 32)) & mask,
                false => number(at + offset, word),
            };
            let (target, data) = match (relative, size) {
                (true, 8) => (place(4), 0),
                (true, _) if arch.is_x86() => (place(4), number(at + 8, 4) as u32),
                // Kind and data are halves of their own
                (true, _) => (place(4), (number(at + 8, 2) | number(at + 10, 2) << 16) as u32),
                (false, _) => (place(word), 0),
            };
            Repair { at: place(0), target, data: if arch.is_x86() && size == 8 { 1 } else { data } }
        }).collect()
    };
    // ARM and MIPS store plain addresses, all others the distances to them
    let candidates: &[(usize, bool)] = if arch == Arch::Arm || arch.is_mips() { &[(2 * word, false)] } else { &[(12, true), (8, true)] };
    candidates.iter().copied().filter(|&(size, _)| !bytes.is_empty() && bytes.len() % size == 0).map(|(size, relative)| read(size, relative))
        .find(|found| found.windows(2).all(|pair| pair[0].at <= pair[1].at)).unwrap_or_default()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::arch::MipsAbi;

    #[test]
    fn control_registers_have_one_name_each() {
        let mips = Arch::Mips { abi: MipsAbi::O32, big: true };
        for arch in [Arch::X86_64, Arch::Aarch64, Arch::Arm, Arch::Riscv64, mips] {
            for &(name, id) in names(arch) {
                assert_eq!((control_id(arch, name), control_name(arch, id).as_str()), (Some(id), name));
            }
        }
        for (arch, name) in [
            (Arch::X86_64, "msr_174"), (Arch::Aarch64, "s3_3_c13_c0_7"), (Arch::Arm, "p15_0_c9_c13_0"),
            (Arch::Riscv64, "csr_5c0"), (mips, "cp0_16_1"),
        ] {
            assert_eq!(control_name(arch, control_id(arch, name).unwrap()), name);
        }
        assert_eq!(control_id(Arch::Aarch64, "s3_0_c13_c0"), None);
        assert_eq!(control_id(Arch::X86_64, "rax"), None);
    }

    #[test]
    fn exception_tables_of_every_shape() {
        let start = 0xFFFF_FFFF_8200_0000u64;
        let entries = [(start - 0x1000, start + 0x10_0000, 0x000Eu32), (start - 0x800, start + 0x10_0040, 0xFFF2_0011)];
        let relative = |size: usize| -> Vec<u8> {
            entries.iter().enumerate().flat_map(|(i, &(at, target, data))| {
                let place = start + (i * size) as u64;
                let mut entry = (at.wrapping_sub(place) as u32).to_le_bytes().to_vec();
                entry.extend((target.wrapping_sub(place + 4) as u32).to_le_bytes());
                if size == 12 { entry.extend(data.to_le_bytes()); }
                entry
            }).collect()
        };
        let found = read_repairs(Arch::X86_64, start, &relative(12));
        assert_eq!(found, entries.map(|(at, target, data)| Repair { at, target, data }));
        let found = read_repairs(Arch::Aarch64, start, &relative(8));
        assert_eq!(found, entries.map(|(at, target, _)| Repair { at, target, data: 0 }));
        // 32-bit ARM holds the addresses themselves
        let absolute: Vec<u8> = [0xC010_0000u32, 0xC080_0000, 0xC010_0400, 0xC080_0010].iter().flat_map(|val| val.to_le_bytes()).collect();
        let found = read_repairs(Arch::Arm, 0xC090_0000, &absolute);
        assert_eq!(found, [(0xC010_0000, 0xC080_0000), (0xC010_0400, 0xC080_0010)].map(|(at, target)| Repair { at, target, data: 0 }));
    }

    // Two entries of a table in the layouts of several kernels
    #[test]
    fn bug_tables_of_every_shape() {
        let mut emu = Emulator::new(Arch::X86_64, 0x10_0000, crate::mmu::UninitMode::Off);
        emu.memory.map(VirtAddr(0x8000), PAGE_SIZE, &[], Perm(PermBit::Read as u8 | PermBit::Execute as u8)).unwrap();
        let start = 0x2_0000u64;
        let expected = [Bug { at: 0x8010, warning: true }, Bug { at: 0x8020, warning: false }];
        for (size, flags, relative) in [(12, 10, true), (16, 14, true), (8, 4, true), (24, 18, false)] {
            let mut bytes = vec![0; 2 * size];
            // The file name lies behind the table
            for (i, bug) in expected.iter().rev().enumerate() {
                let entry = &mut bytes[i * size..][..size];
                if relative {
                    entry[..4].copy_from_slice(&(bug.at.wrapping_sub(start + (i * size) as u64) as u32).to_le_bytes());
                    if size > 8 { entry[4..8].copy_from_slice(&0x3_4567u32.to_le_bytes()); }
                } else {
                    entry[..8].copy_from_slice(&bug.at.to_le_bytes());
                }
                if size > 8 { entry[flags - 2..flags].copy_from_slice(&1234u16.to_le_bytes()); }
                entry[flags..flags + 2].copy_from_slice(&(if bug.warning { 0x0903u16 } else { 0 }).to_le_bytes());
            }
            assert_eq!(read_bugs(&emu, start, &bytes), expected, "entries of {size} bytes");
        }
        assert_eq!(read_bugs(&emu, start, &[0x55; 48]), []);
    }

    #[test]
    fn extensions_differ_from_illegal_instructions() {
        let mips = Arch::Mips { abi: MipsAbi::O32, big: true };
        for (arch, thumb, word, expected) in [
            // VPXOR and XSAVE, against UD2 and HLT
            (Arch::X86_64, false, 0xC5F9_EFC0, true), (Arch::X86_64, false, 0x480F_AE20, true),
            (Arch::X86_64, false, 0x0F0B_0000, false), (Arch::X86_64, false, 0xF490_9090, false),
            // LES of 32-bit code
            (Arch::I386, false, 0xC400_0000, false), (Arch::I386, false, 0xC4E2_7918, true),
            // PTRUE of SVE, and UDF
            (Arch::Aarch64, false, 0x2518_E3E0, true), (Arch::Aarch64, false, 0x0000_DEAD, false),
            // VADD of NEON, and UDF, in both sets of instructions
            (Arch::Arm, false, 0xF220_0840, true), (Arch::Arm, false, 0xE7F0_00F0, false),
            (Arch::Arm, true, 0xEF20_0840, true), (Arch::Arm, true, 0xDE00, false), (Arch::Arm, true, 0xF7F0_A000, false),
            (Arch::Riscv64, false, 0x0205_0057, true), (Arch::Riscv64, false, 0, false), (Arch::Riscv64, false, 0xC000_1073, false),
            (mips, false, 0x7800_0000, true), (mips, false, 0xFFFF_FFFF, false),
        ] {
            assert_eq!(may_exist(arch, thumb, word), expected, "{arch:?}: {word:08x}");
        }
    }

    #[test]
    fn traps_of_warnings_have_the_right_length() {
        for (bytes, size) in [
            (&[0x0F, 0x0B][..], 2), (&[0x67, 0x48, 0x0F, 0xB9, 0x3A], 5), (&[0x0F, 0xB9, 0x40, 0x08], 4), (&[0x67, 0x0F, 0xB9, 0x41, 0x10], 5),
        ] {
            let mut full = [0x90; 8];
            full[..bytes.len()].copy_from_slice(bytes);
            assert_eq!(trap_length(&full), size, "{bytes:02x?}");
        }
    }
}
