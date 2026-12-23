// Replacements for malloc and free.
//
// The C library packs its allocations tightly and reuses freed memory at once,
// which hides small overflows and stale pointers. The front end therefore ends a
// block where an allocation function starts, and NightCrawler serves the call
// itself. Every allocation then has exact bounds, a gap behind it, and a late
// reuse.

use elf::abi::{PT_LOAD, SHT_DYNSYM, SHT_SYMTAB, STB_GLOBAL, STB_WEAK, STT_FUNC};
use elf::{endian::AnyEndian, ElfBytes};

use crate::arch::{Arch, Argument};
use crate::emu::{EmuExit, Emulator};
use crate::files::{EINVAL, ENOMEM};
use crate::il::Helper;
use crate::jit::group::LANES;
use crate::machine::MAX_STUBS;
use crate::mmu::{mix, Mmu, Perm, PermBit, VirtAddr, PAGE_SIZE};
use crate::profile::{self, Activity};
use crate::routines::{Routine, DIRECT, ROUTINES};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u8)]
pub enum HeapCall {
    Malloc,
    Calloc,
    Realloc,
    Free,
    // memalign(alignment, size), which aligned_alloc shares
    Memalign,
    PosixMemalign,
    // Whole pages. pvalloc also rounds the size up.
    Valloc,
    Pvalloc,
    UsableSize,
}

const CALLS: [HeapCall; HEAP] = [
    HeapCall::Malloc, HeapCall::Calloc, HeapCall::Realloc, HeapCall::Free, HeapCall::Memalign,
    HeapCall::PosixMemalign, HeapCall::Valloc, HeapCall::Pvalloc, HeapCall::UsableSize,
];

// Number of allocation functions. The functions of routines.rs follow them in the
// numbers that `Stop::Call` carries.
pub const HEAP: usize = 9;
const SERVED: usize = HEAP + ROUTINES.len();
// The stubs of a snapshot come last (see machine.rs)
const CALL_COUNT: usize = SERVED + MAX_STUBS;

// Generated code serves these functions through a helper, without a return to the
// engine. The call reads and writes registers that generated code has already
// stored, and it sets the program counter itself.
pub static CALL_HELPERS: [Helper; CALL_COUNT] = {
    let mut helpers = [const { Helper { run: serve, args: [0; 3], reads: 0, writes: 0, addresses: 0, exact: true } }; CALL_COUNT];
    let mut i = 0;
    while i < CALL_COUNT {
        helpers[i].args[0] = i as u64;
        i += 1;
    }
    helpers
};

fn serve(emu: &mut Emulator, args: [u64; 3]) -> Result<(), EmuExit> { emu.serve_call(args[0]) }

impl HeapCall {
    // Number of arguments
    pub fn arguments(self) -> usize {
        match self {
            HeapCall::Malloc | HeapCall::Free | HeapCall::UsableSize | HeapCall::Valloc | HeapCall::Pvalloc => 1,
            HeapCall::Calloc | HeapCall::Realloc | HeapCall::Memalign => 2,
            HeapCall::PosixMemalign => 3,
        }
    }
}

// What stands behind a number of `Stop::Call`
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Served {
    Heap(HeapCall),
    Routine(Routine),
    Stub(usize),
}

impl Served {
    pub fn activity(self) -> Activity {
        if let Served::Routine(_) = self { Activity::Routine } else { Activity::HeapCall }
    }
}

pub fn served(number: u64) -> Served {
    let number = number as usize;
    match (CALLS.get(number), number.checked_sub(HEAP).and_then(|at| ROUTINES.get(at))) {
        (Some(&call), _) => Served::Heap(call),
        (_, Some(&routine)) => Served::Routine(routine),
        _ => Served::Stub(number - SERVED),
    }
}

fn by_name(name: &str) -> Option<HeapCall> {
    Some(match name {
        "malloc" => HeapCall::Malloc,
        "calloc" => HeapCall::Calloc,
        "realloc" => HeapCall::Realloc,
        "free" => HeapCall::Free,
        "memalign" | "aligned_alloc" => HeapCall::Memalign,
        "posix_memalign" => HeapCall::PosixMemalign,
        "valloc" => HeapCall::Valloc,
        "pvalloc" => HeapCall::Pvalloc,
        "malloc_usable_size" => HeapCall::UsableSize,
        _ => return None,
    })
}

// An allocation function in an ELF file
pub struct HeapSymbol {
    pub address: usize,
    // Position of its first instruction in the file
    pub offset: usize,
    pub call: HeapCall,
}

// Find the allocation functions that an ELF file defines
pub fn heap_symbols(contents: &[u8]) -> Vec<HeapSymbol> {
    let mut found: Vec<HeapSymbol> = Vec::new();
    let Ok(file) = ElfBytes::<AnyEndian>::minimal_parse(contents) else { return found };
    let Some(segments) = file.segments() else { return found };
    let Some(sections) = file.section_headers() else { return found };
    for section in sections.iter().filter(|s| s.sh_type == SHT_SYMTAB || s.sh_type == SHT_DYNSYM) {
        let Ok(strings) = sections.get(section.sh_link as usize) else { continue };
        let (Ok(strings), Ok((data, _))) = (file.section_data_as_strtab(&strings), file.section_data(&section)) else {
            continue;
        };
        let symbols = elf::symbol::SymbolTable::new(file.ehdr.endianness, file.ehdr.class, data);
        for symbol in symbols.iter() {
            let exported = symbol.st_bind() == STB_GLOBAL || symbol.st_bind() == STB_WEAK;
            if symbol.st_symtype() != STT_FUNC || !exported || symbol.st_shndx == 0 { continue; }
            let Some(call) = strings.get(symbol.st_name as usize).ok().and_then(by_name) else { continue };
            // The lowest bit of an ARM symbol marks Thumb code
            let thumb = file.ehdr.e_machine == elf::abi::EM_ARM;
            let at = if thumb { symbol.st_value & !1 } else { symbol.st_value };
            let segment = segments.iter().find(|s| {
                s.p_type == PT_LOAD && (s.p_vaddr..s.p_vaddr.saturating_add(s.p_filesz)).contains(&at)
            });
            let Some(segment) = segment else { continue };
            if found.iter().all(|s| s.address != at as usize) {
                found.push(HeapSymbol {
                    address: at as usize, offset: (at - segment.p_vaddr + segment.p_offset) as usize, call,
                });
            }
        }
    }
    found
}

// What generated code may call by itself for function `number`, and the registers
// of the arguments. Arguments on the stack, pointers of 32 bits in larger
// registers and changes of the instruction set need `quick_call`.
pub fn direct_call(arch: Arch, windows: bool, number: u64) -> Option<(usize, Vec<usize>)> {
    let routine = *ROUTINES.get((number as usize).checked_sub(HEAP)?)?;
    if arch.word() * 8 != arch.register_bits() as usize || arch == Arch::Arm || routine.arguments() > 3 { return None; }
    let slots = (0..routine.arguments()).map(|n| match arch.argument_of(n, windows) {
        Argument::Register(slot) => Some(slot),
        Argument::Stack(_) => None,
    }).collect::<Option<_>>()?;
    Some((DIRECT[routine as usize] as usize, slots))
}

impl Emulator {
    // The number of the function at `pc`, if the emulator serves it
    pub fn served_at(&self, pc: u64) -> Option<u64> {
        if self.bare { return None; }
        if let Some(stub) = self.machine.as_ref().and_then(|machine| machine.stub_at(pc)) { return Some((SERVED + stub) as u64); }
        let pc = pc as usize;
        match self.heap_calls.get(&pc) {
            Some(&call) => Some(call as u64),
            None if self.serves_strings => self.routine_calls.get(&pc).map(|&routine| (HEAP + routine as usize) as u64),
            None => None,
        }
    }

    // Perform a call and return to its caller
    pub fn serve_call(&mut self, number: u64) -> Result<(), EmuExit> {
        let served = served(number);
        let _scope = profile::scope_at(served.activity(), self.pc());
        match served {
            Served::Heap(call) => self.heap_call(call),
            Served::Routine(routine) => self.serve_routine(routine),
            Served::Stub(stub) => self.serve_stub(stub),
        }
    }

    // The same for calls that look like most do. `live` tells which registers
    // hold undefined bits. Returns false if `serve_call` has to do it.
    pub fn quick_call(&mut self, number: u64, live: u128) -> bool {
        let served = served(number);
        let _scope = profile::scope_at(served.activity(), self.pc());
        match served {
            Served::Heap(call) => self.quick_heap_call(call, live),
            Served::Routine(routine) => self.quick_routine(routine, live),
            Served::Stub(_) => false,
        }
    }

    // Where the function that starts here returns to, unless that is unusual
    pub fn return_target(&self, live: u128) -> Option<u64> {
        match self.arch.abi().link {
            Some(link) => (live >> link & 1 == 0).then(|| self.regs.get(link)),
            None => self.quick_word(self.sp()),
        }
    }

    pub fn return_to(&mut self, target: u64) {
        match self.arch.abi().link {
            Some(_) => self.enter_code(target),
            None => {
                self.set_pc(target);
                self.set_gpr(self.arch.abi().stack_pointer, self.sp() + self.arch.word() as u64);
            }
        }
    }

    // Serve an allocation function from now on instead of running it
    pub fn hook_heap_call(&mut self, address: usize, call: HeapCall) {
        self.heap_calls.insert(address, call);
        // Existing translations of this code no longer apply
        self.memory.code_version = mix(self.memory.code_version, address as u64);
    }

    // Read the first arguments of the function that the guest just called
    fn call_arguments(&self, count: usize) -> Result<[u64; 3], EmuExit> {
        let mut arguments = [0; 3];
        let abi = self.arch.abi();
        for (i, argument) in arguments.iter_mut().take(count).enumerate() {
            *argument = match abi.call_args.get(i) {
                Some(&slot) => {
                    self.require(slot)?;
                    self.regs.get(slot)
                }
                // The return address comes first
                None => self.read_word(self.sp(), i + 1)?,
            };
        }
        Ok(arguments)
    }

    // Return from a function without running its code
    pub fn return_from_call(&mut self) -> Result<(), EmuExit> {
        match self.arch.abi().link {
            Some(link) => {
                self.require(link)?;
                self.enter_code(self.regs.get(link));
            }
            None => {
                let sp = self.sp();
                let target = self.read_word(sp, 0)?;
                self.set_pc(target);
                self.set_gpr(self.arch.abi().stack_pointer, sp + self.arch.word() as u64);
            }
        }
        Ok(())
    }

    // Perform an allocation call and return to its caller
    pub fn heap_call(&mut self, call: HeapCall) -> Result<(), EmuExit> {
        let [a0, a1, a2] = self.call_arguments(call.arguments())?.map(|v| v as usize);
        let word = self.arch.word();
        // A block from before the snapshot belongs to the guest's own heap
        if matches!(call, HeapCall::Realloc | HeapCall::Free | HeapCall::UsableSize) && self.is_foreign(a0) { return self.run_original(); }

        let result = match call {
            HeapCall::Malloc => self.allocate(a0, 16),
            HeapCall::Calloc => match a0.checked_mul(a1) {
                Some(size) => {
                    let base = self.allocate(size, 16);
                    if base != 0 {
                        let rw = Perm(PermBit::Read as u8 | PermBit::Write as u8);
                        self.memory.map(VirtAddr(base), size, &[], rw)?;
                    }
                    base
                }
                None => 0,
            },
            HeapCall::Realloc if a0 == 0 => self.allocate(a1, 16),
            HeapCall::Realloc => {
                let old = self.allocation_size(a0)?;
                // glibc treats a size of zero as a call to free
                let base = if a1 == 0 { 0 } else { self.allocate(a1, 16) };
                if base != 0 { self.memory.copy_allocation(VirtAddr(a0), VirtAddr(base), old.min(a1))?; }
                // A failed call leaves the old block alone
                if base != 0 || a1 == 0 { self.memory.free(VirtAddr(a0)); }
                base
            }
            HeapCall::Free => {
                if a0 != 0 {
                    self.allocation_size(a0)?;
                    self.memory.free(VirtAddr(a0));
                }
                a0 // Returns nothing
            }
            HeapCall::Memalign => match a0.checked_next_power_of_two() {
                Some(align) => self.allocate(a1, align.max(16)),
                None => 0,
            },
            HeapCall::Valloc => self.allocate(a0, PAGE_SIZE),
            HeapCall::Pvalloc => match a0.checked_next_multiple_of(PAGE_SIZE) {
                Some(size) => self.allocate(size, PAGE_SIZE),
                None => 0,
            },
            HeapCall::PosixMemalign => {
                if !a1.is_power_of_two() || a1 % word != 0 {
                    EINVAL as usize
                } else {
                    // Check the pointer first, so that a fault leaks nothing
                    self.memory.check(VirtAddr(a0), word, Perm(PermBit::Write as u8))?;
                    match self.allocate(a2, a1.max(16)) {
                        0 => ENOMEM as usize,
                        base => {
                            self.write_words(a0 as u64, &[base as u64])?;
                            0
                        }
                    }
                }
            }
            HeapCall::UsableSize => if a0 == 0 { 0 } else { self.allocation_size(a0)? },
        };
        if call != HeapCall::Free { self.set_result(result as u64); }
        self.return_from_call()
    }

    // The same for `quick_call`. If this returns false, it changed nothing.
    pub fn quick_heap_call(&mut self, call: HeapCall, live: u128) -> bool {
        let mut arguments = [0; 2];
        for (n, argument) in arguments.iter_mut().take(call.arguments()).enumerate() {
            let Some(value) = self.quick_argument(n, live) else { return false };
            *argument = value;
        }
        let Some(target) = self.return_target(live) else { return false };
        let Some(result) = self.quick_heap(call, arguments) else { return false };
        if let Some(result) = result { self.finish_routine(result); }
        self.return_to(target);
        true
    }

    // Allocate from fresh memory, or free a valid allocation. Returns the result, if
    // the function has one, or None if the call needs `heap_call`.
    pub fn quick_heap(&mut self, call: HeapCall, [a, b]: [u64; 2]) -> Option<Option<u64>> {
        let (a, b) = (a as usize, b as usize);
        let base = match call {
            HeapCall::Malloc => self.memory.alloc_fresh(a, false)?,
            HeapCall::Calloc => self.memory.alloc_fresh(a.checked_mul(b)?, true)?,
            HeapCall::Realloc if a == 0 => self.memory.alloc_fresh(b, false)?,
            // glibc frees the block if the new size is zero
            HeapCall::Realloc if b != 0 => self.memory.move_fresh(VirtAddr(a), b)?,
            HeapCall::Free => return (a == 0 || self.memory.quick_free(VirtAddr(a))).then_some(None),
            _ => return None,
        };
        Some(Some(base.0 as u64))
    }

    // `quick_heap` for a whole group whose lanes pass the same arguments
    pub fn group_heap(lanes: &mut [&mut Emulator; LANES], call: HeapCall, [a, b]: [u64; 2]) -> Option<Option<u64>> {
        let (a, b) = (a as usize, b as usize);
        let mut memories = lanes.each_mut().map(|lane| &mut lane.memory);
        let base = match call {
            HeapCall::Malloc => Mmu::alloc_group(&mut memories, a, false)?,
            HeapCall::Calloc => Mmu::alloc_group(&mut memories, a.checked_mul(b)?, true)?,
            HeapCall::Realloc if a == 0 => Mmu::alloc_group(&mut memories, b, false)?,
            HeapCall::Realloc if b != 0 => Mmu::move_group(&mut memories, VirtAddr(a), b)?,
            HeapCall::Free => return (a == 0 || Mmu::free_group(&mut memories, VirtAddr(a))).then_some(None),
            _ => return None,
        };
        Some(Some(base.0 as u64))
    }

    // Returns zero if memory ran out
    fn allocate(&mut self, size: usize, align: usize) -> usize {
        self.memory.alloc_aligned(size, align).map_or(0, |base| base.0)
    }

    pub fn allocation_size(&self, base: usize) -> Result<usize, EmuExit> {
        self.memory.get_alloc_size(VirtAddr(base)).ok_or(if self.memory.is_freed(VirtAddr(base)) {
            EmuExit::DoubleFree(VirtAddr(base))
        } else {
            EmuExit::InvalidFree(VirtAddr(base))
        })
    }
}
