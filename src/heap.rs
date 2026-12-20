// Replacements for malloc and free.
//
// The C library packs its allocations tightly and reuses freed memory at once,
// which hides small overflows and stale pointers. NightCrawler puts an EBREAK at
// the start of each allocation function, and serves the call itself. Every
// allocation then has exact bounds, a gap behind it, and a late reuse.

use elf::abi::{PT_LOAD, SHT_DYNSYM, SHT_SYMTAB, STB_GLOBAL, STB_WEAK, STT_FUNC};
use elf::{endian::LittleEndian, ElfBytes};

use crate::emu::{EmuExit, Emulator, Register};
use crate::files::{EINVAL, ENOMEM};
use crate::mmu::{Perm, PermBit, VirtAddr, PAGE_SIZE};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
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
    let Ok(file) = ElfBytes::<LittleEndian>::minimal_parse(contents) else { return found };
    let Some(segments) = file.segments() else { return found };
    let Some(sections) = file.section_headers() else { return found };
    for section in sections.iter().filter(|s| s.sh_type == SHT_SYMTAB || s.sh_type == SHT_DYNSYM) {
        let Ok(strings) = sections.get(section.sh_link as usize) else { continue };
        let (Ok(strings), Ok((data, _))) = (file.section_data_as_strtab(&strings), file.section_data(&section)) else {
            continue;
        };
        let symbols = elf::symbol::SymbolTable::new(LittleEndian, file.ehdr.class, data);
        for symbol in symbols.iter() {
            let exported = symbol.st_bind() == STB_GLOBAL || symbol.st_bind() == STB_WEAK;
            if symbol.st_symtype() != STT_FUNC || !exported || symbol.st_shndx == 0 { continue; }
            let Some(call) = strings.get(symbol.st_name as usize).ok().and_then(by_name) else { continue };
            let at = symbol.st_value;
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

impl Emulator {
    // Serve an allocation function from now on instead of running it
    pub fn hook_heap_call(&mut self, address: usize, call: HeapCall) -> Result<(), EmuExit> {
        const EBREAK: [u8; 2] = 0x9002u16.to_le_bytes();
        self.memory.patch(VirtAddr(address), &EBREAK)?;
        self.heap_calls.insert(address, call);
        Ok(())
    }

    // Perform an allocation call and return to its caller
    pub fn heap_call(&mut self, call: HeapCall) -> Result<(), EmuExit> {
        let arguments = match call {
            HeapCall::Malloc | HeapCall::Free | HeapCall::UsableSize | HeapCall::Valloc | HeapCall::Pvalloc => 1,
            HeapCall::Calloc | HeapCall::Realloc | HeapCall::Memalign => 2,
            HeapCall::PosixMemalign => 3,
        };
        self.require_arguments(arguments)?;
        let [a0, a1, a2] = [Register::A0, Register::A1, Register::A2].map(|r| self.reg(r) as usize);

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
                if !a1.is_power_of_two() || a1 % 8 != 0 {
                    EINVAL as usize
                } else {
                    // Check the pointer first, so that a fault leaks nothing
                    self.memory.peek(VirtAddr(a0), 8, Perm(PermBit::Write as u8))?;
                    match self.allocate(a2, a1.max(16)) {
                        0 => ENOMEM as usize,
                        base => {
                            self.memory.write_from(VirtAddr(a0), &base.to_le_bytes())?;
                            0
                        }
                    }
                }
            }
            HeapCall::UsableSize => if a0 == 0 { 0 } else { self.allocation_size(a0)? },
        };
        if call != HeapCall::Free { self.set_result(result as u64); }
        self.set_reg(Register::Pc, self.reg(Register::Ra));
        Ok(())
    }

    // Returns zero if memory ran out
    fn allocate(&mut self, size: usize, align: usize) -> usize {
        self.memory.alloc_aligned(size, align).map_or(0, |base| base.0)
    }

    fn allocation_size(&self, base: usize) -> Result<usize, EmuExit> {
        self.memory.get_alloc_size(VirtAddr(base)).ok_or(if self.memory.is_freed(VirtAddr(base)) {
            EmuExit::DoubleFree(VirtAddr(base))
        } else {
            EmuExit::InvalidFree(VirtAddr(base))
        })
    }
}
