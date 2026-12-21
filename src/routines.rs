// Hooks on the string functions of the C library.
//
// The C library compares and measures strings with code that loads whole words
// or vectors, and that code differs on every architecture. NightCrawler looks at
// the arguments of these functions when they start:
//
// - While tracing, it records the two buffers that a comparison function
//   receives. The fuzzer can then put one in place of the other in one step,
//   however the function compares them.
// - When it tracks uninitialized memory, it checks the bytes that the function
//   is about to read: up to the end of a string, or up to the first byte that
//   differs. A vector strlen turns undefined bytes into a length by counting
//   bits, and never branches on them, so the check at branches misses them.
//
// Then the function runs as usual.
//
// The hooks go in at the snapshot. By then the dynamic loader has filled the
// global offset tables, which hold the version of each function that the C
// library chose for this processor.

use elf::abi::{PF_X, PT_LOAD, SHT_DYNSYM, SHT_REL, SHT_RELA, SHT_SYMTAB, STT_FUNC};
use elf::symbol::SymbolTable;
use elf::{endian::AnyEndian, ElfBytes};

use crate::arch::{Arch, Argument};
use crate::coverage::Mode;
use crate::emu::{EmuExit, Emulator};
use crate::hash::FastMap;
use crate::il::Helper;
use crate::mmu::{mix, Perm, PermBit, VirtAddr, PAGE_SIZE};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u8)]
pub enum Routine {
    // memcmp, bcmp and __memcmpeq
    Memcmp,
    Strcmp,
    Strncmp,
    Strcasecmp,
    Strncasecmp,
    Strlen,
    Strnlen,
    Strstr,
    Memmem,
}

const ROUTINES: [Routine; 9] = [
    Routine::Memcmp, Routine::Strcmp, Routine::Strncmp, Routine::Strcasecmp, Routine::Strncasecmp,
    Routine::Strlen, Routine::Strnlen, Routine::Strstr, Routine::Memmem,
];

// Longest string that a check follows, in bytes
const MAX_SCAN: u64 = 4096;

fn by_name(name: &str) -> Option<Routine> {
    Some(match name {
        "memcmp" | "bcmp" | "__memcmpeq" => Routine::Memcmp,
        "strcmp" => Routine::Strcmp,
        "strncmp" => Routine::Strncmp,
        "strcasecmp" => Routine::Strcasecmp,
        "strncasecmp" => Routine::Strncasecmp,
        "strlen" => Routine::Strlen,
        "strnlen" => Routine::Strnlen,
        "strstr" => Routine::Strstr,
        "memmem" => Routine::Memmem,
        _ => return None,
    })
}

// Distance that a file moved, from the place of one of its executable segments
fn bias(file: &ElfBytes<AnyEndian>, start: usize, offset: usize) -> Option<u64> {
    let offset = offset as u64;
    let segment = file.segments()?.iter().find(|s| {
        let first = s.p_offset & !(PAGE_SIZE as u64 - 1);
        s.p_type == PT_LOAD && s.p_flags & PF_X != 0 && (first..s.p_offset + s.p_filesz).contains(&offset)
    })?;
    Some((start as u64).wrapping_sub(segment.p_vaddr.wrapping_add(offset).wrapping_sub(segment.p_offset)))
}

// Entries of the string functions that the loaded files define, and those that
// their global offset tables lead to
fn find(emu: &Emulator) -> Vec<(u64, Routine)> {
    let mut found = Vec::new();
    let mut seen: Vec<&str> = Vec::new();
    // The lowest bit of an ARM function marks Thumb code
    let thumb = (emu.arch == Arch::Arm) as u64;
    for (range, offset, path) in &emu.images {
        if seen.contains(&path.as_str()) { continue; }
        seen.push(path);
        let Ok(contents) = std::fs::read(path) else { continue };
        let Ok(file) = ElfBytes::<AnyEndian>::minimal_parse(&contents) else { continue };
        let (Some(bias), Some(sections)) = (bias(&file, range.start, *offset), file.section_headers()) else { continue };
        // The symbols of a table, and their names
        let table = |index: u32| {
            let table = sections.get(index as usize).ok()?;
            let strings = sections.get(table.sh_link as usize).ok()?;
            let strings = file.section_data_as_strtab(&strings).ok()?;
            let (data, _) = file.section_data(&table).ok()?;
            Some((SymbolTable::new(file.ehdr.endianness, file.ehdr.class, data), strings))
        };
        for (index, section) in sections.iter().enumerate() {
            match section.sh_type {
                SHT_SYMTAB | SHT_DYNSYM => {
                    let Some((symbols, strings)) = table(index as u32) else { continue };
                    for symbol in symbols.iter() {
                        // An IFUNC symbol leads to the code that chooses a version,
                        // so only the offset tables tell where the version is
                        if symbol.st_symtype() != STT_FUNC || symbol.st_shndx == 0 { continue; }
                        let Some(routine) = strings.get(symbol.st_name as usize).ok().and_then(by_name) else { continue };
                        found.push((bias.wrapping_add(symbol.st_value & !thumb), routine));
                    }
                }
                SHT_RELA | SHT_REL => {
                    let Some((symbols, strings)) = table(section.sh_link) else { continue };
                    let slots: Vec<(u64, u32)> = if section.sh_type == SHT_RELA {
                        file.section_data_as_relas(&section).map(|r| r.map(|r| (r.r_offset, r.r_sym)).collect()).unwrap_or_default()
                    } else {
                        file.section_data_as_rels(&section).map(|r| r.map(|r| (r.r_offset, r.r_sym)).collect()).unwrap_or_default()
                    };
                    for (slot, index) in slots {
                        let Ok(symbol) = symbols.get(index as usize) else { continue };
                        if index == 0 { continue; }
                        let Some(routine) = strings.get(symbol.st_name as usize).ok().and_then(by_name) else { continue };
                        // LD_BIND_NOW has the dynamic loader fill every slot before
                        // the program starts
                        let Ok(target) = emu.read_word(bias.wrapping_add(slot), 0) else { continue };
                        found.push((target & !thumb, routine));
                    }
                }
                _ => {}
            }
        }
    }
    found
}

impl Emulator {
    // Watch the string functions from now on
    pub fn hook_routines(&mut self) {
        let exec = Perm(PermBit::Execute as u8);
        let mut calls = FastMap::default();
        for (address, routine) in find(self) {
            if self.memory.check(VirtAddr(address as usize), 1, exec).is_ok() {
                calls.entry(address as usize).or_insert(routine);
            }
        }
        if calls != self.routine_calls {
            self.routine_calls = calls;
            // Existing translations of this code lack the hooks
            self.memory.code_version = mix(self.memory.code_version, 0x5747_0000 | self.routine_calls.len() as u64);
        }
    }

    // An integer argument of a function that is about to start
    fn argument(&self, n: usize) -> u64 {
        let value = match self.arch.argument(n) {
            Argument::Register(slot) => self.regs.get(slot),
            Argument::Stack(offset) => self.read_word(self.sp().wrapping_add(offset), 0).unwrap_or(0),
        };
        value & self.word_mask()
    }

    // The bytes of a buffer up to `limit`, or up to the zero at the end of a
    // string if `string` is set, without that zero
    fn scan(&self, addr: u64, limit: u64, string: bool) -> Vec<u8> {
        const PIECE: usize = 64;
        let limit = limit.min(MAX_SCAN) as usize;
        let mut bytes = Vec::new();
        while bytes.len() < limit {
            let at = addr.wrapping_add(bytes.len() as u64);
            let mut piece = [0; PIECE];
            let wanted = PIECE.min(limit - bytes.len());
            let (read, _) = self.memory.peek(VirtAddr(at as usize), &mut piece[..wanted]);
            let end = if string { piece[..read].iter().position(|&b| b == 0) } else { None };
            bytes.extend_from_slice(&piece[..end.unwrap_or(read)]);
            if end.is_some() || read < wanted { break; }
        }
        bytes
    }

    // Record the buffers of a comparison while tracing
    fn record_routine(&mut self, routine: Routine, [a, b, c, d]: [u64; 4]) {
        use Routine::*;
        match routine {
            Strlen | Strnlen => {}
            Memcmp | Strcmp | Strncmp | Strcasecmp | Strncasecmp => {
                let string = routine != Memcmp;
                let limit = if matches!(routine, Strcmp | Strcasecmp) { MAX_SCAN } else { c };
                let (x, y) = (self.scan(a, limit, string), self.scan(b, limit, string));
                self.coverage.compare_bytes(&x, &y);
            }
            Strstr | Memmem => {
                let (haystack, needle) = if routine == Strstr {
                    (self.scan(a, MAX_SCAN, true), self.scan(b, MAX_SCAN, true))
                } else {
                    (self.scan(a, b, false), self.scan(c, d, false))
                };
                // The start of the haystack may become the needle
                if !needle.is_empty() {
                    self.coverage.compare_bytes(&haystack[..haystack.len().min(needle.len())], &needle);
                }
            }
        }
    }

    // The first byte with undefined bits among those that decide the result of
    // a call, the buffers, and the number of bytes that the function reads from
    // each: up to the end of a string, or up to the first byte that differs.
    // This reads both buffers side by side, without copies.
    fn undefined_input(&self, routine: Routine, [a, b, c, _]: [u64; 4]) -> Option<(u64, [Option<u64>; 2], usize)> {
        use Routine::*;
        const PIECE: usize = 64;
        let (starts, limit, string) = match routine {
            Strlen => ([Some(a), None], MAX_SCAN, true),
            Strnlen => ([Some(a), None], b, true),
            Memcmp => ([Some(a), Some(b)], c, false),
            Strcmp | Strcasecmp => ([Some(a), Some(b)], MAX_SCAN, true),
            Strncmp | Strncasecmp => ([Some(a), Some(b)], c, true),
            // These search, so any byte may decide
            Strstr | Memmem => return None,
        };
        let limit = limit.min(MAX_SCAN) as usize;
        let fold = |byte: u8| if matches!(routine, Strcasecmp | Strncasecmp) { byte.to_ascii_lowercase() } else { byte };
        let mut undefined: Option<u64> = None;
        let mut read = 0;
        // Most strings are short, so the pieces start small
        let mut piece = 8;
        while read < limit {
            let wanted = piece.min(limit - read);
            piece = (piece * 2).min(PIECE);
            let mut pieces = [[0u8; PIECE]; 2];
            let mut found = [None; 2];
            let mut available = wanted;
            for (k, start) in starts.iter().enumerate() {
                let Some(start) = start else { continue };
                let at = start.wrapping_add(read as u64);
                let (got, first) = self.memory.peek(VirtAddr(at as usize), &mut pieces[k][..wanted]);
                available = available.min(got);
                found[k] = first.map(|first| (first as u64).wrapping_sub(at) as usize);
            }
            let [one, two] = &pieces;
            let stop = (0..available).find(|&i| (string && one[i] == 0) || (starts[1].is_some() && fold(one[i]) != fold(two[i])));
            let used = stop.map_or(available, |i| i + 1);
            for (k, start) in starts.iter().enumerate() {
                if let (Some(start), Some(offset)) = (start, found[k]) {
                    if offset < used {
                        let address = start.wrapping_add((read + offset) as u64);
                        undefined = Some(undefined.map_or(address, |u| u.min(address)));
                    }
                }
            }
            read += used;
            if stop.is_some() || available < wanted { break; }
        }
        undefined.filter(|_| read > 0).map(|undefined| (undefined, starts, read))
    }

    // Look at the arguments of a string function that is about to start
    fn enter_routine(&mut self, routine: Routine) -> Result<(), EmuExit> {
        let tracing = self.coverage.mode == Mode::Trace;
        let checking = self.memory.uninit().tracks_copies();
        if !tracing && !checking { return Ok(()); }
        let arguments = std::array::from_fn(|n| self.argument(n));
        if tracing { self.record_routine(routine, arguments); }
        if !checking { return Ok(()); }
        let Some((undefined, starts, read)) = self.undefined_input(routine, arguments) else { return Ok(()) };
        // Report it once. The bytes then count as defined, and the function
        // starts again.
        for start in starts.into_iter().flatten() {
            for at in (start..start + read as u64).step_by(8).chain([start + read as u64 - 1]) {
                self.memory.accept_uninit(VirtAddr(at as usize));
            }
        }
        Err(EmuExit::UninitUse(VirtAddr(undefined as usize)))
    }
}

// Generated code calls this at the start of a string function
fn enter(emu: &mut Emulator, args: [u64; 3]) -> Result<(), EmuExit> {
    emu.enter_routine(ROUTINES[args[0] as usize])
}

// The helper that looks at the arguments of a string function
pub fn helper(arch: Arch, routine: Routine) -> Helper {
    let mut reads = 1u128 << arch.abi().stack_pointer;
    for n in 0..4 {
        if let Argument::Register(slot) = arch.argument(n) { reads |= 1 << slot; }
    }
    Helper { run: enter, args: [routine as u64, 0, 0], reads, writes: 0, addresses: 0, exact: true }
}
