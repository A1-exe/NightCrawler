// Replacements for the memory and string functions of the C library.
//
// These functions load whole words or vectors, and run past the end of a string
// on the way. NightCrawler serves the calls itself instead, as it does for malloc
// and free. That has several advantages:
//
// - A check covers exactly the bytes that the function may touch, so an overflow
//   by a single byte stops the program.
// - A length or a result that depends on undefined bytes causes a report. The
//   original code computes with them and never branches on them, so the check at
//   branches would miss them.
// - While tracing, the two buffers of a comparison go into a record. The fuzzer
//   can then put one in place of the other in one step.
// - The guest saves the vector code, and the lanes of a group stay together.
//
// With `--strings guest`, the program runs its own functions. NightCrawler then
// only looks at the arguments of those that compare or measure strings.
//
// The hooks go in at the snapshot. By then the dynamic loader has filled the
// global offset tables, which hold the version of each function that the C
// library chose for this processor.

use elf::abi::{PF_X, PT_LOAD, SHT_DYNSYM, SHT_REL, SHT_RELA, SHT_SYMTAB, STB_GLOBAL, STB_WEAK, STT_FUNC, STT_GNU_IFUNC};
use elf::symbol::SymbolTable;
use elf::{endian::AnyEndian, ElfBytes};

use crate::arch::{Arch, Argument};
use crate::coverage::Mode;
use crate::emu::{EmuExit, Emulator};
use crate::hash::FastMap;
use crate::il::Helper;
use crate::jit::group::LANES;
use crate::jit::runtime::Pair;
use crate::machine::plain_name;
use crate::profile::{self, Activity};
use crate::mmu::{every, filled, lacking, mix, zeros, Mmu, MmuError, Perm, PermBit, VirtAddr, PAGE_SIZE};

// Returns the result, and 1 if the call is complete, or 0 if it changed nothing
pub type Direct = extern "C" fn(emu: *mut Emulator, a: u64, b: u64, c: u64) -> Pair;

extern "C" fn direct<const ROUTINE: u8>(emu: *mut Emulator, a: u64, b: u64, c: u64) -> Pair {
    // SAFETY: generated code passes the emulator that runs it
    let emu = unsafe { &mut *emu };
    let _scope = profile::scope_at(Activity::Routine, emu.pc());
    // The compiler knows the routine, and drops the others from `answer`
    match emu.answer(ROUTINES[ROUTINE as usize], [a, b, c, 0], false) {
        Ok(result) => Pair { first: result, second: 1 },
        Err(_) => Pair { first: 0, second: 0 },
    }
}

macro_rules! routines {
    ($($routine:ident $count:literal $($name:literal)*,)*) => {
        #[derive(Clone, Copy, Debug, PartialEq, Eq)]
        #[repr(u8)]
        pub enum Routine { $($routine,)* }

        pub const ROUTINES: &[Routine] = &[$(Routine::$routine,)*];

        // What generated code calls for a function whose arguments hold defined
        // values: the emulator and the arguments
        pub static DIRECT: &[Direct] = &[$(direct::<{ Routine::$routine as u8 }>,)*];

        impl Routine {
            // Number of arguments
            pub fn arguments(self) -> usize {
                match self { $(Routine::$routine => $count,)* }
            }
        }

        fn by_name(name: &str) -> Option<Routine> {
            Some(match name {
                $($($name)|* => Routine::$routine,)*
                _ => return None,
            })
        }
    };
}

routines! {
    Memcmp 3 "memcmp" "bcmp" "__memcmpeq",
    Strcmp 2 "strcmp",
    Strncmp 3 "strncmp",
    Strcasecmp 2 "strcasecmp" "__strcasecmp",
    Strncasecmp 3 "strncasecmp" "__strncasecmp",
    Strlen 1 "strlen",
    Strnlen 2 "strnlen" "__strnlen",
    Strstr 2 "strstr",
    Memmem 4 "memmem",
    Memcpy 3 "memcpy" "memmove",
    Mempcpy 3 "mempcpy" "__mempcpy",
    Memset 3 "memset",
    Memchr 3 "memchr",
    Memrchr 3 "memrchr" "__memrchr",
    Rawmemchr 2 "rawmemchr" "__rawmemchr",
    Strchr 2 "strchr",
    Strchrnul 2 "strchrnul" "__strchrnul",
    Strrchr 2 "strrchr",
    Strcpy 2 "strcpy",
    Stpcpy 2 "stpcpy" "__stpcpy",
    Strncpy 3 "strncpy",
    Strcat 2 "strcat",
}

// Longest string that goes into a record, in bytes
const MAX_SCAN: u64 = 4096;

// Distance that a file moved, from the place of one of its executable segments
fn bias(file: &ElfBytes<AnyEndian>, start: usize, offset: usize) -> Option<u64> {
    let offset = offset as u64;
    let segment = file.segments()?.iter().find(|s| {
        let first = s.p_offset & !(PAGE_SIZE as u64 - 1);
        s.p_type == PT_LOAD && s.p_flags & PF_X != 0 && (first..s.p_offset + s.p_filesz).contains(&offset)
    })?;
    Some((start as u64).wrapping_sub(segment.p_vaddr.wrapping_add(offset).wrapping_sub(segment.p_offset)))
}

// Entries of the functions that the loaded files define, and those that their
// global offset tables lead to
fn find(emu: &Emulator) -> Vec<(u64, Routine)> {
    let mut found = Vec::new();
    let mut seen: Vec<&str> = Vec::new();
    // The lowest bit of an ARM function marks Thumb code
    let thumb = (emu.arch == Arch::Arm) as u64;
    if let Some(machine) = &emu.machine {
        found.extend(machine.symbols.iter().filter_map(|(address, name)| Some((*address, by_name(plain_name(name))?))));
    }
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
        // An IFUNC symbol leads to the code that chooses a version of the function,
        // so only the offset tables tell where the version is
        let mut choices: Vec<(u64, Routine)> = Vec::new();
        for (index, section) in sections.iter().enumerate() {
            if !matches!(section.sh_type, SHT_SYMTAB | SHT_DYNSYM) { continue; }
            let Some((symbols, strings)) = table(index as u32) else { continue };
            for symbol in symbols.iter() {
                // A file may use the same name for a function of its own
                let exported = symbol.st_bind() == STB_GLOBAL || symbol.st_bind() == STB_WEAK;
                let kind = symbol.st_symtype();
                if !exported || symbol.st_shndx == 0 || kind != STT_FUNC && kind != STT_GNU_IFUNC { continue; }
                let Some(routine) = strings.get(symbol.st_name as usize).ok().and_then(by_name) else { continue };
                if kind == STT_GNU_IFUNC {
                    choices.push((symbol.st_value, routine));
                } else {
                    found.push((bias.wrapping_add(symbol.st_value & !thumb), routine));
                }
            }
        }
        // What the file holds at an address, for tables without addends
        let stored = |address: u64| {
            let segment = file.segments()?.iter().find(|s| {
                s.p_type == PT_LOAD && (s.p_vaddr..s.p_vaddr.saturating_add(s.p_filesz)).contains(&address)
            })?;
            let at = (address - segment.p_vaddr + segment.p_offset) as usize;
            // Architectures of either byte order with IFUNC symbols store the lowest
            // byte first
            let mut word = [0; 8];
            word[..emu.arch.word()].copy_from_slice(contents.get(at..at + emu.arch.word())?);
            Some(u64::from_le_bytes(word))
        };
        for section in sections.iter() {
            match section.sh_type {
                SHT_RELA | SHT_REL => {
                    let Some((symbols, strings)) = table(section.sh_link) else { continue };
                    // Address, symbol and addend of each entry
                    let slots: Vec<(u64, u32, Option<u64>)> = if section.sh_type == SHT_RELA {
                        file.section_data_as_relas(&section)
                            .map(|r| r.map(|r| (r.r_offset, r.r_sym, Some(r.r_addend as u64))).collect()).unwrap_or_default()
                    } else {
                        file.section_data_as_rels(&section).map(|r| r.map(|r| (r.r_offset, r.r_sym, None)).collect()).unwrap_or_default()
                    };
                    for (slot, index, addend) in slots {
                        let routine = if index != 0 {
                            let Ok(symbol) = symbols.get(index as usize) else { continue };
                            strings.get(symbol.st_name as usize).ok().and_then(by_name)
                        } else {
                            // Calls inside a library name the choosing code itself
                            if choices.is_empty() { continue; }
                            let Some(chooser) = addend.or_else(|| stored(slot)) else { continue };
                            choices.iter().find(|&&(at, _)| at == chooser).map(|&(_, routine)| routine)
                        };
                        let Some(routine) = routine else { continue };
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
    // Serve the functions, or watch those that compare, from now on
    pub fn hook_routines(&mut self) {
        let exec = Perm(PermBit::Execute as u8);
        let mut calls = FastMap::default();
        for (address, routine) in find(self) {
            if !self.serves_strings && !routine.compares() { continue; }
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
        let value = match self.arch.argument_of(n, self.windows()) {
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
            _ => {}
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
            // The others search, so any byte may decide
            _ => return None,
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

    // Look at the arguments of a function that is about to start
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

// The helper that looks at the arguments of a function without serving it
pub fn helper(emu: &Emulator, routine: Routine) -> Helper {
    let mut reads = 1u128 << emu.arch.abi().stack_pointer;
    for n in 0..4 {
        if let Argument::Register(slot) = emu.arch.argument_of(n, emu.windows()) { reads |= 1 << slot; }
    }
    Helper { run: enter, args: [routine as u64, 0, 0], reads, writes: 0, addresses: 0, exact: true }
}

// Why a call needs more than the usual steps
enum Trouble {
    // A byte that decides the result holds no defined value, or the guest may not
    // read it
    Byte(u64),
    // Memory that a quick copy or fill cannot handle
    Unusual,
    Fault(MmuError),
}

impl Routine {
    // Whether the lanes of a group may pass different bytes as the second argument to
    // `group_routine`
    pub fn takes_byte(self) -> bool {
        use Routine::*;
        matches!(self, Memset | Memchr | Rawmemchr | Strchr | Strchrnul)
    }

    // Whether the function compares or measures strings
    fn compares(self) -> bool { self as u8 <= Routine::Memmem as u8 }

    // Whether the function writes memory
    fn writes(self) -> bool {
        use Routine::*;
        matches!(self, Memcpy | Mempcpy | Memset | Strcpy | Stpcpy | Strncpy | Strcat)
    }
}

// Distance from `start` to the first byte equal to `byte`, or also to the first
// zero, among the first `limit` bytes
#[inline(always)]
fn seek(memory: &Mmu, start: u64, limit: u64, byte: u8, or_zero: bool) -> Result<Option<u64>, Trouble> {
    let mut done = 0;
    while done < limit {
        let (value, perms) = memory.eight(start.wrapping_add(done) as usize);
        let end = if or_zero { zeros(value) } else { 0 };
        let missing = lacking(perms);
        let stop = zeros(value ^ every(byte)) | end | missing;
        if stop != 0 {
            let at = done + stop.trailing_zeros() as u64 / 8;
            if at >= limit { break; }
            if missing & stop & stop.wrapping_neg() != 0 { return Err(Trouble::Byte(start.wrapping_add(at))); }
            return Ok(Some(at));
        }
        done += 8;
    }
    Ok(None)
}

// Length of a string, or `limit` if no zero ends it before that
#[inline(always)]
fn length(memory: &Mmu, start: u64, limit: u64) -> Result<u64, Trouble> {
    Ok(seek(memory, start, limit, 0, false)?.unwrap_or(limit))
}

fn lower(word: u64) -> u64 { u64::from_ne_bytes(word.to_ne_bytes().map(|b| b.to_ascii_lowercase())) }

// The difference between two buffers: that of the first bytes that differ, or
// zero. Strings end at the first zero.
#[inline(always)]
fn compare(memory: &Mmu, a: u64, b: u64, limit: u64, string: bool, fold: bool) -> Result<i64, Trouble> {
    let mut done = 0;
    while done < limit {
        let (mut x, x_perms) = memory.eight(a.wrapping_add(done) as usize);
        let (mut y, y_perms) = memory.eight(b.wrapping_add(done) as usize);
        if fold { (x, y) = (lower(x), lower(y)); }
        let end = if string { zeros(x) } else { 0 };
        let missing = lacking(x_perms & y_perms);
        let stop = filled(x ^ y) | end | missing;
        if stop != 0 {
            let first = stop.trailing_zeros() & !7;
            let at = done + first as u64 / 8;
            if at >= limit { break; }
            if missing >> first & 0x80 != 0 {
                let start = if lacking(x_perms) >> first & 0x80 != 0 { a } else { b };
                return Err(Trouble::Byte(start.wrapping_add(at)));
            }
            return Ok((x >> first & 0xFF) as i64 - (y >> first & 0xFF) as i64);
        }
        done += 8;
    }
    Ok(0)
}

// The first place of the `size` bytes at `needle`
fn search(memory: &Mmu, haystack: u64, limit: u64, needle: u64, size: u64, string: bool) -> Result<Option<u64>, Trouble> {
    if size == 0 { return Ok(Some(0)); }
    let (first, perms) = memory.eight(needle as usize);
    if lacking(perms) & 0x80 != 0 { return Err(Trouble::Byte(needle)); }
    let mut done = 0;
    while done < limit {
        let Some(at) = seek(memory, haystack.wrapping_add(done), limit - done, first as u8, string)? else { break };
        done += at;
        // A string is over at its zero
        let here = haystack.wrapping_add(done);
        if string && memory.eight(here as usize).0 as u8 == 0 || limit - done < size { break; }
        if compare(memory, here, needle, size, string, false)? == 0 { return Ok(Some(done)); }
        done += 1;
    }
    Ok(None)
}

impl Emulator {
    fn copy_for(&mut self, to: u64, from: u64, size: u64, careful: bool) -> Result<(), Trouble> {
        let (to, from, size) = (to as usize, from as usize, size as usize);
        if self.memory.quick_copy(to, from, size) { return Ok(()); }
        if !careful { return Err(Trouble::Unusual); }
        self.memory.copy(to, from, size).map_err(Trouble::Fault)
    }

    fn fill_for(&mut self, to: u64, byte: u8, size: u64, careful: bool) -> Result<(), Trouble> {
        if self.memory.quick_fill(to as usize, byte, size as usize) { return Ok(()); }
        if !careful { return Err(Trouble::Unusual); }
        self.memory.fill(to as usize, byte, size as usize).map_err(Trouble::Fault)
    }

    // Compute the result of a function, and do its writes. Unless `careful` is set,
    // a call with unusual memory fails, and may run again from the start.
    #[inline(always)]
    fn answer(&mut self, routine: Routine, [a, b, c, d]: [u64; 4], careful: bool) -> Result<u64, Trouble> {
        use Routine::*;
        let byte = b as u8;
        let place = |at: Option<u64>| at.map_or(0, |at| a.wrapping_add(at));
        Ok(match routine {
            Strlen => length(&self.memory, a, u64::MAX)?,
            Strnlen => length(&self.memory, a, b)?,
            Memcmp => compare(&self.memory, a, b, c, false, false)? as u64,
            Strcmp => compare(&self.memory, a, b, u64::MAX, true, false)? as u64,
            Strncmp => compare(&self.memory, a, b, c, true, false)? as u64,
            Strcasecmp => compare(&self.memory, a, b, u64::MAX, true, true)? as u64,
            Strncasecmp => compare(&self.memory, a, b, c, true, true)? as u64,
            Strstr => {
                let size = length(&self.memory, b, u64::MAX)?;
                place(search(&self.memory, a, u64::MAX, b, size, true)?)
            }
            Memmem => place(search(&self.memory, a, b, c, d, false)?),
            Memcpy | Mempcpy => {
                self.copy_for(a, b, c, careful)?;
                if routine == Memcpy { a } else { a.wrapping_add(c) }
            }
            Memset => {
                self.fill_for(a, byte, c, careful)?;
                a
            }
            Memchr => place(seek(&self.memory, a, c, byte, false)?),
            Rawmemchr => place(seek(&self.memory, a, u64::MAX, byte, false)?),
            Memrchr => {
                let mut at = c;
                loop {
                    if at == 0 { break 0; }
                    at -= 1;
                    let here = a.wrapping_add(at);
                    let (value, perms) = self.memory.eight(here as usize);
                    if lacking(perms) & 0x80 != 0 { return Err(Trouble::Byte(here)); }
                    if value as u8 == byte { break here; }
                }
            }
            Strchrnul => place(seek(&self.memory, a, u64::MAX, byte, true)?),
            Strchr => {
                let here = place(seek(&self.memory, a, u64::MAX, byte, true)?);
                if self.memory.eight(here as usize).0 as u8 == byte { here } else { 0 }
            }
            Strrchr => {
                let (mut last, mut here) = (0, a);
                loop {
                    here = here.wrapping_add(seek(&self.memory, here, u64::MAX, byte, true)?.unwrap_or(0));
                    let found = self.memory.eight(here as usize).0 as u8;
                    if found == byte { last = here; }
                    if found == 0 { break last; }
                    here = here.wrapping_add(1);
                }
            }
            Strcpy | Stpcpy => {
                let size = length(&self.memory, b, u64::MAX)?;
                self.copy_for(a, b, size + 1, careful)?;
                if routine == Strcpy { a } else { a.wrapping_add(size) }
            }
            Strncpy => {
                let size = length(&self.memory, b, c)?;
                self.copy_for(a, b, size, careful)?;
                self.fill_for(a.wrapping_add(size), 0, c - size, careful)?;
                a
            }
            Strcat => {
                let (end, size) = (length(&self.memory, a, u64::MAX)?, length(&self.memory, b, u64::MAX)?);
                self.copy_for(a.wrapping_add(end), b, size + 1, careful)?;
                a
            }
        })
    }

    // The results of a function whose lanes all pass the same arguments, except that
    // the byte of memset or of a search may differ. One pass over the memory of the
    // group does the work of four. Returns None, and changes nothing, if the memory
    // holds something unusual, or if the function is too rare for a version of its own.
    //
    // SAFETY: the processor needs AVX2
    #[target_feature(enable = "avx2")]
    pub unsafe fn group_routine(lanes: &mut [&mut Emulator; LANES], routine: Routine, [a, b, c, _]: [u64; 4], second: [u64; LANES]) -> Option<[u64; LANES]> {
        use Routine::*;
        let (to, size) = (a as usize, c as usize);
        let [one, two, three, four] = lanes;
        let mut memories = [&mut one.memory, &mut two.memory, &mut three.memory, &mut four.memory];
        let same = |result: u64| Some([result; LANES]);
        match routine {
            Memcpy | Mempcpy => return if Mmu::copy_group(&mut memories, to, b as usize, size) {
                same(if routine == Memcpy { a } else { a.wrapping_add(c) })
            } else {
                None
            },
            _ => {}
        }
        let bytes = second.map(|byte| byte as u8);
        let first = &*memories[0];
        let place = |found: Option<u64>| found.map_or(0, |at| a.wrapping_add(at));
        // SAFETY: the caller has made sure
        let seek = |limit: u64, bytes: [u8; LANES], or_zero: bool| unsafe { first.seek_group(to, limit, bytes, or_zero) };
        let compare = |limit: u64, string: bool, fold: bool| unsafe {
            Some(first.compare_group(to, b as usize, limit, string, fold)?.map(|difference| difference as u64))
        };
        match routine {
            Memset => if Mmu::fill_group_bytes(&mut memories, to, bytes, size) { same(a) } else { None },
            Strlen => Some(seek(u64::MAX, [0; LANES], false)?.map(|end| end.unwrap_or(0))),
            Strnlen => Some(seek(b, [0; LANES], false)?.map(|end| end.unwrap_or(b))),
            Memchr => Some(seek(c, bytes, false)?.map(place)),
            Rawmemchr => Some(seek(u64::MAX, bytes, false)?.map(place)),
            Strchrnul => Some(seek(u64::MAX, bytes, true)?.map(place)),
            Strchr => {
                let found = seek(u64::MAX, bytes, true)?.map(place);
                Some(std::array::from_fn(|lane| {
                    let here = memories[lane].eight(found[lane] as usize).0 as u8;
                    if here == bytes[lane] { found[lane] } else { 0 }
                }))
            }
            Memcmp => compare(c, false, false),
            Strcmp => compare(u64::MAX, true, false),
            Strncmp => compare(c, true, false),
            Strcasecmp => compare(u64::MAX, true, true),
            Strncasecmp => compare(c, true, true),
            Memcpy | Mempcpy | Strstr | Memmem | Memrchr | Strrchr | Strcpy | Stpcpy | Strncpy | Strcat => None,
        }
    }

    // An argument, unless it holds undefined bits
    #[inline(always)]
    pub fn quick_argument(&self, n: usize, live: u128) -> Option<u64> {
        match self.arch.argument_of(n, self.windows()) {
            Argument::Register(slot) => (live >> slot & 1 == 0).then(|| self.regs.get(slot) & self.word_mask()),
            Argument::Stack(offset) => self.quick_word(self.sp().wrapping_add(offset)),
        }
    }

    // A word of the stack, which nearly always lies in one word of the storage
    #[inline(always)]
    pub fn quick_word(&self, addr: u64) -> Option<u64> {
        let size = self.arch.word();
        let Some(value) = self.memory.quick_read(addr as usize, size) else { return self.read_word(addr, 0).ok() };
        Some(if self.arch.big_endian() { value.swap_bytes() >> (64 - 8 * size) } else { value })
    }

    // Results of a calling convention with pointers of 32 bits in registers of 64
    // carry the sign
    pub fn finish_routine(&mut self, result: u64) {
        self.set_result(if self.arch.word() == 8 { result } else { result as i32 as i64 as u64 });
    }

    // Serve a function whose arguments and memory hold nothing unusual. `live`
    // tells which registers hold undefined bits. Returns false if `serve_routine`
    // has to do it.
    pub fn quick_routine(&mut self, routine: Routine, live: u128) -> bool {
        if self.coverage.mode == Mode::Trace { return false; }
        let mut arguments = [0; 4];
        for (n, argument) in arguments.iter_mut().take(routine.arguments()).enumerate() {
            let Some(value) = self.quick_argument(n, live) else { return false };
            *argument = value;
        }
        let Some(target) = self.return_target(live) else { return false };
        let Ok(result) = self.answer(routine, arguments, false) else { return false };
        self.finish_routine(result);
        self.return_to(target);
        true
    }

    // Serve any call of a function and return to its caller
    pub fn serve_routine(&mut self, routine: Routine) -> Result<(), EmuExit> {
        let mut arguments = [0; 4];
        for (n, argument) in arguments.iter_mut().take(routine.arguments()).enumerate() {
            *argument = match self.arch.argument_of(n, self.windows()) {
                Argument::Register(slot) => {
                    self.require(slot)?;
                    self.regs.get(slot) & self.word_mask()
                }
                Argument::Stack(offset) => self.read_word(self.sp().wrapping_add(offset), 0)?,
            };
        }
        if self.coverage.mode == Mode::Trace { self.record_routine(routine, arguments); }
        // Undefined bytes cause one report. They count as defined from then on, and
        // the function starts again.
        let mut undefined = None;
        let result = loop {
            match self.answer(routine, arguments, true) {
                Ok(result) => break result,
                Err(Trouble::Byte(at)) => {
                    let at = VirtAddr(at as usize);
                    if !self.memory.is_undefined(at) {
                        // An earlier part of the buffer was undefined
                        if undefined.is_some() { break 0; }
                        self.memory.check(at, 1, Perm(PermBit::Read as u8))?;
                        unreachable!("the byte at {at:x?} is readable");
                    }
                    undefined.get_or_insert(at);
                    self.memory.accept_uninit(at);
                    if routine.writes() { break 0; }
                }
                Err(Trouble::Fault(error)) => return Err(error.into()),
                Err(Trouble::Unusual) => unreachable!("careful calls handle everything"),
            }
        };
        if let Some(at) = undefined { return Err(EmuExit::UninitUse(at)); }
        self.finish_routine(result);
        self.return_from_call()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::mmu::UninitMode;
    use crate::riscv::Register;
    use nightcrawler::Rng;

    const SIZE: usize = 4096;
    const BACK: u64 = 0x1234;

    // What the function has to return and to write, on plain bytes. `None` stands
    // for a call that leaves the buffers.
    fn expected(routine: Routine, bytes: &mut [u8], a: usize, args: [usize; 3]) -> Option<u64> {
        use Routine::*;
        let [b, c, d] = args;
        let byte = b as u8;
        let end = |bytes: &[u8], at: usize| bytes[at..].iter().position(|&x| x == 0).map(|n| at + n);
        let sign = |x: &[u8], y: &[u8]| x.iter().zip(y).find(|(x, y)| x != y).map_or(0, |(&x, &y)| (x as i64 - y as i64) as u64);
        let or_zero = |at: Option<usize>| at.map_or(0, |at| at as u64);
        let folded = |bytes: &[u8]| bytes.to_ascii_lowercase();
        Some(match routine {
            Strlen => (end(bytes, a)? - a) as u64,
            Strnlen => bytes[a..].iter().take(b).position(|&x| x == 0).unwrap_or(b) as u64,
            Memcmp => sign(&bytes[a..a + c], &bytes[b..b + c]),
            Strcmp | Strncmp | Strcasecmp | Strncasecmp => {
                let limit = if matches!(routine, Strcmp | Strcasecmp) { usize::MAX } else { c };
                let (x, y) = (&bytes[a..=end(bytes, a)?], &bytes[b..=end(bytes, b)?]);
                let (x, y) = (&x[..x.len().min(limit)], &y[..y.len().min(limit)]);
                if matches!(routine, Strcasecmp | Strncasecmp) { sign(&folded(x), &folded(y)) } else { sign(x, y) }
            }
            Strstr => {
                let (x, y) = (&bytes[a..end(bytes, a)?], &bytes[b..end(bytes, b)?]);
                if y.is_empty() { a as u64 } else { or_zero(x.windows(y.len()).position(|w| w == y).map(|n| a + n)) }
            }
            Memmem => {
                let (x, y) = (&bytes[a..a + b], &bytes[c..c + d]);
                if d == 0 { a as u64 } else { or_zero(x.windows(d).position(|w| w == y).map(|n| a + n)) }
            }
            Memcpy | Mempcpy => {
                bytes.copy_within(b..b + c, a);
                (if routine == Memcpy { a } else { a + c }) as u64
            }
            Memset => {
                bytes[a..a + c].fill(byte);
                a as u64
            }
            Memchr => or_zero(bytes[a..a + c].iter().position(|&x| x == byte).map(|n| a + n)),
            Memrchr => or_zero(bytes[a..a + c].iter().rposition(|&x| x == byte).map(|n| a + n)),
            Rawmemchr => (a + bytes[a..].iter().position(|&x| x == byte)?) as u64,
            Strchrnul => (a + bytes[a..].iter().position(|&x| x == byte || x == 0)?) as u64,
            Strchr => or_zero(bytes[a..=end(bytes, a)?].iter().position(|&x| x == byte).map(|n| a + n)),
            Strrchr => or_zero(bytes[a..=end(bytes, a)?].iter().rposition(|&x| x == byte).map(|n| a + n)),
            Strcpy | Stpcpy => {
                let size = end(bytes, b)? - b;
                bytes.copy_within(b..=b + size, a);
                (if routine == Strcpy { a } else { a + size }) as u64
            }
            Strncpy => {
                let size = bytes[b..].iter().take(c).position(|&x| x == 0).unwrap_or(c);
                bytes.copy_within(b..b + size, a);
                bytes[a + size..a + c].fill(0);
                a as u64
            }
            Strcat => {
                let (at, size) = (end(bytes, a)?, end(bytes, b)? - b);
                bytes.copy_within(b..=b + size, at);
                a as u64
            }
        })
    }

    fn call(emu: &mut Emulator, args: [u64; 4]) {
        for (slot, arg) in (10..).zip(args) { emu.set_gpr(slot, arg); }
        emu.set_reg(Register::Ra, BACK);
        emu.set_pc(0x40);
    }

    #[test]
    fn functions_match_a_plain_version_in_one_lane_and_in_four() {
        let mut rng = Rng::new_with_seed(7);
        let mut pick = |n: usize| (rng.rng() >> 8) % n;
        let base = Emulator::new(Arch::Riscv64, 1 << 20, UninitMode::Word);
        let mut done = 0;
        for lanes in [1, 4] {
            let mut group = base.fork_lanes(lanes);
            let emu = &mut group[lanes - 1];
            // Two buffers with a gap, so that no copy overlaps
            let start = emu.memory.alloc(2 * SIZE).unwrap().0;
            for round in 0..20_000 {
                let routine = ROUTINES[round % ROUTINES.len()];
                // Few different bytes, so that searches succeed now and then
                let mut bytes: Vec<u8> = (0..2 * SIZE).map(|_| [0, b'a', b'A', b'b', 0x80, 0xFF, 1, b'a'][pick(8)]).collect();
                let length = [3, 9, 20, 70, 300][pick(5)];
                let (a, b) = (pick(64), SIZE + pick(64));
                for at in [a, b] {
                    let size = pick(length);
                    let same = bytes[a..a + size].iter().map(|&x| if x == 0 { b'c' } else { x }).collect::<Vec<_>>();
                    if pick(3) > 0 { bytes[at..at + size].copy_from_slice(&same); }
                }
                let count = pick(length);
                let args = match routine.arguments() {
                    _ if matches!(routine, Routine::Memset | Routine::Memchr | Routine::Memrchr | Routine::Rawmemchr
                        | Routine::Strchr | Routine::Strchrnul | Routine::Strrchr) => [bytes[pick(100)] as usize, count, 0],
                    _ if routine == Routine::Strnlen => [count, 0, 0],
                    4 => [count, b, pick(4)],
                    _ => [b, count, 0],
                };
                emu.memory.write_from(VirtAddr(start), &bytes).unwrap();
                let Some(result) = expected(routine, &mut bytes, a, args) else { continue };
                let place = |at: usize| (start + at) as u64;
                // Offsets of zero mean "not found" or a count, and any other one moves
                let pointer = !matches!(routine, Routine::Strlen | Routine::Strnlen) && !matches!(routine, Routine::Memcmp | Routine::Strcmp | Routine::Strncmp | Routine::Strcasecmp | Routine::Strncasecmp);
                let wide = if result == 0 && !matches!(a, 0) || !pointer { result } else { place(result as usize) };
                let mut given = [place(a), args[0] as u64, args[1] as u64, args[2] as u64];
                match routine {
                    Routine::Memmem => given[2] = place(b),
                    _ if args[0] == b => given[1] = place(b),
                    _ => {}
                }
                if a == 0 && result == 0 && pointer { continue; }
                call(emu, given);
                let quick = emu.quick_routine(routine, 0);
                assert!(quick, "{routine:?} needed the long way");
                let got = emu.reg(Register::A0);
                assert_eq!(got, wide, "{routine:?} {lanes} lanes, a {a} b {b} args {args:?}");
                assert_eq!(emu.pc(), BACK);
                let after = emu.memory.read_vec(VirtAddr(start), 2 * SIZE, Perm(PermBit::Read as u8)).unwrap();
                assert!(after == bytes, "{routine:?} {lanes} lanes, a {a} b {b} args {args:?}");
                done += 1;
            }
        }
        assert!(done > 20_000, "{done}");
    }

    // The long way serves the same calls, and copies the state of every byte
    #[test]
    fn copies_keep_undefined_bytes_and_faults_name_the_first_bad_one() {
        for lanes in [1, 4] {
            let base = Emulator::new(Arch::Riscv64, 1 << 20, UninitMode::Precise);
            let mut group = base.fork_lanes(lanes);
            let emu = &mut group[lanes - 1];
            let (from, to) = (emu.memory.alloc(40).unwrap().0 as u64, emu.memory.alloc(40).unwrap().0 as u64);
            emu.memory.write_from(VirtAddr(from as usize), &[7; 10]).unwrap();
            emu.memory.write_from(VirtAddr(from as usize + 11), &[8; 20]).unwrap();

            call(emu, [to + 3, from, 30, 0]);
            assert!(!emu.quick_routine(Routine::Memcpy, 0));
            assert_eq!(emu.serve_routine(Routine::Memcpy), Ok(()));
            for i in 0..40u64 {
                let defined = (3..33).contains(&i) && i != 13;
                assert_eq!(emu.memory.is_undefined(VirtAddr((to + i) as usize)), !defined, "byte {i}");
            }

            // One byte too many, on either side
            for (args, bad) in [([to, from + 10, 31, 0], from + 40), ([to + 10, from, 31, 0], to + 40)] {
                call(emu, args);
                emu.memory.accept_uninit(VirtAddr(from as usize + 8));
                let exit = emu.serve_routine(Routine::Memcpy).unwrap_err();
                assert!(format!("{exit:x?}").contains(&format!("{bad:x}")), "{exit:x?} instead of {bad:x}");
            }

            // A string without an end stops at the first byte behind the block
            emu.memory.write_from(VirtAddr(to as usize), &[b'x'; 40]).unwrap();
            call(emu, [to, 0, 0, 0]);
            assert_eq!(emu.serve_routine(Routine::Strlen), Err(EmuExit::ReadFault(VirtAddr(to as usize + 40))));

            // An undefined length is worth a report. Then the call goes on.
            let fresh = emu.memory.alloc(24).unwrap();
            emu.memory.write_from(fresh, b"abc").unwrap();
            call(emu, [fresh.0 as u64, 0, 0, 0]);
            assert!(!emu.quick_routine(Routine::Strlen, 0));
            assert_eq!(emu.serve_routine(Routine::Strlen), Err(EmuExit::UninitUse(VirtAddr(fresh.0 + 3))));
            assert_eq!(emu.serve_routine(Routine::Strlen), Ok(()));
            assert_eq!(emu.reg(Register::A0), 3);
        }
    }

    // memmove allows an overlap in both directions
    #[test]
    fn overlapping_copies_keep_the_bytes() {
        for lanes in [1, 4] {
            let base = Emulator::new(Arch::Riscv64, 1 << 20, UninitMode::Word);
            let mut group = base.fork_lanes(lanes);
            let emu = &mut group[lanes - 1];
            let start = emu.memory.alloc(256).unwrap().0;
            for (to, from, size) in [(3, 0, 100), (0, 3, 100), (8, 0, 64), (0, 8, 64), (1, 0, 9), (17, 20, 5), (40, 9, 200)] {
                let mut bytes: Vec<u8> = (0..=255).collect();
                emu.memory.write_from(VirtAddr(start), &bytes).unwrap();
                call(emu, [(start + to) as u64, (start + from) as u64, size as u64, 0]);
                if !emu.quick_routine(Routine::Memcpy, 0) { emu.serve_routine(Routine::Memcpy).unwrap(); }
                bytes.copy_within(from..from + size, to);
                assert_eq!(emu.memory.read_vec(VirtAddr(start), 256, Perm(PermBit::Read as u8)).unwrap(), bytes, "{lanes} lanes, {to} {from} {size}");
            }
        }
    }
}
