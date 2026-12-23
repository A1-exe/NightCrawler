// Build a Linux process image: ELF segments, program interpreter, heap and stack

use elf::abi::{ET_DYN, ET_EXEC, PF_X, PT_INTERP, PT_LOAD, PT_PHDR, SHT_DYNSYM, SHT_SYMTAB, STT_FUNC, STT_NOTYPE, STT_OBJECT};
use elf::{endian::AnyEndian, symbol::SymbolTable, ElfBytes};

use crate::arch::{Arch, MipsAbi};
use crate::emu::{EmuExit, Emulator};
use crate::files::{FileType, Files};
use crate::heap::{heap_symbols, HeapCall};
use crate::lift::mips::{NAN_2008, WIDE_FPU};
use crate::state::MODE;
use crate::mmu::{page_align, Perm, PermBit, VirtAddr, FAR_PIECE, MAX_SCATTERED, PAGE_SIZE};

// Auxiliary vector keys, from the kernel's auxvec.h
const AT_NULL: u64 = 0;
const AT_PHDR: u64 = 3;
const AT_PHENT: u64 = 4;
const AT_PHNUM: u64 = 5;
const AT_PAGESZ: u64 = 6;
const AT_BASE: u64 = 7;
const AT_FLAGS: u64 = 8;
const AT_ENTRY: u64 = 9;
const AT_UID: u64 = 11;
const AT_EUID: u64 = 12;
const AT_GID: u64 = 13;
const AT_EGID: u64 = 14;
const AT_PLATFORM: u64 = 15;
const AT_HWCAP: u64 = 16;
const AT_SECURE: u64 = 23;
const AT_RANDOM: u64 = 25;
const AT_EXECFN: u64 = 31;

pub const STACK_SIZE: usize = 1024 * 1024;

// Position-independent programs have no preferred address
const PIE_BASE: usize = 0x10_0000;

// Features of the processor that C libraries look for
fn hwcap(arch: Arch, riscv_arch: Option<&str>) -> u64 {
    match arch {
        Arch::Riscv64 | Arch::Riscv32 => crate::riscv::hwcap(arch, riscv_arch),
        // CPUID leaf 1 reports the same bits in EDX
        Arch::X86_64 | Arch::I386 => crate::x86::FEATURES_EDX as u64,
        /* FP and ASIMD */ Arch::Aarch64 => 0b11,
        /* HALF, THUMB, FAST_MULT, VFP, EDSP, VFPv3, VFPv3D16 and TLS */ Arch::Arm => 0xE0D6,
        Arch::Mips { .. } => 0,
    }
}

// What an ELF file says about the process that it needs
pub struct Program {
    pub arch: Arch,
    // End of the addresses that a program with fixed addresses occupies
    pub end: usize,
    // The pieces of memory that it occupies, as `Mmu::scattered` expects them
    pub pieces: Vec<usize>,
}

// Highest end of a range of memory. The last page of a 64-bit address space stays
// empty, as it does on real systems.
fn highest_end(arch: Arch) -> u64 {
    if arch.word() == 8 { 0u64.wrapping_sub(PAGE_SIZE as u64) } else { 1 << 32 }
}

// Inspect a program before any memory exists
pub fn inspect(path: &str) -> Result<Program, EmuExit> {
    let contents = std::fs::read(path).map_err(|e| load_error(format!("Cannot read {path}: {e}")))?;
    let file = ElfBytes::<AnyEndian>::minimal_parse(&contents)
        .map_err(|e| load_error(format!("{path}: not a valid ELF file: {e}")))?;
    let arch = Arch::of(&file.ehdr).ok_or_else(|| load_error(format!("{path}: unsupported architecture")))?;
    let mut end = 0;
    let mut pieces = Vec::new();
    if file.ehdr.e_type == ET_EXEC {
        for segment in file.segments().into_iter().flatten().filter(|s| s.p_type == PT_LOAD && s.p_memsz > 0) {
            let last = segment.p_vaddr.saturating_add(segment.p_memsz);
            // Keep link addresses within the guest address space
            if last > highest_end(arch) || segment.p_memsz > MAX_SCATTERED as u64 {
                return Err(load_error(format!("{path}: segments lie too high")));
            }
            end = end.max(last);
            pieces.extend(segment.p_vaddr as usize / FAR_PIECE..=(last - 1) as usize / FAR_PIECE);
        }
        pieces.sort_unstable();
        pieces.dedup();
    }
    Ok(Program { arch, end: page_align(end as usize), pieces })
}

// Find the address of a symbol in the files that the guest has mapped so far, the
// program first. The name of a file stands for its first byte, so that the places
// which `Emulator::describe` prints work as well.
pub fn find_symbol(emu: &Emulator, name: &str) -> Option<u64> {
    if let Some(address) = emu.machine.as_ref().and_then(|machine| machine.symbol(name)) { return Some(address); }
    let defined = emu.images.iter().find_map(|(range, offset, path)| {
        let contents = std::fs::read(path).ok()?;
        let file = ElfBytes::<AnyEndian>::minimal_parse(&contents).ok()?;
        let offset = *offset as u64;
        // Every address of the file moved by the same distance as this segment
        let segment = file.segments()?.iter().find(|s| {
            let start = s.p_offset & !(PAGE_SIZE as u64 - 1);
            s.p_type == PT_LOAD && s.p_flags & PF_X != 0 && (start..s.p_offset + s.p_filesz).contains(&offset)
        })?;
        let bias = (range.start as u64).wrapping_sub(segment.p_vaddr.wrapping_add(offset).wrapping_sub(segment.p_offset));
        let sections = file.section_headers()?;
        for section in sections.iter().filter(|s| s.sh_type == SHT_SYMTAB || s.sh_type == SHT_DYNSYM) {
            let Ok(strings) = sections.get(section.sh_link as usize) else { continue };
            let (Ok(strings), Ok((data, _))) = (file.section_data_as_strtab(&strings), file.section_data(&section)) else { continue };
            let symbols = SymbolTable::new(file.ehdr.endianness, file.ehdr.class, data);
            let found = symbols.iter().find(|symbol| {
                symbol.st_shndx != 0 && matches!(symbol.st_symtype(), STT_FUNC | STT_OBJECT | STT_NOTYPE)
                    && strings.get(symbol.st_name as usize).is_ok_and(|found| found == name)
            });
            if let Some(symbol) = found {
                // The lowest bit of an ARM function marks Thumb code
                let thumb = (emu.arch == Arch::Arm && symbol.st_symtype() == STT_FUNC) as u64;
                return Some(bias.wrapping_add(symbol.st_value & !thumb));
            }
        }
        None
    });
    defined.or_else(|| {
        let (range, offset, _) = emu.images.iter().find(|(_, _, path)| path.rsplit('/').next() == Some(name))?;
        Some((range.start as u64).wrapping_sub(*offset as u64))
    })
}

struct Image {
    entry: usize,
    // Address that the first segment landed at, minus its link-time address
    bias: usize,
    phdr: usize,
    phnum: usize,
    end: usize,
    interpreter: Option<String>,
    // Allocation functions that this file defines
    heap_calls: Vec<(usize, HeapCall)>,
    // Decoder mode of its code
    mode: u64,
    // Value of the Tag_RISCV_arch attribute for RISC-V ELF files
    riscv_arch: Option<String>,
}

// Read the Tag_RISCV_arch attribute from a RISC-V ELF file.
fn riscv_arch(file: &ElfBytes<AnyEndian>) -> Option<String> {
    const SHT_RISCV_ATTRIBUTES: u32 = 0x7000_0003;
    let section = file.section_headers()?.iter().find(|s| s.sh_type == SHT_RISCV_ATTRIBUTES)?;
    let (data, None) = file.section_data(&section).ok()? else { return None };
    let start = data.windows(4).position(|w| w == b"rv32" || w == b"rv64")?;
    let rest = &data[start..];
    let end = rest.iter().position(|&b| b == 0)?;
    std::str::from_utf8(&rest[..end]).ok().map(str::to_string)
}

// Which variant of the floating-point unit a MIPS program needs
fn mips_mode(arch: Arch, file: &ElfBytes<AnyEndian>, contents: &[u8]) -> u64 {
    const EF_MIPS_FP64: u32 = 0x200;
    const EF_MIPS_NAN2008: u32 = 0x400;
    const PT_MIPS_ABIFLAGS: u32 = 0x7000_0003;
    // The kind of floating-point code follows three sizes of registers
    let kind = file.segments().into_iter().flatten().find(|s| s.p_type == PT_MIPS_ABIFLAGS)
        .and_then(|s| contents.get(s.p_offset as usize + 7));
    let narrow = matches!(arch, Arch::Mips { abi: MipsAbi::O32, .. });
    let wide = !narrow || match kind {
        Some(kind) => matches!(kind, 6 | 7),
        None => file.ehdr.e_flags & EF_MIPS_FP64 != 0,
    };
    let nan = file.ehdr.e_flags & EF_MIPS_NAN2008 != 0;
    wide as u64 * WIDE_FPU | nan as u64 * NAN_2008
}

fn load_error(message: impl Into<String>) -> EmuExit {
    EmuExit::LoadError(message.into())
}

impl Emulator {
    // Translate a guest path to a host path. The sysroot shadows the host, and
    // the host's own libraries stay hidden because they target another machine.
    pub fn host_path(&self, path: &str) -> String {
        if !path.starts_with('/') || self.sysroot.is_empty() || self.sysroot == "/" {
            return path.to_string();
        }
        let shadowed = format!("{}{}", self.sysroot, path);
        let system = ["/lib", "/usr/lib", "/etc/ld.so."];
        if system.iter().any(|dir| path.starts_with(dir)) || std::path::Path::new(&shadowed).exists() {
            shadowed
        } else {
            path.to_string()
        }
    }

    // Map the PT_LOAD segments of one ELF file
    fn map_image(&mut self, path: &str) -> Result<Image, EmuExit> {
        let contents = std::fs::read(path).map_err(|e| load_error(format!("Cannot read {path}: {e}")))?;
        let parse_error = |what: &str| load_error(format!("{path}: {what}"));

        let file = ElfBytes::<AnyEndian>::minimal_parse(&contents)
            .map_err(|e| parse_error(&format!("not a valid ELF file: {e}")))?;
        if Arch::of(&file.ehdr) != Some(self.arch) {
            return Err(parse_error(&format!("not a program for {}", self.arch.name())));
        }
        let segments = file.segments().ok_or_else(|| parse_error("no program headers"))?;
        let loads = || segments.iter().filter(|s| s.p_type == PT_LOAD);

        let low = loads().map(|s| s.p_vaddr).min().ok_or_else(|| parse_error("no loadable segments"))? as usize;
        let high = loads().try_fold(0, |end, s| Some(end.max(s.p_vaddr.checked_add(s.p_memsz)?)))
            .filter(|&end| end <= highest_end(self.arch))
            .ok_or_else(|| parse_error("segments do not fit in guest memory"))? as usize;

        let bias = match file.ehdr.e_type {
            ET_EXEC => {
                for segment in loads() {
                    let end = page_align((segment.p_vaddr + segment.p_memsz) as usize);
                    // High images live in far memory and must not push `alloc_base` out of the window
                    if end <= self.memory.alloc_end {
                        self.memory.alloc_base.0 = self.memory.alloc_base.0.max(end);
                    }
                }
                0
            }
            ET_DYN => {
                let align = loads().map(|s| s.p_align).max().unwrap_or(0).max(PAGE_SIZE as u64) as usize;
                if !align.is_power_of_two() { return Err(parse_error("bad segment alignment")); }
                let low = low & !(align - 1);
                self.memory.alloc_base.0 = self.memory.alloc_base.0.max(PIE_BASE);
                self.memory.reserve(page_align(high) - low, align)?.0 - low
            }
            _ => return Err(parse_error("not an executable")),
        };

        for segment in loads() {
            let offset = segment.p_offset as usize;
            let data = offset.checked_add(segment.p_filesz as usize)
                .and_then(|end| contents.get(offset..end))
                .filter(|data| data.len() as u64 <= segment.p_memsz)
                .ok_or_else(|| parse_error("segment lies outside the file"))?;
            // ELF segment flags use the same bits as PermBit
            let perm = Perm(segment.p_flags as u8 & 0b111);
            // The permissions end with the segment, not with its last page, so
            // overflows out of global data fault
            let addr = VirtAddr(bias + segment.p_vaddr as usize);
            if file.ehdr.e_type == ET_EXEC {
                self.memory.reach(addr, segment.p_memsz as usize)?;
            }
            self.memory.map(addr, segment.p_memsz as usize, data, perm)?;
            if perm.0 & PermBit::Execute as u8 != 0 {
                self.add_image(addr.0, segment.p_memsz as usize, offset, path);
            }
        }

        // Programs find their own headers through the auxiliary vector
        let headers = file.ehdr.e_phoff;
        let phdr = segments.iter().find(|s| s.p_type == PT_PHDR).map(|s| s.p_vaddr)
            .or_else(|| loads().find(|s| (s.p_offset..s.p_offset + s.p_filesz).contains(&headers))
                .map(|s| s.p_vaddr + headers - s.p_offset))
            .unwrap_or(0) as usize;

        let interpreter = segments.iter().find(|s| s.p_type == PT_INTERP).map(|s| {
            let end = (s.p_offset + s.p_filesz) as usize;
            let name = contents.get(s.p_offset as usize..end).unwrap_or_default();
            String::from_utf8_lossy(name).trim_end_matches('\0').to_string()
        });

        Ok(Image {
            entry: bias + file.ehdr.e_entry as usize,
            bias,
            phdr: bias + phdr,
            phnum: segments.iter().count(),
            end: bias + high,
            interpreter,
            heap_calls: heap_symbols(&contents).iter().map(|s| (bias + s.address, s.call)).collect(),
            mode: if self.arch.is_mips() { mips_mode(self.arch, &file, &contents) } else { 0 },
            riscv_arch: self.arch.is_riscv().then(|| riscv_arch(&file)).flatten(),
        })
    }

    // Load a program and set up everything that the kernel prepares for it
    pub fn load(&mut self, path: &str, args: &[String], env: &[String], stdin: FileType) -> Result<(), EmuExit> {
        let program = self.map_image(path)?;
        self.program = std::fs::canonicalize(path).map_or(path.to_string(), |p| p.to_string_lossy().into_owned());

        // The heap starts after the program and may take a quarter of the free
        // memory. A one-page gap catches overflows from global data into the heap.
        let free = self.memory.alloc_end.saturating_sub(self.memory.alloc_base.0);
        let heap = self.memory.reserve(free / 4, PAGE_SIZE)?.0 + PAGE_SIZE;
        self.brk = VirtAddr(heap);
        self.brk_region = heap..self.memory.alloc_base.0;
        if self.check_heap {
            // malloc no longer moves the program break, so it needs little room
            let middle = page_align(heap + (self.brk_region.end - heap) / 8);
            // SSE code reads strings in blocks of 64 bytes. With a gap of that
            // size, such a read never touches a second allocation.
            let gap = if matches!(self.arch, Arch::X86_64 | Arch::I386) { 0x40 } else { 0x10 };
            self.memory.set_arena(middle..self.brk_region.end, gap);
            self.brk_region.end = middle;
            for (address, call) in program.heap_calls {
                self.hook_heap_call(address, call);
            }
        }

        let (entry, interpreter_base, riscv_arch) = match &program.interpreter {
            Some(name) => {
                let image = self.map_image(&self.host_path(name)).map_err(|e| match e {
                    EmuExit::LoadError(e) => load_error(format!("{e} (set --sysroot to a root directory for {})", self.arch.name())),
                    e => e,
                })?;
                // ld.so allocates from the unused tail of its last data page
                // before libc provides malloc, so that tail must be writable
                let rw = Perm(PermBit::Read as u8 | PermBit::Write as u8);
                self.memory.set_perms(VirtAddr(image.end), page_align(image.end) - image.end, rw)?;
                (image.entry, image.bias, image.riscv_arch)
            }
            None => (program.entry, 0, program.riscv_arch),
        };

        // Signal handlers return to this code
        let trampoline = self.memory.reserve(PAGE_SIZE, PAGE_SIZE)?;
        let code = self.arch.trampoline();
        let rx = Perm(PermBit::Read as u8 | PermBit::Execute as u8);
        self.memory.map(trampoline, code.len(), &code, rx)?;
        self.process.trampoline = trampoline.0 as u64;

        // The page that `reserve` skips below the stack stops runaway recursion
        self.memory.reserve(PAGE_SIZE, PAGE_SIZE)?;
        let stack = self.memory.alloc(STACK_SIZE)?.0;
        self.memory.reserve(0, PAGE_SIZE)?;
        self.stack = stack..stack + STACK_SIZE;
        let mut top = stack + STACK_SIZE;

        let mut push = |emu: &mut Self, bytes: &[u8]| -> Result<u64, EmuExit> {
            top = top.checked_sub(bytes.len()).filter(|&t| t > stack)
                .ok_or_else(|| load_error("arguments exceed the stack"))?;
            emu.memory.write_from(VirtAddr(top), bytes)?;
            Ok(top as u64)
        };
        let mut push_strings = |emu: &mut Self, strings: &[String]| -> Result<Vec<u64>, EmuExit> {
            strings.iter().map(|s| push(emu, &[s.as_bytes(), b"\0"].concat())).collect()
        };
        let env = push_strings(self, env)?;
        let args = push_strings(self, args)?;
        let exec_name = push(self, &[path.as_bytes(), b"\0"].concat())?;
        // glibc derives its stack canary from these bytes. They stay constant so
        // that runs repeat exactly.
        let random = push(self, b"NightCrawler\x5a\xa5\x3c\xc3")?;

        let platform = push(self, &[self.arch.abi().machine.as_bytes(), b"\0"].concat())?;

        let word = self.arch.word();
        let auxv: [(u64, u64); 17] = [
            (AT_PHDR, program.phdr as u64),
            (AT_PHENT, if word == 8 { 56 } else { 32 }),
            (AT_PHNUM, program.phnum as u64),
            (AT_PAGESZ, PAGE_SIZE as u64),
            (AT_BASE, interpreter_base as u64),
            (AT_FLAGS, 0),
            (AT_ENTRY, program.entry as u64),
            (AT_UID, 1000),
            (AT_EUID, 1000),
            (AT_GID, 1000),
            (AT_EGID, 1000),
            (AT_PLATFORM, platform),
            (AT_HWCAP, hwcap(self.arch, riscv_arch.as_deref())),
            (AT_SECURE, 0),
            (AT_RANDOM, random),
            (AT_EXECFN, exec_name),
            (AT_NULL, 0),
        ];

        // argc, argv, NULL, envp, NULL, auxv
        let mut frame = vec![args.len() as u64];
        frame.extend(&args);
        frame.push(0);
        frame.extend(&env);
        frame.push(0);
        frame.extend(auxv.iter().flat_map(|&(key, val)| [key, val]));
        let bytes = self.encode(&frame.iter().map(|&val| (word, val)).collect::<Vec<_>>());
        // The ABI requires a 16-byte aligned stack pointer at entry
        let padding = (platform as usize - bytes.len()) % 16;
        let sp = platform - (bytes.len() + padding) as u64;
        self.memory.write_from(VirtAddr(sp as usize), &bytes)?;

        self.set_gpr(self.arch.abi().stack_pointer, sp);
        if self.arch.is_mips() { self.regs.set(MODE, program.mode); }
        self.enter_code(entry as u64);

        self.files = Files::new(stdin);
        self.directory = std::env::current_dir().map_or("/".to_string(), |dir| dir.to_string_lossy().into_owned());
        Ok(())
    }
}
