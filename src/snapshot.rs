// Loads the state of a machine that another tool stopped: a process, a kernel,
// firmware, or a Windows program.
//
// A snapshot is a directory. `registers` holds one name and value per line,
// `memory` lists the ranges of the address space, `pages` holds their contents,
// `symbols` names addresses in the format of `nm`, and `target` says how to fuzz.
// tools/capture.py and tools/windows_dump.py write such directories, and
// docs/snapshots.md describes each file.

use std::ops::Range;
use std::path::{Path, PathBuf};
use std::sync::Arc;

use crate::arch::{Arch, MipsAbi};
use crate::emu::Emulator;
use crate::files::{FileType, Files};
use crate::harness::place_address;
use crate::hash::FastMap;
use crate::heap::heap_symbols;
use crate::lift::{arm, eflags, mips};
use crate::machine::{self, control_id, register_origin, Action, Answer, Device, Kind, Machine, Open, Stub, System, Zero, MAX_STUBS};
use crate::mmu::{Mmu, Perm, PermBit, UninitMode, VirtAddr, FAR_PIECE, PAGE_SIZE};
use crate::state::{CC_A, CC_OP, EFLAGS, FP, GE, HI, LO, MODE, PC, TLS, TLS2};

// Lowest address that the emulator takes for its own memory
const LOWEST_ROOM: u64 = 0x10_0000;

// Functions that report an error and never return
const LINUX_CRASHES: [&str; 5] = ["panic", "__stack_chk_fail", "kasan_report", "__fortify_panic", "fortify_panic"];
const WINDOWS_CRASHES: [&str; 3] = ["KeBugCheckEx", "KeBugCheck", "RtlReportFatalFailure"];
// Functions of Linux that only print
const LINUX_PRINTS: [&str; 4] = ["_printk", "printk", "vprintk", "__warn_printk"];

// How the heap functions of Linux kernels take their arguments
const LINUX_HEAP: [(&str, Action); 21] = {
    const fn alloc(size: usize, flags: usize) -> Action { Action::Allocate { size, zero: Zero::Gfp(flags) } }
    const fn realloc(flags: usize) -> Action { Action::Reallocate { pointer: 0, size: 1, zero: Zero::Gfp(flags) } }
    const FREE: Action = Action::Free { pointer: 0, result: 0 };
    const SIZE: Action = Action::Size { pointer: 0 };
    [
        ("__kmalloc", alloc(0, 1)), ("__kmalloc_noprof", alloc(0, 1)),
        ("__kmalloc_node", alloc(0, 1)), ("__kmalloc_node_noprof", alloc(0, 1)),
        ("__kmalloc_track_caller", alloc(0, 1)), ("__kmalloc_node_track_caller", alloc(0, 1)),
        ("__kmalloc_node_track_caller_noprof", alloc(0, 1)),
        ("kmalloc_large", alloc(0, 1)), ("__kmalloc_large_noprof", alloc(0, 1)),
        ("kmalloc_trace", alloc(2, 1)), ("kmalloc_trace_noprof", alloc(2, 1)), ("__kmalloc_cache_noprof", alloc(2, 1)),
        ("__kmalloc_cache_node_noprof", alloc(3, 1)),
        ("krealloc", realloc(2)), ("krealloc_noprof", realloc(2)), ("krealloc_node_align_noprof", realloc(3)),
        ("kfree", FREE), ("kfree_sensitive", FREE), ("kzfree", FREE), ("ksize", SIZE), ("__ksize", SIZE),
    ]
};

// The same for Windows, with the number of arguments that a function of 32-bit
// Windows takes off the stack. The first four belong to ntdll and thus to
// programs, the others to the kernel.
const WINDOWS_HEAP: [(&str, Action, u64); 9] = [
    ("RtlAllocateHeap", Action::Allocate { size: 2, zero: Zero::If(1, 8) }, 3),
    ("RtlReAllocateHeap", Action::Reallocate { pointer: 2, size: 3, zero: Zero::If(1, 8) }, 4),
    ("RtlFreeHeap", Action::Free { pointer: 2, result: 1 }, 3),
    ("RtlSizeHeap", Action::Size { pointer: 2 }, 3),
    ("ExAllocatePoolWithTag", Action::Allocate { size: 1, zero: Zero::Never }, 3),
    ("ExAllocatePoolWithQuotaTag", Action::Allocate { size: 1, zero: Zero::Never }, 3),
    ("ExAllocatePool2", Action::Allocate { size: 1, zero: Zero::Unless(0, 2) }, 4),
    ("ExFreePoolWithTag", Action::Free { pointer: 0, result: 0 }, 2),
    ("ExFreePool", Action::Free { pointer: 0, result: 0 }, 1),
];

// ---- The file `target` ----

// The lines of `target` that later steps need
#[derive(Default)]
pub struct Settings {
    // The same as the options of these names
    pub snapshot: Option<String>,
    pub input: Option<String>,
    pub until: Option<String>,
    arch: Option<Arch>,
    kind: Option<Kind>,
    system: Option<System>,
    // Everything that names a place, which needs the symbols
    places: Vec<Rule>,
    devices: Vec<Device>,
    // Whether the guest runs code that it wrote during the case
    writes_code: bool,
}

struct Rule {
    place: String,
    what: What,
    // Whether the snapshot may lack the place
    optional: bool,
}

enum What {
    Stub(Action, u64),
    // Tables of a Linux kernel, with the place of their end
    Repairs(String),
    Bugs(String),
}

fn number(text: &str) -> Option<u64> {
    match text.strip_prefix("0x").or_else(|| text.strip_prefix("0X")) {
        Some(digits) => u64::from_str_radix(digits, 16).ok(),
        None => text.parse().ok(),
    }
}

// Fields such as size=2 behind the name of a function
struct Fields<'a>(Vec<(&'a str, &'a str)>);

impl<'a> Fields<'a> {
    fn parse(words: &[&'a str]) -> Self { Self(words.iter().map(|word| word.split_once('=').unwrap_or((word, ""))).collect()) }

    fn take(&mut self, name: &str) -> Option<&'a str> {
        let at = self.0.iter().position(|(found, _)| *found == name)?;
        Some(self.0.remove(at).1)
    }

    fn number(&mut self, name: &str) -> Result<Option<u64>, String> {
        self.take(name).map(|text| number(text).ok_or_else(|| format!("{name}= needs a number"))).transpose()
    }

    fn argument(&mut self, name: &str) -> Result<usize, String> {
        self.number(name)?.map(|n| n as usize).ok_or_else(|| format!("the line lacks {name}=<number of the argument>"))
    }

    // Either `zero`, or zero=<number of the argument>&<bits>
    fn zero(&mut self) -> Result<Zero, String> {
        let Some(text) = self.take("zero") else { return Ok(Zero::Never) };
        if text.is_empty() { return Ok(Zero::Always); }
        let parts = text.split_once('&').and_then(|(argument, bits)| Some((number(argument)?, number(bits)?)));
        let (argument, bits) = parts.ok_or("zero= needs <argument>&<bits>")?;
        Ok(Zero::If(argument as usize, bits))
    }

    fn end(self) -> Result<(), String> {
        self.0.first().map_or(Ok(()), |(name, _)| Err(format!("'{name}' means nothing here")))
    }
}

fn parse_line(settings: &mut Settings, words: &[&str]) -> Result<(), String> {
    let (key, rest) = (words[0], &words[1..]);
    let one = || match rest { [word] => Ok(*word), _ => Err(format!("'{key}' needs one value")) };
    let first = || rest.first().copied().ok_or_else(|| format!("'{key}' needs a place"));
    match key {
        "arch" => settings.arch = Some(Arch::by_name(one()?).ok_or("this architecture has no front end")?),
        "kind" => settings.kind = Some(match one()? {
            "user" => Kind::User,
            "kernel" => Kind::Kernel,
            "firmware" => Kind::Firmware,
            _ => return Err("'kind' is user, kernel or firmware".to_string()),
        }),
        "system" => settings.system = Some(match one()? {
            "linux" => System::Linux,
            "windows" => System::Windows,
            "none" => System::None,
            _ => return Err("'system' is linux, windows or none".to_string()),
        }),
        "snapshot" => settings.snapshot = Some(one()?.to_string()),
        "input" => settings.input = Some(one()?.to_string()),
        "until" => settings.until = Some(one()?.to_string()),
        "writes-code" => settings.writes_code = true,
        "stub" => {
            let place = first()?.to_string();
            let (val, fields) = match rest.get(1).filter(|word| !word.contains('=')) {
                Some(word) => (number(word).ok_or_else(|| format!("'{word}' is no number"))?, &rest[2..]),
                None => (0, &rest[1..]),
            };
            let mut fields = Fields::parse(fields);
            let pops = fields.number("pops")?.unwrap_or(0);
            fields.end()?;
            settings.places.push(Rule { place, what: What::Stub(Action::Return(val), pops), optional: false });
        }
        "crash" => {
            let place = one()?.to_string();
            settings.places.push(Rule { place, what: What::Stub(Action::Abort, 0), optional: false });
        }
        "heap" => {
            let (place, action) = (first()?.to_string(), *rest.get(1).ok_or("'heap' needs a function and what it does")?);
            let mut fields = Fields::parse(&rest[2..]);
            let action = match action {
                "alloc" => Action::Allocate { size: fields.argument("size")?, zero: fields.zero()? },
                "realloc" => Action::Reallocate {
                    pointer: fields.argument("pointer")?, size: fields.argument("size")?, zero: fields.zero()?,
                },
                "free" => Action::Free { pointer: fields.argument("pointer")?, result: fields.number("result")?.unwrap_or(0) },
                "size" => Action::Size { pointer: fields.argument("pointer")? },
                other => return Err(format!("a heap function can alloc, realloc, free or size, not '{other}'")),
            };
            let pops = fields.number("pops")?.unwrap_or(0);
            fields.end()?;
            settings.places.push(Rule { place, what: What::Stub(action, pops), optional: false });
        }
        "device" => {
            let [start, size, answer @ ..] = rest else { return Err("'device' needs an address and a size".to_string()) };
            let (Some(start), Some(size)) = (number(start), number(size)) else { return Err("'device' needs two numbers first".to_string()) };
            let end = start.checked_add(size).ok_or("the device ends behind the last address")?;
            let answer = match answer {
                [] => Answer::Value(0),
                ["input"] => Answer::Input(0),
                [word] => match word.strip_prefix("input:") {
                    Some(count) => Answer::Input(number(count).filter(|count| (1..=8).contains(count)).ok_or("a read takes 1 to 8 bytes of input")? as usize),
                    None => Answer::Value(number(word).ok_or_else(|| format!("'{word}' is neither a number nor 'input'"))?),
                },
                _ => return Err("a device has one answer".to_string()),
            };
            settings.devices.push(Device { range: start..end, answer });
        }
        "repairs" | "bugs" => {
            let [start, end] = rest else { return Err(format!("'{key}' needs the start and the end of the table")) };
            let what = if key == "bugs" { What::Bugs(end.to_string()) } else { What::Repairs(end.to_string()) };
            settings.places.push(Rule { place: start.to_string(), what, optional: false });
        }
        _ => return Err(format!("nothing has the name '{key}'")),
    }
    Ok(())
}

impl Settings {
    fn parse(text: &str) -> Result<Self, String> {
        let mut settings = Self::default();
        for (i, line) in text.lines().enumerate() {
            let words: Vec<&str> = line.split('#').next().unwrap().split_whitespace().collect();
            if !words.is_empty() { parse_line(&mut settings, &words).map_err(|e| format!("line {}: {e}", i + 1))?; }
        }
        Ok(settings)
    }
}

// ---- The other files ----

#[derive(Debug, PartialEq)]
enum Contents {
    // The machine has this memory, but nobody saved it
    Absent,
    Zero,
    // Bytes from this offset on in a file of the directory
    File(String, usize),
}

#[derive(Debug, PartialEq)]
struct Region {
    start: u64,
    size: u64,
    perm: Perm,
    contents: Contents,
    // The file that the machine mapped here, and the offset of the first byte
    file: Option<(usize, String)>,
}

impl Region {
    // The end of a range that reaches the last address does not fit a number
    fn end(&self) -> u64 { self.start.saturating_add(self.size) }
}

fn parse_region(line: &str) -> Result<Region, String> {
    let mut rest = line;
    let mut word = || {
        let text = rest.trim_start();
        let end = text.find(char::is_whitespace).unwrap_or(text.len());
        rest = &text[end..];
        &text[..end]
    };
    let (start, size, perms, contents, offset) = (word(), word(), word(), word(), word());
    let name = rest.trim();
    let (Some(start), Some(size)) = (number(start), number(size)) else { return Err("the line needs an address and a size".to_string()) };
    let mut bits = 0;
    for c in perms.chars() {
        bits |= match c {
            'r' => PermBit::Read as u8,
            'w' => PermBit::Write as u8,
            'x' => PermBit::Execute as u8,
            '-' => 0,
            _ => return Err(format!("permissions consist of r, w, x and -, not '{perms}'")),
        };
    }
    let contents = match contents {
        "-" => Contents::Absent,
        "zero" => Contents::Zero,
        text => match text.rsplit_once('@') {
            Some((file, at)) => Contents::File(file.to_string(), number(at).ok_or("a file needs an offset behind the '@'")? as usize),
            None => Contents::File("pages".to_string(), number(text).ok_or("the contents are an offset, <file>@<offset>, 'zero' or '-'")? as usize),
        },
    };
    let file = match (number(offset), name) {
        (Some(offset), name) if !name.is_empty() => Some((offset as usize, name.to_string())),
        (None, "") if offset.is_empty() => None,
        _ => return Err("a name needs the offset in its file in front of it".to_string()),
    };
    if size == 0 || start.checked_add(size - 1).is_none() { return Err("the range is empty or ends behind the last address".to_string()); }
    Ok(Region { start, size, perm: Perm(bits), contents, file })
}

// Values of registers by lower-case name. Vector registers need 128 bits.
fn parse_registers(text: &str) -> Result<Vec<(String, u128)>, String> {
    text.lines().enumerate().filter_map(|(i, line)| {
        let words: Vec<&str> = line.split('#').next().unwrap().split_whitespace().collect();
        let [name, val] = words[..] else { return (!words.is_empty()).then(|| Err(format!("line {}: a name and a value belong here", i + 1))) };
        let val = match val.strip_prefix("0x") {
            Some(digits) => u128::from_str_radix(digits, 16),
            None => val.parse(),
        };
        Some(val.map(|val| (name.to_lowercase(), val)).map_err(|_| format!("line {}: '{name}' has no valid value", i + 1)))
    }).collect()
}

// Lines of `nm` or /proc/kallsyms: address, kind and name
fn parse_symbols(text: &str, arch: Arch) -> Vec<(u64, String)> {
    let mut symbols: Vec<(u64, String)> = text.lines().filter_map(|line| {
        let mut words = line.split_whitespace();
        let (address, kind, name) = (words.next()?, words.next()?, words.next()?);
        // The lowest bit of an ARM function marks Thumb code
        let thumb = arch == Arch::Arm && matches!(kind, "t" | "T" | "w" | "W");
        Some((u64::from_str_radix(address.trim_start_matches("0x"), 16).ok()? & !(thumb as u64), name.to_string()))
    }).filter(|&(address, _)| address != 0).collect();
    symbols.sort_by_key(|&(address, _)| address);
    symbols
}

// Take `taken` out of `ranges`. Both hold ranges in any order.
fn without(mut ranges: Vec<Range<u64>>, mut taken: Vec<Range<u64>>) -> Vec<Range<u64>> {
    ranges.sort_by_key(|range| range.start);
    taken.sort_by_key(|range| range.start);
    let mut rest: Vec<Range<u64>> = Vec::new();
    let mut from = 0;
    for range in ranges {
        let mut start = range.start.max(rest.last().map_or(0, |last| last.end));
        // Everything before this lies below every later range as well
        while taken.get(from).is_some_and(|other| other.end <= start) && taken[from..].iter().skip(1).all(|other| other.start >= taken[from].start) {
            from += 1;
        }
        for other in taken[from..].iter().take_while(|other| other.start < range.end) {
            if other.end <= start { continue; }
            if other.start > start { rest.push(start..other.start); }
            start = start.max(other.end);
        }
        if start < range.end { rest.push(start..range.end); }
    }
    rest
}

// The lowest free range of `size` bytes
fn find_room(ranges: &[Range<u64>], size: u64, limit: u64) -> Option<Range<u64>> {
    let mut used: Vec<&Range<u64>> = ranges.iter().collect();
    used.sort_by_key(|range| range.start);
    let mut start = LOWEST_ROOM;
    for range in used {
        if range.end <= start { continue; }
        // One free page on each side catches overflows
        if range.start >= start.checked_add(size + PAGE_SIZE as u64)? { break; }
        start = range.end.checked_add(PAGE_SIZE as u64)?.checked_next_multiple_of(FAR_PIECE as u64)?;
    }
    let end = start.checked_add(size)?;
    (end <= limit).then_some(start..end)
}

// ---- Loading ----

pub struct Snapshot {
    directory: PathBuf,
    arch: Arch,
    pub kind: Kind,
    pub system: System,
    pub settings: Settings,
}

// Whether the argument of the command line names a snapshot instead of a program
pub fn is_snapshot(path: &str) -> bool { Path::new(path).join("registers").is_file() }

fn read_text(directory: &Path, name: &str) -> Result<String, String> {
    std::fs::read_to_string(directory.join(name)).map_err(|e| format!("Cannot read {}: {e}", directory.join(name).display()))
}

impl Snapshot {
    pub fn open(path: &str) -> Result<Self, String> {
        let directory = PathBuf::from(path);
        let settings = Settings::parse(&read_text(&directory, "target")?).map_err(|e| format!("{path}/target: {e}"))?;
        let arch = settings.arch.ok_or_else(|| format!("{path}/target: a line 'arch <name>' is necessary"))?;
        let kind = settings.kind.unwrap_or(Kind::User);
        let system = settings.system.unwrap_or(if kind == Kind::Firmware { System::None } else { System::Linux });
        Ok(Self { directory, arch, kind, system, settings })
    }

    // Build an emulator that holds the state. `room` is the size of the memory for
    // new blocks. `configure` sets the options before anything depends on them.
    pub fn load(&self, room: usize, uninit: UninitMode, configure: impl FnOnce(&mut Emulator)) -> Result<Emulator, String> {
        let name = |file: &str| self.directory.join(file).display().to_string();
        let arch = self.arch;
        let registers = parse_registers(&read_text(&self.directory, "registers")?).map_err(|e| format!("{}: {e}", name("registers")))?;
        let symbols = match std::fs::read_to_string(self.directory.join("symbols")) {
            Ok(text) => parse_symbols(&text, arch),
            Err(_) => Vec::new(),
        };
        let mut regions = Vec::new();
        for (i, line) in read_text(&self.directory, "memory")?.lines().enumerate() {
            let line = line.split('#').next().unwrap().trim();
            if line.is_empty() { continue; }
            let mut region = parse_region(line).map_err(|e| format!("{} line {}: {e}", name("memory"), i + 1))?;
            // Debuggers extend the sign of 32-bit addresses on some architectures
            if arch.word() == 4 { region.start &= 0xFFFF_FFFF; }
            // The last page of a 64-bit address space stays empty
            let limit = if arch.word() == 4 { 1 << 32 } else { 0u64.wrapping_sub(PAGE_SIZE as u64) };
            if region.end() > limit { return Err(format!("{} line {}: the range ends behind {limit:#x}", name("memory"), i + 1)); }
            regions.push(region);
        }

        // Find room for the blocks that the emulator hands out
        let mut taken: Vec<Range<u64>> = regions.iter().map(|region| region.start..region.end()).collect();
        taken.extend(self.settings.devices.iter().map(|device| device.range.clone()));
        let limit = if arch.word() == 4 { 1 << 32 } else { 1 << 47 };
        let size = (room as u64).next_multiple_of(FAR_PIECE as u64);
        let room = find_room(&taken, size, limit).ok_or_else(|| format!("the snapshot leaves no room of {} MiB. Lower --mem", size >> 20))?;

        // Firmware often runs with one block of memory for everything, and Linux on MIPS
        // lets programs run their stacks. The emulator finds out which parts hold code.
        const BOTH: u8 = PermBit::Write as u8 | PermBit::Execute as u8;
        let is_open = |region: &Region| !self.settings.writes_code && region.contents != Contents::Absent && region.perm.0 & BOTH == BOTH;
        let mut open = Vec::new();

        let present = || regions.iter().filter(|region| region.contents != Contents::Absent);
        let memory = if arch.word() == 4 {
            Mmu::new_for(room.end as usize, 32, uninit)
        } else {
            let mut pieces: Vec<usize> = present()
                .flat_map(|region| region.start as usize / FAR_PIECE..=(region.end() - 1) as usize / FAR_PIECE).collect();
            pieces.sort_unstable();
            pieces.dedup();
            Mmu::scattered(room.end as usize, &pieces, uninit).map_err(|e| format!("cannot hold the memory of the snapshot: {e:?}"))?
        };
        let mut emu = Emulator::over(arch, memory);
        configure(&mut emu);
        emu.memory.alloc_base = VirtAddr(room.start as usize);

        // The contents. Later lines replace earlier ones.
        let mut files: FastMap<String, Vec<u8>> = FastMap::default();
        for region in present() {
            let data = match &region.contents {
                Contents::File(file, offset) => {
                    if !files.contains_key(file) {
                        let contents = std::fs::read(self.directory.join(file)).map_err(|e| format!("Cannot read {}: {e}", name(file)))?;
                        files.insert(file.clone(), contents);
                    }
                    files[file].get(*offset..).and_then(|rest| rest.get(..region.size as usize))
                        .ok_or_else(|| format!("{} ends before the contents of {:#x}", name(file), region.start))?
                }
                _ => &[],
            };
            let at = VirtAddr(region.start as usize);
            let mut perm = region.perm;
            if is_open(region) {
                perm.0 &= !(PermBit::Execute as u8);
                open.push(Open { range: region.start..region.end(), contents: data.to_vec() });
            }
            emu.memory.map(at, region.size as usize, data, perm).map_err(|e| format!("cannot place the memory at {:#x}: {e:?}", region.start))?;
        }
        drop(files);
        let absent = without(
            regions.iter().filter(|region| region.contents == Contents::Absent).map(|region| region.start..region.end()).collect(),
            present().map(|region| region.start..region.end()).collect(),
        );

        // Most of the room serves allocations. The rest is for new mappings.
        let arena = room.start as usize..(room.start + size / 4 * 3) as usize;
        emu.memory.reserve(arena.len(), 1).map_err(|e| format!("no room for allocations: {e:?}"))?;
        emu.memory.set_arena(arena, if arch.is_x86() { 0x40 } else { 0x10 });

        let m_profile = registers.iter().any(|(name, _)| name == "xpsr");
        emu.machine = Some(Arc::new(Machine {
            kind: self.kind, system: self.system, directory: self.directory.clone(), symbols, absent, devices: self.settings.devices.clone(),
            stubs: Vec::new(), room, repairs: Vec::new(), bugs: Vec::new(), m_profile, missed: Default::default(),
            open, code: Default::default(), code_count: Default::default(),
        }));
        self.set_registers(&mut emu, &registers)?;
        self.describe_files(&mut emu, &regions);
        self.settle_places(&mut emu)?;
        emu.files = Files::new(FileType::FuzzInput);
        emu.control.settle();
        Ok(emu)
    }

    // Place the registers, and mark those that the snapshot lacks
    fn set_registers(&self, emu: &mut Emulator, registers: &[(String, u128)]) -> Result<(), String> {
        let arch = self.arch;
        let privileged = self.kind != Kind::User;
        let mut known = 0u128;
        let mut ignored = Vec::new();
        for (name, val) in registers {
            match set_register(emu, name, *val, privileged) {
                Some(slots) => known |= slots,
                None => ignored.push(name.as_str()),
            }
        }
        self.set_shared(emu, registers);
        if known >> PC & 1 == 0 { return Err(format!("{}/registers holds no program counter", self.directory.display())); }
        // The program counter cannot have undefined bits, so it takes no part in this
        let mut missing = Vec::new();
        for (slot, name) in expected(arch) {
            if known >> slot & 1 != 0 { continue; }
            // Processors of the M profile have no thread registers
            if matches!(slot, TLS | TLS2) && emu.machine.as_ref().is_some_and(|machine| machine.m_profile) { continue; }
            emu.taint.set(slot, !0, register_origin(slot));
            missing.push(name);
        }
        if !missing.is_empty() {
            let shown: Vec<&str> = missing.iter().take(8).map(String::as_str).collect();
            let more = if missing.len() > shown.len() { format!(" and {} more", missing.len() - shown.len()) } else { String::new() };
            eprintln!("nightcrawler: the snapshot lacks {}{more}. A case that uses one of them ends there.", shown.join(", "));
        }
        if emu.strace && !ignored.is_empty() { eprintln!("nightcrawler: no use for the registers {}", ignored.join(", ")); }
        Ok(())
    }

    // Registers whose meaning depends on several lines
    fn set_shared(&self, emu: &mut Emulator, registers: &[(String, u128)]) {
        let find = |names: &[&str]| registers.iter().find(|(name, _)| names.contains(&name.as_str())).map(|&(_, val)| val as u64);
        match self.arch {
            Arch::X86_64 | Arch::I386 => {
                // The layout of FXSAVE
                let mut image = emu.x87.image();
                let status = find(&["fstat"]).unwrap_or(0);
                if let Some(control) = find(&["fctrl"]) { image[..2].copy_from_slice(&(control as u16).to_le_bytes()); }
                image[2..4].copy_from_slice(&(status as u16).to_le_bytes());
                if let Some(tags) = find(&["ftag"]) { image[4] = (0..8).map(|i| ((tags >> (2 * i) & 3 != 3) as u8) << i).sum(); }
                for i in 0..8 {
                    let name = format!("st{i}");
                    if let Some((_, val)) = registers.iter().find(|(found, _)| *found == name) {
                        image[32 + 16 * i..42 + 16 * i].copy_from_slice(&val.to_le_bytes()[..10]);
                    }
                }
                emu.x87.set_image(&image);
            }
            Arch::Riscv64 | Arch::Riscv32 => {
                if let (Some(vtype), Some(vl)) = (find(&["vtype"]), find(&["vl"])) { emu.vector.set_type(vtype, vl); }
            }
            Arch::Mips { abi, .. } => {
                // Whether the unit has 32 registers of 64 bits
                const FR: u64 = 1 << 26;
                let wide = match find(&["status", "sr"]) {
                    Some(status) => status & FR != 0,
                    None => abi != MipsAbi::O32,
                };
                let nan = find(&["fcsr", "fsr"]).is_some_and(|val| val >> 18 & 1 != 0);
                emu.regs.set(MODE, wide as u64 * mips::WIDE_FPU | nan as u64 * mips::NAN_2008);
                if !wide {
                    // Two registers share 64 bits
                    for i in (0..32).step_by(2) {
                        let half = |n: usize| find(&[&format!("f{n}")]).unwrap_or(0) & 0xFFFF_FFFF;
                        emu.regs.set(FP + 2 * i, half(i) | half(i + 1) << 32);
                    }
                }
            }
            _ => {}
        }
    }

    // Tell the emulator about the files that a process has mapped
    fn describe_files(&self, emu: &mut Emulator, regions: &[Region]) {
        if self.kind != Kind::User || self.system != System::Linux { return; }
        for region in regions {
            let Some((offset, name)) = &region.file else { continue };
            let (start, end) = (region.start as usize, region.end() as usize);
            match name.as_str() {
                "[heap]" => {
                    emu.brk = VirtAddr(end);
                    emu.brk_region = start..end;
                }
                "[stack]" => emu.stack = start..end,
                name if region.perm.0 & PermBit::Execute as u8 != 0 && name.starts_with('/') => {
                    let path = emu.host_path(name);
                    let Ok(contents) = std::fs::read(&path) else {
                        eprintln!("nightcrawler: cannot read {path}, so its functions have no names (see --sysroot)");
                        continue;
                    };
                    if emu.program.is_empty() { emu.program = path.clone(); }
                    if !self.matches_file(emu, region, &contents, *offset) {
                        eprintln!("nightcrawler: {path} differs from the file that the process used, so its functions have no names");
                        continue;
                    }
                    emu.add_image(start, end - start, *offset, &path);
                    if !emu.check_heap { continue; }
                    for symbol in heap_symbols(&contents) {
                        if (*offset..offset + end - start).contains(&symbol.offset) { emu.hook_heap_call(start + symbol.offset - offset, symbol.call); }
                    }
                }
                _ => {}
            }
        }
    }

    // Compare the pages that the snapshot holds with those of a file
    fn matches_file(&self, emu: &Emulator, region: &Region, contents: &[u8], offset: usize) -> bool {
        (0..region.size as usize).step_by(PAGE_SIZE).take_while(|at| offset + at + PAGE_SIZE <= contents.len()).all(|at| {
            let mut page = [0; PAGE_SIZE];
            let (read, _) = emu.memory.peek(VirtAddr(region.start as usize + at), &mut page);
            // Debuggers replace a few bytes for their breakpoints
            read < PAGE_SIZE || page.iter().zip(&contents[offset + at..]).filter(|(a, b)| a != b).count() < 64
        })
    }

    // Everything in `target` that names a place
    fn settle_places(&self, emu: &mut Emulator) -> Result<(), String> {
        let usual = |place: &str, what| Rule { place: place.to_string(), what, optional: true };
        let abort = |place| usual(place, What::Stub(Action::Abort, 0));
        let print = |place| usual(place, What::Stub(Action::Return(0), 0));
        let mut rules: Vec<Rule> = Vec::new();
        match (self.kind, self.system) {
            (Kind::Kernel, System::Linux) => {
                rules.extend(LINUX_CRASHES.map(abort));
                rules.extend(LINUX_PRINTS.map(print));
                rules.push(usual("__start___ex_table", What::Repairs("__stop___ex_table".to_string())));
                rules.push(usual("__start___bug_table", What::Bugs("__stop___bug_table".to_string())));
                if emu.check_heap { rules.extend(LINUX_HEAP.map(|(place, action)| usual(place, What::Stub(action, 0)))); }
            }
            (_, System::Windows) => {
                rules.extend(WINDOWS_CRASHES.map(abort));
                let wide = self.arch.word() == 8;
                if emu.check_heap {
                    rules.extend(WINDOWS_HEAP.map(|(place, mut action, count)| {
                        // Flags of 64 bits take two places on a 32-bit stack
                        if let ("ExAllocatePool2", Action::Allocate { size, .. }, false) = (place, &mut action, wide) { *size = 2; }
                        usual(place, What::Stub(action, if wide { 0 } else { 4 * count }))
                    }));
                }
            }
            _ => {}
        }
        let mut stubs: Vec<Stub> = Vec::new();
        let (mut repairs, mut bugs) = (Vec::new(), Vec::new());
        // What the user wrote comes first, so it wins over the usual rules
        for rule in self.settings.places.iter().chain(&rules) {
            let at = match place_address(emu, &rule.place) {
                Ok(at) => at,
                Err(_) if rule.optional => continue,
                Err(e) => return Err(format!("{}/target: {e}", self.directory.display())),
            };
            let read = |end: &str| -> Result<Option<Vec<u8>>, String> {
                let end = place_address(emu, end)?;
                let mut bytes = vec![0; end.checked_sub(at).filter(|&size| size < 1 << 26).ok_or("the table ends before it starts")? as usize];
                let (read, _) = emu.memory.peek(VirtAddr(at as usize), &mut bytes);
                if read == bytes.len() { return Ok(Some(bytes)); }
                // Ask the capture script for all of it
                let machine = emu.machine.as_ref().unwrap();
                for page in (at & !(PAGE_SIZE as u64 - 1)..end).step_by(PAGE_SIZE) {
                    if machine.lacks(page) { machine.note_missing(page); }
                }
                eprintln!("nightcrawler: the snapshot lacks a part of the table at {}, so faults that the kernel repairs count as crashes", rule.place);
                Ok(None)
            };
            match &rule.what {
                What::Stub(action, pops) => {
                    if stubs.iter().any(|stub| stub.at == at) { continue; }
                    stubs.push(Stub { at, action: *action, pops: *pops });
                }
                What::Repairs(end) => if let Some(bytes) = read(end)? {
                    let found = machine::read_repairs(self.arch, at, &bytes);
                    if found.is_empty() && !bytes.is_empty() { return Err(format!("the table at {} holds no exception table", rule.place)); }
                    repairs.extend(found);
                },
                What::Bugs(end) => if let Some(bytes) = read(end)? {
                    let found = machine::read_bugs(emu, at, &bytes);
                    if found.is_empty() && !bytes.is_empty() { return Err(format!("the table at {} holds no list of bugs", rule.place)); }
                    bugs.extend(found);
                },
            }
        }
        if stubs.len() > MAX_STUBS { return Err(format!("{}/target replaces more than {MAX_STUBS} functions", self.directory.display())); }
        repairs.sort_by_key(|repair| repair.at);
        bugs.sort_by_key(|bug| bug.at);
        let machine = Arc::get_mut(emu.machine.as_mut().unwrap()).expect("nobody else holds the machine yet");
        (machine.stubs, machine.repairs, machine.bugs) = (stubs, repairs, bugs);
        Ok(())
    }
}

// ---- Registers ----

// The slots that a snapshot should fill, and the names of the registers in them
fn expected(arch: Arch) -> Vec<(usize, String)> {
    let first = matches!(arch, Arch::Riscv64 | Arch::Riscv32 | Arch::Mips { .. }) as usize;
    let mut slots: Vec<(usize, String)> = (first..32).filter_map(|slot| Some((slot, arch.register_name(slot)?))).collect();
    let mut add = |slot: usize, name: &str| slots.push((slot, name.to_string()));
    match arch {
        Arch::X86_64 | Arch::I386 => {
            add(CC_A, "eflags");
            add(TLS, "fs_base");
            add(TLS2, "gs_base");
        }
        Arch::Aarch64 => {
            add(CC_A, "cpsr");
            add(TLS, "tpidr_el0");
        }
        Arch::Arm => {
            add(CC_A, "cpsr");
            add(TLS, "tpidruro");
            add(TLS2, "tpidrurw");
        }
        Arch::Mips { .. } => {
            add(HI, "hi");
            add(LO, "lo");
            add(TLS, "userlocal");
        }
        Arch::Riscv64 | Arch::Riscv32 => {}
    }
    slots
}

// Set one register. Returns the slots that it fills, or None if the name means
// nothing.
fn set_register(emu: &mut Emulator, name: &str, val: u128, privileged: bool) -> Option<u128> {
    let arch = emu.arch;
    let low = val as u64;
    let numbered = |prefix: &str, count: usize| name.strip_prefix(prefix)?.parse::<usize>().ok().filter(|&n| n < count);
    if let Some(slot) = arch.register(name).or_else(|| if name == "s8" && arch.is_mips() { Some(30) } else { None }) {
        emu.set_gpr(slot, low);
        return Some(1 << slot);
    }
    let mut set = |slot: usize, val: u64| {
        emu.set_gpr(slot, val);
        Some(1u128 << slot)
    };
    match (arch, name) {
        (Arch::X86_64, "rip") | (Arch::I386, "eip") => return set(PC, low),
        (Arch::Arm, "pc") => return set(PC, low & 0xFFFF_FFFE),
        (_, "pc") => return set(PC, low & if arch.word() == 4 { 0xFFFF_FFFF } else { !0 }),

        (Arch::X86_64 | Arch::I386, "eflags" | "rflags") => {
            // The other bits change nothing here. The interrupt flag matters only to
            // code that may change it.
            let system = eflags::DF | machine::AC | 1 << 21 | if privileged { machine::IF } else { 0 };
            set(EFLAGS, low & system);
            set(CC_OP, 0);
            return set(CC_A, low & eflags::ALL);
        }
        (Arch::X86_64 | Arch::I386, "fs_base") => return set(TLS, low),
        (Arch::X86_64 | Arch::I386, "gs_base") => return set(TLS2, low),
        (Arch::X86_64 | Arch::I386, "mxcsr") => {
            crate::x86::set_mxcsr(emu, low);
            return Some(0);
        }

        (Arch::Aarch64, "cpsr" | "pstate") => {
            set(CC_OP, 0);
            let slots = set(CC_A, low & 0xF000_0000);
            for (register, bits) in [("daif", 0x3C0), ("currentel", 0xC), ("spsel", 1), ("pan", 1 << 22)] {
                let id = control_id(arch, register).unwrap();
                if emu.control.get(id).is_none() { emu.control.set(id, low & bits); }
            }
            return slots;
        }
        (Arch::Aarch64, "tpidr_el0" | "tpidr") => return set(TLS, low),
        (Arch::Aarch64, "fpcr") => {
            crate::arm::fp::set_control(emu, low);
            return Some(0);
        }
        (Arch::Aarch64, "fpsr") => {
            crate::arm::fp::set_status(emu, low);
            return Some(0);
        }

        (Arch::Arm, "cpsr" | "xpsr") => {
            set(CC_OP, 0);
            set(GE, (0..4).map(|i| (low >> (16 + i) & 1) * 0xFF << (8 * i)).sum());
            set(EFLAGS, low & 1 << arm::Q);
            let slots = set(CC_A, low & 0xF000_0000);
            let thumb = low >> if name == "xpsr" { 24 } else { 5 } & 1;
            // Condition and length of a block after an IT instruction
            let block = low >> 25 & 3 | (low >> 10 & 0x3F) << 2;
            emu.regs.set(MODE, emu.regs.get(MODE) & !(0xFF00 | arm::THUMB) | thumb | block << 8);
            // An M profile keeps the number of its interrupt there
            emu.control.set(machine::CPSR, low & if name == "xpsr" { 0x1FF } else { 0x3DF });
            return slots;
        }
        (Arch::Arm, "tpidruro" | "tpidrro_el0" | "tls") => return set(TLS, low),
        (Arch::Arm, "tpidrurw" | "tpidr_el0") => return set(TLS2, low),
        (Arch::Arm, "fpscr") => {
            arm::set_status(emu, low);
            return Some(0);
        }

        (Arch::Riscv64 | Arch::Riscv32, "vl" | "vtype") => return Some(0),
        (Arch::Riscv64 | Arch::Riscv32, "fflags" | "frm" | "fcsr" | "vstart" | "vxsat" | "vxrm" | "vcsr") => {
            let csr = [("fflags", 1), ("frm", 2), ("fcsr", 3), ("vstart", 8), ("vxsat", 9), ("vxrm", 10), ("vcsr", 15)];
            emu.write_csr(csr.iter().find(|(known, _)| *known == name)?.1, low)?;
            return Some(0);
        }

        (Arch::Mips { .. }, "hi") => return set(HI, low),
        (Arch::Mips { .. }, "lo") => return set(LO, low),
        (Arch::Mips { .. }, "userlocal") => return set(TLS, low),
        (Arch::Mips { .. }, "fcsr" | "fsr") => {
            crate::mips::set_status(emu, low);
            return Some(0);
        }
        // Debuggers shorten these names
        (Arch::Mips { .. }, "sr") => {
            emu.control.set(machine::STATUS, low);
            return Some(0);
        }
        (Arch::Mips { .. }, "bad") => {
            emu.control.set(control_id(arch, "badvaddr")?, low);
            return Some(0);
        }
        _ => {}
    }
    // Floating-point and vector registers
    let wide = |emu: &mut Emulator, n: usize| {
        emu.set_vector_register(n, val);
        Some(3u128 << (FP + 2 * n))
    };
    match arch {
        Arch::X86_64 | Arch::I386 => {
            if let Some(n) = numbered("xmm", if arch == Arch::X86_64 { 16 } else { 8 }) { return wide(emu, n); }
            if numbered("st", 8).is_some() || matches!(name, "fctrl" | "fstat" | "ftag") { return Some(0); }
        }
        Arch::Aarch64 => if let Some(n) = numbered("v", 32).or_else(|| numbered("q", 32)) { return wide(emu, n); },
        Arch::Arm => if let Some(n) = numbered("d", 32) {
            emu.set_gpr(FP + n, low);
            return Some(1 << (FP + n));
        },
        Arch::Riscv64 | Arch::Riscv32 => {
            const FLOATS: [(&str, usize, usize); 6] = [("ft", 0, 0), ("fs", 0, 8), ("fa", 0, 10), ("fs", 2, 18), ("ft", 8, 28), ("f", 0, 0)];
            const COUNTS: [usize; 6] = [8, 2, 8, 10, 4, 32];
            for ((prefix, first, slot), count) in FLOATS.into_iter().zip(COUNTS) {
                if let Some(n) = numbered(prefix, first + count).filter(|&n| n >= first) {
                    emu.set_gpr(FP + 2 * (slot + n - first), low);
                    return Some(1 << (FP + 2 * (slot + n - first)));
                }
            }
            if let Some(n) = numbered("v", 32) {
                emu.vector.regs[16 * n..16 * n + 16].copy_from_slice(&val.to_le_bytes());
                return Some(0);
            }
        }
        // The layout depends on the status register (see `set_shared`)
        Arch::Mips { .. } => if let Some(n) = numbered("f", 32) {
            emu.set_gpr(FP + 2 * n, low);
            return Some(1 << (FP + 2 * n));
        },
    }
    let id = control_id(arch, name)?;
    emu.control.set(id, low);
    Some(0)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::emu::{EmuExit, EngineKind};
    use crate::jit::group::Group;
    use nightcrawler::Rng;

    #[test]
    fn target_files_name_functions_devices_and_options() {
        let settings = Settings::parse("\
arch x86_64   # comments end a line
kind kernel
input pointer=arg0,length=arg1
stub _printk
stub get_random_u32 0x1234 pops=4
crash my_assert
heap __kmalloc alloc size=0 zero=1&0x100
heap kfree free pointer=0
device 0x40000000 0x1000 input:1
device 0x50000000 0x100 0x80
").unwrap();
        assert_eq!((settings.arch, settings.kind, settings.system), (Some(Arch::X86_64), Some(Kind::Kernel), None));
        assert_eq!(settings.input.as_deref(), Some("pointer=arg0,length=arg1"));
        let stubs: Vec<(&str, Action, u64)> = settings.places.iter().map(|rule| match rule.what {
            What::Stub(action, pops) => (rule.place.as_str(), action, pops),
            _ => unreachable!(),
        }).collect();
        assert_eq!(stubs, [
            ("_printk", Action::Return(0), 0), ("get_random_u32", Action::Return(0x1234), 4), ("my_assert", Action::Abort, 0),
            ("__kmalloc", Action::Allocate { size: 0, zero: Zero::If(1, 0x100) }, 0), ("kfree", Action::Free { pointer: 0, result: 0 }, 0),
        ]);
        assert_eq!(settings.devices.iter().map(|device| device.answer).collect::<Vec<_>>(), [Answer::Input(1), Answer::Value(0x80)]);
        for wrong in ["arch z80", "kind", "stub", "stub f 1 2", "heap f alloc", "heap f alloc size=0 color=1", "device 1", "device 0 4 input:9", "what 1"] {
            assert!(Settings::parse(wrong).is_err(), "{wrong}");
        }
    }

    #[test]
    fn memory_lines_describe_ranges() {
        let region = parse_region("0x7f00001000 0x2000 r-x 0x3000 0x26000 /lib/libc.so (deleted)").unwrap();
        assert_eq!((region.start, region.size, region.perm.0), (0x7f_0000_1000, 0x2000, 5));
        assert_eq!(region.contents, Contents::File("pages".to_string(), 0x3000));
        assert_eq!(region.file, Some((0x26000, "/lib/libc.so (deleted)".to_string())));
        assert_eq!(parse_region("4096 4096 rw- -").unwrap().contents, Contents::Absent);
        assert_eq!(parse_region("0 16 rwx flash.bin@0x10").unwrap().contents, Contents::File("flash.bin".to_string(), 16));
        for wrong in ["", "0x1000", "0x1000 0 r-- zero", "0x1000 16 rq- zero", "0x1000 16 r-- where", "0x1000 16 r-- zero name", "0xfffffffffffffff0 0x20 r-- zero"] {
            assert!(parse_region(wrong).is_err(), "{wrong}");
        }
    }

    #[test]
    fn saved_pages_replace_absent_ones() {
        assert_eq!(without(vec![0x1000..0x9000], vec![0x4000..0x5000, 0x2000..0x3000]), [0x1000..0x2000, 0x3000..0x4000, 0x5000..0x9000]);
        assert_eq!(without(vec![0x1000..0x2000, 0x5000..0x6000], vec![0..0x5800]), [0x5800..0x6000]);
        assert_eq!(without(vec![0x1000..0x4000, 0x2000..0x3000], vec![]), [0x1000..0x4000]);
        assert_eq!(without(vec![], vec![0..1]), []);
    }

    #[test]
    fn room_lies_between_the_ranges() {
        const MIB: u64 = 1 << 20;
        assert_eq!(find_room(&[], 64 * MIB, 1 << 32), Some(MIB..65 * MIB));
        // A program at its usual address, and one at the top
        assert_eq!(find_room(&[0xC000_0000..0xD000_0000, 0x40_0000..0x4C_1000], 64 * MIB, 1 << 32), Some(5 * MIB..69 * MIB));
        assert_eq!(find_room(&[0..0xFFF0_0000], 64 * MIB, 1 << 32), None);
        assert_eq!(find_room(&[0..64 * MIB, 32 * MIB..48 * MIB], 16 * MIB, 1 << 32), Some(65 * MIB..81 * MIB));
    }

    fn write(name: &str, files: &[(&str, &[u8])]) -> String {
        let directory = std::env::temp_dir().join(format!("nightcrawler-{name}-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&directory);
        std::fs::create_dir_all(&directory).unwrap();
        for (name, contents) in files { std::fs::write(directory.join(name), contents).unwrap(); }
        directory.to_string_lossy().into_owned()
    }

    fn load(path: &str) -> Emulator {
        Snapshot::open(path).unwrap().load(4 << 20, UninitMode::Word, |_| {}).unwrap()
    }

    // Memory that holds code and data at once. The guest may run what the snapshot held
    // there, but not what the case wrote, whatever earlier cases ran in the same place.
    #[test]
    fn open_memory_runs_only_code_of_the_snapshot() {
        const BUFFER: usize = 0x10200;
        let mut pages = vec![0; 0x300];
        pages[..2].copy_from_slice(&[0xFF, 0xE7]); // jmp rdi
        let code = [0xB8, 1, 0, 0, 0, 0xF4]; // mov eax, 1; hlt
        pages[0x200..0x206].copy_from_slice(&code);
        let write_snapshot = |target: &str| write("open", &[
            ("target", target.as_bytes()),
            ("registers", b"rip 0x10000\nrdi 0x10200\nrsp 0x10f00\neflags 0x2\n"),
            ("memory", b"0x10000 0x300 rwx 0\n0x10300 0xd00 rwx zero\n"),
            ("pages", &pages),
        ]);
        let path = write_snapshot("arch x86_64\nkind firmware\n");
        let mut base = load(&path);
        // What a case writes next to the jump target, and how it ends
        let ran = EmuExit::Unsupported(VirtAddr(BUFFER + 5));
        let refused = EmuExit::ExecFault(VirtAddr(BUFFER));
        let start = |memory: &mut Mmu, change: u8| match change {
            0 => {}
            1 => memory.write_from(VirtAddr(BUFFER + 1), &[2]).unwrap(),
            // The same bytes, and other data right behind the code
            _ => {
                memory.write_from(VirtAddr(BUFFER), &code).unwrap();
                memory.write_from(VirtAddr(BUFFER + 6), &[7; 8]).unwrap();
            }
        };
        let expected = |change: u8| if change == 1 { &refused } else { &ran };
        let rounds = [[0, 0, 0, 0], [1, 0, 2, 0], [1, 1, 1, 1], [2, 0, 0, 1], [0, 1, 1, 1], [1, 1, 0, 1], [1, 1, 1, 1], [0, 2, 0, 0]];
        for engine in [EngineKind::Interpreter, EngineKind::Jit] {
            base.engine = engine;
            let mut emu = base.fork();
            for (i, &change) in rounds.iter().cycle().take(5 * rounds.len()).flatten().enumerate() {
                emu.reset(&base);
                start(&mut emu.memory, change);
                assert_eq!(&emu.run(), expected(change), "{engine:?} case {i}");
            }
        }
        let mut group = Group::new(&base);
        for changes in rounds.iter().cycle().take(5 * rounds.len()) {
            group.reset(&base);
            for (lane, &change) in group.lanes.iter_mut().zip(changes) { start(&mut lane.memory, change); }
            let exits = group.run(|_, _, exit| Some(exit));
            for (exit, &change) in exits.iter().zip(changes) { assert_eq!(exit, expected(change), "{changes:?}"); }
        }
        std::fs::remove_dir_all(path).unwrap();

        // Unless the snapshot says that the guest generates code
        let path = write_snapshot("arch x86_64\nkind firmware\nwrites-code\n");
        let mut emu = load(&path);
        start(&mut emu.memory, 1);
        assert_eq!((emu.run(), emu.regs.get(0)), (ran, 2));
        std::fs::remove_dir_all(path).unwrap();

        // User programs follow the same rule. They may not halt the processor.
        for (settings, change, has_run) in [("", 0, true), ("", 1, false), ("writes-code\n", 1, true)] {
            let path = write_snapshot(&format!("arch x86_64\nkind user\n{settings}"));
            let mut emu = load(&path);
            start(&mut emu.memory, change);
            let exit = emu.run();
            let halts = matches!(exit, EmuExit::IllegalInstruction(at, _) if at.0 == BUFFER + 5);
            assert!(if has_run { halts } else { exit == refused }, "{settings:?} {change}: {exit:?}");
            std::fs::remove_dir_all(path).unwrap();
        }
    }

    // Random cases that change some pieces of code, before the start or on the way, and
    // then run two of them. The first piece that changed must stop the case.
    #[test]
    fn changed_code_never_runs() {
        const START: usize = 0x10000;
        const PIECES: usize = 24;
        // Eight pieces share each block of 128 bytes. The odd ones end the case.
        let place = |piece: usize| START + 0x100 + 16 * piece;
        let mut pages = vec![0; 0x1000];
        // mov [rdx], cl; jmp rdi
        pages[..4].copy_from_slice(&[0x88, 0x0A, 0xFF, 0xE7]);
        for piece in 0..PIECES {
            // mov eax, piece; then jmp rsi or hlt
            let code = [0xB8, piece as u8, 0, 0, 0, if piece % 2 == 0 { 0xFF } else { 0xF4 }, 0xE6];
            pages[place(piece) - START..][..7].copy_from_slice(&code);
        }
        let path = write("changed", &[
            ("target", b"arch x86_64\nkind firmware\n"),
            ("registers", b"rip 0x10000\nrdi 0\nrsi 0\nrdx 0\nrcx 0\nrsp 0x10f00\neflags 0x2\n"),
            ("memory", b"0x10000 0x1000 rwx 0\n"),
            ("pages", &pages),
        ]);
        let base = load(&path);
        let mut rng = Rng::new_with_seed(7);
        // Places the state of a case, and returns the exit that it must have
        let mut prepare = |emu: &mut Emulator| {
            let mut pick = |n: usize| (rng.rng() >> 8) % n;
            let (first, second) = (2 * pick(PIECES / 2), 2 * pick(PIECES / 2) + 1);
            // Most writes hit the pieces that this case or its neighbours run
            let mut target = || match pick(4) { 0 => first, 1 => second, 2 => pick(4), _ => pick(PIECES) };
            let (before, during) = (target(), target());
            let mut changed = [false; PIECES];
            if pick(3) == 0 {
                changed[before] = true;
                emu.memory.write_from(VirtAddr(place(before) + 1), &[0x80 | pick(2) as u8]).unwrap();
            }
            // The write on the way repairs a piece, changes it, or hits plain data
            let (at, val) = match pick(4) {
                0 => (place(during) + 1, during),
                1 => (place(during) + 1, 0x90),
                _ => (place(during) + 8, 0x90),
            };
            if at == place(during) + 1 { changed[during] = val != during; }
            for (slot, val) in [(7, place(first)), (6, place(second)), (2, at), (1, val)] { emu.regs.set(slot, val as u64); }
            emu.instret_limit = 100;
            match [first, second].into_iter().find(|&piece| changed[piece]) {
                Some(piece) => EmuExit::ExecFault(VirtAddr(place(piece))),
                None => EmuExit::Unsupported(VirtAddr(place(second) + 5)),
            }
        };
        for engine in [EngineKind::Interpreter, EngineKind::Jit] {
            let mut emu = base.fork();
            emu.engine = engine;
            for case in 0..4000 {
                emu.reset(&base);
                let expected = prepare(&mut emu);
                assert_eq!(emu.run(), expected, "{engine:?} case {case}");
            }
        }
        let mut group = Group::new(&base);
        for round in 0..4000 {
            group.reset(&base);
            let expected: Vec<EmuExit> = group.lanes.iter_mut().map(&mut prepare).collect();
            assert_eq!(group.run(|_, _, exit| Some(exit)).as_slice(), expected, "round {round}");
        }
        std::fs::remove_dir_all(path).unwrap();
    }

    // Code of a kernel that reads what its snapshot lacks
    #[test]
    fn cases_name_what_the_snapshot_lacks() {
        let code = [
            0x48, 0x8B, 0x07, // mov rax, [rdi]
            0x48, 0x8B, 0x06, // mov rax, [rsi]
            0x48, 0x8B, 0x02, // mov rax, [rdx]
        ];
        let path = write("lacks", &[
            ("target", b"arch x86_64\nkind kernel\nsystem none\n"),
            ("registers", b"rip 0xffffffff81000000\nrdi 0xffffffff81000000\nrsi 0xffffffff82000008\neflags 0x246\n"),
            ("memory", b"0xffffffff81000000 9 r-x 0\n0xffffffff82000000 0x2000 rw- -\n"),
            ("pages", &code),
        ]);
        let mut emu = load(&path);
        assert_eq!(emu.run(), EmuExit::Missing(VirtAddr(0xffff_ffff_8200_0008)));
        assert_eq!(emu.regs.get(0) as u8, 0x48);
        assert_eq!(std::fs::read_to_string(Path::new(&path).join("missing")).unwrap(), "0xffffffff82000000\n");
        emu.set_pc(emu.pc() + 3);
        assert_eq!(emu.run(), EmuExit::MissingRegister("rdx".to_string()));
        // Nothing lies at an address outside of every range, so that is a real fault
        emu.set_gpr(2, 0x10);
        assert_eq!(emu.run(), EmuExit::ReadFault(VirtAddr(0x10)));
        std::fs::remove_dir_all(path).unwrap();
    }

    #[test]
    fn stubs_and_devices_stand_in_for_the_machine() {
        let code: [u32; 5] = [
            0x0000_00EF | 0x10 << 20, // jal ra, 16
            0x0005_C583,              // lbu a1, 0(a1)
            0x0006_2603,              // lw a2, 0(a2)
            0x0006_2023,              // sw zero, 0(a2), which faults
            0x0000_0000,              // the function that the stub replaces
        ];
        let code: Vec<u8> = code.iter().flat_map(|instr| instr.to_le_bytes()).collect();
        let path = write("stubs", &[
            ("target", b"arch riscv32\nkind firmware\nstub delay 7\ndevice 0x40000000 4 input:1\ndevice 0x40000010 4 0x1000\n"),
            ("registers", b"pc 0x20000000\na1 0x40000000\na2 0x40000010\n"),
            ("memory", b"0x20000000 20 r-x 0\n"),
            ("symbols", b"20000010 t delay\n20000000 t reset\n"),
            ("pages", &code),
        ]);
        let mut emu = load(&path);
        emu.files.input = Arc::new(b"Z".to_vec());
        assert_eq!(emu.run(), EmuExit::WriteFault(VirtAddr(0x1000)));
        assert_eq!([10, 11, 12].map(|slot| emu.regs.get(slot)), [7, b'Z' as u64, 0x1000]);
        assert_eq!(emu.location(), "0x2000000c (reset+0xc)");
        // The next read finds no more input, which ends the case
        emu.set_pc(0x2000_0004);
        emu.set_gpr(11, 0x4000_0000);
        assert_eq!(emu.run(), EmuExit::Exit(0));
        std::fs::remove_dir_all(path).unwrap();
    }

    // Translated code answers for devices on its own, except where the interpreter may
    // have to repeat the instruction. No engine may take more input than another.
    #[test]
    fn engines_agree_about_devices() {
        const ROUNDS: usize = 64;
        let code = [
            0x8B, 0x43, 0x04, // mov eax, [rbx + 4], the status
            0xA8, 0x01, // test al, 1
            0x74, 0xF9, // je to the start
            0x0F, 0xB6, 0x03, // movzx eax, byte [rbx]
            0x88, 0x07, // mov [rdi], al
            0x48, 0xFF, 0xC7, // inc rdi
            0x02, 0x13, // add dl, [rbx]
            0xFF, 0x33, // push qword [rbx], whose store may fail after the load
            0x59, // pop rcx
            0x88, 0x03, // mov [rbx], al
            0xFF, 0xCE, // dec esi
            0x75, 0xE6, // jne to the start
            0xF4, // hlt
        ];
        let path = write("devices", &[
            ("target", b"arch x86_64\nkind firmware\nsystem none\ndevice 0x40000000 4 input:1\ndevice 0x40000004 4 0x21\n"),
            ("registers", format!("rip 0x20000000\nrbx 0x40000000\nrdi 0x20001000\nrsi {ROUNDS}\nrdx 0\nrsp 0x20001800\neflags 0x2\n").as_bytes()),
            ("memory", format!("0x20000000 {} r-x 0\n0x20001000 0x1000 rw- zero\n", code.len()).as_bytes()),
            ("pages", &code),
        ]);
        let input: Vec<u8> = (0..3 * ROUNDS).map(|i| (i * 37 + 11) as u8).collect();
        let lengths = [input.len(), 100, 0, input.len() - 1, 101, input.len(), 2, input.len()];
        let mut base = load(&path);
        let inputs = lengths.map(|length| Arc::new(input[..length].to_vec()));
        let expected = inputs.each_ref().map(|input| {
            let mut emu = base.fork();
            emu.engine = EngineKind::Interpreter;
            emu.files.input = input.clone();
            (emu.run(), emu)
        });
        assert_eq!(expected[0].1.control.taken, input.len());
        assert_eq!([0, 1].map(|at| expected[at].0.clone()), [EmuExit::Unsupported(VirtAddr(0x2000_001A)), EmuExit::Exit(0)]);
        let compare = |emu: &Emulator, exit: EmuExit, at: usize| {
            let (expected_exit, single) = &expected[at];
            assert_eq!(&exit, expected_exit, "{at}");
            assert_eq!((emu.control.taken, emu.pc(), emu.instret), (single.control.taken, single.pc(), single.instret), "{at}");
            for slot in 0..16 { assert_eq!(emu.regs.get(slot), single.regs.get(slot), "{at}: register {slot}"); }
            assert_eq!(emu.memory.first_difference(&single.memory), None, "{at}");
        };
        for engine in [EngineKind::Jit, EngineKind::Verify] {
            base.engine = engine;
            let mut emu = base.fork();
            for at in (0..lengths.len()).cycle().take(40) {
                emu.reset(&base);
                emu.files.input = inputs[at].clone();
                let exit = emu.run();
                compare(&emu, exit, at);
            }
        }
        let mut group = Group::new(&base);
        for from in [0, 4, 1, 3, 2].into_iter().cycle().take(20) {
            group.reset(&base);
            for (i, lane) in group.lanes.iter_mut().enumerate() { lane.files.input = inputs[from + i].clone(); }
            let exits = group.run(|_, _, exit| Some(exit));
            for (i, exit) in exits.into_iter().enumerate() { compare(&group.lanes[i], exit, from + i); }
        }
        std::fs::remove_dir_all(path).unwrap();
    }

    // Windows ends the handling of an exception with IRETQ. A return to another
    // privilege leaves the snapshot.
    #[test]
    fn returns_from_exceptions_stay_in_the_program() {
        // push $0x2b; push $0x20001800; push $0x4c5; push $0x33; lea 3(%rip), %rax;
        // push %rax; iretq; pushf; pop %rbx; iretq
        let code = [
            0x6A, 0x2B, 0x68, 0x00, 0x18, 0x00, 0x20, 0x68, 0xC5, 0x04, 0x00, 0x00, 0x6A, 0x33,
            0x48, 0x8D, 0x05, 0x03, 0x00, 0x00, 0x00, 0x50, 0x48, 0xCF, 0x9C, 0x5B, 0x48, 0xCF,
        ];
        let path = write("iretq", &[
            ("target", b"arch x86_64\nkind user\nsystem windows\n"),
            ("registers", b"rip 0x20000000\nrsp 0x20001400\neflags 0x246\ncs 0x33\n"),
            ("memory", b"0x20000000 0x1c r-x 0\n0x20001000 0x1000 rw- zero\n"),
            ("pages", &code),
        ]);
        for engine in [EngineKind::Interpreter, EngineKind::Jit] {
            let mut emu = load(&path);
            emu.engine = engine;
            assert_eq!(emu.run(), EmuExit::Unsupported(VirtAddr(0x2000_001A)));
            // Parity, zero, carry and direction, but no interrupt flag, which programs
            // always see as set
            assert_eq!([3, 4].map(|slot| emu.regs.get(slot)), [0x6C7, 0x2000_1800]);
        }
        std::fs::remove_dir_all(path).unwrap();
    }

    // Every family reads and writes its control registers, turns interrupts off and
    // on, and then waits for one, which ends the case
    #[test]
    fn kernels_reach_their_control_registers() {
        // Architecture, registers of the snapshot, code, and the expected values
        type Case = (&'static str, &'static str, &'static str, &'static [(usize, u64)]);
        let cases: [Case; 6] = [
            // PUSHF, CLI, STI, RDMSR, SWAPGS, RDGSBASE, CR3 and SS
            ("x86_64", "rip 0x20000000\nrsp 0x20001800\neflags 0x246\nk_gs_base 0x123456789a\ngs_base 0xffff8880\ncr3 0x1000\nss 0x18\n",
                "9c5bfa9c5efb9c5fb9020100c00f320f01f8f3490faec80f01f8f3490faec9410f20da410f22da418cd30f090f0138f4",
                &[(3, 0x246), (6, 0x46), (7, 0x246), (0, 0x3456_789A), (2, 0x12), (8, 0x12_3456_789A), (9, 0xFFFF_8880), (10, 0x1000), (11, 0x18)]),
            // SP_EL0, DAIF, TPIDR_EL1, CurrentEL, TLBI and TTBR0_EL1
            ("aarch64", "pc 0x20000000\nsp 0x20001800\ncpsr 0x600003c5\nsp_el0 0xffff000012345678\nttbr0_el1 0x4000\n",
                "004138d521423bd5df4203d522423bd521421bd523423bd580d018d584d038d5454238d51f8708d59f3f03d5062038d5062018d57f2003d5",
                &[(0, 0xFFFF_0000_1234_5678), (1, 0x3C0), (2, 0x3C0), (3, 0x3C0), (4, 0xFFFF_0000_1234_5678), (5, 4), (6, 0x4000)]),
            // CPSR, CPSID, SCTLR, TPIDRPRW, a flush of the page tables, and SPSR
            ("arm", "pc 0x20000000\nsp 0x20001800\ncpsr 0x60000013\nsctlr 0xc5187d\nspsr 0x10\n",
                "00000fe180000cf100100fe100f021e100200fe1103f11ee903f0dee904f1dee173f08ee00504fe103f020e3",
                &[(0, 0x6000_0013), (1, 0x6000_0093), (2, 0x6000_0013), (3, 0xC5_187D), (4, 0xC5_187D), (5, 0x10)]),
            // PRIMASK, MSP, PSP, BASEPRI and the number of the interrupt
            ("arm", "pc 0x20000000\nsp 0x20001800\nxpsr 0x0100000f\nmsp 0\npsp 0x20001000\nprimask 0\nbasepri 0\ncontrol 0\n",
                "eff3108072b6eff3108162b6eff31082eff30883eff30984402585f31188eff31186eff3058730bf",
                &[(0, 0), (1, 1), (2, 0), (3, 0x2000_1800), (4, 0x2000_1000), (6, 0x40), (7, 15)]),
            // The status of the supervisor is a part of that of the machine
            ("riscv32", "pc 0x20000000\nsstatus 0x2\nmstatus 0x1802\nsscratch 0x77\nsatp 0x80000123\n",
                "73250010f375011073260010f32600307360011073270030f31705147328001473000012f32800187390081873005010",
                &[(10, 2), (11, 2), (12, 0), (13, 0x1800), (14, 0x1802), (15, 0x77), (16, 2), (17, 0x8000_0123)]),
            // Status, DI, EI, the kind of the processor and EPC
            ("mips", "pc 0x20000000\nstatus 0x401\nprid 0x19300\nepc 0\n",
                "4002600041636000000000c0400460004160602040056000400678004085700040077000420000200000000000000000",
                &[(2, 0x401), (3, 0x401), (4, 0x400), (5, 0x401), (6, 0x1_9300), (7, 0x401)]),
        ];
        for (i, (arch, registers, code, expected)) in cases.into_iter().enumerate() {
            let code: Vec<u8> = (0..code.len()).step_by(2).map(|at| u8::from_str_radix(&code[at..at + 2], 16).unwrap()).collect();
            let path = write(&format!("control-{i}"), &[
                ("target", format!("arch {arch}\nkind kernel\nsystem none\n").as_bytes()),
                ("registers", registers.as_bytes()),
                ("memory", format!("0x20000000 {} r-x 0\n0x20001000 0x1000 rw- zero\n", code.len()).as_bytes()),
                ("pages", &code),
            ]);
            // Interpreted and translated code share the front end, but not the engine
            for engine in [EngineKind::Interpreter, EngineKind::Jit] {
                let mut emu = load(&path);
                emu.engine = engine;
                let exit = emu.run();
                assert!(matches!(exit, EmuExit::Unsupported(_)), "{arch}: {exit:x?} at {:#x}", emu.pc());
                for &(slot, val) in expected { assert_eq!(emu.regs.get(slot), val, "{arch}: register {slot}"); }
            }
            std::fs::remove_dir_all(path).unwrap();
        }
    }
}
