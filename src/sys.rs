// Linux system calls.
//
// Guests see the host's files but never change them (see files.rs). Time and
// randomness derive from the instruction count, which makes every run of the
// same input identical.
//
// The architectures number their calls differently and disagree about structure
// layouts, flags and error numbers. `dispatch` sees one set of calls and the
// constants of asm-generic. The functions before it translate.

use std::io::{Read, Write};

use crate::arch::{Arch, MipsAbi};
use crate::emu::{EmuExit, Emulator};
use crate::files::*;
use crate::heap::heap_symbols;
use crate::mmu::{page_align, MmuError, Perm, PermBit, VirtAddr, MAX_FAR_ADDR, PAGE_SIZE};
use crate::state::{NEXT_PC, TLS, TLS2};
use crate::syscalls::{self, Call};
use crate::threads::{Action, Wait, EPOCH, NANOSECOND, PID};
use nightcrawler::Rng;

const AT_REMOVEDIR: u64 = 0x200;
const CWD: u64 = AT_FDCWD as u64;

// Whether the next system call depends on the input that the fuzzer supplies
pub fn uses_input(emu: &Emulator) -> bool {
    let (Some(call), [a0, a1, _, _, a4, _]) = emu.system_call() else { return false };
    let is_open = |fd: u64| emu.files.get(fd as i32).is_ok_and(|file| match emu.files.input_node {
        Some(node) => file.r#type == FileType::Disk && file.node == node,
        None => file.r#type == FileType::FuzzInput,
    });
    let reads = matches!(call, Call::Read | Call::Readv | Call::Pread64);
    if emu.files.input_node.is_none() { return reads && is_open(a0); }
    // The size of a file depends on the input as well
    let names = |directory: u64, path: u64| {
        let path = emu.read_string(path).unwrap_or_default();
        if path.is_empty() { return is_open(directory); }
        emu.resolve(directory as i32, &path).is_ok_and(|path| emu.files.is_input(&path))
    };
    match call {
        Call::Fstat | Call::Fstat64 | Call::Lseek | Call::Llseek => is_open(a0),
        Call::Stat | Call::Stat64 | Call::Lstat | Call::Lstat64 => names(CWD, a0),
        Call::Newfstatat | Call::Fstatat64 | Call::Statx => names(a0, a1),
        Call::Mmap | Call::Mmap2 => is_open(a4),
        Call::Sendfile => is_open(a1),
        _ => reads && is_open(a0),
    }
}

// How a system call continues
enum Outcome {
    // It returned a value, or a negated error number
    Value(i64),
    // The thread waits. Whatever ends the wait supplies the result.
    Wait(Wait, Option<u64>),
    // The thread waits, then repeats the system call
    Retry(Wait),
    // The call replaced the registers itself
    Replaced,
}

type SysResult = Result<Outcome, EmuExit>;

impl From<i64> for Outcome {
    fn from(val: i64) -> Self { Outcome::Value(val) }
}

impl From<Result<i64, i64>> for Outcome {
    fn from(val: Result<i64, i64>) -> Self { Outcome::Value(val.unwrap_or_else(|e| -e)) }
}

impl From<Result<(), i64>> for Outcome {
    fn from(val: Result<(), i64>) -> Self { val.map(|_| 0).into() }
}

pub fn handle_sys(emu: &mut Emulator) -> Result<(), EmuExit> {
    let call = emu.strace.then(|| emu.describe_call());
    let outcome = dispatch(emu);
    if let Some(call) = call {
        match &outcome {
            Ok(Outcome::Value(val)) => eprintln!("{call} = {val:#x}"),
            Ok(_) => eprintln!("{call}"),
            Err(exit) => eprintln!("{call}: {exit:x?}"),
        }
    }
    match outcome? {
        Outcome::Value(result) => {
            emu.set_syscall_result(result);
            emu.skip_syscall();
        }
        Outcome::Wait(wait, deadline) => {
            emu.set_syscall_result(0);
            emu.skip_syscall();
            emu.block(wait, deadline)?;
        }
        Outcome::Retry(wait) => emu.block(wait, None)?,
        Outcome::Replaced => {}
    }
    emu.deliver_signal()
}

// Slots that carry the result of a system call. MIPS reports errors through a
// register of their own, and both RISC-V and the others through negative values.
pub fn result_slots(arch: Arch, val: i64) -> [(usize, u64); 2] {
    const MIPS_A3: usize = 7;
    let slot = arch.abi().result;
    if !arch.is_mips() { return [(slot, val as u64); 2]; }
    match val {
        -4095..=-1 => [(slot, mips_error(-val) as u64), (MIPS_A3, 1)],
        _ => [(slot, val as u64), (MIPS_A3, 0)],
    }
}

fn mips_error(error: i64) -> i64 {
    match error {
        EDEADLK => 45,
        ENAMETOOLONG => 78,
        ENOSYS => 89,
        ENOTEMPTY => 93,
        ETIMEDOUT => 145,
        other => other,
    }
}

// Translate the flags of open between MIPS or ARM and asm-generic
fn open_flags(arch: Arch, flags: u32, to_guest: bool) -> u32 {
    let table: &[(u32, u32)] = match arch {
        Arch::Mips { .. } => &[
            (0x8, O_APPEND), (0x80, O_NONBLOCK), (0x100, O_CREAT), (0x200, O_TRUNC), (0x400, O_EXCL),
            (0x10000, O_DIRECTORY), (0x80000, O_CLOEXEC), (0x400000, O_TMPFILE & !O_DIRECTORY),
        ],
        Arch::Aarch64 | Arch::Arm => &[
            (0o40000, O_DIRECTORY), (O_APPEND, O_APPEND), (O_NONBLOCK, O_NONBLOCK), (O_CREAT, O_CREAT),
            (O_TRUNC, O_TRUNC), (O_EXCL, O_EXCL), (O_CLOEXEC, O_CLOEXEC),
            (O_TMPFILE & !O_DIRECTORY, O_TMPFILE & !O_DIRECTORY),
        ],
        _ => return flags,
    };
    table.iter().fold(flags & O_ACCMODE, |acc, &(guest, generic)| {
        let (from, to) = if to_guest { (generic, guest) } else { (guest, generic) };
        acc | if flags & from == from { to } else { 0 }
    })
}

impl Emulator {
    // The system call that the guest is about to make, with its arguments
    pub fn system_call(&self) -> (Option<Call>, [u64; 6]) {
        let abi = self.arch.abi();
        let table = match self.arch {
            Arch::Riscv64 | Arch::Aarch64 => syscalls::GENERIC64,
            Arch::Riscv32 => syscalls::GENERIC32,
            Arch::X86_64 => syscalls::X86_64,
            Arch::I386 => syscalls::I386,
            Arch::Arm => syscalls::ARM,
            Arch::Mips { abi: MipsAbi::O32, .. } => syscalls::O32,
            Arch::Mips { abi: MipsAbi::N32, .. } => syscalls::N32,
            Arch::Mips { abi: MipsAbi::N64, .. } => syscalls::N64,
        };
        let number = self.regs.get(abi.syscall_number) as u32;
        let call = table.binary_search_by_key(&number, |&(n, _)| n).ok().map(|at| table[at].1);
        let mut args = [0; 6];
        for (i, arg) in args.iter_mut().enumerate() {
            *arg = match abi.syscall_args.get(i) {
                Some(&slot) => self.regs.get(slot),
                // MIPS o32 passes the last arguments on the stack
                None => self.read_uint(self.sp() + 4 * i as u64, 4).unwrap_or(0),
            };
        }
        (call, args)
    }

    // One line about the system call that the guest is about to make
    fn describe_call(&self) -> String {
        let (call, args) = self.system_call();
        let name = match call {
            Some(call) => format!("{call:?}"),
            None => format!("syscall {}", self.regs.get(self.arch.abi().syscall_number)),
        };
        let args: Vec<String> = args.iter().map(|&arg| match self.read_string(arg) {
            // Most strings among the arguments are paths
            Ok(text) if text.len() > 1 && text.chars().all(|c| c.is_ascii_graphic()) => format!("{text:?}"),
            _ => format!("{arg:#x}"),
        }).collect();
        format!("[{}] {name}({})", self.process.threads[self.process.current].tid, args.join(", "))
    }

    pub fn set_syscall_result(&mut self, val: i64) {
        for (slot, val) in result_slots(self.arch, val) { self.set_gpr(slot, val); }
    }

    // Continue behind the instruction that made the system call
    pub fn skip_syscall(&mut self) {
        self.set_pc(self.regs.get(NEXT_PC));
        self.instret += 1;
    }

    // Report the first undefined argument of a system call
    fn require_arguments(&self, count: usize) -> Result<(), EmuExit> {
        if !self.taint.any() { return Ok(()); }
        let abi = self.arch.abi();
        self.require(abi.syscall_number)?;
        abi.syscall_args.iter().take(count).try_for_each(|&slot| self.require(slot))
    }

    // Read an integer in the byte order of the guest
    pub fn read_uint(&self, addr: u64, size: usize) -> Result<u64, EmuExit> {
        let val = self.memory.read_sized(VirtAddr(addr as usize), size)?;
        Ok(if self.arch.big_endian() { val.swap_bytes() >> (64 - 8 * size) } else { val })
    }

    // Integers of the given sizes, one after the other, as the guest lays them out
    pub fn encode(&self, fields: &[(usize, u64)]) -> Vec<u8> {
        let mut bytes = vec![0; fields.iter().map(|&(size, _)| size).sum()];
        self.encode_into(fields, &mut bytes);
        bytes
    }

    // Fill `out`, which holds exactly the bytes of the fields
    fn encode_into(&self, fields: &[(usize, u64)], out: &mut [u8]) {
        let big = self.arch.big_endian();
        let mut at = 0;
        for &(size, val) in fields {
            let field = &mut out[at..at + size];
            if big {
                field.copy_from_slice(&val.to_be_bytes()[8 - size..]);
            } else {
                field.copy_from_slice(&val.to_le_bytes()[..size]);
            }
            at += size;
        }
    }

    pub fn write_fields(&mut self, addr: u64, fields: &[(usize, u64)]) -> Result<(), EmuExit> {
        let len: usize = fields.iter().map(|&(size, _)| size).sum();
        // Every structure of the system calls fits on the stack
        let mut buffer = [0u8; 512];
        let bytes = if len <= buffer.len() { &mut buffer[..len] } else { &mut vec![0; len][..] };
        self.encode_into(fields, bytes);
        Ok(self.memory.write_from(VirtAddr(addr as usize), bytes)?)
    }

    // Read the pointer-sized integer number `index` of an array
    pub fn read_word(&self, addr: u64, index: usize) -> Result<u64, EmuExit> {
        let size = self.arch.word();
        self.read_uint(addr.wrapping_add((index * size) as u64), size)
    }

    pub fn write_words(&mut self, addr: u64, words: &[u64]) -> Result<(), EmuExit> {
        let size = self.arch.word();
        self.write_fields(addr, &words.iter().map(|&w| (size, w)).collect::<Vec<_>>())
    }

    // A set of signals is an array of pointer-sized integers
    pub fn read_mask(&self, addr: u64) -> Result<u64, EmuExit> {
        match self.arch.word() {
            8 => self.read_uint(addr, 8),
            _ => Ok(self.read_uint(addr, 4)? | self.read_uint(addr + 4, 4)? << 32),
        }
    }

    pub fn write_mask(&mut self, addr: u64, mask: u64) -> Result<(), EmuExit> {
        let mut words: Vec<_> = if self.arch.word() == 8 { vec![(8, mask)] } else { vec![(4, mask), (4, mask >> 32)] };
        // MIPS has room for 128 signals
        if self.arch.is_mips() { words.extend([(4, 0); 2]); }
        self.write_fields(addr, &words)
    }

    // Seconds and a fraction. 32-bit architectures have calls with narrow and
    // with wide fields.
    pub fn read_time(&self, addr: u64, wide: bool) -> Result<(u64, u64), EmuExit> {
        let size = if wide { 8 } else { self.arch.word() };
        let fraction = self.read_uint(addr + size as u64, size)?;
        Ok((self.read_uint(addr, size)?, fraction & 0xFFFF_FFFF))
    }

    fn write_time(&mut self, addr: u64, wide: bool, seconds: u64, fraction: u64) -> Result<(), EmuExit> {
        let size = if wide { 8 } else { self.arch.word() };
        self.write_fields(addr, &[(size, seconds), (size, fraction)])
    }

    // A 64-bit argument that starts at `args[index]`. 32-bit architectures split
    // it, and ARM and MIPS align the halves to an even register.
    fn long_argument(&self, args: &[u64; 6], index: usize) -> u64 {
        if self.arch.word() == 8 || matches!(self.arch, Arch::Mips { abi: MipsAbi::N32, .. }) { return args[index]; }
        let aligned = matches!(self.arch, Arch::Arm | Arch::Mips { .. });
        let first = if aligned { index.next_multiple_of(2) } else { index };
        let (a, b) = (args[first] & 0xFFFF_FFFF, args[first + 1] & 0xFFFF_FFFF);
        if self.arch.big_endian() { a << 32 | b } else { b << 32 | a }
    }
}

// Express older calls through newer ones. The flag says that times have 64-bit
// fields whatever the size of a pointer.
fn modernize(emu: &Emulator, call: Call, args: [u64; 6]) -> (Call, [u64; 6], bool) {
    let [a0, a1, a2, a3, ..] = args;
    let wide = |call| (call, args, true);
    let narrow = |call, args: [u64; 6]| (call, args, false);
    match call {
        Call::Open => narrow(Call::Openat, [CWD, a0, a1, a2, 0, 0]),
        Call::Mkdir => narrow(Call::Mkdirat, [CWD, a0, a1, 0, 0, 0]),
        Call::Rmdir => narrow(Call::Unlinkat, [CWD, a0, AT_REMOVEDIR, 0, 0, 0]),
        Call::Unlink => narrow(Call::Unlinkat, [CWD, a0, 0, 0, 0, 0]),
        Call::Rename => narrow(Call::Renameat2, [CWD, a0, CWD, a1, 0, 0]),
        Call::Renameat => narrow(Call::Renameat2, [a0, a1, a2, a3, 0, 0]),
        Call::Readlink => narrow(Call::Readlinkat, [CWD, a0, a1, a2, 0, 0]),
        Call::Chmod => narrow(Call::Fchmodat, [CWD, a0, a1, 0, 0, 0]),
        Call::Access => narrow(Call::Faccessat, [CWD, a0, a1, 0, 0, 0]),
        Call::Faccessat2 => narrow(Call::Faccessat, args),
        Call::Dup2 if a0 != a1 => narrow(Call::Dup3, [a0, a1, 0, 0, 0, 0]),
        Call::Fstatat64 => narrow(Call::Newfstatat, args),
        Call::Stat | Call::Stat64 | Call::Lstat | Call::Lstat64 => narrow(Call::Newfstatat, [CWD, a0, a1, 0, 0, 0]),
        Call::Fstat64 => narrow(Call::Fstat, args),
        Call::Fcntl64 => narrow(Call::Fcntl, args),
        Call::Ftruncate64 => {
            let size = emu.long_argument(&args, 1);
            narrow(Call::Ftruncate, [a0, size, 0, 0, 0, 0])
        }
        Call::Pread64 | Call::Pwrite64 => {
            let offset = emu.long_argument(&args, 3);
            narrow(call, [a0, a1, a2, offset, 0, 0])
        }
        // This call counts the offset in units of 4096 bytes
        Call::Mmap2 => narrow(Call::Mmap, [a0, a1, a2, a3, args[4], args[5] << 12]),
        Call::Getuid32 | Call::Geteuid32 | Call::Getgid32 | Call::Getegid32 => narrow(Call::Getuid, args),
        Call::Geteuid | Call::Getgid | Call::Getegid => narrow(Call::Getuid, args),
        Call::Ugetrlimit => narrow(Call::Getrlimit, args),
        Call::NewSelect => narrow(Call::Select, args),
        Call::ClockGettime64 => wide(Call::ClockGettime),
        Call::ClockGetresTime64 => wide(Call::ClockGetres),
        Call::ClockNanosleepTime64 => wide(Call::ClockNanosleep),
        Call::Pselect6Time64 => wide(Call::Pselect6),
        Call::PpollTime64 => wide(Call::Ppoll),
        Call::RtSigtimedwaitTime64 => wide(Call::RtSigtimedwait),
        Call::FutexTime64 => wide(Call::Futex),
        Call::UtimensatTime64 => wide(Call::Utimensat),
        call => narrow(call, args),
    }
}

fn dispatch(emu: &mut Emulator) -> SysResult {
    let (call, args) = emu.system_call();
    let Some(call) = call else {
        let number = emu.regs.get(emu.arch.abi().syscall_number);
        if emu.echo { eprintln!("nightcrawler: unsupported syscall {number} returns ENOSYS"); }
        return Ok((-ENOSYS).into());
    };

    // Undefined values must not reach the kernel
    emu.require_arguments(match call {
        Call::Close | Call::Exit | Call::ExitGroup | Call::Brk => 1,
        Call::Munmap => 2,
        Call::Openat | Call::Open | Call::Lseek | Call::Read | Call::Write | Call::Readv | Call::Writev
            | Call::Mprotect => 3,
        Call::Pread64 | Call::Pwrite64 => 4,
        Call::Mmap | Call::Mmap2 => 6,
        _ => 0,
    })?;

    let (call, args, wide) = modernize(emu, call, args);
    let [a0, a1, a2, a3, a4, a5] = args;
    let fd = a0 as i32;
    let arch = emu.arch;

    Ok(match call {
        Call::Getcwd => getcwd(emu, a0, a1)?,
        Call::Dup => emu.files.duplicate(fd, 0).into(),
        // Both descriptors are equal here
        Call::Dup2 => emu.files.get(fd).map(|_| fd as i64).into(),
        Call::Dup3 => emu.files.duplicate_to(fd, a1 as i32).into(),
        Call::Fcntl => fcntl(emu, fd, a1, a2).into(),
        Call::Ioctl => (-ENOTTY).into(),
        Call::Mkdirat => {
            let path = emu.read_path(fd, a1)?;
            path.and_then(|path| emu.files.make_directory(&path, a2 as u32)).into()
        }
        Call::Unlinkat => {
            let path = emu.read_path(fd, a1)?;
            path.and_then(|path| emu.files.remove(&path, a2 & AT_REMOVEDIR != 0)).into()
        }
        Call::Ftruncate => writable_node(emu, fd)
            .and_then(|node| if (a1 as i64) < 0 { Err(EINVAL) } else { emu.files.resize(node, a1 as usize) }).into(),
        Call::Faccessat => {
            let path = emu.read_path(fd, a1)?;
            path.and_then(|path| if emu.files.exists(&path) { Ok(0) } else { Err(ENOENT) }).into()
        }
        Call::Chdir => {
            let path = emu.read_string(a0)?;
            emu.change_directory(&path).into()
        }
        Call::Fchmod => emu.files.get(fd).map(|file| *file).and_then(|file| {
            if file.r#type != FileType::Disk { return Err(EINVAL); }
            emu.files.change_mode(file.node, a1 as u32);
            Ok(0)
        }).into(),
        Call::Fchmodat => {
            let path = emu.read_path(fd, a1)?;
            path.and_then(|path| emu.files.find(&path)).map(|node| {
                emu.files.change_mode(node, a2 as u32);
                0
            }).into()
        }
        Call::Openat => {
            let name = emu.read_string(a1)?;
            let special = proc_file(emu, &name);
            let flags = open_flags(arch, a2 as u32, false);
            match special {
                Some(contents) => emu.files.open_virtual(contents).into(),
                None => emu.resolve(fd, &name).and_then(|path| emu.files.open(&path, flags, a3 as u32)).into(),
            }
        }
        Call::Close => match emu.files.close(fd) {
            Ok(pipe) => {
                // Readers of a pipe without writers must see the end of it
                if let Some(node) = pipe { emu.wake_pipe(node); }
                0.into()
            }
            Err(e) => (-e).into(),
        },
        Call::Pipe2 | Call::Pipe => {
            let flags = if call == Call::Pipe2 { open_flags(arch, a1 as u32, false) } else { 0 };
            match emu.files.pipe(flags) {
                Ok((reader, writer)) if call == Call::Pipe && arch.is_mips() => {
                    const V1: usize = 3;
                    emu.set_gpr(V1, writer as u64);
                    reader.into()
                }
                Ok((reader, writer)) => {
                    emu.write_fields(a0, &[(4, reader as u64), (4, writer as u64)])?;
                    0.into()
                }
                Err(e) => (-e).into(),
            }
        }
        Call::Getdents64 => {
            emu.check_buffer(a1, a2, PermBit::Write)?;
            match emu.files.directory_entries(fd, a2 as usize, arch.big_endian()) {
                Ok(entries) => {
                    emu.memory.write_from(VirtAddr(a1 as usize), &entries)?;
                    (entries.len() as i64).into()
                }
                Err(e) => (-e).into(),
            }
        }
        Call::Lseek => {
            let offset = if arch.word() == 4 { a1 as i32 as i64 } else { a1 as i64 };
            lseek(emu, fd, offset, a2).into()
        }
        Call::Llseek => match lseek(emu, fd, (a1 << 32 | a2 & 0xFFFF_FFFF) as i64, a4) {
            Ok(to) => {
                emu.write_fields(a3, &[(8, to as u64)])?;
                0.into()
            }
            Err(e) => (-e).into(),
        },
        Call::Read => read(emu, fd, a1, a2, None)?,
        Call::Write => write(emu, fd, a1, a2, None)?,
        Call::Readv | Call::Writev => vectored(emu, call == Call::Writev, fd, a1, a2)?,
        Call::Pread64 => read(emu, fd, a1, a2, Some(a3 as usize))?,
        Call::Pwrite64 => write(emu, fd, a1, a2, Some(a3 as usize))?,
        Call::Pselect6 | Call::Select => {
            // Files never block. The result counts every descriptor as ready.
            let words = (a0 as usize).div_ceil(8 * arch.word());
            let mut ready = 0;
            for set in [a1, a2, a3] {
                for i in 0..words {
                    if set != 0 && i < 1024 / 8 / arch.word() { ready += emu.read_word(set, i)?.count_ones() as i64; }
                }
            }
            if ready > 0 { ready.into() } else if call == Call::Select {
                let deadline = if a4 == 0 { None } else {
                    let (seconds, micros) = emu.read_time(a4, false)?;
                    Some(emu.now().saturating_add(seconds.saturating_mul(NANOSECOND).saturating_add(micros * 1000)))
                };
                Outcome::Wait(Wait::Sleep, deadline)
            } else {
                Outcome::Wait(Wait::Sleep, emu.read_deadline(a4, None, wide)?)
            }
        }
        Call::Ppoll => {
            let deadline = emu.read_deadline(a2, None, wide)?;
            poll(emu, a0, a1, deadline, a3)?
        }
        Call::Poll => {
            // The time counts milliseconds, and a negative one never ends
            let deadline = (a2 as i32 >= 0).then(|| emu.now() + a2 as i32 as u64 * 1_000_000);
            poll(emu, a0, a1, deadline, 0)?
        }
        Call::Readlinkat => {
            if emu.read_string(a1)? == "/proc/self/exe" {
                let target = emu.program.clone().into_bytes();
                let len = target.len().min(a3 as usize);
                emu.memory.write_from(VirtAddr(a2 as usize), &target[..len])?;
                (len as i64).into()
            } else {
                (-EINVAL).into()
            }
        }
        Call::Newfstatat | Call::Statx => {
            let path = emu.read_string(a1)?;
            let status = if path.is_empty() {
                emu.files.stat_open(fd)
            } else {
                emu.resolve(fd, &path).and_then(|path| emu.files.stat(&path))
            };
            match status {
                Ok(status) if call == Call::Statx => write_statx(emu, a4, status)?,
                Ok(status) => write_stat(emu, a2, status)?,
                Err(e) => (-e).into(),
            }
        }
        Call::Fstat => match emu.files.stat_open(fd) {
            Ok(status) => write_stat(emu, a1, status)?,
            Err(e) => (-e).into(),
        },
        Call::Fsync | Call::Fdatasync => emu.files.get(fd).map(|_| 0).into(),
        // Files carry no times, and reading ahead has no effect
        Call::Utimensat | Call::Fadvise64 | Call::Fadvise6464 | Call::ArmFadvise6464 => 0.into(),
        Call::Exit => {
            emu.exit_thread(a0 as i32)?;
            Outcome::Replaced
        }
        Call::ExitGroup => return Err(EmuExit::Exit(a0 as i32)),
        Call::SetTidAddress => {
            emu.process.thread().clear_tid = a0;
            (emu.process.thread().tid as i64).into()
        }
        Call::Futex => futex(emu, a0, a1, a2, a3, a4, a5, wide)?,
        Call::SetRobustList => 0.into(),
        Call::Nanosleep => Outcome::Wait(Wait::Sleep, emu.read_deadline(a0, None, wide)?),
        Call::ClockNanosleep => {
            let clock = (a1 & 1 != 0).then_some(a0);
            Outcome::Wait(Wait::Sleep, emu.read_deadline(a2, clock, wide)?)
        }
        Call::Getitimer | Call::Setitimer => timer(emu, call == Call::Setitimer, a0, a1, a2)?,
        Call::Alarm => {
            let left = emu.process.timers[0].map_or(0, |(at, _)| at.saturating_sub(emu.now()));
            emu.process.timers[0] = (a0 as u32 != 0).then(|| (emu.now() + (a0 as u32 as u64) * NANOSECOND, 0));
            emu.plan_next_event();
            (left.div_ceil(NANOSECOND) as i64).into()
        }
        Call::ClockGettime => {
            let time = emu.now() + Emulator::clock_base(a0);
            if a1 != 0 { emu.write_time(a1, wide, time / NANOSECOND, time % NANOSECOND)?; }
            0.into()
        }
        Call::ClockGetres => {
            if a1 != 0 { emu.write_time(a1, wide, 0, 1)?; }
            0.into()
        }
        Call::SchedSetaffinity => 0.into(),
        Call::SchedGetaffinity => {
            if a1 < arch.word() as u64 { (-EINVAL).into() } else {
                emu.write_words(a2, &[1])?;
                (arch.word() as i64).into()
            }
        }
        Call::SchedYield => {
            emu.set_syscall_result(0);
            emu.skip_syscall();
            emu.yield_turn()?;
            Outcome::Replaced
        }
        Call::SchedGetscheduler | Call::SchedGetPriorityMax | Call::SchedGetPriorityMin => 0.into(),
        Call::SchedGetparam => {
            emu.write_fields(a1, &[(4, 0)])?;
            0.into()
        }
        Call::Kill => match a0 as i32 {
            PID | 0 | -1 => emu.kill(None, a1 as i64)?.into(),
            _ => (-ESRCH).into(),
        },
        Call::Tkill => emu.kill(Some(a0 as i32), a1 as i64)?.into(),
        Call::Tgkill => emu.kill(Some(a1 as i32), a2 as i64)?.into(),
        Call::Sigaltstack => sigaltstack(emu, a0, a1)?,
        Call::RtSigsuspend => {
            let mask = emu.read_mask(a0)?;
            emu.replace_mask(mask);
            Outcome::Wait(Wait::Sleep, None)
        }
        Call::RtSigaction => sigaction(emu, a0, a1, a2)?,
        Call::RtSigprocmask => {
            let new = if a1 != 0 { Some(emu.read_mask(a1)?) } else { None };
            let old = emu.process.thread().mask;
            if a2 != 0 { emu.write_mask(a2, old)?; }
            if let Some(new) = new {
                // MIPS counts the operations from one
                let how = if arch.is_mips() { a0.wrapping_sub(1) } else { a0 };
                emu.process.thread().mask = match how {
                    /* SIG_BLOCK */ 0 => old | new,
                    /* SIG_UNBLOCK */ 1 => old & !new,
                    /* SIG_SETMASK */ 2 => new,
                    _ => return Ok((-EINVAL).into()),
                };
            }
            0.into()
        }
        Call::RtSigpending => {
            let pending = emu.process.thread().pending | emu.process.shared_pending();
            emu.write_mask(a0, pending)?;
            0.into()
        }
        Call::RtSigtimedwait => {
            let set = emu.read_mask(a0)?;
            if a1 != 0 { emu.check_buffer(a1, 128, PermBit::Write)?; }
            match emu.take_signal(set) {
                Some(signal) => {
                    if a1 != 0 { emu.write_signal_info(a1, signal)?; }
                    (signal as i64).into()
                }
                None => Outcome::Wait(Wait::Signal { set, info: a1 }, emu.read_deadline(a2, None, wide)?),
            }
        }
        Call::RtSigreturn | Call::Sigreturn => {
            emu.leave_handler()?;
            Outcome::Replaced
        }
        Call::Times => {
            if a0 != 0 { emu.write_words(a0, &[emu.instret / 10_000_000, 0, 0, 0])?; }
            ((emu.now() / 10_000_000) as i64).into()
        }
        Call::Getpgid | Call::Getsid | Call::Getpid | Call::Getpgrp | Call::Setsid => (PID as i64).into(),
        Call::Uname => {
            let mut buf = [0u8; 6 * 65];
            let machine = arch.abi().machine;
            for (field, text) in buf.chunks_mut(65).zip(["Linux", "nightcrawler", "6.12.0", "#1", machine, ""]) {
                field[..text.len()].copy_from_slice(text.as_bytes());
            }
            emu.memory.write_from(VirtAddr(a0 as usize), &buf)?;
            0.into()
        }
        Call::Getrusage => {
            emu.write_words(a1, &[0; 18])?;
            0.into()
        }
        Call::Umask => 0o022.into(),
        Call::Gettimeofday => {
            let micros = emu.now() / 1000;
            if a0 != 0 { emu.write_time(a0, false, EPOCH + micros / 1_000_000, micros % 1_000_000)?; }
            0.into()
        }
        Call::Time => {
            let seconds = EPOCH + emu.now() / NANOSECOND;
            if a0 != 0 { emu.write_words(a0, &[seconds])?; }
            (seconds as i64).into()
        }
        Call::Getppid => 1.into(),
        // Every user and group identifier
        Call::Getuid => 1000.into(),
        Call::Gettid => (emu.process.thread().tid as i64).into(),
        Call::Sysinfo => {
            let word = arch.word();
            let total = emu.memory.alloc_end as u64;
            let mut info = vec![(word, 0); 14];
            info[0].1 = emu.now() / NANOSECOND; // uptime
            info[4].1 = total; // totalram
            info[5].1 = total / 2; // freeram
            info[10] = (2, 1); // procs
            info[11] = (word - 2, 0);
            // Two sizes of high memory, then the size of a unit
            info.extend([(word, 0), (4, 1), (if word == 8 { 4 } else { 8 }, 0)]);
            info.remove(12);
            emu.write_fields(a0, &info)?;
            0.into()
        }
        Call::Brk => brk(emu, a0 as usize)?,
        Call::Munmap => {
            if a0 as usize % PAGE_SIZE != 0 || a1 == 0 { (-EINVAL).into() } else {
                emu.memory.unmap(VirtAddr(a0 as usize), page_align(a1 as usize)).map_or(-EINVAL, |_| 0).into()
            }
        }
        // glibc falls back to mmap, copy and munmap
        Call::Mremap => (-ENOMEM).into(),
        Call::Clone => match arch {
            // x86-64 alone puts the thread pointer last
            Arch::X86_64 => clone(emu, a0, a1, a2, a4, a3)?,
            _ => clone(emu, a0, a1, a2, a3, a4)?,
        },
        Call::Mmap => {
            let flags = if arch.is_mips() { a3 & !0x820 | (a3 & 0x800) >> 6 } else { a3 };
            mmap(emu, a0 as usize, a1 as usize, a2, flags, a4 as i32, a5 as usize)?
        }
        Call::Mprotect => {
            if a0 as usize % PAGE_SIZE != 0 { (-EINVAL).into() } else {
                emu.memory.protect(VirtAddr(a0 as usize), page_align(a1 as usize), protection(a2))
                    .map_or(-ENOMEM, |_| 0).into()
            }
        }
        Call::Madvise => match a2 {
            // The guest would expect MADV_DONTNEED and MADV_FREE to clear pages
            4 | 8 => (-EINVAL).into(),
            _ => 0.into(),
        },
        Call::RiscvFlushIcache | Call::Cacheflush => 0.into(),
        Call::Getrlimit | Call::Setrlimit | Call::Prlimit64 => {
            let stack = if arch.is_mips() { 3 } else { 3u64 };
            let (which, out, size) = if call == Call::Prlimit64 { (a1, a3, 8) } else { (a0, a1, arch.word()) };
            let limit = if which == stack { crate::loader::STACK_SIZE as u64 } else { u64::MAX };
            if out != 0 && call != Call::Setrlimit { emu.write_fields(out, &[(size, limit), (size, u64::MAX)])?; }
            0.into()
        }
        Call::Renameat2 => {
            let (from, to) = (emu.read_path(fd, a1)?, emu.read_path(a2 as i32, a3)?);
            if a4 != 0 { return Ok((-EINVAL).into()); }
            from.and_then(|from| emu.files.rename(&from, &to?)).into()
        }
        Call::Getrandom => {
            let bytes = random_bytes(emu, a1);
            emu.memory.write_from(VirtAddr(a0 as usize), &bytes)?;
            (bytes.len() as i64).into()
        }
        Call::ArchPrctl => {
            const SET_GS: u64 = 0x1001;
            const SET_FS: u64 = 0x1002;
            const GET_FS: u64 = 0x1003;
            const GET_GS: u64 = 0x1004;
            match a0 {
                SET_FS => emu.set_gpr(TLS, a1),
                SET_GS => emu.set_gpr(TLS2, a1),
                GET_FS => emu.write_words(a1, &[emu.regs.get(TLS)])?,
                GET_GS => emu.write_words(a1, &[emu.regs.get(TLS2)])?,
                _ => return Ok((-EINVAL).into()),
            }
            0.into()
        }
        Call::SetThreadArea if arch == Arch::I386 => {
            let (entry, base) = (emu.read_uint(a0, 4)?, emu.read_uint(a0 + 4, 4)?);
            // The kernel picks the first of its three entries
            if entry == 0xFFFF_FFFF { emu.write_fields(a0, &[(4, 12)])?; }
            emu.set_gpr(TLS2, base);
            0.into()
        }
        Call::SetThreadArea | Call::SetTls => {
            emu.set_gpr(TLS, a0);
            0.into()
        }
        // C libraries work without these
        Call::RiscvHwprobe | Call::Membarrier | Call::Rseq | Call::Clone3 | Call::Prctl | Call::Statfs | Call::Statfs64
            | Call::Fstatfs | Call::Fstatfs64 | Call::Sendfile | Call::CloseRange => (-ENOSYS).into(),
        _ => {
            if emu.echo { eprintln!("nightcrawler: unsupported syscall {call:?} returns ENOSYS"); }
            (-ENOSYS).into()
        }
    })
}

impl Emulator {
    // Read a NUL-terminated string
    fn read_string(&self, addr: u64) -> Result<String, EmuExit> {
        let mut bytes = Vec::new();
        loop {
            match self.memory.read::<u8>(VirtAddr((addr as usize).wrapping_add(bytes.len())))? {
                0 => return Ok(String::from_utf8_lossy(&bytes).into_owned()),
                // No path is longer
                _ if bytes.len() > 1 << 16 => return Ok(String::new()),
                b => bytes.push(b),
            }
        }
    }

    // Read a path and find the host file that it names
    fn read_path(&self, directory: i32, addr: u64) -> Result<Result<String, i64>, EmuExit> {
        Ok(self.resolve(directory, &self.read_string(addr)?))
    }

    // Report a bad buffer before the system call has any effect
    fn check_buffer(&self, addr: u64, size: u64, perm: PermBit) -> Result<(), EmuExit> {
        Ok(self.memory.check(VirtAddr(addr as usize), size as usize, Perm(perm as u8))?)
    }

    // Replace the signal mask until the current system call returns
    fn replace_mask(&mut self, mask: u64) {
        let thread = self.process.thread();
        thread.saved_mask = Some(std::mem::replace(&mut thread.mask, mask));
    }
}

// Contents of the few files in /proc that C libraries read
fn proc_file(emu: &Emulator, path: &str) -> Option<Vec<u8>> {
    let name = path.strip_prefix("/proc/self/")?;
    Some(match name {
        // glibc looks for the stack of the first thread here
        "maps" => {
            let (start, end) = (emu.stack.start & !(PAGE_SIZE - 1), page_align(emu.stack.end));
            format!("{start:08x}-{end:08x} rw-p 00000000 00:00 0                          [stack]\n").into_bytes()
        }
        "cmdline" | "comm" => emu.program.clone().into_bytes(),
        // Hide the emulator's own files
        _ => Vec::new(),
    })
}

fn random_bytes(emu: &Emulator, count: u64) -> Vec<u8> {
    let mut rng = Rng::new_with_seed(emu.instret | 1 << 63);
    (0..count.min(256)).map(|_| rng.rng() as u8).collect()
}

fn getcwd(emu: &mut Emulator, buf: u64, size: u64) -> SysResult {
    let mut path = emu.directory.clone().into_bytes();
    path.push(0);
    if path.len() as u64 > size { return Ok((-ENAMETOOLONG).into()); }
    emu.memory.write_from(VirtAddr(buf as usize), &path)?;
    Ok((path.len() as i64).into())
}

fn fcntl(emu: &mut Emulator, fd: i32, command: u64, arg: u64) -> Result<i64, i64> {
    let arch = emu.arch;
    let file = emu.files.get_mut(fd)?;
    match command {
        /* F_DUPFD, F_DUPFD_CLOEXEC */ 0 | 1030 => emu.files.duplicate(fd, arg as usize),
        /* F_GETFD, F_SETFD */ 1 | 2 => Ok(0),
        /* F_GETFL */ 3 => Ok(open_flags(arch, file.flags, true) as i64),
        /* F_SETFL */ 4 => {
            let changeable = O_APPEND | O_NONBLOCK;
            file.flags = file.flags & !changeable | open_flags(arch, arg as u32, false) & changeable;
            Ok(0)
        }
        // One process holds every lock: F_GETLK, F_SETLK, F_SETLKW
        5..=7 => Ok(0),
        // The same for the 64-bit forms of 32-bit architectures, and for MIPS
        12..=14 | 33..=35 => Ok(0),
        _ => Err(EINVAL),
    }
}

// Node of a regular file that this descriptor may change
fn writable_node(emu: &Emulator, fd: i32) -> Result<u64, i64> {
    let file = emu.files.get(fd)?;
    if file.r#type != FileType::Disk { return Err(EINVAL); }
    if file.flags & O_ACCMODE == 0 { return Err(EBADF); }
    Ok(file.node)
}

fn lseek(emu: &mut Emulator, fd: i32, offset: i64, whence: u64) -> Result<i64, i64> {
    let file = *emu.files.get(fd)?;
    if !matches!(file.r#type, FileType::Disk | FileType::Directory | FileType::Null | FileType::Zero) {
        return Err(ESPIPE);
    }
    let base = match whence {
        /* SEEK_SET */ 0 => 0,
        /* SEEK_CUR */ 1 => file.offset,
        /* SEEK_END */ 2 if file.r#type == FileType::Disk => emu.files.node(file.node).data.len(),
        _ => return Err(EINVAL),
    };
    let to = (base as i64).checked_add(offset).filter(|&to| to >= 0).ok_or(EINVAL)?;
    emu.files.get_mut(fd)?.offset = to as usize;
    Ok(to)
}

// Read from the file's cursor, or from `position` without moving the cursor
fn read(emu: &mut Emulator, fd: i32, buf: u64, count: u64, position: Option<usize>) -> SysResult {
    let file = match emu.files.get(fd) {
        Ok(file) => *file,
        Err(e) => return Ok((-e).into()),
    };
    if file.flags & O_ACCMODE == O_WRONLY { return Ok((-EBADF).into()); }
    let buf = VirtAddr(buf as usize);
    let data = match file.r#type {
        FileType::Stdout | FileType::Stderr | FileType::PipeWriter => return Ok((-EBADF).into()),
        FileType::Directory => return Ok((-EISDIR).into()),
        FileType::Null => return Ok(0.into()),
        FileType::Zero | FileType::Random => {
            let bytes = match file.r#type {
                FileType::Zero => vec![0; count.min(emu.memory.alloc_end as u64) as usize],
                _ => random_bytes(emu, count),
            };
            emu.memory.write_from(buf, &bytes)?;
            return Ok((bytes.len() as i64).into());
        }
        FileType::HostInput => {
            let mut data = vec![0; count.min(1 << 20) as usize];
            return Ok(match std::io::stdin().read(&mut data) {
                Ok(len) => {
                    emu.memory.write_from(buf, &data[..len])?;
                    (len as i64).into()
                }
                Err(e) => (-host_error(e)).into(),
            });
        }
        FileType::PipeReader => {
            let data = emu.files.node(file.node).data.clone();
            let len = data.len().min(count as usize);
            if len == 0 && count > 0 && emu.files.pipe_has(file.node, FileType::PipeWriter) {
                if file.flags & O_NONBLOCK != 0 { return Ok((-EAGAIN).into()); }
                return Ok(Outcome::Retry(Wait::Pipe { node: file.node }));
            }
            emu.memory.write_from(buf, &data[..len])?;
            drop(data);
            emu.files.drain(file.node, len);
            emu.wake_pipe(file.node);
            return Ok((len as i64).into());
        }
        FileType::FuzzInput => emu.files.input.clone(),
        FileType::Disk => emu.files.node(file.node).data.clone(),
    };
    let start = position.unwrap_or(file.offset).min(data.len());
    let end = start.saturating_add(count as usize).min(data.len());
    emu.memory.write_from(buf, &data[start..end])?;
    if position.is_none() {
        // The cursor may lie beyond the end of a file that shrank
        if let Ok(file) = emu.files.get_mut(fd) { file.offset += end - start; }
    }
    Ok(((end - start) as i64).into())
}

fn write(emu: &mut Emulator, fd: i32, buf: u64, count: u64, position: Option<usize>) -> SysResult {
    const PIPE_CAPACITY: usize = 65536;
    const SIGPIPE: i32 = 13;

    let file = match emu.files.get(fd) {
        Ok(file) if file.flags & O_ACCMODE != 0 => *file,
        _ => return Ok((-EBADF).into()),
    };
    let data = &emu.memory.read_vec(VirtAddr(buf as usize), count as usize, Perm(PermBit::Read as u8))?[..];
    match file.r#type {
        FileType::Stdout | FileType::Stderr if emu.echo => {
            let result = if file.r#type == FileType::Stderr {
                std::io::stderr().write_all(data)
            } else {
                let mut out = std::io::stdout().lock();
                out.write_all(data).and_then(|_| out.flush())
            };
            if let Err(e) = result { return Ok((-host_error(e)).into()); }
        }
        FileType::Stdout | FileType::Stderr | FileType::Null | FileType::Zero | FileType::Random => {}
        FileType::Disk => {
            let at = match position {
                Some(at) => Some(at),
                None if file.flags & O_APPEND != 0 => None,
                None => Some(file.offset),
            };
            match emu.files.write_node(file.node, at, data) {
                Ok(end) => if let (None, Ok(file)) = (position, emu.files.get_mut(fd)) { file.offset = end },
                Err(e) => return Ok((-e).into()),
            }
        }
        FileType::PipeWriter => {
            if !emu.files.pipe_has(file.node, FileType::PipeReader) {
                let tid = emu.process.thread().tid;
                emu.send_signal(Some(tid), SIGPIPE);
                return Ok((-EPIPE).into());
            }
            let room = PIPE_CAPACITY - emu.files.node(file.node).data.len().min(PIPE_CAPACITY);
            // Linux keeps writes of up to a page in one piece
            if room < data.len().min(PAGE_SIZE) {
                if file.flags & O_NONBLOCK != 0 { return Ok((-EAGAIN).into()); }
                return Ok(Outcome::Retry(Wait::Pipe { node: file.node }));
            }
            let len = data.len().min(room);
            if let Err(e) = emu.files.write_node(file.node, None, &data[..len]) { return Ok((-e).into()); }
            emu.wake_pipe(file.node);
            return Ok((len as i64).into());
        }
        _ => return Ok((-EBADF).into()),
    }
    Ok((count as i64).into())
}

fn vectored(emu: &mut Emulator, writing: bool, fd: i32, iov: u64, count: u64) -> SysResult {
    if count > 1024 { return Ok((-EINVAL).into()); }
    let mut buffers = Vec::new();
    for i in 0..count {
        let (buf, len) = (emu.read_word(iov, 2 * i as usize)?, emu.read_word(iov, 2 * i as usize + 1)?);
        // Report a fault before any output, because the call may run again
        if writing { emu.check_buffer(buf, len, PermBit::Read)?; }
        buffers.push((buf, len));
    }
    let mut total = 0;
    for (buf, len) in buffers {
        let outcome = if writing { write(emu, fd, buf, len, None)? } else { read(emu, fd, buf, len, None)? };
        match outcome {
            Outcome::Value(done) if done >= 0 => {
                total += done;
                if (done as u64) < len { break; }
            }
            // Report what earlier buffers achieved, if anything
            _ if total > 0 => break,
            outcome => return Ok(outcome),
        }
    }
    Ok(total.into())
}

fn poll(emu: &mut Emulator, entries: u64, count: u64, deadline: Option<u64>, mask: u64) -> SysResult {
    const POLLIN: u16 = 1;
    const POLLOUT: u16 = 4;
    const POLLHUP: u16 = 16;
    const POLLNVAL: u16 = 32;
    if count > 1024 { return Ok((-EINVAL).into()); }
    let mut ready = 0;
    let mut pipe = None;
    for i in 0..count {
        let entry = entries + 8 * i;
        let fd = emu.read_uint(entry, 4)? as i32;
        let events = emu.read_uint(entry + 4, 2)? as u16;
        let state = match emu.files.get(fd) {
            _ if fd < 0 => 0,
            Err(_) => POLLNVAL,
            Ok(file) if file.r#type == FileType::PipeReader => {
                pipe = Some(file.node);
                let data = if emu.files.node(file.node).data.is_empty() { 0 } else { POLLIN };
                data | if emu.files.pipe_has(file.node, FileType::PipeWriter) { 0 } else { POLLHUP }
            }
            Ok(file) => if file.flags & O_ACCMODE == 0 { POLLIN } else { POLLIN | POLLOUT },
        };
        let state = state & (events | POLLHUP | POLLNVAL);
        emu.write_fields(entry + 6, &[(2, state as u64)])?;
        ready += (state != 0) as i64;
    }
    if ready > 0 || deadline.is_some_and(|at| at <= emu.now()) { return Ok(ready.into()); }
    if let (Some(node), None) = (pipe, deadline) { return Ok(Outcome::Retry(Wait::Pipe { node })); }
    if mask != 0 {
        let mask = emu.read_mask(mask)?;
        emu.replace_mask(mask);
    }
    Ok(Outcome::Wait(Wait::Sleep, deadline))
}

// Write a struct stat, or struct stat64 on 32-bit architectures
fn write_stat(emu: &mut Emulator, buf: u64, status: Status) -> SysResult {
    let Status { device, inode, mode, size } = status;
    let (mode, blocks, block_size, time) = (mode as u64, size.div_ceil(512), PAGE_SIZE as u64, EPOCH);
    let fields: Vec<(usize, u64)> = match emu.arch {
        Arch::X86_64 => vec![
            (8, device), (8, inode), (8, 1), (4, mode), (4, 1000), (4, 1000), (4, 0), (8, 0), (8, size),
            (8, block_size), (8, blocks), (8, time), (8, 0), (8, time), (8, 0), (8, time), (8, 0), (8, 0), (8, 0), (8, 0),
        ],
        Arch::I386 | Arch::Arm => {
            // ARM aligns 64-bit fields, and x86 does not
            let pad = if emu.arch == Arch::Arm { 4 } else { 0 };
            vec![
                (8, device), (4, 0), (4, inode), (4, mode), (4, 1), (4, 1000), (4, 1000), (8, 0), (4, 0), (pad, 0),
                (8, size), (4, block_size), (pad, 0), (8, blocks), (4, time), (4, 0), (4, time), (4, 0), (4, time),
                (4, 0), (8, inode),
            ]
        }
        Arch::Mips { .. } => vec![
            (4, device), (8, 0), (4, 0), (8, inode), (4, mode), (4, 1), (4, 1000), (4, 1000), (4, 0), (8, 0), (4, 0),
            (8, size), (4, time), (4, 0), (4, time), (4, 0), (4, time), (4, 0), (4, block_size), (4, 0), (8, blocks),
        ],
        _ => vec![
            (8, device), (8, inode), (4, mode), (4, 1), (4, 1000), (4, 1000), (8, 0), (8, 0), (8, size), (4, block_size),
            (4, 0), (8, blocks), (8, time), (8, 0), (8, time), (8, 0), (8, time), (8, 0), (8, 0),
        ],
    };
    emu.write_fields(buf, &fields)?;
    Ok(0.into())
}

// Write a struct statx, which looks the same on every architecture
fn write_statx(emu: &mut Emulator, buf: u64, status: Status) -> SysResult {
    const BASIC_STATS: u64 = 0x7FF;
    let Status { device, inode, mode, size } = status;
    let mut fields = vec![
        (4, BASIC_STATS), (4, PAGE_SIZE as u64), (8, 0), (4, 1), (4, 1000), (4, 1000), (2, mode as u64), (2, 0),
        (8, inode), (8, size), (8, size.div_ceil(512)), (8, 0),
    ];
    // Access, creation, change and modification times
    for time in [EPOCH, 0, EPOCH, EPOCH] { fields.extend([(8, time), (4, 0), (4, 0)]); }
    fields.extend([(4, 0), (4, 0), (4, 0), (4, device)]);
    fields.extend([(8, 0); 14]);
    emu.write_fields(buf, &fields)?;
    Ok(0.into())
}

#[allow(clippy::too_many_arguments)]
fn futex(emu: &mut Emulator, addr: u64, op: u64, val: u64, fourth: u64, second: u64, bitset: u64, wide: bool) -> SysResult {
    const REALTIME: u64 = 0x100;
    const PRIVATE: u64 = 0x80;
    let command = op & !(REALTIME | PRIVATE);
    if addr % 4 != 0 { return Ok((-EINVAL).into()); }
    let current = |emu: &Emulator| emu.read_uint(addr, 4).map(|val| val as u32);
    Ok(match command {
        /* FUTEX_WAIT, FUTEX_WAIT_BITSET */ 0 | 9 => {
            if current(emu)? != val as u32 { return Ok((-EAGAIN).into()); }
            // Only the bitset form takes an absolute time
            let clock = (command == 9).then_some(if op & REALTIME != 0 { 0 } else { 1 });
            let bitset = if command == 9 { bitset as u32 } else { !0 };
            if bitset == 0 { return Ok((-EINVAL).into()); }
            Outcome::Wait(Wait::Futex { addr, bitset }, emu.read_deadline(fourth, clock, wide)?)
        }
        /* FUTEX_WAKE, FUTEX_WAKE_BITSET */ 1 | 10 => {
            emu.futex_wake(addr, val, if command == 10 { bitset as u32 } else { !0 }).into()
        }
        /* FUTEX_REQUEUE, FUTEX_CMP_REQUEUE */ 3 | 4 => {
            if command == 4 && current(emu)? != bitset as u32 { return Ok((-EAGAIN).into()); }
            let woken = emu.futex_wake(addr, val, !0);
            let moved = emu.futex_requeue(addr, second, fourth);
            (woken + if command == 4 { moved } else { 0 }).into()
        }
        /* FUTEX_WAKE_OP */ 5 => {
            let old = emu.read_uint(second, 4)? as i32;
            let code = bitset as u32;
            let sext12 = |v: u32| (v << 20) as i32 >> 20;
            let (mut operand, compared) = (sext12(code >> 12 & 0xfff), sext12(code & 0xfff));
            if code >> 31 != 0 { operand = 1 << (operand & 31); }
            let new = match code >> 28 & 7 {
                0 => operand,
                1 => old.wrapping_add(operand),
                2 => old | operand,
                3 => old & !operand,
                4 => old ^ operand,
                _ => return Ok((-ENOSYS).into()),
            };
            emu.write_fields(second, &[(4, new as u32 as u64)])?;
            let also = match code >> 24 & 0xf {
                0 => old == compared,
                1 => old != compared,
                2 => old < compared,
                3 => old <= compared,
                4 => old > compared,
                5 => old >= compared,
                _ => return Ok((-ENOSYS).into()),
            };
            let mut woken = emu.futex_wake(addr, val, !0);
            if also { woken += emu.futex_wake(second, fourth, !0); }
            woken.into()
        }
        // Priority inheritance matters only to real schedulers
        _ => (-ENOSYS).into(),
    })
}

fn clone(emu: &mut Emulator, flags: u64, stack: u64, parent_tid: u64, tls: u64, child_tid: u64) -> SysResult {
    const CLONE_VM: u64 = 0x100;
    const CLONE_THREAD: u64 = 0x10000;
    const CLONE_SETTLS: u64 = 0x80000;
    const CLONE_PARENT_SETTID: u64 = 0x100000;
    const CLONE_CHILD_CLEARTID: u64 = 0x200000;
    const CLONE_CHILD_SETTID: u64 = 0x1000000;
    const MAX_THREADS: usize = 1024;

    if flags & (CLONE_VM | CLONE_THREAD) != CLONE_VM | CLONE_THREAD {
        if emu.echo { eprintln!("nightcrawler: the guest cannot create another process"); }
        return Ok((-ENOSYS).into());
    }
    if emu.process.threads.len() >= MAX_THREADS { return Ok((-EAGAIN).into()); }
    // Check both pointers first, so that a fault leaves no thread behind
    if flags & CLONE_PARENT_SETTID != 0 { emu.check_buffer(parent_tid, 4, PermBit::Write)?; }
    if flags & CLONE_CHILD_SETTID != 0 { emu.check_buffer(child_tid, 4, PermBit::Write)?; }
    // i386 passes a segment descriptor, whose second field is the address
    let tls = if flags & CLONE_SETTLS != 0 && emu.arch == Arch::I386 { emu.read_uint(tls + 4, 4)? } else { tls };
    let clear = if flags & CLONE_CHILD_CLEARTID != 0 { child_tid } else { 0 };
    let tid = emu.spawn(stack, (flags & CLONE_SETTLS != 0).then_some(tls), clear);
    for (flag, at) in [(CLONE_PARENT_SETTID, parent_tid), (CLONE_CHILD_SETTID, child_tid)] {
        if flags & flag != 0 { emu.write_fields(at, &[(4, tid as u64)])?; }
    }
    Ok((tid as i64).into())
}

fn timer(emu: &mut Emulator, set: bool, which: u64, second: u64, third: u64) -> SysResult {
    if which > 2 { return Ok((-EINVAL).into()); }
    let micros = |nanos: u64| [nanos / NANOSECOND, nanos % NANOSECOND / 1000];
    let new = if set && second != 0 {
        let mut words = [0u64; 4];
        for (i, word) in words.iter_mut().enumerate() { *word = emu.read_word(second, i)?; }
        let nanos = |s: u64, us: u64| s.saturating_mul(NANOSECOND).saturating_add(us.saturating_mul(1000));
        Some((nanos(words[2], words[3]), nanos(words[0], words[1])))
    } else {
        None
    };
    let (left, interval) = emu.process.timers[which as usize]
        .map_or((0, 0), |(at, interval)| (at.saturating_sub(emu.now()), interval));
    let out = if set { third } else { second };
    if out != 0 { emu.write_words(out, &[micros(interval), micros(left)].concat())?; }
    if set {
        emu.process.timers[which as usize] = new.filter(|&(first, _)| first > 0)
            .map(|(first, interval)| (emu.now().saturating_add(first), interval));
        emu.plan_next_event();
    }
    Ok(0.into())
}

fn sigaction(emu: &mut Emulator, signal: u64, new: u64, old: u64) -> SysResult {
    if !(1..=64).contains(&signal) { return Ok((-EINVAL).into()); }
    let word = emu.arch.word() as u64;
    let (mips, restorer) = (emu.arch.is_mips(), !emu.arch.is_riscv());
    // MIPS puts the flags first. All but RISC-V name a function that returns from
    // the handler, which the trampoline makes redundant.
    let mask_at = if mips { (4 + word).next_multiple_of(word) } else { (2 + restorer as u64) * word };
    let action = if new != 0 {
        let mask = emu.read_mask(new + mask_at)?;
        Some(if mips {
            Action { handler: emu.read_word(new, 1)?, flags: emu.read_uint(new, 4)?, mask }
        } else {
            Action { handler: emu.read_word(new, 0)?, flags: emu.read_word(new, 1)?, mask }
        })
    } else {
        None
    };
    let current = *emu.process.action(signal as usize);
    if old != 0 {
        let word = word as usize;
        emu.write_fields(old, &if mips {
            vec![(4, current.flags), (word - 4, 0), (word, current.handler)]
        } else {
            vec![(word, current.handler), (word, current.flags)]
        })?;
        emu.write_mask(old + mask_at, current.mask)?;
    }
    if let Some(action) = action {
        // Nothing can catch SIGKILL or SIGSTOP
        if matches!(emu.arch.signal(signal as i32), 9 | 19) { return Ok((-EINVAL).into()); }
        *emu.process.action(signal as usize) = action;
    }
    Ok(0.into())
}

fn sigaltstack(emu: &mut Emulator, new: u64, old: u64) -> SysResult {
    const SS_DISABLE: u64 = 2;
    // MIPS swaps the last two fields
    let (flags_at, size_at) = if emu.arch.is_mips() { (2, 1) } else { (1, 2) };
    let word = emu.arch.word();
    let stack = if new != 0 {
        let flags = emu.read_uint(new + (flags_at * word) as u64, 4)?;
        Some((flags & SS_DISABLE == 0).then_some((emu.read_word(new, 0)?, emu.read_word(new, size_at)?)))
    } else {
        None
    };
    if old != 0 {
        let current = emu.process.thread().alt_stack;
        emu.write_stack_info(old, current)?;
    }
    if let Some(stack) = stack { emu.process.thread().alt_stack = stack; }
    Ok(0.into())
}

impl Emulator {
    // Write a stack_t
    pub fn write_stack_info(&mut self, addr: u64, stack: Option<(u64, u64)>) -> Result<(), EmuExit> {
        let (base, size) = stack.unwrap_or((0, 0));
        let word = self.arch.word();
        let flags = [(4, if stack.is_none() { 2 } else { 0 }), (word - 4, 0)];
        let fields = if self.arch.is_mips() {
            [(word, base), (word, size), flags[0], flags[1]]
        } else {
            [(word, base), flags[0], flags[1], (word, size)]
        };
        self.write_fields(addr, &fields)
    }
}

// Move the program break. Failure leaves it in place, as on Linux.
fn brk(emu: &mut Emulator, target: usize) -> SysResult {
    let old = emu.brk.0;
    if !(emu.brk_region.start..=emu.brk_region.end).contains(&target) {
        return Ok((old as i64).into());
    }
    // The kernel hands out zeroed pages and calloc relies on that, so the heap
    // counts as initialized
    if target > old {
        emu.memory.map(VirtAddr(old), target - old, &[], protection(0b11))?;
    } else {
        emu.memory.set_perms(VirtAddr(target), old - target, Perm(0))?;
    }
    emu.brk = VirtAddr(target);
    Ok((target as i64).into())
}

// Convert PROT_* bits
fn protection(prot: u64) -> Perm {
    let mut perm = 0;
    if prot & 1 != 0 { perm |= PermBit::Read as u8; }
    if prot & 2 != 0 { perm |= PermBit::Write as u8; }
    if prot & 4 != 0 { perm |= PermBit::Execute as u8; }
    Perm(perm)
}

fn mmap(emu: &mut Emulator, addr: usize, len: usize, prot: u64, flags: u64, fd: i32, offset: usize) -> SysResult {
    const MAP_SHARED: u64 = 0x1;
    const MAP_FIXED: u64 = 0x10;
    const MAP_ANONYMOUS: u64 = 0x20;
    const MAP_FIXED_NOREPLACE: u64 = 0x100000;
    const PROT_WRITE: u64 = 2;
    const PROT_EXEC: u64 = 4;

    if len == 0 || offset % PAGE_SIZE != 0 { return Ok((-EINVAL).into()); }
    if len > emu.memory.alloc_end { return Ok((-ENOMEM).into()); }
    let size = page_align(len);
    if size > emu.memory.alloc_end { return Ok((-ENOMEM).into()); }
    let file = if flags & MAP_ANONYMOUS != 0 {
        None
    } else {
        match emu.files.get(fd) {
            Ok(file) if file.r#type == FileType::Disk => {
                // Writes through a mapping would never reach the file
                if flags & MAP_SHARED != 0 && prot & PROT_WRITE != 0 { return Ok((-ENODEV).into()); }
                Some(emu.files.node(file.node).clone())
            }
            Ok(_) => return Ok((-EACCES).into()),
            Err(e) => return Ok((-e).into()),
        }
    };

    let fixed = flags & (MAP_FIXED | MAP_FIXED_NOREPLACE) != 0;
    let base = if fixed {
        if addr % PAGE_SIZE != 0 || addr == 0 {
            return Ok((-EINVAL).into());
        }
        let max_addr = if emu.arch.word() == 8 { MAX_FAR_ADDR } else { 1usize << 32 };
        if addr.checked_add(size).is_none_or(|end| end > max_addr) {
            return Ok((-ENOMEM).into());
        }
        match emu.memory.reach(VirtAddr(addr), size) {
            Ok(()) => VirtAddr(addr),
            Err(MmuError::OutOfMemory(_) | MmuError::AddressOverflow(..)) => return Ok((-ENOMEM).into()),
            Err(e) => return Err(e.into()),
        }
    } else {
        match emu.memory.reserve_pages(size) {
            Ok(base) => base,
            Err(MmuError::OutOfMemory(_) | MmuError::AddressOverflow(..)) => return Ok((-ENOMEM).into()),
            Err(e) => return Err(e.into()),
        }
    };
    let data = file.as_ref().and_then(|file| file.data.get(offset..)).unwrap_or(&[]);
    emu.memory.map(base, size, data, protection(prot))?;
    if let (Some(file), true) = (&file, prot & PROT_EXEC != 0) {
        emu.add_image(base.0, size, offset, &file.path);
        // This may be the C library
        let symbols = if emu.check_heap { heap_symbols(&file.data) } else { Vec::new() };
        for symbol in symbols {
            if (offset..offset + size).contains(&symbol.offset) {
                emu.hook_heap_call(base.0 + symbol.offset - offset, symbol.call);
            }
        }
    }
    Ok((base.0 as i64).into())
}
