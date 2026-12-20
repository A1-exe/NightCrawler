// Linux system calls.
//
// Guests see the host's files but never change them (see files.rs). Time and
// randomness derive from the instruction count, which makes every run of the
// same input identical.

use std::io::{Read, Write};

use crate::emu::{EmuExit, Emulator, Register};
use crate::files::*;
use crate::heap::heap_symbols;
use crate::mmu::{page_align, MmuError, Perm, PermBit, VirtAddr, PAGE_SIZE};
use crate::threads::{signal_info, Action, Wait, EPOCH, NANOSECOND, PID};
use nightcrawler::Rng;

// Whether the guest is about to read the input that the fuzzer supplies
pub fn reads_fuzz_input(emu: &Emulator) -> bool {
    /* read, readv, pread64 */ matches!(emu.reg(Register::A7), 63 | 65 | 67)
        && emu.files.get(emu.reg(Register::A0) as i32).is_ok_and(|file| file.r#type == FileType::FuzzInput)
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
    let skip = |emu: &mut Emulator| emu.set_reg(Register::Pc, emu.reg(Register::Pc).wrapping_add(4));
    match dispatch(emu)? {
        Outcome::Value(result) => {
            emu.set_result(result as u64);
            skip(emu);
        }
        Outcome::Wait(wait, deadline) => {
            emu.set_result(0);
            skip(emu);
            emu.block(wait, deadline)?;
        }
        Outcome::Retry(wait) => emu.block(wait, None)?,
        Outcome::Replaced => {}
    }
    emu.deliver_signal()
}

fn dispatch(emu: &mut Emulator) -> SysResult {
    let syscall = emu.reg(Register::A7);
    let [a0, a1, a2, a3, a4, a5] = [
        Register::A0, Register::A1, Register::A2, Register::A3, Register::A4, Register::A5,
    ].map(|r| emu.reg(r));
    let fd = a0 as i32;

    // Undefined values must not reach the kernel
    emu.require_syscall_number()?;
    emu.require_arguments(match syscall {
        /* close, exit, exit_group, brk */ 57 | 93 | 94 | 214 => 1,
        /* munmap */ 215 => 2,
        /* openat, lseek, read, write, readv, writev, mprotect */ 56 | 62..=66 | 226 => 3,
        /* pread64, pwrite64 */ 67 | 68 => 4,
        /* mmap */ 222 => 6,
        _ => 0,
    })?;

    Ok(match syscall {
        /* getcwd */ 17 => getcwd(emu, a0, a1)?,
        /* dup */ 23 => emu.files.duplicate(fd, 0).into(),
        /* dup3 */ 24 => emu.files.duplicate_to(fd, a1 as i32).into(),
        /* fcntl */ 25 => fcntl(emu, fd, a1, a2).into(),
        /* ioctl */ 29 => (-ENOTTY).into(),
        /* mkdirat */ 34 => {
            let path = emu.read_path(fd, a1)?;
            path.and_then(|path| emu.files.make_directory(&path, a2 as u32)).into()
        }
        /* unlinkat */ 35 => {
            const AT_REMOVEDIR: u64 = 0x200;
            let path = emu.read_path(fd, a1)?;
            path.and_then(|path| emu.files.remove(&path, a2 & AT_REMOVEDIR != 0)).into()
        }
        /* ftruncate */ 46 => writable_node(emu, fd)
            .and_then(|node| if (a1 as i64) < 0 { Err(EINVAL) } else { emu.files.resize(node, a1 as usize) }).into(),
        /* faccessat, faccessat2 */ 48 | 439 => {
            let path = emu.read_path(fd, a1)?;
            path.and_then(|path| if emu.files.exists(&path) { Ok(0) } else { Err(ENOENT) }).into()
        }
        /* chdir */ 49 => {
            let path = emu.read_string(a0)?;
            emu.change_directory(&path).into()
        }
        /* fchmod */ 52 => emu.files.get(fd).map(|file| *file).and_then(|file| {
            if file.r#type != FileType::Disk { return Err(EINVAL); }
            emu.files.change_mode(file.node, a1 as u32);
            Ok(0)
        }).into(),
        /* fchmodat */ 53 => {
            let path = emu.read_path(fd, a1)?;
            path.and_then(|path| emu.files.find(&path)).map(|node| {
                emu.files.change_mode(node, a2 as u32);
                0
            }).into()
        }
        /* openat */ 56 => {
            let name = emu.read_string(a1)?;
            let special = proc_file(emu, &name);
            match special {
                Some(contents) => emu.files.open_virtual(contents).into(),
                None => emu.resolve(fd, &name).and_then(|path| emu.files.open(&path, a2 as u32, a3 as u32)).into(),
            }
        }
        /* close */ 57 => match emu.files.close(fd) {
            Ok(pipe) => {
                // Readers of a pipe without writers must see the end of it
                if let Some(node) = pipe { emu.wake_pipe(node); }
                0.into()
            }
            Err(e) => (-e).into(),
        },
        /* pipe2 */ 59 => match emu.files.pipe(a1 as u32) {
            Ok((reader, writer)) => {
                let pair = (reader as u64) | (writer as u64) << 32;
                emu.memory.write_from(VirtAddr(a0 as usize), &pair.to_le_bytes())?;
                0.into()
            }
            Err(e) => (-e).into(),
        },
        /* getdents64 */ 61 => {
            emu.check_buffer(a1, a2, PermBit::Write)?;
            match emu.files.directory_entries(fd, a2 as usize) {
                Ok(entries) => {
                    emu.memory.write_from(VirtAddr(a1 as usize), &entries)?;
                    (entries.len() as i64).into()
                }
                Err(e) => (-e).into(),
            }
        }
        /* lseek */ 62 => lseek(emu, fd, a1 as i64, a2).into(),
        /* read */ 63 => read(emu, fd, a1, a2, None)?,
        /* write */ 64 => write(emu, fd, a1, a2, None)?,
        /* readv, writev */ 65 | 66 => vectored(emu, syscall == 66, fd, a1, a2)?,
        /* pread64 */ 67 => read(emu, fd, a1, a2, Some(a3 as usize))?,
        /* pwrite64 */ 68 => write(emu, fd, a1, a2, Some(a3 as usize))?,
        /* pselect6 */ 72 => {
            // Files never block. The result counts every descriptor as ready.
            let words = (a0 as usize).div_ceil(64);
            let mut ready = 0;
            for set in [a1, a2, a3] {
                for i in 0..words {
                    if set != 0 && i < 16 { ready += emu.memory.read::<u64>(VirtAddr(set as usize + 8 * i))?.count_ones() as i64; }
                }
            }
            if ready > 0 { ready.into() } else {
                Outcome::Wait(Wait::Sleep, emu.read_deadline(a4, None)?)
            }
        }
        /* ppoll */ 73 => poll(emu, a0, a1, a2, a3)?,
        /* readlinkat */ 78 => {
            if emu.read_string(a1)? == "/proc/self/exe" {
                let target = emu.program.clone().into_bytes();
                let len = target.len().min(a3 as usize);
                emu.memory.write_from(VirtAddr(a2 as usize), &target[..len])?;
                (len as i64).into()
            } else {
                (-EINVAL).into()
            }
        }
        /* newfstatat */ 79 => {
            let path = emu.read_string(a1)?;
            let status = if path.is_empty() {
                emu.files.stat_open(fd)
            } else {
                emu.resolve(fd, &path).and_then(|path| emu.files.stat(&path))
            };
            write_stat(emu, a2, status)?
        }
        /* fstat */ 80 => {
            let status = emu.files.stat_open(fd);
            write_stat(emu, a1, status)?
        }
        /* fsync, fdatasync */ 82 | 83 => emu.files.get(fd).map(|_| 0).into(),
        /* utimensat: files carry no times */ 88 => 0.into(),
        /* exit */ 93 => {
            emu.exit_thread(a0 as i32)?;
            Outcome::Replaced
        }
        /* exit_group */ 94 => return Err(EmuExit::Exit(a0 as i32)),
        /* set_tid_address */ 96 => {
            emu.process.thread().clear_tid = a0;
            (emu.process.thread().tid as i64).into()
        }
        /* futex */ 98 => futex(emu, a0, a1, a2, a3, a4, a5)?,
        /* set_robust_list */ 99 => 0.into(),
        /* nanosleep, clock_nanosleep */ 101 | 115 => {
            let (clock, request) = if syscall == 101 { (None, a0) } else { ((a1 & 1 != 0).then_some(a0), a2) };
            Outcome::Wait(Wait::Sleep, emu.read_deadline(request, clock)?)
        }
        /* getitimer, setitimer */ 102 | 103 => timer(emu, syscall == 103, a0, a1, a2)?,
        /* clock_gettime */ 113 => {
            let time = emu.now() + Emulator::clock_base(a0);
            if a1 != 0 { emu.write_words(a1, &[time / NANOSECOND, time % NANOSECOND])?; }
            0.into()
        }
        /* clock_getres */ 114 => {
            if a1 != 0 { emu.write_words(a1, &[0, 1])?; }
            0.into()
        }
        /* sched_setaffinity */ 122 => 0.into(),
        /* sched_getaffinity */ 123 => {
            if a1 < 8 { (-EINVAL).into() } else {
                emu.write_words(a2, &[1])?;
                8.into()
            }
        }
        /* sched_yield */ 124 => {
            emu.set_result(0);
            emu.set_reg(Register::Pc, emu.reg(Register::Pc).wrapping_add(4));
            emu.yield_turn()?;
            Outcome::Replaced
        }
        /* kill */ 129 => match a0 as i32 {
            PID | 0 | -1 => emu.kill(None, a1 as i64)?.into(),
            _ => (-ESRCH).into(),
        },
        /* tkill */ 130 => emu.kill(Some(a0 as i32), a1 as i64)?.into(),
        /* tgkill */ 131 => emu.kill(Some(a1 as i32), a2 as i64)?.into(),
        /* sigaltstack */ 132 => sigaltstack(emu, a0, a1)?,
        /* rt_sigsuspend */ 133 => {
            let mask = emu.memory.read::<u64>(VirtAddr(a0 as usize))?;
            emu.replace_mask(mask);
            Outcome::Wait(Wait::Sleep, None)
        }
        /* rt_sigaction */ 134 => sigaction(emu, a0, a1, a2)?,
        /* rt_sigprocmask */ 135 => {
            let new = if a1 != 0 { Some(emu.memory.read::<u64>(VirtAddr(a1 as usize))?) } else { None };
            let old = emu.process.thread().mask;
            if a2 != 0 { emu.write_words(a2, &[old])?; }
            if let Some(new) = new {
                emu.process.thread().mask = match a0 {
                    /* SIG_BLOCK */ 0 => old | new,
                    /* SIG_UNBLOCK */ 1 => old & !new,
                    /* SIG_SETMASK */ 2 => new,
                    _ => return Ok((-EINVAL).into()),
                };
            }
            0.into()
        }
        /* rt_sigpending */ 136 => {
            let pending = emu.process.thread().pending | emu.process.shared_pending();
            emu.write_words(a0, &[pending])?;
            0.into()
        }
        /* rt_sigtimedwait */ 137 => {
            let set = emu.memory.read::<u64>(VirtAddr(a0 as usize))?;
            if a1 != 0 { emu.check_buffer(a1, 128, PermBit::Write)?; }
            match emu.take_signal(set) {
                Some(signal) => {
                    if a1 != 0 { emu.memory.write_from(VirtAddr(a1 as usize), &signal_info(signal))?; }
                    (signal as i64).into()
                }
                None => Outcome::Wait(Wait::Signal { set, info: a1 }, emu.read_deadline(a2, None)?),
            }
        }
        /* rt_sigreturn */ 139 => {
            emu.leave_handler()?;
            Outcome::Replaced
        }
        /* times */ 153 => {
            if a0 != 0 { emu.write_words(a0, &[emu.instret / 10_000_000, 0, 0, 0])?; }
            ((emu.now() / 10_000_000) as i64).into()
        }
        /* getpgid, getsid, getpid */ 155 | 156 | 172 => (PID as i64).into(),
        /* uname */ 160 => {
            let mut buf = [0u8; 6 * 65];
            for (field, text) in buf.chunks_mut(65).zip(["Linux", "nightcrawler", "6.12.0", "#1", "riscv64", ""]) {
                field[..text.len()].copy_from_slice(text.as_bytes());
            }
            emu.memory.write_from(VirtAddr(a0 as usize), &buf)?;
            0.into()
        }
        /* getrusage */ 165 => {
            emu.write_words(a1, &[0; 18])?;
            0.into()
        }
        /* umask */ 166 => 0o022.into(),
        /* gettimeofday */ 169 => {
            let micros = emu.now() / 1000;
            if a0 != 0 { emu.write_words(a0, &[EPOCH + micros / 1_000_000, micros % 1_000_000])?; }
            0.into()
        }
        /* getppid */ 173 => 1.into(),
        /* getuid, geteuid, getgid, getegid */ 174..=177 => 1000.into(),
        /* gettid */ 178 => (emu.process.thread().tid as i64).into(),
        /* sysinfo */ 179 => {
            let mut info = [0u64; 14];
            info[0] = emu.now() / NANOSECOND; // uptime
            info[4] = emu.memory.len() as u64; // totalram
            info[5] = emu.memory.len() as u64 / 2; // freeram
            info[10] = 1; // procs
            info[13] = 1; // mem_unit
            emu.write_words(a0, &info)?;
            0.into()
        }
        /* brk */ 214 => brk(emu, a0 as usize)?,
        /* munmap */ 215 => {
            if a0 as usize % PAGE_SIZE != 0 || a1 == 0 { (-EINVAL).into() } else {
                emu.memory.unmap(VirtAddr(a0 as usize), page_align(a1 as usize)).map_or(-EINVAL, |_| 0).into()
            }
        }
        // glibc falls back to mmap, copy and munmap
        /* mremap */ 216 => (-ENOMEM).into(),
        /* clone */ 220 => clone(emu, a0, a1, a2, a3, a4)?,
        /* mmap */ 222 => mmap(emu, a0 as usize, a1 as usize, a2, a3, a4 as i32, a5 as usize)?,
        /* mprotect */ 226 => {
            if a0 as usize % PAGE_SIZE != 0 { (-EINVAL).into() } else {
                emu.memory.protect(VirtAddr(a0 as usize), page_align(a1 as usize), protection(a2))
                    .map_or(-ENOMEM, |_| 0).into()
            }
        }
        /* madvise */ 233 => match a2 {
            // The guest would expect MADV_DONTNEED and MADV_FREE to clear pages
            4 | 8 => (-EINVAL).into(),
            _ => 0.into(),
        },
        /* riscv_flush_icache */ 259 => 0.into(),
        /* prlimit64 */ 261 => {
            const RLIMIT_STACK: u64 = 3;
            let limit = if a1 == RLIMIT_STACK { crate::loader::STACK_SIZE as u64 } else { u64::MAX };
            if a3 != 0 { emu.write_words(a3, &[limit, u64::MAX])?; }
            0.into()
        }
        /* renameat2 */ 276 => {
            let (from, to) = (emu.read_path(fd, a1)?, emu.read_path(a2 as i32, a3)?);
            if a4 != 0 { return Ok((-EINVAL).into()); }
            from.and_then(|from| emu.files.rename(&from, &to?)).into()
        }
        /* getrandom */ 278 => {
            let bytes = random_bytes(emu, a1);
            emu.memory.write_from(VirtAddr(a0 as usize), &bytes)?;
            (bytes.len() as i64).into()
        }
        // glibc works without these: riscv_hwprobe, membarrier, rseq, statx and
        // clone3
        258 | 283 | 291 | 293 | 435 => (-ENOSYS).into(),
        _ => {
            if emu.echo {
                eprintln!("nightcrawler: unsupported syscall {syscall} returns ENOSYS");
            }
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
                b => bytes.push(b),
            }
        }
    }

    // Read a path and find the host file that it names
    fn read_path(&self, directory: i32, addr: u64) -> Result<Result<String, i64>, EmuExit> {
        Ok(self.resolve(directory, &self.read_string(addr)?))
    }

    fn write_words(&mut self, addr: u64, words: &[u64]) -> Result<(), EmuExit> {
        let bytes: Vec<u8> = words.iter().flat_map(|w| w.to_le_bytes()).collect();
        Ok(self.memory.write_from(VirtAddr(addr as usize), &bytes)?)
    }

    // Report a bad buffer before the system call has any effect
    fn check_buffer(&self, addr: u64, size: u64, perm: PermBit) -> Result<(), EmuExit> {
        self.memory.peek(VirtAddr(addr as usize), size as usize, Perm(perm as u8))?;
        Ok(())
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
    let file = emu.files.get_mut(fd)?;
    match command {
        /* F_DUPFD, F_DUPFD_CLOEXEC */ 0 | 1030 => emu.files.duplicate(fd, arg as usize),
        /* F_GETFD, F_SETFD */ 1 | 2 => Ok(0),
        /* F_GETFL */ 3 => Ok(file.flags as i64),
        /* F_SETFL */ 4 => {
            let changeable = O_APPEND | O_NONBLOCK;
            file.flags = file.flags & !changeable | arg as u32 & changeable;
            Ok(0)
        }
        // One process holds every lock: F_GETLK, F_SETLK, F_SETLKW
        5..=7 => Ok(0),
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
                FileType::Zero => vec![0; count.min(emu.memory.len() as u64) as usize],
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
    let data = emu.memory.peek(VirtAddr(buf as usize), count as usize, Perm(PermBit::Read as u8))?;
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
        let entry = (iov as usize).wrapping_add(i as usize * 16);
        let buf = emu.memory.read::<u64>(VirtAddr(entry))?;
        let len = emu.memory.read::<u64>(VirtAddr(entry.wrapping_add(8)))?;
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

fn poll(emu: &mut Emulator, entries: u64, count: u64, timeout: u64, mask: u64) -> SysResult {
    const POLLIN: u16 = 1;
    const POLLOUT: u16 = 4;
    const POLLHUP: u16 = 16;
    const POLLNVAL: u16 = 32;
    if count > 1024 { return Ok((-EINVAL).into()); }
    let deadline = emu.read_deadline(timeout, None)?;
    let mut ready = 0;
    let mut pipe = None;
    for i in 0..count {
        let entry = (entries + 8 * i) as usize;
        let fd = emu.memory.read::<i32>(VirtAddr(entry))?;
        let events = emu.memory.read::<u16>(VirtAddr(entry + 4))?;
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
        emu.memory.write_from(VirtAddr(entry + 6), &state.to_le_bytes())?;
        ready += (state != 0) as i64;
    }
    if ready > 0 || deadline.is_some_and(|at| at <= emu.now()) { return Ok(ready.into()); }
    if let (Some(node), None) = (pipe, deadline) { return Ok(Outcome::Retry(Wait::Pipe { node })); }
    if mask != 0 {
        let mask = emu.memory.read::<u64>(VirtAddr(mask as usize))?;
        emu.replace_mask(mask);
    }
    Ok(Outcome::Wait(Wait::Sleep, deadline))
}

// Write a struct stat as 64-bit RISC-V lays it out
fn write_stat(emu: &mut Emulator, buf: u64, status: Result<Status, i64>) -> SysResult {
    let Status { device, inode, mode, size } = match status {
        Ok(status) => status,
        Err(e) => return Ok((-e).into()),
    };
    let words = [
        device,
        inode,
        mode as u64 | 1 << 32,           // st_mode, st_nlink
        1000 | 1000 << 32,               // st_uid, st_gid
        0,                               // st_rdev
        0,                               // padding
        size,
        PAGE_SIZE as u64,                // st_blksize, padding
        size.div_ceil(512),              // st_blocks
        EPOCH, 0, EPOCH, 0, EPOCH, 0, 0, // access, modification and change times
    ];
    emu.write_words(buf, &words)?;
    Ok(0.into())
}

fn futex(emu: &mut Emulator, addr: u64, op: u64, val: u64, fourth: u64, second: u64, bitset: u64) -> SysResult {
    const REALTIME: u64 = 0x100;
    const PRIVATE: u64 = 0x80;
    let command = op & !(REALTIME | PRIVATE);
    if addr % 4 != 0 { return Ok((-EINVAL).into()); }
    let current = |emu: &Emulator| emu.memory.read::<u32>(VirtAddr(addr as usize));
    Ok(match command {
        /* FUTEX_WAIT, FUTEX_WAIT_BITSET */ 0 | 9 => {
            if current(emu)? != val as u32 { return Ok((-EAGAIN).into()); }
            // Only the bitset form takes an absolute time
            let clock = (command == 9).then_some(if op & REALTIME != 0 { 0 } else { 1 });
            let bitset = if command == 9 { bitset as u32 } else { !0 };
            if bitset == 0 { return Ok((-EINVAL).into()); }
            Outcome::Wait(Wait::Futex { addr, bitset }, emu.read_deadline(fourth, clock)?)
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
            let old = emu.memory.read::<i32>(VirtAddr(second as usize))?;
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
            emu.memory.write(VirtAddr(second as usize), new)?;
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
    let clear = if flags & CLONE_CHILD_CLEARTID != 0 { child_tid } else { 0 };
    let tid = emu.spawn(stack, (flags & CLONE_SETTLS != 0).then_some(tls), clear);
    for (flag, at) in [(CLONE_PARENT_SETTID, parent_tid), (CLONE_CHILD_SETTID, child_tid)] {
        if flags & flag != 0 { emu.memory.write_from(VirtAddr(at as usize), &tid.to_le_bytes())?; }
    }
    Ok((tid as i64).into())
}

fn timer(emu: &mut Emulator, set: bool, which: u64, second: u64, third: u64) -> SysResult {
    if which > 2 { return Ok((-EINVAL).into()); }
    let micros = |nanos: u64| [nanos / NANOSECOND, nanos % NANOSECOND / 1000];
    let new = if set && second != 0 {
        let mut words = [0u64; 4];
        for (i, word) in words.iter_mut().enumerate() { *word = emu.memory.read(VirtAddr(second as usize + 8 * i))?; }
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
    let action = if new != 0 {
        let word = |i: usize| emu.memory.read::<u64>(VirtAddr(new as usize + 8 * i));
        Some(Action { handler: word(0)?, flags: word(1)?, mask: word(2)? })
    } else {
        None
    };
    let current = *emu.process.action(signal as usize);
    if old != 0 { emu.write_words(old, &[current.handler, current.flags, current.mask])?; }
    if let Some(action) = action {
        // Nothing can catch SIGKILL or SIGSTOP
        if matches!(signal, 9 | 19) { return Ok((-EINVAL).into()); }
        *emu.process.action(signal as usize) = action;
    }
    Ok(0.into())
}

fn sigaltstack(emu: &mut Emulator, new: u64, old: u64) -> SysResult {
    const SS_DISABLE: u64 = 2;
    let stack = if new != 0 {
        let word = |i: usize| emu.memory.read::<u64>(VirtAddr(new as usize + 8 * i));
        let (base, flags, size) = (word(0)?, word(1)? as u32 as u64, word(2)?);
        Some((flags & SS_DISABLE == 0).then_some((base, size)))
    } else {
        None
    };
    if old != 0 {
        let (base, size) = emu.process.thread().alt_stack.unwrap_or((0, 0));
        let flags = if emu.process.thread().alt_stack.is_none() { SS_DISABLE } else { 0 };
        emu.write_words(old, &[base, flags, size])?;
    }
    if let Some(stack) = stack { emu.process.thread().alt_stack = stack; }
    Ok(0.into())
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
    if len > emu.memory.len() { return Ok((-ENOMEM).into()); }
    let size = page_align(len);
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
        if addr % PAGE_SIZE != 0 || addr == 0 || addr.checked_add(size).map_or(true, |end| end > emu.memory.len()) {
            return Ok((-EINVAL).into());
        }
        VirtAddr(addr)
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
                emu.hook_heap_call(base.0 + symbol.offset - offset, symbol.call)?;
            }
        }
    }
    Ok((base.0 as i64).into())
}
