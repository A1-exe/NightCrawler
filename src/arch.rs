// What the rest of the emulator needs to know about each guest architecture:
// word size, byte order, and the registers that calling conventions use

use elf::abi::{EM_386, EM_AARCH64, EM_ARM, EM_MIPS, EM_RISCV, EM_X86_64};
use elf::file::{Class, FileHeader};
use elf::endian::AnyEndian;

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Arch {
    Riscv64,
    Riscv32,
    X86_64,
    I386,
    Aarch64,
    Arm,
    Mips { abi: MipsAbi, big: bool },
}

// o32 uses 32-bit registers. n32 and n64 share 64-bit registers and differ in
// the size of a pointer.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum MipsAbi { O32, N32, N64 }

// Register slots that system calls and function calls use
pub struct Abi {
    // Name that uname reports
    pub machine: &'static str,
    pub stack_pointer: usize,
    pub syscall_number: usize,
    pub syscall_args: &'static [usize],
    // Result of system calls and function calls
    pub result: usize,
    // Arguments of functions. The stack holds them if this is empty.
    pub call_args: &'static [usize],
    // Register with the return address. x86 keeps it on the stack.
    pub link: Option<usize>,
    // Register with the thread pointer
    pub thread_pointer: usize,
}

const RISCV: Abi = Abi {
    machine: "riscv64", stack_pointer: 2, syscall_number: 17, syscall_args: &[10, 11, 12, 13, 14, 15], result: 10,
    call_args: &[10, 11, 12], link: Some(1), thread_pointer: 4,
};
const RISCV32: Abi = Abi { machine: "riscv32", ..RISCV };
const X86_64: Abi = Abi {
    machine: "x86_64", stack_pointer: 4, syscall_number: 0, syscall_args: &[7, 6, 2, 10, 8, 9], result: 0,
    call_args: &[7, 6, 2], link: None, thread_pointer: crate::state::TLS,
};
const I386: Abi = Abi {
    machine: "i686", syscall_args: &[3, 1, 2, 6, 7, 5], call_args: &[], thread_pointer: crate::state::TLS2, ..X86_64
};
const AARCH64: Abi = Abi {
    machine: "aarch64", stack_pointer: 31, syscall_number: 8, syscall_args: &[0, 1, 2, 3, 4, 5], result: 0,
    call_args: &[0, 1, 2], link: Some(30), thread_pointer: crate::state::TLS,
};
const ARM: Abi = Abi { machine: "armv7l", stack_pointer: 13, syscall_number: 7, link: Some(14), ..AARCH64 };
const MIPS32: Abi = Abi {
    machine: "mips", stack_pointer: 29, syscall_number: 2, syscall_args: &[4, 5, 6, 7], result: 2,
    call_args: &[4, 5, 6], link: Some(31), thread_pointer: crate::state::TLS,
};
const MIPS64: Abi = Abi { machine: "mips64", syscall_args: &[4, 5, 6, 7, 8, 9], ..MIPS32 };

// Where a function finds one of its integer arguments
pub enum Argument {
    Register(usize),
    // Distance from the stack pointer at the first instruction
    Stack(u64),
}

const RISCV_NAMES: [&str; 32] = [
    "zero", "ra", "sp", "gp", "tp", "t0", "t1", "t2", "s0", "s1", "a0", "a1", "a2", "a3", "a4", "a5",
    "a6", "a7", "s2", "s3", "s4", "s5", "s6", "s7", "s8", "s9", "s10", "s11", "t3", "t4", "t5", "t6",
];
const X86_NAMES: [&str; 8] = ["ax", "cx", "dx", "bx", "sp", "bp", "si", "di"];
const MIPS_NAMES: [&str; 32] = [
    "zero", "at", "v0", "v1", "a0", "a1", "a2", "a3", "t0", "t1", "t2", "t3", "t4", "t5", "t6", "t7",
    "s0", "s1", "s2", "s3", "s4", "s5", "s6", "s7", "t8", "t9", "k0", "k1", "gp", "sp", "fp", "ra",
];

impl Arch {
    // Slot of a general register, by the names that debuggers use
    pub fn register(self, name: &str) -> Option<usize> {
        let numbered = |prefix: &str, count: usize| {
            name.strip_prefix(prefix)?.parse().ok().filter(|&n: &usize| n < count && name == format!("{prefix}{n}"))
        };
        match self {
            Arch::Riscv64 | Arch::Riscv32 => {
                if name == "fp" { return Some(8); }
                RISCV_NAMES.iter().position(|&n| n == name).or_else(|| numbered("x", 32))
            }
            Arch::X86_64 => {
                let old = name.strip_prefix('r').and_then(|name| X86_NAMES.iter().position(|&n| n == name));
                old.or_else(|| numbered("r", 16).filter(|&n| n >= 8))
            }
            Arch::I386 => name.strip_prefix('e').and_then(|name| X86_NAMES.iter().position(|&n| n == name)),
            Arch::Aarch64 => match name {
                "fp" => Some(29),
                "lr" => Some(30),
                "sp" => Some(31),
                _ => numbered("x", 31),
            },
            Arch::Arm => match name {
                "fp" => Some(11),
                "ip" => Some(12),
                "sp" => Some(13),
                "lr" => Some(14),
                _ => numbered("r", 15),
            },
            Arch::Mips { abi, .. } => {
                // The newer calling conventions call registers 8 to 11 a4 to a7,
                // and 12 to 15 t0 to t3
                let wide = abi != MipsAbi::O32;
                match numbered("a", 8).filter(|&n| wide && n >= 4) {
                    Some(n) => return Some(n + 4),
                    None if wide => if let Some(n) = numbered("t", 8) { return (n < 4).then_some(n + 12); },
                    None => {}
                }
                MIPS_NAMES.iter().position(|&n| n == name).or_else(|| numbered("r", 32))
            }
        }
    }

    // The name of the general register in a slot
    pub fn register_name(self, slot: usize) -> Option<String> {
        let names: Vec<&str> = match self {
            Arch::Riscv64 | Arch::Riscv32 => RISCV_NAMES.to_vec(),
            Arch::I386 | Arch::X86_64 if slot < 8 => {
                return Some(format!("{}{}", if self == Arch::I386 { 'e' } else { 'r' }, X86_NAMES[slot]));
            }
            Arch::X86_64 if slot < 16 => return Some(format!("r{slot}")),
            Arch::Aarch64 if slot < 31 => return Some(format!("x{slot}")),
            Arch::Aarch64 if slot == 31 => return Some("sp".to_string()),
            Arch::Arm if slot < 13 => return Some(format!("r{slot}")),
            Arch::Arm if slot < 15 => return Some(["sp", "lr"][slot - 13].to_string()),
            Arch::Mips { abi: MipsAbi::O32, .. } => MIPS_NAMES.to_vec(),
            Arch::Mips { .. } if (8..12).contains(&slot) => return Some(format!("a{}", slot - 4)),
            Arch::Mips { .. } if (12..16).contains(&slot) => return Some(format!("t{}", slot - 12)),
            Arch::Mips { .. } => MIPS_NAMES.to_vec(),
            _ => return None,
        };
        names.get(slot).map(|name| name.to_string())
    }

    // Where the first instruction of a function finds argument `n`, counted from
    // zero
    pub fn argument(self, n: usize) -> Argument {
        let registers: &[usize] = match self {
            Arch::Riscv64 | Arch::Riscv32 => &[10, 11, 12, 13, 14, 15, 16, 17],
            Arch::X86_64 => &[7, 6, 2, 1, 8, 9],
            Arch::I386 => &[],
            Arch::Aarch64 => &[0, 1, 2, 3, 4, 5, 6, 7],
            Arch::Arm => &[0, 1, 2, 3],
            Arch::Mips { abi: MipsAbi::O32, .. } => &[4, 5, 6, 7],
            Arch::Mips { .. } => &[4, 5, 6, 7, 8, 9, 10, 11],
        };
        if let Some(&slot) = registers.get(n) { return Argument::Register(slot); }
        // Words below the first argument on the stack
        let skipped = match self {
            // The return address
            Arch::X86_64 | Arch::I386 => 1,
            // Room for the arguments that came in registers
            Arch::Mips { abi: MipsAbi::O32, .. } => 4,
            _ => 0,
        };
        // MIPS n32 stores arguments in the size of a register
        let size = self.word().max(self.register_bits() as usize / 8);
        Argument::Stack(((n - registers.len() + skipped) * size) as u64)
    }

    // The same for the calling convention of Windows. Its version for 32-bit x86
    // and those of the ARM architectures place arguments as everybody else does.
    pub fn argument_of(self, n: usize, windows: bool) -> Argument {
        if !windows || self != Arch::X86_64 { return self.argument(n); }
        match [1, 2, 8, 9].get(n) {
            Some(&slot) => Argument::Register(slot),
            // The return address comes first, then room for the arguments that came
            // in registers
            None => Argument::Stack(8 * (n as u64 + 1)),
        }
    }

    // Find an architecture by its usual name
    pub fn by_name(name: &str) -> Option<Self> {
        let mips = |abi, big| Arch::Mips { abi, big };
        Some(match name {
            "riscv64" => Arch::Riscv64,
            "riscv32" => Arch::Riscv32,
            "x86_64" | "x86-64" | "amd64" => Arch::X86_64,
            "i386" | "i686" | "x86" => Arch::I386,
            "aarch64" | "arm64" => Arch::Aarch64,
            "arm" => Arch::Arm,
            "mips" => mips(MipsAbi::O32, true),
            "mipsel" => mips(MipsAbi::O32, false),
            "mips64" => mips(MipsAbi::N64, true),
            "mips64el" => mips(MipsAbi::N64, false),
            "mipsn32" => mips(MipsAbi::N32, true),
            "mipsn32el" => mips(MipsAbi::N32, false),
            _ => return None,
        })
    }

    // Identify the architecture of an ELF file
    pub fn of(header: &FileHeader<AnyEndian>) -> Option<Self> {
        const EF_MIPS_ABI2: u32 = 0x20;
        let big = header.endianness == AnyEndian::Big;
        let arch = match (header.e_machine, header.class) {
            (EM_RISCV, Class::ELF64) => Arch::Riscv64,
            (EM_RISCV, Class::ELF32) => Arch::Riscv32,
            (EM_X86_64, Class::ELF64) => Arch::X86_64,
            (EM_386, Class::ELF32) => Arch::I386,
            (EM_AARCH64, Class::ELF64) => Arch::Aarch64,
            (EM_ARM, Class::ELF32) => Arch::Arm,
            (EM_MIPS, Class::ELF64) => Arch::Mips { abi: MipsAbi::N64, big },
            (EM_MIPS, Class::ELF32) if header.e_flags & EF_MIPS_ABI2 != 0 => Arch::Mips { abi: MipsAbi::N32, big },
            (EM_MIPS, Class::ELF32) => Arch::Mips { abi: MipsAbi::O32, big },
            _ => return None,
        };
        (big == arch.big_endian()).then_some(arch)
    }

    pub fn abi(self) -> &'static Abi {
        match self {
            Arch::Riscv64 => &RISCV,
            Arch::Riscv32 => &RISCV32,
            Arch::X86_64 => &X86_64,
            Arch::I386 => &I386,
            Arch::Aarch64 => &AARCH64,
            Arch::Arm => &ARM,
            Arch::Mips { abi: MipsAbi::O32, .. } => &MIPS32,
            Arch::Mips { .. } => &MIPS64,
        }
    }

    // Size of a pointer in bytes
    pub fn word(self) -> usize {
        match self {
            Arch::Riscv64 | Arch::X86_64 | Arch::Aarch64 | Arch::Mips { abi: MipsAbi::N64, .. } => 8,
            _ => 4,
        }
    }

    // Width of the general registers. MIPS n32 uses wide registers for narrow
    // pointers.
    pub fn register_bits(self) -> u8 {
        if matches!(self, Arch::Mips { abi: MipsAbi::N32, .. }) { 64 } else { 8 * self.word() as u8 }
    }

    pub fn big_endian(self) -> bool {
        matches!(self, Arch::Mips { big: true, .. })
    }

    pub fn is_x86(self) -> bool { matches!(self, Arch::X86_64 | Arch::I386) }
    pub fn is_riscv(self) -> bool { matches!(self, Arch::Riscv64 | Arch::Riscv32) }
    pub fn is_mips(self) -> bool { matches!(self, Arch::Mips { .. }) }

    pub fn name(self) -> &'static str {
        match self {
            Arch::Riscv64 => "64-bit RISC-V",
            Arch::Riscv32 => "32-bit RISC-V",
            Arch::X86_64 => "x86-64",
            Arch::I386 => "32-bit x86",
            Arch::Aarch64 => "64-bit ARM",
            Arch::Arm => "32-bit ARM",
            Arch::Mips { abi: MipsAbi::O32, big: true } => "32-bit MIPS",
            Arch::Mips { abi: MipsAbi::O32, big: false } => "32-bit little-endian MIPS",
            Arch::Mips { abi: MipsAbi::N32, big: true } => "MIPS n32",
            Arch::Mips { abi: MipsAbi::N32, big: false } => "little-endian MIPS n32",
            Arch::Mips { abi: MipsAbi::N64, big: true } => "64-bit MIPS",
            Arch::Mips { abi: MipsAbi::N64, big: false } => "64-bit little-endian MIPS",
        }
    }

    // Translate a signal number between this architecture and the others, which
    // works in both directions only for the signals below
    pub fn signal(self, signal: i32) -> i32 {
        // SIGCHLD, SIGCONT, SIGSTOP, SIGURG, SIGVTALRM, SIGPROF and SIGWINCH
        const PAIRS: [(i32, i32); 7] = [(18, 17), (25, 18), (23, 19), (21, 23), (28, 26), (29, 27), (20, 28)];
        if !self.is_mips() { return signal; }
        PAIRS.iter().find(|p| p.0 == signal).map_or(signal + 1000, |p| p.1)
    }

    // The name of a signal number of this architecture, such as SIGABRT
    pub fn signal_name(self, signal: i32) -> String {
        const OTHERS: [&str; 31] = [
            "HUP", "INT", "QUIT", "ILL", "TRAP", "ABRT", "BUS", "FPE", "KILL", "USR1", "SEGV", "USR2", "PIPE", "ALRM", "TERM",
            "STKFLT", "CHLD", "CONT", "STOP", "TSTP", "TTIN", "TTOU", "URG", "XCPU", "XFSZ", "VTALRM", "PROF", "WINCH", "IO",
            "PWR", "SYS",
        ];
        // MIPS numbers many of them differently
        const MIPS: [&str; 31] = [
            "HUP", "INT", "QUIT", "ILL", "TRAP", "ABRT", "EMT", "FPE", "KILL", "BUS", "SEGV", "SYS", "PIPE", "ALRM", "TERM",
            "USR1", "USR2", "CHLD", "PWR", "WINCH", "URG", "IO", "STOP", "TSTP", "CONT", "TTIN", "TTOU", "VTALRM", "PROF",
            "XCPU", "XFSZ",
        ];
        let names = if self.is_mips() { &MIPS } else { &OTHERS };
        match signal {
            1..=31 => format!("SIG{}", names[signal as usize - 1]),
            // Real-time signals count from the first one, which is 32 everywhere
            32..=127 => format!("SIGRTMIN+{}", signal - 32),
            _ => format!("signal {signal}"),
        }
    }

    pub fn guest_signal(self, signal: i32) -> i32 {
        if !self.is_mips() { return signal; }
        (1..32).find(|&s| self.signal(s) == signal).unwrap_or(signal)
    }

    // Code that makes the system call rt_sigreturn
    pub fn trampoline(self) -> Vec<u8> {
        let words: &[u32] = match self {
            /* li a7, 139; ecall */ Arch::Riscv64 | Arch::Riscv32 => &[0x08b0_0893, 0x0000_0073],
            /* mov eax, 15; syscall */ Arch::X86_64 => return vec![0xb8, 15, 0, 0, 0, 0x0f, 0x05],
            /* mov eax, 173; int 0x80 */ Arch::I386 => return vec![0xb8, 173, 0, 0, 0, 0xcd, 0x80],
            /* mov x8, 139; svc 0 */ Arch::Aarch64 => &[0xd280_1168, 0xd400_0001],
            /* mov r7, 173; svc 0 */ Arch::Arm => &[0xe3a0_70ad, 0xef00_0000],
            // li v0, 4193, 5211 or 6211; syscall
            Arch::Mips { abi: MipsAbi::O32, .. } => &[0x2402_1061, 0x0000_000c],
            Arch::Mips { abi: MipsAbi::N64, .. } => &[0x2402_145b, 0x0000_000c],
            Arch::Mips { abi: MipsAbi::N32, .. } => &[0x2402_1843, 0x0000_000c],
        };
        words.iter().flat_map(|w| if self.big_endian() { w.to_be_bytes() } else { w.to_le_bytes() }).collect()
    }

    // Directories that may hold the shared libraries of this architecture, best
    // first. The first ones belong to the toolchains of tests/toolchains.sh.
    pub fn sysroots(self) -> Vec<String> {
        let (toolchain, triple, system): (&str, &str, &str) = match self {
            Arch::Riscv64 => ("riscv64", "riscv64", "/usr/riscv64-linux-gnu"),
            Arch::Riscv32 => ("riscv32-ilp32d", "riscv32", "/usr/riscv32-linux-gnu"),
            Arch::X86_64 => ("x86-64", "x86_64", "/usr/x86_64-linux-gnu"),
            Arch::I386 => ("x86-i686", "i686", "/usr/i686-linux-gnu"),
            Arch::Aarch64 => ("aarch64", "aarch64", "/usr/aarch64-linux-gnu"),
            Arch::Arm => ("armv7-eabihf", "arm", "/usr/arm-linux-gnueabihf"),
            Arch::Mips { abi: MipsAbi::O32, big: true } => ("mips32", "mips", "/usr/mips-linux-gnu"),
            Arch::Mips { abi: MipsAbi::O32, big: false } => ("mips32el", "mipsel", "/usr/mipsel-linux-gnu"),
            Arch::Mips { abi: MipsAbi::N64, big: true } => ("mips64", "mips64", "/usr/mips64-linux-gnuabi64"),
            Arch::Mips { abi: MipsAbi::N64, big: false } => ("mips64el", "mips64el", "/usr/mips64el-linux-gnuabi64"),
            Arch::Mips { abi: MipsAbi::N32, big: true } => ("mips64-n32", "mips64", "/usr/mips64-linux-gnuabin32"),
            Arch::Mips { abi: MipsAbi::N32, big: false } => ("mips64el-n32", "mips64el", "/usr/mips64el-linux-gnuabin32"),
        };
        let suffix = if self == Arch::Arm { "linux-gnueabihf" } else { "linux-gnu" };
        let mut found = vec![
            format!("target/toolchains/{toolchain}/{triple}-buildroot-{suffix}/sysroot"), system.to_string(),
        ];
        // The host's own libraries serve programs for the host
        if self == Arch::X86_64 { found.insert(0, "/".to_string()); }
        found.retain(|dir| std::path::Path::new(dir).join("lib").exists());
        found
    }
}

// Where the kernel puts things in the frame of a signal handler
pub struct SignalFrame {
    // Offsets of the fields in struct ucontext
    pub stack: usize,
    pub mask: usize,
    // Size of one register, and the offset and slot of each
    pub width: usize,
    pub registers: Vec<(usize, usize)>,
    // Bytes of struct ucontext
    pub size: usize,
    // Bytes below the stack pointer that functions may use without notice
    pub red_zone: u64,
}

impl Arch {
    pub fn signal_frame(self) -> SignalFrame {
        use crate::state::PC;
        let word = self.word();
        let stack = 2 * word;
        // Consecutive registers from an offset on
        let run = |at: usize, width: usize, slots: &[usize]| -> Vec<(usize, usize)> {
            slots.iter().enumerate().map(|(i, &slot)| (at + i * width, slot)).collect()
        };
        let all: Vec<usize> = (0..32).collect();
        let frame = |mask, width, registers, size| SignalFrame { stack, mask, width, registers, size, red_zone: 0 };
        match self {
            // The program counter takes the place of x0
            Arch::Riscv64 => frame(40, 8, [run(176, 8, &[PC]), run(184, 8, &all[1..])].concat(), 1024),
            Arch::Riscv32 => frame(20, 4, [run(160, 4, &[PC]), run(164, 4, &all[1..])].concat(), 1024),
            Arch::X86_64 => SignalFrame {
                red_zone: 128,
                ..frame(296, 8, run(40, 8, &[8, 9, 10, 11, 12, 13, 14, 15, 7, 6, 5, 3, 2, 0, 1, 4, PC]), 968)
            },
            Arch::I386 => frame(108, 4, [run(36, 4, &[7, 6, 5, 4, 3, 2, 1, 0]), run(76, 4, &[PC])].concat(), 128),
            Arch::Aarch64 => frame(40, 8, run(184, 8, &[&all[..], &[PC]].concat()), 1024),
            Arch::Arm => frame(104, 4, [run(32, 4, &all[..15]), run(92, 4, &[PC])].concat(), 744),
            Arch::Mips { abi: MipsAbi::O32, .. } => {
                frame(616, 8, [run(32, 8, &[PC]), run(48, 8, &all[1..])].concat(), 744)
            }
            Arch::Mips { .. } => {
                let start = (5 * word).next_multiple_of(8);
                frame(start + 600, 8, [run(start + 8, 8, &all[1..]), run(start + 576, 8, &[PC])].concat(), start + 728)
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn registers_keep_their_names() {
        let mips = |abi| Arch::Mips { abi, big: false };
        for arch in [
            Arch::Riscv64, Arch::Riscv32, Arch::X86_64, Arch::I386, Arch::Aarch64, Arch::Arm, mips(MipsAbi::O32), mips(MipsAbi::N32),
            mips(MipsAbi::N64),
        ] {
            let count = match arch { Arch::I386 => 8, Arch::X86_64 => 16, Arch::Arm => 15, _ => 32 };
            for slot in 0..34 {
                let name = arch.register_name(slot);
                assert_eq!(name.is_some(), slot < count, "{arch:?} {slot}");
                if let Some(name) = name { assert_eq!(arch.register(&name), Some(slot), "{arch:?} {name}"); }
            }
        }
    }

    #[test]
    fn signals_have_the_names_of_their_architecture() {
        let mips = Arch::Mips { abi: MipsAbi::O32, big: true };
        assert_eq!(Arch::X86_64.signal_name(6), "SIGABRT");
        assert_eq!(Arch::Arm.signal_name(8), "SIGFPE");
        assert_eq!(Arch::Riscv64.signal_name(7), "SIGBUS");
        assert_eq!(mips.signal_name(10), "SIGBUS");
        assert_eq!(Arch::Aarch64.signal_name(34), "SIGRTMIN+2");
        // The signals that `signal` translates keep their names
        for number in 1..32 {
            let other = mips.signal(number);
            if other < 1000 { assert_eq!(mips.signal_name(number), Arch::X86_64.signal_name(other), "{number}"); }
        }
    }
}
