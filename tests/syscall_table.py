#!/usr/bin/env python3
"""Generate src/syscalls.rs from the kernel headers of the toolchains.

Run tests/toolchains.sh first. The script asks each compiler for the value of
every __NR_ macro, so the table follows the headers exactly.
"""
import glob
import subprocess

NAMES = """
read write open close stat fstat lstat poll lseek mmap mmap2 mprotect munmap brk rt_sigaction rt_sigprocmask
rt_sigreturn sigreturn ioctl pread64 pwrite64 readv writev access pipe select _newselect sched_yield mremap madvise
dup dup2 nanosleep getitimer alarm setitimer getpid clone exit wait4 kill uname fcntl fcntl64 fsync fdatasync
truncate ftruncate ftruncate64 getdents getcwd chdir rename mkdir rmdir unlink readlink chmod fchmod umask
gettimeofday getrlimit ugetrlimit setrlimit getrusage sysinfo times getuid getgid geteuid getegid getuid32 getgid32
geteuid32 getegid32 getppid getpgrp getpgid getsid setsid rt_sigpending rt_sigtimedwait rt_sigsuspend sigaltstack
arch_prctl set_thread_area gettid time tkill tgkill futex sched_setaffinity sched_getaffinity set_tid_address
getdents64 clock_gettime clock_getres clock_nanosleep exit_group openat mkdirat newfstatat fstatat64 stat64 lstat64
fstat64 unlinkat renameat renameat2 readlinkat fchmodat faccessat faccessat2 pselect6 ppoll set_robust_list utimensat
dup3 pipe2 prlimit64 getrandom membarrier statx rseq clone3 _llseek llseek clock_gettime64 clock_getres_time64
clock_nanosleep_time64 pselect6_time64 ppoll_time64 rt_sigtimedwait_time64 futex_time64 utimensat_time64
riscv_flush_icache riscv_hwprobe cacheflush set_tls fadvise64 fadvise64_64 arm_fadvise64_64 getegid sendfile
prctl sched_getparam sched_getscheduler sched_get_priority_max sched_get_priority_min statfs fstatfs statfs64 fstatfs64
close_range
""".split()

ARCHES = [
    ("Generic64", "aarch64", []), ("Generic32", "riscv32-ilp32d", []), ("X86_64", "x86-64", []),
    ("I386", "x86-i686", []), ("Arm", "armv7-eabihf", []), ("O32", "mips32", []),
    ("N64", "mips64el-n32", ["-mabi=64"]), ("N32", "mips64el-n32", []),
]
RISCV = {"riscv_flush_icache": 259, "riscv_hwprobe": 258}


def numbers(toolchain, flags):
    compiler = [c for c in glob.glob(f"target/toolchains/{toolchain}/bin/*-linux-gnu*-gcc") if "buildroot" in c][0]
    source = "#include <asm/unistd.h>\n" + "".join(f"#ifdef __NR_{n}\n{n}@ __NR_{n}\n#endif\n" for n in NAMES)
    source += "#ifdef __ARM_NR_set_tls\nset_tls@ __ARM_NR_set_tls\ncacheflush@ __ARM_NR_cacheflush\n#endif\n"
    out = subprocess.run([compiler, *flags, "-E", "-P", "-x", "c", "-"], input=source, capture_output=True, text=True, check=True).stdout
    table = {}
    for line in out.replace("\n(", " (").splitlines():
        if "@" in line:
            name, value = line.split("@")
            table[name.strip()] = eval(value, {"__builtins__": {}})
    # riscv32 has another name for the same call
    if "llseek" in table:
        table["_llseek"] = table.pop("llseek")
    return table


def main():
    tables = {name: numbers(toolchain, flags) for name, toolchain, flags in ARCHES}
    for name in ("Generic64", "Generic32"):
        for call, number in RISCV.items():
            tables[name].setdefault(call, number)
    used = [n for n in dict.fromkeys(NAMES) if any(n in t for t in tables.values())]
    camel = lambda n: "".join(p[:1].upper() + p[1:] for p in n.split("_") if p)
    rename = {"_llseek": "Llseek", "select": "Select", "_newselect": "NewSelect"}
    ident = lambda n: rename.get(n, camel(n))
    lines = [
        "// System call numbers of every architecture. tests/syscall_table.py generates",
        "// this file from the kernel headers of the toolchains.",
        "",
        "#[allow(dead_code)]",
        "#[derive(Clone, Copy, Debug, PartialEq, Eq)]",
        "pub enum Call {",
    ]
    row = "   "
    for n in used:
        if len(row) + len(ident(n)) + 2 > 110:
            lines.append(row)
            row = "   "
        row += f" {ident(n)},"
    lines += [row, "}", ""]
    for name, _, _ in ARCHES:
        table = sorted((number, ident(n)) for n, number in tables[name].items() if n in used)
        lines += [f"pub static {name.upper()}: &[(u32, Call)] = &["]
        row = "   "
        for number, n in table:
            item = f" ({number}, Call::{n}),"
            if len(row) + len(item) > 110:
                lines.append(row)
                row = "   "
            row += item
        lines += [row, "];", ""]
    open("src/syscalls.rs", "w").write("\n".join(lines).rstrip() + "\n")


main()
