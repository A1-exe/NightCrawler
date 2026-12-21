# The compilers of the demos. Other scripts read this file with `.`

ALL="riscv64 riscv32 aarch64 arm x86_64 i386 mips mipsel mips64 mips64el mipsn32 mipsn32el"

# Directory of the toolchain below target/toolchains, and the prefix of its programs
toolchain() {
    case $1 in
        riscv64) echo riscv64-lp64d riscv64 ;;
        riscv32) echo riscv32-ilp32d riscv32 ;;
        aarch64) echo aarch64 aarch64 ;;
        arm) echo armv7-eabihf arm ;;
        x86_64) echo x86-64 x86_64 ;;
        i386) echo x86-i686 i686 ;;
        mips) echo mips32 mips ;;
        mipsel) echo mips32el mipsel ;;
        mips64) echo mips64 mips64 ;;
        mips64el) echo mips64el mips64el ;;
        mipsn32) echo mips64-n32 mips64 ;;
        mipsn32el) echo mips64el-n32 mips64el ;;
        *) echo "Unknown architecture '$1'. Known ones: $ALL" >&2; return 1 ;;
    esac
}
