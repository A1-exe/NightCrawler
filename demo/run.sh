#!/bin/bash
# Find the heap overflow in demo/target.c on every architecture.
#
#   demo/run.sh [architecture...]
#
# For each one, the script compiles the target, fuzzes it with groups of four
# inputs, and replays the input that crashed it. The input stays in
# demo/output/<architecture>/faults. A fixed seed on one core makes every
# session repeat exactly.
#
# The compiler for riscv64 is the package gcc-riscv64-linux-gnu. All others come
# from tests/toolchains.sh.
set -eu -o pipefail
cd "$(dirname "$0")/.."

ALL="riscv64 riscv32 aarch64 arm x86_64 i386 mips mipsel mips64 mips64el mipsn32 mipsn32el"
CASES=${CASES:-200000}

# Directory of the toolchain, and the prefix of its programs
toolchain() {
    case $1 in
        riscv64) echo - riscv64 ;;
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

if [ -t 1 ]; then BOLD=$'\e[1;36m' RED=$'\e[1;31m' PLAIN=$'\e[0m'; else BOLD= RED= PLAIN=; fi

# Show a command, then run it
run() { echo "$BOLD\$ $*$PLAIN"; "$@"; }

cargo build --release --quiet
nightcrawler() { "${CARGO_TARGET_DIR:-target}/release/nightcrawler" "$@"; }
mkdir -p demo/build

[ $# -gt 0 ] || set -- $ALL
table=()
for arch; do
    names=$(toolchain "$arch")
    read -r directory prefix <<< "$names"
    if [ "$arch" = riscv64 ]; then
        compiler=$(command -v riscv64-linux-gnu-gcc || true)
    else
        compiler=$(ls -d target/toolchains/"$directory"/bin/"$prefix"-*gcc 2>/dev/null | head -1 || true)
    fi
    if [ -z "$compiler" ]; then
        table+=("$arch|no compiler|")
        continue
    fi
    program=demo/build/$arch output=demo/output/$arch
    rm -rf "$output"
    # Each case starts at the parser and ends when it returns
    harness=(--snapshot parse --input "pointer=arg0,length=arg1")
    # An x86-64 host would lend its own libraries, which differ between machines
    [ "$arch" != x86_64 ] || harness+=(--sysroot "$(ls -d target/toolchains/x86-64/*/sysroot)")
    echo "$BOLD\$ $(basename "$compiler") -O2 -o $program demo/target.c$PLAIN"
    "$compiler" -O2 -o "$program" demo/target.c
    run nightcrawler fuzz --engine vector --cores 0 --seed 1 --cases "$CASES" --max-len 96 \
        "${harness[@]}" --output "$output" "$program"

    crash=$(ls "$output"/faults/* 2>/dev/null | head -1 || true)
    if [ -z "$crash" ]; then
        table+=("$arch|no crash|")
        continue
    fi
    run xxd "$crash"
    echo "$BOLD\$ nightcrawler run ${harness[*]} $program < $crash$PLAIN"
    status=0
    message=$(nightcrawler run "${harness[@]}" "$program" < "$crash" 2>&1) || status=$?
    echo "$message"
    echo "exit status $status"
    echo "${RED}Crashing input for $arch: $crash$PLAIN"
    echo
    table+=("$arch|$(sed -E 's/^nightcrawler: ([A-Za-z]+)\(.* at (pc .*)$/\1 at \2/' <<< "${message##*$'\n'}")|$crash")
done

printf "$BOLD%-10s  %-54s  %s$PLAIN\n" Guest Crash "Crashing input"
for row in "${table[@]}"; do
    IFS='|' read -r arch crash input <<< "$row"
    printf '%-10s  %-54s  %s\n' "$arch" "$crash" "$input"
done
