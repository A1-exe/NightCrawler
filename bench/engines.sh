#!/bin/bash
# Compare the engines, and fail if `auto` falls behind the JIT.
#
#   bench/engines.sh [program...]
#
# Programs: json sha256 floats integers crc crc-bitwise. The script compiles them
# for rv64gc with the compiler of tests/rv64gc_sysroot.sh, runs every engine
# ROUNDS times (default: 3) in alternation on core CORE (default: 0), and prints
# the median of the cases per second. Leave the machine alone meanwhile.
#
# Each case starts at the function under test and ends when it returns. Reading
# the input, printing and the exit stay outside, so the figures count the work
# itself. This matters most for json, whose cases are short.
set -eu -o pipefail
cd "$(dirname "$0")/.."

ROUNDS=${ROUNDS:-3} CORE=${CORE:-0}
# The part of the JIT's speed that `auto` must reach. The rest covers its
# comparisons and the noise of short runs.
LIMIT=0.95

toolchain=target/toolchains/riscv64-rv64gc
compiler=$toolchain/gcc/bin/riscv64-linux-gnu-gcc sysroot=$toolchain/sysroot
[ -x "$compiler" ] || { echo "No $compiler. Run tests/rv64gc_sysroot.sh first." >&2; exit 2; }
cargo build --release --quiet
nightcrawler=${CARGO_TARGET_DIR:-target}/release/nightcrawler
work=$(mktemp -d)
trap 'rm -r "$work"' EXIT

# Print the median of the numbers in a file
median() { sort -n "$1" | awk '{ v[NR] = $1 } END { print v[int((NR + 1) / 2)] }'; }

[ $# -gt 0 ] || set -- json sha256 floats integers crc crc-bitwise
failed=0
printf '%-12s %10s %10s %10s %14s %12s\n' Program jit vector auto vector/jit auto/jit
for program; do
    # These programs keep their input in a global buffer of 64 bytes
    options=(--max-len 64 --snapshot work --input at=input) cases=10000 flags=()
    case $program in
        json) source=bench/json.c cases=200000
            # The parser finds its input through the global variables `at` and `end`
            options=(--corpus bench/json --snapshot parse_value --input 'pointer=[at],end=[end]') ;;
        crc-bitwise) source=bench/groups/crc.c flags=(-DBITWISE) cases=6000 ;;
        crc) source=bench/groups/crc.c cases=20000 ;;
        *) source=bench/groups/$program.c ;;
    esac
    [ -f "$source" ] || { echo "Unknown program '$program'" >&2; exit 2; }
    "$compiler" -O2 "${flags[@]}" -o "$work/$program" "$source"
    for round in $(seq "$ROUNDS"); do
        for engine in jit vector auto; do
            timeout 120 "$nightcrawler" fuzz --engine $engine --cores "$CORE" --seed $((round + 1)) --cases $cases \
                "${options[@]}" --sysroot $sysroot "$work/$program" | tail -1 > "$work/last"
            sed -E 's/.*fcps +([0-9.]+).*/\1/' "$work/last" >> "$work/$program.$engine"
        done
    done
    awk -v name="$program" -v jit="$(median "$work/$program.jit")" -v vector="$(median "$work/$program.vector")" \
        -v auto="$(median "$work/$program.auto")" -v limit=$LIMIT 'BEGIN {
            slow = auto < limit * jit
            printf "%-12s %10.0f %10.0f %10.0f %14.2f %12.2f%s\n", name, jit, vector, auto, vector / jit, auto / jit, slow ? "  too slow" : ""
            exit slow
        }' || failed=1
done
exit $failed
