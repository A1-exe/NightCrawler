#!/bin/bash
# Show the comparisons that the fuzzer records for one program of demo/targets.
#
#   demo/compares.sh [architecture] name [cases] [level]
#
# Run demo/targets.sh for the architecture first, which builds the program. The
# session writes each input that a worker examines, with the operands of its
# comparisons, the buffers of its string functions and the probes of the chain,
# to demo/output/compares/<architecture>-<name>.log. Level 2 adds every input
# that the solver derives from them.
set -eu -o pipefail
cd "$(dirname "$0")/.."
. demo/toolchains.sh

arch=riscv64
case " $ALL " in *" ${1:-none} "*) arch=$1; shift ;; esac
name=${1:?name of a program in demo/targets} cases=${2:-300000} level=${3:-1}
read -r directory _ <<< "$(toolchain "$arch")"
sysroot=$(ls -d target/toolchains/"$directory"/*/sysroot | head -1)
program=demo/build/targets/$arch/$name
[ -x "$program" ] || { echo "No $program. Run demo/targets.sh $arch $name" >&2; exit 1; }

cargo build --release --quiet
output=demo/output/compares/$arch-$name
rm -rf "$output"
mkdir -p "$output"
ulimit -c 0
NIGHTCRAWLER_COMPARES=$level "${CARGO_TARGET_DIR:-target}/release/nightcrawler" fuzz --cores 0 --seed 1 \
    --cases "$cases" --max-len 128 --sysroot "$sysroot" --snapshot LLVMFuzzerTestOneInput \
    --input pointer=arg0,length=arg1 --output "$output" "$program" /dev/null 2> "$output.log" | tail -1
echo "Comparisons: $output.log"
