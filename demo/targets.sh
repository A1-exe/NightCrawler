#!/bin/bash
# Run NightCrawler on the small test programs that other fuzzers publish.
#
#   demo/targets.sh [architecture] [name...]
#
# The script builds the programs in demo/targets, or only those with the given
# names, for one architecture (default: riscv64). It fuzzes each of them,
# replays every input that it finds, and prints a table. A fixed seed on one
# core makes each session repeat exactly.
#
# The compilers come from tests/toolchains.sh.
set -eu -o pipefail
cd "$(dirname "$0")/.."
. demo/toolchains.sh

arch=riscv64
case " $ALL " in *" ${1:-none} "*) arch=$1; shift ;; esac
CASES=${CASES:-1000000} CORE=${CORE:-0}
names=$(toolchain "$arch")
read -r directory prefix <<< "$names"
tools=$(ls -d target/toolchains/"$directory"/bin/"$prefix"-buildroot-*gcc 2>/dev/null | head -1 || true)
[ -n "$tools" ] || { echo "No compiler for $arch. Run tests/toolchains.sh $directory" >&2; exit 1; }
tools=${tools%gcc}
sysroot=$(ls -d target/toolchains/"$directory"/*/sysroot | head -1)

cargo build --release --quiet
nightcrawler() { "${CARGO_TARGET_DIR:-target}/release/nightcrawler" "$@"; }
if [ -t 1 ]; then BOLD=$'\e[1;36m' PLAIN=$'\e[0m'; else BOLD= PLAIN=; fi

build=demo/build/targets/$arch
mkdir -p "$build"
"${tools}gcc" -O0 -g -w -c -o "$build/main.o" demo/targets/llvm/StandaloneFuzzTargetMain.c

# Build one program. The sources stay as published, so three things happen here:
# - Many tests announce success with `exit`. As `abort`, it counts as a crash.
# - Some bring a `main` of their own, which nothing calls.
# - A signed overflow looks like any other addition in machine code, so the
#   compiler adds a check that traps, as libFuzzer's tests use UBSan for it.
# Without optimization, the compiler cannot remove the checks.
compile() {
    local source=$1 program=$2 compiler=${tools}g++ standard=-std=gnu++11 checks=
    case $source in *.c) compiler=${tools}gcc standard=-std=gnu11 ;; esac
    case $source in */SignedIntOverflowTest.cpp) checks="-fsanitize=signed-integer-overflow -fsanitize-undefined-trap-on-error" ;; esac
    [ -x "$compiler" ] || return 1
    "$compiler" $standard -O0 -g -w $checks -Dmain=unused_main -c -o "$program.o" "$source"
    "${tools}objcopy" --redefine-sym exit=abort "$program.o"
    "$compiler" -o "$program" "$program.o" "$build/main.o"
}

printf "$BOLD%-28s %-46s %-13s %s$PLAIN\n" Program Report "Input" Replay
for source in demo/targets/*/*.c*; do
    name=$(basename "${source%.*}")
    [ "$name" != StandaloneFuzzTargetMain ] || continue
    [ $# = 0 ] || case " $* " in *" $name "*) ;; *) continue ;; esac
    program=$build/$name output=demo/output/targets/$arch/$name
    if ! compile "$source" "$program"; then
        printf '%-28s %s\n' "$name" "no C++ compiler for $arch"
        continue
    fi
    rm -rf "$output"
    # Each case starts at the function that all of these programs define
    harness=(--sysroot "$sysroot" --snapshot LLVMFuzzerTestOneInput --input "pointer=arg0,length=arg1")
    log=$(nightcrawler fuzz --cores "$CORE" --seed 1 --cases "$CASES" --max-len 128 "${harness[@]}" \
        --output "$output" "$program" /dev/null)

    shopt -s nullglob
    faults=("$output"/faults/*)
    shopt -u nullglob
    timeouts=$(tail -1 <<< "$log" | sed -E 's/.*timeouts +([0-9]+).*/\1/')
    if [ ${#faults[@]} = 0 ]; then
        if [ "$timeouts" != 0 ]; then report="$timeouts cases did not end"; else report="nothing found"; fi
        printf '%-28s %s\n' "$name" "$report"
        continue
    fi
    for fault in "${faults[@]}"; do
        # The file name holds the kind of the fault and its address. A case
        # that never ends needs a limit, and it stops wherever the limit falls
        # in the loop, so only the kind has to match.
        kind=$(basename "$fault") replay=no limit=() place="at pc 0x${kind##*-} "
        case $kind in Timeout-*) limit=(--max-instrs 100000000) place="Timeout at pc " ;; esac
        found=$(nightcrawler run "${limit[@]}" "${harness[@]}" "$program" /dev/null < "$fault" 2>&1 | tr -d '\0' |
            grep -aE "$place" | head -1 || true)
        [ -z "$found" ] || replay=yes
        [ -s "$fault" ] && input=$(head -c 12 "$fault" | tr -c '[:print:]' .) || input="(empty)"
        printf '%-28s %-46s %-13s %s\n' "$name" "${kind%-*} at $(sed -E 's/.*\((.*)\)$/\1/' <<< "$found")" "$input" "$replay"
    done
done
