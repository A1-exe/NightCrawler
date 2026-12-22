#!/bin/bash
# Fuzz the programs that gamozo fuzzed in and after his Fuzz Week, on RISC-V.
#
#   demo/fuzzweek/run.sh [name...]
#
# The names are objdump-2.24, objdump-2.34, tiff-4.0.4 and xml-2.9.2. Without a
# name, the script takes all four. It builds each program once, fuzzes it from
# the files in demo/fuzzweek/seeds, and replays the first report. One core and a
# fixed seed make each session repeat exactly.
#
# The compiler comes from `tests/toolchains.sh riscv64-lp64d`.
set -eu -o pipefail
cd "$(dirname "$0")/../.."

arch=riscv64
cargo build --release --quiet
nightcrawler() { "${CARGO_TARGET_DIR:-target}/release/nightcrawler" "$@"; }
if [ -t 1 ]; then BOLD=$'\e[1;36m' RED=$'\e[1;31m' PLAIN=$'\e[0m'; else BOLD= RED= PLAIN=; fi

[ $# -gt 0 ] || set -- objdump-2.24 objdump-2.34 tiff-4.0.4 xml-2.9.2
table=()
for name; do
    program=$(demo/fuzzweek/build.sh "$name" $arch)
    sysroot=$(ls -d target/toolchains/riscv64-lp64d/*/sysroot)
    output=demo/output/fuzzweek/$name arguments=()
    # Each case starts at the function that handles one input, and ends when it
    # returns. For a buffer in memory, that end is the default. objdump reads a
    # file instead, so it has to name the end.
    case $name in
        objdump-*)
            harness=(--sysroot "$sysroot" --snapshot display_file --input file:/tmp/in --until return) arguments=(-g /tmp/in)
            options=(--corpus demo/fuzzweek/seeds/elf --max-len 8192) ;;
        tiff-*)
            harness=(--sysroot "$sysroot" --mem 8 --snapshot fuzz_one --input "pointer=arg0,length=arg1")
            options=(--corpus demo/fuzzweek/seeds/tiff) ;;
        xml-*)
            harness=(--sysroot "$sysroot" --snapshot fuzzme --input "pointer=arg0,length=arg1")
            options=(--corpus demo/fuzzweek/seeds/xml) ;;
    esac
    # Seeds that lead to a report within half a minute. Others take longer.
    case $name in
        objdump-2.24) seed=1 cases=5000 ;;
        objdump-2.34) seed=10 cases=40000 ;;
        tiff-4.0.4) seed=11 cases=100000 ;;
        xml-2.9.2) seed=14 cases=100000 ;;
    esac
    cases=${CASES:-$cases}

    rm -rf "$output"
    echo "$BOLD\$ nightcrawler fuzz --cores 0 --seed $seed --cases $cases ${options[*]} ${harness[*]} --output $output $program ${arguments[*]}$PLAIN"
    nightcrawler fuzz --cores 0 --seed "$seed" --cases "$cases" "${options[@]}" "${harness[@]}" \
        --output "$output" "$program" "${arguments[@]}" | sed -E 's/, input \[.*\]( and [0-9]+ more bytes)?//' | grep -v '^\[' || true

    fault=$(ls -tr "$output"/faults/* 2>/dev/null | head -1 || true)
    if [ -z "$fault" ]; then
        table+=("$name|nothing found|")
        continue
    fi
    echo "$BOLD\$ nightcrawler run ${harness[*]} $program ${arguments[*]} < $fault$PLAIN"
    message=$(nightcrawler run "${harness[@]}" "$program" "${arguments[@]}" < "$fault" 2>&1 >/dev/null |
        tr -d '\0' | grep -a 'at pc 0x' | grep -av 'the case' | tail -1 || true)
    echo "$RED$message$PLAIN"
    echo
    table+=("$name|$(sed -E 's/^nightcrawler: (warning: )?([A-Za-z]+)\(.* at (pc .*)$/\2 at \3/' <<< "$message")|$fault")
done

printf "$BOLD%-13s %-50s %s$PLAIN\n" Program Report Input
for row in "${table[@]}"; do
    IFS='|' read -r name report input <<< "$row"
    printf '%-13s %-50s %s\n' "$name" "$report" "$input"
done
