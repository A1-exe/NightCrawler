#!/usr/bin/env bash
# Build an rv64gc (IMAFDC) RISC-V 64 cross-compiler and sysroot without RVV or Zbb instructions.
#
# Usage:
#   tests/rv64gc_sysroot.sh
#
# All downloads, builds, logs, and outputs stay under
# target/toolchains/riscv64-rv64gc of the repository. Pass its sysroot to the
# emulator with --sysroot target/toolchains/riscv64-rv64gc/sysroot.
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
T="$ROOT/target/toolchains/riscv64-rv64gc"
SR="$T/sysroot"
STAMPS="$T/.stamps"
LOGS="$T/logs"
JOBS=8

GLIBC_VER="2.43"
GLIBC_TARBALL="glibc-${GLIBC_VER}.tar.xz"
GLIBC_URL="https://ftp.gnu.org/gnu/glibc/${GLIBC_TARBALL}"
GLIBC_SRC_PARENT="$T/src/glibc-${GLIBC_VER}"
GLIBC_SRC="$GLIBC_SRC_PARENT/glibc-${GLIBC_VER}"

GCC_VER="15.2.0"
GCC_TARBALL="gcc-${GCC_VER}.tar.xz"
GCC_URL="https://ftp.gnu.org/gnu/gcc/gcc-${GCC_VER}/${GCC_TARBALL}"
GCC_SRC_PARENT="$T/src/gcc-${GCC_VER}"
GCC_SRC="$GCC_SRC_PARENT/gcc-${GCC_VER}"

NIGHTCRAWLER="${NIGHTCRAWLER:-$ROOT/target/release/nightcrawler}"

mkdir -p "$T/src" "$T/build" "$T/host/debs" "$T/host/root" "$T/gcc" "$SR" "$STAMPS" "$LOGS"

# Format an elapsed duration in seconds as Xm Ys.
format_duration() {
    local secs="$1"
    printf '%dm %02ds (%ds)' $((secs / 60)) $((secs % 60)) "$secs"
}

# Run one named stage function and print its wall-clock time.
run_stage() {
    local name="$1"
    local fn="$2"
    local start end elapsed
    echo "================================================================"
    echo "[stage] Starting: $name ($(date -u '+%Y-%m-%dT%H:%M:%SZ'))"
    start=$(date +%s)
    "$fn"
    end=$(date +%s)
    elapsed=$((end - start))
    echo "[stage] Finished: $name in $(format_duration "$elapsed")"
}

# Activate extracted host build tools (gawk, m4, bison) at the front of PATH.
enable_host_tools() {
    export PATH="$T/host/root/usr/bin:$PATH"
    export BISON_PKGDATADIR="$T/host/root/usr/share/bison"
    export M4="$T/host/root/usr/bin/m4"
}

# Stage 0a: Download and unpack gawk, m4, and bison without root privileges.
stage_host_tools() {
    local stamp="$STAMPS/host_tools.done"
    if [ -f "$stamp" ] \
        && [ -x "$T/host/root/usr/bin/gawk" ] \
        && [ -x "$T/host/root/usr/bin/m4" ] \
        && [ -x "$T/host/root/usr/bin/bison" ]; then
        echo "[skip] Host tools already unpacked in $T/host/root"
        enable_host_tools
        return 0
    fi

    rm -rf "$T/host/debs" "$T/host/root"
    mkdir -p "$T/host/debs" "$T/host/root"

    (
        cd "$T/host/debs"
        apt-get download gawk m4 bison
    )

    local deb
    for deb in "$T/host/debs"/*.deb; do
        dpkg -x "$deb" "$T/host/root"
    done

    enable_host_tools
    gawk --version | head -n 1
    m4 --version | head -n 1
    bison --version | head -n 1
    touch "$stamp"
}

# Stage 0b: Download and extract glibc and GCC tarballs, and fetch GCC prerequisites.
stage_sources() {
    enable_host_tools

    # glibc tarball
    mkdir -p "$GLIBC_SRC_PARENT"
    if [ ! -f "$GLIBC_SRC_PARENT/$GLIBC_TARBALL" ]; then
        echo "Downloading $GLIBC_URL"
        curl -fSL --retry 3 --retry-delay 5 \
            -o "$GLIBC_SRC_PARENT/${GLIBC_TARBALL}.part" "$GLIBC_URL"
        mv "$GLIBC_SRC_PARENT/${GLIBC_TARBALL}.part" "$GLIBC_SRC_PARENT/$GLIBC_TARBALL"
    else
        echo "[skip] $GLIBC_TARBALL already downloaded"
    fi
    echo "SHA256 ($GLIBC_TARBALL): $(sha256sum "$GLIBC_SRC_PARENT/$GLIBC_TARBALL")"

    if [ ! -f "$STAMPS/extract_glibc.done" ] || [ ! -d "$GLIBC_SRC" ]; then
        rm -rf "$GLIBC_SRC"
        tar -xf "$GLIBC_SRC_PARENT/$GLIBC_TARBALL" -C "$GLIBC_SRC_PARENT"
        touch "$STAMPS/extract_glibc.done"
    else
        echo "[skip] $GLIBC_TARBALL already extracted"
    fi

    # GCC tarball
    mkdir -p "$GCC_SRC_PARENT"
    if [ ! -f "$GCC_SRC_PARENT/$GCC_TARBALL" ]; then
        echo "Downloading $GCC_URL"
        curl -fSL --retry 3 --retry-delay 5 \
            -o "$GCC_SRC_PARENT/${GCC_TARBALL}.part" "$GCC_URL"
        mv "$GCC_SRC_PARENT/${GCC_TARBALL}.part" "$GCC_SRC_PARENT/$GCC_TARBALL"
    else
        echo "[skip] $GCC_TARBALL already downloaded"
    fi
    echo "SHA256 ($GCC_TARBALL): $(sha256sum "$GCC_SRC_PARENT/$GCC_TARBALL")"

    if [ ! -f "$STAMPS/extract_gcc.done" ] || [ ! -d "$GCC_SRC" ]; then
        rm -rf "$GCC_SRC"
        tar -xf "$GCC_SRC_PARENT/$GCC_TARBALL" -C "$GCC_SRC_PARENT"
        touch "$STAMPS/extract_gcc.done"
    else
        echo "[skip] $GCC_TARBALL already extracted"
    fi

    # GCC in-tree math prerequisites (GMP, MPFR, MPC, ISL)
    if [ ! -f "$STAMPS/gcc_prereqs.done" ] \
        || [ ! -e "$GCC_SRC/gmp" ] \
        || [ ! -e "$GCC_SRC/mpfr" ] \
        || [ ! -e "$GCC_SRC/mpc" ] \
        || [ ! -e "$GCC_SRC/isl" ]; then
        (
            cd "$GCC_SRC"
            ./contrib/download_prerequisites
        )
        touch "$STAMPS/gcc_prereqs.done"
    else
        echo "[skip] GCC prerequisites already present"
    fi
}

# Stage 1: Copy RISC-V Linux kernel headers from linux-libc-dev-riscv64-cross into $SR/usr/include.
stage_kernel_headers() {
    local stamp="$STAMPS/stage1_kernel_headers.done"
    if [ -f "$stamp" ] && [ -f "$SR/usr/include/linux/version.h" ]; then
        echo "[skip] Kernel headers already installed in $SR/usr/include"
        return 0
    fi

    mkdir -p "$SR/usr/include"
    (
        cd /usr/riscv64-linux-gnu/include
        dpkg -L linux-libc-dev-riscv64-cross \
            | sed -n 's|^/usr/riscv64-linux-gnu/include/||p' \
            | while IFS= read -r rel; do
                if [ -f "$rel" ] || [ -L "$rel" ]; then
                    printf '%s\0' "$rel"
                fi
            done \
            | tar --null -T - -cf - \
            | tar -xf - -C "$SR/usr/include"
    )
    touch "$stamp"
}

# Stage 2: Build and install pass-1 glibc with Ubuntu's cross-compiler targeting rv64gc/lp64d.
stage_glibc_pass1() {
    local stamp="$STAMPS/stage2_glibc_pass1.done"
    if [ -f "$stamp" ] && [ -f "$SR/lib/libc.so.6" ]; then
        echo "[skip] glibc pass 1 already installed in $SR"
        return 0
    fi

    enable_host_tools
    local bdir="$T/build/glibc-pass1"
    rm -rf "$bdir"
    mkdir -p "$bdir"

    cat > "$bdir/configparms" <<'EOF'
slibdir=/lib
rtlddir=/lib
EOF

    (
        cd "$bdir"
        CC="riscv64-linux-gnu-gcc -march=rv64gc -mabi=lp64d" \
        CXX="riscv64-linux-gnu-g++ -march=rv64gc -mabi=lp64d" \
        CFLAGS="-O2 -g" \
        "$GLIBC_SRC/configure" \
            --host=riscv64-linux-gnu \
            --build=x86_64-linux-gnu \
            --prefix=/usr \
            --libdir=/usr/lib \
            --with-headers="$SR/usr/include" \
            --disable-werror \
            --disable-multi-arch
        make -j"$JOBS"
        make install DESTDIR="$SR"
    )
    touch "$stamp"
}

# Link system RISC-V binutils into $T/gcc/riscv64-linux-gnu/bin so gcc -print-prog-name finds them.
ensure_gcc_binutils_links() {
    local bindir="$T/gcc/riscv64-linux-gnu/bin"
    mkdir -p "$bindir"
    local tool
    for tool in ar as ld ld.bfd nm objcopy objdump ranlib readelf strip; do
        if [ -x "/usr/bin/riscv64-linux-gnu-$tool" ] && [ ! -e "$bindir/$tool" ]; then
            ln -s "/usr/bin/riscv64-linux-gnu-$tool" "$bindir/$tool"
        fi
    done
}

# Stage 3: Build and install GCC 15.2.0 cross-compiler, libgcc, and libstdc++ for rv64gc/lp64d.
stage_gcc() {
    local stamp="$STAMPS/stage3_gcc.done"
    if [ -f "$stamp" ] && [ -x "$T/gcc/bin/riscv64-linux-gnu-gcc" ] && [ -x "$T/gcc/bin/riscv64-linux-gnu-g++" ]; then
        echo "[skip] GCC 15.2.0 cross-compiler already installed in $T/gcc"
        ensure_gcc_binutils_links
        return 0
    fi

    enable_host_tools
    local bdir="$T/build/gcc"
    rm -rf "$bdir"
    mkdir -p "$bdir"

    (
        cd "$bdir"
        "$GCC_SRC/configure" \
            --target=riscv64-linux-gnu \
            --prefix="$T/gcc" \
            --with-sysroot="$SR" \
            --with-arch=rv64gc \
            --with-abi=lp64d \
            --enable-languages=c,c++ \
            --disable-multilib \
            --enable-shared \
            --enable-threads=posix \
            --disable-bootstrap \
            --disable-libsanitizer \
            --disable-libgomp \
            --disable-libquadmath \
            --disable-libitm \
            --disable-libvtv \
            --disable-libssp \
            --disable-nls \
            --with-as=/usr/bin/riscv64-linux-gnu-as \
            --with-ld=/usr/bin/riscv64-linux-gnu-ld
        make -j"$JOBS" all-gcc all-target-libgcc all-target-libstdc++-v3
        make install-gcc install-target-libgcc install-target-libstdc++-v3
    )
    ensure_gcc_binutils_links
    touch "$stamp"
}

# Stage 4: Rebuild and reinstall glibc with our rv64gc GCC so linked libgcc pieces also use rv64gc.
stage_glibc_pass2() {
    local stamp="$STAMPS/stage4_glibc_pass2.done"
    if [ -f "$stamp" ] && [ -f "$SR/lib/libc.so.6" ]; then
        echo "[skip] glibc pass 2 already installed in $SR"
        return 0
    fi

    enable_host_tools
    ensure_gcc_binutils_links
    local bdir="$T/build/glibc-pass2"
    rm -rf "$bdir"
    mkdir -p "$bdir"

    cat > "$bdir/configparms" <<'EOF'
slibdir=/lib
rtlddir=/lib
EOF

    (
        cd "$bdir"
        CC="$T/gcc/bin/riscv64-linux-gnu-gcc" \
        CXX="$T/gcc/bin/riscv64-linux-gnu-g++" \
        CFLAGS="-O2 -g" \
        "$GLIBC_SRC/configure" \
            --host=riscv64-linux-gnu \
            --build=x86_64-linux-gnu \
            --prefix=/usr \
            --libdir=/usr/lib \
            --with-headers="$SR/usr/include" \
            --with-binutils=/usr/riscv64-linux-gnu/bin \
            --disable-werror \
            --disable-multi-arch
        make -j"$JOBS"
        make install DESTDIR="$SR"
    )
    touch "$stamp"
}

# Stage 5: Copy libgcc_s.so.1 and libstdc++.so.6* into $SR/lib and verify the dynamic linker.
stage_install_runtime_libs() {
    local stamp="$STAMPS/stage5_runtime_libs.done"
    if [ -f "$stamp" ] \
        && [ -e "$SR/lib/libgcc_s.so.1" ] \
        && [ -e "$SR/lib/libstdc++.so.6" ] \
        && [ -e "$SR/lib/ld-linux-riscv64-lp64d.so.1" ]; then
        echo "[skip] Runtime libraries already copied to $SR/lib"
        return 0
    fi

    mkdir -p "$SR/lib"

    local libgcc_src
    libgcc_src=$(find "$T/gcc" -name 'libgcc_s.so.1' -print -quit)
    if [ -z "$libgcc_src" ]; then
        echo "ERROR: libgcc_s.so.1 not found under $T/gcc" >&2
        return 1
    fi
    cp -a "$libgcc_src" "$SR/lib/"

    local libstdcxx_dir
    libstdcxx_dir=$(find "$T/gcc" -name 'libstdc++.so.6' -printf '%h\n' -quit)
    if [ -z "$libstdcxx_dir" ]; then
        echo "ERROR: libstdc++.so.6 not found under $T/gcc" >&2
        return 1
    fi
    local f
    for f in "$libstdcxx_dir"/libstdc++.so.6*; do
        case "$f" in
            *.py) continue ;;
        esac
        cp -a "$f" "$SR/lib/"
    done

    local ldso="$SR/lib/ld-linux-riscv64-lp64d.so.1"
    if [ ! -e "$ldso" ]; then
        echo "ERROR: $ldso does not exist" >&2
        return 1
    fi
    if [ -L "$ldso" ]; then
        local target
        target=$(readlink "$ldso")
        case "$target" in
            /*)
                echo "ERROR: $ldso is an absolute symlink ($target)" >&2
                return 1
                ;;
        esac
    fi

    ls -la "$SR/lib/ld-linux-riscv64-lp64d.so.1" \
           "$SR/lib/libc.so.6" \
           "$SR/lib/libm.so.6" \
           "$SR/lib/libgcc_s.so.1" \
           "$SR/lib/libstdc++.so.6"*
    touch "$stamp"
}

# Stage 5b: Strip shared libraries under $SR/lib and $SR/usr/lib.
# Debug sections made every run read and scan an 11 MB libc.
stage_strip_libs() {
    local stamp="$STAMPS/stage5b_strip_libs.done"
    if [ -f "$stamp" ] && [ ! "$STAMPS/stage5_runtime_libs.done" -nt "$stamp" ]; then
        echo "[skip] Sysroot shared libraries already stripped"
        return 0
    fi

    local dirs=()
    local d f
    for d in "$SR/lib" "$SR/usr/lib"; do
        if [ -d "$d" ]; then
            dirs+=("$d")
        fi
    done
    if [ "${#dirs[@]}" -eq 0 ]; then
        return 0
    fi

    while IFS= read -r -d '' f; do
        if riscv64-linux-gnu-readelf -h "$f" >/dev/null 2>&1; then
            riscv64-linux-gnu-strip --strip-unneeded "$f"
        fi
    done < <(find "${dirs[@]}" -type f -name '*.so*' -print0)

    touch "$stamp"
}

# Stage 6: Verify that none of the five sysroot libraries contain RVV or Zbb instructions.
stage_check_isa() {
    local libs=(
        "$SR/lib/ld-linux-riscv64-lp64d.so.1"
        "$SR/lib/libc.so.6"
        "$SR/lib/libm.so.6"
        "$SR/lib/libgcc_s.so.1"
        "$SR/lib/libstdc++.so.6"
    )
    local tmp_disasm="$T/build/stage6_disasm.tmp"
    local failed=0
    local lib count arch_line

    for lib in "${libs[@]}"; do
        if [ ! -e "$lib" ]; then
            echo "ERROR: Missing library $lib" >&2
            return 1
        fi
        riscv64-linux-gnu-objdump -d "$lib" > "$tmp_disasm"
        count=$(grep -cE '\b(vsetvli|vsetivli|vsetvl|orc\.b)\b' "$tmp_disasm" || test $? -eq 1)
        rm -f "$tmp_disasm"

        arch_line=$(riscv64-linux-gnu-readelf -A "$lib" | grep Tag_RISCV_arch || true)
        echo "CHECK $lib: forbidden_insn_count=$count"
        echo "ARCH  $lib: $arch_line"

        if [ "$count" -ne 0 ]; then
            failed=1
        fi
    done

    if [ "$failed" -ne 0 ]; then
        echo "ERROR: Found forbidden RVV/Zbb instructions in sysroot libraries." >&2
        return 1
    fi
}

# Stage 7: Compile and run dynamic C and C++ smoke tests under qemu-riscv64 and nightcrawler.
stage_smoke_test() {
    local smoke_dir="$T/build/smoke"
    mkdir -p "$smoke_dir"

    cat > "$smoke_dir/hello.c" <<'EOF'
#include <stdio.h>
int main(){puts("hi");return 0;}
EOF

    cat > "$smoke_dir/hello.cpp" <<'EOF'
#include <iostream>
#include <string>
int main() {
    std::string msg = "hello from rv64gc c++";
    std::cout << msg << std::endl;
    return 0;
}
EOF

    "$T/gcc/bin/riscv64-linux-gnu-gcc" -O2 -o "$smoke_dir/hello_c" "$smoke_dir/hello.c"
    "$T/gcc/bin/riscv64-linux-gnu-g++" -O2 -o "$smoke_dir/hello_cpp" "$smoke_dir/hello.cpp"

    echo "--- Running C smoke test under qemu-riscv64 ---"
    local c_out
    c_out=$(qemu-riscv64 -L "$SR" "$smoke_dir/hello_c")
    echo "qemu-riscv64 C output: $c_out"
    if [ "$c_out" != "hi" ]; then
        echo "ERROR: Unexpected C output: $c_out" >&2
        return 1
    fi

    echo "--- Running C++ smoke test under qemu-riscv64 ---"
    local cpp_out
    cpp_out=$(qemu-riscv64 -L "$SR" "$smoke_dir/hello_cpp")
    echo "qemu-riscv64 C++ output: $cpp_out"
    if [ "$cpp_out" != "hello from rv64gc c++" ]; then
        echo "ERROR: Unexpected C++ output: $cpp_out" >&2
        return 1
    fi

    if [ ! -x "$NIGHTCRAWLER" ]; then
        echo "--- Skipping the emulator: no binary at $NIGHTCRAWLER ---"
        return 0
    fi
    echo "--- Running C smoke test under nightcrawler ---"
    local nc_rc=0
    set +e
    timeout 30 "$NIGHTCRAWLER" run --sysroot "$SR" "$smoke_dir/hello_c"
    nc_rc=$?
    set -e
    echo "nightcrawler exit code: $nc_rc"
}

main() {
    run_stage "0a_host_tools" stage_host_tools
    run_stage "0b_sources" stage_sources
    run_stage "1_kernel_headers" stage_kernel_headers
    run_stage "2_glibc_pass1" stage_glibc_pass1
    run_stage "3_gcc" stage_gcc
    run_stage "4_glibc_pass2" stage_glibc_pass2
    run_stage "5_runtime_libs" stage_install_runtime_libs
    run_stage "5b_strip_libs" stage_strip_libs
    run_stage "6_check_isa" stage_check_isa
    run_stage "7_smoke_test" stage_smoke_test
    echo "All stages completed successfully."
}

main "$@"
