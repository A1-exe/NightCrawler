#!/bin/bash
# Build one target of the Fuzz Week demo for one architecture.
#
#   demo/fuzzweek/build.sh <target> <architecture>
#
# The script downloads the source once, compares its SHA-256 sum with the one
# below, and prints the path of the finished program. Sources and object files
# stay in target/fuzzweek. The compilers come from tests/toolchains.sh.
set -eu -o pipefail
cd "$(dirname "$0")/../.."
. demo/toolchains.sh

name=$1 arch=$2
GNU=https://ftp.gnu.org/gnu/binutils
TIFF=https://download.osgeo.org/libtiff
XML=https://download.gnome.org/sources/libxml2/2.9
case $name in
    objdump-2.24) url=$GNU/binutils-2.24.tar.bz2 sum=e5e8c5be9664e7f7f96e0d09919110ab5ad597794f5b1809871177a0f0f14137 ;;
    objdump-2.34) url=$GNU/binutils-2.34.tar.xz sum=f00b0e8803dc9bab1e2165bd568528135be734df3fabf8d0161828cd56028952 ;;
    tiff-4.0.4) url=$TIFF/tiff-4.0.4.tar.gz sum=8cb1d90c96f61cdfc0bcf036acc251c9dbe6320334da941c7a83cfe1576ef890 ;;
    xml-2.9.2) url=$XML/libxml2-2.9.2.tar.xz sum=edd7a2fed2eb832a094992aec61f1c41167a095dd8ce7f3e29db42c539eb4ff2 ;;
    *) echo "Unknown target '$name'" >&2; exit 1 ;;
esac

names=$(toolchain "$arch")
read -r directory prefix <<< "$names"
compiler=$(ls -d "$PWD/target/toolchains/$directory/bin/$prefix"-buildroot-*gcc 2>/dev/null | head -1 || true)
[ -n "$compiler" ] || { echo "No compiler for $arch. Run tests/toolchains.sh $directory" >&2; exit 1; }

root=$PWD here=$PWD/demo/fuzzweek
work=$PWD/target/fuzzweek/$arch/$name
source=$PWD/target/fuzzweek/src/$(basename "${url%.tar.*}")
program=demo/build/fuzzweek/$arch/$name
if [ -x "$program" ] && [ "$program" -nt "$0" ] && [ "$program" -nt "$here/${name%%-*}.c" ]; then echo "$program"; exit; fi

# Unpack into a directory of its own, and give it the final name last
if [ ! -d "$source" ]; then
    archive=target/fuzzweek/$(basename "$url") part=$source.$$
    mkdir -p "$part"
    [ -f "$archive" ] || { curl -fsSL -o "$archive.$$" "$url" && mv "$archive.$$" "$archive"; }
    echo "$sum  $archive" | sha256sum -c --quiet >&2
    tar -xf "$archive" -C "$part" --strip-components=1
    # Old copies of this script reject names of newer architectures. The names
    # below have the full form already, so nothing remains to be done.
    for config in "$part"/config.sub "$part"/config/config.sub; do
        [ ! -f "$config" ] || printf '#!/bin/sh\necho "$1"\n' > "$config"
    done
    mv "$part" "$source"
fi

echo "Building $name for $arch" >&2
mkdir -p "$work" "$(dirname "$program")"
export MAKEFLAGS="-j${JOBS:-$(nproc)}"
CFLAGS="-O2 -g -std=gnu11 -w"
host=$(basename "${compiler%-gcc}")
# At the end, because some toolchains bring their own copies of common programs
export PATH="$PATH:$(dirname "$compiler")"
build() {
    cd "$work"
    set -x
    case $name in
        objdump-*)
            # The seeds are x86-64 files, like the ones that gamozo took from /usr/bin
            "$source/configure" --build=x86_64-pc-linux-gnu --host="$host" --target=x86_64-pc-linux-gnu \
                CC="$compiler" CFLAGS="$CFLAGS" --disable-nls --disable-werror --disable-shared --disable-plugins \
                --disable-gdb --disable-ld --disable-gold --disable-gas --disable-gprof
            make MAKEINFO=true all-binutils
            cp binutils/objdump "$root/$program" ;;
        tiff-*)
            # Without the libraries for compressed data that not every sysroot has
            "$source/configure" --build=x86_64-pc-linux-gnu --host="$host" CC="$compiler" CFLAGS="$CFLAGS" \
                --disable-shared --disable-cxx --disable-zlib --disable-jpeg --disable-old-jpeg --disable-lzma \
                --disable-jbig --disable-webp --disable-zstd
            make -C port
            make -C libtiff
            "$compiler" $CFLAGS -I libtiff -I "$source/libtiff" -o "$root/$program" "$here/tiff.c" libtiff/.libs/libtiff.a -lm ;;
        xml-*)
            "$source/configure" --build=x86_64-pc-linux-gnu --host="$host" CC="$compiler" CFLAGS="$CFLAGS" \
                --disable-shared --without-python --without-zlib --without-lzma --without-iconv --without-icu \
                --without-threads --without-http --without-ftp
            make libxml2.la
            "$compiler" $CFLAGS -I include -I "$source/include" -o "$root/$program" "$here/xml.c" .libs/libxml2.a -lm ;;
    esac
}
# In a condition, `set -e` would have no effect inside of the function
set +e
(set -e; build) > "$work/log" 2>&1
status=$?
set -e
if [ $status != 0 ]; then
    tail -20 "$work/log" >&2
    echo "The build failed. $work/log has the details" >&2
    exit 1
fi
echo "$program"
