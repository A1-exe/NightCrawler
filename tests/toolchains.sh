#!/bin/sh
# Download the cross compilers that the end-to-end tests use. They come from
# toolchains.bootlin.com and unpack into target/toolchains, without root.
#
#   tests/toolchains.sh [architecture...]
#
# Without arguments, the script fetches all of them: about 1 GB to download and
# 4 GB on disk.
set -eu

cd "$(dirname "$0")/.."
mkdir -p target/toolchains
cd target/toolchains

SITE=https://toolchains.bootlin.com/downloads/releases/toolchains
RELEASE=glibc--stable-2026.08-1

[ $# -gt 0 ] || set -- aarch64 armv7-eabihf x86-64 x86-i686 mips32 mips32el mips64 mips64el-n32 riscv32-ilp32d

for arch in "$@"; do
    case $arch in
        # The only release with 64-bit pointers
        mips64) name=mips64--glibc--stable-2017.05-toolchains-1-1 file=$name.tar.bz2 ;;
        *) name=$arch--$RELEASE file=$name.tar.xz ;;
    esac
    if [ -d "$arch" ]; then
        echo "$arch: present"
        continue
    fi
    echo "$arch: downloading"
    curl -fsSL -o "$file" "$SITE/$arch/tarballs/$file"
    curl -fsSL -o "$name.sha256" "$SITE/$arch/tarballs/$name.sha256" || rm -f "$name.sha256"
    if [ -f "$name.sha256" ]; then
        expected=$(cut -d' ' -f1 "$name.sha256")
        actual=$(sha256sum "$file" | cut -d' ' -f1)
        if [ "$expected" != "$actual" ]; then
            echo "$arch: the checksum does not match" >&2
            exit 1
        fi
    else
        echo "$arch: the site offers no checksum"
    fi
    mkdir "$arch.part"
    tar -xf "$file" -C "$arch.part" --strip-components=1
    mv "$arch.part" "$arch"
    rm -f "$file" "$name.sha256"
done
