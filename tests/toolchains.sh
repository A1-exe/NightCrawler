#!/bin/sh
# Download the cross compilers that the end-to-end tests use. Most of them come
# from toolchains.bootlin.com. Debian supplies those for MIPS with 64-bit
# pointers. They unpack into target/toolchains, without root.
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

DEBIAN=https://deb.debian.org/debian

[ $# -gt 0 ] || set -- aarch64 armv7-eabihf x86-64 x86-i686 mips32 mips32el mips64 mips64el mips64el-n32 riscv32-ilp32d

# Unpack the packages of one Debian cross compiler, and wrap its tools so that
# they find their libraries and their system headers
debian() {
    arch=$1 triple=$1-linux-gnuabi64 part=$1.part
    mkdir "$part"
    [ -f Packages ] || curl -fsSL "$DEBIAN/dists/trixie/main/binary-amd64/Packages.xz" | xz -dc > Packages
    for package in gcc-14-$triple cpp-14-$triple binutils-$triple libc6-$arch-cross libc6-dev-$arch-cross \
        linux-libc-dev-$arch-cross libgcc-14-dev-$arch-cross libgcc-s1-$arch-cross libsframe1
    do
        entry=$(sed -n "/^Package: $package\$/,/^\$/p" Packages)
        file=$(echo "$entry" | sed -n 's/^Filename: //p')
        curl -fsSL -o "$part/package.deb" "$DEBIAN/$file"
        echo "$(echo "$entry" | sed -n 's/^SHA256: //p')  $part/package.deb" | sha256sum -c --quiet
        dpkg-deb -x "$part/package.deb" "$part"
        rm "$part/package.deb"
    done
    prefix=$arch-buildroot-linux-gnu
    mkdir -p "$part/bin" "$part/$prefix"
    ln -s "../usr/$triple" "$part/$prefix/sysroot"
    for tool in "$part/usr/bin/$triple-"*; do
        name=${tool##*/$triple-} options=
        case $name in gcc-14 | cpp-14) options='--sysroot="$root"' ;; esac
        wrapper=$part/bin/$prefix-${name%-14}
        cat > "$wrapper" <<END
#!/bin/sh
root=\$(cd "\$(dirname "\$0")/.." && pwd)
LD_LIBRARY_PATH=\$root/usr/lib/x86_64-linux-gnu exec "\$root/usr/bin/$triple-$name" $options "\$@"
END
        chmod +x "$wrapper"
    done
    mv "$part" "$arch"
}

for arch in "$@"; do
    if [ -d "$arch" ]; then
        echo "$arch: present"
        continue
    fi
    echo "$arch: downloading"
    case $arch in mips64 | mips64el)
        debian "$arch"
        continue ;;
    esac
    name=$arch--$RELEASE file=$name.tar.xz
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
