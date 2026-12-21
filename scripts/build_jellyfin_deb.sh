#!/bin/bash
# SPDX-License-Identifier: LGPL-2.1-or-later
# build_jellyfin_deb.sh [release] [arch]
#
# Builds the official jellyfin-ffmpeg Debian package (same Docker based
# build Jellyfin uses for its releases) with the h264_cuda patch appended to
# debian/patches. Result: build/jellyfin-deb/<release>/*.deb
#
# Steps of jellyfin-ffmpeg's ./build, without its dependency on mmv.
set -euo pipefail
release=${1:-trixie}
arch=${2:-amd64}
here=$(cd "$(dirname "$0")/.." && pwd)
tag=${JFF_TAG:-v8.1.3-2}
src="$here/third_party/jellyfin-ffmpeg-deb"
out="$here/build/jellyfin-deb/$release"
patch="$here/ffmpeg/patches/0200-add-h264-cuda-encoder.patch"

case $release in
    bookworm) distro=debian:bookworm; gcc=12; llvm=19; spirv=15 ;;
    trixie)   distro=debian:trixie;   gcc=14; llvm=19; spirv=19 ;;
    noble)    distro=ubuntu:noble;    gcc=13; llvm=20; spirv=20 ;;
    *) echo "unsupported release $release" >&2; exit 1 ;;
esac

if [ ! -d "$src" ]; then
    git clone -q --depth 1 --branch "$tag" https://github.com/jellyfin/jellyfin-ffmpeg.git "$src"
fi
cp "$patch" "$src/debian/patches/"
grep -qx "$(basename "$patch")" "$src/debian/patches/series" || basename "$patch" >> "$src/debian/patches/series"
if ! head -1 "$src/debian/changelog" | grep -q cuh264; then
    ver=$(head -1 "$src/debian/changelog" | sed 's/.*(\(.*\)).*/\1/')
    { printf 'jellyfin-ffmpeg (%s+cuh264.1) unstable; urgency=medium\n\n' "$ver"
      printf '  * Add h264_cuda: H.264 encoder on CUDA cores for GPUs without NVENC\n\n'
      printf ' -- cuh264 test build <noreply@localhost>  %s\n\n' "$(date -R)"
      cat "$src/debian/changelog"; } > "$src/debian/changelog.new"
    mv "$src/debian/changelog.new" "$src/debian/changelog"
fi

cd "$src"
image="jellyfin-ffmpeg-build-$release"
make -f Dockerfile.make DISTRO="$distro" GCC_VER=$gcc LLVM_VER=$llvm LLVMSPIRVLIB_VER=$spirv ARCH=$arch
docker build . -t "$image"
make -f Dockerfile.make clean
mkdir -p "$out"
docker run --rm -e "RELEASE=$distro" -v "$out:/dist" "$image"
# the build runs as root inside the container
docker run --rm -v "$out:/dist" "$distro" chown -R "$(id -u):$(id -g)" /dist
find "$out" -name '*.deb' -printf '%f %s\n'
