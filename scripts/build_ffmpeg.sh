#!/bin/sh
# SPDX-License-Identifier: LGPL-2.1-or-later
# build_ffmpeg.sh - build jellyfin-ffmpeg with the h264_cuda encoder
#
# Minimal configuration for testing: NVDEC/CUVID, the CUDA filters
# (compiled with clang like Jellyfin does: --enable-cuda-llvm), NVENC (to
# compare on GPUs that have it) and h264_cuda. Output: build/ffmpeg/ffmpeg
#
# Needs: clang (>= 15), make, pkg-config, zlib headers. nasm is optional
# (without it, x86 assembly is disabled - irrelevant for GPU transcoding).
#
# PORTABLE=1: no autodetected libraries (X11/xcb, SDL, ALSA, ...), only libc,
# libm and zlib -> the binary also runs on headless servers without clang
# (copy build/ffmpeg-portable/ffmpeg). Output: build/ffmpeg-portable/
set -e
here=$(cd "$(dirname "$0")/.." && pwd)
src="$here/third_party/jellyfin-ffmpeg"
out="$here/build/ffmpeg"
extra=""
if [ "${PORTABLE:-0}" = 1 ]; then
    out="$here/build/ffmpeg-portable"
    extra="--disable-autodetect"
fi
[ -d "$src" ] || "$here/scripts/setup_deps.sh"
"$here/scripts/integrate_ffmpeg.sh" "$src"
mkdir -p "$out"
asm=""
command -v nasm > /dev/null || asm="--disable-x86asm"
cd "$out"
if [ ! -f config.h ] || [ "$src/configure" -nt config.h ]; then
    PKG_CONFIG_PATH="$here/third_party/prefix/lib/pkgconfig" "$src/configure" \
        --prefix="$here/build/ffmpeg-install" --disable-doc --disable-debug $asm $extra \
        --enable-ffnvcodec --enable-cuda --enable-cuda-llvm --enable-cuvid --enable-nvdec \
        --enable-nvenc --enable-zlib > configure.log
fi
grep -q 'CONFIG_H264_CUDA_ENCODER 1' config_components.h || {
    echo "h264_cuda is not enabled, see $out/configure.log" >&2; exit 1; }
make -j"$(nproc)" ffmpeg ffprobe > make.log 2>&1 || { tail -30 make.log; exit 1; }
echo "built $out/ffmpeg"
