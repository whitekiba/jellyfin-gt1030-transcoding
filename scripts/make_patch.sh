#!/bin/sh
# SPDX-License-Identifier: LGPL-2.1-or-later
# make_patch.sh - write the h264_cuda encoder as a patch for jellyfin-ffmpeg
#
# The patch is relative to jellyfin-ffmpeg with all of Jellyfin's
# debian/patches applied (the baseline commit created by setup_deps.sh), so
# it can be appended to debian/patches/series as the last entry. It carries
# a DEP-3 header and no repository specific "index" lines.
# Output: ffmpeg/patches/0200-add-h264-cuda-encoder.patch
set -e
here=$(cd "$(dirname "$0")/.." && pwd)
src="$here/third_party/jellyfin-ffmpeg"
out="$here/ffmpeg/patches/0200-add-h264-cuda-encoder.patch"
"$here/scripts/integrate_ffmpeg.sh" "$src" > /dev/null
mkdir -p "$(dirname "$out")"
cd "$src"
git add -A libavcodec/cuh264 libavcodec/h264_cudaenc.c libavcodec/Makefile libavcodec/allcodecs.c configure
{
    cat <<'EOF'
Description: Add h264_cuda, an H.264 encoder running on CUDA cores
 For NVIDIA GPUs without a usable NVENC block (e.g. GeForce GT 1030): motion
 estimation, intra prediction, transform, quantisation, reconstruction,
 deblocking and CAVLC entropy coding run as CUDA kernels; the CPU only writes
 the parameter sets and slice headers and runs the rate control.
 .
 The encoder takes AV_PIX_FMT_CUDA frames (NV12 / YUV420P) from NVDEC and the
 CUDA filters as well as NV12 / YUV420P frames in system memory. It is built
 with the same switches as the CUDA filters (--enable-ffnvcodec plus
 --enable-cuda-llvm or --enable-cuda-nvcc) and adds no new dependencies.
 .
 Bitstream: H.264 with CAVLC, P slices with one reference picture, no
 B-frames, Constrained Baseline coding tools (signalled as Main or High on
 request), POC type 2.
 .
 Apply on top of jellyfin-ffmpeg's debian/patches (append to the series).
Forwarded: no
---
EOF
    git diff --cached --src-prefix=FFmpeg.orig/ --dst-prefix=FFmpeg/ HEAD -- \
        configure libavcodec/Makefile libavcodec/allcodecs.c libavcodec/h264_cudaenc.c libavcodec/cuh264 |
        sed '/^index [0-9a-f]\{7,\}\.\.[0-9a-f]\{7,\}/d'
} > "$out"
git reset -q
echo "wrote $out ($(grep -c '^+++ ' "$out") files)"
