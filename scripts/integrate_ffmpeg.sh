#!/bin/sh
# SPDX-License-Identifier: LGPL-2.1-or-later
# integrate_ffmpeg.sh <ffmpeg or jellyfin-ffmpeg source tree>
#
# Copies the cuh264 encoder into an FFmpeg source tree and registers it as
# encoder "h264_cuda". Idempotent: running it again only refreshes the files.
#
# Result in the tree:
#   libavcodec/h264_cudaenc.c          FFCodec wrapper
#   libavcodec/cuh264/                 encoder core + CUDA kernels
#   libavcodec/cuh264/Makefile         objects (kernels -> PTX via NVCC/clang)
#   configure, libavcodec/Makefile, libavcodec/allcodecs.c  registration
set -e
here=$(cd "$(dirname "$0")/.." && pwd)
ff=${1:?usage: $0 <ffmpeg-source-dir>}
test -f "$ff/libavcodec/allcodecs.c" || { echo "not an FFmpeg tree: $ff" >&2; exit 1; }

mkdir -p "$ff/libavcodec/cuh264"
cp "$here/src/cuh264enc.c" "$here/src/cuh264enc.h" "$here/src/cuh264_common.h" \
   "$here/src/cuh264_tables.h" "$here/src/cuh264_kernels.cu" "$ff/libavcodec/cuh264/"
cp "$here/ffmpeg/libavcodec/h264_cudaenc.c" "$ff/libavcodec/"

cat > "$ff/libavcodec/cuh264/Makefile" <<'EOF'
clean::
		$(RM) $(CLEANSUFFIXES:%=libavcodec/cuh264/%)

OBJS-$(CONFIG_H264_CUDA_ENCODER)    += cuh264/cuh264enc.o cuh264/cuh264_kernels.ptx.o
EOF

# libavcodec/Makefile
if ! grep -q 'CONFIG_H264_CUDA_ENCODER' "$ff/libavcodec/Makefile"; then
    sed -i 's|^OBJS-$(CONFIG_H264_NVENC_ENCODER) .*|&\nOBJS-$(CONFIG_H264_CUDA_ENCODER)       += h264_cudaenc.o|' \
        "$ff/libavcodec/Makefile"
    sed -i 's|^include $(SRC_PATH)/libavcodec/vvc/Makefile|&\ninclude $(SRC_PATH)/libavcodec/cuh264/Makefile|' \
        "$ff/libavcodec/Makefile"
fi

# allcodecs.c: at the end of the hardware section so it never becomes the
# default H.264 encoder by accident
if ! grep -q 'ff_h264_cuda_encoder' "$ff/libavcodec/allcodecs.c"; then
    sed -i 's|^extern const FFCodec ff_vvc_qsv_decoder;|&\nextern const FFCodec ff_h264_cuda_encoder;|' \
        "$ff/libavcodec/allcodecs.c"
fi

# configure: same dependencies as the CUDA filters (scale_cuda etc.)
if ! grep -q '^h264_cuda_encoder_deps' "$ff/configure"; then
    sed -i 's|^h264_nvenc_encoder_deps="nvenc"|&\nh264_cuda_encoder_deps="ffnvcodec"\nh264_cuda_encoder_deps_any="cuda_nvcc cuda_llvm"|' \
        "$ff/configure"
fi

grep -q 'CONFIG_H264_CUDA_ENCODER' "$ff/libavcodec/Makefile"
grep -q 'cuh264/Makefile' "$ff/libavcodec/Makefile"
grep -q 'ff_h264_cuda_encoder' "$ff/libavcodec/allcodecs.c"
grep -q '^h264_cuda_encoder_deps_any' "$ff/configure"
echo "h264_cuda integrated into $ff"
