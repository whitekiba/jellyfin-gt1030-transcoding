#!/bin/sh
# SPDX-License-Identifier: LGPL-2.1-or-later
# cuh264 test wrapper for an unmodified Jellyfin server.
#
# With hardware acceleration "NVIDIA NVENC", Jellyfin builds a complete CUDA
# pipeline (NVDEC -> scale_cuda/tonemap_cuda -> h264_nvenc). GPUs without
# NVENC (e.g. GeForce GT 1030) fail at the encoder. This wrapper replaces
# h264_nvenc by h264_cuda, which accepts the same CUDA frames; every other
# argument is passed through unchanged (h264_cuda ignores NVENC-only options
# such as -preset p1 with a warning).
#
# Install: real binary as ffmpeg.real next to this script, this script as
# ffmpeg. Jellyfin's HEVC/AV1 encoding must stay disabled.
real="$(dirname "$0")/ffmpeg.real"
for arg do
    shift
    case $arg in
        h264_nvenc) set -- "$@" h264_cuda ;;
        *) set -- "$@" "$arg" ;;
    esac
done
exec "$real" "$@"
