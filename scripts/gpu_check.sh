#!/bin/bash
# SPDX-License-Identifier: LGPL-2.1-or-later
# gpu_check.sh - everything worth knowing on a new GPU (e.g. GT 1030)
#
#  1. GPU / driver information
#  2. builds the standalone encoder (make)
#  3. bit exactness suite (encoder reconstruction == FFmpeg decoder output)
#  4. encoder speed at 720p and 1080p (Big Buck Bunny, 300 frames)
#  5. if build/ffmpeg/ffmpeg exists: full GPU pipeline NVDEC -> scale_cuda ->
#     h264_cuda like Jellyfin runs it, with the achieved transcoding speed
#
# usage: scripts/gpu_check.sh [workdir]   (results also go to workdir/report.txt)
set -u
here=$(cd "$(dirname "$0")/.." && pwd)
work=${1:-$here/build/gpu_check}
mkdir -p "$work"
report="$work/report.txt"
FFMPEG=${FFMPEG:-ffmpeg}
exec > >(tee "$report") 2>&1

echo "=== GPU"
nvidia-smi --query-gpu=name,driver_version,memory.total,clocks.max.sm,pcie.link.width.current --format=csv 2>&1
echo
echo "=== build"
cli="$here/build/cuh264_cli"
if command -v clang > /dev/null; then
    make -C "$here" -s 2>&1 | tail -5
else
    echo "no clang: using the prebuilt $cli (PTX is GPU independent)"
fi
[ -x "$cli" ] || { echo "build failed"; exit 1; }

echo
echo "=== bit exactness"
"$here/scripts/test_bitexact.sh" "$work/bitexact" | tail -20

clip="$work/bbb1080_10s.mp4"
if [ ! -f "$clip" ]; then
    curl -sSfL --max-time 300 -o "$clip" \
        "https://test-videos.co.uk/vids/bigbuckbunny/mp4/h264/1080/Big_Buck_Bunny_1080_10s_30MB.mp4" ||
        { echo "download of the test clip failed"; exit 1; }
fi
[ -f "$work/bbb1080.y4m" ] || $FFMPEG -v error -i "$clip" -frames:v 300 -pix_fmt yuv420p "$work/bbb1080.y4m"
[ -f "$work/bbb720.y4m" ] || $FFMPEG -v error -i "$clip" -frames:v 300 -vf scale=1280:720 -pix_fmt yuv420p "$work/bbb720.y4m"

echo
echo "=== encoder speed (frames already on the GPU, like in FFmpeg)"
for res in 720 1080; do
    rate=3M; buf=6M
    [ $res = 1080 ] && { rate=6M; buf=12M; }
    printf "%5sp @ %s: " $res $rate
    "$cli" --device-input -b $rate --maxrate $rate --bufsize $buf -g 90 "$work/bbb$res.y4m" "$work/out$res.h264" 2>&1 | tail -1
done
echo
echo "=== per stage profile, 1080p"
CUH264_PROFILE=1 "$cli" --device-input -b 6M -g 90 -n 150 "$work/bbb1080.y4m" /dev/null 2>&1 | sed -n '/profile/,$p'
echo
echo "=== kernel resources"
CUH264_KERNELS=1 "$cli" -q 26 -n 1 "$work/bbb720.y4m" /dev/null 2>&1 | sed -n '/^kernel/,/^hpel/p'

ff="$here/build/ffmpeg/ffmpeg"
[ -x "$ff" ] || ff="$here/build/ffmpeg-portable/ffmpeg"
if [ -x "$ff" ]; then
    echo
    echo "=== FFmpeg full GPU pipeline (NVDEC -> scale_cuda -> h264_cuda), Jellyfin style HLS"
    hls="$work/hls"
    mkdir -p "$hls"
    for res in 720 1080; do
        w=1280; h=720; rate=3616000
        [ $res = 1080 ] && { w=1920; h=1080; rate=7232000; }
        "$ff" -hide_banner -init_hw_device cuda=cu:0 -filter_hw_device cu -hwaccel cuda \
            -hwaccel_output_format cuda -hwaccel_flags +unsafe_output -i "$clip" -map 0:0 \
            -codec:v:0 h264_cuda -b:v $rate -maxrate $rate -bufsize $((2 * rate)) -profile:v:0 high \
            -g:v:0 90 -keyint_min:v:0 90 -force_key_frames:0 "expr:gte(t,n_forced*3)" \
            -vf "scale_cuda=w=$w:h=$h:format=yuv420p" -an -f hls -hls_time 3 -hls_segment_type fmp4 \
            -hls_fmp4_init_filename "init$res.mp4" -hls_segment_filename "$hls/seg$res-%d.mp4" \
            -hls_playlist_type vod -hls_list_size 0 -y "$hls/main$res.m3u8" 2>&1 |
            tr '\r' '\n' | grep -E '^frame=' | tail -1 | sed "s/^/${res}p: /"
    done
fi
echo
echo "report: $report"
