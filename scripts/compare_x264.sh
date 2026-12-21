#!/bin/sh
# SPDX-License-Identifier: LGPL-2.1-or-later
# compare_x264.sh <clip.y4m> <bitrate, e.g. 4M> [gop] [frames]
#
# Encodes a clip with cuh264 (standalone driver) and with libx264 in the
# presets Jellyfin typically uses, all with Jellyfin-like VBV settings
# (maxrate = bitrate, bufsize = 2 x bitrate), and prints bitrate, PSNR and
# SSIM. Needs an ffmpeg with libx264 (e.g. the distribution's ffmpeg).
set -u
here=$(cd "$(dirname "$0")/.." && pwd)
clip=$1
rate=$2
gop=${3:-120}
frames=${4:-200}
FFMPEG=${FFMPEG:-ffmpeg}
work=$(mktemp -d)
num=$(echo "$rate" | sed 's/[kKmM]$//')
case "$rate" in
    *M|*m) bits=$(echo "$num * 1000000" | bc) ;;
    *k|*K) bits=$(echo "$num * 1000" | bc) ;;
    *) bits=$num ;;
esac
buf=$(echo "$bits * 2" | bc)
fps=$(head -c 200 "$clip" | head -1 | tr ' ' '\n' | sed -n 's/^F//p' | awk -F: '{ printf "%.3f", $1 / $2 }')

report() { # name file seconds
    size=$(stat -c %s "$2")
    n=$($FFMPEG -v error -i "$2" -map 0:v -c copy -f null - -stats 2>&1 | sed -n 's/.*frame= *\([0-9]*\).*/\1/p' | tail -1)
    kbps=$(echo "$size * 8 * $fps / $n / 1000" | bc)
    q=$(FFMPEG=$FFMPEG "$here/scripts/quality.sh" "$2" "$clip")
    psnr=$(echo "$q" | sed -n 's/.*PSNR y:\([0-9.]*\).*/\1/p')
    ssim=$(echo "$q" | sed -n 's/.*SSIM Y:\([0-9.]*\).*/\1/p')
    printf "%-22s %8s kbit/s  PSNR-Y %6s dB  SSIM-Y %s  (%s s)\n" "$1" "$kbps" "$psnr" "$ssim" "$3"
}

t0=$(date +%s.%N)
"$here/build/cuh264_cli" -b "$bits" --maxrate "$bits" --bufsize "$buf" -g "$gop" -n "$frames" "$clip" "$work/cu.h264" 2>/dev/null
t1=$(date +%s.%N)
report "cuh264 (GPU)" "$work/cu.h264" "$(echo "$t1 - $t0" | bc)"

for preset in ultrafast superfast veryfast; do
    t0=$(date +%s.%N)
    $FFMPEG -v error -y -i "$clip" -frames:v "$frames" -c:v libx264 -preset $preset -b:v "$bits" \
        -maxrate "$bits" -bufsize "$buf" -g "$gop" -keyint_min "$gop" -sc_threshold 0 "$work/x_$preset.mp4"
    t1=$(date +%s.%N)
    report "x264 $preset" "$work/x_$preset.mp4" "$(echo "$t1 - $t0" | bc)"
done
rm -rf "$work"
