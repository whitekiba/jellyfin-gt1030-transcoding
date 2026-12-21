#!/bin/sh
# SPDX-License-Identifier: LGPL-2.1-or-later
# quality.sh <encoded file> <reference (y4m or anything ffmpeg reads)>
# Prints bitrate-independent quality numbers (PSNR / SSIM), frames are paired
# by index, not by timestamp.
enc="$1"
ref="$2"
FFMPEG=${FFMPEG:-ffmpeg}
$FFMPEG -hide_banner -nostats -i "$enc" -i "$ref" -lavfi \
  "[0:v]settb=1/25,setpts=N,format=yuv420p[a];[1:v]settb=1/25,setpts=N,format=yuv420p[b];[a]split[a1][a2];[b]split[b1][b2];[a1][b1]psnr;[a2][b2]ssim" \
  -f null - 2>&1 | grep -E 'Parsed_(psnr|ssim)' | sed 's/.*\] //'
