#!/bin/bash
# SPDX-License-Identifier: LGPL-2.1-or-later
# identity_check.sh <cli> <clipdir> [ref.md5]
# Regression check for changes that must not alter the output (e.g. speed
# optimisations): encodes a fixed set of clips / settings and prints the md5
# sums of the bitstreams. Save the output of a known good build as ref.md5,
# later runs report any difference - an exact change must not alter a bit.
# <clipdir> needs bbb1080.y4m and bbb720.y4m (e.g. from the work directory of
# scripts/gpu_check.sh), t360.y4m (any 360p clip) and park.y4m (any 720p50
# clip, e.g. park_joy from media.xiph.org).
set -u
cli=$1; dir=$2; ref=${3:-}
out=$(mktemp -d)
run() { # name clip args...
    local name=$1 clip=$2; shift 2
    "$cli" --device-input "$@" "$dir/$clip" "$out/$name.h264" > "$out/$name.log" 2>&1 || { echo "$name FAILED"; tail -3 "$out/$name.log"; return; }
    echo "$(md5sum < "$out/$name.h264" | cut -c1-32)  $name"
}
{
run bbb1080_abr   bbb1080.y4m -b 6M --maxrate 6M --bufsize 12M -g 90 -n 60
run bbb720_qp     bbb720.y4m  -q 24 -g 30 -n 45
run t360_qp       t360.y4m    -q 30 -g 12
run park_abr      park.y4m    -b 4M -g 50 -n 40 --scenecut 40
} > "$out/sums.txt"
cat "$out/sums.txt"
if [ -n "$ref" ]; then
    if diff -q "$ref" "$out/sums.txt" > /dev/null; then echo "IDENTICAL to reference"; else echo "DIFFERENT:"; diff "$ref" "$out/sums.txt"; fi
fi
rm -rf "$out"
