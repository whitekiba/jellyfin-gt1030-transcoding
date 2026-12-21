#!/bin/sh
# SPDX-License-Identifier: LGPL-2.1-or-later
# test_bitexact.sh [workdir]
#
# Encodes a set of test clips with the standalone driver and checks that the
# encoder's reconstruction is bit identical to what FFmpeg's H.264 decoder
# produces from the bitstream. Any mismatch means the encoder and a real
# decoder disagree (drift) and is a bug.
#
# Needs: ffmpeg (any build with the native h264 decoder), build/cuh264_cli.
# Extra CLI options can be passed via CUH264_TEST_OPTS (e.g. "--sm 2").
set -u
here=$(cd "$(dirname "$0")/.." && pwd)
cli="$here/build/cuh264_cli"
work=${1:-$(mktemp -d)}
mkdir -p "$work"
FFMPEG=${FFMPEG:-ffmpeg}
pass=0
fail=0

gen() { # name size rate frames lavfi-source
    [ -f "$work/$1.y4m" ] || $FFMPEG -v error -y -f lavfi -i "$5=size=$2:rate=$3" \
        -frames:v "$4" -pix_fmt yuv420p "$work/$1.y4m"
}

check() { # name clip size args...
    name=$1; clip=$2; size=$3; shift 3
    out="$work/$name"
    if ! "$cli" ${CUH264_TEST_OPTS:-} "$@" "$work/$clip.y4m" "$out.h264" --recon "$out.rec.yuv" > "$out.log" 2>&1; then
        echo "FAIL $name (encoder error, see $out.log)"; fail=$((fail + 1)); return
    fi
    if ! $FFMPEG -v error -y -i "$out.h264" -f rawvideo -pix_fmt yuv420p "$out.dec.yuv" 2> "$out.declog" ||
       [ -s "$out.declog" ]; then
        echo "FAIL $name (decoder errors, see $out.declog)"; fail=$((fail + 1)); return
    fi
    if cmp -s "$out.rec.yuv" "$out.dec.yuv"; then
        echo "ok   $name  $(tail -1 "$out.log" | cut -d, -f1-2)"
        pass=$((pass + 1))
        rm -f "$out.rec.yuv" "$out.dec.yuv"
    else
        echo "FAIL $name (reconstruction differs from decoder output)"
        python3 "$here/tools/yuvdiff.py" "$out.rec.yuv" "$out.dec.yuv" "$size" 2 | sed 's/^/     /'
        fail=$((fail + 1))
    fi
}

gen ts640   640x360   25 40 testsrc2
gen ts1080  1920x1080 30 20 testsrc2
gen odd     1278x534  24 24 testsrc2
gen tiny    176x144   25 30 testsrc
gen mandel  640x480   25 30 mandelbrot
gen static  640x360   25 30 "smptebars"
[ -f "$work/noise.y4m" ] || $FFMPEG -v error -y -f lavfi \
    -i "color=c=gray:size=320x240:rate=25,format=yuv420p,noise=alls=100:allf=t+u,eq=contrast=3" \
    -frames:v 12 -pix_fmt yuv420p "$work/noise.y4m"
gen uhd     3840x2160 25 6  testsrc2

check qp26        ts640  640x360   -q 26
check qp10        ts640  640x360   -q 10 -n 15
check qp51        ts640  640x360   -q 51
check gop5        ts640  640x360   -q 30 -g 5
check abr         ts1080 1920x1080 -b 3M --maxrate 3M --bufsize 6M -g 10
check odd_crop    odd    1278x534  -q 28
check tiny        tiny   176x144   -q 24
check mandelbrot  mandel 640x480   -q 22
check static      static 640x360   -q 30
check noise_q12   noise  320x240   -q 12
check nodeblock   ts640  640x360   -q 26 --no-deblock
check skipbias0   ts640  640x360   -q 26 --skip-bias 0
check devinput    ts640  640x360   -q 26 --device-input
check uhd         uhd    3840x2160 -q 27

for real in ${CUH264_TEST_CLIPS:-}; do
    [ -f "$real" ] || continue
    base=$(basename "$real" .y4m)
    size=$(head -c 200 "$real" | head -1 | tr ' ' '\n' | sed -n 's/^W//p;s/^H//p' | paste -sd x)
    ln -sf "$real" "$work/$base.y4m"
    check "real_$base" "$base" "$size" -b 4M -g 50 -n 60
done

echo "passed $pass, failed $fail (work dir $work)"
[ "$fail" -eq 0 ]
