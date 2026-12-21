#!/usr/bin/env python3
# SPDX-License-Identifier: LGPL-2.1-or-later
"""yuvdiff.py a.yuv b.yuv WxH [max_reports] - locate differences between two yuv420p files"""
import sys

a, b, size = sys.argv[1], sys.argv[2], sys.argv[3]
maxrep = int(sys.argv[4]) if len(sys.argv) > 4 else 10
w, h = map(int, size.split("x"))
fs = w * h * 3 // 2
planes = [("Y", 0, w, h), ("U", w * h, w // 2, h // 2), ("V", w * h + w * h // 4, w // 2, h // 2)]
fa, fb = open(a, "rb"), open(b, "rb")
n = 0
reports = 0
while True:
    da, db = fa.read(fs), fb.read(fs)
    if len(da) < fs or len(db) < fs:
        break
    if da != db:
        for name, off, pw, ph in planes:
            pa, pb = da[off:off + pw * ph], db[off:off + pw * ph]
            if pa == pb:
                continue
            diffs = [i for i in range(pw * ph) if pa[i] != pb[i]]
            mbs = sorted(set(((i % pw) * (16 if name == "Y" else 8) // (16 if name == "Y" else 8) // (16 if name == "Y" else 8),
                              (i // pw) // (16 if name == "Y" else 8)) for i in diffs))
            first = diffs[0]
            print("frame %d plane %s: %d pixels differ, first at x=%d y=%d (%d vs %d), MBs %s%s" % (
                n, name, len(diffs), first % pw, first // pw, pa[first], pb[first],
                mbs[:12], " ..." if len(mbs) > 12 else ""))
        reports += 1
        if reports >= maxrep:
            break
    n += 1
print("compared %d frames" % n)
