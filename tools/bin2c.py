#!/usr/bin/env python3
# SPDX-License-Identifier: LGPL-2.1-or-later
"""Embed a file as a NUL terminated C array: bin2c.py <in> <out.c> <symbol>"""
import sys

data = open(sys.argv[1], "rb").read() + b"\0"
sym = sys.argv[3]
with open(sys.argv[2], "w") as f:
    f.write("const unsigned char %s_data[] = {\n" % sym)
    for i in range(0, len(data), 20):
        f.write("  " + ",".join(str(b) for b in data[i:i + 20]) + ",\n")
    f.write("};\nconst unsigned int %s_len = %d;\n" % (sym, len(data)))
