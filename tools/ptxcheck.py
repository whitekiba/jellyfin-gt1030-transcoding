#!/usr/bin/env python3
# SPDX-License-Identifier: LGPL-2.1-or-later
"""ptxcheck.py file.ptx - JIT compile a PTX file with the installed driver and
print the JIT info / error log (diagnostics for CUDA_ERROR_INVALID_PTX)."""
import ctypes
import sys

cu = ctypes.CDLL("libcuda.so.1")
ptx = open(sys.argv[1], "rb").read() + b"\0"
assert cu.cuInit(0) == 0
dev = ctypes.c_int()
cu.cuDeviceGet(ctypes.byref(dev), 0)
ctx = ctypes.c_void_p()
assert cu.cuCtxCreate_v2(ctypes.byref(ctx), 0, dev) == 0
CU_JIT_INFO_LOG_BUFFER, CU_JIT_INFO_LOG_BUFFER_SIZE_BYTES = 3, 4
CU_JIT_ERROR_LOG_BUFFER, CU_JIT_ERROR_LOG_BUFFER_SIZE_BYTES = 5, 6
CU_JIT_LOG_VERBOSE = 12
n = 1 << 16
info = ctypes.create_string_buffer(n)
err = ctypes.create_string_buffer(n)
opts = (ctypes.c_int * 5)(CU_JIT_INFO_LOG_BUFFER, CU_JIT_INFO_LOG_BUFFER_SIZE_BYTES,
                          CU_JIT_ERROR_LOG_BUFFER, CU_JIT_ERROR_LOG_BUFFER_SIZE_BYTES, CU_JIT_LOG_VERBOSE)
vals = (ctypes.c_void_p * 5)(ctypes.cast(info, ctypes.c_void_p), n, ctypes.cast(err, ctypes.c_void_p), n, 1)
mod = ctypes.c_void_p()
r = cu.cuModuleLoadDataEx(ctypes.byref(mod), ptx, 5, opts, vals)
print("result", r)
print("error log:", err.value.decode(errors="replace"))
print("info log:", info.value.decode(errors="replace")[-4000:])
