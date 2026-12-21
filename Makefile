# SPDX-License-Identifier: LGPL-2.1-or-later
# Standalone build of the cuh264 encoder core and its test driver.
#
# The CUDA kernels are compiled to PTX with clang using exactly the flags
# FFmpeg's configure uses for --enable-cuda-llvm (as jellyfin-ffmpeg does),
# so what is tested here is what ends up in jellyfin-ffmpeg.

FFMPEG_SRC ?= third_party/jellyfin-ffmpeg
NVHEADERS  ?= third_party/nv-codec-headers/include
CLANG      ?= clang
CC         ?= gcc
BUILD      := build

NVCCFLAGS = -S -nocudalib -nocudainc --cuda-device-only -Wno-c++11-narrowing -std=c++14 \
            --cuda-gpu-arch=sm_30 -O2 -ffast-math --cuda-feature=+ptx60 \
            -include $(FFMPEG_SRC)/compat/cuda/cuda_runtime.h

CFLAGS ?= -O2 -g -Wall -Wextra -Wno-unused-parameter -Wno-missing-field-initializers
CFLAGS += -std=c11 -D_GNU_SOURCE -Isrc -I$(NVHEADERS)

all: $(BUILD)/cuh264_cli

$(BUILD):
	mkdir -p $(BUILD)

$(BUILD)/cuh264_kernels.ptx: src/cuh264_kernels.cu src/cuh264_common.h src/cuh264_tables.h | $(BUILD)
	$(CLANG) $(NVCCFLAGS) -o $@ $<

$(BUILD)/cuh264_ptx.c: $(BUILD)/cuh264_kernels.ptx
	python3 tools/bin2c.py $< $@ cuh264_ptx

$(BUILD)/cuh264_cli: tools/cuh264_cli.c src/cuh264enc.c src/cuh264enc.h src/cuh264_common.h $(BUILD)/cuh264_ptx.c
	$(CC) $(CFLAGS) -DCUH264_TRACE -o $@ tools/cuh264_cli.c src/cuh264enc.c $(BUILD)/cuh264_ptx.c -ldl -lm

src/cuh264_tables.h: tools/gen_tables.py
	python3 tools/gen_tables.py $(FFMPEG_SRC) $@

clean:
	rm -rf $(BUILD)

.PHONY: all clean
