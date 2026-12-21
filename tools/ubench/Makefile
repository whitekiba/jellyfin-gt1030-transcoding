# SPDX-License-Identifier: LGPL-2.1-or-later
FFMPEG_SRC ?= ../../third_party/jellyfin-ffmpeg
NVHEADERS  ?= ../../third_party/nv-codec-headers/include
B := ../../build/ubench
FLAGS = -S -nocudalib -nocudainc --cuda-device-only -Wno-c++11-narrowing -std=c++14 -O2 -ffast-math \
        --cuda-feature=+ptx60 -include $(FFMPEG_SRC)/compat/cuda/cuda_runtime.h

$(B)/ubench: ubench.c $(B)/sm30.c $(B)/sm61.c
	gcc -O2 -I$(NVHEADERS) -o $@ ubench.c $(B)/sm30.c $(B)/sm61.c -ldl

$(B)/sm30.ptx: ubench.cu | $(B)
	clang $(FLAGS) --cuda-gpu-arch=sm_30 -o $@ $<
$(B)/sm61.ptx: ubench.cu | $(B)
	clang $(FLAGS) --cuda-gpu-arch=sm_61 -o $@ $<
$(B)/sm30.c: $(B)/sm30.ptx
	python3 ../bin2c.py $< $@ ubench_sm30_ptx
$(B)/sm61.c: $(B)/sm61.ptx
	python3 ../bin2c.py $< $@ ubench_sm61_ptx
$(B):
	mkdir -p $(B)
