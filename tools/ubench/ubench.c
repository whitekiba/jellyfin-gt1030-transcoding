/*
 * ubench - measure special instructions and cache paths on the local GPU.
 * Every optimised variant is also checked for bit identical results against
 * the scalar reference, because only exact optimisations are acceptable.
 *
 * SPDX-License-Identifier: LGPL-2.1-or-later
 *
 * This library is free software; you can redistribute it and/or
 * modify it under the terms of the GNU Lesser General Public
 * License as published by the Free Software Foundation; either
 * version 2.1 of the License, or (at your option) any later version.
 *
 * This library is distributed in the hope that it will be useful,
 * but WITHOUT ANY WARRANTY; without even the implied warranty of
 * MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the GNU
 * Lesser General Public License for more details.
 *
 * You should have received a copy of the GNU Lesser General Public
 * License along with this library; if not, write to the Free Software
 * Foundation, Inc., 51 Franklin Street, Fifth Floor, Boston, MA 02110-1301 USA
 */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/time.h>

#include <ffnvcodec/dynlink_loader.h>

extern const unsigned char ubench_sm30_ptx_data[];
extern const unsigned char ubench_sm61_ptx_data[];

static CudaFunctions *cu;

#define CK(x) do { CUresult r_ = (x); if (r_ != CUDA_SUCCESS) { const char *n = "?"; \
    cu->cuGetErrorName(r_, &n); fprintf(stderr, "%s failed: %s\n", #x, n); exit(1); } } while (0)

static double now_ms(void)
{
    struct timeval tv;
    gettimeofday(&tv, NULL);
    return tv.tv_sec * 1e3 + tv.tv_usec * 1e-3;
}

static CUmodule load_with_cache_mode(const char *ptx, int mode)
{
    CUjit_option opt[1] = { CU_JIT_CACHE_MODE };
    void *val[1] = { (void *)(size_t)mode };
    CUlinkState ls;
    void *cubin;
    size_t size;
    CUmodule m;
    CK(cu->cuLinkCreate(1, opt, val, &ls));
    CK(cu->cuLinkAddData(ls, CU_JIT_INPUT_PTX, (void *)ptx, strlen(ptx) + 1, "ubench", 0, NULL, NULL));
    CK(cu->cuLinkComplete(ls, &cubin, &size));
    CK(cu->cuModuleLoadData(&m, cubin));
    CK(cu->cuLinkDestroy(ls));
    return m;
}

/* best of 5, milliseconds */
static double run(CUmodule m, const char *name, unsigned grid, unsigned block, void **args)
{
    CUfunction f;
    if (cu->cuModuleGetFunction(&f, m, name) != CUDA_SUCCESS)
        return -1;
    double best = 1e30;
    for (int r = 0; r < 6; r++) {
        double t0 = now_ms();
        CK(cu->cuLaunchKernel(f, grid, 1, 1, block, 1, 1, 0, NULL, args, NULL));
        CK(cu->cuStreamSynchronize(NULL));
        double t = now_ms() - t0;
        if (r > 0 && t < best) /* first run warms up */
            best = t;
    }
    return best;
}

static int same(CUdeviceptr a, CUdeviceptr b, size_t n)
{
    unsigned char *x = malloc(n), *y = malloc(n);
    CK(cu->cuMemcpyDtoH(x, a, n));
    CK(cu->cuMemcpyDtoH(y, b, n));
    int r = !memcmp(x, y, n);
    free(x);
    free(y);
    return r;
}

int main(int argc, char **argv)
{
    int gpu = argc > 1 ? atoi(argv[1]) : 0;
    if (cuda_load_functions(&cu, NULL) < 0) {
        fprintf(stderr, "no libcuda\n");
        return 1;
    }
    CUdevice dev;
    CUcontext ctx;
    char name[128];
    int sms, maj, min;
    CK(cu->cuInit(0));
    CK(cu->cuDeviceGet(&dev, gpu));
    CK(cu->cuCtxCreate(&ctx, 0, dev));
    cu->cuDeviceGetName(name, sizeof(name), dev);
    cu->cuDeviceGetAttribute(&sms, CU_DEVICE_ATTRIBUTE_MULTIPROCESSOR_COUNT, dev);
    cu->cuDeviceComputeCapability(&maj, &min, dev);
    printf("GPU: %s, sm_%d%d, %d SMs\n\n", name, maj, min, sms);

    CUmodule m30, m61 = 0, m30ca;
    CK(cu->cuModuleLoadData(&m30, ubench_sm30_ptx_data));
    if (maj * 10 + min >= 61)
        CK(cu->cuModuleLoadData(&m61, ubench_sm61_ptx_data));
    m30ca = load_with_cache_mode((const char *)ubench_sm30_ptx_data, 2 /* CU_JIT_CACHE_OPTION_CA */);

    /* ---- arithmetic ---- */
    unsigned grid = sms * 16, block = 256;
    size_t nthr = (size_t)grid * block;
    CUdeviceptr in, o1, o2;
    unsigned seed[1024];
    srand(1);
    for (int i = 0; i < 1024; i++)
        seed[i] = (unsigned)rand() ^ ((unsigned)rand() << 16);
    CK(cu->cuMemAlloc(&in, sizeof(seed)));
    CK(cu->cuMemcpyHtoD(in, seed, sizeof(seed)));
    CK(cu->cuMemAlloc(&o1, nthr * 4));
    CK(cu->cuMemAlloc(&o2, nthr * 4));
    void *a1[] = { &in, &o1 }, *a2[] = { &in, &o2 };
    double ops = (double)nthr * 2048 * 8; /* 4-byte operations per launch */

    printf("%-34s %10s %14s %s\n", "arithmetic (4 pixels per op)", "ms", "Gpixel/s", "exact");
    double t_sad = run(m30, "ub_sad_scalar", grid, block, a1);
    printf("%-34s %10.2f %14.1f %s\n", "SAD scalar (bytes, sub, abs, add)", t_sad, 4 * ops / t_sad / 1e6, "ref");
    double t = run(m30, "ub_sad_vabsdiff4", grid, block, a2);
    printf("%-34s %10.2f %14.1f %s  (%.2fx)\n", "SAD vabsdiff4.add", t, 4 * ops / t / 1e6, same(o1, o2, nthr * 4) ? "yes" : "NO", t_sad / t);
    if (m61) {
        t = run(m61, "ub_sad_absdiff_dp4a", grid, block, a2);
        printf("%-34s %10.2f %14.1f %s  (%.2fx)\n", "SAD vabsdiff4 + dp4a", t, 4 * ops / t / 1e6, same(o1, o2, nthr * 4) ? "yes" : "NO", t_sad / t);
        t = run(m61, "ub_dp4a", grid, block, a2);
        printf("%-34s %10.2f %14.1f %s\n", "dp4a alone", t, 4 * ops / t / 1e6, "-");
    }
    double t_avg = run(m30, "ub_avg_scalar", grid, block, a1);
    printf("%-34s %10.2f %14.1f %s\n", "avg (a+b+1)>>1 scalar", t_avg, 4 * ops / t_avg / 1e6, "ref");
    t = run(m30, "ub_avg_swar", grid, block, a2);
    printf("%-34s %10.2f %14.1f %s  (%.2fx)\n", "avg SWAR (a|b)-((a^b)>>1)", t, 4 * ops / t / 1e6, same(o1, o2, nthr * 4) ? "yes" : "NO", t_avg / t);
    t = run(m30, "ub_avg_vavrg4", grid, block, a2);
    printf("%-34s %10.2f %14.1f %s  (%.2fx)\n", "avg vavrg4", t, 4 * ops / t / 1e6, same(o1, o2, nthr * 4) ? "yes" : "NO", t_avg / t);

    /* ---- memory: motion search pattern on a 1920x1088 plane ---- */
    size_t plane = 2048 * 1088;
    unsigned char *img = malloc(plane);
    for (size_t i = 0; i < plane; i++)
        img[i] = (unsigned char)((i % 2048) / 7 + (i / 2048) / 5 + (rand() & 15));
    CUdeviceptr ref, cur, mo1, mo2;
    CK(cu->cuMemAlloc(&ref, plane));
    CK(cu->cuMemAlloc(&cur, plane));
    CK(cu->cuMemcpyHtoD(ref, img, plane));
    for (size_t i = 0; i < plane; i++)
        img[i] = (unsigned char)(img[i] + (rand() & 7));
    CK(cu->cuMemcpyHtoD(cur, img, plane));
    unsigned mbs = 120 * 68;
    CK(cu->cuMemAlloc(&mo1, mbs * 16 * 4));
    CK(cu->cuMemAlloc(&mo2, mbs * 16 * 4));
    void *m1[] = { &ref, &cur, &mo1 }, *m2[] = { &ref, &cur, &mo2 };
    printf("\n%-34s %10s %14s %s\n", "motion search pattern (8160 MBs)", "ms", "", "exact");
    double t_me = run(m30, "ub_me_default", mbs, 256, m1);
    printf("%-34s %10.3f %14s %s\n", "default loads", t_me, "", "ref");
    t = run(m30ca, "ub_me_default", mbs, 256, m2);
    printf("%-34s %10.3f %14s %s  (%.2fx)\n", "JIT cache mode CA (L1)", t, "", same(mo1, mo2, mbs * 64) ? "yes" : "NO", t_me / t);
    /* word variants clamp x differently near the borders: compare them with each other */
    double t_ws = run(m30, "ub_me_words_scalar", mbs, 256, m1);
    printf("%-34s %10.3f %14s %s  (%.2fx vs default)\n", "32 bit loads + prmt, scalar SAD", t_ws, "", "ref2", t_me / t_ws);
    t = run(m30, "ub_me_words_vabsdiff4", mbs, 256, m2);
    printf("%-34s %10.3f %14s %s  (%.2fx vs default)\n", "32 bit loads + prmt, vabsdiff4", t, "", same(mo1, mo2, mbs * 64) ? "yes" : "NO", t_me / t);
    CUdeviceptr mo3;
    CK(cu->cuMemAlloc(&mo3, mbs * 256 * 4));
    void *m3[] = { &ref, &cur, &mo3 };
    t = run(m30, "ub_me_words_shfl", mbs, 256, m2);
    printf("%-34s %10.3f %14s %s  (%.2fx vs default)\n", "  + warp shuffle reduction", t, "", same(mo1, mo2, mbs * 64) ? "yes" : "NO", t_me / t);
    t = run(m30, "ub_me_words_noreduce", mbs, 256, m3);
    printf("%-34s %10.3f %14s %s  (%.2fx vs default)\n", "  no reduction (lower bound)", t, "", "-", t_me / t);
    if (m61) {
        CK(cu->cuMemsetD8Async(mo2, 0, mbs * 64, NULL));
        run(m30, "ub_me_default", mbs, 256, m1);
        t = run(m61, "ub_me_nc", mbs, 256, m2);
        printf("%-34s %10.3f %14s %s  (%.2fx)\n", "ld.global.nc (read-only cache)", t, "", same(mo1, mo2, mbs * 64) ? "yes" : "NO", t_me / t);
    }
    return 0;
}
