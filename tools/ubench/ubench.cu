/*
 * Micro benchmarks: which special instructions / cache paths are fast on a
 * given GPU (written for the GT 1030 / GP108, sm_61). Built like the encoder
 * kernels (clang, FFmpeg compat header), once for sm_30 and once for sm_61
 * (dp4a and ld.global.nc need sm_61 / sm_35 PTX).
 *
 * Every kernel does the same amount of "work units" so that the host can
 * compare throughputs directly. Results are written to memory to keep the
 * compiler from removing the work.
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
#define KERNEL extern "C" __global__
#define DEV static __device__ __inline__
#ifndef __shared__
#define __shared__ __attribute__((shared))
#endif

#define ITERS 2048

DEV unsigned vabsdiff4_add(unsigned a, unsigned b, unsigned c)
{
    unsigned d;
    asm volatile("vabsdiff4.u32.u32.u32.add %0, %1, %2, %3;" : "=r"(d) : "r"(a), "r"(b), "r"(c));
    return d;
}

DEV unsigned vabsdiff4(unsigned a, unsigned b)
{
    unsigned d;
    asm volatile("vabsdiff4.u32.u32.u32 %0, %1, %2, %3;" : "=r"(d) : "r"(a), "r"(b), "r"(0));
    return d;
}

DEV unsigned vavrg4(unsigned a, unsigned b)
{
    unsigned d;
    asm volatile("vavrg4.u32.u32.u32 %0, %1, %2, %3;" : "=r"(d) : "r"(a), "r"(b), "r"(0));
    return d;
}

DEV int iabs_(int a) { return a < 0 ? -a : a; }

/* scalar SAD of 4 packed bytes, like the encoder does it today */
DEV unsigned sad4_scalar(unsigned a, unsigned b, unsigned acc)
{
    for (int k = 0; k < 4; k++)
        acc += iabs_((int)((a >> (8 * k)) & 255) - (int)((b >> (8 * k)) & 255));
    return acc;
}

/* scalar (a + b + 1) >> 1 of 4 packed bytes */
DEV unsigned avg4_scalar(unsigned a, unsigned b)
{
    unsigned r = 0;
    for (int k = 0; k < 4; k++)
        r |= ((((a >> (8 * k)) & 255) + ((b >> (8 * k)) & 255) + 1) >> 1) << (8 * k);
    return r;
}

/* ---- arithmetic throughput: 8 independent chains per thread ---- */

KERNEL void ub_sad_scalar(const unsigned *in, unsigned *out)
{
    unsigned t = blockIdx.x * blockDim.x + threadIdx.x;
    unsigned a[8], acc[8];
    for (int i = 0; i < 8; i++) { a[i] = in[(t + i) & 1023]; acc[i] = 0; }
    unsigned b = in[(t * 7) & 1023];
    for (int it = 0; it < ITERS; it++)
        for (int i = 0; i < 8; i++) { acc[i] = sad4_scalar(a[i], b, acc[i]); a[i] += 0x01010101u; }
    unsigned s = 0;
    for (int i = 0; i < 8; i++) s += acc[i];
    out[t] = s;
}

KERNEL void ub_sad_vabsdiff4(const unsigned *in, unsigned *out)
{
    unsigned t = blockIdx.x * blockDim.x + threadIdx.x;
    unsigned a[8], acc[8];
    for (int i = 0; i < 8; i++) { a[i] = in[(t + i) & 1023]; acc[i] = 0; }
    unsigned b = in[(t * 7) & 1023];
    for (int it = 0; it < ITERS; it++)
        for (int i = 0; i < 8; i++) { acc[i] = vabsdiff4_add(a[i], b, acc[i]); a[i] += 0x01010101u; }
    unsigned s = 0;
    for (int i = 0; i < 8; i++) s += acc[i];
    out[t] = s;
}

KERNEL void ub_avg_scalar(const unsigned *in, unsigned *out)
{
    unsigned t = blockIdx.x * blockDim.x + threadIdx.x;
    unsigned a[8], x = 0;
    for (int i = 0; i < 8; i++) a[i] = in[(t + i) & 1023];
    unsigned b = in[(t * 7) & 1023];
    for (int it = 0; it < ITERS; it++)
        for (int i = 0; i < 8; i++) { a[i] = avg4_scalar(a[i], b) + 0x01010101u; }
    for (int i = 0; i < 8; i++) x ^= a[i];
    out[t] = x;
}

/* exact (a + b + 1) >> 1 for 4 packed bytes without carries between bytes */
DEV unsigned avg4_swar(unsigned a, unsigned b)
{
    return (a | b) - (((a ^ b) >> 1) & 0x7f7f7f7fu);
}

KERNEL void ub_avg_swar(const unsigned *in, unsigned *out)
{
    unsigned t = blockIdx.x * blockDim.x + threadIdx.x;
    unsigned a[8], x = 0;
    for (int i = 0; i < 8; i++) a[i] = in[(t + i) & 1023];
    unsigned b = in[(t * 7) & 1023];
    for (int it = 0; it < ITERS; it++)
        for (int i = 0; i < 8; i++) { a[i] = avg4_swar(a[i], b) + 0x01010101u; }
    for (int i = 0; i < 8; i++) x ^= a[i];
    out[t] = x;
}

KERNEL void ub_avg_vavrg4(const unsigned *in, unsigned *out)
{
    unsigned t = blockIdx.x * blockDim.x + threadIdx.x;
    unsigned a[8], x = 0;
    for (int i = 0; i < 8; i++) a[i] = in[(t + i) & 1023];
    unsigned b = in[(t * 7) & 1023];
    for (int it = 0; it < ITERS; it++)
        for (int i = 0; i < 8; i++) { a[i] = vavrg4(a[i], b) + 0x01010101u; }
    for (int i = 0; i < 8; i++) x ^= a[i];
    out[t] = x;
}

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 610
DEV unsigned dp4a_uu(unsigned a, unsigned b, unsigned c)
{
    unsigned d;
    asm volatile("dp4a.u32.u32 %0, %1, %2, %3;" : "=r"(d) : "r"(a), "r"(b), "r"(c));
    return d;
}

KERNEL void ub_sad_absdiff_dp4a(const unsigned *in, unsigned *out)
{
    unsigned t = blockIdx.x * blockDim.x + threadIdx.x;
    unsigned a[8], acc[8];
    for (int i = 0; i < 8; i++) { a[i] = in[(t + i) & 1023]; acc[i] = 0; }
    unsigned b = in[(t * 7) & 1023];
    for (int it = 0; it < ITERS; it++)
        for (int i = 0; i < 8; i++) { acc[i] = dp4a_uu(vabsdiff4(a[i], b), 0x01010101u, acc[i]); a[i] += 0x01010101u; }
    unsigned s = 0;
    for (int i = 0; i < 8; i++) s += acc[i];
    out[t] = s;
}

/* plain dp4a throughput (8 chains) */
KERNEL void ub_dp4a(const unsigned *in, unsigned *out)
{
    unsigned t = blockIdx.x * blockDim.x + threadIdx.x;
    unsigned a[8], acc[8];
    for (int i = 0; i < 8; i++) { a[i] = in[(t + i) & 1023]; acc[i] = 0; }
    unsigned b = in[(t * 7) & 1023];
    for (int it = 0; it < ITERS; it++)
        for (int i = 0; i < 8; i++) { acc[i] = dp4a_uu(a[i], b, acc[i]); a[i] += 0x01010101u; }
    unsigned s = 0;
    for (int i = 0; i < 8; i++) s += acc[i];
    out[t] = s;
}
#endif

/* ---- memory: motion search access pattern ----
 * One block per "macroblock" of a 1920x1088 plane (8160 blocks), 256 threads,
 * 16 candidates per block in a +-1 neighbourhood + scattered predictors,
 * thread = (candidate, column), loop over 16 rows: the access pattern of
 * cuh264_me_l0. Variant A: normal loads (Pascal: L2 only by default),
 * variant B: ld.global.nc (read-only / texture cache, needs sm_35 PTX). */
#define W 1920
#define H 1088
#define PITCH 2048

template <int NC>
DEV unsigned char ldref(const unsigned char *p)
{
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 350
    if (NC) {
        unsigned short v;
        asm volatile("ld.global.nc.u8 %0, [%1];" : "=h"(v) : "l"(p));
        return (unsigned char)v;
    }
#endif
    return *p;
}

template <int NC>
DEV void me_pattern(const unsigned char *ref, const unsigned char *cur, unsigned *out)
{
    __shared__ unsigned char c[256];
    __shared__ int sad[16];
    int mb = blockIdx.x, t = threadIdx.x, mbw = W / 16;
    int mx = mb % mbw, my = mb / mbw;
    c[t] = cur[(16 * my + (t >> 4)) * PITCH + 16 * mx + (t & 15)];
    if (t < 16) sad[t] = 0;
    __syncthreads();
    int cand = t >> 4, col = t & 15;
    int dx = cand < 9 ? cand % 3 - 1 : ((cand * 37) % 33) - 16;
    int dy = cand < 9 ? cand / 3 - 1 : ((cand * 53) % 17) - 8;
    int x = 16 * mx + dx + col, y = 16 * my + dy;
    x = x < 0 ? 0 : (x >= W ? W - 1 : x);
    int s = 0;
    for (int i = 0; i < 16; i++) {
        int yy = y + i;
        yy = yy < 0 ? 0 : (yy >= H ? H - 1 : yy);
        s += iabs_((int)c[i * 16 + col] - (int)ldref<NC>(ref + yy * PITCH + x));
    }
    __atomic_fetch_add(&sad[cand], s, __ATOMIC_RELAXED);
    __syncthreads();
    if (t < 16) out[mb * 16 + t] = sad[t];
}

DEV unsigned prmt(unsigned lo, unsigned hi, unsigned sel)
{
    unsigned d;
    asm("prmt.b32 %0, %1, %2, %3;" : "=r"(d) : "r"(lo), "r"(hi), "r"(sel));
    return d;
}

/* same work, 32 bit loads: thread = (candidate, row), 16 pixels per row as 4
 * words; unaligned reference rows are assembled from 5 aligned words. */
DEV unsigned shfl_xor(unsigned v, int lane_mask)
{
    unsigned d;
    asm volatile("shfl.sync.bfly.b32 %0, %1, %2, 0x1f, 0xffffffff;" : "=r"(d) : "r"(v), "r"(lane_mask));
    return d;
}

DEV void me_pattern_words(const unsigned char *ref, const unsigned char *cur, unsigned *out, int simd, int red = 0)
{
    __shared__ unsigned c[64];
    __shared__ int sad[16];
    int mb = blockIdx.x, t = threadIdx.x, mbw = W / 16;
    int mx = mb % mbw, my = mb / mbw;
    if (t < 64)
        c[t] = ((const unsigned *)(cur + (16 * my + (t >> 2)) * PITCH + 16 * mx))[t & 3];
    if (t < 16) sad[t] = 0;
    __syncthreads();
    int cand = t >> 4, row = t & 15;
    int dx = cand < 9 ? cand % 3 - 1 : ((cand * 37) % 33) - 16;
    int dy = cand < 9 ? cand / 3 - 1 : ((cand * 53) % 17) - 8;
    int x = 16 * mx + dx, y = 16 * my + dy + row;
    x = x < 4 ? 4 : (x > W - 20 ? W - 20 : x);
    y = y < 0 ? 0 : (y >= H ? H - 1 : y);
    const unsigned *rw = (const unsigned *)(ref + y * PITCH + (x & ~3));
    unsigned sel = 0x3210 + (x & 3) * 0x1111;
    unsigned w0 = rw[0], w1 = rw[1], w2 = rw[2], w3 = rw[3], w4 = rw[4];
    unsigned r0 = prmt(w0, w1, sel), r1 = prmt(w1, w2, sel), r2 = prmt(w2, w3, sel), r3 = prmt(w3, w4, sel);
    const unsigned *cc = c + row * 4;
    unsigned s;
    if (simd) {
        s = vabsdiff4_add(cc[0], r0, 0);
        s = vabsdiff4_add(cc[1], r1, s);
        s = vabsdiff4_add(cc[2], r2, s);
        s = vabsdiff4_add(cc[3], r3, s);
    } else {
        s = sad4_scalar(cc[0], r0, 0);
        s = sad4_scalar(cc[1], r1, s);
        s = sad4_scalar(cc[2], r2, s);
        s = sad4_scalar(cc[3], r3, s);
    }
    if (red == 2) {
        out[mb * 256 + t] = s;
        return;
    }
    if (red == 1) {
        /* the 16 rows of a candidate are 16 consecutive lanes */
        s += shfl_xor(s, 8); s += shfl_xor(s, 4); s += shfl_xor(s, 2); s += shfl_xor(s, 1);
        if (row == 0) out[mb * 16 + cand] = s;
        return;
    }
    __atomic_fetch_add(&sad[cand], (int)s, __ATOMIC_RELAXED);
    __syncthreads();
    if (t < 16) out[mb * 16 + t] = sad[t];
}

KERNEL void ub_me_words_shfl(const unsigned char *ref, const unsigned char *cur, unsigned *out)
{
    me_pattern_words(ref, cur, out, 1, 1);
}

KERNEL void ub_me_words_noreduce(const unsigned char *ref, const unsigned char *cur, unsigned *out)
{
    me_pattern_words(ref, cur, out, 1, 2);
}

KERNEL void ub_me_words_scalar(const unsigned char *ref, const unsigned char *cur, unsigned *out)
{
    me_pattern_words(ref, cur, out, 0);
}

KERNEL void ub_me_words_vabsdiff4(const unsigned char *ref, const unsigned char *cur, unsigned *out)
{
    me_pattern_words(ref, cur, out, 1);
}

KERNEL void ub_me_default(const unsigned char *ref, const unsigned char *cur, unsigned *out)
{
    me_pattern<0>(ref, cur, out);
}

KERNEL void ub_me_nc(const unsigned char *ref, const unsigned char *cur, unsigned *out)
{
    me_pattern<1>(ref, cur, out);
}
