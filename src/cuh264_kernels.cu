/*
 * cuh264 - H.264 (Constrained Baseline, CAVLC) encoder on CUDA cores.
 *
 * All encoding stages run here: motion estimation, intra prediction,
 * transform/quantisation, reconstruction, deblocking, half-pel
 * interpolation and CAVLC entropy coding including bitstream packing.
 *
 * Compiled to PTX by clang with FFmpeg's compat/cuda/cuda_runtime.h
 * (-nocudainc -nocudalib, sm_30, ptx60), the same way FFmpeg and
 * jellyfin-ffmpeg build their CUDA filters. Therefore only clang builtins
 * are used, no CUDA SDK headers, no warp intrinsics, no cooperative groups.
 * The PTX is JIT compiled by the driver for the actual GPU (sm_61 GT 1030,
 * sm_86 RTX 3090, ...).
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

#include "cuh264_common.h"

#ifndef __constant__
#define __constant__ __attribute__((constant))
#endif
#ifndef __shared__
#define __shared__ __attribute__((shared))
#endif

#define CUH264_TABLE __constant__ const
#include "cuh264_tables.h"

#define DEV static __device__ __inline__
#define KERNEL extern "C" __global__

#define INF_COST 0x3fffffff

/* ------------------------------------------------------------------------ */
/* constant tables                                                          */
/* ------------------------------------------------------------------------ */

/* 4x4 frame zig-zag scan: scan index -> raster index (row * 4 + col) */
__constant__ const unsigned char zz4x4[16] = { 0, 1, 4, 8, 5, 2, 3, 6, 9, 12, 13, 10, 7, 11, 14, 15 };

/* luma4x4BlkIdx -> position in 4x4 block units */
__constant__ const unsigned char blk_x[16] = { 0, 1, 0, 1, 2, 3, 2, 3, 0, 1, 0, 1, 2, 3, 2, 3 };
__constant__ const unsigned char blk_y[16] = { 0, 0, 1, 1, 0, 0, 1, 1, 2, 2, 3, 3, 2, 2, 3, 3 };
/* raster position (by * 4 + bx) -> luma4x4BlkIdx */
__constant__ const unsigned char blk_idx[16] = { 0, 1, 4, 5, 2, 3, 6, 7, 8, 9, 12, 13, 10, 11, 14, 15 };

__constant__ const int quant_mf[6][3] = {
    { 13107, 5243, 8066 }, { 11916, 4660, 7490 }, { 10082, 4194, 6554 },
    {  9362, 3647, 5825 }, {  8192, 3355, 5243 }, {  7282, 2893, 4559 },
};
__constant__ const int dequant_v[6][3] = {
    { 10, 16, 13 }, { 11, 18, 14 }, { 13, 20, 16 },
    { 14, 23, 18 }, { 16, 25, 20 }, { 18, 29, 23 },
};
/* raster position -> class of the quantisation tables */
__constant__ const unsigned char pos_class[16] = { 0, 2, 0, 2, 2, 1, 2, 1, 0, 2, 0, 2, 2, 1, 2, 1 };

__constant__ const unsigned char chroma_qp_tab[52] = {
     0,  1,  2,  3,  4,  5,  6,  7,  8,  9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19,
    20, 21, 22, 23, 24, 25, 26, 27, 28, 29, 29, 30, 31, 32, 32, 33, 34, 34, 35, 35,
    36, 36, 37, 37, 37, 38, 38, 38, 39, 39, 39, 39,
};

/* x264 style decimation score by run of zeros */
__constant__ const unsigned char decimate_tab[16] = { 3, 2, 2, 1, 1, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0 };

/* ------------------------------------------------------------------------ */
/* small helpers                                                            */
/* ------------------------------------------------------------------------ */

DEV int imin(int a, int b) { return a < b ? a : b; }
DEV int imax(int a, int b) { return a > b ? a : b; }
DEV int iabs(int a) { return a < 0 ? -a : a; }
DEV int clip3(int lo, int hi, int v) { return v < lo ? lo : (v > hi ? hi : v); }
DEV int clip1(int v) { return clip3(0, 255, v); }
DEV int median3(int a, int b, int c) { return imax(imin(a, b), imin(imax(a, b), c)); }

DEV int mvpack(int x, int y) { return (int)(((unsigned)x & 0xffffu) | ((unsigned)y << 16)); }
DEV int mvux(int m) { return (int)(short)(m & 0xffff); }
DEV int mvuy(int m) { return m >> 16; }

DEV int ue_bits(unsigned v) { return 2 * (31 - __builtin_clz(v + 1)) + 1; }
DEV int se_bits(int v) { return ue_bits(v > 0 ? 2 * v - 1 : -2 * v); }

DEV unsigned tid(void) { return threadIdx.x; }
DEV unsigned bid(void) { return blockIdx.x; }
DEV unsigned bdim(void) { return blockDim.x; }

DEV void atomic_or_u32(unsigned *p, unsigned v) { __atomic_fetch_or(p, v, __ATOMIC_RELAXED); }
DEV void atomic_add_u32(unsigned *p, unsigned v) { __atomic_fetch_add(p, v, __ATOMIC_RELAXED); }
DEV int chroma_qp(int qp) { return chroma_qp_tab[clip3(0, 51, qp)]; }


/* Small tables packed into immediates. Constant memory serialises accesses
 * of a warp to different addresses (up to 16x for the zig-zag table); shift
 * and mask on an immediate is a plain ALU operation. Values are generated
 * from the tables above. */
DEV int zz_of(int k) { return (int)((0xfeb7adc963258410ULL >> (4 * k)) & 15); }
DEV int cls_of(int k) { return (int)((0x66886688u >> (2 * k)) & 3); }
DEV int blkidx_of(int r) { return (int)((0xfebadc9876325410ULL >> (4 * r)) & 15); }
DEV int blkx_of(int b) { return (int)((0x3232101032321010ULL >> (4 * b)) & 15); }
DEV int blky_of(int b) { return (int)((0x3322332211001100ULL >> (4 * b)) & 15); }
DEV int decimate_w(int run) { return run == 0 ? 3 : run < 3 ? 2 : run < 6 ? 1 : 0; }
DEV int sel3(int c, int a0, int a1, int a2) { return c == 0 ? a0 : (c == 1 ? a1 : a2); }

/* ---- SIMD within a register (exact) ----
 * vabsdiff4 (PTX video instruction, sm_20+): sum of 4 byte absolute
 * differences in one instruction, native on Kepler..Pascal (GT 1030: 7.5x
 * faster than per byte code), still fast when emulated on Volta+.
 * prmt: byte permute, used to assemble unaligned 32 bit words. */
DEV unsigned vabsdiff4_add(unsigned a, unsigned b, unsigned c)
{
    unsigned d;
    asm("vabsdiff4.u32.u32.u32.add %0, %1, %2, %3;" : "=r"(d) : "r"(a), "r"(b), "r"(c));
    return d;
}

DEV unsigned prmt(unsigned lo, unsigned hi, unsigned sel)
{
    unsigned d;
    asm("prmt.b32 %0, %1, %2, %3;" : "=r"(d) : "r"(lo), "r"(hi), "r"(sel));
    return d;
}

/* selector extracting the 4 bytes starting at byte (off & 3) of lo:hi */
DEV unsigned prmt_sel(int off) { return 0x3210u + (unsigned)(off & 3) * 0x1111u; }

/* exact (a + b + 1) >> 1 for 4 packed bytes (no carries between bytes) */
DEV unsigned avg4(unsigned a, unsigned b) { return (a | b) - (((a ^ b) >> 1) & 0x7f7f7f7fu); }

DEV unsigned shfl_xor(unsigned v, int lane_mask)
{
    unsigned d;
    asm volatile("shfl.sync.bfly.b32 %0, %1, %2, 0x1f, 0xffffffff;" : "=r"(d) : "r"(v), "r"(lane_mask));
    return d;
}

/* lane src of the warp */
DEV unsigned shfl_idx(unsigned v, int src)
{
    unsigned d;
    asm volatile("shfl.sync.idx.b32 %0, %1, %2, 0x1f, 0xffffffff;" : "=r"(d) : "r"(v), "r"(src));
    return d;
}

/* value of lane + delta (own value past lane 31) */
DEV unsigned shfl_down(unsigned v, int delta)
{
    unsigned d;
    asm volatile("shfl.sync.down.b32 %0, %1, %2, 0x1f, 0xffffffff;" : "=r"(d) : "r"(v), "r"(delta));
    return d;
}

/* bit mask of the lanes with pred != 0 (all 32 lanes must execute it) */
DEV unsigned ballot(int pred)
{
    unsigned r;
    asm volatile("{\n\t.reg .pred p;\n\tsetp.ne.s32 p, %1, 0;\n\tvote.sync.ballot.b32 %0, p, 0xffffffff;\n\t}"
                 : "=r"(r) : "r"(pred));
    return r;
}

/* x264 style decimation score from the mask of non-zero coefficients in scan
 * order (bit i = position i), for blocks whose levels are all +-1: every
 * non-zero coefficient adds the weight of the run of zeros below it (down to
 * the next non-zero one or to start). Same result as walking the levels. */
DEV int dec_score_mask(unsigned m, int start)
{
    int score = 0;
    while (m) {
        int i = 31 - __builtin_clz(m);
        m &= ~(1u << i);
        int next = m ? 31 - __builtin_clz(m) : start - 1;
        score += decimate_w(i - next - 1);
    }
    return score;
}

/* sum over the 16 lanes of a half warp (all 32 lanes must execute it) */
DEV unsigned reduce16(unsigned v)
{
    v += shfl_xor(v, 8);
    v += shfl_xor(v, 4);
    v += shfl_xor(v, 2);
    v += shfl_xor(v, 1);
    return v;
}

/* barrier for the lanes of a warp (warp synchronous shared memory) */
DEV void syncwarp(void) { asm volatile("bar.warp.sync 0xffffffff;" ::: "memory"); }

/* minimum over the whole warp, result in every lane */
DEV unsigned warp_min(unsigned v)
{
#pragma unroll
    for (int m = 16; m >= 1; m >>= 1) {
        unsigned o = shfl_xor(v, m);
        v = o < v ? o : v;
    }
    return v;
}

/* 4 bytes at an arbitrary address, read as two aligned words */
DEV unsigned ld4u(const unsigned char *p)
{
    const unsigned *w = (const unsigned *)((unsigned long long)p & ~3ull);
    return prmt(w[0], w[1], prmt_sel((int)((unsigned long long)p & 3)));
}

/* motion vector range (quarter pel) keeping every access inside the padding
 * and inside the level limits (vertical +-512, horizontal +-2048) */
DEV void mv_range(const CUH264Params &p, int mx, int my, int *xmin, int *xmax, int *ymin, int *ymax)
{
    *xmin = imax(4 * (-CUH264_PADY + 1 - 16 * mx), -8192);
    *xmax = imin(4 * (p.w16 + CUH264_PADY - 18 - 16 * mx), 8191);
    *ymin = imax(4 * (-CUH264_PADY + 1 - 16 * my), -2048);
    *ymax = imin(4 * (p.h16 + CUH264_PADY - 18 - 16 * my), 2047);
}

DEV int mv_in_range(const CUH264Params &p, int mx, int my, int x, int y)
{
    int x0, x1, y0, y1;
    mv_range(p, mx, my, &x0, &x1, &y0, &y1);
    return x >= x0 && x <= x1 && y >= y0 && y <= y1;
}

/* Every quarter sample is the rounded average of two samples of the planes
 * F (0), HH (1), HV (2), HC (3), possibly shifted by one column / row
 * (identical samples for full and half positions). Per fraction:
 * plane A, dxA, dyA, plane B, dxB, dyB. Lets the inner loops run without
 * branches: s = (A[o] + B[o] + 1) >> 1. */
__constant__ const signed char qpel_pairs[16][6] = {
    { 0, 0, 0, 0, 0, 0 }, { 0, 0, 0, 1, 0, 0 }, { 1, 0, 0, 1, 0, 0 }, { 0, 1, 0, 1, 0, 0 },
    { 0, 0, 0, 2, 0, 0 }, { 1, 0, 0, 2, 0, 0 }, { 1, 0, 0, 3, 0, 0 }, { 1, 0, 0, 2, 1, 0 },
    { 2, 0, 0, 2, 0, 0 }, { 2, 0, 0, 3, 0, 0 }, { 3, 0, 0, 3, 0, 0 }, { 3, 0, 0, 2, 1, 0 },
    { 0, 0, 1, 2, 0, 0 }, { 2, 0, 0, 1, 0, 1 }, { 3, 0, 0, 1, 0, 1 }, { 2, 1, 0, 1, 0, 1 },
};

struct QPel {
    const unsigned char *a, *b;
};

/* Reference plane by index, as a ?: chain on the parameters. Careful: with
 * an index that varies inside an unrolled loop clang may turn this into an
 * indexed load from a local copy of the whole parameter block (me_sub was
 * 6x slower that way); load the planes with constant indices there. */
DEV const unsigned char *ref_plane(const CUH264Params &p, int i)
{
    return i == 0 ? p.ref_y : i == 1 ? p.ref_hh : i == 2 ? p.ref_hv : p.ref_hc;
}

/* the two sample pointers of a quarter pel position (no local pointer
 * array: selection in registers) */
DEV QPel qpel_setup_ref(const CUH264Params &p, int fx, int fy)
{
    const signed char *q = qpel_pairs[fy * 4 + fx];
    QPel r;
    r.a = ref_plane(p, q[0]) + q[2] * p.rec_pitch + q[1];
    r.b = ref_plane(p, q[3]) + q[5] * p.rec_pitch + q[4];
    return r;
}

/* SATD of a 4x4 difference block (raster), halved like x264 */
DEV int satd4x4(const int *d)
{
    int m[16];
#pragma unroll
    for (int i = 0; i < 4; i++) {
        int t0 = d[i * 4 + 0] + d[i * 4 + 1], t1 = d[i * 4 + 0] - d[i * 4 + 1];
        int t2 = d[i * 4 + 2] + d[i * 4 + 3], t3 = d[i * 4 + 2] - d[i * 4 + 3];
        m[i * 4 + 0] = t0 + t2; m[i * 4 + 1] = t1 + t3;
        m[i * 4 + 2] = t0 - t2; m[i * 4 + 3] = t1 - t3;
    }
    /* last butterfly stage folded: |a + b| + |a - b| = 2 max(|a|, |b|), so
     * the sum of max() is exactly the halved sum of |coefficients| */
    int s = 0;
#pragma unroll
    for (int j = 0; j < 4; j++) {
        int t0 = m[0 + j] + m[4 + j], t1 = m[0 + j] - m[4 + j];
        int t2 = m[8 + j] + m[12 + j], t3 = m[8 + j] - m[12 + j];
        s += imax(iabs(t0), iabs(t2)) + imax(iabs(t1), iabs(t3));
    }
    return s;
}

/* forward core transform (8.5.12 inverse) Y = Cf X Cf^T, in place, raster */
DEV void fdct4x4(int *d)
{
    for (int i = 0; i < 4; i++) {
        int *r = d + i * 4;
        int s03 = r[0] + r[3], d03 = r[0] - r[3], s12 = r[1] + r[2], d12 = r[1] - r[2];
        r[0] = s03 + s12; r[1] = 2 * d03 + d12; r[2] = s03 - s12; r[3] = d03 - 2 * d12;
    }
    for (int j = 0; j < 4; j++) {
        int s03 = d[j] + d[12 + j], d03 = d[j] - d[12 + j];
        int s12 = d[4 + j] + d[8 + j], d12 = d[4 + j] - d[8 + j];
        d[j] = s03 + s12; d[4 + j] = 2 * d03 + d12; d[8 + j] = s03 - s12; d[12 + j] = d03 - 2 * d12;
    }
}

/* inverse transform 8.5.12.2, rows first then columns, returns residual */
DEV void idct4x4(int *d)
{
    for (int i = 0; i < 4; i++) {
        int *r = d + i * 4;
        int e0 = r[0] + r[2], e1 = r[0] - r[2];
        int e2 = (r[1] >> 1) - r[3], e3 = r[1] + (r[3] >> 1);
        r[0] = e0 + e3; r[1] = e1 + e2; r[2] = e1 - e2; r[3] = e0 - e3;
    }
    for (int j = 0; j < 4; j++) {
        int g0 = d[j] + d[8 + j], g1 = d[j] - d[8 + j];
        int g2 = (d[4 + j] >> 1) - d[12 + j], g3 = d[4 + j] + (d[12 + j] >> 1);
        d[j] = (g0 + g3 + 32) >> 6; d[4 + j] = (g1 + g2 + 32) >> 6;
        d[8 + j] = (g1 - g2 + 32) >> 6; d[12 + j] = (g0 - g3 + 32) >> 6;
    }
}

/* 4x4 Hadamard used by the Intra16x16 DC transform (both directions) */
DEV void hadamard4x4(int *d)
{
    for (int i = 0; i < 4; i++) {
        int *r = d + i * 4;
        int t0 = r[0] + r[1], t1 = r[0] - r[1], t2 = r[2] + r[3], t3 = r[2] - r[3];
        r[0] = t0 + t2; r[1] = t0 - t2; r[2] = t1 - t3; r[3] = t1 + t3;
    }
    for (int j = 0; j < 4; j++) {
        int t0 = d[j] + d[4 + j], t1 = d[j] - d[4 + j];
        int t2 = d[8 + j] + d[12 + j], t3 = d[8 + j] - d[12 + j];
        d[j] = t0 + t2; d[4 + j] = t0 - t2; d[8 + j] = t1 - t3; d[12 + j] = t1 + t3;
    }
}

/* |w| <= 16 * 9180 / 2 (luma DC), mf <= 13107, f < 2^24: fits in 32 bit unsigned */
DEV int quant1(int w, int mf, int qbits, int f)
{
    unsigned a = (unsigned)iabs(w);
    int l = (int)((a * (unsigned)mf + (unsigned)f) >> qbits);
    l = imin(l, CUH264_MAX_LEVEL);
    return w < 0 ? -l : l;
}

/* scaling of one coefficient, 8.5.12.1, flat scaling matrices */
DEV int dequant1(int c, int qp, int cls)
{
    int ls = 16 * sel3(cls, dequant_v[qp % 6][0], dequant_v[qp % 6][1], dequant_v[qp % 6][2]);
    int q6 = qp / 6;
    if (q6 >= 4)
        return (c * ls) << (q6 - 4);
    return (c * ls + (1 << (3 - q6))) >> (4 - q6);
}

/* ------------------------------------------------------------------------ */
/* bit writer (MSB first, 32 bit words)                                     */
/* ------------------------------------------------------------------------ */

struct BW {
    unsigned *buf;
    int cap, w;
    unsigned long long acc;
    int n, total, ovf;
};

DEV void bw_init(BW &b, unsigned *buf, int cap)
{
    b.buf = buf; b.cap = cap; b.w = 0; b.acc = 0; b.n = 0; b.total = 0; b.ovf = 0;
}

DEV void bw_put(BW &b, unsigned v, int n)
{
    if (n <= 0)
        return;
    if (n < 32)
        v &= (1u << n) - 1;
    b.acc = (b.acc << n) | v;
    b.n += n;
    b.total += n;
    if (b.n >= 32) {
        b.n -= 32;
        unsigned word = (unsigned)(b.acc >> b.n);
        if (b.w < b.cap)
            b.buf[b.w] = word;
        else
            b.ovf = 1;
        b.w++;
        b.acc = b.n ? (b.acc & ((1ull << b.n) - 1)) : 0;
    }
}

DEV void bw_flush(BW &b)
{
    if (b.n > 0) {
        unsigned word = (unsigned)(b.acc << (32 - b.n));
        if (b.w < b.cap)
            b.buf[b.w] = word;
        else
            b.ovf = 1;
        b.w++;
        b.n = 0;
        b.acc = 0;
    }
}

DEV void bw_ue(BW &b, unsigned v)
{
    unsigned x = v + 1;
    int len = 32 - __builtin_clz(x);
    bw_put(b, 0, len - 1);
    bw_put(b, x, len);
}

DEV void bw_se(BW &b, int v) { bw_ue(b, v > 0 ? 2 * v - 1 : -2 * v); }

/* residual_block_cavlc(), 7.3.5.3.2 / 9.2. c[] holds the coefficients in
 * scan order (coeffLevel[0..maxnum-1]). */
DEV void cavlc_residual(BW &b, const short *c, int maxnum, int nC)
{
    int lev[16], pos[16];
    int total = 0;
    for (int i = maxnum - 1; i >= 0; i--) {
        if (c[i]) {
            lev[total] = c[i];
            pos[total] = i;
            total++;
        }
    }
    int t1 = 0;
    while (t1 < total && t1 < 3 && (lev[t1] == 1 || lev[t1] == -1))
        t1++;

    if (nC == -1) {
        bw_put(b, cuh264_cdc_coeff_token_bits[total * 4 + t1], cuh264_cdc_coeff_token_len[total * 4 + t1]);
    } else {
        int tab = nC < 2 ? 0 : nC < 4 ? 1 : nC < 8 ? 2 : 3;
        bw_put(b, cuh264_coeff_token_bits[tab][total * 4 + t1], cuh264_coeff_token_len[tab][total * 4 + t1]);
    }
    if (!total)
        return;

    for (int k = 0; k < t1; k++)
        bw_put(b, lev[k] < 0, 1);

    int sl = (total > 10 && t1 < 3) ? 1 : 0;
    for (int k = t1; k < total; k++) {
        int l = lev[k];
        int code = l > 0 ? 2 * l - 2 : -2 * l - 1;
        if (k == t1 && t1 < 3)
            code -= 2;
        if (sl == 0) {
            if (code < 14) {
                bw_put(b, 1, code + 1);
            } else if (code < 30) {
                bw_put(b, 1, 15);
                bw_put(b, code - 14, 4);
            } else {
                bw_put(b, 1, 16);
                bw_put(b, code - 30, 12);
            }
        } else {
            if (code < (15 << sl)) {
                bw_put(b, 1, (code >> sl) + 1);
                bw_put(b, code & ((1 << sl) - 1), sl);
            } else {
                bw_put(b, 1, 16);
                bw_put(b, code - (15 << sl), 12);
            }
        }
        if (sl == 0)
            sl = 1;
        if (iabs(l) > (3 << (sl - 1)) && sl < 6)
            sl++;
    }

    if (total < maxnum) {
        int tz = pos[0] + 1 - total;
        if (nC == -1)
            bw_put(b, cuh264_cdc_total_zeros_bits[total - 1][tz], cuh264_cdc_total_zeros_len[total - 1][tz]);
        else
            bw_put(b, cuh264_total_zeros_bits[total - 1][tz], cuh264_total_zeros_len[total - 1][tz]);
        int zl = tz;
        for (int k = 0; k < total - 1 && zl > 0; k++) {
            int run = pos[k] - pos[k + 1] - 1;
            int ti = (zl > 7 ? 7 : zl) - 1;
            bw_put(b, cuh264_run_bits[ti][run], cuh264_run_len[ti][run]);
            zl -= run;
        }
    }
}

/* copy nbits from src (MSB first words) to dst at bit offset, dst zeroed */
DEV void copy_bits(unsigned *dst, unsigned bitoff, const unsigned *src, int nbits)
{
    int nw = (nbits + 31) >> 5;
    unsigned w = bitoff >> 5, s = bitoff & 31;
    for (int k = 0; k < nw; k++) {
        unsigned v = src[k];
        if (k == nw - 1 && (nbits & 31))
            v &= ~0u << (32 - (nbits & 31));
        if (!v)
            continue;
        if (s == 0) {
            atomic_or_u32(dst + w + k, v);
        } else {
            atomic_or_u32(dst + w + k, v >> s);
            unsigned lo = v << (32 - s);
            if (lo)
                atomic_or_u32(dst + w + k + 1, lo);
        }
    }
}

/* ------------------------------------------------------------------------ */
/* input conversion and source pyramid                                      */
/* ------------------------------------------------------------------------ */

/* 4 source pixels from column x on, the last column replicated; aligned:
 * base pointer and pitch are multiples of 4 */
DEV unsigned src_word(const unsigned char *row, int x, int width, int aligned)
{
    if (aligned && x + 3 < width)
        return *(const unsigned *)(row + x);
    unsigned v = 0;
    for (int j = 0; j < 4; j++)
        v |= (unsigned)row[imin(x + j, width - 1)] << (8 * j);
    return v;
}

/* the 4 pixels from the word aligned column xw on, clamped to the picture
 * (w16 is a multiple of 4, so a word lies completely in- or outside):
 * branch free, one load, so the loads of all rows can be in flight at once */
DEV unsigned hp_word(const unsigned char *row, int xw, int w16)
{
    unsigned v = *(const unsigned *)(row + clip3(0, w16 - 4, xw));
    return prmt(v, 0, xw < 0 ? 0x0000u : (xw > w16 - 4 ? 0x3333u : 0x3210u));
}

/* Input picture -> current planes padded to whole MBs (right/bottom edge
 * pixels replicated) plus the 1/2 and 1/4 resolution luma for the motion
 * search. nv12: src_u = interleaved UV plane. 64 threads per MB, 4 MBs per
 * block; a thread moves 4 luma pixels, the downscaling runs on registers
 * via warp shuffles. */
KERNEL void cuh264_load(CUH264Params p, const unsigned char *src_y, const unsigned char *src_u,
                        const unsigned char *src_v, int pitch_y, int pitch_c, int nv12, int aligned)
{
    int mb = bid() * 4 + (tid() >> 6), t = tid() & 63;
    if (mb >= p.mbw * p.mbh)
        return; /* two whole warps */
    int mx = mb % p.mbw, my = mb / p.mbw;
    int r = t >> 2, w = t & 3;
    int x = 16 * mx + 4 * w, y = 16 * my + r;
    unsigned v = src_word(src_y + imin(y, p.height - 1) * pitch_y, x, p.width, aligned);
    *(unsigned *)(p.cur_y + y * p.cur_pitch + x) = v;

    /* 1/2 resolution: 16 bit lanes with the horizontal pair sums, the row
     * below is 4 lanes further (valid for even rows) */
    unsigned h = (v & 0x00ff00ffu) + ((v >> 8) & 0x00ff00ffu);
    unsigned l1 = ((h + shfl_down(h, 4) + 0x00020002u) >> 2) & 0x00ff00ffu;
    unsigned l1n = shfl_down(l1, 1);
    if ((r & 1) == 0 && (w & 1) == 0)
        *(unsigned *)(p.l1_cur + (8 * my + (r >> 1)) * p.l1_pitch + 8 * mx + 2 * w) = prmt(l1, l1n, 0x6420);
    /* 1/4 resolution from the rounded 1/2 resolution (valid for rows % 4 == 0) */
    unsigned hs = (l1 & 0xffffu) + (l1 >> 16);
    unsigned l2 = (hs + shfl_down(hs, 8) + 2) >> 2;
    unsigned l2w = l2 | (shfl_down(l2, 1) << 8) | (shfl_down(l2, 2) << 16) | (shfl_down(l2, 3) << 24);
    if ((r & 3) == 0 && w == 0)
        *(unsigned *)(p.l2_cur + (4 * my + (r >> 2)) * p.l2_pitch + 4 * mx) = l2w;

    /* chroma: 8 rows x 2 words of U and V per MB, in the second warp */
    if (t >= 32 && t < 48) {
        int c = t - 32, cr = c >> 1;
        int cwd = (p.width + 1) >> 1, chg = (p.height + 1) >> 1;
        int cx = 8 * mx + 4 * (c & 1), cy = 8 * my + cr;
        int scy = imin(cy, chg - 1);
        unsigned u, vv;
        if (nv12) {
            const unsigned char *row = src_u + scy * pitch_c;
            if (aligned && cx + 3 < cwd) {
                unsigned a0 = *(const unsigned *)(row + 2 * cx), a1 = *(const unsigned *)(row + 2 * cx + 4);
                u = prmt(a0, a1, 0x6420);
                vv = prmt(a0, a1, 0x7531);
            } else {
                u = vv = 0;
                for (int j = 0; j < 4; j++) {
                    int sx = imin(cx + j, cwd - 1);
                    u |= (unsigned)row[2 * sx] << (8 * j);
                    vv |= (unsigned)row[2 * sx + 1] << (8 * j);
                }
            }
        } else {
            u = src_word(src_u + scy * pitch_c, cx, cwd, aligned);
            vv = src_word(src_v + scy * pitch_c, cx, cwd, aligned);
        }
        *(unsigned *)(p.cur_u + cy * p.curc_pitch + cx) = u;
        *(unsigned *)(p.cur_v + cy * p.curc_pitch + cx) = vv;
    }
}

/* Intra complexity estimate (SATD against DC prediction from source
 * neighbours). Used by rate control for I pictures and for scene cuts.
 * One warp per MB (lane = 4x4 block), 4 MBs per block, one atomic per
 * block (integer sum: the order does not matter). */
KERNEL void cuh264_intra_cost(CUH264Params p)
{
    __shared__ unsigned part[4];
    int lane = tid() & 31, wi = tid() >> 5;
    int mb = bid() * 4 + wi;
    unsigned contrib = 0;
    if (mb < p.mbn) { /* whole warp */
        int mx = mb % p.mbw, my = mb / p.mbw;
        const unsigned char *src = p.cur_y + 16 * my * p.cur_pitch + 16 * mx;
        /* DC from the row above (4 words, byte sums) and the left column */
        unsigned s = 0;
        if (my > 0 && lane < 4)
            s += vabsdiff4_add(((const unsigned *)(src - p.cur_pitch))[lane], 0, 0);
        if (mx > 0 && lane < 16)
            s += src[lane * p.cur_pitch - 1];
        s = reduce16(s);
        int n = (my > 0 ? 16 : 0) + (mx > 0 ? 16 : 0);
        int dc = n ? ((int)s + n / 2) / n : 128;
        unsigned sd = 0;
        if (lane < 16) {
            int bx = 4 * (lane & 3), by = 4 * (lane >> 2);
            int d[16];
#pragma unroll
            for (int i = 0; i < 4; i++) {
                unsigned cv = *(const unsigned *)(src + (by + i) * p.cur_pitch + bx);
#pragma unroll
                for (int j = 0; j < 4; j++)
                    d[4 * i + j] = (int)((cv >> (8 * j)) & 255) - dc;
            }
            sd = satd4x4(d);
        }
        sd = reduce16(sd);
        contrib = sd + 2 * p.lambda;
    }
    if (lane == 0)
        part[wi] = contrib;
    __syncthreads();
    if (tid() == 0)
        atomic_add_u32(p.stats + CUH264_STAT_INTRA, part[0] + part[1] + part[2] + part[3]);
}

/* ------------------------------------------------------------------------ */
/* motion estimation                                                        */
/* ------------------------------------------------------------------------ */

/* Level 2 (1/4 resolution): exhaustive search +-CUH264_ME_L2_RANGE.
 * One block (128 threads) per macroblock. Thread = (column dx, group of 5
 * rows dy): every window row is fetched once and serves up to 4
 * candidates. Key (cost << 10 | raster index) as a block wide minimum. */
KERNEL void cuh264_me_l2(CUH264Params p)
{
    /* search window: rows by-12 .. by+15, bytes bx-12 .. bx+19 (8 words) */
    __shared__ unsigned win[28][8];
    __shared__ unsigned wbest[4];
    int mb = bid(), t = tid();
    int mx = mb % p.mbw, my = mb / p.mbw;
    int bx = 4 * mx, by = 4 * my;
    const int R = CUH264_ME_L2_RANGE, D = 2 * CUH264_ME_L2_RANGE + 1;
    const unsigned *plane = (const unsigned *)p.l2_prev;
    int wp = p.l2_pitch >> 2;
    {
        /* rows / words outside the plane are only used by skipped candidates */
        int r = t >> 3, w = t & 7;
        unsigned v0 = plane[clip3(0, p.l2_h - 1, by - R + r) * wp + clip3(0, wp - 1, mx - 3 + w)];
        unsigned v1 = 0;
        if (t < 28 * 8 - 128)
            v1 = plane[clip3(0, p.l2_h - 1, by - R + 16 + r) * wp + clip3(0, wp - 1, mx - 3 + w)];
        win[r][w] = v0;
        if (t < 28 * 8 - 128)
            win[16 + r][w] = v1;
    }
    const unsigned *cp = (const unsigned *)(p.l2_cur + by * p.l2_pitch) + mx;
    unsigned c0 = cp[0], c1 = cp[wp], c2 = cp[2 * wp], c3 = cp[3 * wp];
    __syncthreads();

    unsigned kmin = 0xffffffffu;
    if (t < D * 5) {
        int dxi = t % D, g = t / D; /* candidates dy + R = 5g .. 5g+4 */
        int dx = dxi - R, x = bx + dx;
        int xok = x >= 0 && x <= p.l2_w - 4;
        int wo = dxi >> 2;
        unsigned sel = prmt_sel(dxi);
        unsigned s0 = 0, s1 = 0, s2 = 0, s3 = 0, s4 = 0;
#pragma unroll
        for (int i = 0; i < 8; i++) {
            const unsigned *wr = win[5 * g + i];
            unsigned v = prmt(wr[wo], wr[wo + 1], sel);
            /* window row 5g + i is row i - j of candidate j */
            if (i < 4) s0 = vabsdiff4_add(i == 0 ? c0 : i == 1 ? c1 : i == 2 ? c2 : c3, v, s0);
            if (i >= 1 && i < 5) s1 = vabsdiff4_add(i == 1 ? c0 : i == 2 ? c1 : i == 3 ? c2 : c3, v, s1);
            if (i >= 2 && i < 6) s2 = vabsdiff4_add(i == 2 ? c0 : i == 3 ? c1 : i == 4 ? c2 : c3, v, s2);
            if (i >= 3 && i < 7) s3 = vabsdiff4_add(i == 3 ? c0 : i == 4 ? c1 : i == 5 ? c2 : c3, v, s3);
            if (i >= 4) s4 = vabsdiff4_add(i == 4 ? c0 : i == 5 ? c1 : i == 6 ? c2 : c3, v, s4);
        }
        int bxb = se_bits(16 * dx);
#pragma unroll
        for (int j = 0; j < 5; j++) {
            int dy = 5 * g + j - R, y = by + dy;
            unsigned sad = j == 0 ? s0 : j == 1 ? s1 : j == 2 ? s2 : j == 3 ? s3 : s4;
            if (xok && y >= 0 && y <= p.l2_h - 4) {
                int cost = 16 * (int)sad + p.lambda * (bxb + se_bits(16 * dy));
                unsigned key = ((unsigned)cost << 10) | (unsigned)((5 * g + j) * D + dxi);
                kmin = key < kmin ? key : kmin;
            }
        }
    }
    kmin = warp_min(kmin);
    if ((t & 31) == 0)
        wbest[t >> 5] = kmin;
    __syncthreads();
    if (t == 0) {
        unsigned best = wbest[0];
        for (int i = 1; i < 4; i++)
            best = wbest[i] < best ? wbest[i] : best;
        int c = best == 0xffffffffu ? (R * D + R) : (int)(best & 1023);
        p.mv_l2[mb] = mvpack(c % D - R, c / D - R);
    }
}

/* Level 1 (1/2 resolution): refine +-2 around the scaled L2 vector and test
 * neighbour / temporal candidates. One warp per MB (lane = candidate),
 * ML1_WARPS MBs per block, warp synchronous. */
#define ML1_WARPS 4
KERNEL void cuh264_me_l1(CUH264Params p)
{
    /* window around the grid centre: 12 rows, 5 words (covers +-2) */
    __shared__ unsigned win_s[ML1_WARPS][12][5];
    __shared__ unsigned cw_s[ML1_WARPS][16];
    int t = tid() & 31, wi = tid() >> 5;
    int mb = bid() * ML1_WARPS + wi;
    if (mb >= p.mbw * p.mbh)
        return; /* whole warp */
    unsigned (*win)[5] = win_s[wi];
    unsigned *cw = cw_s[wi];
    int mx = mb % p.mbw, my = mb / p.mbw;
    int bx = 8 * mx, by = 8 * my;
    int wp = p.l1_pitch >> 2;
    const unsigned *plane = (const unsigned *)p.l1_prev;
    int c0 = p.mv_l2[mb];
    int gx = 2 * mvux(c0), gy = 2 * mvuy(c0);
    int wx = (bx + gx - 2) >> 2, wy = by + gy - 2; /* first window word / row */
    {
        unsigned v0, v1 = 0, cv = 0;
        int i1 = t + 32;
        v0 = plane[clip3(0, p.l1_h - 1, wy + t / 5) * wp + clip3(0, wp - 1, wx + t % 5)];
        if (i1 < 60)
            v1 = plane[clip3(0, p.l1_h - 1, wy + i1 / 5) * wp + clip3(0, wp - 1, wx + i1 % 5)];
        if (t < 16)
            cv = ((const unsigned *)(p.l1_cur + (by + (t >> 1)) * p.l1_pitch))[2 * mx + (t & 1)];
        win[t / 5][t % 5] = v0;
        if (i1 < 60)
            win[i1 / 5][i1 % 5] = v1;
        if (t < 16)
            cw[t] = cv;
    }

    int cx = gx, cy = gy;
    int valid = 1;
    if (t < 25) {
        cx += t % 5 - 2;
        cy += t / 5 - 2;
    } else if (t == 25) {
        cx = cy = 0;
    } else if (t < 30) {
        int n = -1;
        if (t == 26 && mx > 0) n = mb - 1;
        if (t == 27 && my > 0) n = mb - p.mbw;
        if (t == 28 && mx < p.mbw - 1) n = mb + 1;
        if (t == 29 && my < p.mbh - 1) n = mb + p.mbw;
        if (n < 0) valid = 0;
        else { cx = 2 * mvux(p.mv_l2[n]); cy = 2 * mvuy(p.mv_l2[n]); }
    } else if (t == 30) {
        int m = p.first_p ? 0 : p.mv_prev[mb];
        cx = (mvux(m) + 4) >> 3;
        cy = (mvuy(m) + 4) >> 3;
    } else {
        valid = 0;
    }
    int x = bx + cx, y = by + cy;
    if (x < 0 || y < 0 || x > p.l1_w - 8 || y > p.l1_h - 8)
        valid = 0;
    syncwarp();
    unsigned key = 0xffffffffu;
    if (valid) {
        unsigned sad = 0;
        if (t < 25) {
            int o = x - 4 * wx, wo = o >> 2, r0 = y - wy;
            unsigned sel = prmt_sel(o);
            for (int i = 0; i < 8; i++) {
                const unsigned *wr = win[r0 + i];
                sad = vabsdiff4_add(cw[2 * i], prmt(wr[wo], wr[wo + 1], sel), sad);
                sad = vabsdiff4_add(cw[2 * i + 1], prmt(wr[wo + 1], wr[wo + 2], sel), sad);
            }
        } else {
            const unsigned char *r = p.l1_prev + y * p.l1_pitch + x;
            for (int i = 0; i < 8; i++) {
                sad = vabsdiff4_add(cw[2 * i], ld4u(r + i * p.l1_pitch), sad);
                sad = vabsdiff4_add(cw[2 * i + 1], ld4u(r + i * p.l1_pitch + 4), sad);
            }
        }
        int cost = 4 * (int)sad + p.lambda * (se_bits(8 * cx) + se_bits(8 * cy));
        key = ((unsigned)cost << 6) | (unsigned)t;
    }
    key = warp_min(key);
    if (key == 0xffffffffu) {
        if (t == 0)
            p.mv_l1[mb] = 0;
    } else if (t == (int)(key & 63))
        p.mv_l1[mb] = mvpack(cx, cy);
}

/* approximate mv predictor (median of left, top, top-right) of a packed field */
DEV void approx_mvp(const CUH264Params &p, const int *field, int scale, int mx, int my, int *px, int *py)
{
    int mb = my * p.mbw + mx;
    int a = mx > 0 ? field[mb - 1] : 0;
    int b = my > 0 ? field[mb - p.mbw] : a;
    int c = (my > 0 && mx < p.mbw - 1) ? field[mb - p.mbw + 1] : (my > 0 && mx > 0 ? field[mb - p.mbw - 1] : a);
    *px = scale * median3(mvux(a), mvux(b), mvux(c));
    *py = scale * median3(mvuy(a), mvuy(b), mvuy(c));
}

/* SAD of a 16 pixel row given as 4 words against reference bytes at r */
DEV unsigned sad_row16r(unsigned c0, unsigned c1, unsigned c2, unsigned c3, const unsigned char *r)
{
    const unsigned *w = (const unsigned *)((unsigned long long)r & ~3ull);
    unsigned sel = prmt_sel((int)((unsigned long long)r & 3));
    unsigned w0 = w[0], w1 = w[1], w2 = w[2], w3 = w[3], w4 = w[4];
    unsigned s = vabsdiff4_add(c0, prmt(w0, w1, sel), 0);
    s = vabsdiff4_add(c1, prmt(w1, w2, sel), s);
    s = vabsdiff4_add(c2, prmt(w2, w3, sel), s);
    return vabsdiff4_add(c3, prmt(w3, w4, sel), s);
}

/* Level 0 (full resolution, integer pel) on the reconstructed reference.
 * 16 candidates (3x3 grid around the scaled L1 result, spatial / temporal
 * predictors) followed by up to two 3x3 refinement steps.
 * One warp per MB, ML0_WARPS MBs per block: lane = (candidate parity, row),
 * the two half warps rate two candidates at a time; the current row stays
 * in registers, the window around the grid centre in shared memory. */
#define ML0_WARPS 4
KERNEL __attribute__((launch_bounds(32 * ML0_WARPS, 8))) void cuh264_me_l0(CUH264Params p)
{
    __shared__ unsigned win[ML0_WARPS][22][8]; /* reference window: grid centre +-3 */
    int lane = tid() & 31, wi = tid() >> 5;
    int mb = bid() * ML0_WARPS + wi;
    if (mb >= p.mbw * p.mbh)
        return; /* whole warp */
    int mx = mb % p.mbw, my = mb / p.mbw;
    const int rp = p.rec_pitch;
    int half = lane >> 4, row = lane & 15;
    int xmin, xmax, ymin, ymax;
    mv_range(p, mx, my, &xmin, &xmax, &ymin, &ymax);
    int fxmin = (xmin + 3) >> 2, fxmax = xmax >> 2, fymin = (ymin + 3) >> 2, fymax = ymax >> 2;
    int pmx, pmy;
    approx_mvp(p, p.mv_l1, 8, mx, my, &pmx, &pmy);

    /* Window around the clipped grid centre covering the 3x3 grid and two
     * refinement steps. Clipping is monotonic, so all clipped grid
     * candidates lie within +-1 of the clipped centre. Positions outside the
     * padded plane are clamped; only out of range candidates would use them. */
    int c1 = p.mv_l1[mb];
    int gx = clip3(fxmin, fxmax, 2 * mvux(c1)), gy = clip3(fymin, fymax, 2 * mvuy(c1));
    int X0 = 16 * mx + gx - 3, Y0 = 16 * my + gy - 3, wx = X0 >> 2;
    unsigned cr0, cr1, cr2, cr3;
    {
        unsigned lw[6];
#pragma unroll
        for (int k = 0; k < 6; k++) {
            int j = lane + 32 * k;
            if (j < 22 * 8) {
                int y = clip3(-CUH264_PADY, p.h16 + CUH264_PADY - 1, Y0 + (j >> 3));
                int xw = clip3(-CUH264_PADY / 4, (p.w16 + CUH264_PADY - 1) >> 2, wx + (j & 7));
                lw[k] = ((const unsigned *)(p.ref_y + y * rp))[xw];
            }
        }
        const unsigned *cp = (const unsigned *)(p.cur_y + (16 * my + row) * p.cur_pitch + 16 * mx);
        cr0 = cp[0];
        cr1 = cp[1];
        cr2 = cp[2];
        cr3 = cp[3];
#pragma unroll
        for (int k = 0; k < 6; k++) {
            int j = lane + 32 * k;
            if (j < 22 * 8)
                win[wi][j >> 3][j & 7] = lw[k];
        }
    }

    /* candidate of lane t < 16 */
    int ccx = 0, ccy = 0, cok = 0;
    if (lane < 16) {
        int t = lane;
        int fx = 2 * mvux(c1), fy = 2 * mvuy(c1);
        int valid = 1;
        if (t < 9) {
            fx += t % 3 - 1;
            fy += t / 3 - 1;
        } else if (t == 9) {
            fx = fy = 0;
        } else if (t < 14) {
            int n = -1;
            if (t == 10 && mx > 0) n = mb - 1;
            if (t == 11 && my > 0) n = mb - p.mbw;
            if (t == 12 && mx < p.mbw - 1) n = mb + 1;
            if (t == 13 && my < p.mbh - 1) n = mb + p.mbw;
            if (n < 0) valid = 0;
            else { fx = 2 * mvux(p.mv_l1[n]); fy = 2 * mvuy(p.mv_l1[n]); }
        } else if (t == 14) {
            int m = p.first_p ? 0 : p.mv_prev[mb];
            fx = (mvux(m) + 2) >> 2;
            fy = (mvuy(m) + 2) >> 2;
        } else {
            fx = (pmx + 2) >> 2;
            fy = (pmy + 2) >> 2;
        }
        ccx = clip3(fxmin, fxmax, fx);
        ccy = clip3(fymin, fymax, fy);
        cok = valid;
    }
    syncwarp();

    /* SAD of this lane's row of the candidate (fx, fy): from the window if inside */
#define ME_L0_ROW_SAD(fx, fy) ({                                                        \
        unsigned s_;                                                                    \
        if ((fx) >= gx - 3 && (fx) <= gx + 3 && (fy) >= gy - 3 && (fy) <= gy + 3) {     \
            int o_ = 16 * mx + (fx) - 4 * wx, wo_ = o_ >> 2;                            \
            const unsigned *wr_ = win[wi][16 * my + (fy) - Y0 + row];                   \
            unsigned sel_ = prmt_sel(o_);                                               \
            s_ = vabsdiff4_add(cr0, prmt(wr_[wo_], wr_[wo_ + 1], sel_), 0);             \
            s_ = vabsdiff4_add(cr1, prmt(wr_[wo_ + 1], wr_[wo_ + 2], sel_), s_);        \
            s_ = vabsdiff4_add(cr2, prmt(wr_[wo_ + 2], wr_[wo_ + 3], sel_), s_);        \
            s_ = vabsdiff4_add(cr3, prmt(wr_[wo_ + 3], wr_[wo_ + 4], sel_), s_);        \
        } else {                                                                        \
            s_ = sad_row16r(cr0, cr1, cr2, cr3, p.ref_y + (16 * my + (fy) + row) * rp + 16 * mx + (fx)); \
        }                                                                               \
        s_; })

    /* initial candidates, two per pass; key = cost << 5 | index */
    unsigned key = 0xffffffffu;
#pragma unroll
    for (int k = 0; k < 8; k++) {
        int c = 2 * k + half;
        int fx = (int)shfl_idx((unsigned)ccx, c), fy = (int)shfl_idx((unsigned)ccy, c);
        int ok = (int)shfl_idx((unsigned)cok, c);
        unsigned s2 = 0;
        if (ok)
            s2 = ME_L0_ROW_SAD(fx, fy);
        s2 = reduce16(s2);
        if (ok && row == 0) {
            int cost = (int)s2 + p.lambda * (se_bits(4 * fx - pmx) + se_bits(4 * fy - pmy));
            unsigned kk = ((unsigned)cost << 5) | (unsigned)c;
            key = kk < key ? kk : key;
        }
    }
    key = warp_min(key);
    int bi = (int)(key & 15); /* the 3x3 grid candidates are always valid */
    int bx = (int)shfl_idx((unsigned)ccx, bi), by = (int)shfl_idx((unsigned)ccy, bi);

    for (int it = 0; it < 2; it++) {
        /* index 16 + c so that the old winner (index < 16) wins ties */
        unsigned k2 = 0xffffffffu;
#pragma unroll
        for (int k = 0; k < 5; k++) {
            int c = 2 * k + half;
            int fx = bx + c % 3 - 1, fy = by + c / 3 - 1;
            int ok = c < 9 && c != 4 && fx >= fxmin && fx <= fxmax && fy >= fymin && fy <= fymax;
            unsigned s2 = 0;
            if (ok)
                s2 = ME_L0_ROW_SAD(fx, fy);
            s2 = reduce16(s2);
            if (ok && row == 0) {
                int cost = (int)s2 + p.lambda * (se_bits(4 * fx - pmx) + se_bits(4 * fy - pmy));
                unsigned kk = ((unsigned)cost << 5) | (unsigned)(16 + c);
                k2 = kk < k2 ? kk : k2;
            }
        }
        k2 = warp_min(k2);
        if (k2 >= key) /* not moved */
            break;
        int b2 = (int)(k2 & 31) - 16;
        bx += b2 % 3 - 1;
        by += b2 / 3 - 1;
        key = k2 & ~31u;
    }
#undef ME_L0_ROW_SAD
    if (lane == 0)
        p.mv_fp[mb] = mvpack(4 * bx, 4 * by);
}

/* Quarter pel refinement around the full pel vector: a 3x3 half pel step,
 * then a 3x3 quarter pel step around the winner, SATD (4x4 Hadamard) +
 * lambda * mv bits. One warp per MB, MSUB_WARPS MBs per block; lane =
 * (candidate parity, 4x4 block), five passes cover the 9 candidates. The
 * window (all candidates lie within +-3 quarter pel of the start vector: 4
 * planes F, b, h, j x 19 rows x 7 words) is in shared memory, the current
 * block in registers. */
#define MSUB_WARPS 4

KERNEL __attribute__((launch_bounds(32 * MSUB_WARPS, 8))) void cuh264_me_sub(CUH264Params p)
{
    __shared__ unsigned win[MSUB_WARPS][4][19][7];
    int lane = tid() & 31, wi = tid() >> 5;
    int mb = bid() * MSUB_WARPS + wi;
    if (mb >= p.mbw * p.mbh)
        return; /* whole warp */
    int mx = mb % p.mbw, my = mb / p.mbw;
    const int rp = p.rec_pitch;
    int m0 = p.mv_fp[mb];
    int cmx = mvux(m0), cmy = mvuy(m0);
    int ox = (cmx - 3) >> 2, oy = (cmy - 3) >> 2;
    int X0 = 16 * mx + ox, Y0 = 16 * my + oy, ws = X0 >> 2, bo = X0 - 4 * ws;
    int blk = lane & 15, bx = 4 * (blk & 3), by = 4 * (blk >> 2);
    unsigned cr0, cr1, cr2, cr3;
    {
        /* all loads are independent: issue them together */
        unsigned l0[5], l1[5], l2[5], l3[5];
#pragma unroll
        for (int k = 0; k < 5; k++) {
            int j = lane + 32 * k, r = j / 7, w = j - 7 * r;
            if (j < 133) {
                int y = clip3(-CUH264_PADY, p.h16 + CUH264_PADY - 1, Y0 + r);
                int xw = clip3(-CUH264_PADY / 4, (p.w16 + CUH264_PADY - 1) >> 2, ws + w);
                int o = y * rp + 4 * xw;
                l0[k] = *(const unsigned *)(p.ref_y + o);
                l1[k] = *(const unsigned *)(p.ref_hh + o);
                l2[k] = *(const unsigned *)(p.ref_hv + o);
                l3[k] = *(const unsigned *)(p.ref_hc + o);
            }
        }
        const unsigned *cp = (const unsigned *)(p.cur_y + (16 * my + by) * p.cur_pitch + 16 * mx + bx);
        int cpw = p.cur_pitch >> 2;
        cr0 = cp[0];
        cr1 = cp[cpw];
        cr2 = cp[2 * cpw];
        cr3 = cp[3 * cpw];
#pragma unroll
        for (int k = 0; k < 5; k++) {
            int j = lane + 32 * k, r = j / 7, w = j - 7 * r;
            if (j < 133) {
                win[wi][0][r][w] = l0[k];
                win[wi][1][r][w] = l1[k];
                win[wi][2][r][w] = l2[k];
                win[wi][3][r][w] = l3[k];
            }
        }
    }
    int pmx, pmy;
    approx_mvp(p, p.mv_fp, 1, mx, my, &pmx, &pmy);
    int xmin, xmax, ymin, ymax;
    mv_range(p, mx, my, &xmin, &xmax, &ymin, &ymax);
    syncwarp();
    /* the current block as 16 pixel values, used by all candidates */
    int cpx[16];
#pragma unroll
    for (int i = 0; i < 16; i++)
        cpx[i] = (int)(((i < 4 ? cr0 : i < 8 ? cr1 : i < 12 ? cr2 : cr3) >> (8 * (i & 3))) & 255);

    int best_satd = 0;
    for (int round = 0; round < 2; round++) {
        int step = round == 0 ? 2 : 1;
        unsigned kmin = 0xffffffffu;
        if (round == 1) {
            /* the centre of the second round is the winner of the first (its
             * SATD is known); it competes with the lowest tie-break index */
            int cost = best_satd + p.lambda * (se_bits(cmx - pmx) + se_bits(cmy - pmy));
            kmin = (unsigned)cost << 4;
        }
#pragma unroll
        for (int k = 0; k < 5; k++) {
            /* round 0: candidates 0..8 in 5 passes; round 1: the 8 around the
             * centre in 4 passes */
            if (round == 1 && k == 4)
                break;
            int idx = 2 * k + (lane >> 4);
            int c = round == 0 ? idx : idx + (idx >= 4);
            int vx = cmx + (c % 3 - 1) * step, vy = cmy + (c / 3 - 1) * step;
            int ok = c < 9 && vx >= xmin && vx <= xmax && vy >= ymin && vy <= ymax;
            unsigned sd = 0;
            if (ok) {
                const signed char *q = qpel_pairs[(vy & 3) * 4 + (vx & 3)];
                int col = bo + bx + (vx >> 2) - ox, row = by + (vy >> 2) - oy;
                int ca = col + q[1], cb = col + q[4];
                unsigned sa = prmt_sel(ca), sb = prmt_sel(cb);
                int d[16];
#pragma unroll
                for (int i = 0; i < 4; i++) {
                    const unsigned *ra = win[wi][q[0]][row + i + q[2]], *rb = win[wi][q[3]][row + i + q[5]];
                    unsigned pv = prmt(ra[ca >> 2], ra[(ca >> 2) + 1], sa);
                    /* round 0 starts at a full pel vector: only full / half pel
                     * positions, whose two samples are the same (avg4(x, x) = x) */
                    if (round)
                        pv = avg4(pv, prmt(rb[cb >> 2], rb[(cb >> 2) + 1], sb));
#pragma unroll
                    for (int j = 0; j < 4; j++)
                        d[i * 4 + j] = cpx[i * 4 + j] - (int)((pv >> (8 * j)) & 255);
                }
                sd = satd4x4(d);
            }
            sd = reduce16(sd);
            /* centre (4) gets the lowest tie-break index */
            if (ok && blk == 0) {
                int cost = (int)sd + p.lambda * (se_bits(vx - pmx) + se_bits(vy - pmy));
                unsigned key = ((unsigned)cost << 4) | (unsigned)(c == 4 ? 0 : c + 1);
                kmin = key < kmin ? key : kmin;
            }
        }
        kmin = warp_min(kmin);
        int bk = (int)(kmin & 15);
        int bi = imin(bk == 0 ? 4 : bk - 1, 8); /* the centre is always in range */
        cmx += (bi % 3 - 1) * step;
        cmy += (bi / 3 - 1) * step;
        /* SATD of the winner = its cost - lambda * mv bits */
        best_satd = (int)(kmin >> 4) - p.lambda * (se_bits(cmx - pmx) + se_bits(cmy - pmy));
    }
    if (lane == 0) {
        CUH264MBInfo *m = p.mb + mb;
        m->mv[0] = cmx;
        m->mv[1] = cmy;
        m->type = CUH264_MB_P16; /* every MB of a P picture is inter coded */
        p.me_cost[mb] = best_satd;
        atomic_add_u32(p.stats + CUH264_STAT_COST, best_satd + 2 * p.lambda);
    }
}

/* Motion vector prediction (8.4.1.3) and P_Skip vector (8.4.1.1) from the
 * current motion field. One thread per MB. In P pictures every MB is
 * inter coded with refIdx 0, intra MBs would get refIdx -1. */
KERNEL void cuh264_mvpred(CUH264Params p)
{
    int mb = bid() * bdim() + tid();
    if (mb >= p.mbn)
        return;
    int mx = mb % p.mbw, my = mb / p.mbw;
    CUH264MBInfo *m = p.mb + mb;

    int availA = mx > 0, availB = my > 0;
    int availC = my > 0 && mx < p.mbw - 1, availD = mx > 0 && my > 0;
    int nA = mb - 1, nB = mb - p.mbw, nC = mb - p.mbw + 1, nD = mb - p.mbw - 1;
    int ax = 0, ay = 0, ra = -1, bx = 0, by = 0, rb = -1, cx = 0, cy = 0, rc = -1;
    if (availA && p.mb[nA].type != CUH264_MB_I16) { ax = p.mb[nA].mv[0]; ay = p.mb[nA].mv[1]; ra = 0; }
    if (availB && p.mb[nB].type != CUH264_MB_I16) { bx = p.mb[nB].mv[0]; by = p.mb[nB].mv[1]; rb = 0; }
    if (!availC) {
        availC = availD;
        nC = nD;
    }
    if (availC && p.mb[nC].type != CUH264_MB_I16) { cx = p.mb[nC].mv[0]; cy = p.mb[nC].mv[1]; rc = 0; }
    if (!availB && !availC && availA) {
        bx = cx = ax;
        by = cy = ay;
        rb = rc = ra;
    }
    int px, py;
    int n = (ra == 0) + (rb == 0) + (rc == 0);
    int opx = m->mvp[0], opy = m->mvp[1], osx = m->pskip[0], osy = m->pskip[1];
    if (n == 1) {
        if (ra == 0)      { px = ax; py = ay; }
        else if (rb == 0) { px = bx; py = by; }
        else              { px = cx; py = cy; }
    } else {
        px = median3(ax, bx, cx);
        py = median3(ay, by, cy);
    }
    m->mvp[0] = px;
    m->mvp[1] = py;

    /* P_Skip: uses the original neighbours A and B */
    int sx = px, sy = py;
    if (!availA || !availB)
        sx = sy = 0;
    else {
        const CUH264MBInfo *A = p.mb + nA, *B = p.mb + nB;
        if ((A->type != CUH264_MB_I16 && A->mv[0] == 0 && A->mv[1] == 0) ||
            (B->type != CUH264_MB_I16 && B->mv[0] == 0 && B->mv[1] == 0))
            sx = sy = 0;
    }
    m->pskip[0] = sx;
    m->pskip[1] = sy;
    m->mvd[0] = m->mv[0] - px;
    m->mvd[1] = m->mv[1] - py;
    /* skipbias only has to look at MBs whose skip vector or predictor
     * changed: for the others it would decide exactly as last time */
    m->dirty = p.mvp_pass == 0 || px != opx || py != opy || sx != osx || sy != osy;
}

/* Bias the motion field towards P_Skip: if the skip vector is (almost) as
 * good as the searched one, take it. MBs whose skip vector and predictor did
 * not change since the last pass are left out: same inputs, same decision
 * (and a MB that took its skip vector then has mv == pskip). 16 threads (one per 4x4 block) per MB,
 * 8 MBs per block of 128 threads. */
KERNEL void cuh264_skipbias(CUH264Params p)
{
    __shared__ int satd[8];
    int t = tid(), sub = t >> 4, blk = t & 15;
    int mb = bid() * 8 + sub;
    int active = mb < p.mbn;
    int mx = 0, my = 0, vx = 0, vy = 0;
    CUH264MBInfo *m = p.mb + (active ? mb : 0);
    if (active) {
        mx = mb % p.mbw;
        my = mb / p.mbw;
        vx = m->pskip[0];
        vy = m->pskip[1];
        if (!m->dirty || (vx == m->mv[0] && vy == m->mv[1]) || !mv_in_range(p, mx, my, vx, vy))
            active = 0;
    }
    unsigned sd = 0;
    if (active) {
        int bx = 4 * (blk & 3), by = 4 * (blk >> 2);
        int X = 16 * mx + bx + (vx >> 2), Y = 16 * my + by + (vy >> 2);
        QPel q = qpel_setup_ref(p, vx & 3, vy & 3);
        int o = Y * p.rec_pitch + X;
        const unsigned char *cp = p.cur_y + (16 * my + by) * p.cur_pitch + 16 * mx + bx;
        int d[16];
#pragma unroll
        for (int i = 0; i < 4; i++) {
            unsigned pv = avg4(ld4u(q.a + o + i * p.rec_pitch), ld4u(q.b + o + i * p.rec_pitch));
            unsigned cv = *(const unsigned *)(cp + i * p.cur_pitch);
#pragma unroll
            for (int j = 0; j < 4; j++)
                d[i * 4 + j] = (int)((cv >> (8 * j)) & 255) - (int)((pv >> (8 * j)) & 255);
        }
        sd = satd4x4(d);
    }
    /* the 16 blocks of a MB are the 16 lanes of a half warp */
    sd = reduce16(sd);
    if (blk == 0)
        satd[sub] = (int)sd;
    __syncthreads();
    if (active && blk == 0) {
        int cost_mv = p.me_cost[mb] + p.lambda * (se_bits(m->mvd[0]) + se_bits(m->mvd[1]) + 1);
        if (satd[sub] <= cost_mv) {
            m->mv[0] = vx;
            m->mv[1] = vy;
            p.me_cost[mb] = satd[sub];
        }
    }
}

/* ------------------------------------------------------------------------ */
/* inter macroblock coding (P_L0_16x16 / P_Skip)                            */
/* ------------------------------------------------------------------------ */

DEV short *mb_coef(const CUH264Params &p, int mb, int slot)
{
    return p.coef + (mb * CUH264_SLOTS + slot) * 16;
}

/* chroma DC 2x2 transform (also its own inverse up to scaling) */
DEV void hadamard2x2(const int *w, int *c)
{
    c[0] = w[0] + w[1] + w[2] + w[3];
    c[1] = w[0] - w[1] + w[2] - w[3];
    c[2] = w[0] + w[1] - w[2] - w[3];
    c[3] = w[0] - w[1] - w[2] + w[3];
}

/* quantise the chroma DC of one plane, write levels and dequantised values */
DEV void chroma_dc(const int *w, int qpc, int intra, int *lev, int *dq)
{
    int c[4], f[4];
    hadamard2x2(w, c);
    int qbits = 15 + qpc / 6;
    int fq = (1 << qbits) / (intra ? 3 : 6);
    for (int k = 0; k < 4; k++)
        lev[k] = quant1(c[k], quant_mf[qpc % 6][0], qbits + 1, 2 * fq);
    hadamard2x2(lev, f);
    for (int k = 0; k < 4; k++)
        dq[k] = ((f[k] * 16 * dequant_v[qpc % 6][0]) << (qpc / 6)) >> 5;
}

DEV void fdct1d(int *a, int *b, int *c, int *d)
{
    int s03 = *a + *d, d03 = *a - *d, s12 = *b + *c, d12 = *b - *c;
    *a = s03 + s12; *b = 2 * d03 + d12; *c = s03 - s12; *d = d03 - 2 * d12;
}

DEV void idct1d(int *a, int *b, int *c, int *d)
{
    int e0 = *a + *c, e1 = *a - *c, e2 = (*b >> 1) - *d, e3 = *b + (*d >> 1);
    *a = e0 + e3; *b = e1 + e2; *c = e1 - e2; *d = e0 - e3;
}

/* bilinear chroma prediction (8.4.2.2.2) of 4 pixels: rows r0 (y) and r1
 * (y + 1), each as the words at x and x + 1. Two pixels per 32 bit word:
 * all terms are non-negative and the sum stays below 2^14, so the 16 bit
 * lanes never interact. */
DEV unsigned chroma_mc4(unsigned a0, unsigned a1, unsigned b0, unsigned b1, int wA, int wB, int wC, int wD)
{
    const unsigned m = 0x00ff00ffu;
    unsigned ev = wA * (a0 & m) + wB * (a1 & m) + wC * (b0 & m) + wD * (b1 & m) + 0x00200020u;
    unsigned od = wA * ((a0 >> 8) & m) + wB * ((a1 >> 8) & m) + wC * ((b0 >> 8) & m) + wD * ((b1 >> 8) & m) + 0x00200020u;
    return ((ev >> 6) & m) | (((od >> 6) & m) << 8);
}

/* P_L0_16x16 / P_Skip coding, one warp per MB, IMB_WARPS MBs per block (no
 * block wide barriers). Lane 0..15: luma 4x4 block (raster index), lanes
 * 16..23: chroma 4x4 block (Cb 0..3, Cr 4..7), lanes 24..31 only join the
 * shuffles. Prediction, residual, transform, quantisation, decimation score
 * and reconstruction of a block stay in the registers of its lane; the MB
 * wide decisions (decimation, chroma DC, cbp) use warp shuffles and votes.
 * Arithmetic and decisions as in the reference: transform rows before
 * columns, x264 decimation rules, inter rounding f = 1/6. */
#define IMB_WARPS 4
KERNEL __attribute__((launch_bounds(32 * IMB_WARPS, 8))) void cuh264_inter_mb(CUH264Params p)
{
    int lane = tid() & 31;
    int mb = bid() * IMB_WARPS + (tid() >> 5);
    if (mb >= p.mbw * p.mbh)
        return; /* whole warp */
    int mx = mb % p.mbw, my = mb / p.mbw;
    CUH264MBInfo *m = p.mb + mb;
    int vx = m->mv[0], vy = m->mv[1];
    int qp = p.aq ? p.qp_mb[mb] : p.qp;
    int qpc = chroma_qp(qp);
    int luma = lane < 16, chroma = lane >= 16 && lane < 24;
    int c8 = lane - 16, pl = (lane >> 2) & 1; /* chroma lanes */
    int bx = luma ? 4 * (lane & 3) : 4 * (c8 & 1), by = luma ? 4 * (lane >> 2) : 4 * ((c8 >> 1) & 1);

    /* prediction (4 words) and residual */
    unsigned pr[4];
    int d[16];
    if (luma) {
        QPel q = qpel_setup_ref(p, vx & 3, vy & 3);
        int X = 16 * mx + bx, Y = 16 * my + by;
        const int rp = p.rec_pitch;
        int o = (Y + (vy >> 2)) * rp + X + (vx >> 2);
#pragma unroll
        for (int i = 0; i < 4; i++) {
            pr[i] = avg4(ld4u(q.a + o + i * rp), ld4u(q.b + o + i * rp));
            unsigned cv = *(const unsigned *)(p.cur_y + (Y + i) * p.cur_pitch + X);
#pragma unroll
            for (int j = 0; j < 4; j++)
                d[4 * i + j] = (int)((cv >> (8 * j)) & 255) - (int)((pr[i] >> (8 * j)) & 255);
        }
    } else {
        /* lanes 24..31 compute a copy of a chroma block, never stored */
        const unsigned char *ref = pl ? p.ref_v : p.ref_u;
        const unsigned char *cur = pl ? p.cur_v : p.cur_u;
        int fx = vx & 7, fy = vy & 7;
        int wA = (8 - fx) * (8 - fy), wB = fx * (8 - fy), wC = (8 - fx) * fy, wD = fx * fy;
        int X = 8 * mx + bx, Y = 8 * my + by;
        const int rcp = p.recc_pitch;
        const unsigned char *r = ref + (Y + (vy >> 3)) * rcp + X + (vx >> 3);
        unsigned a0 = ld4u(r), a1 = ld4u(r + 1);
#pragma unroll
        for (int i = 0; i < 4; i++) {
            unsigned b0 = ld4u(r + (i + 1) * rcp), b1 = ld4u(r + (i + 1) * rcp + 1);
            pr[i] = chroma_mc4(a0, a1, b0, b1, wA, wB, wC, wD);
            unsigned cv = *(const unsigned *)(cur + (Y + i) * p.curc_pitch + X);
#pragma unroll
            for (int j = 0; j < 4; j++)
                d[4 * i + j] = (int)((cv >> (8 * j)) & 255) - (int)((pr[i] >> (8 * j)) & 255);
            a0 = b0;
            a1 = b1;
        }
    }

    /* forward transform: rows, then columns */
#pragma unroll
    for (int i = 0; i < 4; i++)
        fdct1d(&d[4 * i], &d[4 * i + 1], &d[4 * i + 2], &d[4 * i + 3]);
#pragma unroll
    for (int j = 0; j < 4; j++)
        fdct1d(&d[j], &d[4 + j], &d[8 + j], &d[12 + j]);

    /* chroma DC: the 4 DC coefficients of a plane are in lanes 16 + 4 pl + k */
    int cdc[4], cdl[4], cdq[4];
#pragma unroll
    for (int k = 0; k < 4; k++)
        cdc[k] = (int)shfl_idx((unsigned)d[0], (lane & ~3) | k);
    chroma_dc(cdc, qpc, 0, cdl, cdq);

    /* quantisation; nz: mask of non-zero levels in scan order */
    int q = luma ? qp : qpc;
    int qbits = 15 + q / 6, fq = (1 << qbits) / 6;
    int mf0 = quant_mf[q % 6][0], mf1 = quant_mf[q % 6][1], mf2 = quant_mf[q % 6][2];
    int lev[16];
#pragma unroll
    for (int k = 0; k < 16; k++)
        lev[k] = quant1(d[k], sel3(cls_of(k), mf0, mf1, mf2), qbits, fq);
    if (!luma)
        lev[0] = 0; /* chroma DC is coded separately */
    unsigned nz = 0;
    int big = 0;
#pragma unroll
    for (int s = 0; s < 16; s++) {
        int l = lev[zz_of(s)];
        nz |= (l != 0 ? 1u : 0u) << s;
        big |= l > 1 || l < -1;
    }
    if (!luma && !chroma)
        nz = 0;
    int score = nz ? (big ? 9 : dec_score_mask(nz, luma ? 0 : 1)) : 0;

    /* decimation. Luma: 8x8 quadrant = blocks b, b^1, b^4, b^5; whole MB
     * if the total score < 6, else quadrants with a score < 4. Chroma:
     * plane (4 lanes) with a score < 7 loses its AC levels. */
    int s2 = score + (int)shfl_xor((unsigned)score, 1);
    int s8 = s2 + (int)shfl_xor((unsigned)s2, 4);
    int sc = s2 + (int)shfl_xor((unsigned)s2, 2);
    int tot = s8 + (int)shfl_xor((unsigned)s8, 2);
    tot += (int)shfl_xor((unsigned)tot, 8);
    int zero = luma ? (tot < 6 || s8 < 4) : sc < 7;
    if (zero) {
        nz = 0;
#pragma unroll
        for (int k = 0; k < 16; k++)
            lev[k] = 0;
    }

    /* cbp */
    unsigned lnz = ballot(luma && nz != 0);
    unsigned cnz = ballot(chroma && nz != 0);
    unsigned dcnz = ballot(chroma && (cdl[0] | cdl[1] | cdl[2] | cdl[3]) != 0);
    int cbp = ((lnz & 0x0033u) ? 1 : 0) | ((lnz & 0x00ccu) ? 2 : 0) | ((lnz & 0x3300u) ? 4 : 0) |
              ((lnz & 0xcc00u) ? 8 : 0) | ((cnz ? 2 : (dcnz ? 1 : 0)) << 4);

    /* coefficient output (scan order) of the blocks that will be coded */
    int quad = ((lane >> 3) << 1) | ((lane & 3) >> 1);
    if ((luma && ((cbp >> quad) & 1)) || (chroma && (cbp >> 4) == 2)) {
        unsigned *co = (unsigned *)mb_coef(p, mb, luma ? 1 + blkidx_of(lane) : 19 + c8);
#pragma unroll
        for (int s = 0; s < 8; s++)
            co[s] = ((unsigned)lev[zz_of(2 * s)] & 0xffffu) | ((unsigned)lev[zz_of(2 * s + 1)] << 16);
    }
    if (luma)
        m->nnz[blkidx_of(lane)] = __builtin_popcount(nz);
    else if (chroma) {
        m->nnz[16 + c8] = __builtin_popcount(nz);
        if ((c8 & 3) == 0) {
            short *co = mb_coef(p, mb, 17 + pl);
            int n = 0;
#pragma unroll
            for (int k = 0; k < 4; k++) {
                co[k] = cdl[k];
                n += cdl[k] != 0;
            }
            m->nnz_dc[1 + pl] = n;
        }
    }
    if (lane == 0) {
        int skip = cbp == 0 && vx == m->pskip[0] && vy == m->pskip[1];
        m->type = skip ? CUH264_MB_PSKIP : CUH264_MB_P16;
        m->cbp = cbp;
        m->qp = qp;
        m->qpd = 0;
        m->nnz_dc[0] = 0;
        m->i16mode = 0;
        m->cmode = 0;
    }

    /* dequantisation, inverse transform (rows, then columns), reconstruction */
    if (!luma && !chroma)
        return;
    int dcq = cdq[c8 & 3];
    if (nz == 0 && (luma || dcq == 0)) {
        /* no residual: reconstruction = prediction */
#pragma unroll
        for (int k = 0; k < 16; k++)
            d[k] = 0;
    } else {
#pragma unroll
        for (int k = 0; k < 16; k++)
            d[k] = dequant1(lev[k], q, cls_of(k));
        if (!luma)
            d[0] = dcq;
#pragma unroll
        for (int i = 0; i < 4; i++)
            idct1d(&d[4 * i], &d[4 * i + 1], &d[4 * i + 2], &d[4 * i + 3]);
#pragma unroll
        for (int j = 0; j < 4; j++)
            idct1d(&d[j], &d[4 + j], &d[8 + j], &d[12 + j]);
    }
    unsigned char *dst = luma ? p.rec_y + (16 * my + by) * p.rec_pitch + 16 * mx + bx
                              : (pl ? p.rec_v : p.rec_u) + (8 * my + by) * p.recc_pitch + 8 * mx + bx;
    int dp = luma ? p.rec_pitch : p.recc_pitch;
#pragma unroll
    for (int i = 0; i < 4; i++) {
        unsigned w = 0;
#pragma unroll
        for (int j = 0; j < 4; j++)
            w |= (unsigned)clip1((int)((pr[i] >> (8 * j)) & 255) + ((d[4 * i + j] + 32) >> 6)) << (8 * j);
        *(unsigned *)(dst + i * dp) = w;
    }
}

/* ------------------------------------------------------------------------ */
/* intra 16x16 macroblock coding (I pictures), wavefront over diagonals     */
/* ------------------------------------------------------------------------ */

/* Wavefront with one persistent block per macroblock row. Rows are handed
 * out by an atomic ticket in launch order, so a block only ever waits for a
 * row owned by a block that is already running: no deadlock even if not all
 * rows fit on the GPU at once (GT 1030: 3 SMs). Progress is published with
 * a fence + volatile store, neighbour pixels are read with volatile loads. */
DEV int wf_take_row(const CUH264Params &p)
{
    __shared__ int row_s;
    __syncthreads(); /* the previous ticket has been read by everybody */
    if (tid() == 0)
        row_s = __atomic_fetch_add(p.wf_sync, 1, __ATOMIC_RELAXED);
    __syncthreads();
    return row_s;
}

/* 4x4 Hadamard (as hadamard4x4) of the values of lanes 0..15 (raster
 * position = lane), result for position lane. Butterflies over the lane bits
 * c (column) and r (row); output k of a dimension ends up at position
 * {0, 2, 3, 1}[k], a final shuffle puts it back. Lanes 16..31 compute
 * garbage among themselves. */
DEV int hadamard_lanes(int v, int lane)
{
    int o;
    o = (int)shfl_xor((unsigned)v, 1); v = (lane & 1) ? o - v : v + o;
    o = (int)shfl_xor((unsigned)v, 2); v = (lane & 2) ? o - v : v + o;
    o = (int)shfl_xor((unsigned)v, 4); v = (lane & 4) ? o - v : v + o;
    o = (int)shfl_xor((unsigned)v, 8); v = (lane & 8) ? o - v : v + o;
    const int pos = 0x1320;
    int r = (lane >> 2) & 3, c = lane & 3;
    return (int)shfl_idx((unsigned)v, (lane & 16) | (4 * ((pos >> (4 * r)) & 15) + ((pos >> (4 * c)) & 15)));
}

/* prediction word (4 pixels) for one row of a 4x4 block, x0/y: position of
 * the first pixel in the MB; plane: clip1((a + b (x - xc) + c (y - yc) + 16) >> 5) */
DEV unsigned plane_word(int pa, int pb, int pc, int x0, int y, int xc, int yc)
{
    unsigned w = 0;
#pragma unroll
    for (int j = 0; j < 4; j++)
        w |= (unsigned)clip1((pa + pb * (x0 + j - xc) + pc * (y - yc) + 16) >> 5) << (8 * j);
    return w;
}

DEV int satd_rows(const unsigned *sw, const unsigned *pw)
{
    int d[16];
#pragma unroll
    for (int i = 0; i < 4; i++)
#pragma unroll
        for (int j = 0; j < 4; j++)
            d[4 * i + j] = (int)((sw[i] >> (8 * j)) & 255) - (int)((pw[i] >> (8 * j)) & 255);
    return satd4x4(d);
}

/* Intra 16x16 coding of an I picture: wavefront, one warp per MB row (all
 * rows resident), MBs left to right. A MB needs its left neighbour (same
 * warp, kept in shared memory) and the row above up to x (unfiltered
 * reconstruction, top-left included; no top-right for Intra16x16).
 * Lane 0..15: luma 4x4 block (raster), 16..23: chroma block (Cb 0..3,
 * Cr 4..7), 24..31 only join the shuffles. Mode decision: SATD of all
 * allowed modes + 2 lambda for non-DC modes (first minimum in mode order);
 * the luma DC Hadamard runs as warp butterflies. Arithmetic as in H.264 /
 * as before. */
KERNEL void cuh264_intra_rows(CUH264Params p)
{
    __shared__ __align__(4) unsigned char lft[16];       /* left column (luma) */
    __shared__ __align__(4) unsigned char lftc[2][8];    /* left column (chroma) */
    __shared__ __align__(4) unsigned char top_s[20];     /* row above: columns 16x-4 .. 16x+15 */
    __shared__ __align__(4) unsigned char topc_s[2][12]; /* row above: columns 8x-4 .. 8x+7 */
    int lane = tid() & 31;
    int my = wf_take_row(p);
    if (my >= p.mbh)
        return;
    volatile int *prog = p.wf_sync + 1;
    const int rp = p.rec_pitch, rcp = p.recc_pitch;
    int luma = lane < 16, chroma = lane >= 16 && lane < 24;
    int c8 = lane - 16, pl = (lane >> 2) & 1, b4 = c8 & 3;
    int bx = luma ? (lane & 3) : (b4 & 1), by = luma ? (lane >> 2) : (b4 >> 1); /* in 4x4 units */
    int availT = my > 0;
    const int lam2 = 2 * p.lambda;

    for (int mx = 0; mx < p.mbw; mx++) {
        int mb = my * p.mbw + mx;
        CUH264MBInfo *m = p.mb + mb;
        int qp = p.aq ? p.qp_mb[mb] : p.qp;
        int qpc = chroma_qp(qp);
        int availL = mx > 0;
        unsigned sw[4];
        {
            const unsigned char *s = luma ? p.cur_y + (16 * my + 4 * by) * p.cur_pitch + 16 * mx + 4 * bx
                                          : (pl ? p.cur_v : p.cur_u) + (8 * my + 4 * by) * p.curc_pitch + 8 * mx + 4 * bx;
            int sp = luma ? p.cur_pitch : p.curc_pitch;
#pragma unroll
            for (int i = 0; i < 4; i++)
                sw[i] = *(const unsigned *)(s + i * sp);
        }
        /* the row above: final once MB (x, y-1) is done */
        if (availT) {
            if (lane == 0)
                while (prog[my - 1] < mx + 1)
                    ;
            syncwarp();
            if (lane < 5) {
                volatile const unsigned *src = (volatile const unsigned *)(p.rec_y + (16 * my - 1) * rp + 16 * mx - 4);
                ((unsigned *)top_s)[lane] = src[lane];
            } else if (lane < 11) {
                int q = (lane - 5) / 3, w = (lane - 5) % 3;
                volatile const unsigned *src = (volatile const unsigned *)((q ? p.rec_v : p.rec_u) + (8 * my - 1) * rcp + 8 * mx - 4);
                ((unsigned *)topc_s[q])[w] = src[w];
            }
        }
        syncwarp();

        /* neighbour words, 0 where not available */
        const unsigned *tw = (const unsigned *)top_s, *lw = (const unsigned *)lft;
        unsigned t1 = availT ? tw[1] : 0, t2 = availT ? tw[2] : 0, t3 = availT ? tw[3] : 0, t4 = availT ? tw[4] : 0;
        unsigned l0 = availL ? lw[0] : 0, l1 = availL ? lw[1] : 0, l2 = availL ? lw[2] : 0, l3 = availL ? lw[3] : 0;
        int both = availL && availT;
        int tl = both ? top_s[3] : 0;

        /* luma prediction parameters (all lanes) */
        int st = (int)vabsdiff4_add(t1, 0, vabsdiff4_add(t2, 0, vabsdiff4_add(t3, 0, vabsdiff4_add(t4, 0, 0))));
        int sl = (int)vabsdiff4_add(l0, 0, vabsdiff4_add(l1, 0, vabsdiff4_add(l2, 0, vabsdiff4_add(l3, 0, 0))));
        int dcpred = both ? (st + sl + 16) >> 5 : availL ? (sl + 8) >> 4 : availT ? (st + 8) >> 4 : 128;
        int pa = 0, pb = 0, pc = 0;
        if (both) {
            int H = 0, V = 0;
#pragma unroll
            for (int i = 0; i < 8; i++) {
                H += (i + 1) * (top_s[12 + i] - (6 - i >= 0 ? top_s[10 - i] : tl));
                V += (i + 1) * (lft[8 + i] - (6 - i >= 0 ? lft[6 - i] : tl));
            }
            pa = 16 * (lft[15] + top_s[19]);
            pb = (5 * H + 32) >> 6;
            pc = (5 * V + 32) >> 6;
        }
        /* chroma prediction parameters of plane pl (all lanes) */
        const unsigned *tcw = (const unsigned *)topc_s[pl], *lcw = (const unsigned *)lftc[pl];
        unsigned ct1 = availT ? tcw[1] : 0, ct2 = availT ? tcw[2] : 0;
        unsigned cl0 = availL ? lcw[0] : 0, cl1 = availL ? lcw[1] : 0;
        int tlc = both ? topc_s[pl][3] : 0;
        int cdcp;
        {
            int cst = (int)vabsdiff4_add((b4 & 1) ? ct2 : ct1, 0, 0);
            int csl = (int)vabsdiff4_add((b4 >> 1) ? cl1 : cl0, 0, 0);
            if (b4 == 0 || b4 == 3)
                cdcp = both ? (cst + csl + 4) >> 3 : availL ? (csl + 2) >> 2 : availT ? (cst + 2) >> 2 : 128;
            else if (b4 == 1)
                cdcp = availT ? (cst + 2) >> 2 : availL ? (csl + 2) >> 2 : 128;
            else
                cdcp = availL ? (csl + 2) >> 2 : availT ? (cst + 2) >> 2 : 128;
        }
        int cpa = 0, cpb = 0, cpc = 0;
        if (both) {
            int H = 0, V = 0;
#pragma unroll
            for (int i = 0; i < 4; i++) {
                H += (i + 1) * (topc_s[pl][8 + i] - (2 - i >= 0 ? topc_s[pl][6 - i] : tlc));
                V += (i + 1) * (lftc[pl][4 + i] - (2 - i >= 0 ? lftc[pl][2 - i] : tlc));
            }
            cpa = 16 * (lftc[pl][7] + topc_s[pl][11]);
            cpb = (34 * H + 32) >> 6;
            cpc = (34 * V + 32) >> 6;
        }

        /* prediction word of row i under mode md (luma: 0 V, 1 H, 2 DC,
         * 3 plane; chroma: 0 DC, 1 H, 2 V, 3 plane) */
        unsigned ltop = bx == 0 ? t1 : bx == 1 ? t2 : bx == 2 ? t3 : t4;
        unsigned lleft = by == 0 ? l0 : by == 1 ? l1 : by == 2 ? l2 : l3;
        unsigned ctop = bx ? ct2 : ct1, cleft = by ? cl1 : cl0;
#define IPRED(md, i) (luma                                                                              \
        ? ((md) == 0 ? ltop : (md) == 1 ? ((lleft >> (8 * (i))) & 255) * 0x01010101u                    \
           : (md) == 2 ? (unsigned)dcpred * 0x01010101u : plane_word(pa, pb, pc, 4 * bx, 4 * by + (i), 7, 7)) \
        : ((md) == 0 ? (unsigned)cdcp * 0x01010101u : (md) == 1 ? ((cleft >> (8 * (i))) & 255) * 0x01010101u \
           : (md) == 2 ? ctop : plane_word(cpa, cpb, cpc, 4 * bx, 4 * by + (i), 3, 3)))

        /* SATD of the 4 modes, summed over the luma lanes / chroma lanes */
        int cost[4];
#pragma unroll
        for (int md = 0; md < 4; md++) {
            unsigned pw[4];
#pragma unroll
            for (int i = 0; i < 4; i++)
                pw[i] = IPRED(md, i);
            unsigned sd = (luma || chroma) ? (unsigned)satd_rows(sw, pw) : 0u;
            cost[md] = (int)reduce16(sd);
        }
        /* mode decision: same in every lane */
        int bm = 2, cm = 0;
        {
            int okm[4] = { availT, availL, 1, both };
            int bc = INF_COST;
#pragma unroll
            for (int md = 0; md < 4; md++) {
                int c = (int)shfl_idx((unsigned)cost[md], 0) + (md == 2 ? 0 : lam2);
                if (okm[md] && c < bc) {
                    bc = c;
                    bm = md;
                }
            }
            int okc[4] = { 1, availL, availT, both };
            bc = INF_COST;
#pragma unroll
            for (int md = 0; md < 4; md++) {
                int c = (int)shfl_idx((unsigned)cost[md], 16) + (md == 0 ? 0 : lam2);
                if (okc[md] && c < bc) {
                    bc = c;
                    cm = md;
                }
            }
        }
        int mymd = luma ? bm : cm;

        /* residual of the chosen mode, transform */
        unsigned pw[4];
        int d[16];
#pragma unroll
        for (int i = 0; i < 4; i++) {
            pw[i] = mymd == 0 ? IPRED(0, i) : mymd == 1 ? IPRED(1, i) : mymd == 2 ? IPRED(2, i) : IPRED(3, i);
#pragma unroll
            for (int j = 0; j < 4; j++)
                d[4 * i + j] = (int)((sw[i] >> (8 * j)) & 255) - (int)((pw[i] >> (8 * j)) & 255);
        }
#undef IPRED
        fdct4x4(d);

        /* AC quantisation (intra rounding f = 1/3) */
        int q = luma ? qp : qpc;
        int qbits = 15 + q / 6, fq = (1 << qbits) / 3;
        int mf0 = quant_mf[q % 6][0], mf1 = quant_mf[q % 6][1], mf2 = quant_mf[q % 6][2];
        int lev[16];
        lev[0] = 0;
        int nz = 0;
#pragma unroll
        for (int k = 1; k < 16; k++) {
            lev[k] = quant1(d[k], sel3(cls_of(k), mf0, mf1, mf2), qbits, fq);
            nz += lev[k] != 0;
        }
        if (!luma && !chroma)
            nz = 0;

        /* luma DC: Hadamard over the 16 luma lanes, quantisation, scaling */
        int ldc = hadamard_lanes(d[0], lane);
        {
            int v = ldc >= 0 ? (ldc + 1) >> 1 : -((-ldc + 1) >> 1);
            int qbl = 15 + qp / 6, fql = (1 << qbl) / 3;
            ldc = quant1(v, quant_mf[qp % 6][0], qbl + 1, 2 * fql); /* level of position lane */
        }
        unsigned ldcnz = ballot(luma && ldc != 0) & 0xffffu;
        int ldq = hadamard_lanes(ldc, lane);
        {
            int ls = 16 * dequant_v[qp % 6][0], q6 = qp / 6;
            ldq = q6 >= 6 ? (ldq * ls) << (q6 - 6) : (ldq * ls + (1 << (5 - q6))) >> (6 - q6);
        }
        /* luma DC levels in scan order */
        int ldcs = (int)shfl_idx((unsigned)ldc, zz_of(lane & 15));
        /* chroma DC of plane pl: DC coefficients of lanes 16 + 4 pl + k */
        int cdc[4], cdl[4], cdq[4];
#pragma unroll
        for (int k = 0; k < 4; k++)
            cdc[k] = (int)shfl_idx((unsigned)d[0], (lane & ~3) | k);
        chroma_dc(cdc, qpc, 1, cdl, cdq);

        unsigned lnz = ballot(luma && nz != 0), cnz = ballot(chroma && nz != 0);
        unsigned dcnz = ballot(chroma && (cdl[0] | cdl[1] | cdl[2] | cdl[3]) != 0);
        int cbpc = cnz ? 2 : (dcnz ? 1 : 0);

        /* reconstruction */
        unsigned rw[4] = { 0, 0, 0, 0 };
        if (luma || chroma) {
            int r[16];
            r[0] = luma ? ldq : cdq[b4];
#pragma unroll
            for (int k = 1; k < 16; k++)
                r[k] = dequant1(lev[k], q, cls_of(k));
            idct4x4(r);
            unsigned char *dst = luma ? p.rec_y + (16 * my + 4 * by) * rp + 16 * mx + 4 * bx
                                      : (pl ? p.rec_v : p.rec_u) + (8 * my + 4 * by) * rcp + 8 * mx + 4 * bx;
            int dp = luma ? rp : rcp;
#pragma unroll
            for (int i = 0; i < 4; i++) {
                unsigned w = 0;
#pragma unroll
                for (int j = 0; j < 4; j++)
                    w |= (unsigned)clip1((int)((pw[i] >> (8 * j)) & 255) + r[4 * i + j]) << (8 * j);
                rw[i] = w;
                *(unsigned *)(dst + i * dp) = w;
            }
            /* coefficients (scan order, DC position 0) */
            unsigned *co = (unsigned *)mb_coef(p, mb, luma ? 1 + blkidx_of(lane) : 19 + c8);
#pragma unroll
            for (int s2 = 0; s2 < 8; s2++)
                co[s2] = ((unsigned)lev[zz_of(2 * s2)] & 0xffffu) | ((unsigned)lev[zz_of(2 * s2 + 1)] << 16);
            if (luma)
                m->nnz[blkidx_of(lane)] = nz;
            else
                m->nnz[16 + c8] = nz;
        }
        /* the right column (byte 3 of the right blocks' rows) is the left
         * neighbour of the next MB; everybody has read lft / lftc first */
        syncwarp();
        if (luma && bx == 3) {
#pragma unroll
            for (int i = 0; i < 4; i++)
                lft[4 * by + i] = rw[i] >> 24;
        } else if (chroma && (b4 & 1)) {
#pragma unroll
            for (int i = 0; i < 4; i++)
                lftc[pl][4 * by + i] = rw[i] >> 24;
        }
        if (lane < 16)
            mb_coef(p, mb, 0)[lane] = (short)ldcs;
        if (chroma && b4 == 0) {
            short *co = mb_coef(p, mb, 17 + pl);
            int n = 0;
#pragma unroll
            for (int k = 0; k < 4; k++) {
                co[k] = cdl[k];
                n += cdl[k] != 0;
            }
            m->nnz_dc[1 + pl] = n;
        }
        if (lane == 0) {
            /* Intra16x16 codes either all 16 AC blocks or none */
            m->type = CUH264_MB_I16;
            m->i16mode = bm;
            m->cmode = cm;
            m->cbp = (lnz & 0xffffu ? 15 : 0) | (cbpc << 4);
            m->qp = qp;
            m->qpd = 0;
            m->nnz_dc[0] = __builtin_popcount(ldcnz);
            m->mv[0] = m->mv[1] = 0;
            m->mvd[0] = m->mvd[1] = 0;
            m->mvp[0] = m->mvp[1] = 0;
            m->pskip[0] = m->pskip[1] = 0;
        }
        /* publish: all stores visible before the counter moves */
        __nvvm_membar_gl();
        syncwarp();
        if (lane == 0)
            prog[my] = mx + 1;
    }
}

/* ------------------------------------------------------------------------ */
/* CAVLC entropy coding                                                     */
/* ------------------------------------------------------------------------ */

DEV int nc_luma(const CUH264Params &p, int mb, int mx, int my, int bx, int by)
{
    const CUH264MBInfo *m = p.mb + mb;
    int a = -1, b = -1;
    if (bx > 0)
        a = m->nnz[blkidx_of(by * 4 + bx - 1)];
    else if (mx > 0)
        a = p.mb[mb - 1].nnz[blkidx_of(by * 4 + 3)];
    if (by > 0)
        b = m->nnz[blkidx_of((by - 1) * 4 + bx)];
    else if (my > 0)
        b = p.mb[mb - p.mbw].nnz[blkidx_of(12 + bx)];
    if (a >= 0 && b >= 0)
        return (a + b + 1) >> 1;
    if (a >= 0)
        return a;
    if (b >= 0)
        return b;
    return 0;
}

DEV int nc_chroma(const CUH264Params &p, int mb, int mx, int my, int pl, int blk)
{
    const CUH264MBInfo *m = p.mb + mb;
    int bx = blk & 1, by = blk >> 1;
    int a = -1, b = -1;
    if (bx > 0)
        a = m->nnz[16 + pl * 4 + blk - 1];
    else if (mx > 0)
        a = p.mb[mb - 1].nnz[16 + pl * 4 + by * 2 + 1];
    if (by > 0)
        b = m->nnz[16 + pl * 4 + blk - 2];
    else if (my > 0)
        b = p.mb[mb - p.mbw].nnz[16 + pl * 4 + 2 + bx];
    if (a >= 0 && b >= 0)
        return (a + b + 1) >> 1;
    if (a >= 0)
        return a;
    if (b >= 0)
        return b;
    return 0;
}

/* one thread per (macroblock, slot): code one residual block */
KERNEL void cuh264_cavlc(CUH264Params p)
{
    int gid = bid() * bdim() + tid();
    if (gid >= p.mbn * CUH264_SLOTS)
        return;
    int mb = gid / CUH264_SLOTS, slot = gid % CUH264_SLOTS;
    int mx = mb % p.mbw, my = mb / p.mbw;
    const CUH264MBInfo *m = p.mb + mb;
    int type = m->type, cbpl = m->cbp & 15, cbpc = m->cbp >> 4;
    int coded = 0, maxnum = 16, start = 0, nC = 0;

    if (type == CUH264_MB_PSKIP) {
        coded = 0;
    } else if (slot == 0) {
        coded = type == CUH264_MB_I16;
        if (coded)
            nC = nc_luma(p, mb, mx, my, 0, 0);
    } else if (slot <= 16) {
        int b = slot - 1;
        if (type == CUH264_MB_I16) {
            coded = cbpl != 0;
            start = 1;
            maxnum = 15;
        } else {
            coded = (cbpl >> (b >> 2)) & 1;
        }
        if (coded)
            nC = nc_luma(p, mb, mx, my, blkx_of(b), blky_of(b));
    } else if (slot <= 18) {
        coded = cbpc != 0;
        maxnum = 4;
        nC = -1;
    } else {
        int c = slot - 19;
        coded = cbpc == 2;
        start = 1;
        maxnum = 15;
        if (coded)
            nC = nc_chroma(p, mb, mx, my, c >> 2, c & 3);
    }
    if (!coded) {
        p.slot_len[gid] = 0;
        return;
    }
    BW b;
    bw_init(b, p.slot_bits + gid * CUH264_SLOT_WORDS, CUH264_SLOT_WORDS);
    cavlc_residual(b, mb_coef(p, mb, slot) + start, maxnum, nC);
    bw_flush(b);
    p.slot_len[gid] = b.total;
    if (b.ovf)
        atomic_or_u32(p.stats + CUH264_STAT_ERROR, 1);
}

KERNEL void cuh264_mark_coded(CUH264Params p)
{
    int mb = bid() * bdim() + tid();
    if (mb >= p.mbn)
        return;
    int skip = p.mb[mb].type == CUH264_MB_PSKIP;
    p.coded_idx[mb] = skip ? -1 : mb;
    if (skip)
        atomic_add_u32(p.stats + CUH264_STAT_SKIP, 1);
}

/* single block (1024 threads) inclusive max scan, in place */
KERNEL void cuh264_scan_max(int *data, int n)
{
    __shared__ int s[1024];
    int t = tid();
    int per = (n + 1023) >> 10;
    int b = t * per, e = imin(n, b + per);
    int v = -1;
    for (int i = b; i < e; i++)
        v = imax(v, data[i]);
    s[t] = v;
    __syncthreads();
    for (int off = 1; off < 1024; off <<= 1) {
        int o = t >= off ? s[t - off] : -1;
        __syncthreads();
        s[t] = imax(s[t], o);
        __syncthreads();
    }
    int run = t > 0 ? s[t - 1] : -1;
    for (int i = b; i < e; i++) {
        run = imax(run, data[i]);
        data[i] = run;
    }
}

/* macroblock header (mb_skip_run, mb_type, prediction, cbp, qp delta) and
 * the bit offsets of all parts inside the macroblock. Entry mbn writes the
 * slice tail (trailing skip run + rbsp stop bit). */
KERNEL void cuh264_mb_header(CUH264Params p)
{
    int mb = bid() * bdim() + tid();
    if (mb > p.mbn)
        return;
    BW b;
    bw_init(b, p.hdr_bits + mb * CUH264_HDR_WORDS, CUH264_HDR_WORDS);
    int pslice = p.slice_type == 0;

    if (mb == p.mbn) {
        if (pslice) {
            int last = p.coded_idx[p.mbn - 1];
            int trailing = p.mbn - 1 - last;
            if (trailing > 0)
                bw_ue(b, trailing);
        }
        bw_put(b, 1, 1); /* rbsp_stop_one_bit */
        bw_flush(b);
        p.hdr_len[mb] = b.total;
        p.mb_bits[mb] = b.total;
        return;
    }

    const CUH264MBInfo *m = p.mb + mb;
    if (m->type == CUH264_MB_PSKIP) {
        p.hdr_len[mb] = 0;
        p.mb_bits[mb] = 0;
        return;
    }
    if (pslice) {
        int prev = mb > 0 ? p.coded_idx[mb - 1] : -1;
        bw_ue(b, mb - prev - 1);
    }
    int cbpl = m->cbp & 15, cbpc = m->cbp >> 4;
    if (m->type == CUH264_MB_I16) {
        int t = 1 + m->i16mode + 4 * cbpc + (cbpl ? 12 : 0);
        bw_ue(b, pslice ? t + 5 : t);
        bw_ue(b, m->cmode);
        bw_se(b, m->qpd);
    } else {
        bw_ue(b, 0); /* P_L0_16x16 */
        bw_se(b, m->mvd[0]);
        bw_se(b, m->mvd[1]);
        bw_ue(b, cuh264_inter_cbp_to_golomb[m->cbp]);
        if (m->cbp)
            bw_se(b, m->qpd);
    }
    bw_flush(b);
    if (b.ovf)
        atomic_or_u32(p.stats + CUH264_STAT_ERROR, 2);
    int off = b.total;
    p.hdr_len[mb] = off;
    unsigned short *po = p.part_off + mb * CUH264_PARTS;
    po[0] = 0;
    for (int s = 0; s < CUH264_SLOTS; s++) {
        po[1 + s] = off;
        off += p.slot_len[mb * CUH264_SLOTS + s];
    }
    p.mb_bits[mb] = off;
}

/* exclusive scan of the macroblock bit lengths (single block of 1024),
 * total size to stats, clears the output words that will be written */
KERNEL void cuh264_scan_bits(CUH264Params p)
{
    __shared__ unsigned s[1024];
    int t = tid();
    int n = p.mbn + 1;
    int per = (n + 1023) >> 10;
    int b = t * per, e = imin(n, b + per);
    unsigned v = 0;
    for (int i = b; i < e; i++)
        v += p.mb_bits[i];
    s[t] = v;
    __syncthreads();
    for (int off = 1; off < 1024; off <<= 1) {
        unsigned o = t >= off ? s[t - off] : 0;
        __syncthreads();
        s[t] += o;
        __syncthreads();
    }
    unsigned run = (unsigned)p.sh_bits + (t > 0 ? s[t - 1] : 0);
    for (int i = b; i < e; i++) {
        p.mb_off[i] = run;
        run += p.mb_bits[i];
    }
    unsigned total = (unsigned)p.sh_bits + s[1023];
    if (t == 0)
        p.stats[CUH264_STAT_BITS] = total;
    int nw = (int)((total + 31) >> 5) + 1;
    if (nw > p.out_words_cap) {
        if (t == 0)
            atomic_or_u32(p.stats + CUH264_STAT_ERROR, 4);
        nw = p.out_words_cap;
    }
    for (int i = t; i < nw; i += 1024)
        p.out_words[i] = 0;
}

/* scatter all parts into the output bitstream; thread per (mb, part) */
KERNEL void cuh264_write(CUH264Params p)
{
    int gid = bid() * bdim() + tid();
    int mb = gid / CUH264_PARTS, part = gid % CUH264_PARTS;
    if (gid == 0)
        copy_bits(p.out_words, 0, p.sh_words, p.sh_bits);
    if (mb > p.mbn || (mb == p.mbn && part > 0))
        return;
    unsigned off = p.mb_off[mb];
    const unsigned *src;
    int nbits;
    if (part == 0) {
        src = p.hdr_bits + mb * CUH264_HDR_WORDS;
        nbits = p.hdr_len[mb];
    } else {
        int s = mb * CUH264_SLOTS + part - 1;
        src = p.slot_bits + s * CUH264_SLOT_WORDS;
        nbits = p.slot_len[s];
        off += p.part_off[mb * CUH264_PARTS + part];
    }
    if (nbits <= 0)
        return;
    if (((off + nbits + 31) >> 5) + 1 > (unsigned)p.out_words_cap)
        return;
    copy_bits(p.out_words, off, src, nbits);
}

/* ------------------------------------------------------------------------ */
/* deblocking filter (8.7), wavefront over diagonals, 32 threads per MB     */
/* ------------------------------------------------------------------------ */

DEV void filter_line(unsigned char *q0p, int step, int bS, int alpha, int beta, int tc0, int chroma)
{
    int p0 = q0p[-step], p1 = q0p[-2 * step], q0 = q0p[0], q1 = q0p[step];
    if (!(iabs(p0 - q0) < alpha && iabs(p1 - p0) < beta && iabs(q1 - q0) < beta))
        return;
    if (bS < 4) {
        if (chroma) {
            int tc = tc0 + 1;
            int delta = clip3(-tc, tc, (((q0 - p0) << 2) + (p1 - q1) + 4) >> 3);
            q0p[-step] = clip1(p0 + delta);
            q0p[0] = clip1(q0 - delta);
        } else {
            int p2 = q0p[-3 * step], q2 = q0p[2 * step];
            int ap = iabs(p2 - p0), aq = iabs(q2 - q0);
            int tc = tc0 + (ap < beta) + (aq < beta);
            int delta = clip3(-tc, tc, (((q0 - p0) << 2) + (p1 - q1) + 4) >> 3);
            q0p[-step] = clip1(p0 + delta);
            q0p[0] = clip1(q0 - delta);
            if (ap < beta)
                q0p[-2 * step] = p1 + clip3(-tc0, tc0, (p2 + ((p0 + q0 + 1) >> 1) - (p1 << 1)) >> 1);
            if (aq < beta)
                q0p[step] = q1 + clip3(-tc0, tc0, (q2 + ((p0 + q0 + 1) >> 1) - (q1 << 1)) >> 1);
        }
    } else {
        if (chroma) {
            q0p[-step] = (2 * p1 + p0 + q1 + 2) >> 2;
            q0p[0] = (2 * q1 + q0 + p1 + 2) >> 2;
        } else {
            int p2 = q0p[-3 * step], q2 = q0p[2 * step];
            int p3 = q0p[-4 * step], q3 = q0p[3 * step];
            int ap = iabs(p2 - p0), aq = iabs(q2 - q0);
            int strong = iabs(p0 - q0) < ((alpha >> 2) + 2);
            if (ap < beta && strong) {
                q0p[-step] = (p2 + 2 * p1 + 2 * p0 + 2 * q0 + q1 + 4) >> 3;
                q0p[-2 * step] = (p2 + p1 + p0 + q0 + 2) >> 2;
                q0p[-3 * step] = (2 * p3 + 3 * p2 + p1 + p0 + q0 + 4) >> 3;
            } else {
                q0p[-step] = (2 * p1 + p0 + q1 + 2) >> 2;
            }
            if (aq < beta && strong) {
                q0p[0] = (p1 + 2 * p0 + 2 * q0 + 2 * q1 + q2 + 4) >> 3;
                q0p[step] = (p0 + q0 + q1 + q2 + 2) >> 2;
                q0p[2 * step] = (2 * q3 + 3 * q2 + q1 + q0 + p0 + 4) >> 3;
            } else {
                q0p[0] = (2 * q1 + q0 + p1 + 2) >> 2;
            }
        }
    }
}

/* boundary strength of the edge between 4x4 blocks P and Q.
 * Edge e (0 = macroblock edge), k = index of the 4x4 block along the edge.
 * vert: vertical edge (P left of Q), otherwise horizontal (P above Q). */
DEV int bs_edge(const CUH264MBInfo *q, const CUH264MBInfo *n, int e, int k, int vert)
{
    int qb = vert ? blkidx_of(k * 4 + e) : blkidx_of(e * 4 + k);
    if (e == 0) {
        if (n->type == CUH264_MB_I16 || q->type == CUH264_MB_I16)
            return 4;
        int pb = vert ? blkidx_of(k * 4 + 3) : blkidx_of(12 + k);
        if (n->nnz[pb] || q->nnz[qb])
            return 2;
        if (iabs(n->mv[0] - q->mv[0]) >= 4 || iabs(n->mv[1] - q->mv[1]) >= 4)
            return 1;
        return 0;
    }
    if (q->type == CUH264_MB_I16)
        return 3;
    int pb = vert ? blkidx_of(k * 4 + e - 1) : blkidx_of((e - 1) * 4 + k);
    if (q->nnz[pb] || q->nnz[qb])
        return 2;
    return 0;
}

DEV void deblock_edge(unsigned char *q0p, int step, int bS, int qpav, int chroma)
{
    if (!bS)
        return;
    int ia = clip3(0, 51, qpav), ib = clip3(0, 51, qpav);
    int alpha = cuh264_alpha[ia], beta = cuh264_beta[ib];
    int tc0 = bS < 4 ? cuh264_tc0[ia][bS - 1] : 0;
    filter_line(q0p, step, bS, alpha, beta, tc0, chroma);
}

/* Deblocking wavefront. In H.264 order (MBs in raster order, per MB first
 * the vertical edges left to right, then the horizontal edges top to
 * bottom) MB (x, y) needs MB (x-1, y) completely and, for its top edge, the
 * final rows above: MB (x, y-1) and the left edge filtering of MB
 * (x+1, y-1). Luma and chroma are independent planes and run as two
 * separate wavefronts: one block (64 threads) per MB row, warp 0 filters
 * luma, warp 1 chroma, each with its own progress counters (wf_sync[1 + y]
 * luma, wf_sync[1 + mbh + y] chroma) and no block wide barriers.
 * Per MB and warp:
 *  - the own pixels and macroblock infos were prefetched into registers
 *    during the previous MB (nobody modifies them before this MB),
 *  - the columns left of the MB are the final columns of the previous MB
 *    and are kept from the shared tile,
 *  - the vertical edges only touch the MB's own rows, so they are filtered
 *    before waiting for the row above,
 *  - after the wait the rows above are loaded and the horizontal edges
 *    filtered; filtering itself is unchanged (filter_line).
 * Tiles: luma Y[r][c] = pixel (16x - 4 + c, 16y - 4 + r), chroma
 * C[pl][r][c] = (8x - 4 + c, 8y - 2 + r). Chroma filtering only changes p0
 * and q0. */
KERNEL __attribute__((launch_bounds(64, 16))) void cuh264_deblock_rows(CUH264Params p)
{
    __shared__ __align__(4) unsigned char Y[20][20];
    __shared__ __align__(4) unsigned char C[2][10][12];
    __shared__ __align__(16) CUH264MBInfo info[2][3]; /* per warp: q, left, top */
    int t = tid(), lane = t & 31, wp = t >> 5;
    const int rp = p.rec_pitch, rcp = p.recc_pitch;
    /* rows are taken in order; with fewer blocks than rows a block filters
     * several rows one after the other */
    for (;;) {
    int my = wf_take_row(p);
    if (my >= p.mbh)
        return;
        volatile int *prog = p.wf_sync + 1 + (wp ? p.mbh : 0);
        const unsigned *mi = (const unsigned *)p.mb;
        unsigned *iq = (unsigned *)&info[wp][0], *il = (unsigned *)&info[wp][1], *it = (unsigned *)&info[wp][2];

        /* prefetch of MB x: luma 2 words (rows L >> 2 and 8 + (L >> 2), word
         * L & 3), chroma 1 word (plane L >> 4, row (L >> 1) & 7, word L & 1);
         * info word L & 15 of the MB (lanes 0..15) or of the MB above (16..31) */
        unsigned pf0 = 0, pf1 = 0, pfi = 0;
    #define DBK_PREFETCH(x) do {                                                                       \
            int mb_ = my * p.mbw + (x);                                                                \
            if (wp == 0) {                                                                             \
                const unsigned *s_ = (const unsigned *)(p.rec_y + (16 * my + (lane >> 2)) * rp + 16 * (x)) + (lane & 3); \
                pf0 = s_[0];                                                                           \
                pf1 = s_[2 * rp];                                                                      \
            } else {                                                                                   \
                const unsigned char *pp_ = (lane >> 4) ? p.rec_v : p.rec_u;                            \
                pf0 = ((const unsigned *)(pp_ + (8 * my + ((lane >> 1) & 7)) * rcp + 8 * (x)))[lane & 1]; \
            }                                                                                          \
            int n_ = lane < 16 ? mb_ : (my > 0 ? mb_ - p.mbw : mb_);                                   \
            pfi = mi[n_ * 16 + (lane & 15)];                                                           \
        } while (0)
        DBK_PREFETCH(0);
        unsigned strip = 0; /* luma: Y row 4 + lane, columns 16..19 of the previous MB */

        for (int mx = 0; mx < p.mbw; mx++) {
            /* tile and infos of this MB */
            if (lane < 16) {
                unsigned old = iq[lane];
                il[lane] = old; /* left = previous MB (unused at x = 0) */
                iq[lane] = pfi;
            } else
                it[lane - 16] = pfi;
            if (wp == 0) {
                *(unsigned *)&Y[4 + (lane >> 2)][4 + 4 * (lane & 3)] = pf0;
                *(unsigned *)&Y[12 + (lane >> 2)][4 + 4 * (lane & 3)] = pf1;
                if (lane < 16)
                    *(unsigned *)&Y[4 + lane][0] = strip;
            } else {
                int pl = lane >> 4, r = (lane >> 1) & 7, w = lane & 1;
                unsigned char *row = C[pl][2 + r];
                if (w == 0) /* columns 8x-4..8x-1 = columns 8..11 of the previous tile */
                    *(unsigned *)&row[0] = *(const unsigned *)&row[8];
                syncwarp();
                *(unsigned *)&row[4 + 4 * w] = pf0;
            }
            if (mx + 1 < p.mbw)
                DBK_PREFETCH(mx + 1);
            syncwarp();

            /* boundary strengths: lane = (horizontal, edge, segment) */
            int bs;
            {
                int hor = lane >> 4, e = (lane >> 2) & 3, k = lane & 3;
                int avail = e > 0 || (hor ? my > 0 : mx > 0);
                bs = avail ? bs_edge(&info[wp][0], &info[wp][hor ? 2 : 1], e, k, !hor) : 0;
            }
            int qpq = info[wp][0].qp;
            int qpl = mx > 0 ? info[wp][1].qp : qpq, qpt = info[wp][2].qp; /* no left MB at x = 0 */

            if (wp == 0) {
                /* luma: line = row (vertical edges) / column (horizontal edges) */
                /* the 8 strengths of this lane's line, 4 bits each */
                int seg = (lane & 15) >> 2;
                unsigned bsp = 0;
    #pragma unroll
                for (int k = 0; k < 8; k++)
                    bsp |= shfl_idx(bs, 4 * k + seg) << (4 * k);
                if (lane < 16) {
                    unsigned char *r = &Y[4 + lane][4];
                    deblock_edge(r, 1, bsp & 15, (qpl + qpq + 1) >> 1, 0);
                    deblock_edge(r + 4, 1, (bsp >> 4) & 15, qpq, 0);
                    deblock_edge(r + 8, 1, (bsp >> 8) & 15, qpq, 0);
                    deblock_edge(r + 12, 1, (bsp >> 12) & 15, qpq, 0);
                }
                /* rows above: final once MB (x+1, y-1) is done */
                if (my > 0) {
                    if (lane == 0) {
                        int need = imin(mx + 2, p.mbw);
                        while (prog[my - 1] < need)
                            ;
                    }
                    syncwarp();
                    if (lane < 16) {
                        volatile const unsigned *src = (volatile const unsigned *)(p.rec_y + (16 * my - 4 + (lane >> 2)) * rp + 16 * mx);
                        *(unsigned *)&Y[lane >> 2][4 + 4 * (lane & 3)] = src[lane & 3];
                    }
                }
                syncwarp();
                if (lane < 16) {
                    unsigned char *c = &Y[4][4 + lane];
                    deblock_edge(c, 20, (bsp >> 16) & 15, (qpt + qpq + 1) >> 1, 0);
                    deblock_edge(c + 80, 20, (bsp >> 20) & 15, qpq, 0);
                    deblock_edge(c + 160, 20, (bsp >> 24) & 15, qpq, 0);
                    deblock_edge(c + 240, 20, bsp >> 28, qpq, 0);
                }
                syncwarp();
                /* write back: the 3 rows above (own columns), the MB rows with
                 * the 4 columns to the left; keep columns 16..19 as next strip */
                unsigned *dst = (unsigned *)(p.rec_y + (16 * my - 4) * rp + 16 * mx - 4);
                for (int i = lane; i < 92; i += 32) {
                    int r, w;
                    if (i < 12) {
                        r = 1 + i / 4;
                        w = 1 + (i & 3);
                        if (my == 0)
                            continue;
                    } else {
                        r = 4 + (i - 12) / 5;
                        w = (i - 12) % 5;
                        if (w == 0 && mx == 0)
                            continue;
                    }
                    dst[r * (rp >> 2) + w] = *(const unsigned *)&Y[r][4 * w];
                }
                if (lane < 16)
                    strip = *(const unsigned *)&Y[4 + lane][16];
            } else {
                /* chroma: lane = (plane, line); edges 0 and 2 of the luma grid */
                int seg = (lane & 7) >> 1;
                int bv0 = (int)shfl_idx(bs, 0 + seg), bv1 = (int)shfl_idx(bs, 8 + seg);
                int bh0 = (int)shfl_idx(bs, 16 + seg), bh1 = (int)shfl_idx(bs, 24 + seg);
                int cq = chroma_qp(qpq);
                int pl = (lane >> 3) & 1, ln = lane & 7;
                if (lane < 16) {
                    unsigned char *r = &C[pl][2 + ln][4];
                    deblock_edge(r, 1, bv0, (chroma_qp(qpl) + cq + 1) >> 1, 1);
                    deblock_edge(r + 4, 1, bv1, cq, 1);
                }
                if (my > 0) {
                    if (lane == 0) {
                        int need = imin(mx + 2, p.mbw);
                        while (prog[my - 1] < need)
                            ;
                    }
                    syncwarp();
                    if (lane < 8) {
                        int q = lane >> 2, r = (lane >> 1) & 1, w = lane & 1;
                        volatile const unsigned *src = (volatile const unsigned *)((q ? p.rec_v : p.rec_u) +
                                                                                  (8 * my - 2 + r) * rcp + 8 * mx);
                        *(unsigned *)&C[q][r][4 + 4 * w] = src[w];
                    }
                }
                syncwarp();
                if (lane < 16) {
                    unsigned char *c = &C[pl][2][4 + ln];
                    deblock_edge(c, 12, bh0, (chroma_qp(qpt) + cq + 1) >> 1, 1);
                    deblock_edge(c + 48, 12, bh1, cq, 1);
                }
                syncwarp();
                /* write back: row 8y-1 (own columns), rows 8y..8y+7 from 8x-4 */
                for (int i = lane; i < 52; i += 32) {
                    int q, r, w;
                    if (i < 4) {
                        q = i >> 1;
                        r = 1;
                        w = 1 + (i & 1);
                        if (my == 0)
                            continue;
                    } else {
                        int j = i - 4;
                        q = j / 24;
                        r = 2 + (j % 24) / 3;
                        w = (j % 24) % 3;
                        if (w == 0 && mx == 0)
                            continue;
                    }
                    ((unsigned *)((q ? p.rec_v : p.rec_u) + (8 * my - 2 + r) * rcp + 8 * mx - 4))[w] =
                        *(const unsigned *)&C[q][r][4 * w];
                }
            }
            /* publish: all lanes' stores are visible before the counter moves */
            __nvvm_membar_gl();
            syncwarp();
            if (lane == 0)
                prog[my] = mx + 1;
        }
    #undef DBK_PREFETCH
    }
}

/* ------------------------------------------------------------------------ */
/* reference preparation: border padding and half-pel planes                */
/* ------------------------------------------------------------------------ */

/* Edge replication into the padding. grid: x = plane (0 Y, 1 U, 2 V),
 * y = 4 padded rows, 64 threads (16 per row), word stores. Only border
 * pixels are touched. */
KERNEL void cuh264_pad(CUH264Params p)
{
    int pl = (int)blockIdx.x, t = tid();
    unsigned char *base = pl == 0 ? p.rec_y : pl == 1 ? p.rec_u : p.rec_v;
    int pad = pl ? CUH264_PADC : CUH264_PADY;
    int w = pl ? p.w16 >> 1 : p.w16, h = pl ? p.h16 >> 1 : p.h16;
    int pitch = pl ? p.recc_pitch : p.rec_pitch;
    int y = 4 * (int)blockIdx.y + (t >> 4) - pad, k = t & 15;
    if (y >= h + pad)
        return;
    const unsigned char *src = base + clip3(0, h - 1, y) * pitch;
    unsigned *dst = (unsigned *)(base + y * pitch - pad); /* word i = columns 4i - pad .. */
    if (y < 0 || y >= h) {
        for (int i = k; i < (w + 2 * pad) >> 2; i += 16)
            dst[i] = hp_word(src, 4 * i - pad, w);
    } else {
        int pw = pad >> 2; /* words per side */
        if (k < 2 * pw) {
            int i = k < pw ? k : (w >> 2) + k;
            dst[i] = hp_word(src, 4 * i - pad, w);
        }
    }
}

/* Half-pel planes (8.4.2.2.1) of the padded reference: b (horizontal),
 * h (vertical), j (centre). The input comes from the inner picture with
 * clamped coordinates, which is exactly the padded plane, so this does not
 * depend on cuh264_pad. A thread computes 4 x HP_ROWS pixels of each plane
 * with the 6-tap filters on registers, streaming down the rows; neighbour
 * columns come from the adjacent lanes. Block: 32 x 4 threads = 128 x 32
 * pixels. */
#define HP_ROWS 8
DEV int tap6(int a, int b, int c, int d, int e, int f) { return a - 5 * b + 20 * c + 20 * d - 5 * e + f; }

KERNEL void cuh264_hpel(CUH264Params p)
{
    int lane = tid() & 31;
    int xo = ((int)blockIdx.x * 32 + lane) * 4 - CUH264_PADY;
    int yo = ((int)blockIdx.y * 4 + (tid() >> 5)) * HP_ROWS - CUH264_PADY;
    int store = xo < p.w16 + CUH264_PADY;
    const int rp = p.rec_pitch;
    int pix[6][4], hb[6][4]; /* sliding windows: pixels at xo+k, b-sums at xo+k+1/2 */
#pragma unroll
    for (int i = 0; i < HP_ROWS + 5; i++) {
        const unsigned char *row = p.rec_y + clip3(0, p.h16 - 1, yo - 2 + i) * rp;
        unsigned l = hp_word(row, xo - 4, p.w16), c = hp_word(row, xo, p.w16), r = hp_word(row, xo + 4, p.w16);
        int q[9]; /* columns xo-2 .. xo+6 */
        q[0] = (l >> 16) & 255; q[1] = l >> 24;
#pragma unroll
        for (int k = 0; k < 4; k++)
            q[2 + k] = (c >> (8 * k)) & 255;
#pragma unroll
        for (int k = 0; k < 3; k++)
            q[6 + k] = (r >> (8 * k)) & 255;
        /* shift the windows */
#pragma unroll
        for (int j = 0; j < 5; j++)
#pragma unroll
            for (int k = 0; k < 4; k++) {
                pix[j][k] = pix[j + 1][k];
                hb[j][k] = hb[j + 1][k];
            }
#pragma unroll
        for (int k = 0; k < 4; k++) {
            pix[5][k] = q[k + 2];
            hb[5][k] = tap6(q[k], q[k + 1], q[k + 2], q[k + 3], q[k + 4], q[k + 5]);
        }
        if (i >= 5) {
            int y = yo + i - 5;
            unsigned wb = 0, wh = 0, wj = 0;
#pragma unroll
            for (int k = 0; k < 4; k++) {
                int vb = clip1((hb[2][k] + 16) >> 5);
                int vh = clip1((tap6(pix[0][k], pix[1][k], pix[2][k], pix[3][k], pix[4][k], pix[5][k]) + 16) >> 5);
                int vj = clip1((tap6(hb[0][k], hb[1][k], hb[2][k], hb[3][k], hb[4][k], hb[5][k]) + 512) >> 10);
                wb |= (unsigned)vb << (8 * k);
                wh |= (unsigned)vh << (8 * k);
                wj |= (unsigned)vj << (8 * k);
            }
            if (store && y < p.h16 + CUH264_PADY) {
                int o = y * rp + xo;
                *(unsigned *)(p.ref_hh + o) = wb;
                *(unsigned *)(p.ref_hv + o) = wh;
                *(unsigned *)(p.ref_hc + o) = wj;
            }
        }
    }
}

/* remember the final motion field for temporal candidates */
KERNEL void cuh264_save_mv(CUH264Params p)
{
    int mb = bid() * bdim() + tid();
    if (mb >= p.mbn)
        return;
    const CUH264MBInfo *m = p.mb + mb;
    p.mv_prev[mb] = p.slice_type == 0 ? mvpack(m->mv[0], m->mv[1]) : 0;
}
