/*
 * cuh264 - H.264 encoder running entirely on CUDA cores (no NVENC needed)
 *
 * Definitions shared between the host code (C) and the CUDA kernels.
 * The kernels are compiled to PTX by clang exactly like FFmpeg compiles its
 * own CUDA filters (--enable-cuda-llvm), so this header must stay plain C
 * and must not depend on any CUDA SDK header.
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

#ifndef CUH264_COMMON_H
#define CUH264_COMMON_H

/* Padding of the reconstructed reference planes (edge replicated). Motion
 * vectors are clamped so that every access of motion compensation stays
 * inside this border, which makes the padded planes equivalent to the
 * coordinate clamping of the H.264 specification. */
#define CUH264_PADY 32
#define CUH264_PADC 16

/* CAVLC "slots": independently coded residual blocks of one macroblock,
 * in bitstream order:
 *   0      Intra16x16 luma DC
 *   1..16  luma 4x4 blocks (luma4x4BlkIdx 0..15), AC only for Intra16x16
 *   17,18  Cb DC, Cr DC
 *   19..22 Cb AC (chroma4x4BlkIdx 0..3), 23..26 Cr AC */
#define CUH264_SLOTS       27
#define CUH264_SLOT_WORDS  16   /* 512 bits, worst case CAVLC block is < 480 */
#define CUH264_HDR_WORDS    8   /* 256 bits for the macroblock header */
#define CUH264_PARTS       (CUH264_SLOTS + 1)

/* coarse motion search range in quarter-resolution pixels (x4 at full res) */
#define CUH264_ME_L2_RANGE 12

#define CUH264_MAX_LEVEL 2063   /* largest |level| CAVLC can code with level_prefix <= 15 */

enum {
    CUH264_MB_I16   = 0,
    CUH264_MB_P16   = 1,
    CUH264_MB_PSKIP = 2,
};

enum {
    CUH264_STAT_COST   = 0,  /* sum of ME / intra cost for rate control */
    CUH264_STAT_BITS   = 1,  /* total bits of the slice (incl. header) */
    CUH264_STAT_ERROR  = 2,  /* overflow / error flags */
    CUH264_STAT_SKIP   = 3,  /* number of skipped macroblocks */
    CUH264_STAT_INTRA  = 4,  /* intra cost estimate (scene cut detection) */
    CUH264_STAT_COUNT  = 8,
};

#if defined(__CUDA_ARCH__) || defined(__NVPTX__)
#define CUH264_PTR(T) T *
#else
#define CUH264_PTR(T) unsigned long long
#endif

typedef struct CUH264MBInfo {
    short mv[2];        /* final motion vector (quarter pel) */
    short mvp[2];       /* motion vector predictor (8.4.1.3) */
    short pskip[2];     /* P_Skip motion vector (8.4.1.1) */
    short mvd[2];       /* mv - mvp, coded in the bitstream */
    unsigned char type; /* CUH264_MB_* */
    unsigned char i16mode;
    unsigned char cmode;
    unsigned char cbp;  /* luma bits 0..3, chroma << 4 */
    signed char   qp;   /* QP the macroblock was quantised with */
    signed char   qpd;  /* mb_qp_delta */
    unsigned char nnz_dc[3]; /* total_coeff of luma DC, Cb DC, Cr DC */
    unsigned char aq;   /* unused */
    unsigned char nnz[24];   /* total_coeff: luma blkIdx 0..15, Cb 0..3, Cr 0..3 */
    unsigned char dirty;     /* mvp or pskip changed in the last mvpred pass */
    unsigned char pad[13];
} CUH264MBInfo;

/* kernels copy CUH264MBInfo as 16 words */
#ifdef __cplusplus
static_assert(sizeof(CUH264MBInfo) == 64, "CUH264MBInfo must be 64 bytes");
#else
_Static_assert(sizeof(CUH264MBInfo) == 64, "CUH264MBInfo must be 64 bytes");
#endif

/* Everything the kernels need, passed by value to every kernel. */
typedef struct CUH264Params {
    /* current source picture, coded size (w16 x h16), no padding */
    CUH264_PTR(unsigned char) cur_y;
    CUH264_PTR(unsigned char) cur_u;
    CUH264_PTR(unsigned char) cur_v;
    /* source pyramids (1/2 and 1/4 resolution) of current and previous picture */
    CUH264_PTR(unsigned char) l1_cur;
    CUH264_PTR(unsigned char) l1_prev;
    CUH264_PTR(unsigned char) l2_cur;
    CUH264_PTR(unsigned char) l2_prev;
    /* reconstruction of the current picture (padded planes, pointer at origin) */
    CUH264_PTR(unsigned char) rec_y;
    CUH264_PTR(unsigned char) rec_u;
    CUH264_PTR(unsigned char) rec_v;
    /* reference picture (= previous reconstruction) and its half-pel planes */
    CUH264_PTR(unsigned char) ref_y;
    CUH264_PTR(unsigned char) ref_u;
    CUH264_PTR(unsigned char) ref_v;
    CUH264_PTR(unsigned char) ref_hh;   /* b: (x+1/2, y)   */
    CUH264_PTR(unsigned char) ref_hv;   /* h: (x, y+1/2)   */
    CUH264_PTR(unsigned char) ref_hc;   /* j: (x+1/2, y+1/2) */

    CUH264_PTR(CUH264MBInfo) mb;
    CUH264_PTR(short) coef;             /* mbn * SLOTS * 16, scan order */
    CUH264_PTR(int) mv_l2;              /* per MB, packed (x | y << 16) */
    CUH264_PTR(int) mv_l1;
    CUH264_PTR(int) mv_fp;
    CUH264_PTR(int) mv_prev;            /* final mvs of the previous P picture */
    CUH264_PTR(int) me_cost;            /* per MB SATD of the chosen mv */
    CUH264_PTR(unsigned int) stats;     /* CUH264_STAT_* */
    CUH264_PTR(signed char) qp_mb;      /* per MB QP (adaptive quantisation) */

    /* entropy coding */
    CUH264_PTR(unsigned int) slot_bits;   /* mbn * SLOTS * SLOT_WORDS */
    CUH264_PTR(unsigned short) slot_len;  /* mbn * SLOTS */
    CUH264_PTR(unsigned int) hdr_bits;    /* (mbn + 1) * HDR_WORDS, entry mbn is the slice tail */
    CUH264_PTR(unsigned short) hdr_len;   /* mbn + 1 */
    CUH264_PTR(unsigned short) part_off;  /* mbn * PARTS, offsets inside the MB */
    CUH264_PTR(unsigned int) mb_bits;     /* mbn + 1 */
    CUH264_PTR(unsigned int) mb_off;      /* mbn + 1 (exclusive scan of mb_bits) */
    CUH264_PTR(int) coded_idx;            /* mbn, inclusive max scan of coded MB indices */
    CUH264_PTR(unsigned int) out_words;   /* bitstream, 32 bit words, MSB first */
    CUH264_PTR(int) wf_sync;              /* wavefront: [0] row ticket, [1 + row] progress */

    unsigned int sh_words[8];             /* slice header bits (MSB first) */
    int sh_bits;
    int out_words_cap;

    int mbw, mbh, mbn;
    int width, height;                    /* visible size */
    int w16, h16;                         /* coded size */
    int cur_pitch, curc_pitch;
    int rec_pitch, recc_pitch;
    int l1_w, l1_h, l1_pitch;
    int l2_w, l2_h, l2_pitch;

    int qp;            /* slice QP */
    int slice_type;    /* 0 = P, 2 = I */
    int lambda;        /* motion lambda for SAD/SATD costs */
    int deblock;       /* 1 = in-loop deblocking enabled */
    int aq;            /* 1 = per MB QP from qp_mb */
    int first_p;       /* 1 = first P picture after an IDR (no temporal candidates) */
    int mvp_pass;      /* number of the mvpred pass within the picture */
    int reserved[5];
} CUH264Params;

#endif /* CUH264_COMMON_H */
