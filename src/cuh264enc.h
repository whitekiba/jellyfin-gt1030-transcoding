/*
 * cuh264 - H.264 encoder running entirely on CUDA cores (no NVENC needed)
 *
 * Public interface of the encoder core. The core is independent of
 * libavcodec so it can be tested standalone; libavcodec/cuh264enc_ff.c
 * wraps it as the FFmpeg encoder "h264_cuda".
 *
 * All CUDA driver calls go through the CudaFunctions table of FFmpeg's
 * nv-codec-headers (ffnvcodec/dynlink_loader.h). Only functions that are
 * present in that table are used, so the encoder works with the CUDA
 * context of FFmpeg's hwcontext and needs no CUDA SDK at build time.
 *
 * The caller must make the CUDA context current (cuCtxPushCurrent) around
 * every call into this API.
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

#ifndef CUH264ENC_H
#define CUH264ENC_H

#include <stdarg.h>
#include <stddef.h>
#include <stdint.h>

#ifdef HAVE_AV_CONFIG_H
/* built inside FFmpeg: use FFmpeg's wrapper around nv-codec-headers */
#include "compat/cuda/dynlink_loader.h"
#else
#include <ffnvcodec/dynlink_loader.h>
#endif

#define CUH264_LOG_ERROR   16
#define CUH264_LOG_WARNING 24
#define CUH264_LOG_INFO    32
#define CUH264_LOG_VERBOSE 40
#define CUH264_LOG_DEBUG   48

enum CUH264RCMode {
    CUH264_RC_CQP = 0,   /* constant QP */
    CUH264_RC_ABR = 1,   /* average bitrate, optional VBV (maxrate/bufsize) */
};

enum CUH264PixFmt {
    CUH264_FMT_NV12    = 0,
    CUH264_FMT_YUV420P = 1,
};

typedef struct CUH264EncConfig {
    int width, height;          /* visible size, must be even */
    int fps_num, fps_den;       /* frame rate (rate control, VUI timing) */
    int sar_num, sar_den;       /* sample aspect ratio, 0 = unspecified */
    int gop_size;               /* max distance between IDR pictures, <= 0: only the first */
    int rc_mode;                /* CUH264_RC_* */
    int qp;                     /* CQP: QP of P pictures */
    int ip_offset;              /* QP(I) = QP(P) - ip_offset */
    int64_t bitrate;            /* bit/s, ABR */
    int64_t maxrate;            /* bit/s, 0 = no VBV */
    int64_t bufsize;            /* bits, 0 = no VBV */
    int qp_min, qp_max;
    int level_idc;              /* 0 = automatic, else minimum level (raised if too low) */
    int profile_idc;            /* 66 (constrained baseline), 77 (main) or 100 (high). The
                                 * stream only uses baseline tools, so it conforms to all three;
                                 * this only selects what is signalled. 0 = 66 */
    int deblock;                /* in-loop deblocking filter */
    int scenecut;               /* 0 = off, else threshold in percent: a scene cut is coded as
                                 * non-IDR I picture (keeps the GOP / HLS segments intact) */
    int skip_bias;              /* iterations of P_Skip biasing (0..4) */
    int repeat_headers;         /* SPS/PPS in front of every IDR */
    /* VUI signalling, values from ISO/IEC 23091-2, -1 = not written */
    int full_range;
    int colour_primaries, transfer, matrix;
    void (*log)(void *opaque, int level, const char *fmt, va_list vl);
    void *log_opaque;
} CUH264EncConfig;

typedef struct CUH264EncFrame {
    int format;                 /* CUH264_FMT_* */
    int on_device;              /* data[] are CUdeviceptr (cast) instead of host memory */
    const uint8_t *data[3];
    int linesize[3];
    int force_idr;
} CUH264EncFrame;

typedef struct CUH264EncPacket {
    const uint8_t *data;        /* Annex B, valid until the next encode call */
    size_t size;
    int keyframe;               /* IDR */
    int pict_type;              /* 'I' (IDR or scene cut) or 'P' */
    int qp;
    int skipped_mbs;
    int64_t bits;
} CUH264EncPacket;

typedef struct CUH264Enc CUH264Enc;

void cuh264enc_default_config(CUH264EncConfig *cfg);

/* ptx: NUL terminated PTX text of cuh264_kernels.cu */
int cuh264enc_create(CUH264Enc **enc, const CUH264EncConfig *cfg, CudaFunctions *cu,
                     CUcontext ctx, CUstream stream, const char *ptx);

/* SPS + PPS in Annex B format (for extradata / global headers) */
int cuh264enc_headers(CUH264Enc *enc, const uint8_t **data, size_t *size);

int cuh264enc_encode(CUH264Enc *enc, const CUH264EncFrame *frame, CUH264EncPacket *pkt);

/* debugging: copy the last reconstructed picture (visible area, yuv420p) */
int cuh264enc_get_recon(CUH264Enc *enc, uint8_t *y, uint8_t *u, uint8_t *v);

/* level_idc / profile_idc written to the SPS */
int cuh264enc_level(const CUH264Enc *enc);
int cuh264enc_profile(const CUH264Enc *enc);

/* debugging: report registers / local memory / occupancy of every kernel.
 * getattr = cuFuncGetAttribute, occ = cuOccupancyMaxActiveBlocksPerMultiprocessor
 * (not part of ffnvcodec's function table, the caller resolves them). */
typedef CUresult (*cuh264_getattr_fn)(int *, int, CUfunction);
typedef CUresult (*cuh264_occupancy_fn)(int *, CUfunction, int, size_t);
void cuh264enc_kernel_report(CUH264Enc *enc, cuh264_getattr_fn getattr, cuh264_occupancy_fn occ);

/* timing of the last frame in microseconds (GPU wall clock) */
double cuh264enc_last_frame_us(const CUH264Enc *enc);

void cuh264enc_destroy(CUH264Enc **enc);

#endif /* CUH264ENC_H */
