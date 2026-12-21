/*
 * cuh264 - H.264 encoder running entirely on CUDA cores (no NVENC needed)
 *
 * Host side: resource management, kernel scheduling, rate control and the
 * few syntax elements that are written once per picture (SPS, PPS, slice
 * header, NAL framing). Everything per macroblock happens on the GPU.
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

#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#ifdef HAVE_AV_CONFIG_H
#include "libavutil/time.h"
#else
#include <sys/time.h>
#endif

#include "cuh264enc.h"
#include "cuh264_common.h"

#define ALIGN(x, a) (((x) + (a) - 1) & ~((a) - 1))
#define MINI(a, b) ((a) < (b) ? (a) : (b))
#define MAXI(a, b) ((a) > (b) ? (a) : (b))
#define CLIP(v, lo, hi) ((v) < (lo) ? (lo) : ((v) > (hi) ? (hi) : (v)))

typedef struct RateControl {
    double bits_per_frame;
    double budget;          /* accumulated target - actual bits */
    double c[2];            /* model bits = c * cost / qstep^alpha, [0] P, [1] I */
    double alpha[2];
    int have[2];            /* 0 = prior only, else number of updates */
    double qp_p;            /* QP of the last P picture */
    double vbv_fill;        /* bits in the (leaky bucket) buffer */
    int frames;
} RateControl;

struct CUH264Enc {
    CudaFunctions *cu;
    CUcontext ctx;
    CUstream stream;            /* S: caller's stream (input, ME, MB coding) */
    CUstream s_ent;             /* E: entropy coding + download */
    CUstream s_ref;             /* R: deblocking, padding, half-pel planes */
    CUevent ev_mb;              /* MB coding of the current picture done (S) */
    CUevent ev_ref;             /* reference picture ready (R) */
    int ref_pending;            /* ev_ref recorded and not yet waited for */
    CUmodule mod;
    CUfunction k_load, k_intra_cost, k_me_l2, k_me_l1, k_me_l0, k_me_sub;
    CUfunction k_mvpred, k_skipbias, k_inter_mb, k_intra_rows, k_cavlc, k_mark_coded;
    CUfunction k_scan_max, k_mb_header, k_scan_bits, k_write, k_deblock_rows, k_pad, k_hpel, k_save_mv;

    CUH264EncConfig cfg;
    CUH264Params p;

    /* device allocations */
    CUdeviceptr cur[3];
    CUdeviceptr l1[2], l2[2];
    CUdeviceptr recbuf[2][3];   /* padded planes, base pointers */
    CUdeviceptr hpel[3];
    CUdeviceptr mbinfo, coef, mv_l2, mv_l1, mv_fp, mv_prev, me_cost, stats, qp_mb;
    CUdeviceptr slot_bits, slot_len, hdr_bits, hdr_len, part_off, mb_bits, mb_off, coded_idx;
    CUdeviceptr out_words, wf_sync, dbk_sync;
    CUdeviceptr stage[3];
    size_t stage_size[3];
    size_t rec_off, recc_off;
    int cur_rec;                /* index of the reconstruction buffer of the current picture */
    int cur_low;                /* index of the pyramid buffer of the current picture */

    int level_idc;
    int profile_idc;
    int frame_count;
    int frames_since_idr;
    int frames_since_intra;
    double sc_ratio;            /* running average of inter / intra cost */
    int frame_num;
    int idr_count;

    uint8_t headers[256];
    size_t headers_size;

    uint32_t *words;
    size_t words_cap;
    uint8_t *out;
    size_t out_cap;

    RateControl rc;
    double last_us;
    int dbk_blocks; /* deblocking blocks (rows in flight) */

    /* optional per stage profiling (CUH264_PROFILE=1), adds synchronisation */
    int profile;
    double prof_last;
    double prof[16];
    int prof_frames[2];
#ifdef CUH264_TRACE
    /* GPU timeline of P pictures (CUH264_TRACE=1; tools build only): events
     * on all three streams, read one picture later */
    int tr_on, tr_cur, tr_n, tr_p[2];
    CUresult (*tr_elapsed)(float *, CUevent, CUevent);
    CUevent tr_ev[2][32];
    double tr_sum[32], tr_period;
#endif
};

#ifdef CUH264_TRACE
#include <dlfcn.h>
enum { TR_START, TR_LOAD, TR_INTRA, TR_L2, TR_L1, TR_L0_GO, TR_L0, TR_SUB, TR_MB_GO, TR_MODE, TR_MB,
       TR_ENT, TR_DBK_GO, TR_DBK, TR_PAD, TR_HPEL, TR_E1, TR_E2, TR_E3, TR_E4, TR_E5, TR_E6, TR_NB };
static const char *const tr_names[TR_NB] = {
    "start (S)", "load (S)", "intra cost (S)", "me 1/4 (S)", "me 1/2 (S)", "ref ready (S)", "me fullpel (S)",
    "me subpel (S)", "rc done (S)", "mvpred/skip (S)", "mb coding (S)", "entropy (E)", "deblock go (R)",
    "deblock (R)", "pad (R)", "hpel (R)", "cavlc (E)", "mark_coded (E)", "scan_max (E)", "mb_header (E)",
    "scan_bits (E)", "write (E)",
};
#define TR(e, id, st) do { if ((e)->tr_on) (e)->cu->cuEventRecord((e)->tr_ev[(e)->tr_cur][id], st); } while (0)
#else
#define TR(e, id, st) do { } while (0)
#endif

enum { PS_LOAD, PS_INTRACOST, PS_ME_L2, PS_ME_L1, PS_ME_L0, PS_ME_SUB, PS_RC, PS_MODE, PS_MB, PS_ENTROPY,
       PS_DEBLOCK, PS_REF, PS_OUT, PS_NB };
static const char *const prof_names[PS_NB] = {
    "load+lowres", "intra cost", "me 1/4 res", "me 1/2 res", "me fullpel", "me subpel", "rc sync",
    "mv pred/skip", "mb coding", "entropy coding", "deblocking", "pad+hpel", "download+nal",
};

/* ------------------------------------------------------------------------ */

static void enc_log(CUH264Enc *e, int level, const char *fmt, ...)
{
    va_list vl;
    va_start(vl, fmt);
    if (e->cfg.log) {
        e->cfg.log(e->cfg.log_opaque, level, fmt, vl);
    } else if (level <= CUH264_LOG_WARNING) {
        vfprintf(stderr, fmt, vl);
    }
    va_end(vl);
}

static double now_us(void);

static void prof_mark(CUH264Enc *e, int stage)
{
    if (!e->profile)
        return;
    e->cu->cuStreamSynchronize(e->stream);
    if (e->s_ent)
        e->cu->cuStreamSynchronize(e->s_ent);
    if (e->s_ref)
        e->cu->cuStreamSynchronize(e->s_ref);
    double t = now_us();
    if (stage >= 0)
        e->prof[stage] += t - e->prof_last;
    e->prof_last = t;
}

static int cu_check(CUH264Enc *e, CUresult r, const char *what)
{
    if (r == CUDA_SUCCESS)
        return 0;
    const char *name = "unknown";
    if (e->cu->cuGetErrorName)
        e->cu->cuGetErrorName(r, &name);
    enc_log(e, CUH264_LOG_ERROR, "cuh264: %s failed: %s (%d)\n", what, name, (int)r);
    return -1;
}

#define CK(x) do { if (cu_check(e, (x), #x) < 0) return -1; } while (0)

static double now_us(void)
{
#ifdef HAVE_AV_CONFIG_H
    return (double)av_gettime_relative();
#else
    struct timeval tv;
    gettimeofday(&tv, NULL);
    return tv.tv_sec * 1e6 + tv.tv_usec;
#endif
}

/* ------------------------------------------------------------------------ */
/* host bit writer for SPS / PPS / slice header                             */
/* ------------------------------------------------------------------------ */

typedef struct HBW {
    uint8_t buf[256];
    int bits;
} HBW;

static void hb_put(HBW *b, uint32_t v, int n)
{
    for (int i = n - 1; i >= 0; i--) {
        int bit = (v >> i) & 1;
        if (bit)
            b->buf[b->bits >> 3] |= 0x80 >> (b->bits & 7);
        b->bits++;
    }
}

static void hb_ue(HBW *b, uint32_t v)
{
    uint32_t x = v + 1;
    int len = 0;
    while ((x >> len) > 1)
        len++;
    hb_put(b, 0, len);
    hb_put(b, x, len + 1);
}

static void hb_se(HBW *b, int v) { hb_ue(b, v > 0 ? 2 * v - 1 : -2 * v); }

static void hb_trailing(HBW *b)
{
    hb_put(b, 1, 1);
    while (b->bits & 7)
        hb_put(b, 0, 1);
}

/* NAL unit with start code and emulation prevention */
static size_t write_nal(uint8_t *dst, int nal_ref_idc, int nal_type, const uint8_t *rbsp, size_t len)
{
    size_t o = 0;
    int zeros = 0;
    dst[o++] = 0; dst[o++] = 0; dst[o++] = 0; dst[o++] = 1;
    dst[o++] = (uint8_t)((nal_ref_idc << 5) | nal_type);
    for (size_t i = 0; i < len; i++) {
        uint8_t c = rbsp[i];
        if (zeros >= 2 && c <= 3) {
            dst[o++] = 3;
            zeros = 0;
        }
        dst[o++] = c;
        zeros = c == 0 ? zeros + 1 : 0;
    }
    return o;
}

/* ------------------------------------------------------------------------ */
/* level, SPS, PPS                                                          */
/* ------------------------------------------------------------------------ */

static const struct { int level, mbps, fs, br; } level_tab[] = {
    { 10,     1485,     99,     64 }, { 11,     3000,    396,    192 },
    { 12,     6000,    396,    384 }, { 13,    11880,    396,    768 },
    { 20,    11880,    396,   2000 }, { 21,    19800,    792,   4000 },
    { 22,    20250,   1620,   4000 }, { 30,    40500,   1620,  10000 },
    { 31,   108000,   3600,  14000 }, { 32,   216000,   5120,  20000 },
    { 40,   245760,   8192,  20000 }, { 41,   245760,   8192,  50000 },
    { 42,   522240,   8704,  50000 }, { 50,   589824,  22080, 135000 },
    { 51,   983040,  36864, 240000 }, { 52,  2073600,  36864, 240000 },
    { 60,  4177920, 139264, 240000 }, { 61,  8355840, 139264, 480000 },
    { 62, 16711680, 139264, 800000 },
};

static int pick_level(CUH264Enc *e)
{
    const CUH264EncConfig *c = &e->cfg;
    double fps = c->fps_num > 0 && c->fps_den > 0 ? (double)c->fps_num / c->fps_den : 30.0;
    double mbps = e->p.mbn * fps;
    double kbps = (double)MAXI(c->maxrate, c->bitrate) / 1000.0;
    if (e->profile_idc >= 100)
        kbps /= 1.25;                   /* cpbBrVclFactor of High is 1250 */
    for (size_t i = 0; i < sizeof(level_tab) / sizeof(level_tab[0]); i++) {
        double side = sqrt(8.0 * level_tab[i].fs);
        if (e->p.mbn <= level_tab[i].fs && mbps <= level_tab[i].mbps &&
            kbps <= level_tab[i].br && e->p.mbw <= side && e->p.mbh <= side)
            return level_tab[i].level;
    }
    return 62;
}

static void build_headers(CUH264Enc *e)
{
    const CUH264EncConfig *c = &e->cfg;
    HBW b;
    size_t o = 0;

    /* SPS. The coding tools are always those of Constrained Baseline
     * (CAVLC, no B slices, frame MBs only), which is a subset of Main and
     * High. constraint flags as x264 writes them. */
    int prof = e->profile_idc;
    memset(&b, 0, sizeof(b));
    hb_put(&b, prof, 8);
    hb_put(&b, prof == 66, 1);          /* constraint_set0_flag */
    hb_put(&b, prof <= 77, 1);          /* constraint_set1_flag */
    hb_put(&b, 0, 1); hb_put(&b, 0, 1); hb_put(&b, 0, 1); hb_put(&b, 0, 1);
    hb_put(&b, 0, 2);
    hb_put(&b, e->level_idc, 8);
    hb_ue(&b, 0);                       /* seq_parameter_set_id */
    if (prof >= 100) {
        hb_ue(&b, 1);                   /* chroma_format_idc: 4:2:0 */
        hb_ue(&b, 0);                   /* bit_depth_luma_minus8 */
        hb_ue(&b, 0);                   /* bit_depth_chroma_minus8 */
        hb_put(&b, 0, 1);               /* qpprime_y_zero_transform_bypass_flag */
        hb_put(&b, 0, 1);               /* seq_scaling_matrix_present_flag */
    }
    hb_ue(&b, 4);                       /* log2_max_frame_num_minus4 -> 8 bit */
    hb_ue(&b, 2);                       /* pic_order_cnt_type 2: output order = decoding order */
    hb_ue(&b, 1);                       /* max_num_ref_frames */
    hb_put(&b, 0, 1);                   /* gaps_in_frame_num_value_allowed_flag */
    hb_ue(&b, e->p.mbw - 1);
    hb_ue(&b, e->p.mbh - 1);
    hb_put(&b, 1, 1);                   /* frame_mbs_only_flag */
    hb_put(&b, 1, 1);                   /* direct_8x8_inference_flag */
    int crop_r = (e->p.w16 - c->width) / 2, crop_b = (e->p.h16 - c->height) / 2;
    if (crop_r || crop_b) {
        hb_put(&b, 1, 1);
        hb_ue(&b, 0); hb_ue(&b, crop_r); hb_ue(&b, 0); hb_ue(&b, crop_b);
    } else {
        hb_put(&b, 0, 1);
    }
    hb_put(&b, 1, 1);                   /* vui_parameters_present_flag */
    if (c->sar_num > 0 && c->sar_den > 0 && c->sar_num != c->sar_den) {
        hb_put(&b, 1, 1);
        hb_put(&b, 255, 8);             /* Extended_SAR */
        hb_put(&b, c->sar_num, 16);
        hb_put(&b, c->sar_den, 16);
    } else {
        hb_put(&b, 0, 1);
    }
    hb_put(&b, 0, 1);                   /* overscan_info_present_flag */
    int colour = c->colour_primaries >= 0 || c->transfer >= 0 || c->matrix >= 0;
    if (colour || c->full_range > 0) {
        hb_put(&b, 1, 1);
        hb_put(&b, 5, 3);               /* video_format: unspecified */
        hb_put(&b, c->full_range > 0, 1);
        hb_put(&b, colour, 1);
        if (colour) {
            hb_put(&b, c->colour_primaries >= 0 ? c->colour_primaries : 2, 8);
            hb_put(&b, c->transfer >= 0 ? c->transfer : 2, 8);
            hb_put(&b, c->matrix >= 0 ? c->matrix : 2, 8);
        }
    } else {
        hb_put(&b, 0, 1);
    }
    hb_put(&b, 0, 1);                   /* chroma_loc_info_present_flag */
    if (c->fps_num > 0 && c->fps_den > 0) {
        hb_put(&b, 1, 1);
        hb_put(&b, (uint32_t)c->fps_den, 32);
        hb_put(&b, (uint32_t)c->fps_num * 2, 32);
        hb_put(&b, 0, 1);               /* fixed_frame_rate_flag */
    } else {
        hb_put(&b, 0, 1);
    }
    hb_put(&b, 0, 1);                   /* nal_hrd_parameters_present_flag */
    hb_put(&b, 0, 1);                   /* vcl_hrd_parameters_present_flag */
    hb_put(&b, 0, 1);                   /* pic_struct_present_flag */
    hb_put(&b, 1, 1);                   /* bitstream_restriction_flag */
    hb_put(&b, 1, 1);                   /* motion_vectors_over_pic_boundaries_flag */
    hb_ue(&b, 0);                       /* max_bytes_per_pic_denom */
    hb_ue(&b, 0);                       /* max_bits_per_mb_denom */
    hb_ue(&b, 15);                      /* log2_max_mv_length_horizontal */
    hb_ue(&b, 15);                      /* log2_max_mv_length_vertical */
    hb_ue(&b, 0);                       /* max_num_reorder_frames */
    hb_ue(&b, 1);                       /* max_dec_frame_buffering */
    hb_trailing(&b);
    o += write_nal(e->headers + o, 3, 7, b.buf, b.bits >> 3);

    /* PPS */
    memset(&b, 0, sizeof(b));
    hb_ue(&b, 0);                       /* pic_parameter_set_id */
    hb_ue(&b, 0);                       /* seq_parameter_set_id */
    hb_put(&b, 0, 1);                   /* entropy_coding_mode_flag: CAVLC */
    hb_put(&b, 0, 1);                   /* bottom_field_pic_order_in_frame_present_flag */
    hb_ue(&b, 0);                       /* num_slice_groups_minus1 */
    hb_ue(&b, 0);                       /* num_ref_idx_l0_default_active_minus1 */
    hb_ue(&b, 0);                       /* num_ref_idx_l1_default_active_minus1 */
    hb_put(&b, 0, 1);                   /* weighted_pred_flag */
    hb_put(&b, 0, 2);                   /* weighted_bipred_idc */
    hb_se(&b, 0);                       /* pic_init_qp_minus26 */
    hb_se(&b, 0);                       /* pic_init_qs_minus26 */
    hb_se(&b, 0);                       /* chroma_qp_index_offset */
    hb_put(&b, 1, 1);                   /* deblocking_filter_control_present_flag */
    hb_put(&b, 0, 1);                   /* constrained_intra_pred_flag */
    hb_put(&b, 0, 1);                   /* redundant_pic_cnt_present_flag */
    hb_trailing(&b);
    o += write_nal(e->headers + o, 3, 8, b.buf, b.bits >> 3);
    e->headers_size = o;
}

static void build_slice_header(CUH264Enc *e, int idr, int qp)
{
    HBW b;
    memset(&b, 0, sizeof(b));
    int islice = e->p.slice_type == 2;
    hb_ue(&b, 0);                       /* first_mb_in_slice */
    hb_ue(&b, islice ? 7 : 5);          /* slice_type (all slices of the picture alike) */
    hb_ue(&b, 0);                       /* pic_parameter_set_id */
    hb_put(&b, e->frame_num & 255, 8);  /* frame_num */
    if (idr)
        hb_ue(&b, e->idr_count & 0xffff);  /* idr_pic_id */
    if (!islice) {
        hb_put(&b, 0, 1);               /* num_ref_idx_active_override_flag */
        hb_put(&b, 0, 1);               /* ref_pic_list_modification_flag_l0 */
    }
    if (idr) {
        hb_put(&b, 0, 1);               /* no_output_of_prior_pics_flag */
        hb_put(&b, 0, 1);               /* long_term_reference_flag */
    } else {
        hb_put(&b, 0, 1);               /* adaptive_ref_pic_marking_mode_flag */
    }
    hb_se(&b, qp - 26);                 /* slice_qp_delta */
    hb_ue(&b, e->cfg.deblock ? 0 : 1);  /* disable_deblocking_filter_idc */
    if (e->cfg.deblock) {
        hb_se(&b, 0);                   /* slice_alpha_c0_offset_div2 */
        hb_se(&b, 0);                   /* slice_beta_offset_div2 */
    }
    memset(e->p.sh_words, 0, sizeof(e->p.sh_words));
    for (int i = 0; i < (b.bits + 7) / 8; i++)
        e->p.sh_words[i >> 2] |= (uint32_t)b.buf[i] << (24 - 8 * (i & 3));
    e->p.sh_bits = b.bits;
}

/* ------------------------------------------------------------------------ */
/* rate control                                                             */
/* ------------------------------------------------------------------------ */

static double qp2qstep(double qp) { return 0.625 * pow(2.0, qp / 6.0); }
static double qstep2qp(double q) { return 6.0 * log2(q / 0.625); }

static double fps_of(const CUH264EncConfig *c)
{
    return c->fps_num > 0 && c->fps_den > 0 ? (double)c->fps_num / c->fps_den : 25.0;
}

static void rc_init(CUH264Enc *e)
{
    RateControl *rc = &e->rc;
    const CUH264EncConfig *c = &e->cfg;
    memset(rc, 0, sizeof(*rc));
    double fps = fps_of(c);
    /* exponents and the I prior were measured on natural content (Big Buck
     * Bunny, park_joy, ducks_take_off) with the cost metrics of this encoder */
    rc->alpha[0] = 1.5;
    rc->alpha[1] = 0.8;
    rc->c[0] = 2.0;
    rc->c[1] = 0.75;
    if (c->rc_mode == CUH264_RC_ABR && c->bitrate > 0) {
        rc->bits_per_frame = c->bitrate / fps;
        double bpp = c->bitrate / (fps * c->width * c->height);
        rc->qp_p = CLIP(24.0 - 6.0 * log2(bpp / 0.1), 16.0, 42.0);
    } else {
        rc->qp_p = c->qp;
    }
}

/* largest frame the VBV buffer can take right now */
static double vbv_room(CUH264Enc *e)
{
    const CUH264EncConfig *c = &e->cfg;
    if (c->maxrate <= 0 || c->bufsize <= 0)
        return 1e30;
    return 0.9 * (c->bufsize - e->rc.vbv_fill) + c->maxrate / fps_of(c);
}

static double model_qp(const RateControl *rc, int k, double cost, double target)
{
    double qstep = pow(rc->c[k] * cost / target, 1.0 / rc->alpha[k]);
    return qstep2qp(qstep);
}

static int rc_qp(CUH264Enc *e, int intra, double cost)
{
    RateControl *rc = &e->rc;
    const CUH264EncConfig *c = &e->cfg;
    if (c->rc_mode == CUH264_RC_CQP || c->bitrate <= 0) {
        int qp = intra ? c->qp - c->ip_offset : c->qp;
        return CLIP(qp, c->qp_min, c->qp_max);
    }
    double fps = fps_of(c);
    double bpf = rc->bits_per_frame;
    double room = vbv_room(e);
    double qp;
    cost = MAXI(cost, 1.0);
    if (intra) {
        /* I pictures: ip_offset below the P QP, but never more than ~5 frames
         * worth of bits (first picture: no P history, use the model only) */
        double maxbits = MINI(5.0 * bpf, 0.5 * room);
        double qmin = model_qp(rc, 1, cost, maxbits);
        qp = rc->frames == 0 ? model_qp(rc, 1, cost, 4.0 * bpf) : rc->qp_p - c->ip_offset;
        qp = MAXI(qp, qmin);
    } else {
        double window = MAXI(1.5 * fps, 10.0);
        double target = bpf + rc->budget / window;
        target = CLIP(target, 0.3 * bpf, 3.0 * bpf);
        target = MINI(target, MAXI(room, 0.1 * bpf));
        if (rc->have[0]) {
            /* damped: a good reference makes the next picture cheap, an
             * aggressive controller then oscillates */
            qp = model_qp(rc, 0, cost, target);
            /* during the first second the start value may still be far off */
            double down = rc->frames < fps ? 4.0 : 2.0;
            qp = CLIP(qp, rc->qp_p - down, rc->qp_p + 3.0);
        } else {
            qp = rc->qp_p;
        }
        /* hard VBV limit: whatever the history, do not overflow */
        qp = MAXI(qp, model_qp(rc, 0, cost, MAXI(room, 0.1 * bpf)));
    }
    int iq = (int)lrint(qp);
    return CLIP(iq, c->qp_min, c->qp_max);
}

static void rc_update(CUH264Enc *e, int intra, int qp, double cost, int64_t bits)
{
    RateControl *rc = &e->rc;
    const CUH264EncConfig *c = &e->cfg;
    if ((c->rc_mode == CUH264_RC_CQP || c->bitrate <= 0) && !getenv("CUH264_RC_CALIB"))
        return;
    double fps = fps_of(c);
    int k = intra ? 1 : 0;
    if (cost > 0) {
        double v = bits * pow(qp2qstep(qp), rc->alpha[k]) / cost;
        enc_log(e, CUH264_LOG_DEBUG, "cuh264 rc: %c qp %d cost/mb %.0f bits/mb %.1f c %.1f\n",
                intra ? 'I' : 'P', qp, cost / e->p.mbn, (double)bits / e->p.mbn, v);
        rc->c[k] = rc->have[k] ? 0.7 * rc->c[k] + 0.3 * v : v;
        rc->have[k]++;
    }
    if (!intra)
        rc->qp_p = qp;
    else if (!rc->have[0])
        rc->qp_p = qp + c->ip_offset;
    rc->budget += rc->bits_per_frame - (double)bits;
    /* forget very old history so the encoder can recover from long deviations */
    rc->budget = CLIP(rc->budget, -2.0 * fps * rc->bits_per_frame, 2.0 * fps * rc->bits_per_frame);
    if (c->maxrate > 0 && c->bufsize > 0) {
        rc->vbv_fill = MAXI(0.0, rc->vbv_fill + bits - c->maxrate / fps);
        if (rc->vbv_fill > c->bufsize)
            enc_log(e, CUH264_LOG_VERBOSE, "cuh264: VBV overflow (%.0f > %lld bits)\n", rc->vbv_fill,
                    (long long)c->bufsize);
    }
    rc->frames++;
}

/* ------------------------------------------------------------------------ */
/* setup                                                                    */
/* ------------------------------------------------------------------------ */

void cuh264enc_default_config(CUH264EncConfig *c)
{
    memset(c, 0, sizeof(*c));
    c->fps_num = 25;
    c->fps_den = 1;
    c->gop_size = 250;
    c->rc_mode = CUH264_RC_CQP;
    c->qp = 26;
    c->ip_offset = 3;
    c->qp_min = 10;
    c->qp_max = 51;
    c->deblock = 1;
    c->scenecut = 0;
    c->skip_bias = 2;
    c->repeat_headers = 1;
    c->full_range = -1;
    c->colour_primaries = c->transfer = c->matrix = -1;
}

static int dalloc(CUH264Enc *e, CUdeviceptr *p, size_t size)
{
    CK(e->cu->cuMemAlloc(p, size));
    CK(e->cu->cuMemsetD8Async(*p, 0, size, e->stream));
    return 0;
}

static int get_fn(CUH264Enc *e, CUfunction *f, const char *name)
{
    CUresult r = e->cu->cuModuleGetFunction(f, e->mod, name);
    if (r != CUDA_SUCCESS)
        return cu_check(e, r, name);
    return 0;
}

int cuh264enc_create(CUH264Enc **penc, const CUH264EncConfig *cfg, CudaFunctions *cu,
                     CUcontext ctx, CUstream stream, const char *ptx)
{
    CUH264Enc *e = calloc(1, sizeof(*e));
    if (!e)
        return -1;
    *penc = e;
    e->cu = cu;
    e->ctx = ctx;
    e->stream = stream;
    e->cfg = *cfg;

    if (cfg->width < 16 || cfg->height < 16 || (cfg->width & 1) || (cfg->height & 1)) {
        enc_log(e, CUH264_LOG_ERROR, "cuh264: unsupported size %dx%d (must be even, >= 16)\n",
                cfg->width, cfg->height);
        return -1;
    }
    e->cfg.qp_min = CLIP(e->cfg.qp_min, 0, 51);
    e->cfg.qp_max = CLIP(e->cfg.qp_max, e->cfg.qp_min, 51);
    e->cfg.skip_bias = CLIP(e->cfg.skip_bias, 0, 4);

    CK(cu->cuModuleLoadData(&e->mod, ptx));
    {
        CUdevice dev;
        int sms = 0;
        if (cu->cuCtxGetDevice(&dev) != CUDA_SUCCESS ||
            cu->cuDeviceGetAttribute(&sms, CU_DEVICE_ATTRIBUTE_MULTIPROCESSOR_COUNT, dev) != CUDA_SUCCESS || sms < 1)
            sms = 1;
        /* The deblocking wavefront is latency bound: its warps mostly wait,
         * but hold registers that the concurrent entropy coding and the next
         * picture's search could use. 8 resident rows per SM keep the
         * wavefront busy (GT 1030: 24 rows, +2 % throughput over all 68). */
        e->dbk_blocks = 8 * sms;
    }
    CK(cu->cuStreamCreate(&e->s_ent, CU_STREAM_NON_BLOCKING));
    CK(cu->cuStreamCreate(&e->s_ref, CU_STREAM_NON_BLOCKING));
    CK(cu->cuEventCreate(&e->ev_mb, CU_EVENT_DISABLE_TIMING));
    CK(cu->cuEventCreate(&e->ev_ref, CU_EVENT_DISABLE_TIMING));
#ifdef CUH264_TRACE
    {
        const char *te = getenv("CUH264_TRACE");
        void *lib = te && atoi(te) > 0 ? dlopen("libcuda.so.1", RTLD_NOW) : NULL;
        e->tr_elapsed = lib ? (CUresult (*)(float *, CUevent, CUevent))dlsym(lib, "cuEventElapsedTime") : NULL;
        if (e->tr_elapsed) {
            e->tr_on = 1;
            for (int i = 0; i < 2; i++)
                for (int j = 0; j < TR_NB; j++)
                    CK(cu->cuEventCreate(&e->tr_ev[i][j], 0));
        }
    }
#endif
    if (get_fn(e, &e->k_load, "cuh264_load") < 0 ||
        get_fn(e, &e->k_intra_cost, "cuh264_intra_cost") < 0 ||
        get_fn(e, &e->k_me_l2, "cuh264_me_l2") < 0 ||
        get_fn(e, &e->k_me_l1, "cuh264_me_l1") < 0 ||
        get_fn(e, &e->k_me_l0, "cuh264_me_l0") < 0 ||
        get_fn(e, &e->k_me_sub, "cuh264_me_sub") < 0 ||
        get_fn(e, &e->k_mvpred, "cuh264_mvpred") < 0 ||
        get_fn(e, &e->k_skipbias, "cuh264_skipbias") < 0 ||
        get_fn(e, &e->k_inter_mb, "cuh264_inter_mb") < 0 ||
        get_fn(e, &e->k_intra_rows, "cuh264_intra_rows") < 0 ||
        get_fn(e, &e->k_cavlc, "cuh264_cavlc") < 0 ||
        get_fn(e, &e->k_mark_coded, "cuh264_mark_coded") < 0 ||
        get_fn(e, &e->k_scan_max, "cuh264_scan_max") < 0 ||
        get_fn(e, &e->k_mb_header, "cuh264_mb_header") < 0 ||
        get_fn(e, &e->k_scan_bits, "cuh264_scan_bits") < 0 ||
        get_fn(e, &e->k_write, "cuh264_write") < 0 ||
        get_fn(e, &e->k_deblock_rows, "cuh264_deblock_rows") < 0 ||
        get_fn(e, &e->k_pad, "cuh264_pad") < 0 ||
        get_fn(e, &e->k_hpel, "cuh264_hpel") < 0 ||
        get_fn(e, &e->k_save_mv, "cuh264_save_mv") < 0)
        return -1;

    CUH264Params *p = &e->p;
    p->width = cfg->width;
    p->height = cfg->height;
    p->mbw = (cfg->width + 15) / 16;
    p->mbh = (cfg->height + 15) / 16;
    p->mbn = p->mbw * p->mbh;
    p->w16 = p->mbw * 16;
    p->h16 = p->mbh * 16;
    p->cur_pitch = ALIGN(p->w16, 64);
    p->curc_pitch = ALIGN(p->w16 / 2, 64);
    p->rec_pitch = ALIGN(p->w16 + 2 * CUH264_PADY, 64);
    p->recc_pitch = ALIGN(p->w16 / 2 + 2 * CUH264_PADC, 64);
    p->l1_w = p->w16 / 2; p->l1_h = p->h16 / 2; p->l1_pitch = ALIGN(p->l1_w, 64);
    p->l2_w = p->w16 / 4; p->l2_h = p->h16 / 4; p->l2_pitch = ALIGN(p->l2_w, 64);
    p->deblock = e->cfg.deblock;

    size_t mbn = p->mbn;
    size_t rec_size = (size_t)p->rec_pitch * (p->h16 + 2 * CUH264_PADY);
    size_t recc_size = (size_t)p->recc_pitch * (p->h16 / 2 + 2 * CUH264_PADC);
    e->rec_off = (size_t)CUH264_PADY * p->rec_pitch + CUH264_PADY;
    e->recc_off = (size_t)CUH264_PADC * p->recc_pitch + CUH264_PADC;
    p->out_words_cap = (int)(mbn * (CUH264_HDR_WORDS + CUH264_SLOTS * CUH264_SLOT_WORDS) + 64);

    /* +256: kernels read whole aligned words, which may reach a few bytes
     * past the last row of a plane */
    const size_t slack = 256;
    if (dalloc(e, &e->cur[0], (size_t)p->cur_pitch * p->h16 + slack) < 0 ||
        dalloc(e, &e->cur[1], (size_t)p->curc_pitch * p->h16 / 2 + slack) < 0 ||
        dalloc(e, &e->cur[2], (size_t)p->curc_pitch * p->h16 / 2 + slack) < 0)
        return -1;
    for (int i = 0; i < 2; i++) {
        if (dalloc(e, &e->l1[i], (size_t)p->l1_pitch * p->l1_h + slack) < 0 ||
            dalloc(e, &e->l2[i], (size_t)p->l2_pitch * p->l2_h + slack) < 0 ||
            dalloc(e, &e->recbuf[i][0], rec_size) < 0 ||
            dalloc(e, &e->recbuf[i][1], recc_size) < 0 ||
            dalloc(e, &e->recbuf[i][2], recc_size) < 0)
            return -1;
    }
    for (int i = 0; i < 3; i++)
        if (dalloc(e, &e->hpel[i], rec_size) < 0)
            return -1;
    if (dalloc(e, &e->mbinfo, mbn * sizeof(CUH264MBInfo)) < 0 ||
        dalloc(e, &e->coef, mbn * CUH264_SLOTS * 16 * 2) < 0 ||
        dalloc(e, &e->mv_l2, mbn * 4) < 0 ||
        dalloc(e, &e->mv_l1, mbn * 4) < 0 ||
        dalloc(e, &e->mv_fp, mbn * 4) < 0 ||
        dalloc(e, &e->mv_prev, mbn * 4) < 0 ||
        dalloc(e, &e->me_cost, mbn * 4) < 0 ||
        dalloc(e, &e->stats, CUH264_STAT_COUNT * 4) < 0 ||
        dalloc(e, &e->qp_mb, mbn) < 0 ||
        dalloc(e, &e->slot_bits, mbn * CUH264_SLOTS * CUH264_SLOT_WORDS * 4) < 0 ||
        dalloc(e, &e->slot_len, mbn * CUH264_SLOTS * 2) < 0 ||
        dalloc(e, &e->hdr_bits, (mbn + 1) * CUH264_HDR_WORDS * 4) < 0 ||
        dalloc(e, &e->hdr_len, (mbn + 1) * 2) < 0 ||
        dalloc(e, &e->part_off, mbn * CUH264_PARTS * 2) < 0 ||
        dalloc(e, &e->mb_bits, (mbn + 1) * 4) < 0 ||
        dalloc(e, &e->mb_off, (mbn + 1) * 4) < 0 ||
        dalloc(e, &e->coded_idx, mbn * 4) < 0 ||
        dalloc(e, &e->out_words, (size_t)p->out_words_cap * 4) < 0 ||
        dalloc(e, &e->wf_sync, (size_t)(p->mbh + 1) * 4) < 0 ||
        dalloc(e, &e->dbk_sync, (size_t)(2 * p->mbh + 1) * 4) < 0)
        return -1;

    p->cur_y = e->cur[0]; p->cur_u = e->cur[1]; p->cur_v = e->cur[2];
    p->ref_hh = e->hpel[0] + e->rec_off;
    p->ref_hv = e->hpel[1] + e->rec_off;
    p->ref_hc = e->hpel[2] + e->rec_off;
    p->mb = e->mbinfo; p->coef = e->coef;
    p->mv_l2 = e->mv_l2; p->mv_l1 = e->mv_l1; p->mv_fp = e->mv_fp; p->mv_prev = e->mv_prev;
    p->me_cost = e->me_cost; p->stats = e->stats; p->qp_mb = e->qp_mb;
    p->slot_bits = e->slot_bits; p->slot_len = e->slot_len;
    p->hdr_bits = e->hdr_bits; p->hdr_len = e->hdr_len; p->part_off = e->part_off;
    p->mb_bits = e->mb_bits; p->mb_off = e->mb_off; p->coded_idx = e->coded_idx;
    p->out_words = e->out_words;
    p->wf_sync = e->wf_sync;

    e->words_cap = (size_t)p->out_words_cap;
    e->words = malloc(e->words_cap * 4);
    e->out_cap = e->words_cap * 4 * 3 / 2 + 1024;
    e->out = malloc(e->out_cap);
    if (!e->words || !e->out)
        return -1;

    {
        const char *pe = getenv("CUH264_PROFILE");
        e->profile = pe && atoi(pe) > 0;
    }
    e->profile_idc = cfg->profile_idc == 77 || cfg->profile_idc == 100 ? cfg->profile_idc : 66;
    e->level_idc = pick_level(e);
    if (cfg->level_idc > 0) {
        if (cfg->level_idc >= e->level_idc)
            e->level_idc = cfg->level_idc;
        else
            enc_log(e, CUH264_LOG_WARNING, "cuh264: level %d.%d is too low for %dx%d at this "
                    "frame/bit rate, using %d.%d\n", cfg->level_idc / 10, cfg->level_idc % 10,
                    cfg->width, cfg->height, e->level_idc / 10, e->level_idc % 10);
    }
    build_headers(e);
    rc_init(e);
    CK(cu->cuStreamSynchronize(e->stream));

    enc_log(e, CUH264_LOG_VERBOSE,
            "cuh264: %dx%d (%dx%d MBs), level %d.%d, %s, gop %d, deblock %d\n",
            cfg->width, cfg->height, p->mbw, p->mbh, e->level_idc / 10, e->level_idc % 10,
            e->cfg.rc_mode == CUH264_RC_CQP ? "CQP" : "ABR", cfg->gop_size, cfg->deblock);
    return 0;
}

int cuh264enc_headers(CUH264Enc *e, const uint8_t **data, size_t *size)
{
    *data = e->headers;
    *size = e->headers_size;
    return 0;
}

void cuh264enc_kernel_report(CUH264Enc *e, cuh264_getattr_fn getattr, cuh264_occupancy_fn occ)
{
    struct { const char *name; CUfunction f; int threads; } k[] = {
        { "load", e->k_load, 256 }, { "intra_cost", e->k_intra_cost, 128 },
        { "me_l2", e->k_me_l2, 128 }, { "me_l1", e->k_me_l1, 128 }, { "me_l0", e->k_me_l0, 128 },
        { "me_sub", e->k_me_sub, 128 }, { "mvpred", e->k_mvpred, 128 }, { "skipbias", e->k_skipbias, 128 },
        { "inter_mb", e->k_inter_mb, 128 }, { "intra_rows", e->k_intra_rows, 32 }, { "cavlc", e->k_cavlc, 128 },
        { "mb_header", e->k_mb_header, 128 }, { "scan_bits", e->k_scan_bits, 1024 }, { "write", e->k_write, 128 },
        { "deblock_rows", e->k_deblock_rows, 64 }, { "pad", e->k_pad, 64 }, { "hpel", e->k_hpel, 128 },
    };
    enc_log(e, CUH264_LOG_INFO, "%-14s %5s %6s %7s %8s %s\n", "kernel", "regs", "local", "shared", "threads", "blocks/SM");
    for (size_t i = 0; i < sizeof(k) / sizeof(k[0]); i++) {
        int regs = -1, local = -1, shared = -1, blocks = -1;
        getattr(&regs, 4 /* NUM_REGS */, k[i].f);
        getattr(&local, 3 /* LOCAL_SIZE_BYTES */, k[i].f);
        getattr(&shared, 1 /* SHARED_SIZE_BYTES */, k[i].f);
        if (occ)
            occ(&blocks, k[i].f, k[i].threads, 0);
        enc_log(e, CUH264_LOG_INFO, "%-14s %5d %6d %7d %8d %d (%d threads)\n", k[i].name, regs, local, shared,
                k[i].threads, blocks, blocks * k[i].threads);
    }
}

int cuh264enc_level(const CUH264Enc *e)
{
    return e->level_idc;
}

int cuh264enc_profile(const CUH264Enc *e)
{
    return e->profile_idc;
}

double cuh264enc_last_frame_us(const CUH264Enc *e)
{
    return e->last_us;
}

void cuh264enc_destroy(CUH264Enc **penc)
{
    CUH264Enc *e = *penc;
    if (!e)
        return;
    CudaFunctions *cu = e->cu;
    if (e->stream)
        cu->cuStreamSynchronize(e->stream);
    if (e->s_ent)
        cu->cuStreamSynchronize(e->s_ent);
    if (e->s_ref)
        cu->cuStreamSynchronize(e->s_ref);
#ifdef CUH264_TRACE
    if (e->tr_on && e->tr_n) {
        enc_log(e, CUH264_LOG_INFO, "cuh264 GPU timeline of %d P pictures (ms after start, average):\n", e->tr_n);
        for (int i = 1; i < TR_NB; i++)
            enc_log(e, CUH264_LOG_INFO, "  %-18s %7.3f\n", tr_names[i], e->tr_sum[i] / e->tr_n);
        enc_log(e, CUH264_LOG_INFO, "  %-18s %7.3f\n", "next start (S)", e->tr_period / e->tr_n);
    }
#endif
    if (e->profile && e->frame_count) {
        double tot = 0;
        for (int i = 0; i < PS_NB; i++)
            tot += e->prof[i];
        enc_log(e, CUH264_LOG_INFO, "cuh264 profile (%d I, %d P frames), average per frame:\n",
                e->prof_frames[1], e->prof_frames[0]);
        for (int i = 0; i < PS_NB; i++)
            enc_log(e, CUH264_LOG_INFO, "  %-16s %8.3f ms  %5.1f%%\n", prof_names[i],
                    e->prof[i] / e->frame_count / 1e3, tot > 0 ? 100.0 * e->prof[i] / tot : 0.0);
        enc_log(e, CUH264_LOG_INFO, "  %-16s %8.3f ms\n", "total", tot / e->frame_count / 1e3);
    }
    CUdeviceptr *ptrs[] = {
        &e->cur[0], &e->cur[1], &e->cur[2], &e->l1[0], &e->l1[1], &e->l2[0], &e->l2[1],
        &e->recbuf[0][0], &e->recbuf[0][1], &e->recbuf[0][2],
        &e->recbuf[1][0], &e->recbuf[1][1], &e->recbuf[1][2],
        &e->hpel[0], &e->hpel[1], &e->hpel[2],
        &e->mbinfo, &e->coef, &e->mv_l2, &e->mv_l1, &e->mv_fp, &e->mv_prev, &e->me_cost,
        &e->stats, &e->qp_mb, &e->slot_bits, &e->slot_len, &e->hdr_bits, &e->hdr_len,
        &e->part_off, &e->mb_bits, &e->mb_off, &e->coded_idx, &e->out_words, &e->wf_sync, &e->dbk_sync,
        &e->stage[0], &e->stage[1], &e->stage[2],
    };
    for (size_t i = 0; i < sizeof(ptrs) / sizeof(ptrs[0]); i++)
        if (*ptrs[i])
            cu->cuMemFree(*ptrs[i]);
    if (e->ev_mb)
        cu->cuEventDestroy(e->ev_mb);
    if (e->ev_ref)
        cu->cuEventDestroy(e->ev_ref);
    if (e->s_ent)
        cu->cuStreamDestroy(e->s_ent);
    if (e->s_ref)
        cu->cuStreamDestroy(e->s_ref);
    if (e->mod)
        cu->cuModuleUnload(e->mod);
    free(e->words);
    free(e->out);
    free(e);
    *penc = NULL;
}

/* ------------------------------------------------------------------------ */
/* per picture                                                              */
/* ------------------------------------------------------------------------ */

static int launch_on(CUH264Enc *e, CUstream st, CUfunction f, unsigned gx, unsigned gy, unsigned bx, void **args)
{
    if (!gx || !gy)
        return 0;
    CK(e->cu->cuLaunchKernel(f, gx, gy, 1, bx, 1, 1, 0, st, args, NULL));
    return 0;
}

static int launch(CUH264Enc *e, CUfunction f, unsigned gx, unsigned gy, unsigned bx, void **args)
{
    return launch_on(e, e->stream, f, gx, gy, bx, args);
}

/* make S wait until the reference of the previous picture is complete */
static int wait_ref(CUH264Enc *e)
{
    if (e->ref_pending) {
        CK(e->cu->cuStreamWaitEvent(e->stream, e->ev_ref, 0));
        e->ref_pending = 0;
    }
    return 0;
}

static int upload_plane(CUH264Enc *e, int idx, const uint8_t *src, int pitch, int width, int height,
                        CUdeviceptr *dst)
{
    size_t need = (size_t)width * height;
    if (e->stage_size[idx] < need) {
        if (e->stage[idx])
            e->cu->cuMemFree(e->stage[idx]);
        e->stage[idx] = 0;
        CK(e->cu->cuMemAlloc(&e->stage[idx], need));
        e->stage_size[idx] = need;
    }
    CUDA_MEMCPY2D cp = { 0 };
    cp.srcMemoryType = CU_MEMORYTYPE_HOST;
    cp.srcHost = src;
    cp.srcPitch = pitch;
    cp.dstMemoryType = CU_MEMORYTYPE_DEVICE;
    cp.dstDevice = e->stage[idx];
    cp.dstPitch = width;
    cp.WidthInBytes = width;
    cp.Height = height;
    CK(e->cu->cuMemcpy2DAsync(&cp, e->stream));
    *dst = e->stage[idx];
    return 0;
}

static void set_buffers(CUH264Enc *e)
{
    CUH264Params *p = &e->p;
    int c = e->cur_rec, r = !e->cur_rec;
    p->rec_y = e->recbuf[c][0] + e->rec_off;
    p->rec_u = e->recbuf[c][1] + e->recc_off;
    p->rec_v = e->recbuf[c][2] + e->recc_off;
    p->ref_y = e->recbuf[r][0] + e->rec_off;
    p->ref_u = e->recbuf[r][1] + e->recc_off;
    p->ref_v = e->recbuf[r][2] + e->recc_off;
    p->l1_cur = e->l1[e->cur_low];
    p->l1_prev = e->l1[!e->cur_low];
    p->l2_cur = e->l2[e->cur_low];
    p->l2_prev = e->l2[!e->cur_low];
}

int cuh264enc_encode(CUH264Enc *e, const CUH264EncFrame *f, CUH264EncPacket *pkt)
{
    CudaFunctions *cu = e->cu;
    CUH264Params *p = &e->p;
    unsigned mbn = (unsigned)p->mbn;
    void *args1[] = { p };
    double t0 = now_us();

    memset(pkt, 0, sizeof(*pkt));
    set_buffers(e);
    prof_mark(e, -1);
    TR(e, TR_START, e->stream);

    /* input */
    CUdeviceptr sy, su, sv = 0;
    int pitch_y = f->linesize[0], pitch_c = f->linesize[1];
    int nv12 = f->format == CUH264_FMT_NV12;
    int cw = (p->width + 1) / 2, ch = (p->height + 1) / 2;
    if (f->on_device) {
        sy = (CUdeviceptr)(uintptr_t)f->data[0];
        su = (CUdeviceptr)(uintptr_t)f->data[1];
        sv = nv12 ? 0 : (CUdeviceptr)(uintptr_t)f->data[2];
    } else {
        if (upload_plane(e, 0, f->data[0], f->linesize[0], p->width, p->height, &sy) < 0)
            return -1;
        if (nv12) {
            if (upload_plane(e, 1, f->data[1], f->linesize[1], 2 * cw, ch, &su) < 0)
                return -1;
            pitch_c = 2 * cw;
        } else {
            if (upload_plane(e, 1, f->data[1], f->linesize[1], cw, ch, &su) < 0 ||
                upload_plane(e, 2, f->data[2], f->linesize[2], cw, ch, &sv) < 0)
                return -1;
            pitch_c = cw;
        }
        pitch_y = p->width;
    }
    {
        /* word access when the planes allow it (always for decoder frames) */
        int aligned = ((sy | su | sv | (CUdeviceptr)pitch_y | (CUdeviceptr)pitch_c) & 3) == 0;
        void *a[] = { p, &sy, &su, &sv, &pitch_y, &pitch_c, &nv12, &aligned };
        if (launch(e, e->k_load, (mbn + 3) / 4, 1, 256, a) < 0)
            return -1;
    }
    prof_mark(e, PS_LOAD);
    TR(e, TR_LOAD, e->stream);

    int idr = e->frame_count == 0 || f->force_idr ||
              (e->cfg.gop_size > 0 && e->frames_since_idr >= e->cfg.gop_size);

    /* the motion search needs a lambda before the QP is known: use the last one */
    static const int lambda_tab[52] = {
        1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 2, 2, 2, 2, 3, 3, 3, 4, 4,
        4, 5, 6, 6, 7, 8, 9, 10, 11, 13, 14, 16, 18, 20, 23, 25, 29, 32, 36, 40, 45, 51, 57, 64, 72, 81,
    };
    int qp_guess = CLIP((int)lrint(e->rc.qp_p), 0, 51);
    p->lambda = lambda_tab[qp_guess];
    p->first_p = e->frames_since_idr == 0;

    CK(cu->cuMemsetD8Async(e->stats, 0, CUH264_STAT_COUNT * 4, e->stream));
    /* intra complexity: needed for I picture rate control and scene cuts */
    if (idr || e->cfg.scenecut > 0) {
        if (launch(e, e->k_intra_cost, (mbn + 3) / 4, 1, 128, args1) < 0)
            return -1;
    }
    prof_mark(e, PS_INTRACOST);
    TR(e, TR_INTRA, e->stream);
    if (!idr) {
        if (launch(e, e->k_me_l2, mbn, 1, 128, args1) < 0)
            return -1;
        prof_mark(e, PS_ME_L2);
        TR(e, TR_L2, e->stream);
        if (launch(e, e->k_me_l1, (mbn + 3) / 4, 1, 128, args1) < 0)
            return -1;
        prof_mark(e, PS_ME_L1);
        TR(e, TR_L1, e->stream);
        /* everything above only used source pictures; from here on the
         * reconstructed reference (finished on stream R) is needed */
        if (wait_ref(e) < 0)
            return -1;
        TR(e, TR_L0_GO, e->stream);
        if (launch(e, e->k_me_l0, (mbn + 3) / 4, 1, 128, args1) < 0)
            return -1;
        prof_mark(e, PS_ME_L0);
        TR(e, TR_L0, e->stream);
        if (launch(e, e->k_me_sub, (mbn + 3) / 4, 1, 128, args1) < 0)
            return -1;
        prof_mark(e, PS_ME_SUB);
        TR(e, TR_SUB, e->stream);
    }
    uint32_t st[CUH264_STAT_COUNT];
    CK(cu->cuMemcpyDtoHAsync(st, e->stats, sizeof(st), e->stream));
    CK(cu->cuStreamSynchronize(e->stream));
    prof_mark(e, PS_RC);
    double intra_cost = st[CUH264_STAT_INTRA];
    double inter_cost = st[CUH264_STAT_COST];

    /* Scene cut: P pictures have no intra macroblocks, so code the picture
     * as I. Not as IDR: that would add a keyframe and break the fixed GOP /
     * segment structure HLS relies on. */
    int intra = idr;
    if (!idr && e->cfg.scenecut > 0 && intra_cost > 0) {
        /* A cut makes motion compensation about as expensive as intra coding.
         * Difficult content (water, foliage) has a high ratio all the time, so
         * also require a clear jump over the running average.
         * scenecut 40: ratio > 0.75 and > average + 0.15 */
        double ratio = inter_cost / intra_cost;
        double sc = e->cfg.scenecut;
        double avg = e->frames_since_intra > 1 ? e->sc_ratio : ratio;
        if (e->frames_since_intra >= 2 && ratio > 1.0 - sc / 160.0 && ratio > avg + 6.0 / sc) {
            enc_log(e, CUH264_LOG_DEBUG, "cuh264: scene cut at frame %d (inter/intra %.2f, average %.2f)\n",
                    e->frame_count, ratio, avg);
            intra = 1;
        } else {
            e->sc_ratio = e->frames_since_intra > 1 ? 0.7 * e->sc_ratio + 0.3 * ratio : ratio;
        }
    }

    double cost = intra ? intra_cost : inter_cost;
    int qp = rc_qp(e, intra, cost);
    p->qp = qp;
    p->lambda = lambda_tab[qp];
    p->slice_type = intra ? 2 : 0;
    p->aq = 0;
    if (idr) {
        e->frame_num = 0;
        e->frames_since_idr = 0;
    }
    build_slice_header(e, idr, qp);

    if (wait_ref(e) < 0)
        return -1;
    if (intra) {
        CK(cu->cuMemsetD8Async(e->wf_sync, 0, (size_t)(p->mbh + 1) * 4, e->stream));
        if (launch(e, e->k_intra_rows, (unsigned)p->mbh, 1, 32, args1) < 0)
            return -1;
        prof_mark(e, PS_MB);
    } else {
        TR(e, TR_MB_GO, e->stream);
        p->mvp_pass = 0;
        if (launch(e, e->k_mvpred, (mbn + 127) / 128, 1, 128, args1) < 0)
            return -1;
        for (int i = 0; i < e->cfg.skip_bias; i++) {
            p->mvp_pass = i + 1; /* parameters are copied at launch */
            if (launch(e, e->k_skipbias, (mbn + 7) / 8, 1, 128, args1) < 0 ||
                launch(e, e->k_mvpred, (mbn + 127) / 128, 1, 128, args1) < 0)
                return -1;
        }
        prof_mark(e, PS_MODE);
        TR(e, TR_MODE, e->stream);
        if (launch(e, e->k_inter_mb, (mbn + 3) / 4, 1, 128, args1) < 0)
            return -1;
        prof_mark(e, PS_MB);
        TR(e, TR_MB, e->stream);
    }

    /* fork: entropy coding (E) and reference preparation (R) both only
     * depend on the macroblock coding */
    CK(cu->cuEventRecord(e->ev_mb, e->stream));
    CK(cu->cuStreamWaitEvent(e->s_ent, e->ev_mb, 0));
    CK(cu->cuStreamWaitEvent(e->s_ref, e->ev_mb, 0));

    /* reference for the next picture on R; the next picture's source
     * pyramid search on S runs concurrently, its full-pel search waits.
     * Submitted before the entropy coding: the statistics download below
     * goes to pageable memory and blocks the host until E is done, R must
     * already be running by then. E and R only read the MB data. */
    {
        CUH264Params pr = *p;
        void *argsr[] = { &pr };
        CUstream sr = e->s_ref;
        pr.wf_sync = e->dbk_sync;
        TR(e, TR_DBK_GO, sr);
        if (e->cfg.deblock) {
            CK(cu->cuMemsetD8Async(e->dbk_sync, 0, (size_t)(2 * p->mbh + 1) * 4, sr));
            if (launch_on(e, sr, e->k_deblock_rows, (unsigned)(p->mbh < e->dbk_blocks ? p->mbh : e->dbk_blocks), 1, 64,
                          argsr) < 0)
                return -1;
        }
        prof_mark(e, PS_DEBLOCK);
        TR(e, TR_DBK, sr);
        if (launch_on(e, sr, e->k_pad, 3, (unsigned)(p->h16 + 2 * CUH264_PADY + 3) / 4, 64, argsr) < 0)
            return -1;
        TR(e, TR_PAD, sr);
        if (launch_on(e, sr, e->k_hpel, (unsigned)(p->w16 + 2 * CUH264_PADY + 127) / 128,
                      (unsigned)(p->h16 + 2 * CUH264_PADY + 31) / 32, 128, argsr) < 0)
            return -1;
        TR(e, TR_HPEL, sr);
        CK(cu->cuEventRecord(e->ev_ref, sr));
        e->ref_pending = 1;
    }

    /* entropy coding on E */
    {
        int n = (int)mbn;
        CUdeviceptr ci = e->coded_idx;
        void *a[] = { &ci, &n };
        CUstream se = e->s_ent;
        if (launch_on(e, se, e->k_cavlc, (mbn * CUH264_SLOTS + 127) / 128, 1, 128, args1) < 0)
            return -1;
        TR(e, TR_E1, se);
        if (launch_on(e, se, e->k_mark_coded, (mbn + 255) / 256, 1, 256, args1) < 0)
            return -1;
        TR(e, TR_E2, se);
        if (launch_on(e, se, e->k_scan_max, 1, 1, 1024, a) < 0)
            return -1;
        TR(e, TR_E3, se);
        if (launch_on(e, se, e->k_mb_header, (mbn + 1 + 127) / 128, 1, 128, args1) < 0)
            return -1;
        TR(e, TR_E4, se);
        if (launch_on(e, se, e->k_scan_bits, 1, 1, 1024, args1) < 0)
            return -1;
        TR(e, TR_E5, se);
        if (launch_on(e, se, e->k_write, ((mbn + 1) * CUH264_PARTS + 127) / 128, 1, 128, args1) < 0)
            return -1;
        TR(e, TR_E6, se);
        if (
            /* mv_prev is read by the next picture's L1 search before it waits for R */
            launch_on(e, se, e->k_save_mv, (mbn + 255) / 256, 1, 256, args1) < 0)
            return -1;
    }
    TR(e, TR_ENT, e->s_ent);
    CK(cu->cuMemcpyDtoHAsync(st, e->stats, sizeof(st), e->s_ent));
    prof_mark(e, PS_ENTROPY);

    prof_mark(e, PS_REF);
    CK(cu->cuStreamSynchronize(e->s_ent));
    if (st[CUH264_STAT_ERROR]) {
        enc_log(e, CUH264_LOG_ERROR, "cuh264: bitstream buffer overflow (flags %u)\n", st[CUH264_STAT_ERROR]);
        return -1;
    }
    uint32_t bits = st[CUH264_STAT_BITS];
    size_t nwords = (bits + 31) / 32;
    if (nwords > e->words_cap)
        return -1;
    CK(cu->cuMemcpyDtoHAsync(e->words, e->out_words, nwords * 4, e->s_ent));
    CK(cu->cuStreamSynchronize(e->s_ent));

    /* big endian words -> bytes, NAL framing with emulation prevention */
    size_t nbytes = (bits + 7) / 8;
    uint8_t *rbsp = (uint8_t *)e->words;
    for (size_t i = 0; i < nwords; i++) {
        uint32_t w = e->words[i];
        rbsp[4 * i + 0] = (uint8_t)(w >> 24);
        rbsp[4 * i + 1] = (uint8_t)(w >> 16);
        rbsp[4 * i + 2] = (uint8_t)(w >> 8);
        rbsp[4 * i + 3] = (uint8_t)w;
    }
    size_t need = nbytes * 3 / 2 + e->headers_size + 64;
    if (need > e->out_cap) {
        uint8_t *n = realloc(e->out, need);
        if (!n)
            return -1;
        e->out = n;
        e->out_cap = need;
    }
    size_t o = 0;
    if (idr && (e->cfg.repeat_headers || e->frame_count == 0)) {
        memcpy(e->out, e->headers, e->headers_size);
        o = e->headers_size;
    }
    o += write_nal(e->out + o, idr ? 3 : 2, idr ? 5 : 1, rbsp, nbytes);

    pkt->data = e->out;
    pkt->size = o;
    pkt->keyframe = idr;
    pkt->pict_type = intra ? 'I' : 'P';
    pkt->qp = qp;
    pkt->skipped_mbs = st[CUH264_STAT_SKIP];
    pkt->bits = (int64_t)o * 8;

    prof_mark(e, PS_OUT);
    e->prof_frames[intra]++;
#ifdef CUH264_TRACE
    if (e->tr_on) {
        /* the previous picture: its reference was waited for by this one */
        int pv = e->tr_cur ^ 1;
        if (e->frame_count > 0 && e->tr_p[pv] && !intra) {
            float ms;
            for (int i = 1; i < TR_NB; i++)
                if (e->tr_elapsed(&ms, e->tr_ev[pv][TR_START], e->tr_ev[pv][i]) == CUDA_SUCCESS)
                    e->tr_sum[i] += ms;
            if (e->tr_elapsed(&ms, e->tr_ev[pv][TR_START], e->tr_ev[e->tr_cur][TR_START]) == CUDA_SUCCESS)
                e->tr_period += ms;
            e->tr_n++;
        }
        e->tr_p[e->tr_cur] = !intra;
        e->tr_cur = pv;
    }
#endif
    rc_update(e, intra, qp, cost, (int64_t)o * 8);
    e->frames_since_intra = intra ? 1 : e->frames_since_intra + 1;
    if (idr)
        e->idr_count++;
    e->frame_count++;
    e->frames_since_idr++;
    e->frame_num = (e->frame_num + 1) & 255;
    e->cur_rec = !e->cur_rec;
    e->cur_low = !e->cur_low;
    e->last_us = now_us() - t0;
    return 0;
}

int cuh264enc_get_recon(CUH264Enc *e, uint8_t *y, uint8_t *u, uint8_t *v)
{
    /* after encode() the last reconstruction is the reference buffer */
    int r = !e->cur_rec;
    CK(e->cu->cuStreamSynchronize(e->s_ref));
    CUH264Params *p = &e->p;
    CUDA_MEMCPY2D cp = { 0 };
    cp.srcMemoryType = CU_MEMORYTYPE_DEVICE;
    cp.dstMemoryType = CU_MEMORYTYPE_HOST;
    cp.srcDevice = e->recbuf[r][0] + e->rec_off;
    cp.srcPitch = p->rec_pitch;
    cp.dstHost = y;
    cp.dstPitch = p->width;
    cp.WidthInBytes = p->width;
    cp.Height = p->height;
    CK(e->cu->cuMemcpy2DAsync(&cp, e->s_ref));
    for (int i = 0; i < 2; i++) {
        cp.srcDevice = e->recbuf[r][1 + i] + e->recc_off;
        cp.srcPitch = p->recc_pitch;
        cp.dstHost = i ? v : u;
        cp.dstPitch = p->width / 2;
        cp.WidthInBytes = p->width / 2;
        cp.Height = p->height / 2;
        CK(e->cu->cuMemcpy2DAsync(&cp, e->s_ref));
    }
    CK(e->cu->cuStreamSynchronize(e->s_ref));
    return 0;
}
