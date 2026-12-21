/*
 * H.264 encoder running on CUDA cores ("h264_cuda")
 *
 * For NVIDIA GPUs without (usable) NVENC, e.g. GeForce GT 1030 (GP108).
 * Motion estimation, intra prediction, transform, quantisation,
 * reconstruction, deblocking and CAVLC entropy coding all run as CUDA
 * kernels (see cuh264/). Frames in AV_PIX_FMT_CUDA (from NVDEC, scale_cuda,
 * tonemap_cuda, ...) are encoded without ever leaving the GPU.
 *
 * Output: H.264 Constrained Baseline profile, CAVLC, no B-frames.
 *
 * This file is part of FFmpeg.
 *
 * FFmpeg is free software; you can redistribute it and/or
 * modify it under the terms of the GNU Lesser General Public
 * License as published by the Free Software Foundation; either
 * version 2.1 of the License, or (at your option) any later version.
 *
 * FFmpeg is distributed in the hope that it will be useful,
 * but WITHOUT ANY WARRANTY; without even the implied warranty of
 * MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the GNU
 * Lesser General Public License for more details.
 *
 * You should have received a copy of the GNU Lesser General Public
 * License along with FFmpeg; if not, write to the Free Software
 * Foundation, Inc., 51 Franklin Street, Fifth Floor, Boston, MA 02110-1301 USA
 */

#include "config.h"

#include "libavutil/hwcontext.h"
#include "libavutil/hwcontext_cuda_internal.h"
#include "libavutil/cuda_check.h"
#include "libavutil/log.h"
#include "libavutil/mem.h"
#include "libavutil/opt.h"
#include "libavutil/pixdesc.h"
#if CONFIG_SHADER_COMPRESSION
#include "libavutil/zlib_utils.h"
#endif

#include "avcodec.h"
#include "codec_internal.h"
#include "encode.h"
#include "hwconfig.h"
#include "cuh264/cuh264enc.h"

extern const unsigned char ff_cuh264_kernels_ptx_data[];
extern const unsigned int ff_cuh264_kernels_ptx_len;

typedef struct CUH264Context {
    const AVClass *class;
    CUH264Enc *enc;
    AVBufferRef *device_ref;
    AVCUDADeviceContext *hwctx;
    enum AVPixelFormat sw_format;

    int qp;
    int gpu;
    int deblock;
    int skip_bias;
    int repeat_headers;
    int ip_offset;
    int scenecut;
    int profile;
} CUH264Context;

#define CHECK_CU(x) FF_CUDA_CHECK_DL(avctx, s->hwctx->internal->cuda_dl, x)

static void cuh264_log(void *opaque, int level, const char *fmt, va_list vl)
{
    av_vlog(opaque, level, fmt, vl);
}

static int map_color(int v, int unspecified)
{
    return v == unspecified ? -1 : v;
}

static av_cold int cuh264_init(AVCodecContext *avctx)
{
    CUH264Context *s = avctx->priv_data;
    AVHWDeviceContext *device;
    CudaFunctions *cu;
    CUH264EncConfig cfg;
    CUcontext dummy;
    char *ptx = NULL;
    int ret;

    if (avctx->pix_fmt == AV_PIX_FMT_CUDA) {
        AVHWFramesContext *frames;
        if (!avctx->hw_frames_ctx) {
            av_log(avctx, AV_LOG_ERROR, "CUDA input requires hw_frames_ctx\n");
            return AVERROR(EINVAL);
        }
        frames = (AVHWFramesContext *)avctx->hw_frames_ctx->data;
        s->sw_format = frames->sw_format;
        s->device_ref = av_buffer_ref(frames->device_ref);
        if (!s->device_ref)
            return AVERROR(ENOMEM);
    } else {
        s->sw_format = avctx->pix_fmt;
        if (avctx->hw_device_ctx) {
            s->device_ref = av_buffer_ref(avctx->hw_device_ctx);
            if (!s->device_ref)
                return AVERROR(ENOMEM);
        } else {
            char dev[16];
            snprintf(dev, sizeof(dev), "%d", s->gpu);
            ret = av_hwdevice_ctx_create(&s->device_ref, AV_HWDEVICE_TYPE_CUDA,
                                         s->gpu >= 0 ? dev : NULL, NULL, 0);
            if (ret < 0) {
                av_log(avctx, AV_LOG_ERROR, "Failed to create a CUDA device\n");
                return ret;
            }
        }
    }
    if (s->sw_format != AV_PIX_FMT_NV12 && s->sw_format != AV_PIX_FMT_YUV420P) {
        av_log(avctx, AV_LOG_ERROR, "Unsupported input format %s, use nv12 or yuv420p\n",
               av_get_pix_fmt_name(s->sw_format));
        return AVERROR(ENOSYS);
    }
    device = (AVHWDeviceContext *)s->device_ref->data;
    if (device->type != AV_HWDEVICE_TYPE_CUDA) {
        av_log(avctx, AV_LOG_ERROR, "Hardware device is not a CUDA device\n");
        return AVERROR(EINVAL);
    }
    s->hwctx = device->hwctx;
    cu = s->hwctx->internal->cuda_dl;

    cuh264enc_default_config(&cfg);
    cfg.width  = avctx->width;
    cfg.height = avctx->height;
    if (avctx->framerate.num > 0 && avctx->framerate.den > 0) {
        cfg.fps_num = avctx->framerate.num;
        cfg.fps_den = avctx->framerate.den;
    } else if (avctx->time_base.num > 0 && avctx->time_base.den > 0 &&
               avctx->time_base.den <= 240 * avctx->time_base.num) {
        cfg.fps_num = avctx->time_base.den;
        cfg.fps_den = avctx->time_base.num;
    }
    cfg.sar_num = avctx->sample_aspect_ratio.num;
    cfg.sar_den = avctx->sample_aspect_ratio.den;
    cfg.gop_size = avctx->gop_size > 0 ? avctx->gop_size : 0;
    if (avctx->bit_rate > 0 && s->qp < 0) {
        cfg.rc_mode = CUH264_RC_ABR;
        cfg.bitrate = avctx->bit_rate;
        cfg.maxrate = avctx->rc_max_rate;
        cfg.bufsize = avctx->rc_buffer_size;
    } else {
        cfg.rc_mode = CUH264_RC_CQP;
        cfg.qp = s->qp >= 0 ? s->qp : 23;
    }
    if (avctx->qmin >= 0)
        cfg.qp_min = avctx->qmin;
    if (avctx->qmax >= 0)
        cfg.qp_max = avctx->qmax;
    cfg.ip_offset = s->ip_offset;
    cfg.level_idc = avctx->level > 0 ? avctx->level : 0;
    /* The bitstream only uses Constrained Baseline tools and therefore also
     * conforms to Main and High: signal what the caller asked for. */
    cfg.profile_idc = s->profile == AV_PROFILE_H264_HIGH ? 100 :
                      s->profile == AV_PROFILE_H264_MAIN ? 77 : 66;
    cfg.deblock = s->deblock;
    cfg.scenecut = s->scenecut;
    cfg.skip_bias = s->skip_bias;
    cfg.repeat_headers = s->repeat_headers >= 0 ? s->repeat_headers :
                         !(avctx->flags & AV_CODEC_FLAG_GLOBAL_HEADER);
    cfg.full_range = avctx->color_range == AVCOL_RANGE_JPEG ? 1 :
                     avctx->color_range == AVCOL_RANGE_MPEG ? 0 : -1;
    cfg.colour_primaries = map_color(avctx->color_primaries, AVCOL_PRI_UNSPECIFIED);
    cfg.transfer         = map_color(avctx->color_trc, AVCOL_TRC_UNSPECIFIED);
    cfg.matrix           = map_color(avctx->colorspace, AVCOL_SPC_UNSPECIFIED);
    cfg.log        = cuh264_log;
    cfg.log_opaque = avctx;

#if CONFIG_SHADER_COMPRESSION
    {
        uint8_t *out;
        size_t out_len;
        ret = ff_zlib_expand(avctx, &out, &out_len, ff_cuh264_kernels_ptx_data,
                             ff_cuh264_kernels_ptx_len);
        if (ret < 0)
            return ret;
        ptx = (char *)out; /* NUL terminated by ff_zlib_expand */
    }
#endif

    ret = CHECK_CU(cu->cuCtxPushCurrent(s->hwctx->cuda_ctx));
    if (ret < 0) {
        av_free(ptx);
        return ret;
    }
    ret = cuh264enc_create(&s->enc, &cfg, cu, s->hwctx->cuda_ctx, s->hwctx->stream,
                           ptx ? ptx : (const char *)ff_cuh264_kernels_ptx_data);
    CHECK_CU(cu->cuCtxPopCurrent(&dummy));
    av_free(ptx);
    if (ret < 0)
        return AVERROR_EXTERNAL;

    if (avctx->flags & AV_CODEC_FLAG_GLOBAL_HEADER) {
        const uint8_t *hdr;
        size_t size;
        cuh264enc_headers(s->enc, &hdr, &size);
        avctx->extradata = av_mallocz(size + AV_INPUT_BUFFER_PADDING_SIZE);
        if (!avctx->extradata)
            return AVERROR(ENOMEM);
        memcpy(avctx->extradata, hdr, size);
        avctx->extradata_size = size;
    }

    avctx->profile      = cuh264enc_profile(s->enc) == 100 ? AV_PROFILE_H264_HIGH :
                          cuh264enc_profile(s->enc) == 77  ? AV_PROFILE_H264_MAIN :
                                                             AV_PROFILE_H264_CONSTRAINED_BASELINE;
    avctx->level        = cuh264enc_level(s->enc);
    avctx->has_b_frames = 0;

    if (cfg.rc_mode == CUH264_RC_ABR) {
        AVCPBProperties *cpb = ff_encode_add_cpb_side_data(avctx);
        if (!cpb)
            return AVERROR(ENOMEM);
        cpb->avg_bitrate = avctx->bit_rate;
        cpb->max_bitrate = avctx->rc_max_rate;
        cpb->buffer_size = avctx->rc_buffer_size;
    }

    av_log(avctx, AV_LOG_VERBOSE, "h264_cuda: %dx%d %s, level %d\n", avctx->width,
           avctx->height, av_get_pix_fmt_name(s->sw_format), avctx->level);
    return 0;
}

static int cuh264_encode(AVCodecContext *avctx, AVPacket *pkt,
                         const AVFrame *frame, int *got_packet)
{
    CUH264Context *s = avctx->priv_data;
    CudaFunctions *cu = s->hwctx->internal->cuda_dl;
    CUH264EncFrame in = { 0 };
    CUH264EncPacket out;
    CUcontext dummy;
    int ret;

    in.on_device = frame->format == AV_PIX_FMT_CUDA;
    in.format    = s->sw_format == AV_PIX_FMT_NV12 ? CUH264_FMT_NV12 : CUH264_FMT_YUV420P;
    for (int i = 0; i < 3; i++) {
        in.data[i]     = frame->data[i];
        in.linesize[i] = frame->linesize[i];
    }
    in.force_idr = frame->pict_type == AV_PICTURE_TYPE_I;

    ret = CHECK_CU(cu->cuCtxPushCurrent(s->hwctx->cuda_ctx));
    if (ret < 0)
        return ret;
    ret = cuh264enc_encode(s->enc, &in, &out);
    CHECK_CU(cu->cuCtxPopCurrent(&dummy));
    if (ret < 0)
        return AVERROR_EXTERNAL;

    ret = ff_get_encode_buffer(avctx, pkt, out.size, 0);
    if (ret < 0)
        return ret;
    memcpy(pkt->data, out.data, out.size);
    pkt->pts = pkt->dts = frame->pts;
    if (out.keyframe)
        pkt->flags |= AV_PKT_FLAG_KEY;
    ff_encode_add_stats_side_data(pkt, out.qp * FF_QP2LAMBDA, NULL, 0,
                                  out.pict_type == 'I' ? AV_PICTURE_TYPE_I : AV_PICTURE_TYPE_P);
    *got_packet = 1;
    return 0;
}

static av_cold int cuh264_close(AVCodecContext *avctx)
{
    CUH264Context *s = avctx->priv_data;
    if (s->enc) {
        CudaFunctions *cu = s->hwctx->internal->cuda_dl;
        CUcontext dummy;
        if (CHECK_CU(cu->cuCtxPushCurrent(s->hwctx->cuda_ctx)) >= 0) {
            cuh264enc_destroy(&s->enc);
            CHECK_CU(cu->cuCtxPopCurrent(&dummy));
        }
    }
    av_buffer_unref(&s->device_ref);
    return 0;
}

#define OFFSET(x) offsetof(CUH264Context, x)
#define VE AV_OPT_FLAG_VIDEO_PARAM | AV_OPT_FLAG_ENCODING_PARAM
static const AVOption options[] = {
    { "qp",             "Constant QP (disables bitrate control)", OFFSET(qp),             AV_OPT_TYPE_INT,  { .i64 = -1 }, -1, 51, VE },
    { "gpu",            "CUDA device index if no device/frames are given", OFFSET(gpu),   AV_OPT_TYPE_INT,  { .i64 = -1 }, -1, INT_MAX, VE },
    { "deblock",        "In-loop deblocking filter",              OFFSET(deblock),        AV_OPT_TYPE_BOOL, { .i64 = 1 },  0, 1, VE },
    { "skip_bias",      "Iterations biasing the motion field towards P_Skip", OFFSET(skip_bias), AV_OPT_TYPE_INT, { .i64 = 2 }, 0, 4, VE },
    { "repeat_headers", "Write SPS/PPS in front of every IDR (-1 = auto)", OFFSET(repeat_headers), AV_OPT_TYPE_BOOL, { .i64 = -1 }, -1, 1, VE },
    { "ip_offset",      "QP offset of I pictures",                OFFSET(ip_offset),      AV_OPT_TYPE_INT,  { .i64 = 3 },  0, 12, VE },
    { "profile",        "Signalled profile (coding tools are always Constrained Baseline)", OFFSET(profile), AV_OPT_TYPE_INT, { .i64 = AV_PROFILE_H264_CONSTRAINED_BASELINE }, 0, INT_MAX, VE, .unit = "profile" },
    { "constrained_baseline", NULL, 0, AV_OPT_TYPE_CONST, { .i64 = AV_PROFILE_H264_CONSTRAINED_BASELINE }, 0, 0, VE, .unit = "profile" },
    { "baseline",             NULL, 0, AV_OPT_TYPE_CONST, { .i64 = AV_PROFILE_H264_CONSTRAINED_BASELINE }, 0, 0, VE, .unit = "profile" },
    { "main",                 NULL, 0, AV_OPT_TYPE_CONST, { .i64 = AV_PROFILE_H264_MAIN },                 0, 0, VE, .unit = "profile" },
    { "high",                 NULL, 0, AV_OPT_TYPE_CONST, { .i64 = AV_PROFILE_H264_HIGH },                 0, 0, VE, .unit = "profile" },
    { "scenecut",       "Code scene cuts as (non-IDR) I pictures, threshold in percent, 0 = off", OFFSET(scenecut), AV_OPT_TYPE_INT, { .i64 = 40 }, 0, 100, VE },
    { NULL },
};

static const AVClass h264_cuda_class = {
    .class_name = "h264_cuda",
    .item_name  = av_default_item_name,
    .option     = options,
    .version    = LIBAVUTIL_VERSION_INT,
};

static const FFCodecDefault defaults[] = {
    { "b",            "0"   },
    { "g",            "250" },
    { "qmin",         "-1"  },
    { "qmax",         "-1"  },
    { NULL },
};

static const AVCodecHWConfigInternal *const h264_cuda_hw_configs[] = {
    HW_CONFIG_ENCODER_FRAMES(CUDA, CUDA),
    HW_CONFIG_ENCODER_DEVICE(NONE, CUDA),
    NULL,
};

const FFCodec ff_h264_cuda_encoder = {
    .p.name         = "h264_cuda",
    CODEC_LONG_NAME("H.264 encoder on CUDA cores (no NVENC required)"),
    .p.type         = AVMEDIA_TYPE_VIDEO,
    .p.id           = AV_CODEC_ID_H264,
    .init           = cuh264_init,
    FF_CODEC_ENCODE_CB(cuh264_encode),
    .close          = cuh264_close,
    .priv_data_size = sizeof(CUH264Context),
    .p.priv_class   = &h264_cuda_class,
    .defaults       = defaults,
    .p.capabilities = AV_CODEC_CAP_HARDWARE | AV_CODEC_CAP_DR1,
    .caps_internal  = FF_CODEC_CAP_NOT_INIT_THREADSAFE | FF_CODEC_CAP_INIT_CLEANUP,
    CODEC_PIXFMTS(AV_PIX_FMT_CUDA, AV_PIX_FMT_NV12, AV_PIX_FMT_YUV420P),
    .color_ranges   = AVCOL_RANGE_MPEG | AVCOL_RANGE_JPEG,
    .hw_configs     = h264_cuda_hw_configs,
};
