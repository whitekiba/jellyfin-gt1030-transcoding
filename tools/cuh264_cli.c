/*
 * Standalone test driver for the cuh264 encoder core.
 *
 *   cuh264_cli [options] input.{y4m|yuv} output.h264
 *
 * Reads 8 bit 4:2:0 video (y4m or raw yuv420p), encodes it on the GPU and
 * optionally writes the encoder's reconstruction for bit exactness tests.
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

#include <dlfcn.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/time.h>

#include "cuh264enc.h"

extern const unsigned char cuh264_ptx_data[];
extern const unsigned int cuh264_ptx_len;

static double now_s(void)
{
    struct timeval tv;
    gettimeofday(&tv, NULL);
    return tv.tv_sec + tv.tv_usec * 1e-6;
}

static void usage(void)
{
    fprintf(stderr,
            "usage: cuh264_cli [options] input.{y4m|yuv} output.h264\n"
            "  -s WxH          size of raw input\n"
            "  -r N[/D]        frame rate (default from y4m or 25)\n"
            "  -q QP           constant QP (default 26)\n"
            "  -b RATE         average bitrate (e.g. 4M, 2500k)\n"
            "  --maxrate RATE  VBV maxrate\n"
            "  --bufsize SIZE  VBV buffer size\n"
            "  -g N            GOP size (default 250)\n"
            "  -n N            encode at most N frames\n"
            "  --scenecut N    scene cut threshold (0 = off)\n"
            "  --no-deblock    disable the in-loop deblocking filter\n"
            "  --skip-bias N   P_Skip biasing iterations (default 2)\n"
            "  --device-input  upload frames as NV12 to the GPU first (like FFmpeg hw frames)\n"
            "  --preload       with --device-input and -n: upload all frames before encoding,\n"
            "                  then encode back to back (throughput without file I/O)\n"
            "  --recon FILE    write the reconstruction (yuv420p)\n"
            "  --gpu N         CUDA device index\n"
            "  --sm N          restrict to N SMs (green context, emulates small GPUs)\n"
            "  -v              verbose per frame output\n");
    exit(1);
}

/* Restrict the encoder to N SMs with a CUDA green context (driver >= 550,
 * CUDA 12.4 API). Test tool only: used to estimate how the encoder behaves on
 * small GPUs such as the GT 1030 (3 SMs). The structures are opaque here,
 * so generously sized buffers are used. */
static int create_green_ctx(CudaFunctions *cu, CUdevice dev, int nsm, CUcontext *ctx, CUstream *stream)
{
    void *lib = dlopen("libcuda.so.1", RTLD_NOW);
    if (!lib)
        return -1;
    CUresult (*getres)(CUdevice, void *, int) = dlsym(lib, "cuDeviceGetDevResource");
    CUresult (*split)(void *, unsigned *, const void *, void *, unsigned, unsigned) = dlsym(lib, "cuDevSmResourceSplitByCount");
    CUresult (*gendesc)(void **, void *, unsigned) = dlsym(lib, "cuDevResourceGenerateDesc");
    CUresult (*gcreate)(void **, void *, CUdevice, unsigned) = dlsym(lib, "cuGreenCtxCreate");
    CUresult (*fromgreen)(CUcontext *, void *) = dlsym(lib, "cuCtxFromGreenCtx");
    CUresult (*gstream)(CUstream *, void *, unsigned, int) = dlsym(lib, "cuGreenCtxStreamCreate");
    if (!getres || !split || !gendesc || !gcreate || !fromgreen || !gstream) {
        fprintf(stderr, "green context API not available\n");
        return -1;
    }
    static unsigned char all[1024], part[1024], rest[1024];
    void *desc = NULL, *green = NULL;
    unsigned groups = 1;
    if (getres(dev, all, 1 /* CU_DEV_RESOURCE_TYPE_SM */) != CUDA_SUCCESS ||
        split(part, &groups, all, rest, 0, (unsigned)nsm) != CUDA_SUCCESS || groups < 1 ||
        gendesc(&desc, part, 1) != CUDA_SUCCESS ||
        gcreate(&green, desc, dev, 1 /* CU_GREEN_CTX_DEFAULT_STREAM */) != CUDA_SUCCESS ||
        fromgreen(ctx, green) != CUDA_SUCCESS || cu->cuCtxPushCurrent(*ctx) != CUDA_SUCCESS ||
        gstream(stream, green, 1 /* CU_STREAM_NON_BLOCKING */, 0) != CUDA_SUCCESS) {
        fprintf(stderr, "green context creation failed\n");
        return -1;
    }
    unsigned got = *(unsigned *)(part + 96);
    fprintf(stderr, "green context: %u of %u SMs\n", got, *(unsigned *)(all + 96));
    return 0;
}

static int64_t parse_rate(const char *s)
{
    char *end;
    double v = strtod(s, &end);
    if (*end == 'k' || *end == 'K')
        v *= 1e3;
    else if (*end == 'M' || *end == 'm')
        v *= 1e6;
    return (int64_t)v;
}

static void log_cb(void *opaque, int level, const char *fmt, va_list vl)
{
    int verbose = *(int *)opaque;
    if (level <= CUH264_LOG_INFO || (verbose && level <= CUH264_LOG_VERBOSE) || verbose > 1)
        vfprintf(stderr, fmt, vl);
}

int main(int argc, char **argv)
{
    CUH264EncConfig cfg;
    cuh264enc_default_config(&cfg);
    const char *in_name = NULL, *out_name = NULL, *recon_name = NULL;
    int width = 0, height = 0, max_frames = -1, verbose = 0, device_input = 0, gpu = 0;
    int fps_num = 0, fps_den = 1, nsm = 0, preload = 0;

    for (int i = 1; i < argc; i++) {
        const char *a = argv[i];
        if (!strcmp(a, "-s") && i + 1 < argc) {
            if (sscanf(argv[++i], "%dx%d", &width, &height) != 2) usage();
        } else if (!strcmp(a, "-r") && i + 1 < argc) {
            if (sscanf(argv[++i], "%d/%d", &fps_num, &fps_den) < 1) usage();
        } else if (!strcmp(a, "-q") && i + 1 < argc) {
            cfg.qp = atoi(argv[++i]);
            cfg.rc_mode = CUH264_RC_CQP;
        } else if (!strcmp(a, "-b") && i + 1 < argc) {
            cfg.bitrate = parse_rate(argv[++i]);
            cfg.rc_mode = CUH264_RC_ABR;
        } else if (!strcmp(a, "--maxrate") && i + 1 < argc) {
            cfg.maxrate = parse_rate(argv[++i]);
        } else if (!strcmp(a, "--bufsize") && i + 1 < argc) {
            cfg.bufsize = parse_rate(argv[++i]);
        } else if (!strcmp(a, "-g") && i + 1 < argc) {
            cfg.gop_size = atoi(argv[++i]);
        } else if (!strcmp(a, "-n") && i + 1 < argc) {
            max_frames = atoi(argv[++i]);
        } else if (!strcmp(a, "--scenecut") && i + 1 < argc) {
            cfg.scenecut = atoi(argv[++i]);
        } else if (!strcmp(a, "--skip-bias") && i + 1 < argc) {
            cfg.skip_bias = atoi(argv[++i]);
        } else if (!strcmp(a, "--no-deblock")) {
            cfg.deblock = 0;
        } else if (!strcmp(a, "--device-input")) {
            device_input = 1;
        } else if (!strcmp(a, "--preload")) {
            preload = 1;
        } else if (!strcmp(a, "--recon") && i + 1 < argc) {
            recon_name = argv[++i];
        } else if (!strcmp(a, "--gpu") && i + 1 < argc) {
            gpu = atoi(argv[++i]);
        } else if (!strcmp(a, "--sm") && i + 1 < argc) {
            nsm = atoi(argv[++i]);
        } else if (!strcmp(a, "-v")) {
            verbose++;
        } else if (a[0] == '-' && a[1]) {
            usage();
        } else if (!in_name) {
            in_name = a;
        } else if (!out_name) {
            out_name = a;
        } else {
            usage();
        }
    }
    if (!in_name || !out_name)
        usage();

    FILE *fin = !strcmp(in_name, "-") ? stdin : fopen(in_name, "rb");
    if (!fin) {
        perror(in_name);
        return 1;
    }
    int y4m = 0;
    char line[512];
    if (strlen(in_name) > 4 && !strcmp(in_name + strlen(in_name) - 4, ".y4m")) {
        y4m = 1;
        if (!fgets(line, sizeof(line), fin) || strncmp(line, "YUV4MPEG2", 9)) {
            fprintf(stderr, "bad y4m header\n");
            return 1;
        }
        for (char *tok = strtok(line + 9, " \n"); tok; tok = strtok(NULL, " \n")) {
            if (tok[0] == 'W') width = atoi(tok + 1);
            else if (tok[0] == 'H') height = atoi(tok + 1);
            else if (tok[0] == 'F' && !fps_num) sscanf(tok + 1, "%d:%d", &fps_num, &fps_den);
            else if (tok[0] == 'C' && strncmp(tok + 1, "420", 3)) {
                fprintf(stderr, "only 4:2:0 8 bit y4m is supported (got %s)\n", tok);
                return 1;
            }
        }
    }
    if (width <= 0 || height <= 0) {
        fprintf(stderr, "unknown input size, use -s WxH\n");
        return 1;
    }
    if (fps_num > 0) {
        cfg.fps_num = fps_num;
        cfg.fps_den = fps_den > 0 ? fps_den : 1;
    }
    cfg.width = width;
    cfg.height = height;
    cfg.log = log_cb;
    cfg.log_opaque = &verbose;

    CudaFunctions *cu = NULL;
    if (cuda_load_functions(&cu, NULL) < 0) {
        fprintf(stderr, "cannot load libcuda\n");
        return 1;
    }
    CUdevice dev;
    CUcontext ctx;
    CUstream stream;
    char name[256] = "";
    if (cu->cuInit(0) != CUDA_SUCCESS || cu->cuDeviceGet(&dev, gpu) != CUDA_SUCCESS) {
        fprintf(stderr, "CUDA init failed\n");
        return 1;
    }
    if (nsm > 0) {
        if (create_green_ctx(cu, dev, nsm, &ctx, &stream) < 0)
            return 1;
    } else if (cu->cuCtxCreate(&ctx, CU_CTX_SCHED_BLOCKING_SYNC, dev) != CUDA_SUCCESS ||
               cu->cuStreamCreate(&stream, 0) != CUDA_SUCCESS) {
        fprintf(stderr, "CUDA init failed\n");
        return 1;
    }
    int sms = 0, ccmaj = 0, ccmin = 0;
    cu->cuDeviceGetName(name, sizeof(name), dev);
    cu->cuDeviceGetAttribute(&sms, CU_DEVICE_ATTRIBUTE_MULTIPROCESSOR_COUNT, dev);
    cu->cuDeviceComputeCapability(&ccmaj, &ccmin, dev);
    fprintf(stderr, "GPU: %s (sm_%d%d, %d SMs)\n", name, ccmaj, ccmin, sms);

    double tc = now_s();
    CUH264Enc *enc = NULL;
    if (cuh264enc_create(&enc, &cfg, cu, ctx, stream, (const char *)cuh264_ptx_data) < 0) {
        fprintf(stderr, "encoder init failed\n");
        return 1;
    }
    fprintf(stderr, "init (incl. PTX JIT): %.1f ms\n", (now_s() - tc) * 1e3);
    if (getenv("CUH264_KERNELS")) {
        void *lib = dlopen("libcuda.so.1", RTLD_NOW);
        cuh264_getattr_fn ga = lib ? (cuh264_getattr_fn)dlsym(lib, "cuFuncGetAttribute") : NULL;
        cuh264_occupancy_fn oc = lib ? (cuh264_occupancy_fn)dlsym(lib, "cuOccupancyMaxActiveBlocksPerMultiprocessor") : NULL;
        if (ga)
            cuh264enc_kernel_report(enc, ga, oc);
    }

    FILE *fout = fopen(out_name, "wb");
    FILE *frec = recon_name ? fopen(recon_name, "wb") : NULL;
    if (!fout || (recon_name && !frec)) {
        perror("output");
        return 1;
    }

    int cw = width / 2, ch = height / 2;
    size_t fsize = (size_t)width * height * 3 / 2;
    uint8_t *buf = malloc(fsize), *rec = malloc(fsize), *nv12 = malloc(fsize);
    CUdeviceptr dbuf = 0;
    if (device_input && cu->cuMemAlloc(&dbuf, fsize) != CUDA_SUCCESS) {
        fprintf(stderr, "alloc failed\n");
        return 1;
    }

    /* frame -> NV12 in host memory */
#define TO_NV12() do {                                                              \
        memcpy(nv12, buf, (size_t)width * height);                                  \
        uint8_t *uv = nv12 + (size_t)width * height;                                \
        const uint8_t *u = buf + (size_t)width * height, *v = u + (size_t)cw * ch;  \
        for (int i = 0; i < cw * ch; i++) {                                         \
            uv[2 * i] = u[i];                                                       \
            uv[2 * i + 1] = v[i];                                                   \
        }                                                                           \
    } while (0)
#define READ_FRAME() ((!y4m || (fgets(line, sizeof(line), fin) && !strncmp(line, "FRAME", 5))) && \
                      fread(buf, 1, fsize, fin) == fsize)

    CUdeviceptr pbuf = 0;
    int npre = 0;
    if (preload) {
        if (!device_input || max_frames <= 0) {
            fprintf(stderr, "--preload needs --device-input and -n\n");
            return 1;
        }
        if (cu->cuMemAlloc(&pbuf, fsize * (size_t)max_frames) != CUDA_SUCCESS) {
            fprintf(stderr, "preload alloc failed\n");
            return 1;
        }
        while (npre < max_frames && READ_FRAME()) {
            TO_NV12();
            cu->cuMemcpyHtoD(pbuf + (size_t)npre * fsize, nv12, fsize);
            npre++;
        }
    }

    int frames = 0, idrs = 0;
    int64_t total_bytes = 0;
    double enc_time = 0, gpu_us = 0;
    double tstart = now_s();
    while (max_frames < 0 || frames < max_frames) {
        CUdeviceptr src = dbuf;
        if (preload) {
            if (frames >= npre)
                break;
            src = pbuf + (size_t)frames * fsize;
        } else if (!READ_FRAME())
            break;
        CUH264EncFrame fr = { 0 };
        if (device_input) {
            if (!preload) {
                TO_NV12();
                cu->cuMemcpyHtoD(dbuf, nv12, fsize);
            }
            fr.format = CUH264_FMT_NV12;
            fr.on_device = 1;
            fr.data[0] = (const uint8_t *)(uintptr_t)src;
            fr.data[1] = (const uint8_t *)(uintptr_t)(src + (size_t)width * height);
            fr.linesize[0] = width;
            fr.linesize[1] = width;
        } else {
            fr.format = CUH264_FMT_YUV420P;
            fr.data[0] = buf;
            fr.data[1] = buf + (size_t)width * height;
            fr.data[2] = buf + (size_t)width * height + (size_t)cw * ch;
            fr.linesize[0] = width;
            fr.linesize[1] = cw;
            fr.linesize[2] = cw;
        }
        CUH264EncPacket pkt;
        double t = now_s();
        if (cuh264enc_encode(enc, &fr, &pkt) < 0) {
            fprintf(stderr, "encode failed at frame %d\n", frames);
            return 1;
        }
        enc_time += now_s() - t;
        gpu_us += cuh264enc_last_frame_us(enc);
        fwrite(pkt.data, 1, pkt.size, fout);
        total_bytes += pkt.size;
        idrs += pkt.keyframe;
        if (verbose)
            fprintf(stderr, "frame %4d %c qp %2d size %7zu skip %5d/%d  %.2f ms\n", frames, pkt.pict_type,
                    pkt.qp, pkt.size, pkt.skipped_mbs, ((width + 15) / 16) * ((height + 15) / 16),
                    cuh264enc_last_frame_us(enc) / 1e3);
        if (frec) {
            cuh264enc_get_recon(enc, rec, rec + (size_t)width * height,
                                rec + (size_t)width * height + (size_t)cw * ch);
            fwrite(rec, 1, fsize, frec);
        }
        frames++;
    }
    double wall = now_s() - tstart;
    double fps = (double)cfg.fps_num / cfg.fps_den;
    fprintf(stderr, "%d frames (%d IDR), %.1f kbit/s at %.3f fps, encode %.2f ms/frame (%.1f fps), wall %.1f fps\n",
            frames, idrs, frames ? total_bytes * 8.0 * fps / frames / 1000.0 : 0.0, fps,
            frames ? enc_time * 1e3 / frames : 0.0, enc_time > 0 ? frames / enc_time : 0.0,
            wall > 0 ? frames / wall : 0.0);

    cuh264enc_destroy(&enc);
    if (dbuf)
        cu->cuMemFree(dbuf);
    if (pbuf)
        cu->cuMemFree(pbuf);
    fclose(fout);
    if (frec)
        fclose(frec);
    free(buf);
    free(rec);
    free(nv12);
    cuda_free_functions(&cu);
    return 0;
}
