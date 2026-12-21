# Design

## Pipeline

Per picture only CUDA kernels run; the CPU writes SPS / PPS / slice headers (a few bytes), runs the
rate control (a few floating point operations) and inserts the emulation prevention bytes into the
finished bitstream.

| Stage | Kernels | Parallelisation |
|---|---|---|
| input | `load` | NV12 / YUV420P → internal planes plus the 1/2 and 1/4 resolution pyramid in one pass (word accesses, downscaling with warp shuffles) |
| motion estimation | `me_l2`, `me_l1`, `me_l0`, `me_sub` | hierarchical: full search ±12 at 1/4 resolution, refinement at 1/2, full pel with spatial / temporal predictors, half / quarter pel by SATD from a shared memory window; SAD with `vabsdiff4` (4 pixels per instruction) |
| mode decision | `mvpred`, `skipbias` | the motion field is fixed first, then MV predictors and P_Skip vectors are computed in parallel; an iterative bias pulls the field towards P_Skip |
| P macroblocks | `inter_mb` | one warp per macroblock, one lane per 4×4 block: motion compensation, transform, quantisation, x264 style decimation and reconstruction in registers; macroblock decisions with shuffles / ballots |
| I-frames | `intra_rows` | intra 16×16 + chroma prediction, **wavefront**, one warp per macroblock row |
| entropy coding | `cavlc`, `mb_header`, `scan_*`, `write` | CAVLC on the GPU: one thread per 4×4 block, prefix sum over the bit lengths, bits placed with `atomicOr` |
| reference | `deblock_rows`, `pad`, `hpel` | in-loop deblocking as a **wavefront** (luma and chroma as two independent wavefronts), border replication, 6-tap half-pel planes |

The wavefronts run as **persistent kernels**: a warp or block filters one macroblock row from left
to right, progress is published through counters in device memory. Rows are handed out by an atomic
ticket in launch order, so a block only waits for blocks that are already running – no deadlock
even if not all rows fit on the GPU at once.

Three CUDA streams overlap the work: entropy coding and reference preparation (deblocking, padding,
half-pel planes) run in parallel, and the reference preparation still runs while the motion search
of the next picture starts on the source pyramid; only the full-pel search waits for it.

**Bitstream:** H.264 with CAVLC, P-slices with one reference picture, no B-frames, one slice per
picture. Coding tools are those of Constrained Baseline; the profile is signalled as Main or High on
request (the stream is valid for both). POC type 2 (output order = decoding order), VUI with
timing, aspect ratio, colour information and `max_num_reorder_frames = 0`. Scene cuts are coded as
non-IDR I-frames, so keyframes and HLS segments stay where the GOP / `-force_key_frames` put them.

## Built for jellyfin-ffmpeg

- **Same toolchain:** the kernels are compiled with clang to PTX exactly like jellyfin-ffmpeg's CUDA
  filters (`--enable-cuda-llvm`, `sm_30`, PTX ISA 6.0, FFmpeg's `compat/cuda/cuda_runtime.h`,
  `-nocudainc`). No CUDA SDK, no nvcc, no CUB / Thrust. Warp shuffles, votes and the SIMD video
  instructions (`vabsdiff4`, `prmt`) are inline PTX. The driver JIT compiles the PTX for the
  installed GPU (Pascal `sm_61` up to current generations).
- **Only driver functions from ffnvcodec:** every CUDA call goes through the `CudaFunctions` table
  of nv-codec-headers – nothing jellyfin-ffmpeg does not load anyway.
- **A normal libavcodec encoder:** `AV_PIX_FMT_CUDA` (NV12 / YUV420P) from the hwcontext, the same
  CUDA stream as the filters, NV12 / YUV420P in system memory as well. Extradata for fMP4, repeated
  SPS / PPS for MPEG-TS, CPB side data, QP statistics in ffmpeg's progress output.
- **Memory:** ~60 MB for 1080p, ~200–280 MB for 2160p.
- **Tables:** the CAVLC and deblocking tables are generated from FFmpeg's H.264 decoder
  (`tools/gen_tables.py`), so encoder and decoder agree by construction.

## Verification

- `scripts/test_bitexact.sh`: the encoder's reconstruction must be bit identical to what FFmpeg's
  decoder makes of the bitstream – 176×144 to 3840×2160, sizes not divisible by 16, QP 10–51,
  CQP / ABR / VBV, noise with large coefficients, a static picture.
- `scripts/identity_check.sh`: md5 sums of a fixed set of encodes, for changes that must not alter
  the output (all speed optimisations so far were verified with it).

## Quality

VBV like Jellyfin (`maxrate` = bit rate, `bufsize` = 2 × bit rate), PSNR-Y / SSIM-Y (higher is
better), actual bit rate in brackets. x264 with its full toolset (CABAC, B-frames, High profile).

| Clip | h264_cuda | x264 ultrafast | x264 superfast | x264 veryfast |
|---|---|---|---|---|
| Big Buck Bunny 1080p30 @ 6 Mbit/s | 34.82 dB / 0.918 (6.07 M) | 31.03 / 0.823 (6.03 M) | 36.05 / 0.945 (5.50 M) | 37.16 / 0.960 (5.27 M) |
| Big Buck Bunny 720p30 @ 3 Mbit/s | 34.49 / 0.912 (3.04 M) | 31.02 / 0.825 (3.07 M) | 35.79 / 0.943 (2.77 M) | 37.21 / 0.961 (2.77 M) |
| park_joy 720p50 @ 6 Mbit/s | 26.24 / 0.765 (5.97 M) | 24.65 / 0.723 (7.16 M) | 26.48 / 0.808 (5.76 M) | 26.86 / 0.831 (6.53 M) |
| ducks_take_off 720p50 @ 6 Mbit/s | 27.17 / 0.813 (6.02 M) | 25.06 / 0.749 (7.77 M) | 29.83 / 0.900 (5.71 M) | 29.67 / 0.897 (6.38 M) |

Clearly better than x264 `ultrafast`, somewhat below `superfast`. The gap to `veryfast` comes mostly
from tools the prototype does not use yet (see below). `scripts/compare_x264.sh` reproduces the
comparison.

## Roadmap

Quality, roughly by benefit / effort:

1. **Intra macroblocks in P-frames** (uncovered / new picture areas). MV prediction, CAVLC and
   deblocking already handle I16 macroblocks in P-slices; the mode decision and a wavefront pass for
   the intra macroblocks are missing.
2. **Adaptive quantisation** (variance based), mainly against banding in flat areas. Needs the QP
   prediction chain for `mb_qp_delta` (a prefix scan like `mb_skip_run`).
3. **Intra 4×4** for I-frames.
4. **16×8 / 8×16 / 8×8 partitions** at motion edges.
5. **CABAC** (≈ 10–15 % bit rate): serial per slice – on the GPU only with many slices per picture,
   or on the CPU with the binarisation staying on the GPU.

Speed: see [performance.md](performance.md).

## Source layout

```
src/cuh264_kernels.cu          all CUDA kernels
src/cuh264enc.c / .h           host side: scheduling, rate control, SPS / PPS / slice header, NAL
src/cuh264_common.h            structures shared by host and GPU
src/cuh264_tables.h            generated from the FFmpeg decoder (tools/gen_tables.py)
ffmpeg/libavcodec/h264_cudaenc.c   the FFmpeg encoder "h264_cuda"
ffmpeg/patches/                patch for jellyfin-ffmpeg (scripts/make_patch.sh)
ffmpeg/jellyfin/               wrapper for an unmodified Jellyfin server
tools/cuh264_cli.c             standalone test driver
tools/*.py                     table generator, bin2c, YUV diff, PTX JIT check
tools/ubench/                  micro benchmarks of GPU instructions
scripts/                       dependencies, builds, tests, comparisons, integration
third_party/                   jellyfin-ffmpeg, nv-codec-headers (fetched by setup_deps.sh)
```
