# jellyfin-gt1030-transcoding

Hardware transcoding for [Jellyfin](https://jellyfin.org) on NVIDIA GPUs **without NVENC**, such
as the GeForce GT 1030.

`h264_cuda` is an H.264 encoder that runs entirely on the CUDA cores. It is added to
[jellyfin-ffmpeg](https://github.com/jellyfin/jellyfin-ffmpeg) as a regular libavcodec encoder, so
Jellyfin's NVIDIA pipeline stays on the GPU – only the encoder at its end is replaced:

```
NVDEC ──► scale_cuda / tonemap_cuda ──► h264_cuda ──► H.264
```

**Status:** working prototype. Tested with Jellyfin 12.4 (official Docker image), jellyfin-ffmpeg
8.1.3-2, a GeForce GT 1030 (Pascal) and an RTX 3090 (Ampere). The encoder's reconstruction is bit
exact with FFmpeg's H.264 decoder, so there is no drift.

## Performance on a GeForce GT 1030

| | frames per second |
|---|---|
| encoder only, 720p @ 3 Mbit/s | 357 |
| encoder only, 1080p @ 6 Mbit/s | 167 |
| encoder only, 2160p @ 20 Mbit/s | ~50 |
| Jellyfin transcode 2160p HEVC 10-bit HDR → 1080p SDR (NVDEC, tone mapping, `h264_cuda`) | ~100 (4× real time) |

That is enough for one 2160p transcode or several 1080p transcodes at a time; with 2 GB of video
memory (~0.7 GB per transcode of a 2160p HDR source) memory is usually the next limit. Quality per
bit lies between x264 `ultrafast` and `superfast`. Details: [docs/performance.md](docs/performance.md).

## Quick start (Jellyfin in Docker)

Requirements: an NVIDIA driver for your GPU (Pascal cards need the 580 branch), the
[NVIDIA Container Toolkit](https://docs.nvidia.com/datacenter/cloud-native/container-toolkit/) on
the Jellyfin host, Docker on the build machine.

1. Build the patched jellyfin-ffmpeg package. This is the Docker based build Jellyfin uses for its
   releases; `trixie` matches the official `jellyfin/jellyfin` image:

   ```sh
   scripts/build_jellyfin_deb.sh trixie
   ```

2. Unpack it on the Jellyfin host and put the wrapper in front of ffmpeg:

   ```sh
   dpkg-deb -x build/jellyfin-deb/trixie/deb/jellyfin-ffmpeg8_*.deb /tmp/jf
   sudo mkdir -p /opt/jellyfin-ffmpeg-cuda
   sudo cp -a /tmp/jf/usr/lib/jellyfin-ffmpeg/. /opt/jellyfin-ffmpeg-cuda/
   sudo mv /opt/jellyfin-ffmpeg-cuda/ffmpeg /opt/jellyfin-ffmpeg-cuda/ffmpeg.real
   sudo install -m 755 ffmpeg/jellyfin/ffmpeg-wrapper.sh /opt/jellyfin-ffmpeg-cuda/ffmpeg
   ```

3. Give the container the GPU and mount the directory over the bundled ffmpeg:

   ```yaml
   services:
     jellyfin:
       image: jellyfin/jellyfin
       devices:
         - nvidia.com/gpu=all       # CDI; alternatively runtime: nvidia, see docs
       volumes:
         - /opt/jellyfin-ffmpeg-cuda:/usr/lib/jellyfin-ffmpeg:ro
         # ... your config, cache and media volumes
       environment:
         - CUDA_CACHE_PATH=/cache/nv-computecache   # keeps the JIT compiled kernels
   ```

4. In Jellyfin (Dashboard → Playback → Transcoding) select **NVIDIA NVENC**, enable hardware
   decoding for the codecs your GPU can decode and keep **HEVC and AV1 encoding disabled**. Tone
   mapping can stay enabled.

The wrapper only replaces `h264_nvenc` by `h264_cuda` in Jellyfin's command lines. Bare metal
installs, updates and troubleshooting: [docs/jellyfin-setup.md](docs/jellyfin-setup.md).

## How it works

Every encoding stage is a CUDA kernel: hierarchical motion estimation, quarter-pel refinement,
mode decision, transform and quantisation, intra 16×16 coding for I-frames, in-loop deblocking and
CAVLC entropy coding. The CPU only writes parameter sets and slice headers and runs the rate
control. The kernels are built like jellyfin-ffmpeg's own CUDA filters (clang → PTX, JIT compiled
by the driver) and only use driver functions FFmpeg already loads – the patch adds no dependencies.
Details: [docs/design.md](docs/design.md).

## Limitations

- H.264 only, 8-bit SDR output (HDR sources are tone mapped, as with NVENC in Jellyfin).
- Lower compression efficiency than NVENC or x264 `veryfast`: no CABAC, B-frames, intra 4×4,
  partitions or adaptive quantisation yet.
- Jellyfin does not know the encoder, hence the wrapper. Native support needs small server changes,
  see [docs/jellyfin-server-integration.md](docs/jellyfin-server-integration.md).

## Building and testing without Jellyfin

Needs `git`, `clang` ≥ 15, `make`, `python3`, `pkg-config`, zlib headers, an NVIDIA driver and an
`ffmpeg` binary for the tests.

```sh
scripts/setup_deps.sh       # jellyfin-ffmpeg with its patches, nv-codec-headers
make                        # standalone encoder: build/cuh264_cli
scripts/test_bitexact.sh    # encoder reconstruction == FFmpeg decoder output (14 cases)
scripts/gpu_check.sh        # GPU info, bit exactness, speed, full FFmpeg pipeline
scripts/build_ffmpeg.sh     # jellyfin-ffmpeg with h264_cuda: build/ffmpeg/ffmpeg
```

[`ffmpeg/patches/0200-add-h264-cuda-encoder.patch`](ffmpeg/patches/0200-add-h264-cuda-encoder.patch)
applies on top of jellyfin-ffmpeg's `debian/patches` and is regenerated from `src/` with
`scripts/make_patch.sh`.

## License

LGPL 2.1 or later, like FFmpeg. The CAVLC and deblocking tables are generated from FFmpeg's H.264
decoder.
