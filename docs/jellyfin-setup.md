# Using h264_cuda with Jellyfin

## How the integration works

With hardware acceleration set to **NVIDIA NVENC**, Jellyfin already builds a complete CUDA
pipeline: NVDEC decoding (`-hwaccel cuda -hwaccel_output_format cuda`), CUDA filters (`scale_cuda`,
`tonemap_cuda`, CUDA subtitle overlay) and finally `h264_nvenc`. On a GPU without NVENC only that
last step fails.

`ffmpeg/jellyfin/ffmpeg-wrapper.sh` is installed as `ffmpeg` in front of the real binary
(`ffmpeg.real`). It replaces the argument `h264_nvenc` by `h264_cuda` and passes everything else
through. `h264_cuda` takes the CUDA frames of the pipeline directly; NVENC-only options such as
`-preset p1` are ignored with a warning. The Jellyfin server itself stays unmodified.

## Build the package

```sh
scripts/build_jellyfin_deb.sh trixie   # or bookworm / noble for bare metal installs
```

This runs jellyfin-ffmpeg's own Docker based release build with
`ffmpeg/patches/0200-add-h264-cuda-encoder.patch` appended to its patch series. The result is
`build/jellyfin-deb/<release>/deb/jellyfin-ffmpeg8_<version>+cuh264.1-<release>_amd64.deb`, a
complete jellyfin-ffmpeg with the additional encoder.

## Docker

1. **Host:** NVIDIA driver and the NVIDIA Container Toolkit. With CDI (Docker 25 or newer; enabled by
   default since Docker 28) generate the device specification, e.g. by enabling the toolkit's
   `nvidia-cdi-refresh` service or with
   `nvidia-ctk cdi generate --output=/var/run/cdi/nvidia.yaml`.

   Headless servers sometimes have no `/dev/nvidia-uvm` at boot, so the specification lacks it and
   CUDA fails inside containers. Running `nvidia-modprobe -c 0 -u` before the specification is
   generated (e.g. as `ExecStartPre` of the refresh service) creates it.

2. **Unpack the package** and put the wrapper in front of ffmpeg:

   ```sh
   dpkg-deb -x jellyfin-ffmpeg8_*.deb /tmp/jf
   sudo mkdir -p /opt/jellyfin-ffmpeg-cuda
   sudo cp -a /tmp/jf/usr/lib/jellyfin-ffmpeg/. /opt/jellyfin-ffmpeg-cuda/
   sudo mv /opt/jellyfin-ffmpeg-cuda/ffmpeg /opt/jellyfin-ffmpeg-cuda/ffmpeg.real
   sudo install -m 755 ffmpeg/jellyfin/ffmpeg-wrapper.sh /opt/jellyfin-ffmpeg-cuda/ffmpeg
   ```

3. **Compose file:**

   ```yaml
   services:
     jellyfin:
       image: jellyfin/jellyfin
       devices:
         - nvidia.com/gpu=all
       volumes:
         - /opt/jellyfin-ffmpeg-cuda:/usr/lib/jellyfin-ffmpeg:ro
         # ... config, cache and media volumes as before
       environment:
         - CUDA_CACHE_PATH=/cache/nv-computecache
   ```

   Without CDI use the NVIDIA runtime instead of `devices`:

   ```yaml
       runtime: nvidia
       environment:
         - NVIDIA_VISIBLE_DEVICES=all
         - NVIDIA_DRIVER_CAPABILITIES=compute,video,utility
   ```

   The driver compiles the encoder's kernels on first use (a few seconds on small GPUs).
   `CUDA_CACHE_PATH` on a persistent volume keeps the result across container restarts.

4. **Jellyfin settings** (Dashboard → Playback → Transcoding): hardware acceleration
   **NVIDIA NVENC**, hardware decoding for the codecs the GPU supports, tone mapping as you like,
   **HEVC and AV1 encoding disabled** (the wrapper only provides H.264).

5. **Check:**

   ```sh
   docker exec jellyfin nvidia-smi -L
   docker exec jellyfin /usr/lib/jellyfin-ffmpeg/ffmpeg -hide_banner -encoders | grep h264_cuda
   ```

   During playback the transcode log (`FFmpeg.Transcode-*.log`) shows `h264_nvenc` in the command
   line and `(h264_cuda)` in the stream mapping.

## Bare metal (Debian / Ubuntu)

Install the built package instead of the official one – same name, same paths – and add the
wrapper:

```sh
sudo apt install ./jellyfin-ffmpeg8_*.deb
sudo apt-mark hold jellyfin-ffmpeg8       # an update would replace it with the official build
sudo mv /usr/lib/jellyfin-ffmpeg/ffmpeg /usr/lib/jellyfin-ffmpeg/ffmpeg.real
sudo install -m 755 ffmpeg/jellyfin/ffmpeg-wrapper.sh /usr/lib/jellyfin-ffmpeg/ffmpeg
```

The user Jellyfin runs as needs access to `/dev/nvidia*` (usually via the `video` group).

## Updating

Prepare the new tree as in step 2 (including the wrapper) and copy it over the old one. rsync
replaces every file by renaming, so running transcodes keep their files and Jellyfin needs no
restart; new transcodes use the new encoder:

```sh
sudo rsync -rlptD --checksum --delay-updates --delete-delay new-tree/ /opt/jellyfin-ffmpeg-cuda/
```

## How many streams?

Jellyfin starts one transcode per client and playback session, also when two clients play the same
file. Clients that can play the source directly (for example a 4K TV with HEVC HDR support) need no
transcode at all. Measured capacity of a GT 1030: [performance.md](performance.md).

## Troubleshooting

| Symptom | Cause |
|---|---|
| `Unknown encoder 'h264_cuda'` | the container still uses the bundled ffmpeg: check the volume |
| no GPU in the container, `CUDA_ERROR_NO_DEVICE` | CDI specification / runtime setup, `/dev/nvidia-uvm` missing |
| HEVC or AV1 transcodes fail | HEVC / AV1 encoding enabled in Jellyfin; disable it |
| first transcode after a restart starts slowly | JIT compilation, set `CUDA_CACHE_PATH` to a persistent path |
| Pascal (or older) GPU not supported by the driver | use the 580 driver branch, the last one with Pascal support |

## Going back

Remove the volume line (Docker) or reinstall the official `jellyfin-ffmpeg8` package (bare metal)
and restart Jellyfin.
