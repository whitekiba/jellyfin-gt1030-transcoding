# Performance

All numbers: GeForce GT 1030 (GP108, 3 SMs, GDDR5), driver 580, Big Buck Bunny 30 fps, GOP 90,
scene cut detection on (`scenecut 40`, the FFmpeg default), frames already in video memory and
encoded back to back (`cuh264_cli --device-input --preload`).

| | 720p @ 3 Mbit/s | 1080p @ 6 Mbit/s | 2160p @ 20 Mbit/s |
|---|---|---|---|
| encoder only | 2.80 ms/frame (357 fps) | 5.99 ms/frame (167 fps) | ~20 ms/frame (~50 fps) |
| I-frames only (`-g 1`, QP 26) | | 6.3 ms/frame | |

Complete Jellyfin transcodes (NVDEC → CUDA filters → `h264_cuda`, video only):

| Source → output | fps |
|---|---|
| 2160p HEVC 10-bit HDR → 1080p SDR, tone mapping, 36 Mbit/s | ~100 (4× real time at 24 fps) |

On an RTX 3090 the encoder alone reaches 1109 fps (720p) and 826 fps (1080p); limited to 2 / 4 / 8
SMs with green contexts (`cuh264_cli --sm N`) it gives 122 / 233 / 431 fps at 1080p, which helps
estimating other small GPUs.

## Capacity of a GT 1030

- NVDEC is a separate engine and decodes in parallel to the CUDA work: ~300 fps for 1080p H.264,
  roughly 190 fps for 2160p HEVC 10-bit.
- Several Jellyfin transcodes are separate processes with separate CUDA contexts; the GPU time
  slices between them, so their speeds add up to roughly the single-stream numbers above. Two 2160p
  encodes at the same time reach ~24 fps each for the encoder alone – not enough once decoding and
  tone mapping are added.
- Video memory: ~0.7 GB per transcode of a 2160p HDR source to 1080p (decoder surfaces, filters,
  encoder, CUDA context). With 2 GB this, not the compute, limits 2160p sources to two transcodes.
- Rule of thumb: one 2160p → 2160p transcode, or one 2160p transcode plus one 1080p transcode, or
  three to four 1080p → 1080p transcodes (two when the sources are 2160p, because of the memory).

## What made it fast

The first working version needed 17.5 ms per 1080p frame on the GT 1030. All later optimisations
are exact – the encoder produces the same bitstream bit for bit (checked with
`scripts/identity_check.sh` on Pascal and Ampere), so quality is unchanged.

1. **One warp per macroblock** instead of a block of 128–256 threads with up to a dozen barriers for
   the macroblock coding (P and I), the full-pel and sub-pel search and the intra cost estimate. Each
   lane keeps "its" 4×4 block in registers; macroblock wide decisions use warp shuffles and votes. On
   a GPU with only three SMs the old kernels were latency bound, not compute bound; now four to eight
   times more macroblocks are in flight per SM. P macroblock coding went from 2.6 to 0.9 ms, I-frames
   from 21.5 to 6.3 ms.
2. **The SIMD video instructions of Pascal:** `vabsdiff4` (four absolute differences plus sum in one
   instruction) is native and 7.5× faster than scalar SAD; it does all SADs and byte sums. `vavrg4` is
   only emulated, so the quarter-pel average `(a + b + 1) >> 1` runs as exact SWAR on four pixels:
   `(a | b) - (((a ^ b) >> 1) & 0x7f7f7f7f)` (3.2× faster than scalar).
3. **Word accesses** everywhere (four pixels per access, aligned words plus `prmt` for shifted
   positions) and search windows loaded once per macroblock into shared memory.
4. **All loads of a macroblock in flight at once:** loops with unknown trip counts and branchy load
   helpers serialised the memory latency; unrolled, branch free loads fixed that (half-pel planes
   0.79 → 0.40 ms). A run-time index into the kernel parameters made clang copy the whole parameter
   block to local memory (sub-pel search 6× slower) – avoided.
5. **Deblocking** as two independent wavefronts (luma and chroma), vertical edges filtered before
   waiting for the row above (they only touch the macroblock's own rows), prefetch of the next
   macroblock, word write back; at most 8 rows per SM in flight so that the waiting warps do not
   block the registers of the concurrent work.
6. **Intra cost** (scene cut detection, runs for every P-frame): 0.88 → 0.14 ms.
7. **Exact arithmetic shortcuts:** the last Hadamard stage of the SATD via
   |a + b| + |a − b| = 2 · max(|a|, |b|); the half-pel round of the sub-pel search needs no averaging;
   decimation scores from warp ballot masks; each window row of the 1/4 resolution search serves four
   candidates; the luma DC Hadamard as warp butterflies; the second skip bias pass only revisits
   macroblocks whose skip vector or predictor changed.
8. **Stream order:** the reference preparation is queued before the entropy coding, so it does not
   wait for the host's statistics download.

Result: 17.5 → 6.0 ms per 1080p frame (2.9×), 8.5 → 2.8 ms at 720p (3.0×).

### GT 1030 findings

- Native and used: `vabsdiff4` (also with accumulation), `prmt`, `shfl.sync`, `vote.ballot`,
  `bar.warp.sync` – all PTX ISA 6.0, so available with jellyfin-ffmpeg's `sm_30` build.
- Native but not usable without a build change: `dp4a` (needs `sm_61` PTX).
- Emulated: `vavrg4` and the other video SIMD instructions except `vabsdiff`.
- L1 caching of global loads (`ld.global.ca` / `.nc`) brings nothing for these access patterns.
- Fewer registers for more blocks per SM (`__launch_bounds__`) only helps without spills to local
  memory.

## Further speed-ups that change encoder decisions

Not implemented: these would make the encoder faster but change its decisions, so the bitstream
would differ and quality would need to be measured (PSNR / SSIM / VMAF at equal bit rate).

| Idea | expected gain (GT 1030, 1080p) | risk |
|---|---|---|
| one picture of pipelining: entropy coding of picture N overlaps with picture N+1 (needs the motion search λ from the rate control state before picture N is accounted) | 5–10 % | very low; one picture of latency |
| diamond instead of 3×3 pattern in both sub-pel rounds (4 instead of 8 candidates) | ~10 % | slightly worse vectors, ~1–2 % more bits |
| SAD instead of SATD in the half-pel round | ~7 % | less accurate cost |
| early termination when the zero / predicted vector is already very good | content dependent | missed motion if the threshold is wrong |
| smaller search range at 1/4 resolution (±12 → ±8) | ~5 % | fast motion |
| subsampled SAD (every other row) at 1/4 and 1/2 resolution | ~7 % | low |
| `skip_bias` 2 → 1 (already an option) | ~2.5 % | slightly fewer skipped macroblocks |

And two exact ones that need build changes: `dp4a` for the 6-tap half-pel filter and the chroma
interpolation (requires a second PTX for `sm_61`, selected at run time), and a higher priority for the
reference stream (`cuStreamCreateWithPriority` is not in the ffnvcodec function table).

## Measuring

```sh
build/cuh264_cli --device-input --preload --scenecut 40 -b 6M --maxrate 6M --bufsize 12M -g 90 -n 200 clip.y4m /dev/null
CUH264_TRACE=1 build/cuh264_cli ...     # GPU timeline of all three streams (standalone build only)
CUH264_PROFILE=1 build/cuh264_cli ...   # time per stage, synchronised
CUH264_KERNELS=1 build/cuh264_cli ...   # registers / shared memory / occupancy per kernel
tools/ubench                            # micro benchmarks of single instructions
```

The standalone tool's default is `--scenecut 0`; FFmpeg's default is 40, which adds the intra cost
estimate to every P-frame – benchmark with `--scenecut 40` to match Jellyfin.
