# Native support in the Jellyfin server

The wrapper ([jellyfin-setup.md](jellyfin-setup.md)) needs no server changes. This document lists
what the server would need to offer `h264_cuda` as a proper option: with **NVIDIA NVENC** as
hardware acceleration, use `h264_cuda` instead of `h264_nvenc`, keeping the whole pipeline
NVDEC → CUDA filters → `h264_cuda` on the GPU.

Line numbers refer to Jellyfin `master` at commit `c8635f98` and jellyfin-web at `53a33f5f`
(December 2026).

## Already handled by the encoder

| Jellyfin passes | `h264_cuda` |
|---|---|
| `-profile:v:0 high` / `main` / `baseline` | private option `profile`: the profile is signalled in the SPS. The coding tools are always Constrained Baseline, which is valid for Main and High, so Jellyfin's HLS `CODECS` string (`avc1.6400xx`) matches. |
| `-level 41` etc. | used if sufficient for resolution / frame rate / bit rate, otherwise raised automatically (with a warning) |
| `-b:v N -maxrate N -bufsize 2N` | average bit rate with a VBV model |
| `-g:v:0 N -keyint_min:v:0 N -force_key_frames:0 "expr:gte(t,n_forced*S)"` | IDR frames exactly at the forced positions; scene cuts become non-IDR I-frames, so HLS segments keep their length |
| `-hwaccel_flags +unsafe_output` | fine: input frames are not kept beyond an `encode` call |
| `-preset p1`, `-forced-idr`, `-a53cc` … | only generated for `h264_nvenc`; if passed anyway they cause a warning |

## Required server changes

### 1. Detect the encoder

`MediaBrowser.MediaEncoding/Encoder/EncoderValidator.cs`, `_requiredEncoders` (lines 64–102, NVENC
at 88–90): add `"h264_cuda"`. Otherwise `GetCodecs()` (576–604) drops it from the
`ffmpeg -encoders` list and `MediaEncoder.SupportsEncoder("h264_cuda")` returns `false`.

Jellyfin only checks whether an encoder is compiled in, not whether the GPU supports it: on a
GT 1030 `h264_nvenc` counts as available and fails at run time. Hence an explicit option.

### 2. Option and encoder selection

- `MediaBrowser.Model/Configuration/EncodingOptions.cs`: add
  `public bool EnableCudaShaderEncoder { get; set; }` next to `EnableHardwareEncoding` (~276),
  initialised to `false` in the constructor (~58).
- `MediaBrowser.Model/Configuration/EncodingOptionsDto.cs` (~221) and
  `Jellyfin.Api/Helpers/ConfigurationMapper.cs` (`MapToDto` ~196, `MapToInternal` ~257): pass the
  field through. Required, because the dashboard saves via `POST /System/Configuration/Encoding` and
  `MapToInternal` builds a fresh `EncodingOptions` – a missing field would be reset on every save.
- `MediaBrowser.Controller/MediaEncoding/EncodingHelper.cs`, `GetH26xOrAv1Encoder()` (213–243), in
  the `VideoFile` branch before the `codecMap` lookup:

  ```csharp
  if (hwType == HardwareAccelerationType.nvenc
      && encodingOptions.EnableHardwareEncoding
      && encodingOptions.EnableCudaShaderEncoder)
  {
      // h264_cuda only does H.264; never send HEVC/AV1 to the missing NVENC
      return string.Equals(hwEncoder, "h264", StringComparison.OrdinalIgnoreCase)
             && _mediaEncoder.SupportsEncoder("h264_cuda") ? "h264_cuda" : defaultEncoder;
  }
  ```

### 3. Keep the pipeline on the GPU

`EncodingHelper.cs` decides in three places via `Contains("nvenc")` whether the encoder receives CUDA
frames. Without a change `h264_cuda` is treated as a software encoder: it still works (the encoder
also accepts system memory frames), but every frame makes the round trip GPU → CPU → GPU.

```csharp
private static bool IsNvidiaCudaEncoder(string enc)
    => enc.Contains("nvenc", StringComparison.OrdinalIgnoreCase)
       || enc.Equals("h264_cuda", StringComparison.OrdinalIgnoreCase);
```

to be used in

- `GetInputVideoHwaccelArgs` (~1156, `isNvencEncoder`): CUDA device and `-filter_hw_device`,
- `GetNvidiaVidFilterChain` (~4056, `isSwEncoder`),
- `GetNvidiaVidFiltersPrefered` (~4085, `isNvencEncoder` → `isCuInCuOut`): otherwise
  `hwdownload,format=yuv420p` is appended (4170–4178) and the CUDA subtitle overlay is disabled.

The decoder side (`-hwaccel cuda -hwaccel_output_format cuda`, `GetNvdecVidDecoder`,
`GetHwaccelType`) depends on `HardwareAccelerationType.nvenc`, not on the encoder name, and needs no
change. The filter chain then ends with `scale_cuda=...:format=yuv420p` or
`tonemap_cuda=...:format=yuv420p`, both of which `h264_cuda` takes directly as CUDA frames.

## Recommended additions

- **HEVC / AV1:** with the option enabled, HEVC / AV1 requests would end up at libx265 / libsvtav1 on
  the CPU. Better treat HEVC / AV1 encoding as disabled when `EnableCudaShaderEncoder` is set
  (`ShiftVideoCodecsIfNeeded`, 7667–7698, and the HEVC / AV1 SDR entries in
  `Jellyfin.Api/Helpers/DynamicHlsHelper.cs`, 236–250).
- **Level:** optionally add `h264_cuda` to the NVENC branch without `-level` (2362–2368). Not
  required, the encoder raises a level that is too low.

## Web interface

`jellyfin-web/src/apps/dashboard/routes/playback/transcoding.tsx`, group "Hardware encoding options"
(333–375): a checkbox that is only shown for `hardwareAccelType === 'nvenc'`:

```tsx
{hardwareAccelType === 'nvenc' && (
    <FormControlLabel
        control={<Checkbox name='EnableCudaShaderEncoder'
                           checked={config.EnableCudaShaderEncoder}
                           onChange={onCheckboxChange} />}
        label={globalize.translate('EnableCudaShaderEncoder')}
    />
)}
```

`onCheckboxChange` (75–80) handles any field by name. The `EncodingOptions` type comes from
`@jellyfin/sdk` (regenerate or extend locally). Strings go to `src/strings/en-us.json` (next to
`EnableEnhancedNvdecDecoder`), e.g. "Use CUDA shader encoder for H.264 (GPUs without NVENC, e.g.
GT 1030)".

## Alternative: a separate HardwareAccelerationType

A new type (e.g. `cuda = 8`) would be far more invasive: every `HardwareAccelerationType.nvenc` in
`EncodingHelper.cs` (225, 1147, 4049, 6338, 6596, 6778, 6918) and `MediaEncoder.cs:856`, several
places in the web client and a regeneration of OpenAPI / SDK, duplicating the NVDEC logic. The
checkbox above is the smaller change.

## jellyfin-ffmpeg

`ffmpeg/patches/0200-add-h264-cuda-encoder.patch` is made against jellyfin-ffmpeg **after** all of
Jellyfin's patches:

```sh
cp ffmpeg/patches/0200-add-h264-cuda-encoder.patch <jellyfin-ffmpeg>/debian/patches/
echo 0200-add-h264-cuda-encoder.patch >> <jellyfin-ffmpeg>/debian/patches/series
```

No new build dependencies: the encoder uses the same switches as `scale_cuda`
(`--enable-ffnvcodec` and `--enable-cuda-llvm`), which Jellyfin's builds already set.
