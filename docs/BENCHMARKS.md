# Benchmarks (Intel Arc Pro B65 32 GB / Linux)

<p align="center">
  <img src="../assets/b65-performance.svg" alt="Intel Arc Pro B65 ComfyUI Generation Time (200 W)" width="880">
</p>

## Environment

- **GPU**: Intel Arc Pro B65 (`0xE222`, `bmg-g21`, 32656 MiB, EU 160, driver `1.18.40734+8`, 200 W)
- **Host**: Linux `7.2.6`, 32 cores, 123 GiB RAM
- **Stack**: ComfyUI `0.47.4`, Python `3.14.4`, PyTorch `2.15.0.dev20261005+xpu`, oneAPI `2026.2.0`
- **Kernel build**: `icpx 2026.2.1`, oneDNN `3.11.2`, `OMNI_XPU_OCLOC_DEVICE=bmg-g21` (wheel `6.0 MB`, build time `8m10s`)
- **Mode**: Resident VRAM (server-side `exec_s`). For YuE2 warm runs, `YuE2GenerateABC`, `YuE2GenerateMusic`, and `KSampler` all use fresh seeds (only the checkpoint loader is cached).

## Speed Tier

| Output | Workload | Cold (`exec_s`) | Warm (`exec_s`) | Sampler Rate |
|---|---|---|---|---|
| **1 image** | Qwen-Image 2.1 Turbo INT8 (`1344×768`, 8 steps) | `29.5 s` | `5.5 s` | — |
| **30 s song** | YuE2 3B INT8 (16 steps, full fresh AR) | `52.1 s` | `44.3 s` | — |
| **2.7 s video+audio** | MiniMax H3 FL2VA INT8 (`864×480`, 65f @ 24fps, 6 steps) | `108.5 s` | `39.9 s` | `3.29 s/it` (`19 s` sampler) |

## Quality Tier

| Output | Workload | Cold (`exec_s`) | Warm (`exec_s`) | Rate |
|---|---|---|---|---|
| **1 HD image** | Qwen-Image 2.1 INT8 (`1536×1024`, 25 steps) | `47.0 s` | `24.2 s` | `1.12 it/s` |
| **60 s song** | YuE2 3B INT8 (32 steps, full fresh AR) | — | `78.0 s` | `~1.3× RT` |
| **5.2 s video+audio** | MiniMax H3 FL2VA INT8 (`864×480`, 124f @ 24fps, 16 steps, W4A8 TE + INT8 VAE) | `193.4 s` | `157.8 s` | `8.15 s/it` (`130 s` sampler) |

## H3 Component Measurements (`864×480`, 124f, 16 steps)

| Component | Size | Key Measurement | Visual Note |
|---|---|---|---|
| Video VAE `minimax_h3_video_vae_int8_convrot` | `2.81 GB` | Decode `17.6 s` · peak `27,579 MiB` | PSNR `46.28 dB` (visually identical to `fp16`) |
| 32B TE `qwen3vl_32b_minimax_h3-w4a8_convrot` (XPU) | `14.97 GB` | Cold encode `8.0 s` · cold total `193.4 s` · peak `~23.6 GB` | PSNR `25.12 dB` (clean frames, composition shifts vs. 8-bit) |

## Operator Microbenchmarks (`M=4096, g=256`)

| Operator | Result |
|---|---|
| `quantize_int8_convrot_fused` (`K=5376`) | `0.695 ms` |
| `quantize_int8_convrot_fused` (`K=14336`) | `1.586 ms` |
| `quantize_int8_convrot_silu_mul_split` (`gate_second`) | enabled |
| `rms_norm_mod_convrot_quant` | enabled |
| `scripts/test_sdpa_tiny_kv.py` | `0/50` NaN |
