# Benchmarks (Intel Arc Pro B65 32 GB / Linux)

<p align="center">
  <img src="../assets/b65-performance.svg" alt="Intel Arc Pro B65 ComfyUI Measured Performance (200 W)" width="860">
</p>

## Environment

- **GPU**: Intel Arc Pro B65 (`0xE222`, `bmg-g21`, 32656 MiB, EU 160, driver `1.18.40734+8`, 200 W)
- **Host**: Linux `7.2.6`, 32 cores, 123 GiB RAM
- **Stack**: ComfyUI `0.47.4`, Python `3.14.4`, PyTorch `2.15.0.dev20261005+xpu`, oneAPI `2026.2.0`
- **Kernel build**: `icpx 2026.2.1`, oneDNN `3.11.2`, `OMNI_XPU_OCLOC_DEVICE=bmg-g21` (wheel `6.0 MB`, build time `8m10s`)
- **Mode**: Resident VRAM (server restarted before each modality; Run 1 = cold, Run 2 = warm with new seed; metric = server-side `exec_s`)

## Speed Tier

| Workload | Cold (`exec_s`) | Warm (`exec_s`) | Sampler Rate |
|---|---|---|---|
| **Image** Qwen-Image 2.1 Turbo INT8 (`1344×768`, 8 steps) | `29.54 s` | `5.51 s` | — |
| **Music** YuE2 3B INT8 (`30 s`, 16 steps) | `53.56 s` | `2.04 s` | — |
| **Video** MiniMax H3 FL2VA INT8 (`864×480`, 65f, 6 steps) | `108.51 s` | `39.95 s` | `3.29 s/it` (`19 s` sampler) |

## Quality Tier

| Workload | Cold (`exec_s`) | Warm (`exec_s`) | Rate |
|---|---|---|---|
| **Image** Qwen-Image 2.1 INT8 (`1536×1024`, 25 steps) | `46.97 s` | `24.25 s` | `1.12 it/s` |
| **Music** YuE2 3B INT8 (`45 s` actual / `60 s` cap, 32 steps) | `68.97 s` | `4.72 s` | `31.09 token/s` · `8.08 it/s` |
| **Video** MiniMax H3 FL2VA INT8 (`864×480`, 124f, 16 steps) | `280.97 s` | `165.71 s` | `8.39 s/it` (`134 s` sampler) |

## Operator Microbenchmarks (`M=4096, g=256`)

| Operator | Result |
|---|---|
| `quantize_int8_convrot_fused` (`K=5376`) | `0.695 ms` |
| `quantize_int8_convrot_fused` (`K=14336`) | `1.586 ms` |
| `quantize_int8_convrot_silu_mul_split` (`gate_second`) | enabled |
| `rms_norm_mod_convrot_quant` | enabled |
| `scripts/test_sdpa_tiny_kv.py` | `0/50` NaN |
