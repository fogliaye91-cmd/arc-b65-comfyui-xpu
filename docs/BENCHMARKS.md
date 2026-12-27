# Benchmarks (Intel Arc Pro B65 32 GB / Linux)

## Environment

- **GPU**: 2× Intel Arc Pro B65 (`0xE222`, `bmg-g21`, 32656 MiB, EU 160, driver `1.18.40734+8`, 200 W)
- **Host**: Linux `7.2.6`, 32 cores, 123 GiB RAM
- **Stack**: ComfyUI `0.47.4`, Python `3.14.4`, PyTorch `2.15.0.dev20261005+xpu`, oneAPI `2026.2.0`
- **Kernel build**: `icpx 2026.2.1`, oneDNN `3.11.2`, `OMNI_XPU_OCLOC_DEVICE=bmg-g21` (wheel `6.0 MB`, build time `8m10s`)
- **Mode**: Resident VRAM (server restarted before each modality; Run 1 = cold, Run 2 = warm with new seed; metric = server-side `exec_s`)

## Operator Microbenchmarks (`M=4096, g=256`)

| Operator | Baseline | Stage 2 (`bmg-g21`) |
|---|---|---|
| `quantize_int8_convrot_fused` (`K=5376`) | not present | **`0.695 ms`** |
| `quantize_int8_convrot_fused` (`K=14336`) | not present | **`1.586 ms`** |
| `quantize_int8_convrot_silu_mul_split` (`gate_second`) | not present | **enabled** |
| `rms_norm_mod_convrot_quant` | not present | **enabled** |
| `scripts/test_sdpa_tiny_kv.py` | `0/50` NaN | `0/50` NaN |

## Speed Tier (`exec_s`, cold / warm)

| Workload | Baseline (card0) | Stage 1 (`LOOKAHEAD=8`, card1) | Stage 1 (`LOOKAHEAD=0`, card0) | Stage 2 (`PIN=1`, card0) | Stage 2 (`PIN=0`, card1) |
|---|---|---|---|---|---|
| **Image** Qwen-Image 2.1 Turbo INT8 (`1344×768`, 8 steps) | `36.56 s` / `5.41 s` | `37.06 s` / `5.46 s` | `31.89 s` / **`5.39 s`** | **`29.54 s`** / `5.51 s` | **`29.02 s`** / `5.51 s` |
| **Music** YuE2 3B INT8 (`30 s`, 16 steps) | `69.64 s` / `2.14 s` | `72.09 s` / `2.29 s` | `66.75 s` / `2.05 s` | **`53.56 s`** / `2.04 s` | `55.19 s` / **`1.83 s`** |
| **Video** MiniMax H3 FL2VA INT8 (`864×480`, 65f, 6 steps) | `112.88 s` / `38.53 s` | `117.95 s` / `42.54 s` | `106.47 s` / `40.86 s` | `108.51 s` / `39.95 s` | `UR_OUT_OF_RESOURCES` |

### Video DiT Step Breakdown (Warm, card0)

| Stage | Total Warm | 6-Step Sampler | Step Rate |
|---|---|---|---|
| Baseline | `38.53 s` | `20 s` | `3.41 s/it` |
| Stage 1 (`LOOKAHEAD=0`) | `40.86 s` | `20 s` | `3.43 s/it` |
| **Stage 2 (`bmg-g21`)** | `39.95 s` | **`19 s`** | **`3.29 s/it` (−3.5%)** |

## Quality Tier (`exec_s`, cold / warm)

| Workload | Baseline (card0) | Stage 2 (`PIN=1`, card1) | Rate Comparison |
|---|---|---|---|
| **Image** Qwen-Image 2.1 INT8 (`1536×1024`, 25 steps) | `47.47 s` / `24.87 s` | **`46.97 s`** / **`24.25 s`** | `1.09` → **`1.12 it/s` (+2.8%)** |
| **Music** YuE2 3B INT8 (`60 s` cap, 32 steps) | `101.88 s` / `6.45 s` (`60.00 s`) | `68.97 s` / `4.72 s` (`44.96 s`)* | `24.07` → **`31.09 token/s` (+29.2%)** |
| **Video** MiniMax H3 FL2VA INT8 (`864×480`, 124f, 16 steps) | `219.58 s` / `165.35 s` | `280.97 s` / `165.71 s` | `8.36` vs `8.39 s/it` |

> \* In Stage 2, autoregressive `YuE2GenerateMusic` ended at `1135 tokens` (`44.96 s`) vs. baseline `1500 tokens` (`60.00 s`). Throughput (`token/s`) is the comparable metric.

## Applied Tuning Decisions

- `OMNIXPU_INTERRUPT_LOOKAHEAD=0` (best async throughput)
- `OMNIXPU_PIN_MEMORY=1` (stable H3 video decode, 6/6 pass)
- `OMNIXPU_BLOCK_FUSED=0` / `OMNIXPU_ADALN_FUSED=0` (deterministic outputs)
