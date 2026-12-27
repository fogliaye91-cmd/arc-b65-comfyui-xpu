<div align="center">

# arc-b65-comfyui-xpu

**A tuned ComfyUI optimization recipe for Intel Arc Pro B65 (`0xE222` / `bmg-g21` / Linux).**

**English** · [简体中文](README.zh-CN.md)

</div>

---

This repository combines the best XPU optimizations from [`igerry/comfyui-b70-xpu`](https://github.com/igerry/comfyui-b70-xpu/) and the [`IntelGpu-ComfyUI-Collection`](https://allanmeng.github.io/IntelGpu-ComfyUI-Collection/intel-comfyui-guide/) (`20261227`) guide, adapted specifically for **dual Intel Arc Pro B65 (32 GB, `0xE222`, Battlemage G21 / `bmg-g21`)** running Linux, Python 3.14, PyTorch `2.15.0.dev+xpu`, and oneAPI `2026.2`.

Everything ships as reproducible patches, a drop-in Python overlay, a unified env file, health/stack checks, and real A/B benchmark scripts — with safe backup and rollback built in.

## Verified Highlights (Intel Arc Pro B65, 200 W)

Tested side-by-side on real workloads (cold start + warm rerun, server-side `exec_s`). Full tables and caveats: **[docs/BENCHMARKS.md](docs/BENCHMARKS.md)**.

| Workload | Baseline | Tuned Stage 2 (`bmg-g21` kernel) | Measured Gain |
|---|---|---|---|
| **ConvRot fused quant** (`M=4096, K=14336`) | *missing op* | **`1.586 ms`** | vs. Intel stock B70 `4.19 ms` |
| **ConvRot fused quant** (`M=4096, K=5376`) | *missing op* | **`0.695 ms`** | vs. Intel stock B70 `1.21 ms` |
| **Image (speed)** Qwen-Image 2.1 Turbo INT8 (`1344×768`, 8 steps) | `36.56 s` cold / `5.41 s` warm | **`29.54 s`** cold / `5.51 s` warm | **−19.2%** cold start |
| **Image (quality)** Qwen-Image 2.1 INT8 (`1536×1024`, 25 steps) | `1.09 it/s` (`24.87 s` warm) | **`1.12 it/s`** (`24.25 s` warm) | **+2.8%** step rate |
| **Music (speed)** YuE2 3B INT8 (`30s`, 16 steps) | `69.64 s` cold / `2.14 s` warm | **`53.56 s`** cold / **`1.83 s`** warm | **−23.1%** cold start |
| **Music (quality)** YuE2 3B INT8 (`60s` cap, 32 steps) | `24.07 token/s` | **`31.09 token/s`** | **+29.2%** AR throughput* |
| **Video (speed)** MiniMax H3 FL2VA INT8 (`864×480`, 65f, 6 steps) | `3.41 s/it` | **`3.29 s/it`** | **−3.5%** DiT step time |
| **Video (quality)** MiniMax H3 FL2VA INT8 (`864×480`, 124f, 16 steps) | `8.36 s/it` | `8.39 s/it` | On par (no regression) |

> \* Because the new ConvRot kernel produces minor 1-LSB quantization differences, `YuE2GenerateMusic` stopped naturally at `1135 tokens` (`44.96 s`) vs. baseline `1500 tokens` (`60.00 s`). Throughput (`token/s`) is the apples-to-apples metric. Always wire `EmptyYuE2LatentAudio.seconds` to `YuE2GenerateMusic`'s `FLOAT` output instead of hardcoding duration.

## What's Inside

| Source | Integrated Optimizations |
|---|---|
| [`igerry/comfyui-b70-xpu`](https://github.com/igerry/comfyui-b70-xpu/) (`0.2.0-b1`) | **Python `fixes/`**: `xpu_sdpa_tiny_kv`, `xpu_pinned_memory` (real host pinning replacing fake registration), `music3_window_batch`, `music3_rope_dense`, `music3_glu_fused` (with DynamicVRAM `CastBiasWeightContext`), `xpu_interrupt_lookahead`, `xpu_int8_compute`, plus opt-in `h3_adaln_fused` / `h3_block_fused` (default **OFF** for determinism); **adapters**: cached hot-path queries in `attention.py`, generalized non-contiguous RMSNorm views in `norm.py` (fixes H3 VideoVAE fallbacks), hit/fallback stats in `diagnostics.py`; **kernel**: vectorized single-pass ConvRot butterfly, 3-D `int8_linear` flattening, lazy rescale, RoPE subgroup, phase-9 `gate_second`, `sycl-tla` FMHA patch; **benchmarks**: `benchmarks/` suite |
| [`IntelGpu-ComfyUI-Collection`](https://allanmeng.github.io/IntelGpu-ComfyUI-Collection/intel-comfyui-guide/) (`20261227`) | `OMNI_XPU_NA3D_SKU=bmg` (unlocks `na3d` for LTX 2.4 video VAE), `(2, 16)` forward-compat torch whitelist, full-stack alignment validator `scripts/check_stack.py`, optional `comfy-mono-decode-xpu` helper (for Qwen3.5-9B W4A8 decode only), `sol-attn` `dense_blocks` pitfall notes |
| **Arc Pro B65 tuning** | `csrc/bmg_device_policy.h` (`kArcProB65 = 0xE222` + `OMNI_XPU_B65_AS=b70` without `forced`), `csrc/kitchen_na3d.cpp` (`OMNI_XPU_NA3D_SKU`), `_version.py` (`2.15`, `2.16`), `setup.py` (Linux C++20 for torch ≥ 2.14), explicit **`OMNI_XPU_OCLOC_DEVICE=bmg-g21`** target, and empirically tuned defaults (`OMNIXPU_INTERRUPT_LOOKAHEAD=0`, `OMNIXPU_PIN_MEMORY=1`) |

## Repository Layout

```text
env/b65-xpu.env                         # Unified runtime env file (systemd EnvironmentFile / shell source)
overlays/ComfyUI-OmniXPU/               # Merged pure-Python overlay (fixes + __init__ + attention/norm + diagnostics)
patches/omni_xpu_kernel/
  0001-b65-device-and-torch215-216.patch # B65 + na3d + torch 2.15/2.16 patch (applies cleanly on b70-xpu kernel tree)
  b70-vs-intel-0.2.0-b3.diff            # Reference delta vs. Intel 0.2.0-b3
patches/sycl-tla/sycl-tla-fmha-b70.patch # FMHA patch applied by build_kernel_b65.sh to pinned intel/sycl-tla
patches/providers/
  comfy-kitchen-0.2.44-xpu.patch        # Ready for future ComfyUI 0.49/0.50 upgrades (sol_attn / gated_delta guards)
  comfy-aimdo-0.6.2-xpu.patch           # Ready for future ComfyUI 0.49/0.50 upgrades (vbar-writeback commits)
scripts/
  check_stack.py                        # Full-stack validator (XPU / pyzes / libdnnl / supports_* / gate_second / providers)
  apply_overlay.sh                      # Safe overlay installer with --dry-run, auto-backup & --rollback
  build_kernel_b65.sh                   # Isolated bmg-g21 omni_xpu_kernel wheel builder
  bench_b65.py                          # 3-modality benchmark runner (speed & quality tiers)
  run_ab_suite.sh                       # Cold + warm A/B suite runner per GPU/port
  test_sdpa_tiny_kv.py                  # Standalone short-KV / long-Q bf16 SDPA NaN probe
  install_optional_mono_decode.sh       # Optional Qwen3.5-9B W4A8 decode helper
systemd/comfyui-b65-test.service.example # Isolated test instance unit template (:8299)
benchmarks/                             # Scripts imported from igerry/comfyui-b70-xpu
docs/BENCHMARKS.md                      # Complete A/B measurements and notes
```

## Key Gotchas on Arc Pro B65 (Linux)

1. **Always compile for `bmg-g21`, never `bmg-g31`.** `bmg-g31` is Arc Pro B70; Arc Pro B65 is `bmg-g21`. `build_kernel_b65.sh` enforces this by default.
2. **Do NOT uninstall `pyzes` on Linux.** The Windows guide warns against `pyzes`, but on Linux it is an official `torch` dependency.
3. **Keep `OMNIXPU_INTERRUPT_LOOKAHEAD=0`.** Setting it to `8` stalled the async XPU queue and regressed H3 video warm runs by ~1.7–2.4 s on B65.
4. **Keep `OMNIXPU_PIN_MEMORY=1`.** Disabling it (`=0`) triggered `UR_RESULT_ERROR_OUT_OF_RESOURCES` during H3 `VAEDecode` on Stage 2.
5. **Keep `OMNIXPU_BLOCK_FUSED=0` and `OMNIXPU_ADALN_FUSED=0`.** Opt-in only; enabling them breaks seed determinism.
6. **Check `libdnnl.so.3` after reinstalling `omni_xpu_kernel`.**
   ```bash
   ln -sfn omni-native/libdnnl.so.3.11 <venv>/lib/libdnnl.so.3
   ln -sfn omni-native/libdnnl.so.3.11 <venv>/lib/libdnnl.so
   ```
7. **Pass `CODEBUDDY_SAFE_DELETE_ENABLED=0` for `pip` uninstall/reinstall** if your environment uses a safe-delete shim.
8. **Sparse attention (`sol-attn`) pitfall:** For 50-layer MiniMax H3, write `dense_blocks="0-2,47-49"` instead of `"0-2,-1"` (the parser treats `-1` as `1`).

## Quick Start

### 1. Stack health check
```bash
/ai/comfyui/venv/bin/python /mnt/ext/arc-b65-comfyui-xpu/scripts/check_stack.py
```

### 2. Build the `bmg-g21` kernel wheel (isolated into `dist/`)
```bash
/mnt/ext/arc-b65-comfyui-xpu/scripts/build_kernel_b65.sh --jobs 16 --oneapi-ver 2026.2 --ocloc bmg-g21
```

### 3. Apply the Python overlay (with `--dry-run` preview & automatic backup)
```bash
/mnt/ext/arc-b65-comfyui-xpu/scripts/apply_overlay.sh --dry-run
/mnt/ext/arc-b65-comfyui-xpu/scripts/apply_overlay.sh --target /ai/comfyui/ComfyUI
```

### 4. Wire the unified env file in systemd
Add a drop-in `/etc/systemd/system/comfyui.service.d/zz-b65-xpu.conf`:
```ini
[Service]
EnvironmentFile=/mnt/ext/arc-b65-comfyui-xpu/env/b65-xpu.env
```
Then reload and verify:
```bash
sudo systemctl daemon-reload && sudo systemctl restart comfyui
```

### 5. Run the 3-modality A/B benchmark (speed or quality tier)
```bash
BENCH_MODE=speed   BENCH_CARD=0 BENCH_PORT=8298 ./scripts/run_ab_suite.sh my_speed   env/b65-xpu.env
BENCH_MODE=quality BENCH_CARD=0 BENCH_PORT=8298 ./scripts/run_ab_suite.sh my_quality env/b65-xpu.env
```

## Credits

Built on top of [`intel/llm-scaler`](https://github.com/intel/llm-scaler), [`igerry/comfyui-b70-xpu`](https://github.com/igerry/comfyui-b70-xpu/), [`IntelGpu-ComfyUI-Collection`](https://allanmeng.github.io/IntelGpu-ComfyUI-Collection/intel-comfyui-guide/), [`intel/sycl-tla`](https://github.com/intel/sycl-tla), and [`xiangyuT/comfy-mono-decode-xpu`](https://github.com/xiangyuT/comfy-mono-decode-xpu).
