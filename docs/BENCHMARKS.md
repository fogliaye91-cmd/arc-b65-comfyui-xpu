# 实测数据记录（Intel Arc Pro B65 32 GB / Linux）

> 本文件用于记录基线 vs 阶段 1（纯 Python overlay + 环境变量）vs 阶段 2（重编 `bmg-g21` 内核）的 A/B 对比数据。

## 测试环境

- **GPU**: 2× Intel Arc Pro B65 (`0xE222`, `bmg-g21`, 32656 MiB, EU 160, 驱动 `1.18.40734+8`)
- **Host**: Linux / 32 cores / 123 GiB RAM
- **基础栈**: ComfyUI `0.47.4` / Python `3.14.4` / PyTorch `2.15.0.dev20261005+xpu` / oneAPI `2026.2.0`
- **功耗墙**: 单卡 `200W`

## 探针检查

| 检查项 | 结果 | 备注 |
|---|---|---|
| `scripts/test_sdpa_tiny_kv.py` (`torch 2.15` 短 KV 长 Q NaN 复现) | 待测 | `kv=16, q=5248/8192` |
| `OMNI_XPU_NA3D_SKU=bmg` (`na3d` 解锁) | 待测 | LTX 2.4 video VAE |
| `OMNIXPU_PIN_MEMORY=1`（常驻显存档换模型） | 待测 | 对比上游假 host-register |
| `phase-9 gate_second` (`music3_glu_fused`) | 待测（需阶段 2 重编） | Music 3 INT8 |

## 端到端工作流对比

| 工作流 | 模式（常驻/DynVRAM） | 基线（现网） | 阶段 1（Overlay+Env） | 阶段 2（+新内核） | 变化 / 备注 |
|---|---|---|---|---|---|
| MiniMax H3 480p I2V (6 步，新 prompt) | 待填 | — | — | — | |
| MiniMax H3-Image (6 步，新 prompt) | 待填 | — | — | — | |
| Qwen-Image 2.1 (25 步，720p / 2048²) | 待填 | — | — | — | |
| Krea-2 Turbo INT8 (8 步，1024²) | 待填 | — | — | — | |
| Music 3 INT8 (新歌 / 新 seed) | 待填 | — | — | — | |
| ACE Music V1 Flash (60s / 210s) | 待填 | — | — | — | 重点确认是否还有 0.0 dB / NaN |
| LTX 2.4 Video VAE | 待填 | — | — | — | 重点看 `OMNI_XPU_NA3D_SKU=bmg` |
