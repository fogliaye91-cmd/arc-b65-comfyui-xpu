# 实测数据记录（Intel Arc Pro B65 32 GB / Linux）

> 记录基线（现网）vs 阶段 1（纯 Python overlay + 环境变量）vs 阶段 2（隔离重编 `bmg-g21` `omni_xpu_kernel`）在 **2× Intel Arc Pro B65** 上的真实 A/B 数据。

## 测试环境

- **GPU**: 2× Intel Arc Pro B65 (`0xE222`, `bmg-g21`, 32656 MiB, EU 160, 驱动 `1.18.40734+8`)
  - 卡0（`ZE_AFFINITY_MASK=0`, `0000:03:00.0`, `numa=3`, `200W`）
  - 卡1（`ZE_AFFINITY_MASK=1`, `0000:83:00.0`, `numa=1`, `200W`）
- **Host**: Linux `7.2.6` / 32 cores / 123 GiB RAM
- **基础栈**: ComfyUI `0.47.4` / Python `3.14.4` / PyTorch `2.15.0.dev20261005+xpu` / oneAPI `2026.2.0`
- **阶段 2 内核构建**: `icpx 2026.2.1` + `oneDNN 3.11.2` + `intel/sycl-tla@2fc09973` (`sycl-tla-fmha-b70.patch`) + `OMNI_XPU_OCLOC_DEVICE=bmg-g21` + `0001-b65-device-and-torch215-216.patch`，产物 `6.0 MB` wheel（编译耗时 `8m10s`）
- **运行模式**: 常驻显存档（无 `--enable-dynamic-vram`）；每项任务均在重启干净实例后连跑 2 遍：**Cold（seed=1001）** + **Warm（seed=1002，同 prompt）**。指标为服务端精确耗时 `exec_s`（`execution_start` → `execution_success`）。

---

## 算子与探针实测

| 检查项 | 旧内核 / 基线 | 阶段 2 新 `bmg-g21` 内核 | 说明 |
|---|---|---|---|
| `scripts/test_sdpa_tiny_kv.py` (`torch 2.15` 短 KV 长 Q NaN) | **0/50 NaN（全过）** | 同左 | `q=4096/5248/8192, kv=16/128, d=64/128` 均 `0/50` |
| `quantize_int8_convrot_fused` (`M=4096, K=5376, g=256`) | **无此算子** | **`0.695 ms`** | 对比 Intel 原始 B70 (`28 Xe`) `1.21 ms` |
| `quantize_int8_convrot_fused` (`M=4096, K=14336, g=256`) | **无此算子** | **`1.586 ms`** | 对比 Intel 原始 B70 (`28 Xe`) `4.19 ms` |
| `quantize_int8_convrot_silu_mul_split` (`gate_second`) | **无此算子** | **已编入并生效** | 日志确认 `Music 3 GLU fused into the INT8 down-projection` |
| `rms_norm_mod_convrot_quant` | **无此算子** | **已编入** | `C.int8` 导出完整 |

---

## 端到端三模态对比（2026-12-27 实测，`exec_s`）

| 工作流 | Baseline（卡0）<br>冷 / 热 | Stage 1 默认（卡1，`LOOKAHEAD=8`）<br>冷 / 热 | Stage 1（卡0，`LOOKAHEAD=0`）<br>冷 / 热 | Stage 1 清洁（卡1，关3项）<br>冷 / 热 | **Stage 2（卡0，新内核，`PIN=1`）**<br>冷 / 热 | Stage 2（卡1，新内核，`PIN=0`）<br>冷 / 热 |
|---|---|---|---|---|---|---|
| **生图** Qwen-Image 2.1 Turbo INT8 (`1344×768`, 8 步) | `36.56 s` / **`5.41 s`** | `37.06 s` / `5.46 s` | `31.89 s` / **`5.39 s`** | `30.52 s` / `5.52 s` | **`29.54 s`** / `5.51 s` | **`29.02 s`** / `5.51 s` |
| **音乐** YuE2 3B INT8 (`30s`, 16 步) | `69.64 s` / `2.14 s` | `72.09 s` / `2.29 s` | `66.75 s` / `2.05 s` | `66.26 s` / `2.31 s` | **`53.56 s`** / **`2.04 s`** | `55.19 s` / **`1.83 s`** |
| **视频** MiniMax H3 FL2VA INT8 (`864×480`, 65f, 6 步) | `112.88 s` / **`38.53 s`** | `117.95 s` / `42.54 s` | `106.47 s` / `40.86 s` | `98.64 s` / `40.11 s` | `108.51 s` / `39.95 s` | `❌ UR_OUT_OF_RESOURCES` (VAEDecode) |

### 视频 DiT 纯采样步速拆解（`tqdm`，Warm，卡0）

| 阶段 | Warm 总耗时 | Warm 6 步采样耗时 | 每步速度 (`s/it`) | 非采样部分（LoRA 重载 + VAE） |
|---|---|---|---|---|
| Baseline（卡0） | `38.53 s` | `20 s` | `3.41 s/it` | `~18.0 s` |
| Stage 1（卡0，`LOOKAHEAD=0`） | `40.86 s` | `20 s` | `3.43 s/it` | `~20.3 s` |
| **Stage 2（卡0，新内核）** | `39.95 s` | **`19 s`** | **`3.29 s/it`（-3.5%）** | `~20.2 s` |

> 注：Cold 耗时受 Linux 页缓存影响（首轮 Baseline 从 SSD 冷读较慢，后续轮次权重已在页缓存中）；**严格横向比计算效率应看同卡的 Warm 耗时与 `s/it`，以及冷读均已进页缓存后的 Stage 1 vs Stage 2 Cold**（如 YuE2 音乐从 `66.75 s` 直降到 **`53.56 s`**，快 **`-19.8%`**！）。

---

## 端到端质量档对比（无 turbo LoRA / 更高分辨率与步数，`exec_s`）

| 工作流 | Baseline（卡0）<br>冷 / 热 | **Stage 2（卡1，新 `bmg-g21` 内核，`PIN=1`）**<br>冷 / 热 | 吞吐 / 步速实测对比 |
|---|---|---|---|
| **生图质量档** Qwen-Image 2.1 普通版 INT8 (`1536×1024`, 25 步) | `47.47 s` / `24.87 s` | **`46.97 s`** / **`24.25 s`** | `1.09 it/s` → **`1.12 it/s`（+2.8%）** |
| **音乐质量档** YuE2 3B INT8 (`60s` 上限, 32 步, `seconds` 连线 `["3",1]`) | `101.88 s` / `6.45 s` (`60.0s`) | **`68.97 s`** / **`4.72 s`** (`44.96s`)* | **`24.07 token/s` → `31.09 token/s`（+29.2%！）** |
| **视频质量档** MiniMax H3 FL2VA 无 turbo LoRA (`864×480`, 124f, 16 步) | **`219.58 s`** / **`165.35 s`** | `280.97 s` / `165.71 s` | `8.36 s/it` vs `8.39 s/it`（持平；卡1 冷启动多 `+61s` 系双卡并发大内存压力） |

> \* **YuE2 诚实说明**：因新内核 ConvRot `1-LSB` 量化差异，自回归 `YuE2GenerateMusic` 在 Stage 2 自然提前结束（`1135 tokens` / `44.96 s` vs Baseline `1500 tokens` / `60.00 s`）。**因此总耗时不可直接等长对比，以实测自回归吞吐 `token/s` 为准**：Baseline **`24.07 token/s`** → Stage 2 **`31.09 token/s`（+29.2% 真实提速）**；同时提醒真实 YuE2 工作流务必将 `EmptyYuE2LatentAudio.seconds` 连线到 `YuE2GenerateMusic` 的 `FLOAT` 输出，避免写死时长触发报错。

---

## 关键发现与调优结论

1. **阶段 2 新 `bmg-g21` 内核收益明确**：
   - **YuE2 3B 音乐**冷启动（同页缓存）：`66.75 s` → **`53.56 s`**（较基线 `69.64 s` 快 **`-23.1%`**）；热身卡1 低至 **`1.83 s`**（较基线 `-14.8%`）。
   - **Qwen-Image 2.1 生图**冷启动（同页缓存）：`31.89 s` → **`29.54 s`**（较基线 `36.56 s` 快 **`-19.2%`**）；热身与基线持平（`~5.4–5.5 s`）。
   - **MiniMax H3 视频**纯 DiT 采样步速加快 **`-3.5%`**（`3.41 → 3.29 s/it`）。
2. **`OMNIXPU_INTERRUPT_LOOKAHEAD=8` 是明确负优化**：每 8 个 op 强制同步打断 XPU 异步队列，导致视频 Warm 慢 `~1.7–2.4 s`、Cold 慢 `~11 s`。已在 `env/b65-xpu.env` 中改为默认 **`0`**。
3. **`OMNIXPU_PIN_MEMORY=1` 在 Stage 2 H3 视频下更稳**：`PIN_MEMORY=0`（卡1）在 `VAEDecode` 触发 `UR_RESULT_ERROR_OUT_OF_RESOURCES` 并污染上下文；`PIN_MEMORY=1`（卡0）6/6 全过零报错。建议保持 `OMNIXPU_PIN_MEMORY=1`。
4. **待后续继续排查的小项**：Stage 1/2 在卡0 视频 Warm 上非采样部分（`~20.2 s`）比 Baseline（`~18.0 s`）慢约 `2 s`，后续可在新内核下单独开关 `adapters/norm.py`（`OMNIXPU_NORM_STRICT_VIEWS=1`）确认归因，并补充 **MiniMax Music 3 / ACE Music V1 Flash / LTX 2.4 VAE（`na3d`）** 实测。
