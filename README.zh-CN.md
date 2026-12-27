<div align="center">

# arc-b65-comfyui-xpu

**针对 Intel Arc Pro B65（`0xE222` / `bmg-g21` / Linux）优化的 ComfyUI 配方。**

[English](README.md) · **简体中文**

</div>

---

本仓库整合了 [`igerry/comfyui-b70-xpu`](https://github.com/igerry/comfyui-b70-xpu/) 与 [`IntelGpu-ComfyUI-Collection`](https://allanmeng.github.io/IntelGpu-ComfyUI-Collection/intel-comfyui-guide/)（`20261227` 版指南）两套上游方案的优点，并专门针对 **双 Intel Arc Pro B65（32 GB，`0xE222`，Battlemage G21 / `bmg-g21`，Linux，Python 3.14，`torch 2.15.0.dev+xpu`，oneAPI `2026.2`）** 完成了适配、实测调优与现网落地。

提供可复现的内核补丁、纯 Python overlay、统一环境变量文件、全栈体检脚本与冷/热 A/B 压测脚本，支持安全备份与一键回滚。

## 实测亮点（Intel Arc Pro B65，200 W）

基于真实工作流冷启动 + 热身换种子对比（服务端精确耗时 `exec_s`）。完整数据与说明见 **[docs/BENCHMARKS.md](docs/BENCHMARKS.md)**。

| 工作流 | 基线（现网旧版） | 阶段 2 新配方（`bmg-g21` 内核） | 实测变化 |
|---|---|---|---|
| **ConvRot 融合量化微基准**（`M=4096, K=14336`） | *无此算子* | **`1.586 ms`** | 对比 Intel 原始 B70 `4.19 ms` |
| **ConvRot 融合量化微基准**（`M=4096, K=5376`） | *无此算子* | **`0.695 ms`** | 对比 Intel 原始 B70 `1.21 ms` |
| **生图（速度档）** Qwen-Image 2.1 Turbo INT8（`1344×768`, 8 步） | 冷 `36.56 s` / 热 `5.41 s` | 冷 **`29.54 s`** / 热 `5.51 s` | 冷启动 **−19.2%** |
| **生图（质量档）** Qwen-Image 2.1 普通版 INT8（`1536×1024`, 25 步） | `1.09 it/s`（热 `24.87 s`） | **`1.12 it/s`**（热 `24.25 s`） | 步速 **+2.8%** |
| **音乐（速度档）** YuE2 3B INT8（`30s`, 16 步） | 冷 `69.64 s` / 热 `2.14 s` | 冷 **`53.56 s`** / 热 **`1.83 s`** | 冷启动 **−23.1%** |
| **音乐（质量档）** YuE2 3B INT8（`60s` 上限, 32 步） | `24.07 token/s` | **`31.09 token/s`** | 自回归吞吐 **+29.2%*** |
| **视频（速度档）** MiniMax H3 FL2VA INT8（`864×480`, 65f, 6 步） | `3.41 s/it` | **`3.29 s/it`** | DiT 步速 **−3.5%** |
| **视频（质量档）** MiniMax H3 FL2VA INT8（`864×480`, 124f, 16 步） | `8.36 s/it` | `8.39 s/it` | 持平无回归 |

> \* 因新内核 ConvRot 存在 `1-LSB` 量化差异，`YuE2GenerateMusic` 在 Stage 2 自然提前结束于 `1135 tokens`（`44.96 s`），基线为 `1500 tokens`（`60.00 s`）。**严格横向对比以自回归吞吐 `token/s` 为准**。真实 YuE2 工作流务必将 `EmptyYuE2LatentAudio.seconds` 连线到 `YuE2GenerateMusic` 的 `FLOAT` 输出，不要写死时长。

## 配方整合内容

| 来源 | 纳入本配方的优化项 |
|---|---|
| [`igerry/comfyui-b70-xpu`](https://github.com/igerry/comfyui-b70-xpu/) (`0.2.0-b1`) | **纯 Python `fixes/`**：`xpu_sdpa_tiny_kv`、`xpu_pinned_memory`（真 host 锁页内存，替换上游假注册）、`music3_window_batch`、`music3_rope_dense`、`music3_glu_fused`（含 DynamicVRAM `CastBiasWeightContext` 修复）、`xpu_interrupt_lookahead`、`xpu_int8_compute`，以及默认关闭保可复现的 `h3_adaln_fused` / `h3_block_fused`；**adapters**：`attention.py` 热路径缓存、`norm.py` 泛化非连续 RMSNorm 视图（修 H3 VideoVAE 回退）、`diagnostics.py` 命中/回退计数；**内核**：向量化单遍 ConvRot 蝴蝶、3-D `int8_linear` 展平、lazy rescale、RoPE subgroup、phase-9 `gate_second`、`sycl-tla` FMHA 补丁；**压测脚本**：`benchmarks/` |
| [`IntelGpu-ComfyUI-Collection`](https://allanmeng.github.io/IntelGpu-ComfyUI-Collection/intel-comfyui-guide/) (`20261227`) | `OMNI_XPU_NA3D_SKU=bmg`（解锁 LTX 2.4 VAE `na3d`）、`attention.py` 白名单补 `(2, 16)` 前向兼容、全栈对齐体检脚本 `scripts/check_stack.py`、可选 `comfy-mono-decode-xpu` 安装脚本（仅加速 Qwen3.5-9B W4A8 decode）、稀疏注意力 `sol-attn` 防坑提示 |
| **Arc Pro B65 专属适配** | `csrc/bmg_device_policy.h`（`kArcProB65 = 0xE222` + `OMNI_XPU_B65_AS=b70`，不置 `forced`）、`csrc/kitchen_na3d.cpp`（`OMNI_XPU_NA3D_SKU`）、`_version.py`（`"2.15"`, `"2.16"`）、`setup.py`（Linux `torch >= 2.14` 自动 C++20）、显式目标 **`OMNI_XPU_OCLOC_DEVICE=bmg-g21`**，以及实测调优默认开关（`OMNIXPU_INTERRUPT_LOOKAHEAD=0`、`OMNIXPU_PIN_MEMORY=1`） |

## 目录结构

```text
env/b65-xpu.env                         # 统一运行环境变量（systemd EnvironmentFile / source）
overlays/ComfyUI-OmniXPU/               # 合并后的纯 Python overlay（fixes + __init__ + attention/norm + diagnostics）
patches/omni_xpu_kernel/
  0001-b65-device-and-torch215-216.patch # B65 + na3d + torch 2.15/2.16 补丁（可直接打到 b70-xpu 内核树）
  b70-vs-intel-0.2.0-b3.diff            # 参考：b70-xpu 相对 Intel 0.2.0-b3 的完整 kernel diff
patches/sycl-tla/sycl-tla-fmha-b70.patch # build_kernel_b65.sh 自动应用到 intel/sycl-tla 的 FMHA 补丁
patches/providers/
  comfy-kitchen-0.2.44-xpu.patch        # 后续升级 ComfyUI 0.49/0.50 备用（含 sol_attn / gated_delta 守卫）
  comfy-aimdo-0.6.2-xpu.patch           # 后续升级 ComfyUI 0.49/0.50 备用（含 vbar-writeback 提交）
scripts/
  check_stack.py                        # 全栈体检（XPU / pyzes / libdnnl / supports_* / gate_second / provider 对齐）
  apply_overlay.sh                      # 安全应用/回滚纯 Python overlay（--dry-run、自动备份、--rollback）
  build_kernel_b65.sh                   # 隔离构建 bmg-g21 omni_xpu_kernel wheel
  bench_b65.py                          # 三模态压测脚本（支持 speed / quality 两档）
  run_ab_suite.sh                       # 单卡/双卡并行冷+热压测调度脚本
  test_sdpa_tiny_kv.py                  # 短 KV 长 Q bf16 SDPA NaN 独立探针
  install_optional_mono_decode.sh       # 可选：Qwen3.5-9B W4A8 decode 插件安装脚本
systemd/comfyui-b65-test.service.example # 隔离测试实例（:8299）systemd 模板
benchmarks/                             # 来自 igerry/comfyui-b70-xpu 的压测脚本
docs/BENCHMARKS.md                      # 完整 A/B 实测记录与分析
```

## Arc Pro B65（Linux）关键红线

1. **编译目标必须是 `bmg-g21`，严禁用 `bmg-g31`**（`bmg-g31` 是 Arc Pro B70）。`build_kernel_b65.sh` 默认 `bmg-g21` 并自动拦截 `bmg-g31`。
2. **Linux 下绝不要卸载 `pyzes`**：Windows 指南提示不要装 `pyzes`，但在 Linux 上它是 `torch` 官方声明的依赖。
3. **保持 `OMNIXPU_INTERRUPT_LOOKAHEAD=0`**：设为 `8` 会每 8 个 op 强制同步打断异步队列，实测拖慢视频热身 `~1.7–2.4 s`。
4. **保持 `OMNIXPU_PIN_MEMORY=1`**：设为 `0` 时，Stage 2 H3 视频在 `VAEDecode` 触发 `UR_RESULT_ERROR_OUT_OF_RESOURCES`。
5. **保持 `OMNIXPU_BLOCK_FUSED=0` / `OMNIXPU_ADALN_FUSED=0`**：默认关闭以保证同种子可复现。
6. **每次重装 `omni_xpu_kernel` 后复查 `libdnnl.so.3` 软链**：
   ```bash
   ln -sfn omni-native/libdnnl.so.3.11 <venv>/lib/libdnnl.so.3
   ln -sfn omni-native/libdnnl.so.3.11 <venv>/lib/libdnnl.so
   ```
7. **防 safe-delete shim 拦截**：执行 `pip` 卸载/重装时加上 `CODEBUDDY_SAFE_DELETE_ENABLED=0`。
8. **稀疏注意力（`sol-attn`）防坑**：50 层的 MiniMax H3 排除最后三层须写 `dense_blocks="0-2,47-49"`，**不要写 `"0-2,-1"`**（解析器会把 `-1` 读成 `1`）。

## 快速上手

### 1. 全栈体检
```bash
/ai/comfyui/venv/bin/python /mnt/ext/arc-b65-comfyui-xpu/scripts/check_stack.py
```

### 2. 隔离构建 `bmg-g21` 内核 wheel（产物在 `dist/`）
```bash
/mnt/ext/arc-b65-comfyui-xpu/scripts/build_kernel_b65.sh --jobs 16 --oneapi-ver 2026.2 --ocloc bmg-g21
```

### 3. 安全应用纯 Python overlay（含 `--dry-run` 与自动备份）
```bash
/mnt/ext/arc-b65-comfyui-xpu/scripts/apply_overlay.sh --dry-run
/mnt/ext/arc-b65-comfyui-xpu/scripts/apply_overlay.sh --target /ai/comfyui/ComfyUI
```

### 4. 在 systemd 中接入统一环境变量
创建 drop-in `/etc/systemd/system/comfyui.service.d/zz-b65-xpu.conf`：
```ini
[Service]
EnvironmentFile=/mnt/ext/arc-b65-comfyui-xpu/env/b65-xpu.env
```
重载并重启服务：
```bash
sudo systemctl daemon-reload && sudo systemctl restart comfyui
```

### 5. 运行三模态冷+热 A/B 压测
```bash
BENCH_MODE=speed   BENCH_CARD=0 BENCH_PORT=8298 ./scripts/run_ab_suite.sh my_speed   env/b65-xpu.env
BENCH_MODE=quality BENCH_CARD=0 BENCH_PORT=8298 ./scripts/run_ab_suite.sh my_quality env/b65-xpu.env
```

## 致谢

本配方基于 [`intel/llm-scaler`](https://github.com/intel/llm-scaler)、[`igerry/comfyui-b70-xpu`](https://github.com/igerry/comfyui-b70-xpu/)、[`IntelGpu-ComfyUI-Collection`](https://allanmeng.github.io/IntelGpu-ComfyUI-Collection/intel-comfyui-guide/)、[`intel/sycl-tla`](https://github.com/intel/sycl-tla) 与 [`xiangyuT/comfy-mono-decode-xpu`](https://github.com/xiangyuT/comfy-mono-decode-xpu) 整理适配。
