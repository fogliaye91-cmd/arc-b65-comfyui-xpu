# arc-b65-comfyui-xpu

面向本机 **2× Intel Arc Pro B65（32 GB，`0xE222`，Battlemage G21 / `bmg-g21`，Linux，Python 3.14，`torch 2.15.0.dev+xpu`）** 的整合优化仓库。

本仓库合并了两套上游方案的优点，并保留了本机 B65 的全部必要补丁，**与现网 `/ai/comfyui` 完全隔离**——用于先做 A/B 测试，确认稳定提速后再决定是否全面替换。

## 来源与整合内容

| 来源 | 纳入本仓库的优点 |
|---|---|
| [`igerry/comfyui-b70-xpu`](https://github.com/igerry/comfyui-b70-xpu/) (`0.2.0-b1`) | **纯 Python fixes**：`xpu_sdpa_tiny_kv.py`（修复 ACE 短 KV 长 Q NaN/0dB）、`xpu_pinned_memory.py`（真 host pinned memory，修复上游假注册）、`music3_window_batch.py`、`music3_rope_dense.py`、`music3_glu_fused.py`（含 DynamicVRAM `CastBiasWeightContext` 修复）、`xpu_interrupt_lookahead.py`（取消秒停）、`xpu_int8_compute.py`；**adapters 增强**：`attention.py` 缓存热路径查询、`norm.py` 泛化非连续 RMSNorm 视图（修 H3 VideoVAE 7560 次回退）；`diagnostics.py` 命中/回退计数；**kernel 优化**：向量化单遍 ConvRot 蝴蝶、`int8_linear` 3-D 展平、lazy rescale、RoPE subgroup、phase-9 `gate_second`；**基准脚本** `benchmarks/` |
| [`IntelGpu-ComfyUI-Collection`](https://allanmeng.github.io/IntelGpu-ComfyUI-Collection/intel-comfyui-guide/) (`20261227`) | `OMNI_XPU_NA3D_SKU=bmg`（LTX 2.4 VAE `na3d` 提速 11.8–21.2×）、`attention.py` 白名单补 `(2, 16)` 前向兼容、栈对齐体检脚本 `scripts/check_stack.py`、可选 `comfy-mono-decode-xpu` 脚本（仅 Qwen3.5-9B W4A8 decode）、稀疏注意力 `sol-attn` 防坑提示 |
| 本机 Arc Pro B65 定制 | `csrc/bmg_device_policy.h`（`kArcProB65 = 0xE222` + `OMNI_XPU_B65_AS=b70`，不置 `forced`）、`csrc/kitchen_na3d.cpp`（`OMNI_XPU_NA3D_SKU`）、`_version.py`（`"2.15"`, `"2.16"`）、`setup.py`（Linux `>=2.14` 自动 C++20）、**显式目标 `OMNI_XPU_OCLOC_DEVICE=bmg-g21`** |

## 目录结构

```text
env/b65-xpu.env                         # 统一环境变量（systemd EnvironmentFile / source）
overlays/ComfyUI-OmniXPU/               # 合并后的纯 Python overlay（fixes + __init__ + attention/norm + diagnostics）
patches/omni_xpu_kernel/
  0001-b65-device-and-torch215-216.patch # B65 + na3d + torch 2.15/2.16 补丁（可直接 patch b70-xpu kernel 树）
  b70-vs-intel-0.2.0-b3.diff            # 参考：b70-xpu 相对 Intel 0.2.0-b3 的完整 kernel diff
patches/sycl-tla/sycl-tla-fmha-b70.patch # FMHA patch（build_kernel_b65.sh 默认应用到 intel/sycl-tla）
patches/providers/
  comfy-kitchen-0.2.44-xpu.patch        # 升 ComfyUI 0.49/0.50 时用（含 sol_attn wrapper / gated_delta 8-slot 守卫）
  comfy-aimdo-0.6.2-xpu.patch           # 升 ComfyUI 0.49/0.50 时用（vbar-writeback 等 5 提交）
scripts/
  check_stack.py                        # 全栈体检（XPU / pyzes / libdnnl / supports_* / gate_second / provider 对齐）
  apply_overlay.sh                      # 安全应用/回滚纯 Python overlay（含 --dry-run 与自动备份）
  build_kernel_b65.sh                   # 隔离构建 B65 版 omni_xpu_kernel wheel（强制 bmg-g21）
  install_optional_mono_decode.sh       # 可选：Qwen3.5-9B W4A8 decode 插件
  test_sdpa_tiny_kv.py                  # 独立复现短 KV 长 Q bf16 SDPA NaN bug 探针
systemd/comfyui-b65-test.service.example # 隔离测试端口 (:8299) systemd 模板
benchmarks/                             # 来自 igerry/comfyui-b70-xpu 的压测脚本
docs/BENCHMARKS.md                      # 本机 A/B 实测数据记录表
```

## 重要红线（务必遵守）

1. **硬件目标必须是 `bmg-g21`**：Arc Pro B65 是 BMG-G21，**严禁**照抄 B70 的 `OMNI_XPU_OCLOC_DEVICE=bmg-g31`。`build_kernel_b65.sh` 默认 `bmg-g21` 且会拦截 `bmg-g31`。
2. **Linux 下绝不要卸载 `pyzes`**：Windows 指南 6.10 警告不要装 `pyzes`，但 Linux 上 `pyzes` 是 `torch` 正式声明的依赖。
3. **默认保持可复现性**：`h3_block_fused.py` 和 `h3_adaln_fused.py` 在本仓库 Python 代码和 `env/b65-xpu.env` 里均**默认关闭**（设 `=1` 才启用）。
4. **每次重装 kernel 后复查 `libdnnl.so.3`**：
   ```bash
   ln -sfn omni-native/libdnnl.so.3.11 <venv>/lib/libdnnl.so.3
   ln -sfn omni-native/libdnnl.so.3.11 <venv>/lib/libdnnl.so
   ```
5. **GPU 互斥**：跑压测或起 `:8299` 测试实例前，先确认目标卡未被同卡 ComfyUI 或双卡 TP2 LLM 占用。
6. **稀疏注意力（`sol-attn`）防坑**：50 层的 MiniMax H3 若要排除最后三层，`dense_blocks` 须写 `0-2,47-49`，**不要写 `0-2,-1`**（解析器会把 `-1` 读成 `1`）。
7. **pip 卸载防拦截**：执行 `pip install/uninstall` 时加 `CODEBUDDY_SAFE_DELETE_ENABLED=0`。

## 两阶段测试流程（不碰现网优先）

### 阶段 1：仅纯 Python overlay + 环境变量（无需重编 C++ 内核）

1. 先做全栈基线体检：
   ```bash
   /ai/comfyui/venv/bin/python /mnt/ext/arc-b65-comfyui-xpu/scripts/check_stack.py
   ```
2. （可选，确认无冲突任务在跑后）测 `torch 2.15` 是否复现 ACE 短 KV NaN bug：
   ```bash
   ZE_AFFINITY_MASK=0 /ai/comfyui/venv/bin/python /mnt/ext/arc-b65-comfyui-xpu/scripts/test_sdpa_tiny_kv.py
   ```
3. 预演 overlay 变更（零修改）：
   ```bash
   /mnt/ext/arc-b65-comfyui-xpu/scripts/apply_overlay.sh --dry-run
   ```
4. 建议先拷贝一份测试 ComfyUI 目录（或低峰期对单卡备份后）应用 overlay，并加载 `env/b65-xpu.env`：
   ```bash
   /mnt/ext/arc-b65-comfyui-xpu/scripts/apply_overlay.sh --target <test-ComfyUI-dir>
   ```
   若回滚：`apply_overlay.sh --target <target> --rollback <backup-dir>`。

### 阶段 2：编译 B65 融合内核（解锁 ConvRot 向量化蝴蝶 / 3-D INT8 / Music 3 phase-9 GLU）

```bash
/mnt/ext/arc-b65-comfyui-xpu/scripts/build_kernel_b65.sh --jobs 16
```

生成的 `.whl` 落在 `dist/`，**不会自动覆盖 `/ai/comfyui/venv`**。建议安装到独立的测试 venv 跑完回归与速度对比，确认收益显著再替换现网。
