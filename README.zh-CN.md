<div align="center">

# arc-b65-comfyui-xpu

**Intel Arc Pro B65（`0xE222` / `bmg-g21` / Linux）ComfyUI 优化配方，照抄即用。**

[English](README.md) · **简体中文**

</div>

---

## 目标环境

- **GPU**：Intel Arc Pro B65（`0xE222`，`bmg-g21`，32 GB）
- **系统**：Linux
- **运行栈**：Python 3.14 · PyTorch `2.15+xpu` · oneAPI `2026.2` · oneDNN `3.11.2` · ComfyUI `0.47.4`

## 实测效果（Arc Pro B65，200 W）

完整数据见 **[docs/BENCHMARKS.md](docs/BENCHMARKS.md)**。

| 工作流 | 基线 | 本配方 | 提升 |
|---|---|---|---|
| **生图（速度档）** Qwen-Image 2.1 Turbo INT8（`1344×768`, 8 步） | 冷 `36.56 s` / 热 `5.41 s` | 冷 **`29.54 s`** / 热 `5.51 s` | 冷启动 **−19.2%** |
| **生图（质量档）** Qwen-Image 2.1 普通版 INT8（`1536×1024`, 25 步） | `1.09 it/s`（热 `24.87 s`） | **`1.12 it/s`**（热 `24.25 s`） | 步速 **+2.8%** |
| **音乐（速度档）** YuE2 3B INT8（`30 s`, 16 步） | 冷 `69.64 s` / 热 `2.14 s` | 冷 **`53.56 s`** / 热 **`1.83 s`** | 冷启动 **−23.1%** |
| **音乐（质量档）** YuE2 3B INT8（`60 s`, 32 步） | `24.07 token/s` | **`31.09 token/s`** | 吞吐 **+29.2%** |
| **视频（速度档）** MiniMax H3 FL2VA INT8（`864×480`, 65f, 6 步） | `3.41 s/it` | **`3.29 s/it`** | DiT 步速 **−3.5%** |
| **视频（质量档）** MiniMax H3 FL2VA INT8（`864×480`, 124f, 16 步） | `8.36 s/it` | `8.39 s/it` | 持平 |

## 配方步骤（直接照抄）

拉取仓库并设置路径变量：

```bash
git clone https://github.com/fogliaye91-cmd/arc-b65-comfyui-xpu.git
cd arc-b65-comfyui-xpu

export COMFY_DIR=/path/to/ComfyUI
export VENV_DIR=/path/to/venv
```

### 1. 编译 `bmg-g21` 内核 wheel

```bash
./scripts/build_kernel_b65.sh \
  --python "$VENV_DIR/bin/python" \
  --jobs 16 \
  --oneapi-ver 2026.2 \
  --ocloc bmg-g21
```

### 2. 安装内核 wheel 并链接 `libdnnl.so.3`

```bash
"$VENV_DIR/bin/python" -m pip install --no-deps --force-reinstall dist/omni_xpu_kernel-*.whl
ln -sfn omni-native/libdnnl.so.3.11 "$VENV_DIR/lib/libdnnl.so.3"
ln -sfn omni-native/libdnnl.so.3.11 "$VENV_DIR/lib/libdnnl.so"
```

### 3. 应用 `ComfyUI-OmniXPU` overlay

```bash
./scripts/apply_overlay.sh --target "$COMFY_DIR" --dry-run
./scripts/apply_overlay.sh --target "$COMFY_DIR"
```

### 4. 加载环境变量并启动 ComfyUI

```bash
export ZE_AFFINITY_MASK=0
export LD_LIBRARY_PATH="$VENV_DIR/lib:$VENV_DIR/lib/omni-native"
set -a && source ./env/b65-xpu.env && set +a

cd "$COMFY_DIR"
"$VENV_DIR/bin/python" main.py --listen 0.0.0.0 --port 8188
```

使用 `systemd` 时，在服务 drop-in 中加入：

```ini
[Service]
Environment=LD_LIBRARY_PATH=/path/to/venv/lib:/path/to/venv/lib/omni-native
EnvironmentFile=/path/to/arc-b65-comfyui-xpu/env/b65-xpu.env
```

```bash
sudo systemctl daemon-reload && sudo systemctl restart comfyui
```

### 5. 体检与压测

```bash
COMFYUI_ROOT="$COMFY_DIR" "$VENV_DIR/bin/python" ./scripts/check_stack.py

BENCH_MODE=speed   BENCH_CARD=0 BENCH_PORT=8298 COMFY_DIR="$COMFY_DIR" BENCH_PYTHON="$VENV_DIR/bin/python" \
  ./scripts/run_ab_suite.sh speed ./env/b65-xpu.env

BENCH_MODE=quality BENCH_CARD=0 BENCH_PORT=8298 COMFY_DIR="$COMFY_DIR" BENCH_PYTHON="$VENV_DIR/bin/python" \
  ./scripts/run_ab_suite.sh quality ./env/b65-xpu.env
```

## 核心参数表（`env/b65-xpu.env`）

| 变量 | 值 | 作用 |
|---|---|---|
| `OMNI_XPU_B65_AS` | `b70` | 将 Arc Pro B65（`0xE222`）映射到已测速路由 |
| `OMNI_XPU_NA3D_SKU` | `bmg` | 解锁 LTX 2.4 视频 VAE 的 `na3d` 内核 |
| `OMNIXPU_H3_TE_INT8_CR` | `1` | 启用 H3 文本编码器 INT8-ConvRot 路径 |
| `OMNIXPU_SDPA_TINY_KV` | `1` | 短 KV 长 Q 的半精度 SDPA 走 fp32 |
| `OMNIXPU_PIN_MEMORY` | `1` | 启用 XPU host 锁页内存 |
| `OMNIXPU_INTERRUPT_LOOKAHEAD` | `0` | 保持 XPU 异步队列满速执行 |
| `OMNIXPU_MUSIC3_BATCH` | `1` | 批处理 Music 3 条件窗口 |
| `OMNIXPU_MUSIC3_ROPE` | `1` | Music 3 局部 RoPE 使用连续张量 |
| `OMNIXPU_MUSIC3_GLU` | `1` | 启用融合 GLU 下投影（`gate_second`） |
| `OMNIXPU_BLOCK_FUSED` / `OMNIXPU_ADALN_FUSED` | `0` | 保持同种子结果可复现 |

## 工作流配置

- **YuE2**：将 `EmptyYuE2LatentAudio.seconds` 连线到 `YuE2GenerateMusic` 的 `FLOAT` 时长输出。
- **MiniMax H3 稀疏注意力（`sol-attn`）**：50 层 H3 设置 `dense_blocks="0-2,47-49"`。
- **可选 Qwen3.5-9B W4A8 解码插件**：执行 `./scripts/install_optional_mono_decode.sh "$COMFY_DIR"`。
- **回滚 overlay**：`./scripts/apply_overlay.sh --target "$COMFY_DIR" --rollback <backup-dir>`。

## 致谢

感谢以下两个项目为本配方提供思路：

- [IntelGpu-ComfyUI-Collection](https://allanmeng.github.io/IntelGpu-ComfyUI-Collection/intel-comfyui-guide/)
- [igerry/comfyui-b70-xpu](https://github.com/igerry/comfyui-b70-xpu/)
