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

## 实测表现（Arc Pro B65，200 W）

完整数据见 **[docs/BENCHMARKS.md](docs/BENCHMARKS.md)**。

<p align="center">
  <img src="assets/b65-performance.zh-CN.svg" alt="Intel Arc Pro B65 ComfyUI 实测耗时（200 W）" width="860">
</p>

| 档位 | 产出 | 工作流 | 冷启动 | 热身 | 速率 |
|---|---|---|---|---|---|
| **速度档** | 1 张图 | Qwen-Image 2.1 Turbo INT8（`1344×768`, 8 步） | `29.5 s` | **`5.5 s`** | — |
| **速度档** | 30 秒歌 | YuE2 3B INT8（16 步，完整重跑曲谱 + AR） | `52.1 s` | **`44.3 s`** | — |
| **速度档** | 2.7 秒音视频 | MiniMax H3 FL2VA INT8（`864×480`, 65 帧, 6 步） | `108.5 s` | **`39.9 s`** | `3.29 s/it` |
| **质量档** | 1 张高清图 | Qwen-Image 2.1 普通版 INT8（`1536×1024`, 25 步） | `47.0 s` | **`24.2 s`** | `1.12 it/s` |
| **质量档** | 60 秒歌 | YuE2 3B INT8（32 步，完整重跑曲谱 + AR） | — | **`78.0 s`** | `~1.3× RT` |
| **质量档** | 5.2 秒音视频 | MiniMax H3 FL2VA INT8（`864×480`, 124 帧, 16 步, W4A8 TE + INT8 VAE） | **`193.4 s`** | **`157.8 s`** | `8.15 s/it` |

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
"$VENV_DIR/bin/python" main.py --listen 127.0.0.1 --port 8188
```

> **提示：** ComfyUI 没有内置身份认证。如需远程访问（例如无头 GPU 服务器），请使用 SSH 端口转发（`ssh -L 8188:127.0.0.1:8188 <host>`）或带身份认证的反向代理，而不是直接绑定到 `0.0.0.0`。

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
- **MiniMax H3 视频 VAE**：使用 `minimax_h3_video_vae_int8_convrot.safetensors`（`2.81 GB`，解码 `17.6 s`，峰值 `27,579 MiB`，PSNR `46.28 dB`）。
- **MiniMax H3 32B TE（XPU）**：使用 `qwen3vl_32b_minimax_h3-w4a8_convrot.safetensors`（`14.97 GB`，`asym_w4a8_int8`）并设 `SelectCLIPDevice=default`（XPU 冷编码 `8.0 s`；注：同 seed 下构图相对 8-bit 有偏移，PSNR `25.12 dB`）。
- **MiniMax H3 稀疏注意力（`sol-attn`）**：50 层 H3 设置 `dense_blocks="0-2,47-49"`。
- **可选 Qwen3.5-9B W4A8 解码插件**：执行 `./scripts/install_optional_mono_decode.sh "$COMFY_DIR"`。
- **回滚 overlay**：`./scripts/apply_overlay.sh --target "$COMFY_DIR" --rollback <backup-dir>`。

## 致谢

感谢以下两个项目为本配方提供思路：

- [IntelGpu-ComfyUI-Collection](https://allanmeng.github.io/IntelGpu-ComfyUI-Collection/intel-comfyui-guide/)
- [igerry/comfyui-b70-xpu](https://github.com/igerry/comfyui-b70-xpu/)
