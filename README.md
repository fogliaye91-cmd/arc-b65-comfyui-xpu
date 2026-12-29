<div align="center">

# arc-b65-comfyui-xpu

**Copy-paste ComfyUI optimization recipe for Intel Arc Pro B65 (`0xE222` / `bmg-g21` / Linux).**

**English** · [简体中文](README.zh-CN.md)

</div>

---

## Target Stack

- **GPU**: Intel Arc Pro B65 (`0xE222`, `bmg-g21`, 32 GB)
- **OS**: Linux
- **Runtime**: Python 3.14 · PyTorch `2.15+xpu` · oneAPI `2026.2` · oneDNN `3.11.2` · ComfyUI `0.47.4`

## Results (Arc Pro B65, 200 W)

Full tables: **[docs/BENCHMARKS.md](docs/BENCHMARKS.md)**.

<p align="center">
  <img src="assets/b65-performance.svg" alt="Intel Arc Pro B65 ComfyUI Measured Performance (200 W)" width="860">
</p>

| Tier | Output | Workload | Cold | Warm | Rate |
|---|---|---|---|---|---|
| **Speed** | 1 image | Qwen-Image 2.1 Turbo INT8 (`1344×768`, 8 steps) | `29.5 s` | **`5.5 s`** | — |
| **Speed** | 30 s song | YuE2 3B INT8 (16 steps, full fresh AR) | `52.1 s` | **`44.3 s`** | — |
| **Speed** | 2.7 s video+audio | MiniMax H3 FL2VA INT8 (`864×480`, 65f, 6 steps) | `108.5 s` | **`39.9 s`** | `3.29 s/it` |
| **Quality** | 1 HD image | Qwen-Image 2.1 INT8 (`1536×1024`, 25 steps) | `47.0 s` | **`24.2 s`** | `1.12 it/s` |
| **Quality** | 60 s song | YuE2 3B INT8 (32 steps, full fresh AR) | — | **`78.0 s`** | `~1.3× RT` |
| **Quality** | 5.2 s video+audio | MiniMax H3 FL2VA INT8 (`864×480`, 124f, 16 steps, W4A8 TE + INT8 VAE) | **`193.4 s`** | **`157.8 s`** | `8.15 s/it` |

## Recipe (Copy & Paste)

Clone the repository:

```bash
git clone https://github.com/fogliaye91-cmd/arc-b65-comfyui-xpu.git
cd arc-b65-comfyui-xpu
```

Set your paths once:

```bash
export COMFY_DIR=/path/to/ComfyUI
export VENV_DIR=/path/to/venv
```

### 1. Build the `bmg-g21` kernel wheel

```bash
./scripts/build_kernel_b65.sh \
  --python "$VENV_DIR/bin/python" \
  --jobs 16 \
  --oneapi-ver 2026.2 \
  --ocloc bmg-g21
```

### 2. Install the wheel and link `libdnnl.so.3`

```bash
"$VENV_DIR/bin/python" -m pip install --no-deps --force-reinstall dist/omni_xpu_kernel-*.whl
ln -sfn omni-native/libdnnl.so.3.11 "$VENV_DIR/lib/libdnnl.so.3"
ln -sfn omni-native/libdnnl.so.3.11 "$VENV_DIR/lib/libdnnl.so"
```

### 3. Apply the `ComfyUI-OmniXPU` overlay

```bash
./scripts/apply_overlay.sh --target "$COMFY_DIR" --dry-run
./scripts/apply_overlay.sh --target "$COMFY_DIR"
```

### 4. Apply runtime environment variables and start ComfyUI

```bash
export ZE_AFFINITY_MASK=0
export LD_LIBRARY_PATH="$VENV_DIR/lib:$VENV_DIR/lib/omni-native"
set -a && source ./env/b65-xpu.env && set +a

cd "$COMFY_DIR"
"$VENV_DIR/bin/python" main.py --listen 127.0.0.1 --port 8188
```

> **Note:** ComfyUI has no built-in authentication. For remote access (e.g., on a headless GPU server), use SSH port forwarding (`ssh -L 8188:127.0.0.1:8188 <host>`) or an authenticated reverse proxy instead of binding to `0.0.0.0`.

For `systemd`, add a drop-in to your service unit:

```ini
[Service]
Environment=LD_LIBRARY_PATH=/path/to/venv/lib:/path/to/venv/lib/omni-native
EnvironmentFile=/path/to/arc-b65-comfyui-xpu/env/b65-xpu.env
```

```bash
sudo systemctl daemon-reload && sudo systemctl restart comfyui
```

### 5. Verify and benchmark

```bash
COMFYUI_ROOT="$COMFY_DIR" "$VENV_DIR/bin/python" ./scripts/check_stack.py

BENCH_MODE=speed   BENCH_CARD=0 BENCH_PORT=8298 COMFY_DIR="$COMFY_DIR" BENCH_PYTHON="$VENV_DIR/bin/python" \
  ./scripts/run_ab_suite.sh speed ./env/b65-xpu.env

BENCH_MODE=quality BENCH_CARD=0 BENCH_PORT=8298 COMFY_DIR="$COMFY_DIR" BENCH_PYTHON="$VENV_DIR/bin/python" \
  ./scripts/run_ab_suite.sh quality ./env/b65-xpu.env
```

## Key Settings (`env/b65-xpu.env`)

| Variable | Value | Purpose |
|---|---|---|
| `OMNI_XPU_B65_AS` | `b70` | Maps Arc Pro B65 (`0xE222`) to measured routes |
| `OMNI_XPU_NA3D_SKU` | `bmg` | Enables `na3d` for LTX 2.4 video VAE |
| `OMNIXPU_H3_TE_INT8_CR` | `1` | Enables INT8-ConvRot for H3 text encoder |
| `OMNIXPU_SDPA_TINY_KV` | `1` | Runs short-KV / long-Q half-precision SDPA in fp32 |
| `OMNIXPU_PIN_MEMORY` | `1` | Enables host pinned memory for XPU offload |
| `OMNIXPU_INTERRUPT_LOOKAHEAD` | `0` | Keeps async XPU execution unthrottled |
| `OMNIXPU_MUSIC3_BATCH` | `1` | Batches Music 3 condition windows |
| `OMNIXPU_MUSIC3_ROPE` | `1` | Uses dense tensors for Music 3 partial RoPE |
| `OMNIXPU_MUSIC3_GLU` | `1` | Enables fused GLU down-projection (`gate_second`) |
| `OMNIXPU_BLOCK_FUSED` / `OMNIXPU_ADALN_FUSED` | `0` | Preserves same-seed reproducibility |

## Workflow Tips

- **YuE2**: connect `EmptyYuE2LatentAudio.seconds` to the `FLOAT` duration output of `YuE2GenerateMusic`.
- **MiniMax H3 Video VAE**: use `minimax_h3_video_vae_int8_convrot.safetensors` (`2.81 GB`, `17.6 s` decode, peak `27,579 MiB`, PSNR `46.28 dB`).
- **MiniMax H3 32B TE (XPU)**: use `qwen3vl_32b_minimax_h3-w4a8_convrot.safetensors` (`14.97 GB`, `asym_w4a8_int8`) with `SelectCLIPDevice=default` (`8.0 s` cold encode on XPU; note 4-bit TE shifts composition vs. 8-bit on identical seeds, PSNR `25.12 dB`).
- **MiniMax H3 sparse attention (`sol-attn`)**: set `dense_blocks="0-2,47-49"` for 50-layer H3 models.
- **Optional Qwen3.5-9B W4A8 decode plugin**: run `./scripts/install_optional_mono_decode.sh "$COMFY_DIR"`.
- **Rollback overlay**: `./scripts/apply_overlay.sh --target "$COMFY_DIR" --rollback <backup-dir>`.

## Acknowledgements

Thanks to the following projects for the ideas and inspiration behind this recipe:

- [IntelGpu-ComfyUI-Collection](https://allanmeng.github.io/IntelGpu-ComfyUI-Collection/intel-comfyui-guide/)
- [igerry/comfyui-b70-xpu](https://github.com/igerry/comfyui-b70-xpu/)
