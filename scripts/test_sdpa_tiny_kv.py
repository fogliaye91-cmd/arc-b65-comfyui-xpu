#!/usr/bin/env python3
"""Quick standalone probe: does the local torch XPU build reproduce the
short-KV / long-Q bf16 SDPA NaN bug reported in igerry/comfyui-b70-xpu?

NOTE: Runs small random tensors on the specified XPU device (~200-500 MB VRAM).
Check GPU occupancy before running if another job is active!
"""
from __future__ import annotations

import argparse
import sys
import torch
import torch.nn.functional as F


def test_shape(device: str, heads: int, q_len: int, kv_len: int, dim: int, trials: int, dtype) -> int:
    bad = 0
    for _ in range(trials):
        q = torch.randn(1, heads, q_len, dim, device=device, dtype=dtype)
        k = torch.randn(1, heads, kv_len, dim, device=device, dtype=dtype)
        v = torch.randn(1, heads, kv_len, dim, device=device, dtype=dtype)
        out = F.scaled_dot_product_attention(q, k, v)
        if not torch.isfinite(out).all():
            bad += 1
    torch.xpu.synchronize()
    return bad


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--device", default="xpu:0")
    ap.add_argument("--trials", type=int, default=50)
    args = ap.parse_args()

    if not torch.xpu.is_available():
        print("torch.xpu unavailable", file=sys.stderr)
        return 2

    print(f"torch={torch.__version__} device={args.device} ({torch.xpu.get_device_name(args.device)}) trials={args.trials}")
    shapes = [
        (16, 4096, 16, 128),
        (16, 5248, 16, 128),
        (16, 8192, 16, 128),
        (16, 5248, 16, 64),
        (16, 5248, 128, 128),
    ]
    any_bad = False
    for heads, q_len, kv_len, dim in shapes:
        bad_bf16 = test_shape(args.device, heads, q_len, kv_len, dim, args.trials, torch.bfloat16)
        bad_fp32 = test_shape(args.device, heads, q_len, kv_len, dim, min(args.trials, 10), torch.float32)
        print(f"  h={heads} q={q_len:5d} kv={kv_len:3d} d={dim:3d} | bf16 NaN: {bad_bf16:3d}/{args.trials} | fp32 NaN: {bad_fp32}/{min(args.trials, 10)}")
        if bad_bf16:
            any_bad = True
    if any_bad:
        print("\nRESULT: BUG REPRODUCED -> keep OMNIXPU_SDPA_TINY_KV=1 enabled!")
    else:
        print("\nRESULT: No NaN observed in this run (keeping OMNIXPU_SDPA_TINY_KV=1 is still safe for edge cases).")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
