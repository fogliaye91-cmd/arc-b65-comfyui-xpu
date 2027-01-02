#!/usr/bin/env python3
"""Quick standalone probe: does the local torch XPU build reproduce the
short-KV / long-Q bf16 SDPA NaN bug reported in igerry/comfyui-b70-xpu?

NOTE: Runs small random tensors on the specified XPU device (~200-500 MB VRAM).
Check GPU occupancy before running if another job is active!
"""
from __future__ import annotations

import argparse
import re
import sys
from typing import Any

_XPU_DEVICE_RE = re.compile(r"xpu(?::([0-9]+))?")


def _parse_xpu_device(device: str) -> int | None:
    """Validate an XPU device specifier ('xpu' or 'xpu:<non-negative int>')."""
    match = _XPU_DEVICE_RE.fullmatch(device)
    if match is None:
        raise ValueError(
            f"invalid --device={device!r}: expected 'xpu' or 'xpu:<non-negative int>'"
        )
    idx_str = match.group(1)
    return int(idx_str) if idx_str is not None else None


def test_shape(
    device: str,
    heads: int,
    q_len: int,
    kv_len: int,
    dim: int,
    trials: int,
    dtype: Any,
    torch: Any,
    F: Any,
) -> int:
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


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--device", default="xpu:0")
    ap.add_argument("--trials", type=int, default=50)
    args = ap.parse_args(argv)

    if args.trials <= 0:
        print(f"error: invalid --trials={args.trials}: must be > 0", file=sys.stderr)
        return 2

    try:
        device_index = _parse_xpu_device(args.device)
    except ValueError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2

    try:
        import torch
        import torch.nn.functional as F
    except ImportError as exc:
        print(
            f"error: PyTorch ('torch') is required to run this probe ({exc}). "
            "Activate your XPU Python environment and try again.",
            file=sys.stderr,
        )
        return 2

    xpu = getattr(torch, "xpu", None)
    if xpu is None:
        print("error: torch.xpu is unavailable in this PyTorch build", file=sys.stderr)
        return 2

    try:
        available = bool(xpu.is_available())
    except Exception as exc:
        print(
            f"error: failed to query torch.xpu availability ({type(exc).__name__}: {exc})",
            file=sys.stderr,
        )
        return 2

    if not available:
        print("error: torch.xpu unavailable", file=sys.stderr)
        return 2

    try:
        device_count = int(xpu.device_count())
    except Exception as exc:
        print(
            f"error: failed to query torch.xpu device count ({type(exc).__name__}: {exc})",
            file=sys.stderr,
        )
        return 2

    if device_count <= 0:
        print("error: no XPU devices available (torch.xpu.device_count() is 0)", file=sys.stderr)
        return 2

    if device_index is not None and device_index >= device_count:
        print(
            f"error: invalid --device={args.device!r}: device index {device_index} "
            f"out of range for {device_count} available XPU device(s)",
            file=sys.stderr,
        )
        return 2

    print(f"torch={torch.__version__} device={args.device} ({xpu.get_device_name(args.device)}) trials={args.trials}")
    shapes = [
        (16, 4096, 16, 128),
        (16, 5248, 16, 128),
        (16, 8192, 16, 128),
        (16, 5248, 16, 64),
        (16, 5248, 128, 128),
    ]
    any_bad = False
    for heads, q_len, kv_len, dim in shapes:
        bad_bf16 = test_shape(args.device, heads, q_len, kv_len, dim, args.trials, torch.bfloat16, torch, F)
        bad_fp32 = test_shape(args.device, heads, q_len, kv_len, dim, min(args.trials, 10), torch.float32, torch, F)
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
