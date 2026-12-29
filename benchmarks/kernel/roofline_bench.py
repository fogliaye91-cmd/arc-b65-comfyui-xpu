#!/usr/bin/env python3
"""Empirical DPAS ceiling on this box, measured the same way as attn_bench.py (clock/power
sampled inside the timed loop) so attention can be compared against what the same silicon
actually sustains under the same power cap - not against a spec-sheet peak.

  roofline_bench.py [--iters N]
Prints, for a few large bf16 GEMMs and for the H3 attention shape:
  ms, TFLOPS, median clock, average watts, and TFLOPS-per-GHz (the clock-independent figure).
"""
import argparse
import os
import sys
import time

if __package__:
    from . import probe_utils
else:
    _dir = os.path.dirname(os.path.abspath(__file__))
    if _dir not in sys.path:
        sys.path.insert(0, _dir)
    import probe_utils


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--iters", type=int, default=10)
    args = ap.parse_args(argv)
    probe_utils.parse_positive_int_value(args.iters, "--iters")
    return args


def bench(torch, name, fn, flops, iters, rounds=3, drm_paths=None):
    for _ in range(3):
        fn()
    torch.xpu.synchronize()
    best = 1e9
    with probe_utils.DrmSampler(paths=drm_paths) as sampler:
        for _ in range(rounds):
            t0 = time.perf_counter()
            for _ in range(iters):
                fn()
            torch.xpu.synchronize()
            best = min(best, (time.perf_counter() - t0) / iters * 1e3)
    summary = sampler.summary()
    med = summary.freq_med_mhz or 0
    w = summary.avg_watts
    tf = flops / best / 1e9
    ghz = med / 1000.0
    per_ghz = probe_utils.safe_div(tf, ghz)
    w_str = f"{w:4.0f} W" if w is not None else " n/a W"
    if per_ghz is not None:
        print(
            f"{name:34s} {best:8.2f} ms {tf:7.1f} TFLOPS  {med:5d} MHz  {w_str}  "
            f"{per_ghz:6.1f} TFLOPS/GHz"
        )
        return per_ghz
    print(f"{name:34s} {best:8.2f} ms {tf:7.1f} TFLOPS    n/a MHz  {w_str}     n/a TFLOPS/GHz")
    return 0.0


def main(argv: list[str] | None = None) -> None:
    a = parse_args(argv)
    torch = probe_utils.require_torch_xpu()
    cute = probe_utils.require_omni_xpu_kernel("cute")
    drm_paths = probe_utils.discover_drm_sysfs()

    torch.manual_seed(0)
    print("shape                                    ms   TFLOPS   clock  power   per-GHz")
    per_ghz = {}
    for n in (4096, 8192, 16384):
        x = torch.randn(n, n, device="xpu", dtype=torch.bfloat16)
        y = torch.randn(n, n, device="xpu", dtype=torch.bfloat16)
        per_ghz[f"gemm{n}"] = bench(torch, f"bf16 matmul {n}^3", lambda: x @ y, 2.0 * n ** 3, a.iters, drm_paths=drm_paths)
        del x, y
        torch.xpu.empty_cache()

    M, H, D, INNER = 16332, 56, 128, 7168
    qkv = torch.randn(M, 3 * INNER, device="xpu", dtype=torch.bfloat16)
    q = qkv[:, :INNER].view(M, H, D).transpose(0, 1).unsqueeze(0)
    k = qkv[:, INNER:2 * INNER].view(M, H, D).transpose(0, 1).unsqueeze(0)
    v = qkv[:, 2 * INNER:].view(M, H, D).transpose(0, 1).unsqueeze(0)
    per_ghz["attn"] = bench(
        torch,
        "H3 DiT attention",
        lambda: cute.sdp_bhld_d128(q, k, v),
        4.0 * H * M * M * D,
        a.iters,
        drm_paths=drm_paths,
    )
    # Compare against the LARGEST GEMM only. Short kernels (the 4096 case runs <1 ms) finish inside
    # a boost window and the 20 ms clock sampler mostly catches idle/ramp clocks, so their per-GHz
    # figure is meaningless. The 16384 case runs ~70 ms like attention and is power-limited the same way.
    ref = per_ghz["gemm16384"]
    attn_pg = per_ghz["attn"]
    pct = probe_utils.safe_div(100.0 * attn_pg, ref) if (attn_pg > 0 and ref > 0) else None
    if pct is not None:
        print(
            f"\nattention reaches {pct:.0f}% of the sustained GEMM's "
            f"clock-normalised throughput ({attn_pg:.1f} vs {ref:.1f} TFLOPS/GHz)."
            f"\nIgnore the short-GEMM rows: their clock sample is unreliable."
        )
    else:
        attn_s = f"{attn_pg:.1f}" if attn_pg > 0 else "n/a"
        ref_s = f"{ref:.1f}" if ref > 0 else "n/a"
        print(
            f"\nattention reaches n/a of the sustained GEMM's "
            f"clock-normalised throughput ({attn_s} vs {ref_s} TFLOPS/GHz)."
            f"\nIgnore the short-GEMM rows: their clock sample is unreliable."
        )


if __name__ == "__main__":
    main()
