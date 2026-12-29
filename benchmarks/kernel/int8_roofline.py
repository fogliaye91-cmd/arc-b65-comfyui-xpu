#!/usr/bin/env python3
"""Are the DiT's four INT8 GEMMs actually near the machine's ceiling?

The old "83%" came from a clock assumption. This measures achieved TOPS with the clock sampled
inside the timed loop, and compares against a sustained bf16 GEMM measured the same way (INT8
peak is 2x bf16 on Xe2), so no theoretical peak is assumed anywhere.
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


def bench(torch, name, fn, ops, iters=20, rounds=3, drm_paths=None):
    for _ in range(3):
        fn()
    torch.xpu.synchronize()
    best = 1e9
    with probe_utils.DrmSampler(paths=drm_paths) as sampler:
        for _ in range(rounds):
            t = time.perf_counter()
            for _ in range(iters):
                fn()
            torch.xpu.synchronize()
            best = min(best, (time.perf_counter() - t) / iters * 1e3)
    summary = sampler.summary()
    med = summary.freq_med_mhz or 0
    w = summary.avg_watts
    tops = ops / best / 1e9
    per_ghz = probe_utils.safe_div(tops, med / 1000.0)
    clk_str = f"{med:5d} MHz" if med else "  n/a MHz"
    w_str = f"{w:4.0f} W" if w is not None else " n/a W"
    pg_str = f"{per_ghz:6.1f} /GHz" if per_ghz is not None else "   n/a /GHz"
    print(f"{name:34s} {best:8.3f} ms {tops:7.1f} TOPS {clk_str} {w_str}  {pg_str}")
    return per_ghz or 0.0


def main(argv: list[str] | None = None) -> None:
    argparse.ArgumentParser(description=__doc__).parse_args(argv)
    torch = probe_utils.require_torch_xpu()
    int8 = probe_utils.require_omni_xpu_kernel("int8")
    drm_paths = probe_utils.discover_drm_sysfs()

    M, HID, INNER, FFN = 16332, 5376, 7168, 14336
    dev = "xpu"
    torch.manual_seed(0)
    print("op                                       ms     TOPS   clock power   per-GHz")

    # bf16 reference on the same silicon (the honest ceiling; INT8 peak is 2x this).
    n = 16384
    a = torch.randn(n, n, device=dev, dtype=torch.bfloat16)
    b = torch.randn(n, n, device=dev, dtype=torch.bfloat16)
    bf16_per_ghz = bench(torch, "bf16 matmul 16384^3 (reference)", lambda: a @ b, 2.0 * n ** 3, iters=3, drm_paths=drm_paths)
    del a, b
    torch.xpu.empty_cache()

    x = torch.randn(M, HID, device=dev, dtype=torch.bfloat16)
    del x

    def mkw(nout, k):
        w = torch.randint(-127, 128, (nout, k), device=dev, dtype=torch.int8)
        s = torch.rand(nout, 1, device=dev, dtype=torch.float32) * 0.01
        return w, s

    shapes = [
        ("qkv   K5376->N21504", 3 * INNER, HID),
        ("out   K7168->N5376", HID, INNER),
        ("fc1   K5376->N28672", 2 * FFN, HID),
        ("fc2   K14336->N5376", HID, FFN),
    ]
    res = {}
    for name, nout, k in shapes:
        w, sc = mkw(nout, k)
        xin = torch.randn(M, k, device=dev, dtype=torch.bfloat16)
        ops = 2.0 * M * nout * k
        res[name] = bench(torch, "int8 " + name, lambda: int8.int8_linear(xin, w, sc), ops, iters=5, drm_paths=drm_paths)
        del w, sc, xin
        torch.xpu.empty_cache()

    ceiling = 2.0 * bf16_per_ghz
    if bf16_per_ghz > 0:
        print(f"\nbf16 reference: {bf16_per_ghz:.1f} TFLOPS/GHz -> INT8 ceiling ~{ceiling:.1f} TOPS/GHz")
    else:
        print("\nbf16 reference: n/a TFLOPS/GHz -> INT8 ceiling n/a TOPS/GHz")
    for name, v in res.items():
        pct = probe_utils.safe_div(100.0 * v, ceiling) if v > 0 else None
        v_str = f"{v:6.1f}" if v > 0 else "   n/a"
        pct_str = f"{pct:5.1f}%" if pct is not None else "  n/a"
        print(f"  {name:24s} {v_str} TOPS/GHz = {pct_str} of the INT8 ceiling")


if __name__ == "__main__":
    main()
