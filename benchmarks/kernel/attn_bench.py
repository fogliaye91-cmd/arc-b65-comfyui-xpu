#!/usr/bin/env python3
"""DiT-route attention only: (1,56,16332,128) bf16 via cute.sdp_bhld_d128 with whatever
OMNI_CUTE_FMHA_SO selects. Prints ms / TFLOPS; optionally checks against a reference dump.
  usage: attn_bench.py [--ref ref.pt] [--save out.pt] [--iters N] [--M 16332]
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
    ap.add_argument("--ref")
    ap.add_argument("--save")
    ap.add_argument("--iters", type=int, default=10)
    ap.add_argument("--M", type=int, default=16332)
    ap.add_argument("--rounds", type=int, default=3)
    args = ap.parse_args(argv)
    probe_utils.parse_positive_int_value(args.iters, "--iters")
    probe_utils.parse_positive_int_value(args.M, "--M")
    probe_utils.parse_positive_int_value(args.rounds, "--rounds")
    return args


def main(argv: list[str] | None = None) -> None:
    a = parse_args(argv)
    torch = probe_utils.require_torch_xpu()
    cute = probe_utils.require_omni_xpu_kernel("cute")

    torch.manual_seed(0)
    M, H, D, INNER = a.M, 56, 128, 7168
    qkv = torch.randn(M, 3 * INNER, device="xpu", dtype=torch.bfloat16)
    q = qkv[:, :INNER].view(M, H, D).transpose(0, 1).unsqueeze(0)
    k = qkv[:, INNER:2 * INNER].view(M, H, D).transpose(0, 1).unsqueeze(0)
    v = qkv[:, 2 * INNER:].view(M, H, D).transpose(0, 1).unsqueeze(0)
    flops = 4.0 * H * M * M * D
    for _ in range(3):
        o = cute.sdp_bhld_d128(q, k, v)
    torch.xpu.synchronize()
    best = 1e9
    with probe_utils.DrmSampler(collect_reasons=True) as sampler:
        for r in range(a.rounds):
            t0 = time.perf_counter()
            for _ in range(a.iters):
                cute.sdp_bhld_d128(q, k, v)
            torch.xpu.synchronize()
            ms = (time.perf_counter() - t0) / a.iters * 1e3
            best = min(best, ms)
            print(f"round {r}: {ms:8.2f} ms  {flops/ms/1e9:6.1f} TFLOPS", flush=True)

    clk = sampler.summary().format_clock_summary(include_throttle=True)
    print(f"{os.path.basename(os.environ.get('OMNI_CUTE_FMHA_SO','default'))}: best {best:8.2f} ms  {flops/best/1e9:6.1f} TFLOPS  [{clk}]")
    o = cute.sdp_bhld_d128(q, k, v)
    torch.xpu.synchronize()
    if a.save:
        torch.save(o.cpu(), a.save)
        print("saved", a.save)
    if a.ref:
        ref = torch.load(a.ref).to("xpu")
        d = (o.float() - ref.float()).abs()
        nz = (o != ref).sum().item()
        print(f"vs ref: max|d|={d.max().item():.3e} mean|d|={d.mean().item():.3e} differing={nz}/{o.numel()} nan={torch.isnan(o).any().item()}")


if __name__ == "__main__":
    main()
