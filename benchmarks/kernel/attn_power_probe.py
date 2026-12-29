"""Clock under the 230 W limit versus data content (same kernel, same shape). It uses softmax_scale 1.0 on random inputs, i.e. logits ~11x wider than
real attention (scale 1/sqrt(128)): P is nearly one-hot, the P*V multiplies see mostly zeros, the card draws less
power per instruction and - sitting on its 230 W limit - clocks higher. Same kernel, same shape, q pre-multiplied."""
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


def main(argv: list[str] | None = None) -> None:
    argparse.ArgumentParser(description=__doc__).parse_args(argv)
    torch = probe_utils.require_torch_xpu()
    omni_xpu_kernel = probe_utils.require_omni_xpu_kernel()
    so = probe_utils.resolve_cute_fmha_so(omni_xpu_kernel)
    torch.ops.load_library(so)
    op = torch.ops.cute_fmha.sdp_bhld_d128
    drm_paths = probe_utils.discover_drm_sysfs()

    M, H, D = 16332, 56, 128
    INNER = H * D
    dev, dt = torch.device("xpu"), torch.bfloat16

    def run(q, k, v, n=10, rounds=3):
        for _ in range(3):
            op(q, k, v)
        torch.xpu.synchronize()
        best = 1e9
        with probe_utils.DrmSampler(paths=drm_paths) as sampler:
            for _ in range(rounds):
                t = time.perf_counter()
                for _ in range(n):
                    op(q, k, v)
                torch.xpu.synchronize()
                best = min(best, (time.perf_counter() - t) / n * 1e3)
        summary = sampler.summary()
        return best, summary.freq_med_mhz, summary.avg_watts

    with torch.inference_mode():
        torch.manual_seed(0)
        qkv = torch.randn(M, 3 * INNER, device=dev, dtype=dt)
        q = qkv[:, :INNER].view(M, H, D).transpose(0, 1).unsqueeze(0)
        k = qkv[:, INNER:2 * INNER].view(M, H, D).transpose(0, 1).unsqueeze(0)
        v = qkv[:, 2 * INNER:].view(M, H, D).transpose(0, 1).unsqueeze(0)
        del q, k, v

        def mk(t):
            t = t.to(dt)
            return (
                t[:, :INNER].view(M, H, D).transpose(0, 1).unsqueeze(0),
                t[:, INNER:2 * INNER].view(M, H, D).transpose(0, 1).unsqueeze(0),
                t[:, 2 * INNER:].view(M, H, D).transpose(0, 1).unsqueeze(0),
            )

        g = torch.Generator(device="cpu").manual_seed(0)
        cases = (
            ("randn (dense mantissas, like real activations)", torch.randn(M, 3 * INNER, generator=g)),
            ("small integers -4..4 (few mantissa bits set)",  torch.randint(-4, 5, (M, 3 * INNER), generator=g).float()),
            ("values in {-1, 0, 1}",                          torch.randint(-1, 2, (M, 3 * INNER), generator=g).float()),
            ("randn rounded to 1/4 steps",                    (torch.randn(M, 3 * INNER, generator=g) * 4).round() / 4),
            ("randn, 50% of entries zeroed",                  torch.randn(M, 3 * INNER, generator=g) * (torch.rand(M, 3 * INNER, generator=g) > 0.5)),
            ("all zeros",                                     torch.zeros(M, 3 * INNER)),
        )
        for name, t in cases:
            qq, kk, vv = mk(t.to(dev))
            ms, mhz, w = run(qq, kk, vv)
            clk_str = f"{mhz} MHz" if mhz else "n/a"
            w_str = f"{w:5.0f} W" if w is not None else "  n/a W"
            cyc_str = f"{ms * mhz / 1e3:6.1f}k" if mhz else "   n/a"
            print(f"  {name:48s} {ms:7.2f} ms  clock {clk_str}  {w_str}  cycles {cyc_str}")


if __name__ == "__main__":
    main()
