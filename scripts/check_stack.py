#!/usr/bin/env python3
"""Verify ComfyUI Arc Pro B65 XPU optimization stack integrity.

Checks:
  1. Python / PyTorch / XPU device detection (Arc Pro B65 0xE222)
  2. Linux pyzes dependency guard (must NOT be uninstalled on Linux)
  3. libdnnl.so.3 symlink in <venv>/lib
  4. omni_xpu_kernel version, supports_* capabilities, na3d unlock, phase-9 gate_second
  5. comfy-kitchen / comfy-aimdo provider alignment triangle
  6. ComfyUI-GGUF-XPU gguf_dequant_xpu_bmg.so + gguf >= 0.19.0
  7. ComfyUI-OmniXPU overlay fixes + attention torch whitelist
  8. Active environment flags
"""
from __future__ import annotations

import argparse
import importlib.metadata as md
import os
import platform
import sys
from pathlib import Path

OK = "\033[32m[OK]\033[0m"
WARN = "\033[33m[WARN]\033[0m"
FAIL = "\033[31m[FAIL]\033[0m"

failures = 0
warnings = 0


def ok(msg: str) -> None:
    print(f"{OK} {msg}")


def warn(msg: str) -> None:
    global warnings
    warnings += 1
    print(f"{WARN} {msg}")


def fail(msg: str) -> None:
    global failures
    failures += 1
    print(f"{FAIL} {msg}")


def pkg_version(name: str) -> str | None:
    try:
        return md.version(name)
    except md.PackageNotFoundError:
        return None


def resolve_comfyui_root(cli_root: str | None) -> tuple[Path | None, str]:
    if cli_root:
        return Path(cli_root).expanduser(), "--comfyui-root"
    for env_var in ("COMFYUI_ROOT", "COMFY_DIR"):
        val = os.environ.get(env_var, "").strip()
        if val:
            return Path(val).expanduser(), env_var
    repo_root = Path(__file__).resolve().parent.parent
    candidates = [
        Path.cwd() / "ComfyUI",
        repo_root.parent / "ComfyUI",
        Path.home() / "ComfyUI",
    ]
    for candidate in candidates:
        if (candidate / "custom_nodes").is_dir() or (candidate / "main.py").is_file():
            return candidate, "auto-detected"
    for candidate in candidates:
        if candidate.is_dir():
            return candidate, "auto-detected"
    return None, "unset"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Verify ComfyUI Arc Pro B65 XPU optimization stack integrity."
    )
    parser.add_argument(
        "--comfyui-root",
        default=None,
        help="Path to ComfyUI checkout (default: $COMFYUI_ROOT, $COMFY_DIR, or auto-detected local ComfyUI dir)",
    )
    args = parser.parse_args(argv)

    comfy_root, comfy_source = resolve_comfyui_root(args.comfyui_root)
    comfy_exists = comfy_root is not None and comfy_root.is_dir()
    venv_root = Path(sys.prefix)
    print(f"=== arc-b65-comfyui-xpu stack check ===")
    print(f"Platform : {platform.platform()}")
    print(f"Python   : {sys.version.split()[0]} ({sys.executable})")
    if comfy_root is not None:
        print(f"ComfyUI  : {comfy_root} ({comfy_source})")
    else:
        print("ComfyUI  : <not found>")
    print()

    if not comfy_exists:
        if comfy_root is not None:
            warn(
                f"ComfyUI directory not found: {comfy_root} "
                "(pass --comfyui-root <dir> or set COMFYUI_ROOT / COMFY_DIR)"
            )
        else:
            warn(
                "ComfyUI directory not found; "
                "pass --comfyui-root <dir> or set COMFYUI_ROOT / COMFY_DIR"
            )

    # 1. Torch + XPU
    try:
        import torch

        xpu_ok = hasattr(torch, "xpu") and torch.xpu.is_available()
        count = torch.xpu.device_count() if xpu_ok else 0
        print(f"PyTorch  : {torch.__version__} | torch.version.xpu={getattr(torch.version, 'xpu', '?')}")
        if not xpu_ok or count == 0:
            fail("torch.xpu is not available or found 0 devices")
        else:
            ok(f"XPU available: {count} device(s)")
            for i in range(count):
                p = torch.xpu.get_device_properties(i)
                did = f"0x{getattr(p, 'device_id', 0):04X}"
                print(f"     xpu:{i} {p.name} (id={did}, mem={p.total_memory // (1024**2)} MiB, "
                      f"eu={getattr(p, 'gpu_eu_count', '?')}, drv={getattr(p, 'driver_version', '?')})")
    except Exception as exc:
        fail(f"PyTorch/XPU check failed: {exc}")

    # 2. Linux pyzes guard
    pyzes_v = pkg_version("pyzes")
    if platform.system() == "Linux":
        if pyzes_v:
            ok(f"pyzes {pyzes_v} present (required by torch on Linux; DO NOT uninstall)")
        else:
            warn("pyzes not installed (Linux torch normally declares pyzes)")
    elif pyzes_v:
        warn(f"pyzes {pyzes_v} present on non-Linux OS (known Windows crash)")

    # 3. libdnnl.so.3 check
    libdnnl = venv_root / "lib" / "libdnnl.so.3"
    libdnnl_native = venv_root / "lib" / "omni-native" / "libdnnl.so.3.11"
    if libdnnl.exists():
        ok(f"libdnnl.so.3 present -> {os.path.realpath(libdnnl)}")
    elif libdnnl_native.exists():
        fail(f"libdnnl.so.3 symlink missing! Fix: ln -sfn omni-native/libdnnl.so.3.11 {libdnnl}")
    else:
        warn(f"libdnnl.so.3 not found under {venv_root / 'lib'}")

    # 4. omni_xpu_kernel
    try:
        import omni_xpu_kernel as okern
        import omni_xpu_kernel._C  # noqa: F401
        import omni_xpu_kernel.kitchen as okk

        ok(f"omni_xpu_kernel {getattr(okern, '__version__', '?')} (target={getattr(okern, '__xpu_target__', '?')})")
        supp = sorted(k for k in dir(okk) if k.startswith("supports_"))
        true_count = 0
        false_items = []
        for k in supp:
            try:
                val = getattr(okk, k)()
            except TypeError:
                import torch
                val = getattr(okk, k)(torch.device("xpu:0"))
            if val:
                true_count += 1
            else:
                false_items.append(k)
        if false_items:
            warn(f"kitchen supports_*: {true_count}/{len(supp)} True; False={false_items}")
        else:
            ok(f"kitchen supports_*: {true_count}/{len(supp)} all True")

        # Check phase-9 gate_second for music3_glu_fused
        try:
            int8_mod = getattr(okern._C, "int8", None)
            fn = getattr(int8_mod, "quantize_int8_convrot_silu_mul_split", None)
            if fn is not None and "gate_second" in (fn.__doc__ or ""):
                ok("omni_xpu_kernel has phase-9 gate_second (music3_glu_fused ready)")
            else:
                warn("omni_xpu_kernel lacks phase-9 gate_second (music3_glu_fused will safely fall back; rebuild kernel with b70-xpu patch to unlock)")
        except Exception as exc:
            warn(f"phase-9 gate_second check skipped: {exc}")

        # Check na3d_sku_allowed patch
        na3d_cpp = Path(okern.__file__).parent / "csrc" / "kitchen_na3d.cpp"
        if na3d_cpp.exists() and "OMNI_XPU_NA3D_SKU" in na3d_cpp.read_text(errors="ignore"):
            ok("kitchen_na3d.cpp contains OMNI_XPU_NA3D_SKU unlock patch")
        else:
            warn("kitchen_na3d.cpp does not show OMNI_XPU_NA3D_SKU patch")
    except Exception as exc:
        fail(f"omni_xpu_kernel check failed: {exc}")

    # 5. Provider alignment triangle
    for base, prov in [
        ("comfy-kitchen", "comfy-kitchen-xpu-runtime"),
        ("comfy-aimdo", "comfy-aimdo-xpu-runtime"),
    ]:
        bv = pkg_version(base)
        pv = pkg_version(prov)
        if not bv or not pv:
            warn(f"provider pair incomplete: {base}={bv}, {prov}={pv}")
        elif bv.split("+")[0] == pv.split("+")[0]:
            ok(f"provider aligned: {base}=={bv} <-> {prov}=={pv}")
        else:
            fail(f"provider MISMATCH: {base}=={bv} vs {prov}=={pv} (risk of silent eager fallback!)")

    # 6. oneAPI runtime packages
    for pkg in ("intel-sycl-rt", "intel-cmplr-lib-ur", "intel-cmplr-lib-rt"):
        v = pkg_version(pkg)
        if v:
            ok(f"{pkg}: {v}")
        else:
            warn(f"{pkg}: not installed")

    # 7. ComfyUI-GGUF-XPU
    gguf_v = pkg_version("gguf")
    if gguf_v:
        parts = tuple(int(x) for x in gguf_v.split(".")[:2] if x.isdigit())
        if parts >= (0, 19):
            ok(f"gguf: {gguf_v} (>= 0.19.0)")
        else:
            warn(f"gguf: {gguf_v} (< 0.19.0; missing MXFP4/NVFP4 enums)")
    if comfy_exists and comfy_root is not None:
        gguf_dir = comfy_root / "custom_nodes" / "ComfyUI-GGUF-XPU" / "xpu_dequant"
        bmg_so = gguf_dir / "gguf_dequant_xpu_bmg.so"
        if bmg_so.exists():
            ok(f"GGUF-XPU BMG AOT kernel present: {bmg_so}")
        else:
            warn(f"GGUF-XPU BMG AOT kernel missing: {bmg_so}")

        # 8. ComfyUI-OmniXPU overlay fixes
        omni_dir = comfy_root / "custom_nodes" / "ComfyUI-OmniXPU"
        fixes_dir = omni_dir / "fixes"
        expected_fixes = [
            "xpu_int8_compute.py",
            "xpu_pinned_memory.py",
            "xpu_sdpa_tiny_kv.py",
            "xpu_interrupt_lookahead.py",
            "music3_window_batch.py",
            "music3_rope_dense.py",
            "music3_glu_fused.py",
            "h3_adaln_fused.py",
            "h3_block_fused.py",
        ]
        present = [f for f in expected_fixes if (fixes_dir / f).exists()]
        missing = [f for f in expected_fixes if f not in present]
        if not missing:
            ok(f"ComfyUI-OmniXPU fixes overlay: all {len(expected_fixes)}/{len(expected_fixes)} installed")
        else:
            warn(f"ComfyUI-OmniXPU fixes overlay: {len(present)}/{len(expected_fixes)} installed; missing={missing}")

        attn_py = omni_dir / "adapters" / "attention.py"
        if attn_py.exists():
            txt = attn_py.read_text(errors="ignore")
            if "(2, 15)" in txt:
                ok("attention.py bmg whitelist includes (2, 15)")
            else:
                fail("attention.py bmg whitelist missing (2, 15) -> silent SDPA fallback!")
            if "(2, 16)" in txt:
                ok("attention.py bmg whitelist also includes (2, 16) (forward-compat)")
    else:
        warn("Skipping ComfyUI custom_nodes checks because no ComfyUI directory was found")

    # 9. Env summary
    print("\n=== Relevant env vars ===")
    for k in [
        "ZE_AFFINITY_MASK",
        "OMNI_XPU_B65_AS",
        "OMNI_XPU_NA3D_SKU",
        "OMNIXPU_H3_TE_INT8_CR",
        "OMNIXPU_SDPA_TINY_KV",
        "OMNIXPU_PIN_MEMORY",
        "OMNIXPU_INTERRUPT_LOOKAHEAD",
        "OMNIXPU_MUSIC3_BATCH",
        "OMNIXPU_MUSIC3_ROPE",
        "OMNIXPU_MUSIC3_GLU",
        "OMNIXPU_BLOCK_FUSED",
        "OMNIXPU_ADALN_FUSED",
        "AIMDO_XPU_ALLOCATOR_MODE",
    ]:
        print(f"  {k}={os.environ.get(k, '<unset>')}")

    print(f"\nSummary: {failures} failure(s), {warnings} warning(s)")
    return 1 if failures else 0


if __name__ == "__main__":
    raise SystemExit(main())
