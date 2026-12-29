"""Shared prechecks, CLI/env validation, and safe DRM sysfs telemetry for kernel probes.

This module uses only the Python standard library at import time so any probe script
can be imported or invoked with ``--help`` without ``torch`` or an XPU device installed.
"""
from __future__ import annotations

import glob
import importlib
import math
import os
import sys
import threading
import time
from typing import Any, NamedTuple, NoReturn


def die(message: str, code: int = 1) -> NoReturn:
    """Print a concise diagnostic error to stderr and exit with a non-zero status."""
    prefix = "" if message.startswith("error:") else "error: "
    sys.stderr.write(f"{prefix}{message}\n")
    sys.stderr.flush()
    raise SystemExit(code)


def parse_positive_int_env(name: str, default: int) -> int:
    """Parse a positive integer environment variable or exit with a clear usage error."""
    raw = os.environ.get(name)
    if raw is None or raw == "":
        return default
    try:
        value = int(raw)
    except ValueError:
        die(f"invalid environment variable {name}={raw!r}: expected a positive integer", code=2)
    if value <= 0:
        die(f"invalid environment variable {name}={raw!r}: must be > 0", code=2)
    return value


def parse_positive_int_value(value: int, name: str) -> int:
    """Validate that a parsed integer CLI argument is strictly positive."""
    if value <= 0:
        die(f"invalid {name}={value}: must be > 0", code=2)
    return value


def require_torch_xpu() -> Any:
    """Lazily import ``torch`` and verify that an XPU device is available."""
    try:
        torch = importlib.import_module("torch")
    except ImportError as exc:
        die(
            f"PyTorch ('torch') is required to run this kernel probe ({exc}). "
            "Activate your XPU Python environment and try again."
        )

    xpu = getattr(torch, "xpu", None)
    try:
        available = bool(xpu is not None and xpu.is_available())
    except Exception as exc:
        die(f"failed to query torch.xpu availability ({type(exc).__name__}: {exc}).")

    if not available:
        die(
            "no XPU device available (torch.xpu.is_available() is False). "
            "Ensure Intel XPU drivers and PyTorch XPU runtime are configured."
        )
    return torch


def require_package(module_name: str, *, hint: str = "") -> Any:
    """Lazily import a required third-party package or submodule."""
    try:
        return importlib.import_module(module_name)
    except ImportError as exc:
        suffix = f" {hint}" if hint else ""
        die(f"required package '{module_name}' is not installed ({exc}).{suffix}")


def require_omni_xpu_kernel(*submodules: str) -> Any:
    """Lazily import ``omni_xpu_kernel`` and optional submodules."""
    pkg = require_package(
        "omni_xpu_kernel",
        hint="Build/install the omni_xpu_kernel wheel for this environment.",
    )
    if not submodules:
        return pkg
    loaded = tuple(
        require_package(
            f"omni_xpu_kernel.{sub}",
            hint="Verify your omni_xpu_kernel installation.",
        )
        for sub in submodules
    )
    return loaded[0] if len(loaded) == 1 else loaded


def require_comfy_kitchen() -> Any:
    """Lazily import ``comfy_kitchen``."""
    return require_package(
        "comfy_kitchen",
        hint="Install comfy_kitchen in your XPU Python environment.",
    )


def resolve_cute_fmha_so(
    omni_xpu_kernel_mod: Any = None,
    *,
    env_var: str = "OMNI_CUTE_FMHA_SO",
) -> str:
    """Resolve the cute_fmha shared library path without indexing an empty glob."""
    env_path = os.environ.get(env_var)
    if env_path:
        if not os.path.isfile(env_path):
            die(f"{env_var} points to a missing file: {env_path}")
        return env_path

    if omni_xpu_kernel_mod is None:
        omni_xpu_kernel_mod = require_omni_xpu_kernel()

    pkg_file = getattr(omni_xpu_kernel_mod, "__file__", None)
    if not pkg_file:
        die(
            "cannot locate omni_xpu_kernel package directory; "
            f"set {env_var} to the path of the cute_fmha .so file."
        )

    pattern = os.path.join(os.path.dirname(pkg_file), "cute", "*cute_fmha*.so")
    matches = sorted(glob.glob(pattern))
    if not matches:
        die(
            f"no cute_fmha shared library found matching {pattern}; "
            f"set {env_var} to the path of the cute_fmha .so file."
        )
    return matches[0]


def safe_div(numerator: float, denominator: float) -> float | None:
    """Return ``numerator / denominator`` or ``None`` if denominator is zero or non-finite."""
    if not denominator or not math.isfinite(denominator) or not math.isfinite(numerator):
        return None
    return numerator / denominator


class DrmSysfsPaths(NamedTuple):
    """Discovered DRM sysfs telemetry file paths for an Intel XPU card."""

    freq_path: str | None = None
    reasons_path: str | None = None
    energy_path: str | None = None


def discover_drm_sysfs(drm_root: str = "/sys/class/drm") -> DrmSysfsPaths:
    """Discover ``act_freq``, ``throttle/reasons``, and ``hwmon*/energy1_input`` under ``drm_root``."""
    freq_matches = sorted(
        glob.glob(os.path.join(drm_root, "card*", "device", "tile0", "gt0", "freq0", "act_freq"))
    )
    freq_path: str | None = freq_matches[0] if freq_matches else None
    reasons_path: str | None = None
    energy_path: str | None = None

    if freq_path:
        freq_dir = os.path.dirname(freq_path)
        candidate_reasons = os.path.join(freq_dir, "throttle", "reasons")
        if os.path.isfile(candidate_reasons):
            reasons_path = candidate_reasons
        # .../cardX/device/tile0/gt0/freq0/act_freq -> .../cardX/device
        device_dir = os.path.dirname(os.path.dirname(os.path.dirname(freq_dir)))
        energy_matches = sorted(
            glob.glob(os.path.join(device_dir, "hwmon", "hwmon*", "energy1_input"))
        )
        if energy_matches:
            energy_path = energy_matches[0]
    else:
        energy_matches = sorted(
            glob.glob(os.path.join(drm_root, "card*", "device", "hwmon", "hwmon*", "energy1_input"))
        )
        if energy_matches:
            energy_path = energy_matches[0]

    return DrmSysfsPaths(
        freq_path=freq_path,
        reasons_path=reasons_path,
        energy_path=energy_path,
    )


def _read_text(path: str) -> str:
    with open(path, encoding="utf-8") as fh:
        return fh.read().strip()


class TelemetrySummary(NamedTuple):
    """Aggregated clock, power, and throttle telemetry from a ``DrmSampler`` run."""

    freq_count: int
    freq_min_mhz: int | None
    freq_med_mhz: int | None
    freq_max_mhz: int | None
    avg_watts: float | None
    throttle_reasons: dict[str, int]

    def format_clock_summary(self, *, include_throttle: bool = True) -> str:
        """Format a compact telemetry string suitable for ``attn_bench.py``."""
        if self.freq_count > 0 and self.freq_min_mhz is not None and self.freq_med_mhz is not None and self.freq_max_mhz is not None:
            clk = (
                f"clock MHz n={self.freq_count} min={self.freq_min_mhz} "
                f"med={self.freq_med_mhz} max={self.freq_max_mhz}"
            )
        else:
            clk = "clock n/a"

        if self.avg_watts is not None:
            clk += f" avgW={self.avg_watts:.0f}"
        else:
            clk += " avgW=n/a"

        if include_throttle:
            if self.throttle_reasons:
                top = ",".join(
                    f"{k}:{v}"
                    for k, v in sorted(self.throttle_reasons.items(), key=lambda x: -x[1])[:3]
                )
                clk += f" throttle={top}"
            else:
                clk += " throttle=n/a"
        return clk


class DrmSampler:
    """Context-managed background sampler for DRM frequency, power, and throttle sysfs files."""

    def __init__(
        self,
        *,
        paths: DrmSysfsPaths | None = None,
        drm_root: str = "/sys/class/drm",
        interval: float = 0.02,
        collect_reasons: bool = False,
    ) -> None:
        self.paths = paths if paths is not None else discover_drm_sysfs(drm_root=drm_root)
        self.interval = interval
        self.collect_reasons = collect_reasons
        self.freq_samples: list[int] = []
        self.energy_samples: list[tuple[float, int]] = []
        self.reasons: dict[str, int] = {}
        self._stop_event = threading.Event()
        self._thread: threading.Thread | None = None

    def _poll_once(self) -> None:
        if self.paths.freq_path:
            try:
                self.freq_samples.append(int(_read_text(self.paths.freq_path)))
            except (OSError, ValueError):
                pass
        if self.collect_reasons and self.paths.reasons_path:
            try:
                reason = _read_text(self.paths.reasons_path)
                self.reasons[reason] = self.reasons.get(reason, 0) + 1
            except OSError:
                pass
        if self.paths.energy_path:
            try:
                self.energy_samples.append((time.perf_counter(), int(_read_text(self.paths.energy_path))))
            except (OSError, ValueError):
                pass

    def _run(self) -> None:
        while not self._stop_event.is_set():
            self._poll_once()
            self._stop_event.wait(self.interval)

    def start(self) -> DrmSampler:
        has_any_path = bool(
            self.paths.freq_path
            or (self.collect_reasons and self.paths.reasons_path)
            or self.paths.energy_path
        )
        if has_any_path and self._thread is None:
            self._stop_event.clear()
            self._thread = threading.Thread(target=self._run, daemon=True)
            self._thread.start()
        return self

    def stop(self) -> None:
        self._stop_event.set()
        if self._thread is not None:
            self._thread.join()
            self._thread = None

    def __enter__(self) -> DrmSampler:
        return self.start()

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        self.stop()

    def summary(self) -> TelemetrySummary:
        nz = sorted(x for x in self.freq_samples if x > 0)
        freq_count = len(nz)
        freq_min = nz[0] if nz else None
        freq_med = nz[freq_count // 2] if nz else None
        freq_max = nz[-1] if nz else None

        avg_watts: float | None = None
        if len(self.energy_samples) >= 2:
            (t0, e0), (t1, e1) = self.energy_samples[0], self.energy_samples[-1]
            dt = t1 - t0
            if dt > 0:
                avg_watts = safe_div((e1 - e0) / 1e6, dt)

        return TelemetrySummary(
            freq_count=freq_count,
            freq_min_mhz=freq_min,
            freq_med_mhz=freq_med,
            freq_max_mhz=freq_max,
            avg_watts=avg_watts,
            throttle_reasons=dict(self.reasons),
        )
