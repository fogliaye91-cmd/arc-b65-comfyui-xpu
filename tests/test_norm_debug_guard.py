"""Unit and regression tests for norm.py debug-guard caching and payloads."""

from __future__ import annotations

import importlib.util
import os
import sys
import types
from pathlib import Path

NORM_PY = (
    Path(__file__).resolve().parent.parent
    / "overlays"
    / "ComfyUI-OmniXPU"
    / "adapters"
    / "norm.py"
)


class FakeNormTensor:
    def __init__(self, shape, dtype="torch.bfloat16", *, is_xpu=True, contiguous=True):
        self.shape = tuple(shape)
        self.dtype = dtype
        self.device = "xpu:0" if is_xpu else "cpu"
        self.is_xpu = is_xpu
        self.ndim = len(self.shape)
        self._contiguous = contiguous
        self.requires_grad = False

    def is_contiguous(self):
        return self._contiguous

    def contiguous(self):
        return FakeNormTensor(self.shape, self.dtype, is_xpu=self.is_xpu, contiguous=True)

    def float(self):
        return FakeNormTensor(self.shape, "torch.float32", is_xpu=self.is_xpu, contiguous=self._contiguous)

    def to(self, dtype):
        return FakeNormTensor(self.shape, dtype, is_xpu=self.is_xpu, contiguous=self._contiguous)

    def reshape(self, *shape):
        if len(shape) == 1 and isinstance(shape[0], (tuple, list)):
            shape = tuple(shape[0])
        total = 1
        for d in self.shape:
            total *= d
        known = 1
        neg_idx = None
        out = list(shape)
        for i, d in enumerate(out):
            if d == -1:
                neg_idx = i
            else:
                known *= d
        if neg_idx is not None:
            out[neg_idx] = total // known
        return FakeNormTensor(tuple(out), self.dtype, is_xpu=self.is_xpu, contiguous=True)

    def __add__(self, other):
        return self


def make_norm_harness(monkeypatch, *, env=None):
    """Load norm.py in an isolated fake environment and call apply()."""
    env = env or {}
    for key in (
        "OMNIXPU_DEBUG",
        "OMNIXPU_NORM_STRICT_VIEWS",
        "OMNIXPU_NONCONTIG_RMSNORM",
        "OMNIXPU_H120_RMSNORM",
        "OMNIXPU_BMG_GROUPNORM",
        "OMNIXPU_SEEDVR_GROUPNORM",
        "OMNIXPU_KREA2_RMSNORM",
    ):
        monkeypatch.delenv(key, raising=False)
    for key, val in env.items():
        if val is None:
            monkeypatch.delenv(key, raising=False)
        else:
            monkeypatch.setenv(key, val)

    torch_mod = types.ModuleType("torch")
    torch_mod.bfloat16 = "torch.bfloat16"
    torch_mod.float16 = "torch.float16"
    torch_mod.float32 = "torch.float32"
    torch_mod.nn = types.SimpleNamespace(
        functional=types.SimpleNamespace(
            layer_norm=lambda x, *a, **kw: x,
            rms_norm=lambda x, *a, **kw: x,
            group_norm=lambda x, *a, **kw: x,
        )
    )

    comfy_mod = types.ModuleType("comfy")
    mm_mod = types.ModuleType("comfy.model_management")
    mm_mod.in_training = False
    mm_mod.cast_to = lambda t, dtype=None, device=None: t
    comfy_mod.model_management = mm_mod

    ops_mod = types.ModuleType("comfy.ops")
    ops_mod.cast_bias_weight = lambda s, x, offloadable=True: (s.weight, s.bias, None)
    ops_mod.uncast_bias_weight = lambda *a, **kw: None

    class _FakeLayerNorm:
        def forward_comfy_cast_weights(self, input):
            return input

        def forward(self, input):
            return input

    class _FakeRMSNorm:
        def forward_comfy_cast_weights(self, input):
            return input

        def forward(self, input):
            return input

    ops_mod.disable_weight_init = types.SimpleNamespace(
        LayerNorm=_FakeLayerNorm,
        RMSNorm=_FakeRMSNorm,
    )

    krea2_pkg = types.ModuleType("comfy.ldm")
    krea2_sub = types.ModuleType("comfy.ldm.krea2")
    krea2_model = types.ModuleType("comfy.ldm.krea2.model")

    class _FakeKreaRMSNorm:
        def __init__(self, scale, eps=1e-6):
            self.scale = scale
            self.eps = eps

        def forward(self, x):
            return x

    krea2_model.RMSNorm = _FakeKreaRMSNorm

    kernel_calls = []

    class _FakeOmniNorm:
        @staticmethod
        def layer_norm(x, weight, bias, eps):
            kernel_calls.append(("layer_norm", x, weight, bias, eps))
            return x

        @staticmethod
        def rms_norm(weight, x, eps):
            kernel_calls.append(("rms_norm", weight, x, eps))
            return x

        @staticmethod
        def group_norm_bmg(x, num_groups, weight, bias, eps):
            kernel_calls.append(("group_norm_bmg", x, num_groups, weight, bias, eps))
            return x

        @staticmethod
        def supports_h120_fp16():
            return False

        @staticmethod
        def supports_group_norm_bmg():
            return True

        @staticmethod
        def supports_group_norm_seedvr_bmg():
            return False

    omni_pkg = types.ModuleType("omni_xpu_kernel")
    omni_pkg.__xpu_target__ = "bmg"

    pkg_name = "ComfyUI-OmniXPU"
    pkg_mod = types.ModuleType(pkg_name)
    pkg_mod.__path__ = []
    probe_mod = types.ModuleType(f"{pkg_name}.probe")
    probe_mod.norm = _FakeOmniNorm
    patches_mod = types.ModuleType(f"{pkg_name}.patches")
    patches_mod.__path__ = []

    debug_events = []

    def _record_debug_event(*args, **kwargs):
        debug_events.append((args, kwargs))

    # Minimal debug stub matching upstream interface used by norm.py
    debug_mod = types.ModuleType(f"{pkg_name}.patches.debug")
    debug_mod.log_debug_event = _record_debug_event
    debug_mod.trace_patch = lambda *a, **kw: (lambda fn: fn)

    adapters_mod = types.ModuleType(f"{pkg_name}.adapters")
    adapters_mod.__path__ = []

    injected = {
        "torch": torch_mod,
        "comfy": comfy_mod,
        "comfy.model_management": mm_mod,
        "comfy.ops": ops_mod,
        "comfy.ldm": krea2_pkg,
        "comfy.ldm.krea2": krea2_sub,
        "comfy.ldm.krea2.model": krea2_model,
        "omni_xpu_kernel": omni_pkg,
        pkg_name: pkg_mod,
        f"{pkg_name}.probe": probe_mod,
        f"{pkg_name}.patches": patches_mod,
        f"{pkg_name}.patches.debug": debug_mod,
        f"{pkg_name}.adapters": adapters_mod,
    }
    for name, module in injected.items():
        monkeypatch.setitem(sys.modules, name, module)

    spec = importlib.util.spec_from_file_location(
        f"{pkg_name}.adapters.norm", str(NORM_PY)
    )
    mod = importlib.util.module_from_spec(spec)
    monkeypatch.setitem(sys.modules, f"{pkg_name}.adapters.norm", mod)
    spec.loader.exec_module(mod)

    ok, err = mod.apply()
    return types.SimpleNamespace(
        mod=mod,
        ok=ok,
        err=err,
        kernel_calls=kernel_calls,
        debug_events=debug_events,
        krea_cls=krea2_model.RMSNorm,
    )


def test_norm_debug_guard_disabled_skips_log_debug_event(monkeypatch):
    """With OMNIXPU_DEBUG=0 (or unset), norm wrappers never call log_debug_event or os.environ.get."""
    for env_val in (None, "0", "false", "no"):
        with monkeypatch.context() as mp:
            h = make_norm_harness(mp, env={"OMNIXPU_DEBUG": env_val})
            assert h.ok
            assert h.mod._DEBUG_ENABLED is False

            def forbid_env_get(*args, **kwargs):
                raise AssertionError(f"os.environ.get called on hot path: {args!r}")

            mp.setattr(os.environ, "get", forbid_env_get)

            x = FakeNormTensor((1, 4, 128))
            w = FakeNormTensor((128,))
            b = FakeNormTensor((128,))

            h.mod._run_layer_norm(x, w, b, 1e-6)
            h.mod._run_rms_norm(w, x, 1e-6)
            h.mod._run_group_norm(x, 32, w, b, 1e-6)

            krea_mod = h.krea_cls(scale=w, eps=1e-6)
            krea_mod.forward(x)

            assert h.debug_events == []
            assert [c[0] for c in h.kernel_calls] == [
                "layer_norm",
                "rms_norm",
                "group_norm_bmg",
                "rms_norm",
            ]


def test_norm_debug_guard_enabled_preserves_exact_payloads_and_refresh(monkeypatch):
    """With OMNIXPU_DEBUG=1, norm wrappers emit unchanged log_debug_event payloads and refresh in apply()."""
    h = make_norm_harness(monkeypatch, env={"OMNIXPU_DEBUG": "1"})
    assert h.ok
    assert h.mod._DEBUG_ENABLED is True

    x = FakeNormTensor((1, 4, 128))
    w = FakeNormTensor((128,))
    b = FakeNormTensor((128,))

    # _run_layer_norm
    h.mod._run_layer_norm(x, w, b, 1e-6)
    assert h.debug_events[-1] == (
        ("kernel", "layer_norm", {"input": x, "weight": w, "bias": b}),
        {"details": {"backend": "esimd"}},
    )

    # _run_rms_norm
    h.mod._run_rms_norm(w, x, 1e-6)
    assert h.debug_events[-1] == (
        ("kernel", "rms_norm", {"input": x, "weight": w}),
        {"details": {"backend": "esimd"}},
    )

    # _run_group_norm
    h.mod._run_group_norm(x, 32, w, b, 1e-6)
    assert h.debug_events[-1] == (
        ("kernel", "group_norm_bmg", {"input": x, "weight": w, "bias": b}),
        {"details": {"backend": "bmg_sycl", "groups": 32}},
    )

    # _krea2_rms_forward -> _run_rms_norm
    h.debug_events.clear()
    krea_mod = h.krea_cls(scale=w, eps=1e-6)
    krea_mod.forward(x)
    assert len(h.debug_events) == 1
    args, kwargs = h.debug_events[0]
    assert args[:2] == ("kernel", "rms_norm")
    assert set(args[2].keys()) == {"input", "weight"}
    assert kwargs == {"details": {"backend": "esimd"}}

    # Refreshing OMNIXPU_DEBUG via apply() toggles debug logging cleanly
    monkeypatch.setenv("OMNIXPU_DEBUG", "0")
    ok, err = h.mod.apply()
    assert ok and err is None
    assert h.mod._DEBUG_ENABLED is False
    h.debug_events.clear()
    h.mod._run_layer_norm(x, w, b, 1e-6)
    h.mod._run_rms_norm(w, x, 1e-6)
    h.mod._run_group_norm(x, 32, w, b, 1e-6)
    assert h.debug_events == []
